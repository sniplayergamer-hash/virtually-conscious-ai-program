"""OpenRouter backend (OpenAI-compatible SSE API)."""
from __future__ import annotations

import json

import httpx

from .base import AbstractLLMBackend, ThinkStripper, TokenCb

_BASE = "https://openrouter.ai/api/v1"
_PREFERRED = [
    "openrouter/free",
    "google/gemini-2.5-flash",
    "openai/gpt-4o-mini",
    "meta-llama/llama-3.3-70b-instruct:free",
    "meta-llama/llama-3.3-70b-instruct",
]
_FALLBACK_MODELS = [
    "openrouter/free",
    "google/gemini-2.5-flash",
    "openai/gpt-4o-mini",
    "meta-llama/llama-3.3-70b-instruct:free",
]


class OpenRouterBackend(AbstractLLMBackend):
    kind = "openrouter"
    label = "OpenRouter"

    def __init__(
        self,
        api_key: str = "",
        default_model: str = "openrouter/free",
        temperature: float = 0.72,
        max_tokens: int = 400,
    ) -> None:
        super().__init__(default_model)
        self.api_key = (api_key or "").strip()
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)

    def pick_model(self, models: list[str]) -> str:
        for pref in _PREFERRED:
            if pref in models:
                return pref
        return models[0] if models else "openrouter/free"

    def _headers(self, key_override: str | None = None) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {(key_override or self.api_key).strip()}",
            "HTTP-Referer": "http://127.0.0.1:8090",
            "X-Title": "SOMA MIND",
            "Content-Type": "application/json",
        }

    async def _auto_provision_inference_key(self, client: httpx.AsyncClient) -> str:
        """If the user entered an OpenRouter Management/Provisioning Key, mint a standard inference API key automatically."""
        try:
            chk = await client.get(f"{_BASE}/auth/key", headers=self._headers())
            if chk.status_code != 200:
                return ""
            info = (chk.json() or {}).get("data") or {}
            if not (info.get("is_management_key") or info.get("is_provisioning_key")):
                return ""
            create_resp = await client.post(
                f"{_BASE}/keys",
                headers=self._headers(),
                json={"name": "soma-mind-auto"},
            )
            if create_resp.status_code in (200, 201):
                new_key = (create_resp.json() or {}).get("key", "").strip()
                if new_key.startswith("sk-or-v1-"):
                    self.api_key = new_key
                    return new_key
        except Exception:
            pass
        return ""

    async def list_models(self) -> list[str]:
        try:
            async with httpx.AsyncClient(timeout=8.0) as client:
                resp = await client.get(f"{_BASE}/models")
            resp.raise_for_status()
            raw_ids = sorted({m["id"] for m in resp.json().get("data", []) if m.get("id")})
            ids = ["openrouter/free"] + [m for m in raw_ids if m != "openrouter/free"]
            return ids or list(_FALLBACK_MODELS)
        except Exception:
            return list(_FALLBACK_MODELS)

    @staticmethod
    def _prepare_messages_for_model(mdl: str, messages: list[dict[str, str]]) -> list[dict]:
        """Attach Anthropic/OpenRouter ephemeral cache_control to long static system prompts."""
        low = (mdl or "").lower()
        if "anthropic/" not in low and "claude" not in low:
            return messages
        prepared: list[dict] = []
        for m in messages:
            content = m.get("content", "")
            if m.get("role") == "system" and isinstance(content, str) and len(content) >= 500:
                prepared.append({
                    "role": "system",
                    "content": [{"type": "text", "text": content, "cache_control": {"type": "ephemeral"}}],
                })
            else:
                prepared.append(m)
        return prepared

    async def chat_stream(
        self,
        messages: list[dict[str, str]],
        on_token: TokenCb | None = None,
        *,
        reasoning_effort: str = "",
    ) -> str:
        if not self.api_key:
            raise RuntimeError("OpenRouter API anahtarı eksik (OPENROUTER_API_KEY).")
        parts: list[str] = []

        async def emit(text: str) -> None:
            if text:
                parts.append(text)
                if on_token:
                    await on_token(text)

        # Build candidate models so a rate-limited (:free 429) or retired (404) model falls back to openrouter/free seamlessly
        active_model = (self.model or "openrouter/free").strip()
        candidate_models = [active_model]
        if active_model != "openrouter/free":
            candidate_models.append("openrouter/free")

        async with httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=10.0)) as client:
            last_err = ""
            provisioned_tried = False
            reasoning_retried: set[str] = set()
            idx = 0
            while idx < len(candidate_models):
                mdl = candidate_models[idx]
                strip = ThinkStripper()
                reasoning_chars = 0
                payload: dict = {
                    "model": mdl,
                    "messages": self._prepare_messages_for_model(mdl, messages),
                    "stream": True,
                    "temperature": round(float(self.temperature), 2),
                    "max_tokens": max(64, int(self.max_tokens)),
                }
                if mdl in reasoning_retried:
                    payload["reasoning"] = {"effort": "minimal", "exclude": True}
                    payload["max_tokens"] = max(2048, int(self.max_tokens))
                elif reasoning_effort:
                    payload["reasoning"] = {"effort": reasoning_effort}

                async with client.stream(
                    "POST",
                    f"{_BASE}/chat/completions",
                    headers=self._headers(),
                    json=payload,
                ) as resp:
                    if resp.status_code != 200:
                        body = (await resp.aread()).decode("utf-8", "replace")[:300]
                        if resp.status_code == 401 and not provisioned_tried:
                            provisioned_tried = True
                            new_k = await self._auto_provision_inference_key(client)
                            if new_k:
                                continue  # retry same model with newly provisioned inference key
                        last_err = f"OpenRouter HTTP {resp.status_code}: {body}"
                        if resp.status_code in (400, 404, 429, 502, 503) and (idx + 1) < len(candidate_models):
                            idx += 1
                            continue
                        raise RuntimeError(last_err)

                    async for line in resp.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            break
                        try:
                            pkt = json.loads(data)
                        except ValueError:
                            continue
                        if pkt.get("error"):
                            err_obj = pkt["error"]
                            err_code = err_obj.get("code") if isinstance(err_obj, dict) else None
                            last_err = f"OpenRouter: {err_obj}"
                            if err_code in (429, 502, 503) and (idx + 1) < len(candidate_models) and not parts:
                                break
                            raise RuntimeError(last_err)
                        for ch in pkt.get("choices", []):
                            delta = ch.get("delta") or {}
                            r_tok = delta.get("reasoning") or delta.get("reasoning_content") or ""
                            if r_tok:
                                reasoning_chars += len(r_tok)
                            await emit(strip.feed(delta.get("content") or ""))
                    await emit(strip.flush())
                    if parts:
                        break
                    if (reasoning_chars > 0 or strip.inside) and mdl not in reasoning_retried:
                        reasoning_retried.add(mdl)
                        continue
                    idx += 1
        out = "".join(parts).strip()
        if not out and last_err:
            raise RuntimeError(last_err)
        return out
