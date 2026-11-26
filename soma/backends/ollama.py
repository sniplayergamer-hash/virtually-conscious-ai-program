"""Ollama backend (local, default)."""
from __future__ import annotations

import json
import os

import httpx

from .base import AbstractLLMBackend, ThinkStripper, TokenCb


class OllamaBackend(AbstractLLMBackend):
    kind = "ollama"
    label = "Ollama (Yerel)"

    def __init__(
        self,
        default_model: str = "gemma3:4b",
        ollama_url: str | None = None,
        temperature: float = 0.72,
        num_ctx: int = 4096,
        num_predict: int = 280,
    ) -> None:
        super().__init__(default_model)
        self.url = (ollama_url or os.environ.get("OLLAMA_URL") or "http://127.0.0.1:11434").rstrip("/")
        self.temperature = float(temperature)
        self.num_ctx = int(num_ctx)
        self.num_predict = int(num_predict)

    async def list_models(self) -> list[str]:
        async with httpx.AsyncClient(timeout=4.0) as client:
            resp = await client.get(f"{self.url}/api/tags")
        resp.raise_for_status()
        raw = [m for m in resp.json().get("models", []) if m.get("name")]
        # <= 6.5 GB models first so 14B+ models are not picked by accident on 8 GB GPUs
        raw.sort(key=lambda m: (1 if (m.get("size") or 0) > 6_500_000_000 else 0, m["name"]))
        return [m["name"] for m in raw]

    async def chat_stream(self, messages: list[dict[str, str]], on_token: TokenCb | None = None) -> str:
        parts: list[str] = []
        strip = ThinkStripper()

        async def emit(text: str) -> None:
            if text:
                parts.append(text)
                if on_token:
                    await on_token(text)

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "keep_alive": "30m",
            "options": {
                "temperature": round(float(self.temperature), 2),
                "num_ctx": max(512, int(self.num_ctx)),
                "num_predict": max(64, int(self.num_predict)),
            },
        }
        async with httpx.AsyncClient(timeout=httpx.Timeout(65.0, connect=5.0)) as client:
            async with client.stream("POST", f"{self.url}/api/chat", json=payload) as resp:
                if resp.status_code != 200:
                    body = (await resp.aread()).decode("utf-8", "replace")[:300]
                    raise RuntimeError(f"Ollama HTTP {resp.status_code}: {body}")
                async for line in resp.aiter_lines():
                    if not line:
                        continue
                    try:
                        pkt = json.loads(line)
                    except ValueError:
                        continue
                    if pkt.get("error"):
                        raise RuntimeError(f"Ollama: {pkt['error']}")
                    await emit(strip.feed((pkt.get("message") or {}).get("content", "")))
                    if pkt.get("done"):
                        break
        await emit(strip.flush())
        return "".join(parts).strip()
