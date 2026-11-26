"""SOMA LLM backends: Ollama, OpenRouter, Gemini CLI, Antigravity CLI, custom CLI."""
from __future__ import annotations

import json
import os
from pathlib import Path

from .base import AbstractLLMBackend
from .cli_agent import PRESETS, CLIAgentBackend
from .ollama import OllamaBackend
from .openrouter import OpenRouterBackend

KINDS: list[tuple[str, str]] = [
    ("ollama", "Ollama (Yerel)"),
    ("openrouter", "OpenRouter"),
    ("gemini", "Gemini CLI"),
    ("antigravity", "Antigravity CLI"),
    ("custom", "Özel CLI"),
]

__all__ = ["AbstractLLMBackend", "OllamaBackend", "OpenRouterBackend", "CLIAgentBackend",
           "KINDS", "create_backend", "load_dotenv", "load_saved", "save_settings"]


def load_dotenv(path: str | Path) -> None:
    """Minimal .env reader (no dependency); real environment variables win."""
    p = Path(path)
    if not p.is_file():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key, val = key.strip(), val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def create_backend(
    kind: str = "ollama",
    *,
    model: str = "",
    api_key: str = "",
    command: str = "",
    ollama_url: str = "",
    temperature: float = 0.72,
    num_ctx: int = 4096,
    max_tokens: int = 280,
) -> AbstractLLMBackend:
    kind = (kind or "ollama").lower()
    if kind == "ollama":
        return OllamaBackend(
            default_model=model or "gemma3:4b",
            ollama_url=ollama_url or None,
            temperature=temperature,
            num_ctx=num_ctx,
            num_predict=max_tokens,
        )
    if kind == "openrouter":
        return OpenRouterBackend(
            api_key=api_key or os.environ.get("OPENROUTER_API_KEY", ""),
            default_model=model or "openrouter/free",
            temperature=temperature,
            max_tokens=max_tokens,
        )
    if kind in PRESETS:
        bk = CLIAgentBackend.from_preset(kind)
        if model:
            bk.model = model
        return bk
    if kind in ("custom", "cli"):
        bk = CLIAgentBackend.from_command_line(command or os.environ.get("SOMA_CLI_CMD", ""))
        if model:
            bk.model = model
        return bk
    raise ValueError(f"Bilinmeyen backend: {kind}")


def _settings_path(data_dir: str | Path) -> Path:
    return Path(data_dir) / "backend.json"


def load_saved(data_dir: str | Path) -> dict:
    try:
        return json.loads(_settings_path(data_dir).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_settings(data_dir: str | Path, settings: dict) -> None:
    p = _settings_path(data_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf-8")
