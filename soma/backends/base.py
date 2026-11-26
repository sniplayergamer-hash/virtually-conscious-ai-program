"""Abstract LLM backend + shared streaming helpers."""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable

TokenCb = Callable[[str], Awaitable[None]]


class ThinkStripper:
    """Streaming remover of <think>...</think> blocks (reasoning models)."""

    OPEN = "<think>"
    CLOSE = "</think>"

    def __init__(self) -> None:
        self.buf = ""
        self.inside = False

    def feed(self, text: str) -> str:
        self.buf += text
        out: list[str] = []
        while True:
            if self.inside:
                i = self.buf.find(self.CLOSE)
                if i < 0:
                    keep = len(self.CLOSE) - 1
                    self.buf = self.buf[-keep:]
                    break
                self.buf = self.buf[i + len(self.CLOSE):]
                self.inside = False
                continue
            i = self.buf.find(self.OPEN)
            if i >= 0:
                out.append(self.buf[:i])
                self.buf = self.buf[i + len(self.OPEN):]
                self.inside = True
                continue
            hold = 0
            for k in range(min(len(self.OPEN) - 1, len(self.buf)), 0, -1):
                if self.OPEN.startswith(self.buf[-k:]):
                    hold = k
                    break
            cut = len(self.buf) - hold
            out.append(self.buf[:cut])
            self.buf = self.buf[cut:]
            break
        return "".join(out)

    def flush(self) -> str:
        rest = "" if self.inside else self.buf
        self.buf = ""
        return rest


class AbstractLLMBackend(ABC):
    """Interface SomaMind uses for every LLM provider.

    chat_stream must RAISE on failure (never swallow) so the UI can show why.
    """

    kind: str = "base"
    label: str = "Base"

    def __init__(self, default_model: str = "") -> None:
        self.model = default_model

    @abstractmethod
    async def chat_stream(
        self, messages: list[dict[str, str]], on_token: TokenCb | None = None
    ) -> str:
        """Stream the reply; call `await on_token(delta)` per clean chunk; return full text."""

    @abstractmethod
    async def list_models(self) -> list[str]:
        """Return selectable model ids (may be empty)."""

    def pick_model(self, models: list[str]) -> str:
        """Default model when the current one is not in `models` (backends may override)."""
        return models[0]

    async def health_check(self) -> bool:
        try:
            return bool(await self.list_models())
        except Exception:
            return False
