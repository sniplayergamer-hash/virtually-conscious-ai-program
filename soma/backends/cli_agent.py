"""CLI agent backend: drives any non-interactive CLI (Gemini CLI, Antigravity `agy`, custom)."""
from __future__ import annotations

import asyncio
import codecs
import os
import shlex
import shutil
import subprocess
import tempfile
import threading

from .base import AbstractLLMBackend, ThinkStripper, TokenCb

PRESETS: dict[str, dict] = {
    # prompt goes through stdin (gemini appends stdin to the -p text)
    "gemini": {
        "label": "Gemini CLI",
        "argv": ["gemini", "-p", "Stdin'deki konuşmaya SOMA olarak cevap ver; sadece cevabı yaz."],
        "model_flag": "-m",
        "stdin": True,
        "models": ["varsayılan", "gemini-2.5-pro", "gemini-2.5-flash"],
    },
    # agy takes the prompt as the -p argument
    "antigravity": {
        "label": "Antigravity CLI (agy)",
        "argv": ["agy", "-p", "{prompt}"],
        "model_flag": "--model",
        "stdin": False,
        "models_cmd": ["agy", "models"],
        # pick a known-good model before falling back to whatever `agy models` lists first
        "preferred_models": ["gemini-4-neon-high", "gemini-4-neon-xhigh", "gemini-4-argon-high"],
    },
}

_PROMPT_CUT_MARK = "\n\n[... kısaltıldı ...]\n\n"


def _win_no_window_kwargs() -> dict:
    """Ensure child CLI processes and .cmd/.bat wrappers never flash a CMD window on Windows."""
    if os.name != "nt":
        return {}
    si = subprocess.STARTUPINFO()
    si.dwFlags |= getattr(subprocess, "STARTF_USESHOWWINDOW", 1)
    si.wShowWindow = 0  # SW_HIDE
    return {
        "creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
        "startupinfo": si,
    }


def flatten_messages(messages: list[dict[str, str]], max_chars: int | None = None) -> str:
    """Flatten the conversation for a CLI prompt.

    When `max_chars` is set the head (usually the system block) and the newest
    tail are kept, so long chats never overflow the Windows command line limit.
    """
    names = {"system": "SİSTEM", "user": "KULLANICI", "assistant": "SOMA"}
    blocks = [
        f"[{names.get(m.get('role', ''), m.get('role', '').upper())}]\n{m.get('content', '')}"
        for m in messages
    ]
    blocks.append("[SOMA]")
    text = "\n\n".join(blocks)
    if max_chars and len(text) > max_chars:
        head_keep = 0
        if messages and messages[0].get("role") == "system":
            head_keep = min(len(blocks[0]) + 2, max_chars // 4)
        budget = max_chars - head_keep - len(_PROMPT_CUT_MARK)
        tail = text[-budget:] if budget > 0 else ""
        text = text[:head_keep] + _PROMPT_CUT_MARK + tail
    return text


class CLIAgentBackend(AbstractLLMBackend):
    kind = "cli"
    label = "CLI Agent"

    def __init__(
        self,
        argv: list[str],
        *,
        use_stdin: bool = True,
        model_flag: str = "",
        default_model: str = "",
        models: list[str] | None = None,
        models_cmd: list[str] | None = None,
        preferred_models: list[str] | None = None,
        label: str = "CLI Agent",
        timeout: float = 180.0,
        max_prompt_chars: int = 24000,
    ) -> None:
        super().__init__(default_model)
        self.argv = list(argv)
        self.use_stdin = use_stdin
        self.model_flag = model_flag
        self.static_models = models or []
        self.models_cmd = models_cmd
        self.preferred_models = preferred_models or []
        self.label = label
        self.timeout = timeout
        self.max_prompt_chars = max_prompt_chars

    @classmethod
    def from_preset(cls, name: str) -> "CLIAgentBackend":
        p = PRESETS[name]
        models = p.get("models") or []
        return cls(
            p["argv"], use_stdin=p["stdin"], model_flag=p.get("model_flag", ""),
            default_model=models[0] if models else "", models=models,
            models_cmd=p.get("models_cmd"), preferred_models=p.get("preferred_models"),
            label=p["label"],
        )

    def pick_model(self, models: list[str]) -> str:
        """Prefer a known-good model, else the backend's default choice."""
        for pref in self.preferred_models:
            if pref in models:
                return pref
        return super().pick_model(models)

    @classmethod
    def from_command_line(cls, command: str) -> "CLIAgentBackend":
        """Custom command. Use {prompt} to pass the prompt as an argument; otherwise stdin is used."""
        argv = shlex.split(command or "", posix=False)
        argv = [a[1:-1] if len(a) > 1 and a[0] == a[-1] and a[0] in "\"'" else a for a in argv]
        if not argv:
            raise ValueError("Boş CLI komutu")
        return cls(argv, use_stdin=not any("{prompt}" in a for a in argv), label="CLI: " + argv[0])

    def _resolve(self, argv: list[str]) -> list[str]:
        exe = shutil.which(argv[0])
        if not exe:
            raise RuntimeError(f"CLI bulunamadı: '{argv[0]}' (PATH'te yok)")
        # Bypass cmd.exe wrapper for npm-installed gemini.cmd on Windows
        if os.name == "nt" and exe.lower().endswith((".cmd", ".bat")):
            shim_dir = os.path.dirname(exe)
            gemini_js = os.path.join(shim_dir, "node_modules", "@google", "gemini-cli", "bundle", "gemini.js")
            node_exe = shutil.which("node")
            if os.path.basename(exe).lower().startswith("gemini.") and os.path.isfile(gemini_js) and node_exe:
                return [node_exe, gemini_js, *argv[1:]]
        return [exe, *argv[1:]]

    def _build(self, prompt: str) -> tuple[list[str], bytes | None]:
        argv = [a.replace("{prompt}", prompt) for a in self.argv]
        if self.model_flag and self.model and self.model != "varsayılan":
            argv += [self.model_flag, self.model]
        return self._resolve(argv), (prompt.encode("utf-8") if self.use_stdin else None)

    @staticmethod
    def _run_once(argv: list[str], timeout: float) -> str:
        p = subprocess.run(
            argv, capture_output=True, timeout=timeout, stdin=subprocess.DEVNULL,
            **_win_no_window_kwargs(),
        )
        return p.stdout.decode("utf-8", "replace")

    async def list_models(self) -> list[str]:
        if self.models_cmd:
            try:
                out = await asyncio.to_thread(self._run_once, self._resolve(self.models_cmd), 25.0)
                ids = [ln.split()[0] for ln in out.splitlines()
                       if ln.strip() and not ln.lower().startswith("fetching")]
                if ids:
                    return ids
            except Exception:
                pass
        return list(self.static_models)

    async def chat_stream(self, messages: list[dict[str, str]], on_token: TokenCb | None = None) -> str:
        prompt = flatten_messages(messages, max_chars=None if self.use_stdin else self.max_prompt_chars)
        argv, stdin_bytes = self._build(prompt)
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()
        err_box: list[str] = []
        proc_box: list[subprocess.Popen] = []

        def worker() -> None:
            try:
                env = {**os.environ, "NO_COLOR": "1", "PYTHONIOENCODING": "utf-8"}
                proc = subprocess.Popen(
                    argv,
                    stdin=subprocess.PIPE if stdin_bytes is not None else subprocess.DEVNULL,
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env,
                    cwd=tempfile.gettempdir(),  # keep agents out of the project tree
                    **_win_no_window_kwargs(),
                )
                proc_box.append(proc)
                if stdin_bytes is not None:
                    try:
                        proc.stdin.write(stdin_bytes)
                        proc.stdin.close()
                    except OSError:
                        pass
                err_thread = threading.Thread(
                    target=lambda: err_box.append(proc.stderr.read().decode("utf-8", "replace")),
                    daemon=True,
                )
                err_thread.start()
                dec = codecs.getincrementaldecoder("utf-8")("replace")
                while True:
                    chunk = proc.stdout.read1(256)
                    if not chunk:
                        break
                    loop.call_soon_threadsafe(queue.put_nowait, dec.decode(chunk))
                proc.wait()
                err_thread.join(timeout=2)
                if proc.returncode != 0:
                    tail = (err_box[0] if err_box else "").strip()[-400:]
                    loop.call_soon_threadsafe(
                        queue.put_nowait,
                        RuntimeError(f"{os.path.basename(argv[0])} çıkış kodu {proc.returncode}: {tail}"),
                    )
            except Exception as exc:  # noqa: BLE001
                loop.call_soon_threadsafe(queue.put_nowait, exc)
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        threading.Thread(target=worker, daemon=True).start()

        parts: list[str] = []
        strip = ThinkStripper()
        deadline = loop.time() + self.timeout
        try:
            while True:
                item = await asyncio.wait_for(queue.get(), timeout=max(1.0, deadline - loop.time()))
                if item is None:
                    break
                if isinstance(item, Exception):
                    raise item
                text = strip.feed(item)
                if text:
                    parts.append(text)
                    if on_token:
                        await on_token(text)
        except asyncio.TimeoutError:
            raise RuntimeError(f"CLI {self.timeout:.0f} sn içinde cevap vermedi")
        finally:
            if proc_box and proc_box[0].poll() is None:
                proc_box[0].kill()
        rest = strip.flush()
        if rest:
            parts.append(rest)
            if on_token:
                await on_token(rest)
        reply = "".join(parts).strip()
        if not reply:
            raise RuntimeError("CLI boş cevap döndürdü: " + (err_box[0] if err_box else "").strip()[-300:])
        return reply

