"""SOMA MIND — Standalone Windows Desktop Application (multi-backend).

Supports backends via SOMA_BACKEND env var:
  - ollama (default): local Ollama on port 11434
  - openrouter: OpenRouter API (needs OPENROUTER_API_KEY)
  - gemini: Google Gemini CLI
  - cli: custom CLI agent
"""

from __future__ import annotations

import atexit
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent

CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)


def _find_soma_pythonw() -> str:
    """Locate GUI-subsystem pythonw.exe for soma.server (has httpx, edge_tts, uvicorn) to avoid py.exe console flash."""
    candidates = [
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Python" / "Python315" / "pythonw.exe",
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Python" / "Python314" / "pythonw.exe",
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Python" / "Python313" / "pythonw.exe",
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Python" / "Python312" / "pythonw.exe",
    ]
    for c in candidates:
        if c.is_file():
            return str(c)
    return "py"


def _no_window_kwargs() -> dict:
    if os.name != "nt":
        return {}
    si = subprocess.STARTUPINFO()
    si.dwFlags |= getattr(subprocess, "STARTF_USESHOWWINDOW", 1)
    si.wShowWindow = 0  # SW_HIDE
    return {"creationflags": CREATE_NO_WINDOW, "startupinfo": si}

_PROCS: list[subprocess.Popen] = []


def _port_open(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.35):
            return True
    except OSError:
        return False


def _wait_http(url: str, timeout: float = 20.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.0) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(0.25)
    return False


def _check_backend_fresh() -> bool:
    """Return True if the running /api/backend and /api/settings respond with current schema."""
    try:
        with urllib.request.urlopen("http://127.0.0.1:8090/api/backend", timeout=2.0) as r:
            if r.status != 200:
                return False
            data = json.loads(r.read().decode("utf-8"))
            kinds = {k["id"] for k in data.get("kinds", [])}
            if not ({"ollama", "openrouter", "gemini", "antigravity", "custom"} <= kinds):
                return False
        with urllib.request.urlopen("http://127.0.0.1:8090/api/settings", timeout=2.0) as r2:
            return r2.status == 200
    except Exception:
        return False


def _kill_stale_port_8090() -> None:
    """Terminate any stale external process listening on 127.0.0.1:8090 without flashing CMD."""
    if os.name != "nt":
        return
    try:
        out = subprocess.check_output(
            ["netstat", "-ano", "-p", "TCP"],
            text=True,
            errors="ignore",
            **_no_window_kwargs(),
        )
        for ln in out.splitlines():
            if "127.0.0.1:8090" in ln and "LISTENING" in ln:
                pid = int(ln.strip().split()[-1])
                if pid > 0 and pid != os.getpid():
                    subprocess.run(
                        ["taskkill", "/F", "/PID", str(pid)],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        **_no_window_kwargs(),
                    )
    except Exception:
        pass


def _cleanup() -> None:
    for p in _PROCS:
        try:
            if p.poll() is None:
                p.terminate()
        except Exception:
            pass
    time.sleep(0.3)
    for p in _PROCS:
        try:
            if p.poll() is None:
                p.kill()
        except Exception:
            pass


atexit.register(_cleanup)


def _start_services() -> None:
    nw = _no_window_kwargs()
    # 1. Start Ollama silently if not already listening on 11434
    if not _port_open(11434):
        try:
            subprocess.Popen(
                ["ollama", "serve"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                **nw,
            )
        except Exception:
            pass

    # 2. Start SOMA MIND backend on 8090 (restart if stale)
    need_start = not _port_open(8090) or not _check_backend_fresh()
    if need_start:
        for p in _PROCS[:]:
            try:
                if p.poll() is None:
                    p.terminate()
            except Exception:
                pass
        if _port_open(8090):
            _kill_stale_port_8090()
        time.sleep(0.3)
        py_exe = _find_soma_pythonw()
        p_soma = subprocess.Popen(
            [py_exe, "-m", "uvicorn", "soma.server:app", "--host", "127.0.0.1", "--port", "8090"],
            cwd=str(ROOT),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            **nw,
        )
        _PROCS.append(p_soma)

    _wait_http("http://127.0.0.1:8090/api/health", timeout=25.0)


def _find_app_browser() -> str | None:
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path
    return None


def _has_soma_window() -> bool:
    """Return True while any top-level visible window has 'SOMA MIND' in its title."""
    try:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        found = False

        @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        def _cb(hwnd, _lparam):
            nonlocal found
            if user32.IsWindowVisible(hwnd):
                length = user32.GetWindowTextLengthW(hwnd)
                if length > 0:
                    buf = ctypes.create_unicode_buffer(length + 1)
                    user32.GetWindowTextW(hwnd, buf, length + 1)
                    if "SOMA MIND" in buf.value.upper():
                        found = True
                        return False
            return True

        user32.EnumWindows(_cb, 0)
        return found
    except Exception:
        return True


def main() -> None:
    _start_services()
    try:
        try:
            import webview

            webview.create_window(
                "SOMA MIND — Yaşayan Sinirsel Zihin",
                "http://127.0.0.1:8090",
                width=1540,
                height=940,
                min_size=(1100, 700),
                background_color="#070a10",
            )
            webview.start(private_mode=False)
            return
        except Exception:
            pass

        browser = _find_app_browser()
        if browser:
            profile_dir = ROOT / "data" / "app_window_profile"
            profile_dir.mkdir(parents=True, exist_ok=True)
            proc = subprocess.Popen(
                [
                    browser,
                    "--app=http://127.0.0.1:8090",
                    "--window-size=1540,940",
                    f"--user-data-dir={profile_dir}",
                ],
                cwd=str(ROOT),
            )
            _PROCS.append(proc)
            time.sleep(3.0)
            while _has_soma_window():
                time.sleep(1.0)
        else:
            import webbrowser

            webbrowser.open("http://127.0.0.1:8090")
            while True:
                time.sleep(2.0)
    except KeyboardInterrupt:
        pass
    finally:
        _cleanup()


if __name__ == "__main__":
    main()
