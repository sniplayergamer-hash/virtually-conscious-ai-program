"""PyInstaller-compatible standalone launcher for Soma Mind."""
from __future__ import annotations

import os
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

import uvicorn


def _get_app_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def _wait_for_health(url: str, timeout: float = 30.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(0.25)
    return False


def main() -> None:
    app_dir = _get_app_dir()
    os.chdir(app_dir)
    (app_dir / "data").mkdir(exist_ok=True)

    import soma.server as srv

    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        srv._STATIC_DIR = Path(sys._MEIPASS) / "static"
    srv._BASE_DIR = app_dir
    app = srv.create_app(data_dir=app_dir / "data")

    thread = threading.Thread(
        target=uvicorn.run,
        args=(app,),
        kwargs={"host": "127.0.0.1", "port": 8090, "log_level": "warning"},
        daemon=True,
    )
    thread.start()

    if _wait_for_health("http://127.0.0.1:8090/api/health"):
        webbrowser.open("http://127.0.0.1:8090")

    try:
        while thread.is_alive():
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
