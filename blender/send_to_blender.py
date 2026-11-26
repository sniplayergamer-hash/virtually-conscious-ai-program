"""Client to send Python/bpy scripts to the live Blender SomaBridge (127.0.0.1:9876)."""
from __future__ import annotations

import json
import socket
import sys
from pathlib import Path

HOST = "127.0.0.1"
PORT = 9876


def run_in_blender(code: str, timeout: float = 45.0) -> dict:
    payload = json.dumps({"code": code}).encode("utf-8") + b"\n__END_SOMA_CMD__\n"
    with socket.create_connection((HOST, PORT), timeout=timeout) as sock:
        sock.sendall(payload)
        chunks = []
        while True:
            data = sock.recv(65536)
            if not data:
                break
            chunks.append(data)
    return json.loads(b"".join(chunks).decode("utf-8", "replace"))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: py send_to_blender.py <script.py>")
        sys.exit(1)
    src = Path(sys.argv[1]).read_text(encoding="utf-8")
    res = run_in_blender(src)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    if not res.get("ok"):
        sys.exit(1)
