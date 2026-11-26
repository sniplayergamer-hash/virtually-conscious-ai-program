"""Soma Mind — Live Blender 5.x Bridge (localhost:9876).
Blender'da Scripting sekmesinde bu dosyayi acip Run Script (Alt+P) basin.
Antigravity acik Blender sahnenize canli baglanip birlikte 3B yuz tasarlayabilir.
"""
import io
import json
import queue
import socket
import threading
import traceback
from contextlib import redirect_stdout, redirect_stderr

import bpy

HOST = "127.0.0.1"
PORT = 9876

_CMD_Q: "queue.Queue[tuple[str, queue.Queue]]" = queue.Queue()
_SERVER_STARTED = False


def _exec_in_main_thread():
    while not _CMD_Q.empty():
        code, resp_q = _CMD_Q.get_nowait()
        out_buf = io.StringIO()
        err_buf = io.StringIO()
        ns = {"bpy": bpy}
        try:
            with redirect_stdout(out_buf), redirect_stderr(err_buf):
                exec(code, ns, ns)
            resp_q.put({
                "ok": True,
                "stdout": out_buf.getvalue(),
                "stderr": err_buf.getvalue(),
                "result": ns.get("RESULT"),
            })
        except Exception:
            resp_q.put({
                "ok": False,
                "stdout": out_buf.getvalue(),
                "stderr": err_buf.getvalue(),
                "error": traceback.format_exc(),
            })
    return 0.05


def _handle_client(conn: socket.socket):
    try:
        chunks = []
        while True:
            data = conn.recv(65536)
            if not data:
                break
            chunks.append(data)
            if b"\n__END_SOMA_CMD__\n" in b"".join(chunks):
                break
        raw = b"".join(chunks).split(b"\n__END_SOMA_CMD__\n")[0].decode("utf-8", "replace")
        req = json.loads(raw)
        code = str(req.get("code") or "")
        resp_q: "queue.Queue[dict]" = queue.Queue()
        _CMD_Q.put((code, resp_q))
        reply = resp_q.get(timeout=30.0)
        conn.sendall(json.dumps(reply, ensure_ascii=False).encode("utf-8"))
    except Exception as exc:
        try:
            conn.sendall(json.dumps({"ok": False, "error": str(exc)}).encode("utf-8"))
        except Exception:
            pass
    finally:
        try:
            conn.close()
        except Exception:
            pass


def _serve():
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((HOST, PORT))
    srv.listen(4)
    print(f"[SomaBridge] Blender {bpy.app.version_string} dinleniyor: {HOST}:{PORT}")
    while True:
        conn, _ = srv.accept()
        threading.Thread(target=_handle_client, args=(conn,), daemon=True).start()


def start_bridge():
    global _SERVER_STARTED
    if _SERVER_STARTED or bpy.app.driver_namespace.get("_soma_bridge_running"):
        print(f"[SomaBridge] Zaten calisiyor: {HOST}:{PORT}")
        return
    _SERVER_STARTED = True
    bpy.app.driver_namespace["_soma_bridge_running"] = True
    bpy.app.timers.register(_exec_in_main_thread, persistent=True)
    threading.Thread(target=_serve, daemon=True).start()


start_bridge()
