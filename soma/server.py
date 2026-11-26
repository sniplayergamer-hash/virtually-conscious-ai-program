"""FastAPI & WebSocket server for Soma Mind — pluggable LLM backends."""
from __future__ import annotations

import asyncio
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from soma.backends import KINDS, AbstractLLMBackend, create_backend, load_dotenv, load_saved, save_settings
from soma.mind import DEFAULT_RUNTIME_SETTINGS, SomaMind
from soma.observatory import build_observatory_report

_BASE_DIR = Path(__file__).resolve().parent.parent
_STATIC_DIR = _BASE_DIR / "static"


class ChatRequest(BaseModel):
    message: str
    model: str | None = None


class TtsRequest(BaseModel):
    text: str
    voice: str = "tr-TR-EmelNeural"
    rate: str = "-5%"
    pitch: str = "-3Hz"


class BackendRequest(BaseModel):
    kind: str = "ollama"
    model: str = ""
    api_key: str = ""
    command: str = ""


class SettingsUpdateRequest(BaseModel):
    kind: str | None = None
    model: str | None = None
    api_key: str | None = None
    command: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    num_ctx: int | None = None
    history_turns: int | None = None
    custom_persona: str | None = None
    ollama_url: str | None = None
    tts_enabled: bool | None = None
    tts_voice: str | None = None
    tts_rate_pct: int | None = None
    tts_pitch_hz: int | None = None
    portrait_zoom: float | None = None
    face_motion_scale: float | None = None
    lip_sync_scale: float | None = None
    blink_interval_s: float | None = None
    base_smile: float | None = None
    eye_follow_mouse: bool | None = None
    tick_hz: int | None = None
    plasticity_rate: float | None = None
    forced_stance: str | None = None
    proactive_enabled: bool | None = None
    proactive_idle_s: int | None = None
    auto_audit_enabled: bool | None = None
    auto_audit_every_turns: int | None = None
    sensory_bridge_enabled: bool | None = None
    desktop_context_enabled: bool | None = None
    sensory_privacy_mode: str | None = None
    reset_defaults: bool = False


class MemoryResetRequest(BaseModel):
    clear_theseus: bool = False


class ExportChatRequest(BaseModel):
    markdown: str = ""
    messages: list[dict[str, str]] = []


class SensorySignalRequest(BaseModel):
    mic_energy: float | None = None
    speech_rate: float | None = None
    presence: float | None = None
    camera_valence: float | None = None
    camera_arousal: float | None = None
    desktop_title: str | None = None


class PersonaEraRequest(BaseModel):
    day_key: str | None = None


def create_app(
    data_dir: str | Path | None = None,
    max_neurons: int | None = 0,
    default_model: str = "gemma3:4b",
    backend: AbstractLLMBackend | None = None,
) -> FastAPI:
    """Create FastAPI app with an isolated SomaMind instance.

    Backend priority: explicit `backend` arg > data/backend.json (saved from UI) >
    SOMA_BACKEND env / .env > Ollama.
    """
    resolved_data = Path(data_dir) if data_dir is not None else (_BASE_DIR / "data")
    load_dotenv(_BASE_DIR / ".env")
    mind_holder: dict[str, SomaMind] = {}
    cfg: dict[str, str] = {"kind": "ollama", "api_key": "", "command": ""}

    def _initial_backend() -> AbstractLLMBackend:
        saved = load_saved(resolved_data)
        kind = saved.get("kind") or os.environ.get("SOMA_BACKEND", "ollama")
        cfg["api_key"] = saved.get("api_key") or os.environ.get("OPENROUTER_API_KEY", "")
        cfg["command"] = saved.get("command") or os.environ.get("SOMA_CLI_CMD", "")
        try:
            bk = create_backend(kind, model=saved.get("model", ""),
                                api_key=cfg["api_key"], command=cfg["command"])
            cfg["kind"] = kind
            return bk
        except Exception:
            cfg["kind"] = "ollama"
            return create_backend("ollama", model=default_model)

    def get_mind() -> SomaMind:
        if "mind" not in mind_holder:
            saved = load_saved(resolved_data)
            bk = backend or _initial_backend()
            if backend is not None:
                cfg["kind"] = getattr(backend, "kind", "custom")
            m = SomaMind(
                data_dir=resolved_data,
                max_neurons=max_neurons,
                backend=bk,
                default_model=bk.model or default_model,
            )
            saved_rt = saved.get("settings") if isinstance(saved.get("settings"), dict) else saved
            m.update_runtime_settings(saved_rt)
            mind_holder["mind"] = m
            app.state.mind = m
        return mind_holder["mind"]

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        get_mind()
        yield

    app = FastAPI(title="Soma Mind", version="0.1.0", lifespan=lifespan)
    if _STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(_STATIC_DIR), check_dir=True), name="static")

    @app.middleware("http")
    async def add_no_cache(request, call_next):
        response = await call_next(request)
        if request.url.path.startswith("/static/") or request.url.path in ("/", "/observatory"):
            response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
        return response

    @app.get("/")
    async def index():
        html_path = _STATIC_DIR / "index.html"
        if html_path.exists():
            return FileResponse(html_path)
        return JSONResponse({"status": "Soma Mind backend ready; static/index.html pending."})

    @app.get("/observatory")
    async def observatory_page():
        html_path = _STATIC_DIR / "observatory.html"
        if html_path.exists():
            return FileResponse(html_path)
        return JSONResponse({"status": "Observatory UI pending; static/observatory.html not found."}, status_code=404)

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        mind = get_mind()
        return {
            "ok": True,
            "source": mind.source,
            "model": mind.model,
            "neurons": mind.brain.n,
            "synapses": int(mind.brain.weights.nnz),
        }

    def _backend_info(mind: SomaMind) -> dict[str, Any]:
        return {
            "kind": cfg["kind"],
            "label": getattr(mind.backend, "label", cfg["kind"]),
            "model": mind.model,
            "has_key": bool(cfg["api_key"]),
            "command": cfg["command"],
            "last_error": mind.last_llm_error,
            "kinds": [{"id": k, "label": lbl} for k, lbl in KINDS],
        }

    def _persist_all(mind: SomaMind, typed_api_key: str = "") -> None:
        prev = load_saved(resolved_data)
        live_bk_key = getattr(mind.backend, "api_key", "") if mind.backend is not None else ""
        saved_key = typed_api_key.strip() or live_bk_key or cfg["api_key"] or prev.get("api_key", "")
        if saved_key:
            cfg["api_key"] = saved_key
        try:
            save_settings(
                resolved_data,
                {
                    "kind": cfg["kind"],
                    "model": mind.model,
                    "api_key": saved_key,
                    "command": cfg["command"],
                    "settings": mind.runtime_settings,
                },
            )
        except OSError:
            pass

    @app.get("/api/backend")
    async def get_backend() -> dict[str, Any]:
        return _backend_info(get_mind())

    @app.post("/api/backend")
    async def switch_backend(req: BackendRequest):
        mind = get_mind()
        key = req.api_key.strip() or cfg["api_key"]
        command = req.command.strip() or cfg["command"]
        explicit_model = req.model.strip()
        try:
            new_bk = create_backend(
                req.kind,
                model=explicit_model,
                api_key=key,
                command=command,
                ollama_url=str(mind.runtime_settings.get("ollama_url") or ""),
                temperature=float(mind.runtime_settings.get("temperature", 0.72)),
                num_ctx=int(mind.runtime_settings.get("num_ctx", 4096)),
                max_tokens=int(mind.runtime_settings.get("max_tokens", 280)),
            )
        except Exception as exc:  # noqa: BLE001
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
        if req.kind == "openrouter" and not key:
            return JSONResponse({"ok": False, "error": "OpenRouter API anahtarı gerekli"}, status_code=400)
        models_ = await new_bk.list_models()
        if explicit_model:
            new_bk.model = explicit_model
        elif models_ and new_bk.model not in models_:
            new_bk.model = new_bk.pick_model(models_)
        mind.set_backend(new_bk, model=new_bk.model)
        cfg.update(kind=req.kind.lower(), api_key=key, command=command)
        _persist_all(mind, typed_api_key=req.api_key)
        return {"ok": True, **_backend_info(mind)}

    @app.get("/api/settings")
    async def get_settings() -> dict[str, Any]:
        mind = get_mind()
        return {
            "ok": True,
            "backend": _backend_info(mind),
            "settings": mind.runtime_settings,
            "defaults": DEFAULT_RUNTIME_SETTINGS,
        }

    @app.post("/api/settings")
    async def update_settings(req: SettingsUpdateRequest):
        mind = get_mind()
        if req.reset_defaults:
            mind.runtime_settings = dict(DEFAULT_RUNTIME_SETTINGS)
            mind._apply_settings_to_backend()
        else:
            payload = {k: v for k, v in req.model_dump().items() if v is not None and k not in ("kind", "model", "api_key", "command", "reset_defaults")}
            mind.update_runtime_settings(payload)

        target_kind = (req.kind or cfg["kind"]).strip().lower()
        target_model = (req.model if req.model is not None else mind.model).strip()
        need_bk_switch = (
            (req.kind is not None and target_kind != cfg["kind"])
            or (req.api_key is not None and req.api_key.strip())
            or (req.command is not None and req.command.strip() != cfg["command"])
        )
        if need_bk_switch:
            sw_res = await switch_backend(
                BackendRequest(
                    kind=target_kind,
                    model=target_model,
                    api_key=req.api_key or "",
                    command=req.command if req.command is not None else cfg["command"],
                )
            )
            if isinstance(sw_res, JSONResponse):
                return sw_res
        elif req.model is not None and target_model:
            mind.model = target_model
            if mind.backend is not None:
                mind.backend.model = target_model

        _persist_all(mind, typed_api_key=req.api_key or "")
        return {
            "ok": True,
            "backend": _backend_info(mind),
            "settings": mind.runtime_settings,
        }

    @app.post("/api/memory/reset")
    async def reset_memory(req: MemoryResetRequest):
        mind = get_mind()
        return mind.reset_memory(clear_theseus=bool(req.clear_theseus))

    @app.get("/api/memory/journal")
    async def memory_journal() -> dict[str, Any]:
        mind = get_mind()
        return {"ok": True, **mind.theseus.journal()}

    @app.get("/api/memory/search")
    async def memory_search(q: str = "", limit: int = 5) -> dict[str, Any]:
        mind = get_mind()
        hits = mind.theseus.recall(q, limit=max(1, min(10, int(limit))))
        return {"ok": True, "query": q, "count": len(hits), "results": hits}

    @app.post("/api/sensory")
    async def ingest_sensory(req: SensorySignalRequest) -> dict[str, Any]:
        mind = get_mind()
        if not mind.runtime_settings.get("sensory_bridge_enabled", True):
            return {"ok": False, "disabled": True, "sensory": mind.sensory_bridge.status()}
        st = mind.sensory_bridge.ingest(
            req.model_dump(),
            privacy_mode=str(mind.runtime_settings.get("sensory_privacy_mode", "audio_only")),
            desktop_enabled=bool(mind.runtime_settings.get("desktop_context_enabled", False)),
        )
        return {"ok": True, "sensory": st}

    @app.delete("/api/memory/belief/{index}")
    async def delete_belief(index: int):
        mind = get_mind()
        ok = mind.theseus.delete_belief(index)
        if not ok:
            return JSONResponse({"ok": False, "error": "belief index out of range"}, status_code=404)
        return {"ok": True, "belief_count": len(mind.theseus.belief_ledger)}

    @app.post("/api/dream")
    async def dream() -> dict[str, Any]:
        res = await get_mind().dream_consolidate(force=True)
        return {"ok": bool(res), "dream": res}

    @app.post("/api/proactive")
    async def proactive() -> dict[str, Any]:
        res = await get_mind().proactive_nudge(force=True)
        return {"ok": bool(res), "proactive": res}

    @app.post("/api/export_chat")
    async def export_chat(req: ExportChatRequest) -> dict[str, Any]:
        from datetime import datetime

        mind = get_mind()
        md = (req.markdown or "").strip()
        if not md:
            lines = ["# SOMA MIND Sohbet Kaydı", ""]
            if req.messages:
                for m in req.messages:
                    role = str(m.get("role", "Sistem")).strip()
                    text = str(m.get("text", "")).strip()
                    if text:
                        lines.append(f"> **[{role}]** {text}\n")
            elif mind.theseus.memories:
                for m in mind.theseus.memories:
                    u = str(m.get("user", "")).strip()
                    r = str(m.get("reply", "")).strip()
                    if u:
                        lines.append(f"> **[Kullanıcı]** {u}\n")
                    if r:
                        lines.append(f"> **[Soma]** {r}\n")
            md = "\n".join(lines).strip() + "\n"

        exp_dir = resolved_data / "exports"
        exp_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"soma_chat_{stamp}.md"
        out_path = exp_dir / filename
        out_path.write_text(md, encoding="utf-8")
        return {
            "ok": True,
            "filename": filename,
            "path": str(out_path),
            "markdown": md,
        }

    @app.post("/api/self_audit")
    async def self_audit() -> dict[str, Any]:
        mind = get_mind()
        return await mind.run_self_audit(force=True, trigger="manual")

    @app.get("/api/self_audit/latest")
    async def self_audit_latest() -> dict[str, Any]:
        mind = get_mind()
        latest = mind.self_audit.latest_report(resolved_data)
        return {
            "ok": bool(latest),
            "strong_backend": mind.is_strong_backend(),
            "report": latest,
        }

    @app.post("/api/backend/test")
    async def test_backend():
        """Send a tiny prompt through the active backend and report the real result."""
        mind = get_mind()
        try:
            out = await asyncio.wait_for(
                mind.backend.chat_stream([{"role": "user", "content": "Tek kelimeyle cevap ver: merhaba"}]),
                timeout=120,
            )
            _persist_all(mind)
            return {"ok": bool(out), "reply": out[:200]}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:400]}

    @app.get("/api/models")
    async def models() -> dict[str, Any]:
        mind = get_mind()
        available = await mind.list_models()
        return {"current": mind.model, "models": available}

    @app.get("/api/state")
    async def state() -> dict[str, Any]:
        mind = get_mind()
        return mind.snapshot()

    @app.get("/api/cognition")
    async def cognition_state() -> dict[str, Any]:
        mind = get_mind()
        return {"ok": True, **mind.cognition.snapshot()}

    @app.get("/api/cognition/traces")
    async def cognition_traces(limit: int = 20) -> dict[str, Any]:
        mind = get_mind()
        l = max(1, min(50, limit))
        return {"ok": True, "traces": mind.cognition.list_traces(l)}

    @app.get("/api/cognition/trace/{turn}")
    async def cognition_trace_detail(turn: int) -> dict[str, Any]:
        from fastapi import HTTPException
        mind = get_mind()
        t = mind.cognition.get_trace(turn)
        if t is None:
            raise HTTPException(status_code=404, detail="trace not found")
        return {"ok": True, "trace": t}

    @app.get("/api/curiosity")
    async def curiosity_state() -> dict[str, Any]:
        mind = get_mind()
        snap = mind.curiosity.snapshot()
        return {"ok": True, "quests": snap.get("quests", []), "stats": snap.get("stats", {})}

    @app.get("/api/dreams/timeline")
    async def dreams_timeline(limit: int = 12) -> dict[str, Any]:
        mind = get_mind()
        clamped = max(1, min(30, limit))
        return {
            "ok": True,
            "timeline": mind.dream_weaver.timeline(clamped),
            "latest": mind.dream_weaver.snapshot().get("latest"),
        }

    @app.post("/api/dreams/weave")
    async def dreams_weave() -> dict[str, Any]:
        mind = get_mind()
        ep = mind.dream_weaver.weave(mind.theseus.memories, list(mind.last_concepts))
        return {"ok": True, "episode": ep}

    @app.get("/api/persona/history")
    async def persona_history(limit: int = 30) -> dict[str, Any]:
        mind = get_mind()
        return {"ok": True, **mind.persona_history.snapshot()}

    @app.get("/api/persona/compare")
    async def persona_compare(a: int = 1, b: int = 0) -> dict[str, Any]:
        mind = get_mind()
        return {"ok": True, "diff": mind.persona_history.compare(a, b)}

    @app.post("/api/persona/era")
    async def persona_era(req: PersonaEraRequest) -> dict[str, Any]:
        mind = get_mind()
        return {"ok": True, **mind.persona_history.select_era(req.day_key)}

    @app.get("/api/mirror")
    async def mirror_expression() -> dict[str, Any]:
        mind = get_mind()
        return {"ok": True, "mirror": mind.other_minds.mirror_expression()}

    @app.get("/api/mortal")
    async def mortal_snapshot() -> dict[str, Any]:
        mind = get_mind()
        return {"ok": True, **mind.mortal.snapshot()}

    @app.get("/api/mirror/audit")
    async def mirror_audit_snapshot() -> dict[str, Any]:
        mind = get_mind()
        return {"ok": True, **mind.mirror_audit.snapshot()}

    @app.get("/api/observatory")
    async def observatory_report() -> dict[str, Any]:
        return build_observatory_report(get_mind())

    @app.post("/api/chat")
    async def chat(req: ChatRequest) -> dict[str, Any]:
        mind = get_mind()
        return await mind.chat(req.message, model=req.model)

    @app.post("/api/tts")
    async def tts(req: TtsRequest):
        clean_text = (req.text or "").strip()
        if not clean_text:
            return JSONResponse({"error": "empty text"}, status_code=400)
        try:
            import edge_tts

            comm = edge_tts.Communicate(
                clean_text[:1200],
                voice=req.voice,
                rate=req.rate,
                pitch=req.pitch,
            )
            chunks: list[bytes] = []
            async for item in comm.stream():
                if item.get("type") == "audio" and item.get("data"):
                    chunks.append(item["data"])
            return Response(content=b"".join(chunks), media_type="audio/mpeg")
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=503)

    @app.post("/api/tts_timed")
    async def tts_timed(req: TtsRequest):
        """Return base64 MP3 audio + exact millisecond Turkish WordBoundary timestamps for phoneme lip-sync."""
        clean_text = (req.text or "").strip()
        if not clean_text:
            return JSONResponse({"error": "empty text"}, status_code=400)
        try:
            import base64
            import edge_tts

            comm = edge_tts.Communicate(
                clean_text[:1200],
                voice=req.voice,
                rate=req.rate,
                pitch=req.pitch,
                boundary="WordBoundary",
            )
            chunks: list[bytes] = []
            words: list[dict[str, Any]] = []
            async for item in comm.stream():
                t = item.get("type")
                if t == "audio" and item.get("data"):
                    chunks.append(item["data"])
                elif t == "WordBoundary":
                    words.append({
                        "text": str(item.get("text", "")),
                        "start_ms": round(float(item.get("offset", 0)) / 10000.0, 1),
                        "duration_ms": round(float(item.get("duration", 0)) / 10000.0, 1),
                    })
            return {
                "audio_b64": base64.b64encode(b"".join(chunks)).decode("ascii"),
                "words": words,
            }
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=503)

    @app.websocket("/ws")
    async def websocket_endpoint(ws: WebSocket):
        await ws.accept()
        mind = get_mind()
        stop_event = asyncio.Event()
        dream_task: asyncio.Task | None = None
        proactive_task: asyncio.Task | None = None
        audit_task: asyncio.Task | None = None

        async def _run_dream():
            try:
                res = await mind.dream_consolidate()
                if res and not stop_event.is_set():
                    await ws.send_json({"type": "dream", "data": res})
            except Exception:
                pass

        async def _run_proactive():
            try:
                res = await mind.proactive_nudge()
                if res and not stop_event.is_set():
                    await ws.send_json({"type": "proactive", "data": res})
            except Exception:
                pass

        async def _run_auto_audit():
            try:
                res = await mind.run_self_audit(force=False, trigger="auto")
                if res and res.get("ok") and not stop_event.is_set():
                    await ws.send_json({"type": "self_audit", "data": res})
            except Exception:
                pass

        async def _streamer():
            nonlocal dream_task, proactive_task, audit_task
            try:
                await ws.send_json({"type": "state", "data": mind.snapshot()})
                while not stop_event.is_set():
                    hz = max(2, min(25, int(mind.runtime_settings.get("tick_hz", 10))))
                    await asyncio.sleep(1.0 / float(hz))
                    snap = mind.tick()
                    await ws.send_json({"type": "state", "data": snap})
                    if (
                        mind.dasein.pending_dream
                        and not mind._lock.locked()
                        and (dream_task is None or dream_task.done())
                    ):
                        dream_task = asyncio.create_task(_run_dream())
                    if (
                        mind.should_initiate_proactive()
                        and (proactive_task is None or proactive_task.done())
                    ):
                        proactive_task = asyncio.create_task(_run_proactive())
                    if (
                        mind.should_run_auto_audit()
                        and (audit_task is None or audit_task.done())
                    ):
                        audit_task = asyncio.create_task(_run_auto_audit())
            except Exception:
                stop_event.set()

        stream_task = asyncio.create_task(_streamer())
        try:
            while not stop_event.is_set():
                payload = await ws.receive_json()
                if isinstance(payload, dict) and payload.get("type") == "chat":
                    msg = str(payload.get("message", "")).strip()
                    mdl = payload.get("model")
                    if msg:
                        await ws.send_json({"type": "chat_start", "model": str(mdl) if mdl else mind.model})

                        async def _on_tok(delta: str) -> None:
                            await ws.send_json({"type": "chat_delta", "delta": delta})

                        async def _on_sent(sentence: str) -> None:
                            await ws.send_json({"type": "chat_sentence", "sentence": sentence})

                        result = await mind.chat_stream(
                            msg,
                            model=str(mdl) if mdl else None,
                            on_token=_on_tok,
                            on_sentence=_on_sent,
                        )
                        await ws.send_json({"type": "chat_reply", "data": result})
                elif isinstance(payload, dict) and payload.get("type") == "sensory":
                    if mind.runtime_settings.get("sensory_bridge_enabled", True):
                        st = mind.sensory_bridge.ingest(
                            payload.get("data") if isinstance(payload.get("data"), dict) else payload,
                            privacy_mode=str(mind.runtime_settings.get("sensory_privacy_mode", "audio_only")),
                            desktop_enabled=bool(mind.runtime_settings.get("desktop_context_enabled", False)),
                        )
                        await ws.send_json({"type": "sensory_ack", "data": st})
                elif isinstance(payload, dict) and payload.get("type") == "ping":
                    await ws.send_json({"type": "pong"})
        except WebSocketDisconnect:
            stop_event.set()
        except Exception:
            stop_event.set()
        finally:
            stop_event.set()
            stream_task.cancel()
            if dream_task is not None and not dream_task.done():
                dream_task.cancel()
            if proactive_task is not None and not proactive_task.done():
                proactive_task.cancel()
            if audit_task is not None and not audit_task.done():
                audit_task.cancel()

    return app


app = create_app()
