"""Pure read-only Observatory data aggregator for Soma Mind."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any


def _read_json(path: Path) -> Any:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _read_sqlite(db_path: Path) -> dict[str, list[dict[str, Any]]]:
    data: dict[str, list[dict[str, Any]]] = {
        "episodes": [],
        "dreams": [],
        "curiosity": [],
        "persona_timeline": [],
    }
    if not db_path.is_file():
        return data

    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(str(db_path))
        try:
            rows = conn.execute(
                "SELECT turn, user_text, valence, depth, ts FROM episodes ORDER BY turn ASC"
            ).fetchall()
            data["episodes"] = [
                {
                    "turn": int(turn),
                    "user_preview": str(user_text or "")[:80],
                    "valence": float(valence or 0.0),
                    "depth": float(depth or 0.0),
                    "ts": float(ts or 0.0),
                }
                for turn, user_text, valence, depth, ts in rows[-200:]
            ]
        except sqlite3.Error:
            pass

        try:
            rows = conn.execute(
                "SELECT turn_start, turn_end, summary, insight, ts FROM dream_nodes ORDER BY id DESC LIMIT 25"
            ).fetchall()
            data["dreams"] = [
                {
                    "turn_start": int(turn_start),
                    "turn_end": int(turn_end),
                    "summary": str(summary or ""),
                    "insight": str(insight or ""),
                    "ts": float(ts or 0.0),
                }
                for turn_start, turn_end, summary, insight, ts in rows
            ]
        except sqlite3.Error:
            pass

        try:
            rows = conn.execute(
                "SELECT id, topic, question, uncertainty, status, asked_count, answer, updated_ts "
                "FROM curiosity_quests ORDER BY updated_ts DESC LIMIT 25"
            ).fetchall()
            data["curiosity"] = [
                {
                    "id": int(qid),
                    "topic": str(topic or ""),
                    "question": str(question or ""),
                    "uncertainty": float(uncertainty or 0.0),
                    "status": str(status or ""),
                    "asked_count": int(asked_count or 0),
                    "answer": str(answer or ""),
                    "updated_ts": float(updated_ts or 0.0),
                }
                for qid, topic, question, uncertainty, status, asked_count, answer, updated_ts in rows
            ]
        except sqlite3.Error:
            pass

        try:
            rows = conn.execute(
                "SELECT day_key, ts, turn_count, payload_json FROM persona_snapshots ORDER BY day_key ASC LIMIT 60"
            ).fetchall()
            timeline: list[dict[str, Any]] = []
            for day_key, ts, turn_count, payload_json in rows:
                extra: dict[str, Any] = {}
                if payload_json:
                    try:
                        parsed = json.loads(payload_json)
                        if isinstance(parsed, dict):
                            extra = parsed
                    except (TypeError, json.JSONDecodeError):
                        extra = {}
                timeline.append(
                    {
                        **extra,
                        "day_key": str(day_key),
                        "ts": float(ts or 0.0),
                        "turn_count": int(turn_count or 0),
                    }
                )
            data["persona_timeline"] = timeline
        except sqlite3.Error:
            pass
    except sqlite3.Error:
        pass
    finally:
        if conn is not None:
            conn.close()

    return data


def _extract_live_neural(mind: Any) -> dict[str, Any] | None:
    if mind is None:
        return None

    tel = getattr(mind, "telemetry", None)
    telemetry_out: dict[str, Any] = {}
    if tel is not None:
        raw_active = getattr(tel, "active_neurons", None)
        if raw_active is not None:
            active_neurons = int(raw_active)
        else:
            active_neurons = len(getattr(tel, "active_nodes", None) or [])
        telemetry_out = {
            "fly_decay_pct": float(getattr(tel, "fly_decay_pct", 0.0) or 0.0),
            "active_neurons": active_neurons,
            "neurotransmitters": dict(getattr(tel, "neurotransmitters", None) or {}),
            "cortex_activity": dict(getattr(tel, "cortex_activity", None) or {}),
        }

    mortal_eng = getattr(mind, "mortal", None)
    mortal_out = (
        mortal_eng.snapshot()
        if mortal_eng is not None and callable(getattr(mortal_eng, "snapshot", None))
        else None
    )

    mirror_eng = getattr(mind, "mirror_audit", None)
    mirror_out = (
        mirror_eng.snapshot()
        if mirror_eng is not None and callable(getattr(mirror_eng, "snapshot", None))
        else None
    )

    return {
        "telemetry": telemetry_out,
        "mortal": mortal_out,
        "mirror_audit": mirror_out,
    }


def build_observatory_report(mind: Any = None, data_dir: Path | None = None) -> dict[str, Any]:
    """Assemble a read-only Observatory snapshot from SQLite, JSON state files, and optional live mind."""
    if data_dir is not None:
        resolved_dir = Path(data_dir)
    elif mind is not None and getattr(mind, "data_dir", None) is not None:
        resolved_dir = Path(mind.data_dir)
    else:
        resolved_dir = Path(__file__).resolve().parent.parent / "data"

    db_data = _read_sqlite(resolved_dir / "soma_state.db")

    raw_engrams = _read_json(resolved_dir / "soma_plasticity.engrams.json")
    engrams = [str(item) for item in raw_engrams[-160:]] if isinstance(raw_engrams, list) else []

    raw_state = _read_json(resolved_dir / "soma_state.json")
    state = raw_state if isinstance(raw_state, dict) else {}

    raw_beliefs = state.get("belief_ledger", [])
    beliefs = (
        [b for b in raw_beliefs[-25:] if isinstance(b, dict)]
        if isinstance(raw_beliefs, list)
        else []
    )
    identity_drift = float(state.get("identity_drift", 0.0) or 0.0)
    turn_count = int(state.get("turn_count", 0) or 0)
    raw_facts = state.get("core_facts", {})
    core_facts = dict(raw_facts) if isinstance(raw_facts, dict) else {}

    live_neural = _extract_live_neural(mind)
    honesty_score: float | None = None
    if live_neural and isinstance(live_neural.get("mirror_audit"), dict):
        raw_honesty = live_neural["mirror_audit"].get("honesty_score")
        if raw_honesty is not None:
            honesty_score = float(raw_honesty)

    return {
        "ok": True,
        "summary": {
            "turn_count": turn_count,
            "engram_count": len(engrams),
            "dream_count": len(db_data["dreams"]),
            "quest_count": len(db_data["curiosity"]),
            "identity_drift": identity_drift,
            "honesty_score": honesty_score,
        },
        "episodes": db_data["episodes"],
        "persona_timeline": db_data["persona_timeline"],
        "engrams": engrams,
        "beliefs": beliefs,
        "core_facts": core_facts,
        "dreams": db_data["dreams"],
        "curiosity": db_data["curiosity"],
        "live_neural": live_neural,
    }
