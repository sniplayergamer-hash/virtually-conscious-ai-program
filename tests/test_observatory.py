import json
import sqlite3
from pathlib import Path

from fastapi.testclient import TestClient

import soma.server as server_mod
from soma.observatory import build_observatory_report
from soma.server import create_app


def _seed_observatory_dir(base: Path) -> None:
    db_path = base / "soma_state.db"
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            "CREATE TABLE episodes (id INTEGER PRIMARY KEY, turn INTEGER, user_text TEXT, reply_text TEXT, valence REAL, depth REAL, ts REAL)"
        )
        conn.execute(
            "CREATE TABLE dream_nodes (id INTEGER PRIMARY KEY, turn_start INTEGER, turn_end INTEGER, summary TEXT, insight TEXT, ts REAL)"
        )
        conn.execute(
            "CREATE TABLE curiosity_quests (id INTEGER PRIMARY KEY, topic TEXT, question TEXT, uncertainty REAL, status TEXT, asked_count INTEGER, answer TEXT, updated_ts REAL)"
        )
        conn.execute(
            "CREATE TABLE persona_snapshots (id INTEGER PRIMARY KEY, day_key TEXT, ts REAL, turn_count INTEGER, payload_json TEXT)"
        )

        long_user = "x" * 120
        conn.execute(
            "INSERT INTO episodes (turn, user_text, reply_text, valence, depth, ts) VALUES (?, ?, ?, ?, ?, ?)",
            (1, long_user, "reply", 0.4, 0.7, 100.0),
        )
        conn.execute(
            "INSERT INTO dream_nodes (turn_start, turn_end, summary, insight, ts) VALUES (?, ?, ?, ?, ?)",
            (1, 5, "summary-1", "insight-1", 200.0),
        )
        conn.execute(
            "INSERT INTO curiosity_quests (id, topic, question, uncertainty, status, asked_count, answer, updated_ts) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (1, "bilinc", "Neden ruya?", 0.65, "open", 1, "", 300.0),
        )
        conn.execute(
            "INSERT INTO persona_snapshots (day_key, ts, turn_count, payload_json) VALUES (?, ?, ?, ?)",
            ("2026-11-26", 400.0, 12, json.dumps({"mood": "sakin", "drift": 0.12})),
        )
        conn.commit()
    finally:
        conn.close()

    (base / "soma_plasticity.engrams.json").write_text(
        json.dumps([f"engram_{i}" for i in range(170)]),
        encoding="utf-8",
    )
    (base / "soma_state.json").write_text(
        json.dumps(
            {
                "turn_count": 12,
                "identity_drift": 0.18,
                "core_facts": {"kullanici_adi": "Mehmet"},
                "belief_ledger": [{"text": f"belief_{i}"} for i in range(30)],
            }
        ),
        encoding="utf-8",
    )


def test_build_observatory_report_from_files(tmp_path: Path):
    _seed_observatory_dir(tmp_path)

    rep = build_observatory_report(mind=None, data_dir=tmp_path)
    assert rep["ok"] is True
    assert rep["summary"] == {
        "turn_count": 12,
        "engram_count": 160,
        "dream_count": 1,
        "quest_count": 1,
        "identity_drift": 0.18,
        "honesty_score": None,
    }
    assert len(rep["episodes"]) == 1
    assert len(rep["episodes"][0]["user_preview"]) == 80
    assert rep["episodes"][0]["valence"] == 0.4
    assert rep["dreams"][0]["insight"] == "insight-1"
    assert rep["curiosity"][0]["topic"] == "bilinc"
    assert rep["persona_timeline"][0]["day_key"] == "2026-11-26"
    assert rep["persona_timeline"][0]["mood"] == "sakin"
    assert len(rep["engrams"]) == 160
    assert rep["engrams"][0] == "engram_10"
    assert len(rep["beliefs"]) == 25
    assert rep["beliefs"][0]["text"] == "belief_5"
    assert rep["core_facts"] == {"kullanici_adi": "Mehmet"}
    assert rep["live_neural"] is None


def test_observatory_endpoints(tmp_path: Path, monkeypatch):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    _seed_observatory_dir(data_dir)

    static_dir = tmp_path / "static"
    static_dir.mkdir()
    (static_dir / "observatory.html").write_text("<html><body>Observatory</body></html>", encoding="utf-8")
    monkeypatch.setattr(server_mod, "_STATIC_DIR", static_dir)

    app = create_app(data_dir=data_dir, max_neurons=100)
    with TestClient(app) as client:
        r_api = client.get("/api/observatory")
        assert r_api.status_code == 200
        body = r_api.json()
        assert body["ok"] is True
        for key in (
            "summary",
            "episodes",
            "persona_timeline",
            "engrams",
            "beliefs",
            "dreams",
            "curiosity",
            "live_neural",
        ):
            assert key in body
        assert body["summary"]["engram_count"] == 160
        assert body["summary"]["honesty_score"] == 1.0
        assert "telemetry" in body["live_neural"]
        assert "mortal" in body["live_neural"]
        assert "mirror_audit" in body["live_neural"]

        r_html = client.get("/observatory")
        assert r_html.status_code == 200
        assert "text/html" in r_html.headers["content-type"]
        assert "Observatory" in r_html.text
