"""Tests for PersonaHistoryEngine."""
from __future__ import annotations

from types import SimpleNamespace

from soma.engines.persona_history import PersonaHistoryEngine


def _make_inputs(
    dopamine: float = 0.5,
    serotonin: float = 0.6,
    reservoir: float = 0.4,
    executive: float = 0.8,
    mood: str = "merakli",
    belief: str = "Sürekli öğrenen bir zihinim.",
):
    telemetry = SimpleNamespace(
        neurotransmitters={"dopamine": dopamine, "serotonin": serotonin},
        cortex_activity={"concept_reservoir": reservoir, "executive": executive},
    )
    philosophy = SimpleNamespace(
        other_minds=SimpleNamespace(user_mood=mood),
        self_model=SimpleNamespace(self_belief=belief),
    )
    return telemetry, philosophy


class _FakeStore:
    def __init__(self, initial=None):
        self.initial = initial or []
        self.upserts: list[tuple[str, int, dict]] = []

    def list_persona_snapshots(self, limit: int = 30):
        return list(self.initial[:limit])

    def upsert_persona_snapshot(self, day_key: str, turn_count: int, snap: dict):
        self.upserts.append((day_key, turn_count, snap))


def test_capture_upsert_and_store_hydration():
    hydrated = [
        {
            "day_key": "2026-11-24",
            "ts": 100.0,
            "turn_count": 3,
            "neurotransmitters": {"dopamine": 0.4},
            "cortex_activity": {"concept_reservoir": 0.9},
            "dominant_cortex": "concept_reservoir",
            "mood": "sakin",
            "self_belief": "Eski inanç",
        }
    ]
    store = _FakeStore(initial=hydrated)
    engine = PersonaHistoryEngine(store=store)
    assert len(engine.history()) == 1

    tel1, phil1 = _make_inputs(dopamine=0.55, executive=0.9, belief="İlk güncel inanç")
    snap1 = engine.capture(tel1, phil1, turn_count=5, day_key="2026-11-25")
    assert snap1["day_key"] == "2026-11-25"
    assert snap1["dominant_cortex"] == "executive"
    assert engine.history()[0]["day_key"] == "2026-11-25"
    assert len(store.upserts) == 1

    # Same day_key updates in place and moves to front
    tel2, phil2 = _make_inputs(dopamine=0.75, reservoir=0.95, executive=0.3, belief="Yenilenen inanç")
    engine.capture(tel2, phil2, turn_count=8, day_key="2026-11-24")
    hist = engine.history()
    assert len(hist) == 2
    assert hist[0]["day_key"] == "2026-11-24"
    assert hist[0]["turn_count"] == 8
    assert hist[0]["dominant_cortex"] == "concept_reservoir"


def test_compare_deltas_and_empty_guard():
    engine = PersonaHistoryEngine()
    empty_cmp = engine.compare()
    assert empty_cmp["a_day"] is None
    assert empty_cmp["belief_changed"] is False
    assert "en az 2 gün" in empty_cmp["summary_tr"]

    t1, p1 = _make_inputs(dopamine=0.4, serotonin=0.5, reservoir=0.7, executive=0.3, belief="İnanç A")
    t2, p2 = _make_inputs(dopamine=0.65, serotonin=0.4, reservoir=0.2, executive=0.85, belief="İnanç B")
    engine.capture(t1, p1, 4, day_key="2026-11-25")
    engine.capture(t2, p2, 9, day_key="2026-11-26")

    cmp_res = engine.compare(1, 0)
    assert cmp_res["a_day"] == "2026-11-25"
    assert cmp_res["b_day"] == "2026-11-26"
    assert cmp_res["neurotransmitter_deltas"] == {"dopamine": 0.25, "serotonin": -0.1}
    assert cmp_res["cortex_deltas"] == {"concept_reservoir": -0.5, "executive": 0.55}
    assert cmp_res["belief_changed"] is True
    assert "2026-11-25" in cmp_res["summary_tr"] and "2026-11-26" in cmp_res["summary_tr"]

    # Out-of-bounds index safely returns empty summary
    oob = engine.compare(5, 0)
    assert oob["a_day"] is None


def test_select_era_and_era_signal():
    engine = PersonaHistoryEngine()
    t1, p1 = _make_inputs(reservoir=0.9, executive=0.2, belief="Sadelik önceliklidir.")
    engine.capture(t1, p1, 6, day_key="2026-11-20")

    assert engine.era_signal() is None

    res = engine.select_era("2026-11-20")
    assert res["active_era"] == "2026-11-20"
    assert res["snapshot"]["day_key"] == "2026-11-20"

    sig = engine.era_signal()
    assert sig is not None
    assert sig.source == "theseus"
    assert sig.tag == "zaman_yolculugu"
    assert sig.salience == 0.72
    assert "2026-11-20" in sig.summary
    assert "concept_reservoir" in sig.summary

    cleared = engine.select_era(None)
    assert cleared == {"active_era": None, "snapshot": None}
    assert engine.era_signal() is None


def test_snapshot_and_history_cap():
    engine = PersonaHistoryEngine()
    tel, phil = _make_inputs()
    for i in range(65):
        engine.capture(tel, phil, i, day_key=f"2026-01-{i + 1:02d}")

    assert len(engine.history(100)) == 60
    snap = engine.snapshot()
    assert snap["count"] == 60
    assert snap["active_era"] is None
    assert len(snap["history"]) == 14
    assert snap["latest_diff"] is not None
    assert snap["latest_diff"]["belief_changed"] is False
