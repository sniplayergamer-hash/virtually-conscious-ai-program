"""Tests for CuriosityQueue and GWT curiosity_signal integration."""
from __future__ import annotations

import time
from typing import Any

from soma.cognition import CognitiveCore, CuriosityQueue, WorkspaceSignal


class _FakeQuestStore:
    """In-memory fake matching LongTermMemoryStore's quest contract."""

    def __init__(self) -> None:
        self._next_id = 1
        self._quests: dict[int, dict[str, Any]] = {}

    def upsert_quest(self, topic: str, question: str, uncertainty: float) -> int:
        for q in self._quests.values():
            if q["topic"] == topic and q["status"] != "resolved":
                q["question"] = question
                q["uncertainty"] = max(q["uncertainty"], float(uncertainty))
                q["updated_ts"] = time.time()
                return q["id"]
        qid = self._next_id
        self._next_id += 1
        now = time.time()
        self._quests[qid] = {
            "id": qid,
            "topic": topic,
            "question": question,
            "uncertainty": float(uncertainty),
            "status": "open",
            "asked_count": 0,
            "answer": "",
            "created_ts": now,
            "updated_ts": now,
        }
        return qid

    def open_quests(self, limit: int = 5) -> list[dict[str, Any]]:
        rows = [dict(q) for q in self._quests.values() if q["status"] != "resolved"]
        rows.sort(key=lambda r: (-r["uncertainty"], r["id"]))
        return rows[:limit]

    def mark_quest_asked(self, quest_id: int) -> None:
        if quest_id in self._quests:
            self._quests[quest_id]["asked_count"] += 1
            self._quests[quest_id]["status"] = "asked"
            self._quests[quest_id]["updated_ts"] = time.time()

    def resolve_quest(self, quest_id: int, answer: str) -> None:
        if quest_id in self._quests:
            self._quests[quest_id]["status"] = "resolved"
            self._quests[quest_id]["answer"] = answer
            self._quests[quest_id]["updated_ts"] = time.time()

    def quest_stats(self) -> dict[str, int]:
        open_c = sum(1 for q in self._quests.values() if q["status"] != "resolved")
        res_c = sum(1 for q in self._quests.values() if q["status"] == "resolved")
        return {"open": open_c, "resolved": res_c}


class _BrokenStore:
    def __getattr__(self, name: str) -> Any:
        def _boom(*_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("store unavailable")
        return _boom


def test_observe_threshold_and_store_error_safety() -> None:
    store = _FakeQuestStore()
    cq = CuriosityQueue(store, threshold=0.45)

    assert cq.observe(active_concepts=["zaman"], epistemic_uncertainty=0.44) is None
    assert cq.observe(active_concepts=[], epistemic_uncertainty=0.80) is None

    created = cq.observe(active_concepts=["zaman", "hafıza"], epistemic_uncertainty=0.60)
    assert created is not None
    assert created["topic"] == "zaman"
    assert "'zaman' senin için gerçekten ne ifade ediyor?" == created["question"]
    assert cq.next_quest()["id"] == created["id"]

    broken = CuriosityQueue(_BrokenStore())
    assert broken.observe(active_concepts=["zaman"], epistemic_uncertainty=0.9) is None
    assert broken.next_quest() is None
    assert broken.as_signal() is None
    assert broken.snapshot() == {"quests": [], "stats": {"open": 0, "resolved": 0}, "pending_id": None}


def test_as_signal_salience_formula() -> None:
    store = _FakeQuestStore()
    cq = CuriosityQueue(store, threshold=0.45)
    assert cq.as_signal() is None

    cq.observe(active_concepts=["bilinç"], epistemic_uncertainty=0.60)
    sig = cq.as_signal()
    assert isinstance(sig, WorkspaceSignal)
    assert sig.source == "active_inference"
    assert sig.tag == "merak"
    assert "bilinç" in sig.summary
    assert abs(sig.salience - (0.5 + 0.35 * 0.60)) < 1e-6

    # Cap at 0.9 even at uncertainty=1.5
    cq.observe(active_concepts=["varoluş"], epistemic_uncertainty=1.5)
    sig_cap = cq.as_signal()
    assert sig_cap is not None and sig_cap.salience == 0.9


def test_mark_asked_and_resolve_from_reply_flow() -> None:
    store = _FakeQuestStore()
    cq = CuriosityQueue(store, threshold=0.45)
    q = cq.observe(active_concepts=["yalnızlık"], epistemic_uncertainty=0.70)
    assert q is not None

    cq.mark_asked(q["id"])
    assert cq.pending_id == q["id"]

    # Too short (< 8 chars) -> does not resolve, keeps pending_id
    assert cq.resolve_from_reply("  evet  ") is None
    assert cq.pending_id == q["id"]

    # Substantive reply -> resolves, clears pending_id, truncates to 300 chars
    long_reply = "x" * 350
    resolved = cq.resolve_from_reply(long_reply)
    assert resolved == {"id": q["id"], "topic": "yalnızlık", "answer": "x" * 300}
    assert cq.pending_id is None
    assert cq.snapshot()["stats"] == {"open": 0, "resolved": 1}


def test_broadcast_and_compile_includes_curiosity_signal_in_winners() -> None:
    core = CognitiveCore(max_workspace_winners=3)
    sig = WorkspaceSignal("active_inference", "merak", "Merak listende bekleyen soru: 'zaman'?", 0.85)
    moment = core.broadcast_and_compile(
        associations=[],
        recalled_memories=[],
        dream_insight="",
        open_question="",
        absence_note="",
        belief_tension="",
        desktop_category="",
        sensory_arousal_boost=0.0,
        curiosity=0.7,
        fatigue=0.1,
        warmth=0.6,
        epistemic_humility=0.5,
        contradiction_detected=False,
        idle_seconds=10.0,
        curiosity_signal=sig,
    )
    winners = core.workspace.last_broadcast
    assert any(w.tag == "merak" for w in winners)
    assert "Merak listende bekleyen soru" in moment
