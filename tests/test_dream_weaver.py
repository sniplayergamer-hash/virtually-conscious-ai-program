"""Tests for DreamWeaverEngine."""
from __future__ import annotations

from soma.engines.dream_weaver import DreamWeaverEngine


class _FakeDreamStore:
    def __init__(self, initial_nodes=None) -> None:
        self._initial = list(initial_nodes or [])
        self.added: list[dict] = []

    def recent_dream_nodes(self, limit: int = 12) -> list[dict]:
        return self._initial[:limit]

    def add_dream_node(self, insight: str, question: str = "", source_turns=None) -> None:
        self.added.append({
            "insight": insight,
            "question": question,
            "source_turns": list(source_turns or []),
        })


def test_weave_truncates_memories_and_associations_and_persists() -> None:
    store = _FakeDreamStore()
    engine = DreamWeaverEngine(store=store)

    long_text = "x" * 90
    memories = [
        {"user": "ilk anı dışarıda kalmalı"},
        {"user": "ikinci anı"},
        {"user": "üçüncü anı"},
        {"user": long_text},
    ]
    associations = ["yıldız", "deniz", "ayna", "fazla_motif"]

    ep = engine.weave(memories, associations)

    assert len(ep["source_memories"]) == 3
    assert ep["source_memories"][0] == "ikinci anı"
    assert len(ep["source_memories"][2]) == 60
    assert ep["motifs"] == ["yıldız", "deniz", "ayna"]
    assert ep["seen"] is False
    assert "ikinci anı" in ep["narrative"]
    assert "yıldız" in ep["narrative"]
    assert len(store.added) == 1
    assert store.added[0] == {
        "insight": ep["narrative"],
        "question": "",
        "source_turns": [],
    }


def test_weave_empty_memories_uses_fallback_or_default() -> None:
    engine = DreamWeaverEngine()

    ep_fb = engine.weave([], [], fallback_insight="Sakin bir gece rüyası.")
    assert ep_fb["narrative"] == "Sakin bir gece rüyası."
    assert ep_fb["source_memories"] == []

    ep_def = engine.weave([], [])
    assert ep_def["narrative"]
    assert ep_def["seen"] is False


def test_hydrate_from_fake_store_and_timeline_cap() -> None:
    store = _FakeDreamStore([
        {"insight": "Eski rüya izi", "created_ts": 1234.5},
        {"insight": "Daha eski iz", "ts": 1000.0},
    ])
    engine = DreamWeaverEngine(store=store)

    tl = engine.timeline(limit=12)
    assert len(tl) == 2
    assert tl[0]["title"] == "Rüya İzi"
    assert tl[0]["narrative"] == "Eski rüya izi"
    assert tl[0]["ts"] == 1234.5
    assert tl[0]["seen"] is True
    assert engine.as_signal() is None

    for i in range(35):
        engine.record_episode(f"rüya {i}")
    assert len(engine.timeline(limit=50)) == 30


def test_record_episode_as_signal_and_snapshot() -> None:
    engine = DreamWeaverEngine()
    assert engine.as_signal() is None
    assert engine.snapshot() == {"count": 0, "latest": None, "timeline": []}

    long_insight = "Derin bir yankı " + ("a" * 180)
    ep = engine.record_episode(
        insight=long_insight,
        question="Neden?",
        source_memories=["anı-1"],
        motifs=["ayna"],
    )
    assert ep["seen"] is False

    sig = engine.as_signal()
    assert sig is not None
    assert sig.source == "dasein"
    assert sig.tag == "ruya_tiyatro"
    assert sig.salience == 0.68
    assert sig.summary == f"Son rüya sahnesi: {ep['narrative'][:140]}"
    assert ep["seen"] is True

    # Second call returns None since latest episode is now seen
    assert engine.as_signal() is None

    snap = engine.snapshot()
    assert snap["count"] == 1
    assert snap["latest"] is ep
    assert len(snap["timeline"]) == 1
