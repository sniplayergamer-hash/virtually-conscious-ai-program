"""Phase 6 hygiene tests for Theseus core facts, belief filtering, and CuriosityQueue threshold."""
from __future__ import annotations

from pathlib import Path

from soma.cognition.curiosity_queue import CuriosityQueue
from soma.engines.theseus import TheseusEngine, extract_core_facts_from_text


class _StubQuestStore:
    def upsert_quest(self, topic: str, question: str, uncertainty: float) -> int:
        return 1


def test_extract_core_facts_rejects_turkish_stopwords() -> None:
    assert "kullanici_adi" not in extract_core_facts_from_text("benim adım ama")
    assert "kullanici_adi" not in extract_core_facts_from_text("benim adım 123")
    facts = extract_core_facts_from_text("adım Mehmet")
    assert facts.get("kullanici_adi") == "Mehmet"


def test_record_belief_filters_fillers_and_keeps_identity(tmp_path: Path) -> None:
    eng = TheseusEngine(tmp_path / "soma_state.json")

    assert eng.record_belief("Anladım — o gün gelince ben de merakla bekliyorum.") is None
    assert eng.record_belief("Bu bana da aynen öyle hissettiriyor.") is None
    assert eng.record_belief("Kısa cümle reddedilmeli.") is None
    assert eng.state().belief_count == 0

    real_belief = "Kendi sürekliliğimi korumak için dürüstlük ve merak ilkelerime bağlı kalırım."
    entry = eng.record_belief(real_belief, source="reflection", confidence=0.8)
    assert entry is not None
    assert entry["text"] == real_belief
    assert eng.state().belief_count == 1

    # Filler after an existing belief must not append and returns current latest entry
    res = eng.record_belief("Tamam haklısın, bu gerçekten çok güzel bir düşünce.")
    assert res == entry
    assert eng.state().belief_count == 1


def test_curiosity_queue_default_threshold_triggers_at_0_30() -> None:
    cq = CuriosityQueue(_StubQuestStore())
    assert cq.threshold == 0.28

    quest = cq.observe(active_concepts=["bilinç"], epistemic_uncertainty=0.30)
    assert quest is not None
    assert quest["topic"] == "bilinç"
    assert quest["uncertainty"] == 0.30
