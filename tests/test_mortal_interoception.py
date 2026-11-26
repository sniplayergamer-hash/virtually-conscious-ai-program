"""Tests for MortalInteroceptionEngine."""
from __future__ import annotations

from soma.engines.mortal_interoception import MortalInteroceptionEngine


def test_exhausted_rest_and_sampling_constraints() -> None:
    eng = MortalInteroceptionEngine()
    assert eng.mode == "balanced"
    assert eng.as_signal() is None

    for _ in range(12):
        eng.spend_turn_energy(firing_rate=1.0, token_count=1200)

    assert eng.metabolic_energy < 0.22
    assert eng.mode == "exhausted_rest"
    assert eng.sampling_constraints()["max_tokens_scale"] == 0.55

    sig = eng.as_signal()
    assert sig is not None
    assert sig.source == "mortal"
    assert sig.tag == "ic_duyum"
    assert "exhausted_rest" in sig.summary


def test_recover_from_dream_restores_energy_and_integrity() -> None:
    eng = MortalInteroceptionEngine()
    eng.metabolic_energy = 0.15
    eng.memory_integrity = 0.40
    eng._recompute()
    assert eng.mode == "exhausted_rest"

    snap = eng.recover_from_dream()
    assert snap["metabolic_energy"] == 0.4
    assert snap["memory_integrity"] == 0.52
    assert eng.mode == "balanced"


def test_contradiction_drops_memory_integrity_and_triggers_tension_protect() -> None:
    eng = MortalInteroceptionEngine()
    before = eng.memory_integrity
    eng.spend_turn_energy(contradiction=True)
    assert eng.memory_integrity < before

    for _ in range(4):
        eng.spend_turn_energy(contradiction=True)

    assert eng.memory_integrity < 0.45
    assert eng.mode == "tension_protect"
    assert eng.sampling_constraints()["temp_delta"] == -0.12
    assert eng.as_signal() is not None


def test_step_clamps_and_updates_epistemic_hunger() -> None:
    eng = MortalInteroceptionEngine()
    snap = eng.step(idle_seconds=65.0, uncertainty=1.0)
    assert 0.0 <= snap["metabolic_energy"] <= 1.0
    assert 0.0 <= snap["social_bond"] <= 1.0
    assert snap["epistemic_hunger"] > 0.40
    assert "hardware" in snap and {"cpu_pct", "ram_pct", "uptime_s"} <= set(snap["hardware"])
