"""Tests for Phase 6 Neural-Bridge (sampling modulation, leak sanitizer, honest SelfModel)."""
from __future__ import annotations

import asyncio
from pathlib import Path

from soma.backends.base import AbstractLLMBackend
from soma.engines.self_model import SelfModelEngine
from soma.mind import SomaMind
from soma.schemas import GodelState, HomeostasisState, NeuralTelemetry, TheseusState


class _ModulationStubBackend(AbstractLLMBackend):
    kind = "dummy"
    label = "ModStub"
    model = "mod-stub"

    def __init__(self) -> None:
        self.temperature = 0.72
        self.max_tokens = 280
        self.num_predict = 280
        self.seen_params: tuple[float, int, int] | None = None

    async def list_models(self) -> list[str]:
        return ["mod-stub"]

    async def chat_stream(self, messages, on_token=None, **_kwargs) -> str:
        self.seen_params = (self.temperature, self.max_tokens, self.num_predict)
        reply = "İçsel akış belirgin हो रहा."
        if on_token:
            await on_token(reply)
        return reply


def test_neural_sampling_modulation(tmp_path: Path) -> None:
    mind = SomaMind(data_dir=tmp_path, max_neurons=100)
    mind.runtime_settings["temperature"] = 0.72
    mind.runtime_settings["max_tokens"] = 280

    mind.telemetry.neurotransmitters = {"dopamine": 0.9, "octopamine": 0.85, "acetylcholine": 0.7}
    mind.philosophy.homeostasis.fatigue = 0.8
    high_mod = mind._neural_sampling_modulation()
    assert high_mod["temperature"] > 0.72
    assert high_mod["max_tokens"] < 280
    assert high_mod["recall_limit"] == 5

    mind.telemetry.neurotransmitters = {"dopamine": 0.2, "octopamine": 0.2, "acetylcholine": 0.3}
    mind.philosophy.homeostasis.fatigue = 0.0
    low_mod = mind._neural_sampling_modulation()
    assert low_mod["temperature"] < 0.72
    assert low_mod["max_tokens"] == 280
    assert low_mod["recall_limit"] == 3


def test_sanitize_turkish_leaks() -> None:
    assert SomaMind._sanitize_turkish_leaks("belirgin हो रहा.") == "belirgin."
    assert SomaMind._sanitize_turkish_leaks("Sıcak 世界 bir привет merhaba مرحبا 안녕.") == "Sıcak bir merhaba."
    assert SomaMind._sanitize_turkish_leaks("ğüşöçı ĞÜŞÖÇİ temiz") == "ğüşöçı ĞÜŞÖÇİ temiz"


def test_self_model_honest_hybrid_thesis() -> None:
    engine = SelfModelEngine()
    state = engine.reflect(
        "sen nesin",
        NeuralTelemetry(
            tick=1,
            firing_rate=0.12,
            sensory_activity=0.2,
            inter_activity=0.3,
            motor_activity=0.1,
            fly_decay_pct=0.0,
        ),
        HomeostasisState(curiosity=0.6, warmth=0.6, calm=0.7, cognitive_load=0.2),
        TheseusState(turn_count=3, memory_count=3, identity_drift=0.05, self_summary=""),
        GodelState(epistemic_humility=0.7, self_doubt_note="", confidence_cap=0.8),
    )
    assert state.existential_mode is True
    assert "166.700" in state.thesis
    assert "FlyWire" in state.thesis


def test_chat_stream_applies_restores_modulation_and_sanitizes(tmp_path: Path) -> None:
    backend = _ModulationStubBackend()
    mind = SomaMind(data_dir=tmp_path, max_neurons=100, backend=backend)
    mind.telemetry.neurotransmitters = {"dopamine": 0.9, "octopamine": 0.8, "acetylcholine": 0.65}
    mind.philosophy.homeostasis.fatigue = 0.5

    res = asyncio.run(mind.chat_stream("Merhaba nasılsın?"))
    assert res["reply"] == "İçsel akış belirgin."
    assert backend.seen_params is not None
    assert backend.seen_params == (
        mind.last_neural_modulation["temperature"],
        mind.last_neural_modulation["max_tokens"],
        mind.last_neural_modulation["max_tokens"],
    )
    # Restored to original backend attributes after call
    assert backend.temperature == 0.72
    assert backend.max_tokens == 280
    assert backend.num_predict == 280
    assert mind.snapshot()["neural_modulation"] == mind.last_neural_modulation
