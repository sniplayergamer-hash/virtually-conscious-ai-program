from pathlib import Path

import numpy as np

from soma.brain import SomaBrain
from soma.connectome import load_connectome
from soma.schemas import BrainConfig, NeuralTelemetry


def test_brain_step_and_telemetry(tmp_path: Path):
    conn = load_connectome(tmp_path, max_neurons=100)
    cfg = BrainConfig(max_neurons=100, leak=0.85, threshold=0.9, stdp_rate=0.02)
    brain = SomaBrain(conn, cfg)

    tel = brain.step({"valence": 0.9, "arousal": 1.4, "novelty": 1.1, "silence": 0.0, "warmth": 0.8})
    assert isinstance(tel, NeuralTelemetry)
    assert tel.tick == 1
    assert 0.0 <= tel.firing_rate <= 1.0
    assert tel.sensory_activity > 0.0
    assert len(tel.active_nodes) <= 48
    assert len(tel.active_nodes) > 0
    assert tel.fly_decay_pct == 0.0


def test_brain_adapt_increases_fly_decay_and_updates_weights(tmp_path: Path):
    conn = load_connectome(tmp_path, max_neurons=80)
    brain = SomaBrain(conn, BrainConfig(max_neurons=80, threshold=0.6))

    for _ in range(5):
        t = brain.step({"valence": 1.0, "arousal": 1.5, "novelty": 1.0, "silence": 0.0, "warmth": 1.0})
    decay_before = t.fly_decay_pct

    new_decay = brain.adapt(reward=0.8, decay=0.1)
    assert new_decay > decay_before
    assert 0.0 < new_decay <= 100.0

    t2 = brain.step({"valence": 0.5, "arousal": 0.8, "novelty": 0.4, "silence": 0.1, "warmth": 0.6})
    assert t2.fly_decay_pct == new_decay
    assert np.isfinite(brain.weights.data).all()
