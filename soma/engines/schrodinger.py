"""Schrödinger Engine — Superposed conversational stances collapsing on observation."""
from __future__ import annotations

from soma.engines.base import extract_affect, shannon_entropy
from soma.schemas import HomeostasisState, NeuralTelemetry, SchrodingerState


class SchrodingerEngine:
    """Holds 3 superposed response stances ('derin', 'neseli', 'sefkatli') and collapses on input."""

    def __init__(self) -> None:
        self.probs: dict[str, float] = {"derin": 0.34, "neseli": 0.33, "sefkatli": 0.33}
        self.last_collapsed: str = "sefkatli"

    def current_state(self) -> SchrodingerState:
        return SchrodingerState(
            probs=dict(self.probs),
            collapsed=self.last_collapsed,
            entropy=shannon_entropy(self.probs),
        )

    def collapse(
        self,
        user_text: str,
        telemetry: NeuralTelemetry,
        homeo: HomeostasisState,
    ) -> SchrodingerState:
        """Compute pre-collapse Shannon entropy and collapse to one stance from user tone + neural arousal."""
        affect = extract_affect(user_text)
        self.probs = {
            "derin": 0.25 + affect['depth'] * 0.9 + telemetry.inter_activity * 0.4 + homeo.curiosity * 0.3,
            "neseli": 0.25 + affect['playfulness'] * 0.9 + max(0.0, affect['valence']) * 0.4 + telemetry.firing_rate * 0.3,
            "sefkatli": 0.25 + affect['warmth'] * 0.9 + homeo.warmth * 0.4 + max(0.0, -affect['valence']) * 0.5
        }
        self.probs = {k: round(v / sum(self.probs.values()), 4) for k, v in self.probs.items()}
        entropy = shannon_entropy(self.probs)
        collapsed = max(self.probs, key=self.probs.get)
        self.last_collapsed = collapsed
        return SchrodingerState(probs=dict(self.probs), collapsed=collapsed, entropy=entropy)
