"""Homeostasis Engine — Embodied PAD affective drives & live procedural face parameters."""
from __future__ import annotations

import math

from soma.schemas import FaceState, HomeostasisState, NeuralTelemetry


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def _clamp_sym(value: float) -> float:
    return max(-1.0, min(1.0, value))


class HomeostasisEngine:
    """Maintains curiosity/warmth/calm/cognitive_load + PAD vector and maps them to FaceState."""

    def __init__(self) -> None:
        self.state = HomeostasisState(
            curiosity=0.6,
            warmth=0.65,
            calm=0.75,
            cognitive_load=0.15,
            pleasure=0.2,
            arousal=0.25,
            dominance=0.5,
            fatigue=0.1,
        )
        self._phase: float = 0.0

    def update(
        self,
        telemetry: NeuralTelemetry,
        idle_seconds: float,
        valence: float = 0.0,
        speaking: bool = False,
        *,
        arousal_input: float = 0.2,
        dominance_bias: float = 0.0,
        turn_count: int = 0,
    ) -> tuple[HomeostasisState, FaceState]:
        """Update homeostatic drives + PAD vector and compute live FaceState."""
        self._phase += 0.35
        alpha = 0.35

        target_curiosity = _clamp01(
            0.45 + telemetry.sensory_activity * 0.4 + min(0.25, idle_seconds * 0.005)
        )
        target_warmth = _clamp01(
            max(0.15, 0.55 + valence * 0.25 - min(0.2, idle_seconds * 0.002))
        )
        target_calm = _clamp01(max(0.1, 0.85 - telemetry.firing_rate * 0.45))
        target_load = _clamp01(telemetry.inter_activity * 0.65 + telemetry.firing_rate * 0.35)

        session_fatigue_floor = min(0.30, max(0, int(turn_count)) * 0.004) * max(
            0.15, 1.0 - min(0.85, idle_seconds / 1800.0)
        )
        load_fatigue = target_load * 0.45 * max(0.2, 1.0 - min(0.8, idle_seconds / 600.0))
        target_fatigue = _clamp01(max(session_fatigue_floor, load_fatigue))
        nt = telemetry.neurotransmitters or {}
        da = float(nt.get("dopamine", 0.35))
        ser = float(nt.get("serotonin", 0.35))
        target_pleasure = _clamp_sym(
            valence * 0.55
            + (target_warmth - 0.5) * 0.4
            + (da - 0.35) * 0.35
            + (ser - 0.35) * 0.25
            - target_fatigue * 0.25
        )
        target_arousal = _clamp01(
            0.15 + float(arousal_input) * 0.45 + telemetry.firing_rate * 0.4 - min(0.25, idle_seconds * 0.004)
        )
        target_dominance = _clamp01(
            0.45 + telemetry.motor_activity * 0.3 + float(dominance_bias) - target_load * 0.25
        )

        self.state = HomeostasisState(
            curiosity=round(self.state.curiosity * (1.0 - alpha) + target_curiosity * alpha, 4),
            warmth=round(self.state.warmth * (1.0 - alpha) + target_warmth * alpha, 4),
            calm=round(self.state.calm * (1.0 - alpha) + target_calm * alpha, 4),
            cognitive_load=round(self.state.cognitive_load * (1.0 - alpha) + target_load * alpha, 4),
            pleasure=round(self.state.pleasure * (1.0 - alpha) + target_pleasure * alpha, 4),
            arousal=round(self.state.arousal * (1.0 - alpha) + target_arousal * alpha, 4),
            dominance=round(self.state.dominance * (1.0 - alpha) + target_dominance * alpha, 4),
            fatigue=round(self.state.fatigue * (1.0 - alpha) + target_fatigue * alpha, 4),
        )

        blink = 1.0 if (int(self._phase * 10) % 37 == 0) else 0.0
        pupil = _clamp01(0.3 + self.state.arousal * 0.45 + self.state.curiosity * 0.25)
        brow = max(
            -1.0,
            min(
                1.0,
                (self.state.dominance - 0.5) * 0.6 + (self.state.curiosity - 0.5) * 0.5 - self.state.fatigue * 0.5,
            ),
        )
        smile = max(-0.5, min(1.0, self.state.pleasure * 0.75 + (self.state.warmth - 0.4) * 0.6))
        glow_hue = 185.0 + self.state.pleasure * 35.0 + self.state.warmth * 40.0 - self.state.arousal * 25.0
        energy = _clamp01(0.2 + self.state.arousal * 0.45 + telemetry.firing_rate * 0.35 - self.state.fatigue * 0.25)
        mouth_open = (0.25 + 0.45 * abs(math.sin(self._phase * 2.3))) if speaking else 0.0

        face = FaceState(
            blink=round(blink, 4),
            pupil=round(pupil, 4),
            brow=round(brow, 4),
            smile=round(smile, 4),
            glow_hue=round(glow_hue, 2),
            energy=round(energy, 4),
            mouth_open=round(mouth_open, 4),
        )
        return self.state.model_copy(), face

    def apply_appraisal(
        self,
        reward: float,
        pleasure_delta: float,
        arousal_delta: float,
        dominance_delta: float,
    ) -> HomeostasisState:
        """Apply closed-loop post-turn appraisal feedback to PAD and homeostatic drives."""
        s = self.state
        self.state = HomeostasisState(
            curiosity=round(_clamp01(s.curiosity + max(-0.08, reward * 0.08)), 4),
            warmth=round(_clamp01(s.warmth + reward * 0.1), 4),
            calm=round(_clamp01(s.calm + (0.04 if reward >= 0 else -0.05)), 4),
            cognitive_load=s.cognitive_load,
            pleasure=round(_clamp_sym(s.pleasure + pleasure_delta), 4),
            arousal=round(_clamp01(s.arousal + arousal_delta), 4),
            dominance=round(_clamp01(s.dominance + dominance_delta), 4),
            fatigue=round(_clamp01(s.fatigue + (0.015 if reward >= 0 else 0.04)), 4),
        )
        return self.state.model_copy()
