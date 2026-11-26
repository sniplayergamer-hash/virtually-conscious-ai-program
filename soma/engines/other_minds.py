"""Other Minds Engine — Theory of Mind belief model tracking the user's mood and unspoken needs."""
from __future__ import annotations

from typing import Any

from soma.schemas import OtherMindsState

_MIRROR_PRESETS: dict[str, tuple[float, float, float, str]] = {
    "yorgun": (-0.12, -0.1, 0.12, "#a78bfa"),
    "neseli": (0.35, 0.15, 0.06, "#f59e0b"),
    "merakli": (0.12, 0.28, 0.14, "#38bdf8"),
    "dusunceli": (0.02, 0.12, -0.12, "#a78bfa"),
    "sakin": (0.1, 0.04, 0.0, "#10b981"),
}


class OtherMindsEngine:
    """Maintains an exponential moving belief state about the user's emotional state."""

    def __init__(self) -> None:
        self.user_valence: float = 0.1
        self.user_mood: str = "sakin"
        self.inferred_need: str = "sohbet"
        self.empathy_score: float = 0.65

    def state(self) -> OtherMindsState:
        return OtherMindsState(
            user_mood=self.user_mood,
            user_valence=round(self.user_valence, 4),
            inferred_need=self.inferred_need,
            empathy_score=round(self.empathy_score, 4),
        )

    def infer(self, user_text: str, affect: dict[str, float], idle_seconds: float) -> OtherMindsState:
        self.user_valence = max(-1.0, min(1.0, self.user_valence * 0.55 + float(affect.get('valence', 0.0)) * 0.45))
        if self.user_valence <= -0.25:
            self.user_mood = 'yorgun'
        elif float(affect.get('depth', 0.0)) >= 0.45:
            self.user_mood = 'dusunceli'
        elif self.user_valence >= 0.35:
            self.user_mood = 'neseli'
        elif float(affect.get('arousal', 0.0)) >= 0.5:
            self.user_mood = 'merakli'
        else:
            self.user_mood = 'sakin'
        self.inferred_need = 'destek' if self.user_mood == 'yorgun' else ('kesfetmek' if self.user_mood in ('dusunceli', 'merakli') else 'sohbet')
        self.empathy_score = max(0.2, min(1.0, 0.65 + (0.2 if self.user_mood == 'yorgun' else 0.05) + float(affect.get('warmth', 0.2)) * 0.2 - min(0.15, idle_seconds * 0.001)))
        return self.state()

    def infer_from_prosody(self, sensory: dict[str, Any]) -> dict[str, Any]:
        if float(sensory.get("freshness", 0.0) or 0.0) <= 0.05:
            return self.mirror_expression()
        voice_pitch = float(sensory.get("voice_pitch", 0.0) or 0.0)
        mic_energy = float(sensory.get("mic_energy", 0.0) or 0.0)
        pause_ratio = float(sensory.get("pause_ratio", 0.0) or 0.0)
        speech_rate = float(sensory.get("speech_rate", 0.0) or 0.0)
        prosody = voice_pitch * 0.45 + (mic_energy - 0.3) * 0.25 - pause_ratio * 0.35
        self.user_valence = max(-1.0, min(1.0, 0.85 * self.user_valence + 0.15 * prosody))
        if pause_ratio >= 0.6 or self.user_valence <= -0.25:
            self.user_mood = "yorgun"
        elif self.user_valence >= 0.35:
            self.user_mood = "neseli"
        elif speech_rate >= 0.65:
            self.user_mood = "merakli"
        else:
            self.user_mood = "sakin"
        return self.mirror_expression()

    def mirror_expression(self) -> dict[str, Any]:
        base_smile, base_brow, base_tilt, glow_tint = _MIRROR_PRESETS.get(
            self.user_mood, _MIRROR_PRESETS["sakin"]
        )
        smile = round(max(-0.2, min(0.45, base_smile + self.user_valence * 0.15)), 4)
        brow_lift = round(max(-0.2, min(0.35, base_brow + self.user_valence * 0.1)), 4)
        head_tilt = round(max(-0.18, min(0.18, base_tilt * (0.6 + 0.4 * self.empathy_score))), 4)
        intensity = round(max(0.0, min(0.45, self.empathy_score * 0.45)), 4)
        return {
            "mood": self.user_mood,
            "smile": smile,
            "brow_lift": brow_lift,
            "head_tilt": head_tilt,
            "glow_tint": glow_tint,
            "intensity": intensity,
        }
