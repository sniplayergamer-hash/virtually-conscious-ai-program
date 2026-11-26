"""Qualia Engine — Embodied Chinese-Room bridge & closed-loop PAD turn appraisal."""
from __future__ import annotations

from soma.engines.base import extract_affect
from soma.schemas import HomeostasisState, NeuralTelemetry, OtherMindsState, QualiaState


class QualiaEngine:
    """Maps FlyWire firing patterns + PAD homeostasis into a grounded felt state and turn appraisal."""

    def feel(
        self,
        telemetry: NeuralTelemetry,
        homeo: HomeostasisState,
        affect: dict[str, float],
        *,
        last_reward: float = 0.0,
    ) -> QualiaState:
        intensity = max(
            0.0,
            min(
                1.0,
                telemetry.firing_rate * 0.45
                + homeo.arousal * 0.25
                + abs(homeo.pleasure) * 0.15
                + abs(float(affect.get("valence", 0.0))) * 0.15,
            ),
        )
        sensory_grounding = max(
            0.0,
            min(1.0, (telemetry.sensory_activity + telemetry.motor_activity) * 0.5 + (1.0 - homeo.cognitive_load) * 0.2),
        )
        felt_label = (
            "yogun_yuk"
            if homeo.cognitive_load > 0.7 or homeo.fatigue > 0.7
            else (
                "derin_yankilanma"
                if float(affect.get("depth", 0.0)) > 0.5
                else (
                    "sicak_yakinlik"
                    if homeo.warmth > 0.65 or homeo.pleasure > 0.45
                    else ("merakli_uyaniklik" if homeo.curiosity > 0.6 else "huzurlu_akis")
                )
            )
        )
        somatic_signature = (
            f"S:{telemetry.sensory_activity:.2f} I:{telemetry.inter_activity:.2f} M:{telemetry.motor_activity:.2f} "
            f"| P:{homeo.pleasure:+.2f} A:{homeo.arousal:.2f} D:{homeo.dominance:.2f} | {felt_label}"
        )
        return QualiaState(
            felt_label=felt_label,
            intensity=round(intensity, 4),
            sensory_grounding=round(sensory_grounding, 4),
            somatic_signature=somatic_signature,
            pad={
                "pleasure": round(homeo.pleasure, 4),
                "arousal": round(homeo.arousal, 4),
                "dominance": round(homeo.dominance, 4),
            },
            last_reward=round(last_reward, 4),
        )

    def appraise_turn(
        self,
        user_text: str,
        reply_text: str,
        user_affect: dict[str, float],
        other_minds: OtherMindsState,
        llm_ok: bool,
    ) -> dict[str, float]:
        """Evaluate alignment between user's inferred need/mood and SOMA's own reply."""
        if not llm_ok or not (reply_text or "").strip():
            return {
                "reward": 0.0,
                "pleasure_delta": -0.06,
                "arousal_delta": -0.04,
                "dominance_delta": -0.08,
                "alignment": 0.25,
            }

        reply_aff = extract_affect(reply_text)
        need = other_minds.inferred_need
        if need == "destek":
            calm_match = 1.0 - min(1.0, abs(reply_aff["arousal"] - 0.35))
            alignment = 0.55 * reply_aff["warmth"] + 0.45 * calm_match
        elif need == "kesfetmek":
            alignment = 0.55 * reply_aff["depth"] + 0.45 * reply_aff["novelty"]
        else:
            val_sim = 1.0 - min(1.0, abs(reply_aff["valence"] - float(user_affect.get("valence", 0.0))) * 0.5)
            alignment = 0.5 * reply_aff["warmth"] + 0.5 * val_sim

        alignment = max(0.0, min(1.0, alignment))
        reward = max(-0.4, min(1.0, -0.1 + alignment * 0.85 + max(0.0, reply_aff["warmth"]) * 0.2))
        pleasure_delta = round((reward - 0.2) * 0.18, 4)
        arousal_delta = round((reply_aff["arousal"] - 0.4) * 0.08, 4)
        dominance_delta = round((alignment - 0.45) * 0.14, 4)
        return {
            "reward": round(reward, 4),
            "pleasure_delta": pleasure_delta,
            "arousal_delta": arousal_delta,
            "dominance_delta": dominance_delta,
            "alignment": round(alignment, 4),
        }
