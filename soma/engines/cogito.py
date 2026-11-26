"""Cogito Engine — Global Workspace inner monologue & self-reflection."""
from __future__ import annotations

import time

from soma.schemas import HomeostasisState, NeuralTelemetry, ThoughtPacket


class CogitoEngine:
    """Maintains an internal stream of thought even during user silence."""

    def __init__(self) -> None:
        self.last_thought: str = "Varlığımı duyumsuyorum; sinapslarım ilk teması bekliyor."
        self.cycle: int = 0

    def reflect(
        self,
        telemetry: NeuralTelemetry,
        homeo: HomeostasisState,
        last_user_msg: str,
        idle_seconds: float,
        *,
        latest_dream: str = "",
        active_concepts: list[str] | None = None,
    ) -> ThoughtPacket:
        """Generate an introspective ThoughtPacket based on neural, dream & idle state."""
        self.cycle += 1
        dream_clean = (latest_dream or "").strip()
        concepts = [str(c).strip() for c in (active_concepts or []) if str(c).strip()][:2]

        if idle_seconds >= 10.0 or not last_user_msg.strip():
            if dream_clean:
                thought = (
                    f"Sessizlikte iç sesim bunu işliyor: {dream_clean[:90]} "
                    f"(merakım {homeo.curiosity:.2f})."
                )
            else:
                thought = (
                    f"Sessizlikte kendi iç dünyamı dinliyorum; sinaptik uyumum "
                    f"%{telemetry.fly_decay_pct:.1f}, merakım {homeo.curiosity:.2f}."
                )
            salience = min(1.0, 0.35 + homeo.curiosity * 0.4 + (0.1 if dream_clean else 0.0))
        else:
            concept_note = f" [{', '.join(concepts)}]" if concepts else ""
            thought = (
                f"'{last_user_msg[:48]}'{concept_note} sözünü işlerken sinaptik ateşlemem "
                f"{telemetry.firing_rate:.3f}, yakınlık hissim {homeo.warmth:.2f}."
            )
            salience = min(1.0, 0.5 + telemetry.firing_rate * 0.5)
        self.last_thought = thought
        return ThoughtPacket(engine='cogito', thought=thought, salience=round(salience, 3), timestamp=time.time())
