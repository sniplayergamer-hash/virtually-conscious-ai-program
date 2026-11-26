"""Godel Engine — Self-questioning, contradiction detection & epistemic humility filter."""
from __future__ import annotations

from soma.schemas import GodelState, NeuralTelemetry, SchrodingerState


class GodelEngine:
    """Audits internal certainty and reminds SOMA of its own epistemological boundaries."""

    def audit(
        self,
        telemetry: NeuralTelemetry,
        schrodinger: SchrodingerState,
        turn_count: int,
        *,
        conflict_belief: str = "",
        new_statement: str = "",
    ) -> GodelState:
        epistemic_humility = max(
            0.15,
            min(1.0, 0.35 + schrodinger.entropy * 0.45 + (0.15 if turn_count < 3 else 0.05) - telemetry.firing_rate * 0.1),
        )
        conflict_clean = (conflict_belief or "").strip()
        contradiction_detected = bool(conflict_clean)
        contradiction_note = ""
        if contradiction_detected:
            epistemic_humility = min(1.0, epistemic_humility + 0.18)
            contradiction_note = (
                f"Daha önce '{conflict_clean[:70]}' diye düşünüyordum; şimdi bunu yeniden sorguluyorum."
            )

        confidence_cap = max(0.2, min(0.95, 0.92 - epistemic_humility * 0.45))
        if contradiction_detected:
            self_doubt_note = contradiction_note
        elif epistemic_humility >= 0.7:
            self_doubt_note = "İçsel belirsizliğim yüksek; kesin konuşmak yerine dürüstçe sorgulamalıyım."
        else:
            self_doubt_note = f"Kendi sınırlarımın farkındayım (güven tavanı %{confidence_cap*100:.0f})."

        return GodelState(
            epistemic_humility=round(epistemic_humility, 4),
            self_doubt_note=self_doubt_note,
            confidence_cap=round(confidence_cap, 4),
            contradiction_detected=contradiction_detected,
            contradiction_note=contradiction_note,
        )
