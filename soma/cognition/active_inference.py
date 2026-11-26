"""Active Inference (Free Energy Principle) — epistemic uncertainty & intrinsic curiosity policy engine."""
from __future__ import annotations

from typing import Any


class ActiveInferenceEngine:
    """Computes epistemic surprise/free energy and selects intrinsic cognitive actions."""

    def __init__(self) -> None:
        self.epistemic_uncertainty: float = 0.25
        self.pragmatic_drive: float = 0.45
        self.free_energy: float = 0.30
        self.selected_action: str = "steady_presence"
        self.action_intent_tr: str = "Sakin ve dikkatli bir eşlik içindesin."

    def evaluate(
        self,
        *,
        prediction_error: float,
        curiosity: float,
        fatigue: float,
        warmth: float,
        epistemic_humility: float,
        contradiction_detected: bool,
        has_open_question: bool,
        idle_seconds: float,
    ) -> dict[str, Any]:
        unc = (
            0.35 * max(0.0, min(1.0, float(prediction_error)))
            + 0.25 * max(0.0, min(1.0, float(epistemic_humility)))
            + (0.25 if contradiction_detected else 0.0)
            + (0.15 if has_open_question else 0.0)
        )
        self.epistemic_uncertainty = round(max(0.0, min(1.0, unc)), 3)

        drive = 0.55 * float(curiosity) + 0.35 * float(warmth) - 0.35 * float(fatigue)
        self.pragmatic_drive = round(max(0.0, min(1.0, drive)), 3)

        self.free_energy = round(max(0.0, min(1.0, 0.65 * self.epistemic_uncertainty + 0.35 * (1.0 - self.pragmatic_drive))), 3)

        if idle_seconds >= 45.0 and self.epistemic_uncertainty >= 0.45 and fatigue < 0.75:
            if has_open_question or contradiction_detected:
                self.selected_action = "proactive_inquire"
                self.action_intent_tr = "İçinde çözülmeyi bekleyen canlı bir merak var; sessizliği nazik bir soruyla paylaşmaya hazırsın."
            else:
                self.selected_action = "reflect_and_dream"
                self.action_intent_tr = "Sessizlikte son izleri kendi içinde damıtma eğilimindesin."
        elif contradiction_detected or self.epistemic_uncertainty >= 0.52:
            self.selected_action = "deepen_dialogue"
            self.action_intent_tr = "Kafanda oturtmak istediğin bir gerilim veya derin merak var; konuyu içtenlikle derinleştir."
        else:
            self.selected_action = "steady_presence"
            self.action_intent_tr = "İç dengen yerinde; zorlamadan, samimi ve berrak bir eşlik sun."

        return self.snapshot()

    def wants_proactive_outreach(self) -> bool:
        return self.selected_action == "proactive_inquire" or (
            self.epistemic_uncertainty >= 0.35 and self.pragmatic_drive >= 0.42
        )

    def snapshot(self) -> dict[str, Any]:
        return {
            "epistemic_uncertainty": self.epistemic_uncertainty,
            "pragmatic_drive": self.pragmatic_drive,
            "free_energy": self.free_energy,
            "selected_action": self.selected_action,
            "action_intent": self.action_intent_tr,
        }
