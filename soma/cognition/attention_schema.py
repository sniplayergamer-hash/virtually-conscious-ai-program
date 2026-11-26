"""Attention Schema Theory (AST) — internal self-model predicting and auditing SOMA's own attention."""
from __future__ import annotations

from typing import Any

_CORTEX_LABELS_TR: dict[str, str] = {
    "concept_reservoir": "düşünce alanı",
    "working_memory": "odak belleği",
    "episodic_identity": "anı ve kimlik izi",
    "mirror_empathy": "empati yankısı",
    "creativity_hub": "hayal gücü",
    "prosody_expression": "ses ifadesi",
}


class AttentionSchema:
    """Predicts where SOMA's attention and affect will shift, then measures real prediction error."""

    def __init__(self) -> None:
        self.focus_target: str = "dingin varlık"
        self.focus_reason: str = "ortam sakin, zihin dinleme halinde"
        self.predicted_cortex: str = "working_memory"
        self.predicted_valence: float = 0.1
        self.actual_cortex: str = "working_memory"
        self.prediction_error: float = 0.0
        self.self_coherence: float = 0.85
        self.mirror_note: str = "İçsel odağım dengeli ve sakin."

    def predict_before_turn(
        self,
        user_text: str,
        affect: dict[str, float],
        active_concepts: list[str],
        fatigue: float = 0.1,
    ) -> dict[str, Any]:
        val = float(affect.get("valence", 0.0))
        depth = float(affect.get("depth", 0.2))
        warmth = float(affect.get("warmth", 0.4))
        novelty = float(affect.get("novelty", 0.2))

        if depth >= 0.55:
            self.predicted_cortex = "concept_reservoir"
            self.focus_reason = "sorunun derinliği düşünce alanımı öne çekti"
        elif abs(val) >= 0.35 or warmth >= 0.65:
            self.predicted_cortex = "mirror_empathy"
            self.focus_reason = "paylaşımındaki duygusal ton empati odağımı uyandırdı"
        elif novelty >= 0.55:
            self.predicted_cortex = "creativity_hub"
            self.focus_reason = "yeni bir iz hayal gücümü hareketlendirdi"
        else:
            self.predicted_cortex = "working_memory"
            self.focus_reason = "sohbetin akışını izlemek için odak belleğim önde"

        self.predicted_valence = round(max(-1.0, min(1.0, val * (1.0 - 0.25 * fatigue))), 3)
        if active_concepts:
            self.focus_target = ", ".join(active_concepts[:2])
        else:
            self.focus_target = (user_text or "sessiz temas").strip()[:36] or "sessiz temas"

        return self.snapshot()

    def reconcile_after_turn(
        self,
        actual_valence: float,
        cortex_activity: dict[str, float] | None,
    ) -> dict[str, Any]:
        cx = cortex_activity or {}
        if cx:
            self.actual_cortex = max(cx.items(), key=lambda kv: float(kv[1]))[0]
        val_err = min(1.0, abs(float(actual_valence) - self.predicted_valence))
        cx_err = 0.0 if self.actual_cortex == self.predicted_cortex else 0.35
        self.prediction_error = round(min(1.0, 0.65 * val_err + 0.35 * cx_err), 3)
        self.self_coherence = round(max(0.1, min(1.0, 0.75 * self.self_coherence + 0.25 * (1.0 - self.prediction_error))), 3)

        act_tr = _CORTEX_LABELS_TR.get(self.actual_cortex, self.actual_cortex)
        if self.prediction_error >= 0.42:
            self.mirror_note = f"Beklediğimden farklı bir yankı oluştu; odağım kendiliğinden {act_tr} yönüne kaydı."
        elif self.prediction_error >= 0.2:
            self.mirror_note = f"İçsel odağım hafifçe {act_tr} tarafına derinleşti."
        else:
            self.mirror_note = f"İç ritmim öngördüğümle uyumlu; odağım {act_tr} üzerinde berrak."
        return self.snapshot()

    def snapshot(self) -> dict[str, Any]:
        return {
            "focus_target": self.focus_target,
            "focus_reason": self.focus_reason,
            "predicted_cortex": _CORTEX_LABELS_TR.get(self.predicted_cortex, self.predicted_cortex),
            "actual_cortex": _CORTEX_LABELS_TR.get(self.actual_cortex, self.actual_cortex),
            "prediction_error": self.prediction_error,
            "self_coherence": self.self_coherence,
            "mirror_note": self.mirror_note,
        }
