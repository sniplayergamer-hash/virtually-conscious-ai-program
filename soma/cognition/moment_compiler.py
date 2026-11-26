"""ConsciousMomentCompiler — model-agnostic CoALA bridge turning cognitive state into a crisp Turkish moment."""
from __future__ import annotations

import collections
import time
from typing import Any

from soma.cognition.active_inference import ActiveInferenceEngine
from soma.cognition.attention_schema import AttentionSchema
from soma.cognition.global_workspace import GlobalWorkspace, WorkspaceSignal


class CognitiveCore:
    """Unified, model-agnostic cognitive core: GWT + AST + Active Inference + Moment Compiler."""

    def __init__(self, max_workspace_winners: int = 3) -> None:
        self.workspace = GlobalWorkspace(max_winners=max_workspace_winners)
        self.attention_schema = AttentionSchema()
        self.active_inference = ActiveInferenceEngine()
        self.last_moment_summary: str = ""
        self.traces: collections.deque[dict[str, Any]] = collections.deque(maxlen=50)

    def pre_turn(
        self,
        *,
        user_text: str,
        affect: dict[str, float],
        active_concepts: list[str],
        fatigue: float,
    ) -> dict[str, Any]:
        return self.attention_schema.predict_before_turn(
            user_text=user_text,
            affect=affect,
            active_concepts=active_concepts,
            fatigue=fatigue,
        )

    def broadcast_and_compile(
        self,
        *,
        associations: list[str],
        recalled_memories: list[dict[str, Any]],
        dream_insight: str,
        open_question: str,
        absence_note: str,
        belief_tension: str,
        desktop_category: str,
        sensory_arousal_boost: float,
        curiosity: float,
        fatigue: float,
        warmth: float,
        epistemic_humility: float,
        contradiction_detected: bool,
        idle_seconds: float,
        curiosity_signal: WorkspaceSignal | None = None,
        extra_signals: list[WorkspaceSignal] | None = None,
    ) -> str:
        """Run GWT competition + Active Inference evaluation and compile a compact model-agnostic moment."""
        candidates: list[WorkspaceSignal] = []

        if belief_tension:
            candidates.append(WorkspaceSignal("godel", "celiski", f"İçsel çelişki izi: {belief_tension}", 0.92))
        if absence_note:
            candidates.append(WorkspaceSignal("dasein", "zaman", absence_note, 0.84))
        if associations:
            candidates.append(
                WorkspaceSignal(
                    "flywire",
                    "cagrisim",
                    f"Zihninde kendiliğinden uyanan çağrışımlar: {', '.join(associations[:3])}",
                    0.78,
                )
            )
        if recalled_memories:
            top_mem = str(recalled_memories[0].get("user", "")).strip()[:100]
            if top_mem:
                candidates.append(
                    WorkspaceSignal("theseus", "ani", f"Önceki bir paylaşımdan yankı: '{top_mem}'", 0.74)
                )
        if dream_insight:
            candidates.append(
                WorkspaceSignal("dasein", "ruya", f"Sessizlikte damıttığın içgörü: {dream_insight}", 0.66)
            )
        if open_question:
            candidates.append(
                WorkspaceSignal("theseus", "soru", f"Aklında taşıdığın açık soru: {open_question}", 0.62)
            )
        if desktop_category:
            candidates.append(
                WorkspaceSignal("sensory", "ortam", f"Karşındaki kişinin şu anki odak alanı: {desktop_category}", 0.58)
            )
        if sensory_arousal_boost >= 0.05:
            candidates.append(
                WorkspaceSignal("sensory", "enerji", "Canlı ses ve varlık sinyallerinde artan bir enerji hissediyorsun.", 0.60)
            )
        if fatigue >= 0.65:
            candidates.append(
                WorkspaceSignal("homeostasis", "yorgunluk", "Zihinsel olarak biraz yorgunsun; kısa ve duru kal.", 0.86)
            )
        if curiosity_signal is not None:
            candidates.append(curiosity_signal)
        for sig in extra_signals or []:
            if sig is not None:
                candidates.append(sig)

        winners = self.workspace.compete(candidates)
        aif = self.active_inference.evaluate(
            prediction_error=self.attention_schema.prediction_error,
            curiosity=curiosity,
            fatigue=fatigue,
            warmth=warmth,
            epistemic_humility=epistemic_humility,
            contradiction_detected=contradiction_detected,
            has_open_question=bool(open_question),
            idle_seconds=idle_seconds,
        )

        lines = [
            "Şu Anki Bilinç Sahnen (Öncelikli İç Odak):",
            f"- Dikkat aynan: {self.attention_schema.focus_reason}. ({self.attention_schema.mirror_note})",
            f"- İçsel yönelimin: {aif['action_intent']}",
        ]
        for w in winners:
            lines.append(f"- {w.summary}")

        self.last_moment_summary = "\n".join(lines)
        return self.last_moment_summary

    def post_turn(
        self,
        *,
        actual_valence: float,
        cortex_activity: dict[str, float] | None,
        turn: int | None = None,
        user_text: str = "",
    ) -> dict[str, Any]:
        attention = self.attention_schema.reconcile_after_turn(
            actual_valence=actual_valence,
            cortex_activity=cortex_activity,
        )
        winners = self.workspace.last_broadcast
        winner_ids = {id(w) for w in winners}
        self.traces.append({
            "turn": int(turn) if turn is not None else (self.traces[-1]["turn"] + 1 if self.traces else 1),
            "ts": time.time(),
            "user_preview": (user_text or "").strip()[:80],
            "candidates": [
                {**c.to_dict(), "won": id(c) in winner_ids}
                for c in self.workspace.last_ranked
            ],
            "winners": [w.to_dict() for w in winners],
            "attention": attention,
            "active_inference": self.active_inference.snapshot(),
            "moment_summary": self.last_moment_summary,
        })
        return attention

    def list_traces(self, limit: int = 20) -> list[dict[str, Any]]:
        n = max(0, int(limit))
        out: list[dict[str, Any]] = []
        for tr in reversed(self.traces):
            if len(out) >= n:
                break
            out.append({
                "turn": tr["turn"],
                "ts": tr["ts"],
                "user_preview": tr["user_preview"],
                "winner_tags": [w["tag"] for w in tr["winners"]],
                "prediction_error": tr["attention"].get("prediction_error", 0.0),
                "policy": tr["active_inference"].get("selected_action", ""),
            })
        return out

    def get_trace(self, turn: int) -> dict[str, Any] | None:
        target = int(turn)
        for tr in reversed(self.traces):
            if tr["turn"] == target:
                return tr
        return None

    def snapshot(self) -> dict[str, Any]:
        return {
            "workspace": self.workspace.snapshot(),
            "attention_schema": self.attention_schema.snapshot(),
            "active_inference": self.active_inference.snapshot(),
            "moment_summary": self.last_moment_summary,
        }
