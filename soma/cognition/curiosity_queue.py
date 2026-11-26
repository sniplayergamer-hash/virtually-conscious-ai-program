"""Active Inference driven CuriosityQueue — persists epistemic gaps and surfaces them via GWT."""
from __future__ import annotations

from typing import Any

from soma.cognition.global_workspace import WorkspaceSignal


class CuriosityQueue:
    """Bridges Active Inference epistemic uncertainty with persistent LongTermMemoryStore quests."""

    def __init__(self, store: Any, threshold: float = 0.28) -> None:
        self.store = store
        self.threshold = float(threshold)
        self.pending_id: int | None = None
        self.pending_topic: str = ""

    def observe(
        self,
        *,
        active_concepts: list[str],
        epistemic_uncertainty: float,
    ) -> dict[str, Any] | None:
        """Record a curiosity quest when epistemic uncertainty crosses threshold."""
        unc = float(epistemic_uncertainty)
        if unc < self.threshold or not active_concepts:
            return None
        topic = str(active_concepts[0]).strip()
        if not topic:
            return None
        question = f"'{topic}' senin için gerçekten ne ifade ediyor?"
        try:
            quest_id = self.store.upsert_quest(topic, question, unc)
        except Exception:  # noqa: BLE001
            return None
        return {
            "id": quest_id,
            "topic": topic,
            "question": question,
            "uncertainty": unc,
        }

    def next_quest(self) -> dict[str, Any] | None:
        """Return the highest-uncertainty open quest, or None."""
        try:
            items = self.store.open_quests(1)
            return dict(items[0]) if items else None
        except Exception:  # noqa: BLE001
            return None

    def as_signal(self) -> WorkspaceSignal | None:
        """Convert the top open quest into a GWT WorkspaceSignal candidate."""
        q = self.next_quest()
        if not q:
            return None
        try:
            salience = min(0.9, 0.5 + 0.35 * float(q["uncertainty"]))
            return WorkspaceSignal(
                "active_inference",
                "merak",
                f"Merak listende bekleyen soru: {q['question']}",
                salience,
            )
        except Exception:  # noqa: BLE001
            return None

    def mark_asked(self, quest_id: int) -> None:
        """Mark quest as asked in the store and track it (with its topic) as pending reply."""
        try:
            self.pending_topic = next(
                (str(q.get("topic", "")) for q in self.store.open_quests(50) or [] if q.get("id") == quest_id), ""
            )
            self.store.mark_quest_asked(quest_id)
            self.pending_id = quest_id
        except Exception:  # noqa: BLE001
            pass

    def resolve_from_reply(self, user_text: str) -> dict[str, Any] | None:
        """Resolve the pending asked quest if user_text is a substantive reply."""
        if self.pending_id is None:
            return None
        answer = (user_text or "").strip()
        if len(answer) < 8:
            return None
        answer = answer[:300]
        qid = self.pending_id
        try:
            self.store.resolve_quest(qid, answer)
            self.pending_id = None
            return {"id": qid, "topic": getattr(self, "pending_topic", ""), "answer": answer}
        except Exception:  # noqa: BLE001
            return None

    def snapshot(self) -> dict[str, Any]:
        """Return JSON-safe curiosity queue state."""
        try:
            return {
                "quests": list(self.store.open_quests(3) or []),
                "stats": dict(self.store.quest_stats() or {"open": 0, "resolved": 0}),
                "pending_id": self.pending_id,
            }
        except Exception:  # noqa: BLE001
            return {
                "quests": [],
                "stats": {"open": 0, "resolved": 0},
                "pending_id": self.pending_id,
            }
