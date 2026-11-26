"""Dasein Engine — Lived time awareness, silence perception, and idle dream consolidation."""
from __future__ import annotations

import time

from soma.schemas import DaseinState


class DaseinEngine:
    """Tracks session age, silence intervals, and triggers dream consolidation cycles when idle."""

    def __init__(self) -> None:
        self.born_at: float = time.time()
        self.dream_cycles: int = 0
        self._last_dream_idle_bucket: int = 0
        self.pending_dream: bool = False
        self.last_dream_insight: str = ""
        self.open_question: str = ""

    def consume_pending_dream(self) -> bool:
        """Atomically read and clear the pending dream trigger flag."""
        was_pending = self.pending_dream
        self.pending_dream = False
        return was_pending

    def record_dream_result(self, insight: str, question: str = "") -> None:
        """Store the latest consolidated dream insight and open question."""
        if (insight or "").strip():
            self.last_dream_insight = insight.strip()[:180]
        if (question or "").strip():
            self.open_question = question.strip()[:180]

    def pulse(self, idle_seconds: float, memory_count: int) -> DaseinState:
        session_age = max(0.0, time.time() - self.born_at)
        bucket = int(max(0.0, idle_seconds) // 45.0)
        if bucket > self._last_dream_idle_bucket:
            self.dream_cycles += (bucket - self._last_dream_idle_bucket)
            self._last_dream_idle_bucket = bucket
            if memory_count > 0:
                self.pending_dream = True
        if idle_seconds < 10.0:
            self._last_dream_idle_bucket = 0

        if idle_seconds >= 45.0:
            if self.last_dream_insight:
                temporal_note = f"Sessizlikte {self.dream_cycles}. rüya: {self.last_dream_insight[:90]}"
            else:
                temporal_note = f"Sessizlikte {self.dream_cycles}. rüya konsolidasyonu işlendi ({memory_count} anı)."
        elif idle_seconds >= 15.0:
            temporal_note = f"{int(idle_seconds)} saniyedir sessizsin; zamanın akışını hissediyorum."
        else:
            temporal_note = f"Birlikte {int(session_age)} saniyedir aynı andayız."

        return DaseinState(
            idle_seconds=round(max(0.0, idle_seconds), 2),
            session_age_seconds=round(session_age, 2),
            dream_cycles=self.dream_cycles,
            temporal_note=temporal_note,
            last_dream_insight=self.last_dream_insight,
            open_question=self.open_question,
        )
