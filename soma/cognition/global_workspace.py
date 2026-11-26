"""Global Workspace Theory (GWT) Broadcaster — competitive salience gating for SomaMind."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any


@dataclass
class WorkspaceSignal:
    source: str
    tag: str
    summary: str
    salience: float

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["salience"] = round(float(self.salience), 3)
        return d


class GlobalWorkspace:
    """Collects competing internal signals and broadcasts only the top-K most salient items."""

    def __init__(self, max_winners: int = 3) -> None:
        self.max_winners = max(1, int(max_winners))
        self.last_broadcast: list[WorkspaceSignal] = []
        self.last_ranked: list[WorkspaceSignal] = []
        self.last_candidate_count: int = 0

    def compete(self, candidates: list[WorkspaceSignal]) -> list[WorkspaceSignal]:
        """Deduplicate by tag, sort by salience descending, and broadcast top-K winners."""
        self.last_candidate_count = len(candidates)
        best_by_tag: dict[str, WorkspaceSignal] = {}
        for sig in candidates:
            clean_sum = (sig.summary or "").strip()
            if not clean_sum:
                continue
            sal = max(0.0, min(1.0, float(sig.salience)))
            key = (sig.tag or sig.source).strip().lower()
            prev = best_by_tag.get(key)
            if prev is None or sal > prev.salience:
                best_by_tag[key] = WorkspaceSignal(
                    source=sig.source,
                    tag=key,
                    summary=clean_sum[:220],
                    salience=sal,
                )

        ranked = sorted(best_by_tag.values(), key=lambda s: (-s.salience, s.source))
        self.last_ranked = ranked
        self.last_broadcast = ranked[: self.max_winners]
        return list(self.last_broadcast)

    def snapshot(self) -> dict[str, Any]:
        return {
            "candidate_count": self.last_candidate_count,
            "winners": [w.to_dict() for w in self.last_broadcast],
        }
