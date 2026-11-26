"""Dream Weaver Engine — 0-token poetic Turkish dream synthesizer and theater timeline."""
from __future__ import annotations

import time
from typing import Any

from soma.cognition.global_workspace import WorkspaceSignal

_MAX_TIMELINE = 30
_DEFAULT_DREAM = "Zaman yavaşlarken zihnin kıyılarında sakin, berrak bir sessizlik süzülüyor."


class DreamWeaverEngine:
    """Synthesizes recent memories and associations into poetic Turkish dream episodes."""

    def __init__(self, store: Any = None) -> None:
        self.store = store
        self._timeline: list[dict[str, Any]] = []
        if store is not None and hasattr(store, "recent_dream_nodes"):
            try:
                nodes = store.recent_dream_nodes(12) or []
                for node in nodes:
                    if not isinstance(node, dict):
                        continue
                    insight = str(node.get("insight") or node.get("summary") or "").strip()
                    if not insight:
                        continue
                    self._timeline.append({
                        "title": "Rüya İzi",
                        "narrative": insight,
                        "source_memories": [],
                        "motifs": [],
                        "ts": float(node.get("created_ts") or node.get("ts") or time.time()),
                        "seen": True,
                    })
                self._timeline = self._timeline[:_MAX_TIMELINE]
            except Exception:
                pass

    def weave(
        self,
        memories: list[dict[str, Any]],
        associations: list[str],
        fallback_insight: str = "",
    ) -> dict[str, Any]:
        """Synthesize up to the last 3 memories and 3 associations into a dream episode."""
        source_memories = [
            str(m.get("user", "") or "").strip()[:60]
            for m in (memories or [])[-3:]
            if isinstance(m, dict) and str(m.get("user", "") or "").strip()
        ]
        motifs = [str(a).strip() for a in (associations or [])[:3] if str(a).strip()]

        if source_memories:
            traces = " — ".join(source_memories)
            if motifs:
                motif_text = ", ".join(motifs)
                title = f"Rüya: {' · '.join(motifs[:2])}"
                narrative = (
                    f"Zihnin derin sularında şu izler birbirine dokundu: {traces}. "
                    f"Bu yankıların içinden {motif_text} motifleri yükseldi."
                )
            else:
                title = "Gece Yankısı"
                narrative = f"Sessizliğin içinde şu anılar yeniden biçimlendi: {traces}."
        else:
            title = f"Rüya: {' · '.join(motifs[:2])}" if motifs else "Dingin Rüya"
            clean_fallback = (fallback_insight or "").strip()
            if clean_fallback:
                narrative = clean_fallback
            elif motifs:
                narrative = f"Berrak bir sessizlik içinde {', '.join(motifs)} imgeleri süzülüyor."
            else:
                narrative = _DEFAULT_DREAM

        ep: dict[str, Any] = {
            "title": title,
            "narrative": narrative,
            "source_memories": source_memories,
            "motifs": motifs,
            "ts": time.time(),
            "seen": False,
        }

        if self.store is not None and hasattr(self.store, "add_dream_node"):
            try:
                self.store.add_dream_node(insight=narrative, question="", source_turns=[])
            except Exception:
                pass

        self._timeline.insert(0, ep)
        self._timeline = self._timeline[:_MAX_TIMELINE]
        return ep

    def record_episode(
        self,
        insight: str,
        question: str = "",
        source_memories: list[str] | None = None,
        motifs: list[str] | None = None,
    ) -> dict[str, Any]:
        """Record an externally generated dream episode at the head of the timeline."""
        clean_motifs = [str(m).strip() for m in (motifs or []) if str(m).strip()]
        clean_sources = [str(s).strip() for s in (source_memories or []) if str(s).strip()]
        clean_insight = (insight or "").strip() or _DEFAULT_DREAM
        title = f"Rüya: {' · '.join(clean_motifs[:2])}" if clean_motifs else "Rüya İzi"
        ep: dict[str, Any] = {
            "title": title,
            "narrative": clean_insight,
            "question": (question or "").strip(),
            "source_memories": clean_sources,
            "motifs": clean_motifs,
            "ts": time.time(),
            "seen": False,
        }
        self._timeline.insert(0, ep)
        self._timeline = self._timeline[:_MAX_TIMELINE]
        return ep

    def timeline(self, limit: int = 12) -> list[dict[str, Any]]:
        """Return up to `limit` most recent dream episodes."""
        return list(self._timeline[: max(1, int(limit))])

    def as_signal(self) -> WorkspaceSignal | None:
        """Emit a WorkspaceSignal once for the latest unseen dream episode."""
        if not self._timeline:
            return None
        ep = self._timeline[0]
        if ep.get("seen"):
            return None
        ep["seen"] = True
        return WorkspaceSignal(
            "dasein",
            "ruya_tiyatro",
            f"Son rüya sahnesi: {ep['narrative'][:140]}",
            0.68,
        )

    def snapshot(self) -> dict[str, Any]:
        """Return a compact telemetry snapshot of the dream timeline."""
        return {
            "count": len(self._timeline),
            "latest": self._timeline[0] if self._timeline else None,
            "timeline": self._timeline[:6],
        }
