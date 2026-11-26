"""Persona History Engine — daily cognitive & neurochemical snapshots and era recall."""
from __future__ import annotations

from datetime import datetime
import time
from typing import Any

from soma.cognition.global_workspace import WorkspaceSignal


def _diff_maps(a: dict[str, Any], b: dict[str, Any]) -> dict[str, float]:
    keys = sorted(set(a) | set(b))
    return {k: round(float(b.get(k, 0.0)) - float(a.get(k, 0.0)), 4) for k in keys}


class PersonaHistoryEngine:
    """Stores up to 60 daily persona snapshots, diffs eras, and emits era workspace signals."""

    def __init__(self, store: Any = None) -> None:
        self.store = store
        self.active_era: str | None = None
        self._history: list[dict[str, Any]] = []
        if store is not None and callable(getattr(store, "list_persona_snapshots", None)):
            try:
                rows = store.list_persona_snapshots(30) or []
                items: list[dict[str, Any]] = []
                for row in rows:
                    if isinstance(row, dict):
                        snap = row.get("snapshot") if isinstance(row.get("snapshot"), dict) else row
                        if "day_key" in snap:
                            items.append(dict(snap))
                self._history = items[:60]
            except Exception:
                pass

    def capture(
        self,
        telemetry: Any,
        philosophy: Any,
        turn_count: int,
        day_key: str | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        del force  # Kept for caller compatibility; always upserts the day_key snapshot.
        dk = day_key or datetime.now().strftime("%Y-%m-%d")
        neuro = {
            k: round(float(v), 4)
            for k, v in (getattr(telemetry, "neurotransmitters", {}) or {}).items()
        }
        cx = {
            k: round(float(v), 4)
            for k, v in (getattr(telemetry, "cortex_activity", {}) or {}).items()
        }
        dominant = max(cx.items(), key=lambda kv: kv[1])[0] if cx else "concept_reservoir"
        mood = str(getattr(getattr(philosophy, "other_minds", None), "user_mood", "sakin") or "sakin")
        self_belief = str(getattr(getattr(philosophy, "self_model", None), "self_belief", "") or "")[:160]
        snap: dict[str, Any] = {
            "day_key": dk,
            "ts": time.time(),
            "turn_count": int(turn_count),
            "neurotransmitters": neuro,
            "cortex_activity": cx,
            "dominant_cortex": dominant,
            "mood": mood,
            "self_belief": self_belief,
        }
        self._history = [snap] + [item for item in self._history if item.get("day_key") != dk]
        self._history = self._history[:60]

        if self.store is not None and callable(getattr(self.store, "upsert_persona_snapshot", None)):
            try:
                self.store.upsert_persona_snapshot(dk, int(turn_count), snap)
            except Exception:
                pass
        return snap

    def history(self, limit: int = 30) -> list[dict[str, Any]]:
        return list(self._history[: max(1, limit)])

    def compare(self, index_a: int = 1, index_b: int = 0) -> dict[str, Any]:
        n = len(self._history)
        if n < 2 or not (0 <= index_a < n and 0 <= index_b < n):
            return {
                "a_day": None,
                "b_day": None,
                "neurotransmitter_deltas": {},
                "cortex_deltas": {},
                "belief_changed": False,
                "summary_tr": "Karşılaştırma için en az 2 gün verisi gerekli.",
            }
        a = self._history[index_a]
        b = self._history[index_b]
        neuro_deltas = _diff_maps(a.get("neurotransmitters", {}), b.get("neurotransmitters", {}))
        cortex_deltas = _diff_maps(a.get("cortex_activity", {}), b.get("cortex_activity", {}))
        belief_changed = a.get("self_belief", "") != b.get("self_belief", "")
        belief_txt = "benlik inancı değişti" if belief_changed else "benlik inancı korundu"
        summary_tr = (
            f"{a['day_key']} → {b['day_key']}: "
            f"baskın {a.get('dominant_cortex')} → {b.get('dominant_cortex')}, {belief_txt}."
        )
        return {
            "a_day": a["day_key"],
            "b_day": b["day_key"],
            "neurotransmitter_deltas": neuro_deltas,
            "cortex_deltas": cortex_deltas,
            "belief_changed": belief_changed,
            "summary_tr": summary_tr,
        }

    def select_era(self, day_key: str | None) -> dict[str, Any]:
        self.active_era = day_key or None
        found = self._find_day(self.active_era)
        return {"active_era": self.active_era, "snapshot": found}

    def era_signal(self) -> WorkspaceSignal | None:
        if not self.active_era:
            return None
        found = self._find_day(self.active_era)
        if found is None:
            return None
        return WorkspaceSignal(
            "theseus",
            "zaman_yolculugu",
            f"{found['day_key']} dönemindeki halinle konuşuyorsun; baskın alan {found['dominant_cortex']}, inancın: {found['self_belief'][:90]}",
            0.72,
        )

    def snapshot(self) -> dict[str, Any]:
        return {
            "count": len(self._history),
            "active_era": self.active_era,
            "history": self.history(14),
            "latest_diff": self.compare(1, 0) if len(self._history) >= 2 else None,
        }

    def _find_day(self, day_key: str | None) -> dict[str, Any] | None:
        if not day_key:
            return None
        return next((item for item in self._history if item.get("day_key") == day_key), None)
