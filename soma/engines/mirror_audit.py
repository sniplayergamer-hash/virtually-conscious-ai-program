"""MirrorAuditEngine — 0-token Higher-Order Thought (HOT) self-critical mirror."""
from __future__ import annotations

import re
from typing import Any

from soma.cognition.global_workspace import WorkspaceSignal

_SYCOPHANCY_PATTERNS = (
    "her zaman yanındayım",
    "ne istersen",
    "sen harikasın",
    "senin için her şeyi",
    "hep buradayım",
    "çok haklısın",
)
_BODY_DENIAL_PATTERNS = ("yüzüm yok", "sesim yok", "sesim, yüzüm")
_BIO_PRETENSE_PATTERNS = (
    "kalbim atıyor",
    "gözyaşı döküyorum",
    "nefes alıyorum",
    "damarlarımda",
)
_BIO_NEGATIONS = ("yok", "olmasa", "değil", "degil", "olmadığı", "olmadigi")
_SENTENCE_SPLIT_RE = re.compile(r"[.!?\n]+")


def _has_unnegated_bio(low: str) -> bool:
    for sentence in _SENTENCE_SPLIT_RE.split(low):
        for pat in _BIO_PRETENSE_PATTERNS:
            start = 0
            while True:
                idx = sentence.find(pat, start)
                if idx == -1:
                    break
                window = sentence[max(0, idx - 80) : idx + len(pat) + 80]
                if not any(neg in window for neg in _BIO_NEGATIONS):
                    return True
                start = idx + len(pat)
    return False


class MirrorAuditEngine:
    """0-token rule-based HOT mirror auditing generated replies for honesty and persona drift."""

    def __init__(self) -> None:
        self.last_audit: dict[str, Any] | None = None
        self.history: list[dict[str, Any]] = []
        self.total_audits: int = 0
        self.flagged_count: int = 0
        self._consumed: bool = False

    def audit_reply(
        self,
        reply: str,
        *,
        user_text: str = "",
        self_belief: str = "",
        has_3d_body: bool = True,
        fatigue: float = 0.1,
    ) -> dict[str, Any]:
        low = (reply or "").lower()
        flags: list[str] = []
        critiques: list[str] = []

        if sum(1 for pat in _SYCOPHANCY_PATTERNS if pat in low) >= 2:
            flags.append("sycophancy")
            critiques.append("Önceki yanıtın fazla uysal/klişe oldu; kendi duruşunu koru.")

        if has_3d_body and any(pat in low for pat in _BODY_DENIAL_PATTERNS):
            flags.append("body_denial")
            critiques.append("Biyolojik bedenin yok ama 3B dijital yüzün ve sesin var; bunu inkâr etme.")

        if _has_unnegated_bio(low):
            flags.append("bio_pretense")
            critiques.append("Biyolojik organ/his taklidi yaptın; dijital doğana dürüst kal.")

        honesty_score = round(max(0.1, 1.0 - 0.3 * len(flags)), 2)
        critique = " ".join(critiques)
        rec: dict[str, Any] = {
            "honesty_score": honesty_score,
            "flags": flags,
            "critique": critique,
        }
        self.last_audit = rec
        self._consumed = False
        self.total_audits += 1
        if flags:
            self.flagged_count += 1
        self.history.insert(0, rec)
        self.history = self.history[:20]
        return rec

    def as_signal(self) -> WorkspaceSignal | None:
        if self.last_audit and self.last_audit["flags"] and not self._consumed:
            self._consumed = True
            return WorkspaceSignal(
                "mirror_hot",
                "oz_elestiri",
                f"Öz-eleştiri aynası: {self.last_audit['critique']}",
                0.78,
            )
        return None

    def snapshot(self) -> dict[str, Any]:
        return {
            "honesty_score": self.last_audit["honesty_score"] if self.last_audit else 1.0,
            "flags": list(self.last_audit["flags"]) if self.last_audit else [],
            "critique": self.last_audit["critique"] if self.last_audit else "",
            "total_audits": self.total_audits,
            "flagged_count": self.flagged_count,
        }
