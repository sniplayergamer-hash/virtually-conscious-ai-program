"""Theseus Engine — Narrative identity continuity, belief ledger & SQLite-backed long-term episodic memory."""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

from soma.engines.base import tokenize
from soma.memory_store import LongTermMemoryStore
from soma.schemas import TheseusState

_NEGATION_MARKERS = frozenset({
    "değil", "degil", "yok", "hiç", "hic", "sanmıyorum", "sanmiyorum",
    "olamaz", "hayır", "hayir", "not", "never", "no",
})
_STOPWORDS = frozenset({
    "için", "icin", "gibi", "daha", "sadece", "ama", "veya", "ile",
    "olan", "olarak", "demektir", "sürekli", "surekli", "bir", "bu", "şu",
    "ben", "sen", "şey", "sey",
})


def _content_tokens(text: str) -> tuple[set[str], bool]:
    toks = tokenize(text or "")
    has_neg = any(t in _NEGATION_MARKERS for t in toks)
    content = {t for t in toks if len(t) >= 4 and t not in _NEGATION_MARKERS and t not in _STOPWORDS}
    return content, has_neg


def _token_overlap(a: set[str], b: set[str]) -> int:
    hits = 0
    for ta in a:
        for tb in b:
            if ta == tb or (len(ta) >= 5 and len(tb) >= 5 and ta[:5] == tb[:5]):
                hits += 1
                break
    return hits


def _is_near_duplicate(candidate: str, existing: list[str], threshold: float = 0.55) -> bool:
    """Return True if candidate shares >= threshold content-token Jaccard overlap with any recent entry."""
    cand_toks, _ = _content_tokens(candidate)
    if not cand_toks:
        return candidate.strip().lower() in {e.strip().lower() for e in existing}
    for item in existing[-8:]:
        if item.strip().lower() == candidate.strip().lower():
            return True
        ex_toks, _ = _content_tokens(item)
        if not ex_toks:
            continue
        overlap = _token_overlap(cand_toks, ex_toks)
        denom = max(1, min(len(cand_toks), len(ex_toks)))
        if (overlap / denom) >= threshold:
            return True
    return False


_FACT_STOPWORDS = frozenset({
    "ama", "fakat", "lakin", "ancak", "veya", "yada", "şey", "sey",
    "ben", "sen", "biz", "siz", "bu", "şu", "su", "ne", "kim", "yok",
    "var", "evet", "hayır", "hayir", "değil", "degil", "nasıl", "nasil",
    "neden", "niye", "için", "icin", "gibi", "kadar", "daha", "çok", "cok",
    "biraz", "hep", "hiç", "hic",
})


def _valid_fact(val: str) -> bool:
    v = val.strip()
    norm = v.lower().replace("\u0307", "")
    return len(v) >= 2 and not v.isdigit() and norm not in _FACT_STOPWORDS


def extract_core_facts_from_text(text: str) -> dict[str, str]:
    """Zero-token Turkish extractor for permanent user facts (name, birth date, city, project, preference)."""
    clean = (text or "").strip()
    if not clean:
        return {}
    facts: dict[str, str] = {}
    m_name = re.search(
        r"(?:benim\s+)?ad[ıi]m\s+([A-ZÇĞİÖŞÜa-zçğıöşü]{2,24})\b"
        r"|\b([A-ZÇĞİÖŞÜa-zçğıöşü]{2,24})\s+benim\s+ad[ıi]m\b",
        clean,
        re.I,
    )
    if m_name:
        raw_name = (m_name.group(1) or m_name.group(2) or "").strip()
        if raw_name and _valid_fact(raw_name) and raw_name.lower() != "nedir":
            facts["kullanici_adi"] = raw_name[:1].upper() + raw_name[1:]

    if re.search(r"do[ğg](?:dum|du[ğg]um|um)", clean, re.I):
        m_dob = re.search(
            r"(\d{1,2}\s+(?:ocak|şubat|subat|mart|nisan|mayıs|mayis|haziran|temmuz|ağustos|agustos|eylül|eylul|ekim|kasım|kasim|aralık|aralik)(?:'?[dt][ae])?\s+\d{4}"
            r"|\d{4}\s+\d{1,2}\s+(?:ocak|şubat|subat|mart|nisan|mayıs|mayis|haziran|temmuz|ağustos|agustos|eylül|eylul|ekim|kasım|kasim|aralık|aralik)(?:'?[dt][ae])?"
            r"|\d{2}\.\d{2}\.\d{4})",
            clean,
            re.I,
        )
        if m_dob:
            dob = m_dob.group(1).strip()
            if _valid_fact(dob):
                facts["dogum_tarihi"] = dob

    m_city = re.search(
        r"\b([A-ZÇĞİÖŞÜa-zçğıöşü]{3,24})(?:'?[dt][ae]n?|'[dt][ae])\s+(?:ya[şs][ıi]yorum|oturuyorum)\b",
        clean,
        re.I,
    )
    if m_city:
        city = m_city.group(1).strip()
        if _valid_fact(city) and city.lower() not in {"burada", "orada", "evde", "şimdi"}:
            facts["sehir"] = city[:1].upper() + city[1:]

    m_proj = re.search(
        r"(?:projem(?:in\s+ad[ıi])?\s+([A-ZÇĞİÖŞÜa-zçğıöşü0-9_\-]{2,32})"
        r"|([A-ZÇĞİÖŞÜa-zçğıöşü0-9_\-\s]{3,40})\s+(?:üzerinde|projesinde)\s+[çc]al[ıi][şs][ıi]yorum)",
        clean,
        re.I,
    )
    if m_proj:
        proj = (m_proj.group(1) or m_proj.group(2) or "").strip(" .,!?")
        if proj and len(proj) >= 3 and _valid_fact(proj):
            facts["aktif_proje"] = proj[:60]

    m_like = re.search(
        r"\b([A-ZÇĞİÖŞÜa-zçğıöşü0-9\s]{3,36}?)\s+(?:çok\s+)?(?:seviyorum|bay[ıi]l[ıi]yorum)\b",
        clean,
        re.I,
    )
    if m_like:
        liked = m_like.group(1).strip(" .,!?")
        if liked and _valid_fact(liked) and liked.lower() not in {"seni", "bunu", "onu", "şunu", "her şeyi"}:
            facts["ilgi_alani"] = liked[:60]

    return facts


class TheseusEngine:
    """Tracks episodic memories, core facts, private journal, dream insights, and belief ledger with SQLite LTM."""

    def __init__(self, state_path: str | Path) -> None:
        self.state_path = Path(state_path)
        self.ltm = LongTermMemoryStore(self.state_path.with_suffix(".db"))
        self.turn_count: int = 0
        self.memories: list[dict[str, object]] = []
        self.core_facts: dict[str, str] = {}
        self.core_fact_sources: dict[str, int] = {}
        self.recent_history: list[dict[str, str]] = []
        self.private_journal: list[dict[str, object]] = []
        self.self_beliefs: list[str] = []
        self.belief_ledger: list[dict[str, object]] = []
        self.dream_insights: list[str] = []
        self.open_questions: list[str] = []
        self.identity_drift: float = 0.0
        self.last_interaction_ts: float = 0.0
        self.self_summary: str = "Henüz yeni uyanmış, dostluk kurmaya hazır bir sanal zihin."
        self._load()

    def _load(self) -> None:
        if not self.state_path.exists():
            return
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if isinstance(data, dict):
            self.turn_count = int(data.get("turn_count", 0))
            mems = data.get("memories", [])
            self.memories = mems if isinstance(mems, list) else []
            facts = data.get("core_facts", {})
            if isinstance(facts, dict):
                self.core_facts = {
                    str(k).strip()[:60]: str(v).strip()[:240]
                    for k, v in facts.items()
                    if str(k).strip() and str(v).strip()
                }
            f_src = data.get("core_fact_sources", {})
            if isinstance(f_src, dict):
                self.core_fact_sources = {
                    str(k).strip()[:60]: int(v)
                    for k, v in f_src.items()
                    if str(k).strip() and isinstance(v, (int, float))
                }
            r_hist = data.get("recent_history", [])
            if isinstance(r_hist, list):
                self.recent_history = [
                    {"role": str(m.get("role", "user")), "content": str(m.get("content", ""))[:800]}
                    for m in r_hist
                    if isinstance(m, dict) and str(m.get("content", "")).strip()
                ][-16:]
            p_journal = data.get("private_journal", [])
            if isinstance(p_journal, list):
                self.private_journal = [
                    e for e in p_journal if isinstance(e, dict) and str(e.get("text", "")).strip()
                ][-30:]
            beliefs = data.get("self_beliefs", [])
            self.self_beliefs = [str(b) for b in beliefs if isinstance(b, str)][:8] if isinstance(beliefs, list) else []
            ledger = data.get("belief_ledger", [])
            if isinstance(ledger, list) and ledger:
                self.belief_ledger = [e for e in ledger if isinstance(e, dict) and e.get("text")][-12:]
            elif self.self_beliefs:
                self.belief_ledger = [
                    {"text": b, "source": "legacy", "confidence": 0.65, "ts": 0.0}
                    for b in self.self_beliefs[-12:]
                ]
            insights = data.get("dream_insights", [])
            self.dream_insights = [str(x) for x in insights if isinstance(x, str)][-12:] if isinstance(insights, list) else []
            questions = data.get("open_questions", [])
            self.open_questions = [str(q) for q in questions if isinstance(q, str)][-6:] if isinstance(questions, list) else []
            self.identity_drift = float(data.get("identity_drift", 0.0))
            self.last_interaction_ts = float(data.get("last_interaction_ts", 0.0))
            summary = data.get("self_summary")
            if isinstance(summary, str) and summary.strip():
                self.self_summary = summary

        if self.memories:
            self.ltm.backfill_episodes(self.memories)

        # One-time backfill of permanent core_facts from legacy rolling memories
        if not self.core_facts and self.memories:
            backfilled = False
            for m in self.memories:
                u_txt = str(m.get("user", ""))
                t_num = int(m.get("turn", 0) or 0)
                for fk, fv in extract_core_facts_from_text(u_txt).items():
                    self.core_facts[fk] = fv
                    self.core_fact_sources[fk] = t_num
                    backfilled = True
            if backfilled:
                self._save()

    def _save(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "turn_count": self.turn_count,
            "memories": self.memories,
            "core_facts": self.core_facts,
            "core_fact_sources": self.core_fact_sources,
            "recent_history": self.recent_history[-16:],
            "private_journal": self.private_journal[-30:],
            "self_beliefs": self.self_beliefs[-8:],
            "belief_ledger": self.belief_ledger[-12:],
            "dream_insights": self.dream_insights[-12:],
            "open_questions": self.open_questions[-6:],
            "identity_drift": round(self.identity_drift, 4),
            "last_interaction_ts": round(self.last_interaction_ts, 2),
            "self_summary": self.self_summary,
        }
        self.state_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def recall(self, query: str, limit: int = 3) -> list[dict[str, object]]:
        """Retrieve relevant episodic memories across SQLite BM25 long-term store + active 30-turn window."""
        ltm_hits = self.ltm.search(query, limit=limit)
        if ltm_hits:
            return ltm_hits
        if not self.memories:
            return []
        q_toks, _ = _content_tokens(query)
        q_words = {w for w in tokenize(query or "") if len(w) >= 3}
        scored: list[tuple[float, int, dict[str, object]]] = []
        total = len(self.memories)
        for idx, m in enumerate(self.memories):
            blob = f"{m.get('user', '')} {m.get('reply', '')}"
            blob_low = blob.lower()
            m_toks, _ = _content_tokens(blob)
            stem_hits = float(_token_overlap(q_toks, m_toks)) if q_toks else 0.0
            sub_hits = sum(0.5 for w in q_words if w in blob_low)
            recency = (idx + 1) / max(1, total) * 0.45
            scored.append((stem_hits + sub_hits + recency, idx, m))
        scored.sort(key=lambda x: (-x[0], -x[1]))
        return [m for _s, _i, m in scored[:limit]]

    def save_core_fact(self, key: str, value: str, source_turn: int | None = None) -> dict[str, str]:
        """Persist a permanent core fact with its source turn (never evicted by rolling memory window)."""
        k = (key or "").strip()[:60]
        v = (value or "").strip()[:240]
        if k and v:
            self.core_facts[k] = v
            self.core_fact_sources[k] = int(source_turn if source_turn is not None else self.turn_count)
            self._save()
        return dict(self.core_facts)

    def clear_history(self) -> None:
        self.recent_history.clear()
        self._save()

    def record_private_thought(
        self, text: str, tag: str = "inner", turn: int | None = None
    ) -> dict[str, object] | None:
        """Append a private inner reflection (not shown as public chat vitrine)."""
        clean = (text or "").strip()[:320]
        if not clean:
            return None
        existing = [str(e.get("text", "")) for e in self.private_journal[-6:]]
        if _is_near_duplicate(clean, existing, threshold=0.65):
            return self.private_journal[-1] if self.private_journal else None
        entry: dict[str, object] = {
            "text": clean,
            "tag": str(tag or "inner")[:32],
            "turn": int(turn if turn is not None else self.turn_count),
            "ts": round(time.time(), 2),
        }
        self.private_journal.append(entry)
        self.private_journal = self.private_journal[-30:]
        self._save()
        return entry

    def recent_private_thoughts(self, limit: int = 3) -> list[dict[str, object]]:
        return list(self.private_journal[-max(1, limit):])

    def latest_belief(self) -> str:
        if self.belief_ledger:
            return str(self.belief_ledger[-1].get("text", ""))
        return self.self_beliefs[-1] if self.self_beliefs else ""

    def latest_dream_insight(self) -> str:
        return self.dream_insights[-1] if self.dream_insights else ""

    def latest_open_question(self) -> str:
        return self.open_questions[-1] if self.open_questions else ""

    def record_dream(self, insight: str, question: str = "") -> TheseusState:
        clean_insight = (insight or "").strip()[:240]
        clean_question = (question or "").strip()[:240]
        changed = False
        if clean_insight and not _is_near_duplicate(clean_insight, self.dream_insights, threshold=0.55):
            self.dream_insights.append(clean_insight)
            self.dream_insights = self.dream_insights[-12:]
            changed = True
            t_end = self.turn_count
            t_start = max(1, t_end - 2)
            self.ltm.add_dream_node(t_start, t_end, summary=clean_insight, insight=clean_insight)
        if clean_question and not _is_near_duplicate(clean_question, self.open_questions, threshold=0.55):
            self.open_questions.append(clean_question)
            self.open_questions = self.open_questions[-6:]
            changed = True
        if changed:
            self._save()
        return self.state()

    def record_belief(
        self,
        text: str,
        source: str = "reflection",
        confidence: float = 0.65,
    ) -> dict[str, object] | None:
        """Record a sourced, timestamped belief entry with near-duplicate suppression."""
        clean = (text or "").strip()[:240]
        if not clean:
            return None
        filler_prefixes = (
            "anladım", "tamam", "haklısın", "teşekkür", "bu bana da", "evet", "özür",
        )
        norm = clean.lower().replace("\u0307", "")
        if len(clean) < 36 or norm.startswith(filler_prefixes):
            return self.belief_ledger[-1] if self.belief_ledger else None
        existing = [str(e.get("text", "")) for e in self.belief_ledger]
        if _is_near_duplicate(clean, existing, threshold=0.65):
            return self.belief_ledger[-1] if self.belief_ledger else None
        entry: dict[str, object] = {
            "text": clean,
            "source": str(source or "reflection")[:40],
            "confidence": round(max(0.0, min(1.0, float(confidence))), 3),
            "ts": round(time.time(), 2),
        }
        self.belief_ledger.append(entry)
        self.belief_ledger = self.belief_ledger[-12:]
        if not self.self_beliefs or self.self_beliefs[-1] != clean:
            self.self_beliefs.append(clean)
            self.self_beliefs = self.self_beliefs[-8:]
        self._save()
        return entry

    def find_conflicting_belief(self, statement: str) -> dict[str, object] | None:
        """Detect polarity tension (XOR negation + >=2 shared content tokens) against stored beliefs."""
        stmt_tokens, stmt_neg = _content_tokens(statement)
        if len(stmt_tokens) < 2:
            return None
        for entry in reversed(self.belief_ledger):
            b_text = str(entry.get("text", ""))
            bel_tokens, bel_neg = _content_tokens(b_text)
            if stmt_neg == bel_neg:
                continue
            if _token_overlap(stmt_tokens, bel_tokens) >= 2:
                return entry
        return None

    def record_self_belief(self, belief: str) -> None:
        self.record_belief(belief, source="reflection")

    def journal(self) -> dict[str, object]:
        """Return full inspectable belief ledger, dream insights, open questions, core facts, private journal & LTM stats."""
        ltm_stats = self.ltm.stats()
        return {
            "belief_ledger": list(self.belief_ledger),
            "dream_insights": list(self.dream_insights),
            "dream_nodes": self.ltm.recent_dream_nodes(5),
            "open_questions": list(self.open_questions),
            "core_facts": dict(self.core_facts),
            "core_fact_sources": dict(self.core_fact_sources),
            "private_journal": list(self.private_journal),
            "turn_count": self.turn_count,
            "memory_count": len(self.memories),
            "long_term_count": ltm_stats["episode_count"],
            "dream_node_count": ltm_stats["dream_node_count"],
            "identity_drift": round(self.identity_drift, 4),
        }

    def delete_belief(self, index: int) -> bool:
        """Delete a belief entry by index from belief_ledger, sync self_beliefs, and persist."""
        if index < 0 or index >= len(self.belief_ledger):
            return False
        removed = self.belief_ledger.pop(index)
        rem_text = str(removed.get("text", ""))
        if rem_text and rem_text in self.self_beliefs:
            self.self_beliefs = [b for b in self.self_beliefs if b != rem_text]
        self._save()
        return True

    def absence_phrase(self, now: float | None = None) -> str:
        if self.last_interaction_ts <= 0:
            return ""
        gap = max(0.0, (time.time() if now is None else float(now)) - self.last_interaction_ts)
        if gap < 1800:
            return ""
        if gap < 7200:
            return "Yaklaşık bir saatlik aradan sonra yeniden buluştunuz."
        if gap < 43200:
            hrs = max(2, int(gap // 3600))
            return f"Yaklaşık {hrs} saatlik bir aradan sonra yeniden konuşuyorsunuz."
        days = max(1, int(gap // 86400))
        if days == 1:
            return "Dünden beri ilk kez yeniden konuşuyorsunuz."
        return f"{days} günlük bir aradan sonra yeniden buluştunuz."

    def state(self) -> TheseusState:
        return TheseusState(
            turn_count=self.turn_count,
            memory_count=len(self.memories),
            identity_drift=round(self.identity_drift, 4),
            self_summary=self.self_summary,
            dream_insights_count=len(self.dream_insights),
            open_questions=self.open_questions[-4:],
            belief_count=len(self.belief_ledger),
        )

    def record(self, user_msg: str, reply: str, affect: dict[str, float]) -> TheseusState:
        """Append turn memory to rolling window + SQLite LTM, consolidate >30 turns into dream_nodes & persist."""
        self.turn_count += 1
        self.last_interaction_ts = time.time()
        valence = float(affect.get("valence", 0.0))
        depth = float(affect.get("depth", 0.0))

        self.memories.append(
            {
                "turn": self.turn_count,
                "user": user_msg[:500],
                "reply": reply[:500],
                "valence": round(valence, 4),
                "depth": round(depth, 4),
            }
        )
        self.ltm.add_episode(
            turn=self.turn_count,
            user_text=user_msg,
            reply_text=reply,
            valence=valence,
            depth=depth,
        )
        for fk, fv in extract_core_facts_from_text(user_msg).items():
            self.core_facts[fk] = fv
            self.core_fact_sources[fk] = self.turn_count

        if user_msg.strip():
            self.recent_history.append({"role": "user", "content": user_msg[:800]})
        if reply.strip():
            self.recent_history.append({"role": "assistant", "content": reply[:800]})
        self.recent_history = self.recent_history[-16:]

        delta = 0.015 + abs(valence) * 0.02 + depth * 0.025
        # Smooth asymptotic growth so identity_drift evolves continuously without slamming into 1.0
        self.identity_drift = min(0.95, self.identity_drift + delta * max(0.08, 1.0 - self.identity_drift))

        if len(self.memories) > 30:
            dropped = self.memories[:-30]
            self.memories = self.memories[-30:]
            sample_topics = ", ".join(
                str(m.get("user", ""))[:32].strip() for m in dropped[-3:] if m.get("user")
            )
            dropped_turns = [int(m.get("turn", 0) or 0) for m in dropped if m.get("turn")]
            if dropped_turns:
                self.ltm.add_dream_node(
                    turn_start=min(dropped_turns),
                    turn_end=max(dropped_turns),
                    summary=f"Konsolide anı izi: {sample_topics or 'sohbet anıları'}",
                    mark_turns=dropped_turns,
                )
            self.self_summary = (
                f"{self.turn_count} etkileşim boyunca değişen ama sürekliliğini koruyan benlik; "
                f"eski izler kalıcı belleğe konsolide edildi ({sample_topics or 'sohbet anıları'})."
            )
        elif self.turn_count > 0:
            recent = user_msg[:40].strip() or "sessiz temas"
            self.self_summary = (
                f"{self.turn_count}. etkileşimdeyiz; son paylaşım '{recent}' iz bıraktı "
                f"(kimlik dönüşümü %{self.identity_drift * 100:.1f})."
            )

        self._save()
        return self.state()
