"""LongTermMemoryStore — SQLite + FTS5 BM25 + Turkish stem hybrid episodic & dream consolidation store."""
from __future__ import annotations

import json
import re
import sqlite3
import time
from pathlib import Path
from typing import Any

from soma.engines.base import tokenize

_TR_STOP = frozenset({
    "için", "icin", "gibi", "daha", "sadece", "ama", "veya", "ile",
    "olan", "olarak", "bir", "bu", "şu", "ben", "sen", "şey", "sey",
    "nasıl", "nasil", "neden", "niye", "mi", "mı", "mu", "mü",
})


def _stem_tokens(text: str) -> set[str]:
    return {t for t in tokenize(text or "") if len(t) >= 3 and t not in _TR_STOP}


def _stem_overlap(q_toks: set[str], doc_toks: set[str]) -> float:
    if not q_toks or not doc_toks:
        return 0.0
    hits = 0.0
    for qa in q_toks:
        for db in doc_toks:
            if qa == db or (len(qa) >= 5 and len(db) >= 5 and qa[:5] == db[:5]):
                hits += 1.0
                break
    return hits


class LongTermMemoryStore:
    """Persistent SQLite episodic + dream-consolidated memory with FTS5 BM25 & Turkish stem hybrid search."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._fts_enabled = False
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS episodes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    turn INTEGER UNIQUE NOT NULL,
                    user_text TEXT NOT NULL,
                    reply_text TEXT NOT NULL,
                    valence REAL NOT NULL DEFAULT 0.0,
                    depth REAL NOT NULL DEFAULT 0.0,
                    ts REAL NOT NULL,
                    consolidated INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS dream_nodes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    turn_start INTEGER NOT NULL,
                    turn_end INTEGER NOT NULL,
                    summary TEXT NOT NULL,
                    insight TEXT NOT NULL DEFAULT '',
                    ts REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS curiosity_quests (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    topic TEXT UNIQUE NOT NULL,
                    question TEXT NOT NULL,
                    uncertainty REAL NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'open',
                    asked_count INTEGER NOT NULL DEFAULT 0,
                    answer TEXT NOT NULL DEFAULT '',
                    created_ts REAL NOT NULL,
                    updated_ts REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS persona_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    day_key TEXT UNIQUE NOT NULL,
                    ts REAL NOT NULL,
                    turn_count INTEGER NOT NULL DEFAULT 0,
                    payload_json TEXT NOT NULL
                )
                """
            )
            try:
                conn.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS episodes_fts
                    USING fts5(user_text, reply_text, content='episodes', content_rowid='id', tokenize='unicode61')
                    """
                )
                conn.execute(
                    """
                    CREATE TRIGGER IF NOT EXISTS episodes_ai AFTER INSERT ON episodes BEGIN
                        INSERT INTO episodes_fts(rowid, user_text, reply_text)
                        VALUES (new.id, new.user_text, new.reply_text);
                    END
                    """
                )
                conn.execute(
                    """
                    CREATE TRIGGER IF NOT EXISTS episodes_ad AFTER DELETE ON episodes BEGIN
                        INSERT INTO episodes_fts(episodes_fts, rowid, user_text, reply_text)
                        VALUES ('delete', old.id, old.user_text, old.reply_text);
                    END
                    """
                )
                self._fts_enabled = True
            except sqlite3.OperationalError:
                self._fts_enabled = False
            conn.commit()

    def add_episode(
        self,
        turn: int,
        user_text: str,
        reply_text: str,
        valence: float = 0.0,
        depth: float = 0.0,
        ts: float | None = None,
    ) -> None:
        now = float(ts if ts is not None else time.time())
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO episodes (turn, user_text, reply_text, valence, depth, ts, consolidated)
                VALUES (?, ?, ?, ?, ?, ?, 0)
                ON CONFLICT(turn) DO UPDATE SET
                    user_text = excluded.user_text,
                    reply_text = excluded.reply_text,
                    valence = excluded.valence,
                    depth = excluded.depth
                """,
                (int(turn), (user_text or "")[:1200], (reply_text or "")[:1200], float(valence), float(depth), now),
            )
            conn.commit()

    def backfill_episodes(self, memories: list[dict[str, Any]]) -> None:
        if not memories:
            return
        for idx, m in enumerate(memories, 1):
            turn = int(m.get("turn", idx) or idx)
            self.add_episode(
                turn=turn,
                user_text=str(m.get("user", "")),
                reply_text=str(m.get("reply", "")),
                valence=float(m.get("valence", 0.0) or 0.0),
                depth=float(m.get("depth", 0.0) or 0.0),
            )

    def add_dream_node(
        self,
        turn_start: int,
        turn_end: int,
        summary: str,
        insight: str = "",
        mark_turns: list[int] | None = None,
    ) -> None:
        clean_sum = (summary or "").strip()[:500]
        clean_ins = (insight or "").strip()[:300]
        if not clean_sum and not clean_ins:
            return
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO dream_nodes (turn_start, turn_end, summary, insight, ts)
                VALUES (?, ?, ?, ?, ?)
                """,
                (int(turn_start), int(turn_end), clean_sum, clean_ins, time.time()),
            )
            if mark_turns:
                placeholders = ",".join("?" for _ in mark_turns)
                conn.execute(
                    f"UPDATE episodes SET consolidated = 1 WHERE turn IN ({placeholders})",
                    [int(t) for t in mark_turns],
                )
            conn.commit()

    def upsert_quest(self, topic: str, question: str, uncertainty: float) -> int:
        norm_topic = (topic or "").strip().lower()
        if not norm_topic:
            raise ValueError("Topic cannot be empty")
        clean_q = (question or "").strip()
        unc = float(uncertainty)
        now = time.time()
        with self._connect() as conn:
            row = conn.execute("SELECT id, status, uncertainty FROM curiosity_quests WHERE topic = ?", (norm_topic,)).fetchone()
            if not row:
                cur = conn.execute(
                    """
                    INSERT INTO curiosity_quests (topic, question, uncertainty, status, asked_count, answer, created_ts, updated_ts)
                    VALUES (?, ?, ?, 'open', 0, '', ?, ?)
                    """,
                    (norm_topic, clean_q, unc, now, now),
                )
                conn.commit()
                return int(cur.lastrowid)
            else:
                qid, status, old_unc = row['id'], row['status'], row['uncertainty']
                if status != 'resolved':
                    new_unc = max(old_unc, unc)
                    conn.execute(
                        """
                        UPDATE curiosity_quests
                        SET question = ?, uncertainty = ?, updated_ts = ?
                        WHERE id = ?
                        """,
                        (clean_q, new_unc, now, qid),
                    )
                    conn.commit()
                return int(qid)

    def open_quests(self, limit: int = 5) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, topic, question, uncertainty, status, asked_count, answer, created_ts, updated_ts
                FROM curiosity_quests
                WHERE status != 'resolved'
                ORDER BY uncertainty DESC, updated_ts DESC
                LIMIT ?
                """,
                (max(1, int(limit)),),
            ).fetchall()
            return [dict(r) for r in rows]

    def mark_quest_asked(self, quest_id: int) -> None:
        now = time.time()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE curiosity_quests
                SET status = 'asked', asked_count = asked_count + 1, updated_ts = ?
                WHERE id = ?
                """,
                (now, int(quest_id)),
            )
            conn.commit()

    def resolve_quest(self, quest_id: int, answer: str) -> None:
        ans = (answer or "").strip()[:500]
        now = time.time()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE curiosity_quests
                SET status = 'resolved', answer = ?, updated_ts = ?
                WHERE id = ?
                """,
                (ans, now, int(quest_id)),
            )
            conn.commit()

    def stats(self) -> dict[str, int]:
        with self._connect() as conn:
            ep_count = int(conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0])
            dr_count = int(conn.execute("SELECT COUNT(*) FROM dream_nodes").fetchone()[0])
            return {"episode_count": ep_count, "dream_node_count": dr_count}

    def quest_stats(self) -> dict[str, int]:
        with self._connect() as conn:
            open_count = int(conn.execute("SELECT COUNT(*) FROM curiosity_quests WHERE status != 'resolved'").fetchone()[0])
            res_count = int(conn.execute("SELECT COUNT(*) FROM curiosity_quests WHERE status = 'resolved'").fetchone()[0])
            return {"open": open_count, "resolved": res_count}
        with self._connect() as conn:
            ep_count = int(conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0])
            dr_count = int(conn.execute("SELECT COUNT(*) FROM dream_nodes").fetchone()[0])
            return {"episode_count": ep_count, "dream_node_count": dr_count}

    def search(self, query: str, limit: int = 3) -> list[dict[str, Any]]:
        """Hybrid BM25 (FTS5) + Turkish stem overlap + recency search across all long-term episodes."""
        lim = max(1, min(10, int(limit)))
        q_toks = _stem_tokens(query)
        candidates: dict[int, dict[str, Any]] = {}

        with self._connect() as conn:
            max_turn_row = conn.execute("SELECT MAX(turn) FROM episodes").fetchone()
            max_turn = max(1, int(max_turn_row[0] or 1)) if max_turn_row else 1

            # 1. FTS5 BM25 pass when tokens exist
            if self._fts_enabled and q_toks:
                fts_terms = " OR ".join(
                    f'"{re.sub(r"[^a-zA-Z0-9çğıöşüÇĞİÖŞÜ]", "", t)}"*'
                    for t in list(q_toks)[:8]
                    if re.sub(r"[^a-zA-Z0-9çğıöşüÇĞİÖŞÜ]", "", t)
                )
                if fts_terms:
                    try:
                        rows = conn.execute(
                            """
                            SELECT e.turn, e.user_text, e.reply_text, e.valence, e.depth, bm25(episodes_fts) AS rank
                            FROM episodes_fts
                            JOIN episodes e ON e.id = episodes_fts.rowid
                            WHERE episodes_fts MATCH ?
                            ORDER BY rank ASC
                            LIMIT 25
                            """,
                            (fts_terms,),
                        ).fetchall()
                        for r in rows:
                            bm25_bonus = max(0.2, 1.5 / (1.0 + abs(float(r["rank"] or 0.0))))
                            candidates[int(r["turn"])] = {
                                "turn": int(r["turn"]),
                                "user": str(r["user_text"]),
                                "reply": str(r["reply_text"]),
                                "valence": float(r["valence"]),
                                "depth": float(r["depth"]),
                                "_bm25": bm25_bonus,
                            }
                    except sqlite3.OperationalError:
                        pass

            # 2. Recent + broader window scan for Turkish 5-char stem matching
            rows = conn.execute(
                """
                SELECT turn, user_text, reply_text, valence, depth
                FROM episodes
                ORDER BY turn DESC
                LIMIT 180
                """
            ).fetchall()
            for r in rows:
                t = int(r["turn"])
                if t not in candidates:
                    candidates[t] = {
                        "turn": t,
                        "user": str(r["user_text"]),
                        "reply": str(r["reply_text"]),
                        "valence": float(r["valence"]),
                        "depth": float(r["depth"]),
                        "_bm25": 0.0,
                    }

        if not candidates:
            return []

        scored: list[tuple[float, int, dict[str, Any]]] = []
        for turn, item in candidates.items():
            blob = f"{item['user']} {item['reply']}"
            doc_toks = _stem_tokens(blob)
            stem_score = _stem_overlap(q_toks, doc_toks)
            recency = (turn / max_turn) * 0.45
            total_score = float(item["_bm25"]) + stem_score + recency
            clean_item = {k: v for k, v in item.items() if not k.startswith("_")}
            scored.append((total_score, turn, clean_item))

        scored.sort(key=lambda x: (-x[0], -x[1]))
        return [it for _s, _t, it in scored[:lim]]

    def recent_dream_nodes(self, limit: int = 3) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT turn_start, turn_end, summary, insight, ts
                FROM dream_nodes
                ORDER BY id DESC
                LIMIT ?
                """,
                (max(1, int(limit)),),
            ).fetchall()
            return [dict(r) for r in rows]

    def upsert_persona_snapshot(self, day_key: str, turn_count: int, payload: dict[str, Any]) -> None:
        dk = (day_key or "").strip()
        if not dk:
            return
        now = float((payload or {}).get("ts") or time.time())
        body = json.dumps(payload or {}, ensure_ascii=False)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO persona_snapshots (day_key, ts, turn_count, payload_json)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(day_key) DO UPDATE SET
                    ts = excluded.ts,
                    turn_count = excluded.turn_count,
                    payload_json = excluded.payload_json
                """,
                (dk, now, int(turn_count), body),
            )
            conn.commit()

    def list_persona_snapshots(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT payload_json
                FROM persona_snapshots
                ORDER BY day_key DESC
                LIMIT ?
                """,
                (max(1, int(limit)),),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            try:
                parsed = json.loads(str(r["payload_json"]))
                if isinstance(parsed, dict):
                    out.append(parsed)
            except (ValueError, TypeError):
                continue
        return out

    def clear(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM episodes")
            conn.execute("DELETE FROM dream_nodes")
            conn.execute("DELETE FROM curiosity_quests")
            conn.execute("DELETE FROM persona_snapshots")
            conn.commit()
