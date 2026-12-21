"""SenikContinuumLearner — 4-Timescale Infinite Continual Learning Engine (0 MB GPU VRAM).

Enables Senik to learn new information FOREVER with zero catastrophic forgetting:
  - Timescale 1 (Instant): Live DiscordPersonMemoryStore + channel thread buffer.
  - Timescale 2 (Persistent Infinite FTS5 Vault): `senik_continuum_knowledge.db` — indexes
    verified facts, live web search discoveries, user-taught knowledge, and coding lessons
    with SHA-256 deduplication, confidence scoring, and provenance. Searchable in < 10 ms forever.
  - Timescale 3 (Creator-Approved Proposal Staging): Harvests high-confidence learned facts
    into leak-audited SFT/DPO `TrainingProposal`s for Nikolas to review/approve.
  - Timescale 4 (Colab Pro L4 + weightspacelabs/theta-3B): Consolidates approved proposals
    into LoRA/GGUF weights inside Senik's immutable Theta-3B identity shell.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

def _senik_data_dir() -> Path:
    env_dir = os.environ.get("SENIK_DATA_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    legacy = Path(r"C:\SenikTempData")
    if legacy.exists():
        return legacy
    return Path.home() / ".senik" / "data"


DEFAULT_CONTINUUM_DB = _senik_data_dir() / "senik_continuum_knowledge.db"


@dataclass
class LearnedKnowledgeItem:
    fact_id: str
    topic: str
    content: str
    source: str          # "user_taught" | "web_search" | "oracle_coding" | "self_reflection"
    confidence: float
    created_at: str
    promoted_to_training: bool = False


class SenikContinuumLearner:
    """Infinite, zero-forgetting SQLite FTS5 knowledge vault + Creator-Locked training harvester."""

    def __init__(self, db_path: Path = DEFAULT_CONTINUUM_DB) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA busy_timeout=5000")
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS continuum_facts (
                    fact_id TEXT PRIMARY KEY,
                    topic TEXT NOT NULL,
                    content TEXT NOT NULL,
                    source TEXT NOT NULL,
                    confidence REAL NOT NULL DEFAULT 0.9,
                    created_at TEXT NOT NULL,
                    promoted INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            conn.execute(
                "CREATE VIRTUAL TABLE IF NOT EXISTS continuum_fts "
                "USING fts5(fact_id UNINDEXED, topic, content, tokenize='porter unicode61')"
            )

    def learn(
        self,
        topic: str,
        content: str,
        *,
        source: str = "user_taught",
        confidence: float = 0.92,
    ) -> Tuple[LearnedKnowledgeItem, bool]:
        """Store a new verified piece of knowledge forever (SHA-256 deduplicated). Returns (item, is_new)."""
        clean_t = re.sub(r"\s+", " ", (topic or "general").strip())[:120]
        clean_c = re.sub(r"\s+", " ", (content or "").strip())[:800]
        if len(clean_c) < 8:
            raise ValueError("Knowledge content too short to store")
        fid = hashlib.sha256(f"{clean_t.lower()}|{clean_c.lower()}".encode("utf-8")).hexdigest()[:16]
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        is_new = False
        with self._conn() as conn:
            existing = conn.execute("SELECT * FROM continuum_facts WHERE fact_id=?", (fid,)).fetchone()
            if existing is None:
                is_new = True
                conn.execute(
                    "INSERT INTO continuum_facts(fact_id, topic, content, source, confidence, created_at, promoted) VALUES (?, ?, ?, ?, ?, ?, 0)",
                    (fid, clean_t, clean_c, source, float(confidence), now),
                )
                conn.execute(
                    "INSERT INTO continuum_fts(fact_id, topic, content) VALUES (?, ?, ?)",
                    (fid, clean_t, clean_c),
                )
            else:
                now = existing["created_at"]
        return LearnedKnowledgeItem(
            fact_id=fid,
            topic=clean_t,
            content=clean_c,
            source=source,
            confidence=float(confidence),
            created_at=now,
        ), is_new

    def search(self, query: str, limit: int = 3) -> List[LearnedKnowledgeItem]:
        """Sub-10ms BM25 FTS5 retrieval across everything Senik has ever learned."""
        toks = [t for t in re.findall(r"[a-z0-9]{3,}", (query or "").lower())][:10]
        if not toks:
            return []
        fts_q = " OR ".join(f'"{t}"' for t in toks)
        with self._conn() as conn:
            try:
                rows = conn.execute(
                    """
                    SELECT f.* FROM continuum_fts
                    JOIN continuum_facts f ON f.fact_id = continuum_fts.fact_id
                    WHERE continuum_fts MATCH ?
                    ORDER BY bm25(continuum_fts)
                    LIMIT ?
                    """,
                    (fts_q, max(1, int(limit))),
                ).fetchall()
            except Exception:
                rows = []
        return [
            LearnedKnowledgeItem(
                fact_id=r["fact_id"],
                topic=r["topic"],
                content=r["content"],
                source=r["source"],
                confidence=float(r["confidence"]),
                created_at=r["created_at"],
                promoted_to_training=bool(r["promoted"]),
            )
            for r in rows
        ]

    def stats(self) -> Dict[str, Any]:
        with self._conn() as conn:
            tot = conn.execute("SELECT COUNT(*) FROM continuum_facts").fetchone()[0]
            unp = conn.execute("SELECT COUNT(*) FROM continuum_facts WHERE promoted=0").fetchone()[0]
            by_src = {
                r[0]: r[1]
                for r in conn.execute("SELECT source, COUNT(*) FROM continuum_facts GROUP BY source").fetchall()
            }
        return {"total_learned_facts": int(tot), "pending_for_training": int(unp), "by_source": by_src}

    def mark_promoted(self, fact_ids: List[str]) -> int:
        """Mark harvested continuum facts as promoted so they are not re-harvested infinitely."""
        clean_ids = [str(fid).strip() for fid in (fact_ids or []) if str(fid).strip()]
        if not clean_ids:
            return 0
        placeholders = ",".join("?" for _ in clean_ids)
        with self._conn() as conn:
            cur = conn.execute(
                f"UPDATE continuum_facts SET promoted=1 WHERE fact_id IN ({placeholders}) AND promoted=0",
                clean_ids,
            )
            return int(cur.rowcount)

    def harvest_to_sft_rows(self, min_confidence: float = 0.88, limit: int = 50) -> List[Dict[str, Any]]:
        """Convert high-confidence newly learned facts into Pure-Senik SFT rows for Creator-Approved training proposals."""
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM continuum_facts WHERE promoted=0 AND confidence >= ? ORDER BY created_at DESC LIMIT ?",
                (float(min_confidence), int(limit)),
            ).fetchall()
        sft: List[Dict[str, Any]] = []
        for r in rows:
            sft.append({
                "fact_id": str(r["fact_id"]),
                "category": f"continuum_{r['source']}",
                "thinking_mode": False,
                "messages": [
                    {
                        "role": "system",
                        "content": "[Interface: Direct | 1-on-1]\nYou are Senik, Nikolas Perez's local-first AI companion at Senik AI Technologies LLC.",
                    },
                    {"role": "user", "content": f"What have you learned about {r['topic']}?"},
                    {"role": "assistant", "content": str(r["content"])},
                ],
            })
        return sft
