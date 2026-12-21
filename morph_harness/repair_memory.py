#!/usr/bin/env python3
"""
OracleRepairMemory — Error-Independent Verified Repair Rule Store
=================================================================
SQLite-persisted repair memory enforcing strict Error-Independence:
  - ONLY writes entries that passed a deterministic Track-A oracle check
    (`code_dag`, `diff_patch`, `entity_fidelity`, `synthesis`).
  - NEVER accepts self-graded LLM scores.
  - Injects top-1 matching past verified fix rule (< 120 tokens) into
    `MacroSenikOrchestrator` / local_edge context before generation.
"""

from __future__ import annotations

import re
import sqlite3
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ALLOWED_ORACLE_MODES = frozenset({"code_dag", "diff_patch", "entity_fidelity", "synthesis"})


@dataclass
class VerifiedRepairRule:
    id: int
    error_signature: str
    domain_mode: str
    root_cause: str
    verified_fix_rule: str
    timestamp: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class OracleRepairMemory:
    """SQLite-persisted memory of deterministic Track-A oracle-verified repairs."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        if db_path is None:
            db_path = Path(__file__).resolve().parent / "state" / "oracle_repair_memory.db"
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_hits = 0
        self._init_db()

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        try:
            conn.row_factory = sqlite3.Row
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS oracle_repairs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    error_signature TEXT NOT NULL,
                    domain_mode TEXT NOT NULL,
                    root_cause TEXT NOT NULL,
                    verified_fix_rule TEXT NOT NULL,
                    timestamp TEXT NOT NULL
                )
                """
            )

    def record_verified_repair(
        self,
        error_signature: str,
        domain_mode: str,
        root_cause: str,
        verified_fix_rule: str,
        oracle_passed: bool,
    ) -> Optional[VerifiedRepairRule]:
        """Record a repair ONLY when deterministic Track-A oracle passed."""
        if not oracle_passed or domain_mode not in ALLOWED_ORACLE_MODES:
            return None
        sig = (error_signature or "").strip()[:240]
        rc = (root_cause or "").strip()[:300]
        rule = (verified_fix_rule or "").strip()[:420]
        if not sig or not rule:
            return None
        ts = datetime.now(timezone.utc).isoformat()
        with self._conn() as conn:
            # Avoid exact duplicate signature+mode rows; refresh timestamp & rule
            existing = conn.execute(
                "SELECT id FROM oracle_repairs WHERE error_signature = ? AND domain_mode = ?",
                (sig, domain_mode),
            ).fetchone()
            if existing:
                conn.execute(
                    "UPDATE oracle_repairs SET root_cause = ?, verified_fix_rule = ?, timestamp = ? WHERE id = ?",
                    (rc, rule, ts, existing["id"]),
                )
                rid = int(existing["id"])
            else:
                cur = conn.execute(
                    "INSERT INTO oracle_repairs (error_signature, domain_mode, root_cause, verified_fix_rule, timestamp) VALUES (?, ?, ?, ?, ?)",
                    (sig, domain_mode, rc, rule, ts),
                )
                rid = int(cur.lastrowid)
        return VerifiedRepairRule(rid, sig, domain_mode, rc, rule, ts)

    def retrieve_top_rule(self, prompt: str, domain_mode: str = "") -> Optional[VerifiedRepairRule]:
        """Return top-1 matching verified repair rule (< 120 tokens) for prompt + domain_mode."""
        q_toks = set(re.findall(r"[a-z0-9_]{3,}", (prompt or "").lower()))
        if not q_toks and not domain_mode:
            return None
        with self._conn() as conn:
            if domain_mode:
                rows = conn.execute(
                    "SELECT * FROM oracle_repairs WHERE domain_mode = ? ORDER BY id DESC LIMIT 50",
                    (domain_mode,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM oracle_repairs ORDER BY id DESC LIMIT 50"
                ).fetchall()

        best: Tuple[float, Optional[VerifiedRepairRule]] = (0.0, None)
        for row in rows:
            blob = f"{row['error_signature']} {row['root_cause']} {row['verified_fix_rule']}".lower()
            r_toks = set(re.findall(r"[a-z0-9_]{3,}", blob))
            overlap = len(q_toks & r_toks)
            score = float(overlap) + (0.5 if domain_mode and row["domain_mode"] == domain_mode else 0.0)
            if score > best[0] and overlap >= 1:
                best = (
                    score,
                    VerifiedRepairRule(
                        id=int(row["id"]),
                        error_signature=row["error_signature"],
                        domain_mode=row["domain_mode"],
                        root_cause=row["root_cause"],
                        verified_fix_rule=row["verified_fix_rule"],
                        timestamp=row["timestamp"],
                    ),
                )
        if best[1] is not None:
            self.cache_hits += 1
        return best[1]

    def get_stats(self) -> Dict[str, int]:
        with self._conn() as conn:
            total = conn.execute("SELECT COUNT(*) AS c FROM oracle_repairs").fetchone()["c"]
        return {"total_verified_repairs": int(total), "cache_hits": int(self.cache_hits)}

    def format_compact_hint(self, rule: VerifiedRepairRule, max_chars: int = 420) -> str:
        text = f"[ORACLE-VERIFIED FIX RULE ({rule.domain_mode})]: {rule.verified_fix_rule}"
        return text[:max_chars]

    def list_all(self) -> List[VerifiedRepairRule]:
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM oracle_repairs ORDER BY id DESC").fetchall()
        return [
            VerifiedRepairRule(
                id=int(r["id"]),
                error_signature=r["error_signature"],
                domain_mode=r["domain_mode"],
                root_cause=r["root_cause"],
                verified_fix_rule=r["verified_fix_rule"],
                timestamp=r["timestamp"],
            )
            for r in rows
        ]
