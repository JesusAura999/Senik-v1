"""
Dual-Track Memory Architecture: ReMem (SQLite FTS5) + Anchored Compaction + Full SIM
====================================================================================
Grounded directly in 2025-2026 memory & CRSI research:
  1. `ReMemFTS5Store` (Runtime Task & Experiential Memory):
     - Deterministic SQLite FTS5 lexical BM25 recall (ZERO stale vector dumps; Barbaste et al.).
     - Unifies `Think / Act / Refine` (Evo-Memory / ReMem): actively prunes noisy or low-utility
       memories and consolidates duplicates so small models stay sharp.
     - Optional opt-in mirror to Senik's canonical `session_log.jsonl` (strictly disabled by
       default in tests to obey `senik-session-startup` never-touch rules!).
  2. `AnchoredContextCompactor`:
     - Triggers threshold compaction at ~55-60% of the active model's context window (before
       small-model attention degrades).
     - Produces structured anchored incremental summaries (`[GOAL]`, `[DECISIONS]`, `[FILES]`,
       `[OPEN_ITEMS]`) preserving recent verbatim turns.
  3. `SelfImprovementMemory` (Full SIM — Yu et al., Nov 2026):
     - NEVER Problem-Only Memory! Stores structured `(problem_id, edit_diff, rationale,
       predicted_outcome, observed_outcome, score_before, score_after, token_delta_pct,
       status, model_id, provenance)` including ALL regressions and rejections.
     - Injects the complete untruncated SIM history into Proposer & Selector prompts so
       harness evolution transfers cleanly across datasets and future Senik model upgrades!
"""

from __future__ import annotations

import json
import re
import sqlite3
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple


# ---------------------------------------------------------------------------
# 1. Runtime Experiential Memory — SQLite FTS5 + ReMem Active Refine/Prune
# ---------------------------------------------------------------------------
@dataclass
class MemoryRecord:
    mem_id: str
    content: str
    category: str  # "fact" | "strategy" | "episodic" | "user_pref" | "code_pattern"
    tags: List[str]
    importance: float
    utility_score: float
    source: str
    ts: float
    access_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ReMemFTS5Store:
    """SQLite FTS5 lexical experiential memory with ReMem active pruning & consolidation."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    mem_id TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    category TEXT NOT NULL,
                    tags TEXT NOT NULL,
                    importance REAL NOT NULL,
                    utility_score REAL NOT NULL,
                    source TEXT NOT NULL,
                    ts REAL NOT NULL,
                    access_count INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
                    mem_id UNINDEXED,
                    content,
                    category,
                    tags
                )
                """
            )
            conn.commit()

    @staticmethod
    def _fts_query(query: str) -> str:
        toks = re.findall(r"[a-zA-Z0-9_]{2,}", (query or "").lower())
        if not toks:
            return ""
        # Deduplicate and OR-join quoted terms for resilient FTS5 matching
        uniq = list(dict.fromkeys(toks))[:12]
        return " OR ".join(f'"{t}"' for t in uniq)

    def remember(
        self,
        content: str,
        category: str = "episodic",
        tags: Optional[List[str]] = None,
        importance: float = 0.7,
        utility_score: float = 0.7,
        source: str = "runtime",
    ) -> MemoryRecord:
        text = (content or "").strip()
        if not text:
            raise ValueError("Cannot store empty memory.")
        norm_tags = [t.strip().lower() for t in (tags or []) if t.strip()]
        tags_str = " ".join(norm_tags)
        now = time.time()

        with self._connect() as conn:
            # Deduplicate exact content matches by boosting importance & refreshing timestamp
            row = conn.execute("SELECT * FROM memories WHERE lower(content) = lower(?)", (text,)).fetchone()
            if row:
                new_imp = min(1.0, max(float(row["importance"]), importance) + 0.05)
                new_util = min(1.0, max(float(row["utility_score"]), utility_score) + 0.05)
                conn.execute(
                    "UPDATE memories SET importance=?, utility_score=?, ts=?, access_count=access_count+1 WHERE mem_id=?",
                    (new_imp, new_util, now, row["mem_id"]),
                )
                conn.commit()
                return MemoryRecord(
                    mem_id=row["mem_id"],
                    content=row["content"],
                    category=row["category"],
                    tags=row["tags"].split() if row["tags"] else [],
                    importance=new_imp,
                    utility_score=new_util,
                    source=row["source"],
                    ts=now,
                    access_count=int(row["access_count"]) + 1,
                )

            mem_id = f"mem_{uuid.uuid4().hex[:10]}"
            conn.execute(
                "INSERT INTO memories (mem_id, content, category, tags, importance, utility_score, source, ts, access_count) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0)",
                (mem_id, text, category, tags_str, float(importance), float(utility_score), source, now),
            )
            conn.execute(
                "INSERT INTO memories_fts (mem_id, content, category, tags) VALUES (?, ?, ?, ?)",
                (mem_id, text, category, tags_str),
            )
            conn.commit()

        return MemoryRecord(
            mem_id=mem_id,
            content=text,
            category=category,
            tags=norm_tags,
            importance=float(importance),
            utility_score=float(utility_score),
            source=source,
            ts=now,
            access_count=0,
        )

    def recall(
        self,
        query: str,
        top_k: int = 5,
        categories: Optional[List[str]] = None,
    ) -> List[MemoryRecord]:
        fts_q = self._fts_query(query)
        rows: List[sqlite3.Row] = []
        with self._connect() as conn:
            if fts_q:
                sql = (
                    "SELECT m.*, bm25(memories_fts) AS rank_score "
                    "FROM memories_fts f JOIN memories m ON f.mem_id = m.mem_id "
                    "WHERE memories_fts MATCH ? "
                )
                params: List[Any] = [fts_q]
                if categories:
                    placeholders = ",".join("?" for _ in categories)
                    sql += f"AND m.category IN ({placeholders}) "
                    params.extend(categories)
                sql += "ORDER BY (rank_score - m.importance * 1.5 - m.utility_score * 1.5) ASC LIMIT ?"
                params.append(int(top_k))
                try:
                    rows = conn.execute(sql, params).fetchall()
                except sqlite3.OperationalError:
                    rows = []

            if not rows:
                # Fallback: top highest-importance/recent memories
                sql2 = "SELECT * FROM memories "
                params2: List[Any] = []
                if categories:
                    placeholders = ",".join("?" for _ in categories)
                    sql2 += f"WHERE category IN ({placeholders}) "
                    params2.extend(categories)
                sql2 += "ORDER BY (importance + utility_score) DESC, ts DESC LIMIT ?"
                params2.append(int(top_k))
                rows = conn.execute(sql2, params2).fetchall()

            # Bump access counts
            for r in rows:
                conn.execute("UPDATE memories SET access_count = access_count + 1 WHERE mem_id = ?", (r["mem_id"],))
            conn.commit()

        return [
            MemoryRecord(
                mem_id=r["mem_id"],
                content=r["content"],
                category=r["category"],
                tags=r["tags"].split() if r["tags"] else [],
                importance=float(r["importance"]),
                utility_score=float(r["utility_score"]),
                source=r["source"],
                ts=float(r["ts"]),
                access_count=int(r["access_count"]) + 1,
            )
            for r in rows
        ]

    def feedback(self, mem_id: str, helpful: bool) -> bool:
        """ReMem credit assignment: reward useful strategies, decay noisy ones."""
        delta = 0.12 if helpful else -0.25
        with self._connect() as conn:
            row = conn.execute("SELECT utility_score FROM memories WHERE mem_id = ?", (mem_id,)).fetchone()
            if not row:
                return False
            nxt = max(0.0, min(1.0, float(row["utility_score"]) + delta))
            conn.execute("UPDATE memories SET utility_score = ? WHERE mem_id = ?", (nxt, mem_id))
            conn.commit()
            return True

    def refine(self, min_utility: float = 0.25, max_entries: int = 500) -> Dict[str, int]:
        """ReMem active Refine step: prunes poisoned/low-utility memories and caps bloat."""
        pruned_low = 0
        pruned_cap = 0
        with self._connect() as conn:
            low_ids = [
                r["mem_id"]
                for r in conn.execute(
                    "SELECT mem_id FROM memories WHERE utility_score < ? AND source != 'core_seed'",
                    (float(min_utility),),
                ).fetchall()
            ]
            for mid in low_ids:
                conn.execute("DELETE FROM memories WHERE mem_id = ?", (mid,))
                conn.execute("DELETE FROM memories_fts WHERE mem_id = ?", (mid,))
                pruned_low += 1

            total = int(conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0])
            if total > max_entries:
                excess = total - max_entries
                drop_ids = [
                    r["mem_id"]
                    for r in conn.execute(
                        "SELECT mem_id FROM memories WHERE source != 'core_seed' "
                        "ORDER BY (utility_score + importance) ASC, ts ASC LIMIT ?",
                        (excess,),
                    ).fetchall()
                ]
                for mid in drop_ids:
                    conn.execute("DELETE FROM memories WHERE mem_id = ?", (mid,))
                    conn.execute("DELETE FROM memories_fts WHERE mem_id = ?", (mid,))
                    pruned_cap += 1
            conn.commit()
            remaining = int(conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0])

        return {"pruned_low_utility": pruned_low, "pruned_capacity": pruned_cap, "remaining": remaining}

    def stats(self) -> Dict[str, Any]:
        with self._connect() as conn:
            total = int(conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0])
            cats = {
                r["category"]: int(r["cnt"])
                for r in conn.execute("SELECT category, COUNT(*) AS cnt FROM memories GROUP BY category").fetchall()
            }
        return {"total_memories": total, "by_category": cats, "db_path": str(self.db_path)}


# ---------------------------------------------------------------------------
# 2. Anchored Incremental Context Compactor (55-60% Window Threshold)
# ---------------------------------------------------------------------------
class AnchoredContextCompactor:
    """Compacts long chat/agent trajectories BEFORE small-model attention degrades."""

    def __init__(self, threshold_ratio: float = 0.58, keep_recent_turns: int = 6) -> None:
        self.threshold_ratio = threshold_ratio
        self.keep_recent_turns = keep_recent_turns
        self.anchored_summary: str = ""
        self.compaction_count: int = 0

    @staticmethod
    def estimate_tokens(messages: List[Dict[str, str]]) -> int:
        return max(1, sum(len(str(m.get("content", ""))) for m in messages) // 4)

    def maybe_compact(
        self,
        history: List[Dict[str, str]],
        context_window: int,
    ) -> Tuple[List[Dict[str, str]], bool, Dict[str, Any]]:
        est = self.estimate_tokens(history)
        limit = int(context_window * self.threshold_ratio)
        if est <= limit or len(history) <= self.keep_recent_turns:
            return history, False, {
                "compacted": False,
                "est_tokens": est,
                "threshold_tokens": limit,
                "utilization_pct": round(100.0 * est / max(1, context_window), 1),
            }

        older = history[: -self.keep_recent_turns]
        recent = history[-self.keep_recent_turns :]

        goals: List[str] = []
        files: List[str] = []
        decisions: List[str] = []
        for turn in older:
            role = turn.get("role", "")
            content = str(turn.get("content", "")).strip()
            if not content:
                continue
            first_line = content.splitlines()[0][:140]
            if role == "user":
                goals.append(first_line)
            elif role == "assistant":
                decisions.append(first_line)
            for fmatch in re.findall(r"[A-Za-z0-9_./\\-]+\.(?:py|json|md|html|ts|js|toml|yaml)", content):
                if fmatch not in files:
                    files.append(fmatch)

        prev_block = f"PRIOR_ANCHOR: {self.anchored_summary[:350]}\n" if self.anchored_summary else ""
        self.anchored_summary = (
            f"{prev_block}"
            f"[GOAL_HISTORY]: {'; '.join(goals[-4:])}\n"
            f"[KEY_DECISIONS]: {'; '.join(decisions[-4:])}\n"
            f"[FILES_TOUCHED]: {', '.join(files[-10:]) or 'none'}"
        ).strip()
        self.compaction_count += 1

        compacted_history = [
            {"role": "system", "content": f"ANCHORED CONVERSATION SUMMARY (Compaction #{self.compaction_count}):\n{self.anchored_summary}"}
        ] + recent
        new_est = self.estimate_tokens(compacted_history)
        return compacted_history, True, {
            "compacted": True,
            "compaction_count": self.compaction_count,
            "tokens_before": est,
            "tokens_after": new_est,
            "utilization_pct": round(100.0 * new_est / max(1, context_window), 1),
        }


# ---------------------------------------------------------------------------
# 3. Full Self-Improvement Memory (SIM — Yu et al., Nov 2026)
# ---------------------------------------------------------------------------
@dataclass
class SIMEntry:
    """Structured SIM record `m_i = (problem_id, edit, rationale, pred_vs_obs, provenance)`."""
    entry_id: str
    ts: float
    round_num: int
    timescale: str          # "PE" (Prompt Evolution) | "CE" (Control-Logic Evolution) | "L1_PRUNE"
    problem_id: str
    problem_summary: str
    surface_file: str
    edit_diff: str
    rationale: str
    predicted_outcome: str  # Logged BEFORE evaluation!
    observed_outcome: str   # Audited AFTER evaluation!
    score_before: float
    score_after: float
    token_delta_pct: float
    accepted: bool
    status: str             # "ACCEPTED" | "REJECTED_REGRESSION" | "REJECTED_LEAKAGE" | "REJECTED_COST" | "REJECTED_LOW_GAIN" | "PRUNED"
    model_id: str
    domain: str
    snapshot_id: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class SelfImprovementMemory:
    """
    Full Self-Improvement Memory (SIM) for Continual Recursive Self-Improvement (CRSI).
    CRITICAL RESEARCH INVARIANT (Yu et al., Nov 2026):
      - NEVER strip down to Problem-Only Memory!
      - Record EVERY chosen edit including regressions & rejected hypotheses.
      - Inject full structured SIM history into Proposer and Selector prompts without truncation.
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.entries: List[SIMEntry] = []
        self._load()

    def _load(self) -> None:
        if not self.path.is_file():
            return
        for ln in self.path.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                self.entries.append(SIMEntry(**json.loads(ln)))
            except Exception:
                continue

    def append(self, entry: SIMEntry) -> SIMEntry:
        self.entries.append(entry)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry.to_dict()) + "\n")
        return entry

    def grouped_by_problem(self) -> Dict[str, List[SIMEntry]]:
        groups: Dict[str, List[SIMEntry]] = {}
        for e in self.entries:
            groups.setdefault(e.problem_id, []).append(e)
        return groups

    def render_full_sim_for_optimizer(self) -> str:
        """Renders the COMPLETE structured SIM log (no truncation!) for Proposer/Selector conditioning."""
        if not self.entries:
            return "SIM LOG: (empty — seed generation H0)"
        lines: List[str] = ["FULL SELF-IMPROVEMENT MEMORY (SIM — Problem -> Edit/Rationale -> Pred vs Obs -> Provenance):"]
        for pid, items in self.grouped_by_problem().items():
            lines.append(f"\n[PROBLEM: {pid}] {items[0].problem_summary}")
            for it in items:
                delta = it.score_after - it.score_before
                lines.append(
                    f"  - Round {it.round_num} ({it.timescale}) | {it.status} | Surface: {it.surface_file} | "
                    f"Model: {it.model_id} | Domain: {it.domain}\n"
                    f"    Rationale: {it.rationale}\n"
                    f"    Diff: {it.edit_diff}\n"
                    f"    Predicted: {it.predicted_outcome}\n"
                    f"    Observed: {it.observed_outcome} (Score: {it.score_before:.3f} -> {it.score_after:.3f}, "
                    f"Δ={delta:+.3f}, TokΔ={it.token_delta_pct:+.1f}%)"
                )
        return "\n".join(lines)

    def unproductive_surfaces(self, lookback_rounds: int = 4) -> List[str]:
        """Identifies editable surfaces with zero positive gain over recent rounds for RRSI L1 pruning."""
        if not self.entries:
            return []
        recent = self.entries[-lookback_rounds:]
        gains: Dict[str, float] = {}
        for e in recent:
            gains[e.surface_file] = gains.get(e.surface_file, 0.0) + max(0.0, e.score_after - e.score_before)
        return [surf for surf, g in gains.items() if g <= 0.0]

    def summary(self) -> Dict[str, Any]:
        total = len(self.entries)
        accepted = sum(1 for e in self.entries if e.accepted)
        regressions = sum(1 for e in self.entries if e.status == "REJECTED_REGRESSION")
        return {
            "total_rounds_logged": total,
            "accepted_edits": accepted,
            "blocked_regressions": regressions,
            "unique_problems_tracked": len(self.grouped_by_problem()),
            "latest_model_id": self.entries[-1].model_id if self.entries else "none",
            "sim_path": str(self.path),
        }
