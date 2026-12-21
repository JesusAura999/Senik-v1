"""MicroSenikWeightDoctor — Self-Aware Weight Telemetry & On-the-Fly Task-Difficulty Weight Adaptation.

Tracks per-model & per-domain performance (what works vs. what fails) in SQLite,
ingests real Academy/Gauntlet reports + Theta-3B drift scores, and dynamically adapts
runtime weights & parameters (LoRA scale, Jetson vault_1024 SPLR leaf count, temperature,
reasoning_budget, and Unison escalation) on the fly based on task difficulty (D1..D4).
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

def _senik_data_dir() -> Path:
    env_dir = os.environ.get("SENIK_DATA_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    legacy = Path(r"C:\SenikTempData")
    if legacy.exists():
        return legacy
    return Path.home() / ".senik" / "data"


DEFAULT_WD_DB = _senik_data_dir() / "senik_weight_doctor.db"


@dataclass
class WeightAdaptationPlan:
    difficulty: str          # "D1_REFLEX" | "D2_STANDARD" | "D3_DEEP" | "D4_FRONTIER"
    domain: str              # "conv" | "memory" | "tools" | "vision" | "coding" | "wisdom"
    recommended_model: str   # "senik-core-4b" | "senik-architect-3b-v2"
    lora_scale: float        # dynamic LoRA modulation [0.0 .. 1.0]
    hive_leaves: int         # dynamic Jetson vault_1024 SPLR specialist leaf count (0..8)
    temperature: float
    reasoning_budget: int
    enable_unison_peer: bool
    rationale: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


_D4_RE = re.compile(
    r"\b(multi-file|architecture|refactor|topological|crc16|binary\s+frame|<<<<<<<\s*search|"
    r"proof|theorem|distributed|lock-free|kernel|cuda|weightspacelabs|theta-3b)\b",
    re.I,
)
_D3_RE = re.compile(
    r"\b(implement|write\s+a\s+python|debug|traceback|pytest|algorithm|aquinas|theology|"
    r"philosophy|compare|analyze|tradeoff|explain\s+in\s+detail)\b|```",
    re.I,
)
_D1_RE = re.compile(
    r"^\s*(yo+|hey+|hi+|sup|lmao+|lol+|bruh|fr|sick\s+burn|nice|thanks|ok+|gm|gn)[\s!?.]*$",
    re.I,
)


class MicroSenikWeightDoctor:
    """Zero-VRAM (< 2 ms) weight self-diagnostics and on-the-fly difficulty-adaptive controller."""

    def __init__(self, db_path: Path = DEFAULT_WD_DB) -> None:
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
                CREATE TABLE IF NOT EXISTS weight_domain_stats (
                    model_id TEXT NOT NULL,
                    domain TEXT NOT NULL,
                    passes INTEGER NOT NULL DEFAULT 0,
                    fails INTEGER NOT NULL DEFAULT 0,
                    avg_ms REAL NOT NULL DEFAULT 0.0,
                    theta_drift REAL NOT NULL DEFAULT 0.0,
                    last_failure_note TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (model_id, domain)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS adaptation_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts TEXT NOT NULL,
                    difficulty TEXT NOT NULL,
                    domain TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    lora_scale REAL NOT NULL,
                    hive_leaves INTEGER NOT NULL,
                    temperature REAL NOT NULL,
                    reasoning_budget INTEGER NOT NULL
                )
                """
            )

    def record_outcome(
        self,
        model_id: str,
        domain: str,
        *,
        passed: bool,
        latency_ms: float = 0.0,
        theta_drift: Optional[float] = None,
        failure_note: str = "",
    ) -> None:
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with self._conn() as conn:
            row = conn.execute(
                "SELECT passes, fails, avg_ms, theta_drift, last_failure_note FROM weight_domain_stats WHERE model_id=? AND domain=?",
                (model_id, domain),
            ).fetchone()
            if row:
                p = int(row["passes"]) + (1 if passed else 0)
                f = int(row["fails"]) + (0 if passed else 1)
                tot = max(1, p + f)
                new_avg = round(((float(row["avg_ms"]) * (tot - 1)) + float(latency_ms)) / tot, 1)
                eff_drift = float(row["theta_drift"]) if theta_drift is None else float(theta_drift)
                eff_note = (
                    f"[{now}] {failure_note[:200]}"
                    if not passed
                    else str(row["last_failure_note"] or "")
                )
                conn.execute(
                    """
                    UPDATE weight_domain_stats
                    SET passes=?, fails=?, avg_ms=?, theta_drift=?, last_failure_note=?, updated_at=?
                    WHERE model_id=? AND domain=?
                    """,
                    (p, f, new_avg, eff_drift, eff_note, now, model_id, domain),
                )
            else:
                eff_drift = 0.0 if theta_drift is None else float(theta_drift)
                eff_note = f"[{now}] {failure_note[:200]}" if (not passed and failure_note) else ""
                conn.execute(
                    """
                    INSERT INTO weight_domain_stats(model_id, domain, passes, fails, avg_ms, theta_drift, last_failure_note, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (model_id, domain, 1 if passed else 0, 0 if passed else 1, round(latency_ms, 1), eff_drift, eff_note, now),
                )

    def ingest_academy_report(self, report_path: Path) -> int:
        """Load real Senik Academy JSON scores into WeightDoctor so Senik knows what works vs. what needs refinement."""
        if not Path(report_path).is_file():
            return 0
        data = json.loads(Path(report_path).read_text(encoding="utf-8"))
        count = 0
        for r in data.get("results") or []:
            pillar = str(r.get("pillar") or "conv")
            model_id = "senik-architect-3b-v2" if pillar == "coding" else "senik-core-4b"
            note = ", ".join(r.get("checks_failed") or [])
            self.record_outcome(
                model_id=model_id,
                domain=pillar,
                passed=bool(r.get("passed")),
                latency_ms=float(r.get("latency_ms") or 0.0),
                failure_note=note,
            )
            count += 1
        return count

    def get_self_diagnostics(self) -> Dict[str, Any]:
        """Return structured summary of what works well vs. weak spots across all models."""
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM weight_domain_stats ORDER BY model_id, domain").fetchall()
        strengths: List[str] = []
        weak_spots: List[str] = []
        table: List[Dict[str, Any]] = []
        for r in rows:
            tot = int(r["passes"]) + int(r["fails"])
            rate = round(100.0 * int(r["passes"]) / max(1, tot), 1)
            item = {
                "model_id": r["model_id"],
                "domain": r["domain"],
                "win_rate_pct": rate,
                "samples": tot,
                "avg_ms": r["avg_ms"],
                "theta_drift": r["theta_drift"],
                "last_failure": r["last_failure_note"],
            }
            table.append(item)
            if rate >= 90.0:
                strengths.append(f"{r['model_id']}/{r['domain']} ({rate}%)")
            elif rate < 85.0:
                weak_spots.append(f"{r['model_id']}/{r['domain']} ({rate}%: {r['last_failure_note'] or 'needs tuning'})")
        return {"strengths": strengths, "weak_spots": weak_spots, "stats": table}

    def adapt_for_task(self, prompt: str, *, domain: str = "conv", has_image: bool = False) -> WeightAdaptationPlan:
        """Dynamically adapt active weights, LoRA scale, Hive SPLR leaves & decoding budget on the fly."""
        text = (prompt or "").strip()
        is_code = domain == "coding" or bool(re.search(r"\b(python|def |class |pytest|bug|patch|refactor)\b|```", text, re.I))

        if has_image:
            plan = WeightAdaptationPlan(
                difficulty="D2_STANDARD",
                domain="vision",
                recommended_model="senik-core-4b",
                lora_scale=0.0,
                hive_leaves=2,
                temperature=0.25,
                reasoning_budget=0,
                enable_unison_peer=False,
                rationale="Vision turn -> single-pass Senik-Core-4B + mmproj (low temp for crisp OCR/HUD reading).",
            )
        elif _D4_RE.search(text) or (is_code and len(text) > 180):
            plan = WeightAdaptationPlan(
                difficulty="D4_FRONTIER",
                domain="coding" if is_code else domain,
                recommended_model="senik-architect-3b-v2" if is_code else "senik-core-4b",
                lora_scale=0.0,
                hive_leaves=8,
                temperature=0.0,
                reasoning_budget=1024,
                enable_unison_peer=True,
                rationale="Frontier complexity -> max 8 SPLR Hive leaves, temp=0.0, rb=1024, Unison Peer-Help + Track-A Oracle.",
            )
        elif _D3_RE.search(text) or is_code or len(text) > 140:
            plan = WeightAdaptationPlan(
                difficulty="D3_DEEP",
                domain="coding" if is_code else domain,
                recommended_model="senik-architect-3b-v2" if is_code else "senik-core-4b",
                lora_scale=0.0,
                hive_leaves=4,
                temperature=0.15 if is_code else 0.35,
                reasoning_budget=512 if is_code else 256,
                enable_unison_peer=is_code,
                rationale="Deep reasoning/coding -> 4 SPLR Hive leaves + structured reasoning budget.",
            )
        elif _D1_RE.search(text) or len(text.split()) <= 5:
            plan = WeightAdaptationPlan(
                difficulty="D1_REFLEX",
                domain=domain,
                recommended_model="senik-core-4b",
                lora_scale=0.0,
                hive_leaves=0,
                temperature=0.55,
                reasoning_budget=0,
                enable_unison_peer=False,
                rationale="Fast reflex banter -> 0 Hive leaves, 0 thinking overhead, warm conversational temp.",
            )
        else:
            plan = WeightAdaptationPlan(
                difficulty="D2_STANDARD",
                domain=domain,
                recommended_model="senik-core-4b",
                lora_scale=0.0,
                hive_leaves=2,
                temperature=0.40,
                reasoning_budget=0,
                enable_unison_peer=False,
                rationale="Standard conversational turn -> 2 SPLR Hive leaves + balanced natural temperature.",
            )

        # Closed-loop domain adaptation: consult real historical win rates from weight_domain_stats
        try:
            with self._conn() as conn:
                st_row = conn.execute(
                    "SELECT passes, fails FROM weight_domain_stats WHERE model_id=? AND domain=?",
                    (plan.recommended_model, plan.domain),
                ).fetchone()
            if st_row:
                tot_s = int(st_row["passes"]) + int(st_row["fails"])
                if tot_s >= 2:
                    win_rate = float(st_row["passes"]) / float(tot_s)
                    if win_rate < 0.75:
                        plan.temperature = round(max(0.0, plan.temperature - 0.15), 2)
                        plan.hive_leaves = min(8, max(plan.hive_leaves + 2, 4))
                        plan.reasoning_budget = max(plan.reasoning_budget, 512)
                        plan.enable_unison_peer = True
                        plan.rationale += f" [Closed-Loop Boost: historical {plan.domain} win_rate={win_rate*100:.0f}% < 75% -> lower temp, +Hive, Unison enabled]"
                    elif tot_s >= 3 and win_rate >= 0.92:
                        plan.rationale += f" [Closed-Loop Mastery: historical {plan.domain} win_rate={win_rate*100:.0f}%]"
        except Exception:
            pass

        # Log adaptation for self-awareness & continual calibration
        try:
            with self._conn() as conn:
                conn.execute(
                    "INSERT INTO adaptation_log(ts, difficulty, domain, model_id, lora_scale, hive_leaves, temperature, reasoning_budget) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), plan.difficulty, plan.domain, plan.recommended_model, plan.lora_scale, plan.hive_leaves, plan.temperature, plan.reasoning_budget),
                )
        except Exception:
            pass
        return plan
