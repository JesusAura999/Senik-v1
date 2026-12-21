"""Muse-Grade Proactivity Daemon for MultiAgenticSenik (SQLite WAL + ProAct Utility Gate)."""
from __future__ import annotations

import json
import os
import re
import sqlite3
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, time as dtime, timezone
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


MULTI_DIR = Path(__file__).resolve().parent.parent
DEFAULT_PULSE_DB = MULTI_DIR / "morph_harness" / "state" / "senik_pulse.db"
DEFAULT_HARVEST_PATH = MULTI_DIR / "training" / "datasets" / "crucible_harvest_dpo.jsonl"

VALID_INTENT_STATUSES = ("watching", "drafted", "surfaced", "approved", "dismissed")
VALID_TAINTS = ("TRUSTED", "PRIVATE_USER_DATA", "UNTRUSTED_EXTERNAL")
VALID_CARTRIDGE_MODES = ("FORGE", "AXIOM", "CHRONOS", "HITL_MASTER_KEY")
_ID_RE = re.compile(r"^(?:apr|int|ev|dl)_[0-9a-f]{6,32}$")
_SECRET_LEAK_RE = re.compile(r"\b(hf_[A-Za-z0-9]{10,}|sk-[A-Za-z0-9]{10,}|ghp_[A-Za-z0-9]{10,}|ironic\.999)\b", re.I)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def validate_pulse_id(item_id: str) -> str:
    s = (item_id or "").strip()
    if not _ID_RE.fullmatch(s):
        raise ValueError(f"Invalid pulse/approval ID: {item_id!r}")
    return s


def is_quiet_hours(now: Optional[datetime] = None) -> bool:
    """Quiet hours: 23:30 to 08:00 local time."""
    dt = now or datetime.now()
    t = dt.time()
    return t >= dtime(23, 30) or t < dtime(8, 0)


def route_proactive_candidate(
    *,
    utility: float,
    interruption_cost: float,
    urgent: bool = False,
    now: Optional[datetime] = None,
) -> Tuple[str, float]:
    """ProAct utility gate: net = utility - interruption_cost -> push | digest | silent."""
    net = round(float(utility) - float(interruption_cost), 4)
    quiet = is_quiet_hours(now)
    if quiet and not urgent:
        return ("digest" if net >= 0.15 else "silent"), net
    if net >= 0.45 or (urgent and net >= 0.15):
        return "push", net
    if net >= 0.15:
        return "digest", net
    return "silent", net


class SenikPulseDaemon:
    """Zero-LLM deterministic watchers, ProAct router, approval queue, and sleep consolidation."""

    def __init__(
        self,
        db_path: Optional[Path] = None,
        *,
        harvest_path: Optional[Path] = None,
        temp_data_dir: Optional[Path] = None,
        is_locked_fn: Optional[Callable[[], bool]] = None,
    ) -> None:
        self.db_path = Path(db_path) if db_path else DEFAULT_PULSE_DB
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.harvest_path = Path(harvest_path) if harvest_path else DEFAULT_HARVEST_PATH
        self.temp_data_dir = Path(temp_data_dir) if temp_data_dir else _senik_data_dir()
        self._active_mode: str = "DEFAULT"
        self._desk_present: Optional[bool] = None
        self._last_harvest_count: int = 0
        self._seen_run_files: set[str] = set()
        self.max_hops: int = 2
        self._event_cooldowns: Dict[str, float] = {}
        self._sse_subscribers: List[Any] = []
        self._barge_in_event: Optional[Any] = None
        self._last_turn_meta: Dict[str, Any] = {}
        self._is_locked_fn = is_locked_fn
        self._init_schema()

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA busy_timeout=5000;")
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._conn() as c:
            c.executescript(
                """
                CREATE TABLE IF NOT EXISTS pulse_events (
                    event_id TEXT PRIMARY KEY,
                    source TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    taint TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS proactive_intents (
                    intent_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    body TEXT NOT NULL,
                    utility REAL NOT NULL,
                    interruption_cost REAL NOT NULL,
                    route_tier TEXT NOT NULL,
                    status TEXT NOT NULL,
                    urgent INTEGER NOT NULL DEFAULT 0,
                    grounding_event_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (grounding_event_id) REFERENCES pulse_events(event_id)
                );
                CREATE TABLE IF NOT EXISTS approval_queue (
                    approval_id TEXT PRIMARY KEY,
                    tool_name TEXT NOT NULL,
                    intent_type TEXT NOT NULL,
                    taint TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    grounding_event_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    decided_at TEXT
                );
                CREATE TABLE IF NOT EXISTS deadlines (
                    deadline_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    due_iso TEXT NOT NULL,
                    urgent INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'active',
                    created_at TEXT NOT NULL
                );
                """
            )

    def record_event(self, *, source: str, event_type: str, payload: Dict[str, Any], taint: str = "TRUSTED") -> str:
        if taint not in VALID_TAINTS:
            raise ValueError(f"Invalid taint tag: {taint}")
        ev_id = f"ev_{uuid.uuid4().hex[:12]}"
        clean_json = _SECRET_LEAK_RE.sub("[REDACTED]", json.dumps(payload, ensure_ascii=False))
        with self._conn() as c:
            c.execute(
                "INSERT INTO pulse_events (event_id, source, event_type, payload_json, taint, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (ev_id, source, event_type, clean_json, taint, _now_iso()),
            )
        return ev_id

    def create_intent(
        self,
        *,
        title: str,
        body: str,
        utility: float,
        interruption_cost: float,
        grounding_event_id: str,
        urgent: bool = False,
        status: str = "drafted",
        now: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        if status not in VALID_INTENT_STATUSES:
            raise ValueError(f"Invalid intent status: {status}")
        validate_pulse_id(grounding_event_id)
        if _SECRET_LEAK_RE.search(f"{title}\n{body}"):
            raise ValueError("Secret leak detected in proactive intent")
        route_tier, net = route_proactive_candidate(
            utility=utility, interruption_cost=interruption_cost, urgent=urgent, now=now
        )
        iid = f"int_{uuid.uuid4().hex[:12]}"
        ts = _now_iso()
        with self._conn() as c:
            c.execute(
                """
                INSERT INTO proactive_intents
                (intent_id, title, body, utility, interruption_cost, route_tier, status, urgent, grounding_event_id, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (iid, title, body, float(utility), float(interruption_cost), route_tier, status, int(urgent), grounding_event_id, ts, ts),
            )
        return {"intent_id": iid, "route_tier": route_tier, "net_score": net, "status": status}

    def enqueue_approval(
        self,
        *,
        tool_name: str,
        intent_type: str,
        taint: str,
        payload: Dict[str, Any],
        grounding_event_id: str,
    ) -> Dict[str, Any]:
        """Queue a mutating or untrusted action for CreatorLock / HITL_MASTER_KEY approval."""
        if taint not in VALID_TAINTS:
            raise ValueError(f"Invalid taint: {taint}")
        validate_pulse_id(grounding_event_id)
        requires_approval = (intent_type == "mutating") or (taint == "UNTRUSTED_EXTERNAL")
        aid = f"apr_{uuid.uuid4().hex[:12]}"
        status = "pending" if requires_approval else "approved"
        with self._conn() as c:
            c.execute(
                """
                INSERT INTO approval_queue
                (approval_id, tool_name, intent_type, taint, payload_json, status, grounding_event_id, created_at, decided_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (aid, tool_name, intent_type, taint, json.dumps(payload), status, grounding_event_id, _now_iso(), None if requires_approval else _now_iso()),
            )
        return {"approval_id": aid, "status": status, "requires_approval": requires_approval}

    def decide_item(self, item_id: str, action: str) -> Dict[str, Any]:
        """Approve or dismiss an approval_queue item or proactive_intent cleanly."""
        vid = validate_pulse_id(item_id)
        if action not in ("approve", "dismiss"):
            raise ValueError(f"Unsupported action: {action}")
        new_status = "approved" if action == "approve" else "dismissed"
        ts = _now_iso()
        with self._conn() as c:
            c.execute("BEGIN IMMEDIATE")
            if vid.startswith("apr_"):
                cur = c.execute("UPDATE approval_queue SET status=?, decided_at=? WHERE approval_id=?", (new_status, ts, vid))
            else:
                cur = c.execute("UPDATE proactive_intents SET status=?, updated_at=? WHERE intent_id=?", (new_status, ts, vid))
            if (cur.rowcount or 0) == 0:
                raise KeyError(f"Item not found: {vid}")
        return {"ok": True, "item_id": vid, "status": new_status}

    def poll_training_watcher(self, *, harvest_threshold: int = 5, now: Optional[datetime] = None) -> List[Dict[str, Any]]:
        """Zero-LLM watcher for portable data dir training reports and crucible_harvest_dpo.jsonl thresholds."""
        created: List[Dict[str, Any]] = []
        if self.harvest_path.is_file():
            cnt = sum(1 for ln in self.harvest_path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip())
            if cnt >= harvest_threshold and cnt != self._last_harvest_count:
                self._last_harvest_count = cnt
                ev = self.record_event(
                    source="training_watcher",
                    event_type="harvest_threshold",
                    payload={"count": cnt, "path": str(self.harvest_path.name)},
                )
                created.append(self.create_intent(
                    title="Crucible DPO Harvest Threshold Reached",
                    body=f"{cnt} adversarial failures staged in {self.harvest_path.name} for review.",
                    utility=0.72,
                    interruption_cost=0.20,
                    grounding_event_id=ev,
                    now=now,
                ))
        try:
            from MultiAgenticSenik.morph_harness.compaction_harvester import get_harvest_stats
            hstats = get_harvest_stats()
            sft_n = int(hstats.get("compaction_sft_rows", 0))
            dpo_n = int(hstats.get("compaction_dpo_pairs", 0))
            sig = (sft_n, dpo_n)
            if (sft_n >= 50 or dpo_n >= 25) and sig != getattr(self, "_last_compaction_sig", None):
                self._last_compaction_sig = sig
                ev2 = self.record_event(
                    source="training_watcher",
                    event_type="compaction_harvest_ready",
                    payload={"compaction_sft_rows": sft_n, "compaction_dpo_pairs": dpo_n},
                )
                created.append(self.create_intent(
                    title="Compaction Learning Harvest Ready for Review",
                    body=f"{sft_n} verified SFT rows and {dpo_n} verified DPO pairs are staged for Creator approval (no auto-training).",
                    utility=0.75,
                    interruption_cost=0.18,
                    grounding_event_id=ev2,
                    now=now,
                ))
        except Exception:
            pass
        if self.temp_data_dir.is_dir():
            for fp in sorted(self.temp_data_dir.glob("crucible_*.json")):
                if fp.name in self._seen_run_files:
                    continue
                self._seen_run_files.add(fp.name)
                ev = self.record_event(source="training_watcher", event_type="crucible_run_artifact", payload={"file": fp.name})
                created.append(self.create_intent(
                    title=f"Crucible Run Completed ({fp.name})",
                    body=f"New crucible artifact written: {fp.name}.",
                    utility=0.45,
                    interruption_cost=0.20,
                    grounding_event_id=ev,
                    now=now,
                ))
        return created

    def add_deadline(self, *, title: str, due_iso: str, urgent: bool = False) -> str:
        did = f"dl_{uuid.uuid4().hex[:10]}"
        with self._conn() as c:
            c.execute(
                "INSERT INTO deadlines (deadline_id, title, due_iso, urgent, status, created_at) VALUES (?, ?, ?, ?, 'active', ?)",
                (did, title, due_iso, int(urgent), _now_iso()),
            )
        return did

    def poll_deadlines(self, *, now: Optional[datetime] = None) -> List[Dict[str, Any]]:
        cur = (now or datetime.now(timezone.utc)).isoformat()
        created: List[Dict[str, Any]] = []
        with self._conn() as c:
            due = c.execute("SELECT deadline_id, title, due_iso, urgent FROM deadlines WHERE status='active' AND due_iso <= ?", (cur,)).fetchall()
            for did, title, due_iso, urgent in due:
                c.execute("UPDATE deadlines SET status='triggered' WHERE deadline_id=?", (did,))
                ev = self.record_event(source="deadline_watcher", event_type="deadline_due", payload={"deadline_id": did, "title": title, "due_iso": due_iso})
                created.append(self.create_intent(
                    title=f"Deadline Due: {title}",
                    body=f"Scheduled reminder '{title}' reached due time ({due_iso}).",
                    utility=0.80 if urgent else 0.60,
                    interruption_cost=0.20,
                    grounding_event_id=ev,
                    urgent=bool(urgent),
                    now=now,
                ))
        return created

    def ingest_telemetry(self, payload: Dict[str, Any], *, now: Optional[datetime] = None) -> Dict[str, Any]:
        """Handle ESP32 ultrasonic presence or RFID cartridge taps (FORGE/AXIOM/CHRONOS/HITL_MASTER_KEY)."""
        ev = self.record_event(source="esp32_telemetry", event_type=str(payload.get("event_type") or "telemetry"), payload=payload)
        if "present" in payload:
            self._desk_present = bool(payload["present"])
        mode = str(payload.get("cartridge_mode") or "").strip().upper()
        approved_id = ""
        if mode in VALID_CARTRIDGE_MODES:
            if mode == "HITL_MASTER_KEY":
                pending = self.list_approvals(status="pending", limit=1)
                if pending:
                    approved_id = pending[0]["approval_id"]
                    self.decide_item(approved_id, "approve")
            else:
                self._active_mode = mode
        return {"ok": True, "event_id": ev, "active_mode": self._active_mode, "desk_present": self._desk_present, "hitl_approved_id": approved_id}

    def consolidate_sleep_cycle(self, *, max_events: int = 8, now: Optional[datetime] = None) -> List[Dict[str, Any]]:
        """Guarded sleep-time consolidation: drafts concise briefs strictly grounded in pulse_events."""
        drafted: List[Dict[str, Any]] = []
        with self._conn() as c:
            rows = c.execute(
                "SELECT event_id, source, event_type, payload_json FROM pulse_events ORDER BY created_at DESC LIMIT ?",
                (int(max_events),),
            ).fetchall()
        for ev_id, src, etype, pjson in rows:
            if _SECRET_LEAK_RE.search(pjson):
                continue
            drafted.append(self.create_intent(
                title=f"Idle Brief ({src}: {etype})",
                body=f"[event={ev_id}] {pjson[:220]}",
                utility=0.35,
                interruption_cost=0.15,
                grounding_event_id=ev_id,
                status="drafted",
                now=now,
            ))
        return drafted

    def list_intents(self, *, status: Optional[str] = None, limit: int = 20) -> List[Dict[str, Any]]:
        with self._conn() as c:
            if status:
                rows = c.execute(
                    "SELECT intent_id, title, body, utility, interruption_cost, route_tier, status, urgent, grounding_event_id, created_at FROM proactive_intents WHERE status=? ORDER BY created_at DESC LIMIT ?",
                    (status, int(limit)),
                ).fetchall()
            else:
                rows = c.execute(
                    "SELECT intent_id, title, body, utility, interruption_cost, route_tier, status, urgent, grounding_event_id, created_at FROM proactive_intents ORDER BY created_at DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
        return [
            {"intent_id": r[0], "title": r[1], "body": r[2], "utility": r[3], "interruption_cost": r[4], "route_tier": r[5], "status": r[6], "urgent": bool(r[7]), "grounding_event_id": r[8], "created_at": r[9]}
            for r in rows
        ]

    def list_approvals(self, *, status: Optional[str] = "pending", limit: int = 20) -> List[Dict[str, Any]]:
        with self._conn() as c:
            if status:
                rows = c.execute(
                    "SELECT approval_id, tool_name, intent_type, taint, payload_json, status, grounding_event_id, created_at FROM approval_queue WHERE status=? ORDER BY created_at ASC LIMIT ?",
                    (status, int(limit)),
                ).fetchall()
            else:
                rows = c.execute(
                    "SELECT approval_id, tool_name, intent_type, taint, payload_json, status, grounding_event_id, created_at FROM approval_queue ORDER BY created_at ASC LIMIT ?",
                    (int(limit),),
                ).fetchall()
        return [
            {"approval_id": r[0], "tool_name": r[1], "intent_type": r[2], "taint": r[3], "payload": json.loads(r[4]), "status": r[5], "grounding_event_id": r[6], "created_at": r[7]}
            for r in rows
        ]

    def get_status(self) -> Dict[str, Any]:
        with self._conn() as c:
            ev_cnt = c.execute("SELECT COUNT(*) FROM pulse_events").fetchone()[0]
            int_cnt = c.execute("SELECT COUNT(*) FROM proactive_intents").fetchone()[0]
            pend_cnt = c.execute("SELECT COUNT(*) FROM approval_queue WHERE status='pending'").fetchone()[0]
        h_sft, h_dpo = 0, 0
        try:
            from MultiAgenticSenik.morph_harness.compaction_harvester import get_harvest_stats
            hs = get_harvest_stats()
            h_sft = int(hs.get("compaction_sft_rows", 0))
            h_dpo = int(hs.get("compaction_dpo_pairs", 0))
        except Exception:
            pass
        return {
            "ok": True,
            "active_mode": self._active_mode,
            "desk_present": self._desk_present,
            "esp32": "standby/unplugged",
            "quiet_hours": is_quiet_hours(),
            "events_total": ev_cnt,
            "intents_total": int_cnt,
            "pending_approvals": pend_cnt,
            "compaction_sft_rows": h_sft,
            "compaction_dpo_pairs": h_dpo,
        }

    # ── v2 Software-Only Proactivity: TTL Anti-Cascade Bus, Idle Self-Review & Morning /brief ──

    def _ensure_barge_in_event(self) -> Any:
        import asyncio
        if self._barge_in_event is None:
            self._barge_in_event = asyncio.Event()
        return self._barge_in_event

    def signal_barge_in(self) -> None:
        """Immediately wake/cancel any idle self-review when a live chat or voice turn starts."""
        ev = self._barge_in_event
        if ev is not None:
            try:
                ev.set()
            except Exception:
                pass

    def clear_barge_in(self) -> None:
        ev = self._barge_in_event
        if ev is not None:
            try:
                ev.clear()
            except Exception:
                pass

    def subscribe_events(self) -> Any:
        import asyncio
        q: asyncio.Queue = asyncio.Queue(maxsize=32)
        self._sse_subscribers.append(q)
        return q

    def unsubscribe_events(self, q: Any) -> None:
        try:
            self._sse_subscribers.remove(q)
        except ValueError:
            pass

    def emit_proactive_event(
        self,
        event_type: str,
        payload: Dict[str, Any],
        *,
        hop: int = 0,
        cooldown_s: float = 30.0,
        now: Optional[float] = None,
    ) -> Dict[str, Any]:
        """TTL Anti-Cascade Event Bus (max_hops=2) + per-event cooldowns + SSE broadcast."""
        if self._is_locked_fn is not None and self._is_locked_fn():
            return {"ok": False, "dropped": True, "locked": True, "reason": "TRAINING_LOCKED"}
        ts = float(now if now is not None else time.time())
        if int(hop) > self.max_hops:
            return {"ok": False, "dropped": True, "reason": "max_hops_exceeded", "hop": int(hop), "max_hops": self.max_hops}
        last_ts = self._event_cooldowns.get(event_type)
        if cooldown_s > 0 and last_ts is not None and (ts - last_ts) < cooldown_s:
            return {"ok": False, "dropped": True, "reason": "cooldown_active", "event_type": event_type}
        self._event_cooldowns[event_type] = ts
        ev_id = self.record_event(source="pulse_bus", event_type=event_type, payload={**payload, "hop": int(hop)})
        frame = {"event_id": ev_id, "event_type": event_type, "hop": int(hop), "payload": payload, "ts": ts}
        for q in list(self._sse_subscribers):
            try:
                q.put_nowait(frame)
            except Exception:
                pass
        return {"ok": True, "dropped": False, "event_id": ev_id, "hop": int(hop), "frame": frame}

    def record_completed_turn(self, mode: str, summary: str) -> None:
        self._last_turn_meta = {"mode": (mode or "standard").lower(), "summary": (summary or "")[:400], "ts": time.time()}

    async def run_idle_self_review(
        self,
        *,
        turn_mode: str = "code",
        turn_summary: str = "",
        idle_window_s: float = 300.0,
        critique_fn: Optional[Any] = None,
        confidence_threshold: float = 0.80,
    ) -> Dict[str, Any]:
        """Idle-Time Self-Review (Self-Wake) with <150ms barge-in cancel and >=0.80 strict quiet path."""
        import asyncio
        if self._is_locked_fn is not None and self._is_locked_fn():
            return {"ok": True, "action": "locked_training", "emitted": False, "reason": "TRAINING_LOCKED"}
        if (turn_mode or "").lower() not in {"code", "research", "maximum"}:
            return {"ok": True, "action": "skipped_mode", "emitted": False}
        ev = self._ensure_barge_in_event()
        ev.clear()
        t0 = time.perf_counter()
        try:
            await asyncio.wait_for(ev.wait(), timeout=max(0.01, float(idle_window_s)))
            return {"ok": True, "action": "cancelled_barge_in", "emitted": False, "cancel_ms": round((time.perf_counter() - t0) * 1000.0, 2)}
        except asyncio.TimeoutError:
            pass
        if ev.is_set():
            return {"ok": True, "action": "cancelled_barge_in", "emitted": False, "cancel_ms": 0.0}

        if critique_fn is not None:
            res = critique_fn(turn_summary)
            if asyncio.iscoroutine(res):
                res = await res
        else:
            res = {"confidence": 0.0, "issue": ""}
        if ev.is_set():
            return {"ok": True, "action": "cancelled_barge_in", "emitted": False, "cancel_ms": 0.0}

        conf = float(res.get("confidence", 0.0)) if isinstance(res, dict) else 0.0
        issue = str(res.get("issue", "")).strip() if isinstance(res, dict) else ""
        if conf < float(confidence_threshold) or not issue:
            return {"ok": True, "action": "quiet_suppressed", "emitted": False, "confidence": conf}

        emitted = self.emit_proactive_event(
            "self_review_toast",
            {"title": "Self-Review Finding", "body": issue[:240], "confidence": round(conf, 3), "turn_mode": turn_mode},
            hop=1,
            cooldown_s=0.0,
        )
        return {"ok": True, "action": "emitted_toast", "emitted": bool(emitted.get("ok")), "confidence": conf, "event": emitted}

    def generate_morning_brief(
        self,
        *,
        cluster_health: Optional[Dict[str, Any]] = None,
        reminders: Optional[List[str]] = None,
        now_hour: Optional[int] = None,
        force: bool = False,
    ) -> Dict[str, Any]:
        """Scheduled Morning /brief consolidating health, approvals, reminders, and staged SFT/DPO counts."""
        hr = int(now_hour) if now_hour is not None else datetime.now().hour
        quiet = (hr >= 23 or hr < 7)
        if quiet and not force:
            return {"ok": True, "suppressed": True, "reason": "quiet_hours", "hour": hr}
        st = self.get_status()
        rem_list = list(reminders or [])
        health = dict(cluster_health or {"jetson_8082": "ok", "knox_18091": "ok", "esp32": "standby/unplugged"})
        summary = (
            f"Morning Brief — Approvals: {st['pending_approvals']} pending | "
            f"Reminders: {len(rem_list)} | "
            f"Staged Harvest: {st['compaction_sft_rows']} SFT / {st['compaction_dpo_pairs']} DPO | "
            f"ESP32: standby/unplugged"
        )
        return {
            "ok": True,
            "suppressed": False,
            "hour": hr,
            "cluster_health": health,
            "pending_approvals": st["pending_approvals"],
            "reminders": rem_list,
            "staged_sft": st["compaction_sft_rows"],
            "staged_dpo": st["compaction_dpo_pairs"],
            "summary": summary,
        }
