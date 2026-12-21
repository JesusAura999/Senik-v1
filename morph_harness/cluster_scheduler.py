"""Thread-safe cluster slot scheduler for KNOX (:18091) and Jetson (:8082) backends."""
from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, List, Optional

DEFAULT_KNOX_URL = "http://127.0.0.1:18091/v1/chat/completions"
DEFAULT_JETSON_URL = "http://192.168.55.1:8082/v1/chat/completions"

KNOX_LABEL = "knox_18091"
JETSON_LABEL = "jetson_8082"


@dataclass(frozen=True)
class ScheduledSlot:
    """Active backend lease granted to an autonomous run."""

    backend_url: str
    backend_label: str
    queued_position: int
    run_id: str
    tier: str


@dataclass
class _WaitEntry:
    seq: int
    tier: str
    run_id: str
    allow_overflow: bool
    enqueued_at: float
    last_reported_pos: int = -1
    last_reported_label: str = ""


class ClusterScheduler:
    """Manages bounded concurrent inference slots across KNOX and Jetson.

    Routing policy:
    - ``tier0_chat``: always Jetson (``:8082``), never blocked by KNOX coding runs.
    - ``tier1_fast_tools``: prefers KNOX (``:18091``); overflows immediately to
      Jetson (``:8082``) when KNOX is saturated, ``allow_overflow=True``, Jetson
      is free, and no ``tier0_chat`` run is waiting.
    - ``tier2_agentic``: always KNOX (``:18091``) with FIFO queuing and live
      queue-position updates (``1, 2, ...``, then ``0`` once running).
    """

    def __init__(
        self,
        knox_url: str = DEFAULT_KNOX_URL,
        jetson_url: str = DEFAULT_JETSON_URL,
        max_knox_slots: int = 1,
        max_jetson_slots: int = 1,
    ) -> None:
        self.knox_url = str(knox_url or DEFAULT_KNOX_URL).strip()
        self.jetson_url = str(jetson_url or DEFAULT_JETSON_URL).strip()
        self.max_knox_slots = max(1, int(max_knox_slots))
        self.max_jetson_slots = max(1, int(max_jetson_slots))

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._seq = 0
        self._knox_active = 0
        self._jetson_active = 0
        self._knox_runs: List[str] = []
        self._jetson_runs: List[str] = []
        self._waiters: List[_WaitEntry] = []

    def _safe_notify(
        self,
        cb: Optional[Callable[[int, str], None]],
        position: int,
        backend_label: str,
    ) -> None:
        if cb is None:
            return
        try:
            cb(int(position), str(backend_label))
        except Exception:
            pass

    def _queue_position_locked(self, entry: _WaitEntry) -> tuple[int, str]:
        if entry.tier == "tier0_chat":
            waiting = [w for w in self._waiters if w.tier == "tier0_chat"]
            waiting.sort(key=lambda w: w.seq)
            return (waiting.index(entry) + 1) if entry in waiting else 0, JETSON_LABEL
        waiting = [w for w in self._waiters if w.tier in ("tier1_fast_tools", "tier2_agentic")]
        waiting.sort(key=lambda w: w.seq)
        return (waiting.index(entry) + 1) if entry in waiting else 0, KNOX_LABEL

    def _try_grant_locked(self, entry: _WaitEntry) -> Optional[ScheduledSlot]:
        if entry.tier == "tier0_chat":
            if self._jetson_active >= self.max_jetson_slots:
                return None
            ahead = any(w.tier == "tier0_chat" and w.seq < entry.seq for w in self._waiters)
            if ahead:
                return None
            self._jetson_active += 1
            self._jetson_runs.append(entry.run_id)
            return ScheduledSlot(
                backend_url=self.jetson_url,
                backend_label=JETSON_LABEL,
                queued_position=0,
                run_id=entry.run_id,
                tier=entry.tier,
            )

        # tier1_fast_tools and tier2_agentic both prefer/require KNOX FIFO
        knox_ahead = any(
            w.tier in ("tier1_fast_tools", "tier2_agentic") and w.seq < entry.seq
            for w in self._waiters
        )
        if self._knox_active < self.max_knox_slots and not knox_ahead:
            self._knox_active += 1
            self._knox_runs.append(entry.run_id)
            return ScheduledSlot(
                backend_url=self.knox_url,
                backend_label=KNOX_LABEL,
                queued_position=0,
                run_id=entry.run_id,
                tier=entry.tier,
            )

        # Fast-tool overflow to Jetson only when idle and no chat run is waiting
        if entry.tier == "tier1_fast_tools" and entry.allow_overflow:
            chat_waiting = any(w.tier == "tier0_chat" for w in self._waiters)
            overflow_ahead = any(
                w.tier == "tier1_fast_tools" and w.allow_overflow and w.seq < entry.seq
                for w in self._waiters
            )
            if not chat_waiting and not overflow_ahead and self._jetson_active < self.max_jetson_slots:
                self._jetson_active += 1
                self._jetson_runs.append(entry.run_id)
                return ScheduledSlot(
                    backend_url=self.jetson_url,
                    backend_label=JETSON_LABEL,
                    queued_position=0,
                    run_id=entry.run_id,
                    tier=entry.tier,
                )
        return None

    @contextmanager
    def acquire(
        self,
        tier: str,
        run_id: str,
        *,
        allow_overflow: bool = True,
        cancel_event: Optional[threading.Event] = None,
        on_queue_update: Optional[Callable[[int, str], None]] = None,
    ) -> Iterator[ScheduledSlot]:
        """Acquire a backend slot, queuing cleanly with optional cancellation."""
        norm_tier = str(tier or "tier0_chat").strip()
        if norm_tier not in ("tier0_chat", "tier1_fast_tools", "tier2_agentic"):
            norm_tier = "tier0_chat"
        rid = str(run_id or "").strip()

        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("user_cancelled")

        slot: Optional[ScheduledSlot] = None
        with self._cond:
            self._seq += 1
            entry = _WaitEntry(
                seq=self._seq,
                tier=norm_tier,
                run_id=rid,
                allow_overflow=bool(allow_overflow),
                enqueued_at=time.monotonic(),
            )
            self._waiters.append(entry)

            while True:
                if cancel_event is not None and cancel_event.is_set():
                    if entry in self._waiters:
                        self._waiters.remove(entry)
                    self._cond.notify_all()
                    raise InterruptedError("user_cancelled")

                granted = self._try_grant_locked(entry)
                if granted is not None:
                    self._waiters.remove(entry)
                    slot = granted
                    self._cond.notify_all()
                    break

                pos, label = self._queue_position_locked(entry)
                should_emit = (pos != entry.last_reported_pos or label != entry.last_reported_label)
                if should_emit:
                    entry.last_reported_pos = pos
                    entry.last_reported_label = label
                    # Release lock while invoking caller callback to avoid deadlocks.
                    self._cond.release()
                    try:
                        self._safe_notify(on_queue_update, pos, label)
                    finally:
                        self._cond.acquire()
                    # Re-check immediately after reacquiring lock before sleeping.
                    if cancel_event is not None and cancel_event.is_set():
                        if entry in self._waiters:
                            self._waiters.remove(entry)
                        self._cond.notify_all()
                        raise InterruptedError("user_cancelled")
                    granted = self._try_grant_locked(entry)
                    if granted is not None:
                        self._waiters.remove(entry)
                        slot = granted
                        self._cond.notify_all()
                        break

                self._cond.wait(timeout=0.05)

        assert slot is not None
        self._safe_notify(on_queue_update, 0, slot.backend_label)
        try:
            yield slot
        finally:
            with self._cond:
                if slot.backend_label == KNOX_LABEL:
                    self._knox_active = max(0, self._knox_active - 1)
                    if slot.run_id in self._knox_runs:
                        self._knox_runs.remove(slot.run_id)
                else:
                    self._jetson_active = max(0, self._jetson_active - 1)
                    if slot.run_id in self._jetson_runs:
                        self._jetson_runs.remove(slot.run_id)
                self._cond.notify_all()

    def status(self) -> Dict[str, Any]:
        """Return live slot utilization and queue depth snapshot."""
        with self._lock:
            knox_q = sum(1 for w in self._waiters if w.tier in ("tier1_fast_tools", "tier2_agentic"))
            jetson_q = sum(1 for w in self._waiters if w.tier == "tier0_chat")
            return {
                "knox_18091": {
                    "url": self.knox_url,
                    "active": self._knox_active,
                    "max_slots": self.max_knox_slots,
                    "queued": knox_q,
                    "active_runs": list(self._knox_runs),
                },
                "jetson_8082": {
                    "url": self.jetson_url,
                    "active": self._jetson_active,
                    "max_slots": self.max_jetson_slots,
                    "queued": jetson_q,
                    "active_runs": list(self._jetson_runs),
                },
                "queue_depth": len(self._waiters),
            }
