"""Shared Inner State Bus unifying Discord, Alacritty, Turbo Voice, and Pygame face."""
from __future__ import annotations

import json
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

DEFAULT_STATE_PATH = Path(__file__).resolve().parent / "state" / "senik_inner_state.json"
VALID_SURFACES = frozenset({"discord", "alacritty", "voice", "pygame"})
IDLE_DECAY_AFTER_S = 600.0  # 10 minutes
IDLE_DECAY_RATE_PER_10M = 0.25


def _clamp01(value: Any, default: float = 0.0) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    return max(0.0, min(1.0, v))


def _default_state(now_ts: Optional[float] = None) -> Dict[str, Any]:
    ts = float(now_ts if now_ts is not None else time.time())
    return {
        "active_surface": "alacritty",
        "current_task": "idle",
        "cognitive_load": 0.0,
        "mood_vector": {"focus": 0.6, "warmth": 0.7, "alertness": 0.6},
        "last_interaction_ts": ts,
        "active_tx_id": None,
    }


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(prefix=".senik_state_", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


class InnerStateBus:
    """Thread-safe atomic JSON state bus for cross-surface Senik continuity."""

    def __init__(self, state_path: Optional[Path] = None) -> None:
        self.state_path = Path(state_path) if state_path is not None else DEFAULT_STATE_PATH
        self._lock = threading.RLock()
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.state_path.exists():
            _atomic_write_json(self.state_path, _default_state())

    def _read_raw(self) -> Dict[str, Any]:
        if not self.state_path.exists():
            return _default_state()
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except (OSError, json.JSONDecodeError):
            pass
        return _default_state()

    def update(
        self,
        *,
        active_surface: Optional[str] = None,
        current_task: Optional[str] = None,
        cognitive_load: Optional[float] = None,
        mood_vector: Optional[Dict[str, float]] = None,
        active_tx_id: Optional[str] = "__UNSET__",
        now_ts: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Atomically update inner state fields and stamp last_interaction_ts."""
        ts = float(now_ts if now_ts is not None else time.time())
        with self._lock:
            state = _default_state(ts)
            state.update(self._read_raw())
            if active_surface is not None:
                surf = str(active_surface).strip().lower()
                if surf not in VALID_SURFACES:
                    raise ValueError(f"Invalid surface {active_surface!r}; expected one of {sorted(VALID_SURFACES)}")
                state["active_surface"] = surf
            if current_task is not None:
                state["current_task"] = str(current_task).strip()[:160] or "idle"
            if cognitive_load is not None:
                state["cognitive_load"] = round(_clamp01(cognitive_load), 4)
            if isinstance(mood_vector, dict):
                mv = dict(state.get("mood_vector") or {"focus": 0.6, "warmth": 0.7, "alertness": 0.6})
                for k in ("focus", "warmth", "alertness"):
                    if k in mood_vector:
                        mv[k] = round(_clamp01(mood_vector[k], mv.get(k, 0.5)), 4)
                state["mood_vector"] = mv
            if active_tx_id != "__UNSET__":
                state["active_tx_id"] = str(active_tx_id).strip() if active_tx_id else None
            state["last_interaction_ts"] = ts
            _atomic_write_json(self.state_path, state)
            return dict(state)

    def snapshot(self, now_ts: Optional[float] = None) -> Dict[str, Any]:
        """Read current state with automatic cognitive_load decay when idle > 10 minutes."""
        now = float(now_ts if now_ts is not None else time.time())
        with self._lock:
            state = _default_state(now)
            state.update(self._read_raw())
            last_ts = float(state.get("last_interaction_ts") or now)
            idle_s = max(0.0, now - last_ts)
            load = _clamp01(state.get("cognitive_load"), 0.0)
            if idle_s > IDLE_DECAY_AFTER_S and load > 0.0:
                extra_windows = (idle_s - IDLE_DECAY_AFTER_S) / 600.0 + 1.0
                decayed = max(0.0, load - IDLE_DECAY_RATE_PER_10M * extra_windows)
                state["cognitive_load"] = round(decayed, 4)
            state["idle_seconds"] = round(idle_s, 2)
            return state

    def render_continuity_note(self, now_ts: Optional[float] = None) -> str:
        """Render a concise 1-line cross-surface handoff summary for the LLM prompt."""
        s = self.snapshot(now_ts=now_ts)
        mv = s.get("mood_vector") or {}
        tx_part = f", tx={s['active_tx_id']}" if s.get("active_tx_id") else ""
        return (
            f"[CONTINUITY: surface={s['active_surface']}, task=\"{s['current_task']}\", "
            f"load={s['cognitive_load']:.2f}, mood=({mv.get('focus', 0.0):.2f}f/{mv.get('warmth', 0.0):.2f}w/{mv.get('alertness', 0.0):.2f}a), "
            f"idle={int(s['idle_seconds'])}s{tx_part}]"
        )
