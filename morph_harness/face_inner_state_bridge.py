"""Non-blocking 1-2 Hz InnerStateBus poller and kinematics mapper for the 60Hz Pygame Face."""
from __future__ import annotations

import json
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional

DEFAULT_GATEWAY_URL = "http://127.0.0.1:18080"
DEFAULT_STATE_FILE = Path(__file__).resolve().parent / "state" / "senik_inner_state.json"


def _clamp01(value: Any, default: float = 0.0) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    return max(0.0, min(1.0, v))


def map_inner_state_to_kinematics(
    state: Optional[Dict[str, Any]],
    *,
    prev_surface: Optional[str] = None,
) -> Dict[str, Any]:
    """Map an InnerStateBus snapshot cleanly into non-blocking 60Hz face kinematics."""
    s = dict(state or {})
    load = _clamp01(s.get("cognitive_load"), 0.0)
    mv = s.get("mood_vector") if isinstance(s.get("mood_vector"), dict) else {}
    focus = _clamp01(mv.get("focus"), 0.6)
    warmth = _clamp01(mv.get("warmth"), 0.7)
    alertness = _clamp01(mv.get("alertness"), 0.6)
    surface = str(s.get("active_surface") or "alacritty").strip().lower()
    active_tx = s.get("active_tx_id")
    surface_shifted = bool(prev_surface and surface != str(prev_surface).strip().lower())

    if surface_shifted:
        posture = "alert_shift"
        expression = "alert"
        blink_rate = 1.35
        halo_intensity = round(min(1.0, 0.75 + 0.25 * alertness), 3)
    elif load >= 0.7 or bool(active_tx):
        posture = "locked_focus"
        expression = "focus_forge"
        blink_rate = 0.45
        halo_intensity = round(min(1.0, 0.70 + 0.30 * focus), 3)
    elif load < 0.3:
        posture = "relaxed_idle"
        expression = "content"
        blink_rate = 1.0
        halo_intensity = round(min(1.0, 0.40 + 0.25 * warmth), 3)
    else:
        posture = "engaged"
        expression = "curious"
        blink_rate = 0.75
        halo_intensity = round(min(1.0, 0.55 + 0.20 * alertness), 3)

    return {
        "expression": expression,
        "posture": posture,
        "blink_rate": blink_rate,
        "halo_intensity": halo_intensity,
        "cognitive_load": round(load, 4),
        "active_surface": surface,
        "active_tx_id": active_tx,
        "surface_shift_pulse": surface_shifted,
        "alert_blink": surface_shifted,
    }


class InnerStateFacePoller:
    """Background daemon poller (1-2 Hz) reading /inner-state with local file fallback."""

    def __init__(
        self,
        *,
        gateway_url: str = DEFAULT_GATEWAY_URL,
        state_file: Optional[Path] = None,
        poll_interval_s: float = 0.5,
        http_timeout_s: float = 0.2,
    ) -> None:
        self.gateway_url = str(gateway_url).rstrip("/")
        self.state_file = Path(state_file) if state_file is not None else DEFAULT_STATE_FILE
        self.poll_interval_s = max(0.25, float(poll_interval_s))
        self.http_timeout_s = max(0.05, float(http_timeout_s))
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._last_surface: Optional[str] = None
        self._latest_kinematics: Dict[str, Any] = map_inner_state_to_kinematics(None)
        self._source: str = "default"

    def _fetch_once(self) -> tuple[Optional[Dict[str, Any]], str]:
        try:
            with urllib.request.urlopen(f"{self.gateway_url}/inner-state", timeout=self.http_timeout_s) as resp:
                if getattr(resp, "status", 0) == 200:
                    data = json.loads(resp.read().decode("utf-8", errors="replace") or "{}")
                    if isinstance(data, dict):
                        return data, "http"
        except Exception:
            pass
        try:
            if self.state_file.exists():
                data = json.loads(self.state_file.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data, "file"
        except Exception:
            pass
        return None, "default"

    def poll_once(self) -> Dict[str, Any]:
        """Execute a single fail-open HTTP -> file -> default poll and update cached kinematics."""
        state, src = self._fetch_once()
        with self._lock:
            kin = map_inner_state_to_kinematics(state, prev_surface=self._last_surface)
            if state is not None:
                self._last_surface = kin["active_surface"]
            self._latest_kinematics = kin
            self._source = src
            return dict(kin)

    def get_kinematics(self) -> Dict[str, Any]:
        """Lock-minimal read for the 60Hz render loop (never performs I/O)."""
        with self._lock:
            out = dict(self._latest_kinematics)
            out["source"] = self._source
            return out

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()

        def _loop() -> None:
            while not self._stop.is_set():
                self.poll_once()
                self._stop.wait(self.poll_interval_s)

        self._thread = threading.Thread(target=_loop, name="senik-face-inner-state", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
