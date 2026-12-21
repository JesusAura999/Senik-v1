"""Local proactive agency daemon running read-only repository, cluster, and DPO checks."""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
import urllib.request
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

DEFAULT_KNOX_URL = "http://127.0.0.1:18091"
DEFAULT_JETSON_URL = "http://192.168.55.1:8082"

_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0


class LocalAgencyDaemon:
    """Bounded-alert proactive watcher driven live by SystemConfigStore."""

    def __init__(
        self,
        config_store: Optional[Any] = None,
        distillation_queue_path: Optional[Path | str] = None,
        timeout_s: float = 1.5,
    ) -> None:
        self.config_store = config_store
        self.distillation_queue_path: Optional[Path] = (
            Path(distillation_queue_path) if distillation_queue_path is not None else None
        )
        self.timeout_s = max(0.2, float(timeout_s))
        self._lock = threading.RLock()
        self._alerts: Deque[Dict[str, Any]] = deque(maxlen=50)
        self._last_tick_ts: Optional[float] = None
        self._ticks_run: int = 0

    def _read_settings(self) -> Dict[str, Any]:
        defaults = {
            "enabled": False,
            "interval_sec": 300,
            "watchers": {
                "repo_tests": True,
                "cluster_health": True,
                "distillation_ready": True,
            },
            "watched_workspaces": [],
            "knox_url": DEFAULT_KNOX_URL,
            "jetson_url": DEFAULT_JETSON_URL,
        }
        if self.config_store is None:
            return defaults
        try:
            cfg = self.config_store.get()
            agency = cfg.get("agency") or {}
            hw = cfg.get("hardware") or {}
            watchers_raw = agency.get("watchers") or {}
            return {
                "enabled": bool(agency.get("enabled", False)),
                "interval_sec": int(agency.get("interval_sec", 300)),
                "watchers": {
                    "repo_tests": bool(watchers_raw.get("repo_tests", True)),
                    "cluster_health": bool(watchers_raw.get("cluster_health", True)),
                    "distillation_ready": bool(watchers_raw.get("distillation_ready", True)),
                },
                "watched_workspaces": [str(w) for w in (agency.get("watched_workspaces") or []) if str(w).strip()],
                "knox_url": str(hw.get("knox_url") or DEFAULT_KNOX_URL).rstrip("/"),
                "jetson_url": str(hw.get("jetson_url") or DEFAULT_JETSON_URL).rstrip("/"),
            }
        except Exception:
            return defaults

    def _probe_health(self, base_url: str) -> bool:
        url = f"{base_url.rstrip('/')}/health"
        req = urllib.request.Request(url, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                status = getattr(resp, "status", None)
                if status is None:
                    status = resp.getcode()
                return int(status) == 200
        except Exception:
            return False

    def _check_repo_tests(self, workspaces: List[str], now: float) -> List[Dict[str, Any]]:
        alerts: List[Dict[str, Any]] = []
        kwargs: Dict[str, Any] = {
            "capture_output": True,
            "text": True,
            "timeout": 45.0,
            "encoding": "utf-8",
            "errors": "replace",
        }
        if _CREATE_NO_WINDOW:
            kwargs["creationflags"] = _CREATE_NO_WINDOW
        for ws_str in workspaces:
            ws = Path(ws_str)
            if not ws.exists() or not ws.is_dir():
                alerts.append({
                    "kind": "repo_test_failure",
                    "severity": "high",
                    "workspace": str(ws),
                    "detail": f"Watched workspace not found: {ws}",
                    "ts": now,
                })
                continue
            try:
                proc = subprocess.run(
                    [sys.executable, "-m", "pytest", "-p", "no:xonsh", "-q"],
                    cwd=str(ws),
                    **kwargs,
                )
                if proc.returncode != 0:
                    tail = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()[-300:]
                    alerts.append({
                        "kind": "repo_test_failure",
                        "severity": "high",
                        "workspace": str(ws),
                        "detail": tail or f"pytest exited {proc.returncode}",
                        "ts": now,
                    })
            except Exception as exc:
                alerts.append({
                    "kind": "repo_test_failure",
                    "severity": "high",
                    "workspace": str(ws),
                    "detail": f"{type(exc).__name__}: {exc}",
                    "ts": now,
                })
        return alerts

    def _check_cluster_health(self, knox_url: str, jetson_url: str, now: float) -> List[Dict[str, Any]]:
        alerts: List[Dict[str, Any]] = []
        for node_name, url in (("knox_18091", knox_url), ("jetson_8082", jetson_url)):
            if not self._probe_health(url):
                alerts.append({
                    "kind": "cluster_node_down",
                    "severity": "high",
                    "node": node_name,
                    "url": url,
                    "detail": f"{node_name} unreachable at {url}/health",
                    "ts": now,
                })
        return alerts

    def _check_distillation_ready(self, now: float) -> List[Dict[str, Any]]:
        try:
            from MultiAgenticSenik.morph_harness.distillation_bridge import export_dpo_pairs

            _, stats = export_dpo_pairs(self.distillation_queue_path, dry_run=True)
            ready = int(stats.get("ready_for_dpo") or 0)
            if ready > 0:
                return [{
                    "kind": "distillation_ready",
                    "severity": "info",
                    "count": ready,
                    "detail": f"{ready} verified DPO pair(s) ready for export",
                    "ts": now,
                }]
        except Exception:
            pass
        return []

    def run_tick(self, *, force: bool = False) -> Dict[str, Any]:
        """Run one watcher cycle if enabled (or force=True) and record any emitted alerts."""
        settings = self._read_settings()
        if not settings["enabled"] and not force:
            with self._lock:
                return {
                    "ok": True,
                    "skipped": True,
                    "reason": "agency_disabled",
                    "new_alerts": [],
                    "new_alert_count": 0,
                    "ticks_run": self._ticks_run,
                    "last_tick_ts": self._last_tick_ts,
                }

        now = time.time()
        watchers = settings["watchers"]
        new_alerts: List[Dict[str, Any]] = []
        if watchers.get("repo_tests"):
            new_alerts.extend(self._check_repo_tests(settings["watched_workspaces"], now))
        if watchers.get("cluster_health"):
            new_alerts.extend(self._check_cluster_health(settings["knox_url"], settings["jetson_url"], now))
        if watchers.get("distillation_ready"):
            new_alerts.extend(self._check_distillation_ready(now))

        with self._lock:
            for alert in new_alerts:
                self._alerts.append(alert)
            self._last_tick_ts = now
            self._ticks_run += 1
            ticks = self._ticks_run

        return {
            "ok": True,
            "skipped": False,
            "new_alerts": new_alerts,
            "new_alert_count": len(new_alerts),
            "ticks_run": ticks,
            "last_tick_ts": now,
        }

    def get_status(self) -> Dict[str, Any]:
        """Return live agency configuration, counters, and bounded alert history."""
        settings = self._read_settings()
        with self._lock:
            return {
                "ok": True,
                "enabled": settings["enabled"],
                "interval_sec": settings["interval_sec"],
                "watchers": dict(settings["watchers"]),
                "watched_workspaces": list(settings["watched_workspaces"]),
                "last_tick_ts": self._last_tick_ts,
                "ticks_run": self._ticks_run,
                "alerts": list(self._alerts),
            }
