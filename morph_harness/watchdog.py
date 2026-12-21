"""Parallel read-only cluster watchdog for KNOX, Jetson, and distillation queue health."""

from __future__ import annotations

import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


class ClusterWatchdog:
    """Probes local cluster endpoints in parallel and reports degraded nodes and DPO queue counts.

    Strictly read-only: never restarts services automatically or spends external compute.
    """

    def __init__(
        self,
        knox_url: str = "http://127.0.0.1:18091",
        jetson_chat_url: str = "http://192.168.55.1:8082",
        distillation_queue_path: Optional[Path | str] = None,
        timeout_s: float = 1.5,
    ) -> None:
        self.knox_url = str(knox_url or "").rstrip("/")
        self.jetson_chat_url = str(jetson_chat_url or "").rstrip("/")
        self.distillation_queue_path: Optional[Path] = (
            Path(distillation_queue_path) if distillation_queue_path is not None else None
        )
        self.timeout_s = max(0.1, float(timeout_s))

    def _probe_health(self, base_url: str) -> bool:
        if not base_url:
            return False
        url = f"{base_url}/health"
        req = urllib.request.Request(url, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                status = getattr(resp, "status", None)
                if status is None:
                    status = resp.getcode()
                return int(status) == 200
        except Exception:
            return False

    def _read_distillation_counts(self) -> Tuple[int, int]:
        try:
            from MultiAgenticSenik.morph_harness.distillation_bridge import export_dpo_pairs

            _, stats = export_dpo_pairs(self.distillation_queue_path, dry_run=True)
            ready = int(stats.get("ready_for_dpo") or 0)
            pending = int(stats.get("pending_skipped") or 0)
            return ready, pending
        except Exception:
            return 0, 0

    def check_status(self) -> Dict[str, Any]:
        """Probe all configured nodes in parallel and return the gateway watchdog contract dict."""
        targets: Tuple[Tuple[str, str], ...] = (
            ("knox_18091", self.knox_url),
            ("jetson_8082", self.jetson_chat_url),
        )
        node_ok: Dict[str, bool] = {}
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = {name: pool.submit(self._probe_health, url) for name, url in targets}
            for name, fut in futures.items():
                try:
                    node_ok[name] = bool(fut.result())
                except Exception:
                    node_ok[name] = False

        degraded_nodes: List[str] = [name for name, _ in targets if not node_ok.get(name, False)]
        ready, pending = self._read_distillation_counts()

        return {
            "ok": True,
            "gateway_18080": True,
            "knox_18091": bool(node_ok.get("knox_18091", False)),
            "jetson_8082": bool(node_ok.get("jetson_8082", False)),
            "degraded_nodes": degraded_nodes,
            "distillation_queue_ready": ready,
            "distillation_queue_pending": pending,
            "checked_at": time.time(),
        }
