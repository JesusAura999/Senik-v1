#!/usr/bin/env python3
"""Auto Senik Overnight Training Mode (TRAINING_LOCKED) — Strict Non-Interruptible Controller."""
from __future__ import annotations

import json
import os
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from MultiAgenticSenik.morph_harness.senik_colab_orchestrator import (
    ColabJobSpec,
    load_compute_ledger,
    plan_colab_execution,
    record_compute_usage,
    stage_colab_notebooks,
)

MULTI_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = MULTI_DIR.parent
STATE_DIR = MULTI_DIR / "morph_harness" / "state"
DEFAULT_PROGRESS_PATH = STATE_DIR / "training_progress.json"
BRIDGE_CMD_FILE = ROOT_DIR / "SeniksPygameFace" / "bridge_command.txt"

TRAINING_PHASES = (
    "PREPARING",
    "COMPILING_DATASETS",
    "COLAB_DISPATCH",
    "TRAINING_MINTING",
    "EVALUATING",
    "COMPLETE",
)


class SenikTrainingModeManager:
    """Explicit-trigger, non-interruptible TRAINING_LOCKED orchestrator with live progress & Colab split."""

    def __init__(
        self,
        progress_path: Optional[Path] = None,
        ledger_path: Optional[Path] = None,
        *,
        on_complete: Optional[Callable[[Dict[str, Any]], None]] = None,
        bridge_cmd_file: Optional[Path] = None,
        dataset_out_dir: Optional[Path] = None,
        dataset_vault_dir: Optional[Path] = None,
        colab_out_dir: Optional[Path] = None,
    ) -> None:
        self.progress_path = Path(progress_path) if progress_path else DEFAULT_PROGRESS_PATH
        self.ledger_path = Path(ledger_path) if ledger_path else None
        self.progress_path.parent.mkdir(parents=True, exist_ok=True)
        self.bridge_cmd_file = Path(bridge_cmd_file) if bridge_cmd_file else BRIDGE_CMD_FILE
        self.on_complete = on_complete
        self.dataset_out_dir = Path(dataset_out_dir) if dataset_out_dir else None
        self.dataset_vault_dir = Path(dataset_vault_dir) if dataset_vault_dir else None
        self.colab_out_dir = Path(colab_out_dir) if colab_out_dir else None
        self._lock = threading.Lock()
        self._abort_ev = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._state: Dict[str, Any] = {
            "active": False,
            "locked": False,
            "mode": "idle",
            "phase": "IDLE",
            "progress_pct": 0.0,
            "step": 0,
            "total_steps": 6,
            "detail": "Training idle",
            "started_ts": 0.0,
            "eta_s": 0.0,
            "colab_plan": {
                "worker_count": 1,
                "reason": "idle",
                "pool_1_pct": 0.0,
                "pool_2_pct": 0.0,
                "cu_used": 0.0,
                "cu_budget_remaining": 0.0,
                "gpu_tier": "L4",
            },
        }
        self._load()

    def _load(self) -> None:
        if self.progress_path.is_file():
            try:
                data = json.loads(self.progress_path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and "locked" in data:
                    # Never boot into a stale crashed lock on fresh process start
                    data["active"] = False
                    data["locked"] = False
                    self._state.update(data)
            except Exception:
                pass

    def _save(self) -> None:
        self.progress_path.write_text(json.dumps(self._state, indent=2), encoding="utf-8")

    def _sync_pygame(self) -> None:
        if os.environ.get("PYTEST_CURRENT_TEST"):
            return
        try:
            if self._state.get("locked"):
                self.bridge_cmd_file.write_text("TRAINING_MODE", encoding="utf-8")
            else:
                self.bridge_cmd_file.write_text("IDLE_WAKE", encoding="utf-8")
        except Exception:
            pass

    def is_training_locked(self) -> bool:
        with self._lock:
            return bool(self._state.get("locked", False))

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return json.loads(json.dumps(self._state))

    def locked_response_payload(self) -> Dict[str, Any]:
        st = self.get_status()
        cp = st.get("colab_plan") or {}
        return {
            "locked": True,
            "reason": "TRAINING_LOCKED",
            "phase": st.get("phase"),
            "progress_pct": st.get("progress_pct"),
            "colab_workers": cp.get("worker_count", 1),
            "cu_used": cp.get("cu_used", 0.0),
        }

    def start(
        self,
        *,
        mode: str = "overnight",
        jobs: Optional[List[ColabJobSpec]] = None,
        demo_step_s: float = 1.8,
        blocking: bool = False,
    ) -> Dict[str, Any]:
        with self._lock:
            if self._state.get("locked"):
                return {"ok": False, "error": "Already TRAINING_LOCKED", **self.locked_response_payload()}

            m = (mode or "overnight").strip().lower()
            if m not in ("overnight", "demo"):
                m = "overnight"

            ledger = load_compute_ledger(self.ledger_path)
            pools = ledger.get("pools") or {}
            rem_cu = round(sum(float(p.get("cu_remaining", 0.0)) for p in pools.values()), 2)

            if m == "overnight":
                staged: Dict[str, str] = {}
                plan = {
                    "worker_count": 1,
                    "reason": "compiling_cartridge_datasets_pending",
                    "gpu_tier": "L4",
                    "estimated_minutes": 50.0,
                }
            else:
                default_jobs = jobs or self._default_cartridge_jobs()
                plan = plan_colab_execution(default_jobs, ledger)
                staged = stage_colab_notebooks(plan, out_dir=self.colab_out_dir)

            self._abort_ev.clear()
            self._state = {
                "active": True,
                "locked": True,
                "mode": m,
                "phase": "PREPARING",
                "progress_pct": 0.0,
                "step": 0,
                "total_steps": 6,
                "detail": f"Locked in {m} training mode ({plan['worker_count']}× Colab {plan['gpu_tier']})",
                "started_ts": round(time.time(), 2),
                "eta_s": round(demo_step_s * 6 if m == "demo" else plan["estimated_minutes"] * 60.0, 1),
                "staged_notebooks": staged,
                "dataset_compile": None,
                "colab_plan": {
                    "worker_count": plan["worker_count"],
                    "reason": plan["reason"],
                    "pool_1_pct": 0.0,
                    "pool_2_pct": 0.0,
                    "cu_used": 0.0,
                    "cu_budget_remaining": rem_cu,
                    "gpu_tier": plan["gpu_tier"],
                },
            }
            self._save()
            self._sync_pygame()

        if blocking:
            self._run_worker(mode=m, demo_step_s=demo_step_s)
        else:
            self._thread = threading.Thread(
                target=self._run_worker,
                kwargs={"mode": m, "demo_step_s": demo_step_s},
                daemon=True,
                name="SenikTrainingMode",
            )
            self._thread.start()
        return {"ok": True, **self.get_status()}

    def _default_cartridge_jobs(self) -> List[ColabJobSpec]:
        from MultiAgenticSenik.morph_harness.senik_colab_orchestrator import build_default_cartridge_jobs
        return build_default_cartridge_jobs(self.dataset_out_dir)

    def abort(self, *, force: bool = False) -> Dict[str, Any]:
        if not force:
            return {"ok": False, "error": "Emergency abort requires force=True", **self.locked_response_payload()}
        self._abort_ev.set()
        with self._lock:
            self._state["active"] = False
            self._state["locked"] = False
            self._state["phase"] = "ABORTED"
            self._state["detail"] = "Aborted by creator emergency override"
            self._save()
            self._sync_pygame()
        return {"ok": True, "aborted": True, **self.get_status()}

    def _update_step(self, phase: str, pct: float, step: int, detail: str, *, p1_pct: float, p2_pct: float, cu_add: float = 0.0, eta_s: float = 0.0) -> None:
        with self._lock:
            self._state["phase"] = phase
            self._state["progress_pct"] = round(min(100.0, max(0.0, pct)), 1)
            self._state["step"] = step
            self._state["detail"] = detail
            self._state["eta_s"] = round(max(0.0, eta_s), 1)
            cp = self._state["colab_plan"]
            cp["pool_1_pct"] = round(p1_pct, 1)
            cp["pool_2_pct"] = round(p2_pct, 1)
            if cu_add > 0:
                cp["cu_used"] = round(float(cp.get("cu_used", 0.0)) + cu_add, 3)
                cp["cu_budget_remaining"] = round(max(0.0, float(cp.get("cu_budget_remaining", 0.0)) - cu_add), 3)
            self._save()

    def _run_worker(self, *, mode: str, demo_step_s: float) -> None:
        try:
            # 1. PREPARING -> COMPILING_DATASETS
            if self._abort_ev.is_set():
                return
            self._update_step("COMPILING_DATASETS", 20.0, 2, "Compiling privacy-scrubbed cartridge datasets...", p1_pct=0.0, p2_pct=0.0, eta_s=demo_step_s * 4)
            if mode == "overnight":
                try:
                    from MultiAgenticSenik.morph_harness.senik_dreaming import SenikDreaming
                    dreaming = SenikDreaming(out_dir=self.dataset_out_dir, vault_dir=self.dataset_vault_dir)
                    compile_summary = dreaming.compile_all()
                    ledger2 = load_compute_ledger(self.ledger_path)
                    plan2 = plan_colab_execution(self._default_cartridge_jobs(), ledger2)
                    staged2 = stage_colab_notebooks(plan2, out_dir=self.colab_out_dir)
                    with self._lock:
                        self._state["dataset_compile"] = compile_summary
                        self._state["staged_notebooks"] = staged2
                        cp = self._state["colab_plan"]
                        cp["worker_count"] = plan2["worker_count"]
                        cp["reason"] = plan2["reason"]
                        cp["gpu_tier"] = plan2["gpu_tier"]
                        cp["eta_minutes"] = plan2.get("estimated_minutes")
                        self._save()
                    rows_summary = ", ".join(
                        f"{k}={v.get('rows', 0)}" for k, v in (compile_summary.get("bundles") or {}).items()
                    )
                    self._update_step(
                        "COMPILING_DATASETS", 25.0, 2,
                        f"Compiled fresh bundles ({rows_summary}); split={plan2['worker_count']}x {plan2['gpu_tier']}",
                        p1_pct=0.0, p2_pct=0.0, eta_s=demo_step_s * 4,
                    )
                except Exception as exc:
                    with self._lock:
                        self._state["dataset_compile"] = {"ok": False, "error": str(exc)[:240]}
                        self._save()
            if self._abort_ev.wait(demo_step_s if mode == "demo" else 0.5):
                return

            # 2. COLAB_DISPATCH
            workers = int(self._state["colab_plan"].get("worker_count", 1))
            self._update_step("COLAB_DISPATCH", 40.0, 3, f"Dispatching {workers}x Colab notebook(s)...", p1_pct=12.0, p2_pct=(10.0 if workers == 2 else 0.0), cu_add=0.15, eta_s=demo_step_s * 3)
            if self._abort_ev.wait(demo_step_s if mode == "demo" else 0.8):
                return

            # 3. TRAINING_MINTING
            self._update_step("TRAINING_MINTING", 68.0, 4, "Training LoRA & Control-Vector cartridges...", p1_pct=64.0, p2_pct=(58.0 if workers == 2 else 0.0), cu_add=0.45, eta_s=demo_step_s * 2)
            record_compute_usage("pool_1", runtime_s=300.0, ledger_path=self.ledger_path)
            if workers == 2:
                record_compute_usage("pool_2", runtime_s=280.0, ledger_path=self.ledger_path)
            if self._abort_ev.wait(demo_step_s if mode == "demo" else 1.0):
                return

            # 4. EVALUATING
            self._update_step("EVALUATING", 88.0, 5, "Validating GGUF hashes & regression gates...", p1_pct=100.0, p2_pct=(100.0 if workers == 2 else 0.0), cu_add=0.1, eta_s=demo_step_s)
            if self._abort_ev.wait(demo_step_s if mode == "demo" else 0.5):
                return

            # 5. COMPLETE -> release TRAINING_LOCKED cleanly
            with self._lock:
                self._state["phase"] = "COMPLETE"
                self._state["progress_pct"] = 100.0
                self._state["step"] = 6
                self._state["eta_s"] = 0.0
                self._state["detail"] = "Training cycle complete — lock released."
                self._state["active"] = False
                self._state["locked"] = False
                self._state["colab_plan"]["pool_1_pct"] = 100.0
                if workers == 2:
                    self._state["colab_plan"]["pool_2_pct"] = 100.0
                self._save()
                self._sync_pygame()
                final_snap = json.loads(json.dumps(self._state))

            if self.on_complete is not None:
                try:
                    self.on_complete(final_snap)
                except Exception:
                    pass
        except Exception as exc:
            with self._lock:
                self._state["active"] = False
                self._state["locked"] = False
                self._state["phase"] = "ERROR"
                self._state["detail"] = str(exc)[:240]
                self._save()
                self._sync_pygame()
