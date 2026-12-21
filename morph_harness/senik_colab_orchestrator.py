#!/usr/bin/env python3
"""Google Colab Compute Manager & Autonomous 1-vs-2 Notebook Workload Splitter."""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

MULTI_DIR = Path(__file__).resolve().parent.parent
STATE_DIR = MULTI_DIR / "morph_harness" / "state"
DEFAULT_LEDGER_PATH = STATE_DIR / "colab_compute_ledger.json"
DEFAULT_COLAB_DIR = MULTI_DIR / "training" / "colab"
DEFAULT_BUNDLE_DIR = MULTI_DIR / "training" / "datasets" / "cartridge_bundles"

BASE_GGUF_BY_NODE: Dict[str, Dict[str, str]] = {
    "knox_18091": {
        "base_model_id": "senik-architect-3b-v2",
        "base_gguf": "senik-architect-3b-v2-q4_k_m.gguf",
        "base_sha16": "0bbaab0744b1ff64",
    },
    "jetson_8082": {
        "base_model_id": "senik-core-4b-v6",
        "base_gguf": "senik-core-4b-v6-q4_k_m.gguf",
        "base_sha16": "5c39a8e9cacb581e",
    },
}

DEFAULT_BUNDLE_SPECS: List[Dict[str, Any]] = [
    {
        "id": "ops_specialist",
        "target_model": "architect_3b",
        "stage": "specialist_q8_0",
        "dataset_file": "ops_specialist_sft.jsonl",
        "tier": 2,
        "rank": 32,
        "quant_method": "q8_0",
        "estimated_minutes": 22.0,
        "domain": "ops_logistics_audit",
    },
    {
        "id": "coder_multi_patch",
        "target_model": "architect_3b",
        "stage": "specialist_q8_0",
        "dataset_file": "coder_multi_patch_sft.jsonl",
        "tier": 2,
        "rank": 32,
        "quant_method": "q8_0",
        "estimated_minutes": 20.0,
        "domain": "python_coding",
    },
    {
        "id": "steering_tool_json",
        "target_model": "architect_3b",
        "stage": "steering_f16",
        "dataset_file": "steering_tool_json_sft.jsonl",
        "tier": 1,
        "rank": 4,
        "quant_method": "f16",
        "estimated_minutes": 8.0,
        "domain": "tool_steering",
    },
]

_GPU_CU_PER_HOUR: Dict[str, float] = {
    "T4": 1.8,
    "L4": 4.8,
    "A100": 13.0,
}


@dataclass
class ColabJobSpec:
    id: str
    target_model: str  # "architect_3b" | "core_4b"
    stage: str         # "steering_f16" | "specialist_q8_0" | "dpo"
    dataset_path: str
    tier: int = 2
    estimated_minutes: float = 18.0
    gpu_preference: str = "L4"


def _default_ledger() -> Dict[str, Any]:
    return {
        "version": 1,
        "budget_floor_cu": 5.0,
        "pools": {
            "pool_1": {
                "enabled": True,
                "gpu_tier": "L4",
                "cu_per_hour": _GPU_CU_PER_HOUR["L4"],
                "cu_remaining": 48.0,
                "cu_used_total": 0.0,
                "session_runtime_s": 0.0,
                "cooldown_until_ts": 0.0,
                "account_env_var": "SENIK_COLAB_POOL1_PROFILE",
            },
            "pool_2": {
                "enabled": True,
                "gpu_tier": "L4",
                "cu_per_hour": _GPU_CU_PER_HOUR["L4"],
                "cu_remaining": 48.0,
                "cu_used_total": 0.0,
                "session_runtime_s": 0.0,
                "cooldown_until_ts": 0.0,
                "account_env_var": "SENIK_COLAB_POOL2_PROFILE",
            },
        },
    }


def load_compute_ledger(ledger_path: Optional[Path] = None) -> Dict[str, Any]:
    path = Path(ledger_path) if ledger_path else DEFAULT_LEDGER_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file():
        data = _default_ledger()
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return data
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "pools" in data:
            return data
    except Exception:
        pass
    data = _default_ledger()
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


def save_compute_ledger(ledger: Dict[str, Any], ledger_path: Optional[Path] = None) -> None:
    path = Path(ledger_path) if ledger_path else DEFAULT_LEDGER_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ledger, indent=2), encoding="utf-8")


def record_compute_usage(
    pool_id: str,
    *,
    runtime_s: float,
    ledger_path: Optional[Path] = None,
) -> Dict[str, Any]:
    ledger = load_compute_ledger(ledger_path)
    pool = (ledger.get("pools") or {}).get(pool_id)
    if not isinstance(pool, dict):
        return {"ok": False, "error": f"Unknown pool: {pool_id}"}
    rate = float(pool.get("cu_per_hour", 4.8))
    burned = round((max(0.0, float(runtime_s)) / 3600.0) * rate, 4)
    pool["cu_used_total"] = round(float(pool.get("cu_used_total", 0.0)) + burned, 4)
    pool["cu_remaining"] = round(max(0.0, float(pool.get("cu_remaining", 0.0)) - burned), 4)
    pool["session_runtime_s"] = round(float(pool.get("session_runtime_s", 0.0)) + max(0.0, float(runtime_s)), 1)
    save_compute_ledger(ledger, ledger_path)
    return {"ok": True, "pool_id": pool_id, "burned_cu": burned, "cu_remaining": pool["cu_remaining"]}


def build_default_cartridge_jobs(dataset_dir: Optional[Path] = None) -> List[ColabJobSpec]:
    """Canonical 1-to-1 mapping between compiled cartridge bundles and Colab jobs."""
    base = Path(dataset_dir) if dataset_dir is not None else DEFAULT_BUNDLE_DIR
    try:
        base_str = base.resolve().relative_to(MULTI_DIR.resolve()).as_posix()
    except Exception:
        base_str = str(base).rstrip("/\\").replace("\\", "/")
    jobs: List[ColabJobSpec] = []
    for spec in DEFAULT_BUNDLE_SPECS:
        jobs.append(ColabJobSpec(
            id=str(spec["id"]),
            target_model=str(spec["target_model"]),
            stage=str(spec["stage"]),
            dataset_path=f"{base_str}/{spec['dataset_file']}",
            tier=int(spec["tier"]),
            estimated_minutes=float(spec["estimated_minutes"]),
        ))
    return jobs


def plan_default_cartridge_execution(
    dataset_dir: Optional[Path] = None,
    compute_state: Optional[Dict[str, Any]] = None,
    *,
    now: Optional[float] = None,
) -> Dict[str, Any]:
    return plan_colab_execution(build_default_cartridge_jobs(dataset_dir), compute_state, now=now)


def estimate_job_compute(jobs: List[ColabJobSpec], *, gpu_tier: str = "L4") -> Dict[str, Any]:
    rate = _GPU_CU_PER_HOUR.get(gpu_tier.upper(), 4.8)
    total_min = sum(max(1.0, float(j.estimated_minutes)) for j in jobs)
    total_cu = round((total_min / 60.0) * rate, 3)
    return {"job_count": len(jobs), "estimated_minutes": round(total_min, 1), "estimated_cu": total_cu, "gpu_tier": gpu_tier}


def _pool_available(pool: Dict[str, Any], floor_cu: float, now: float) -> bool:
    if not pool.get("enabled", True):
        return False
    if float(pool.get("cooldown_until_ts", 0.0)) > now:
        return False
    return float(pool.get("cu_remaining", 0.0)) > floor_cu


def plan_colab_execution(
    jobs: List[ColabJobSpec],
    compute_state: Optional[Dict[str, Any]] = None,
    *,
    now: Optional[float] = None,
) -> Dict[str, Any]:
    """Autonomously decide whether to run 1 Colab notebook or split across 2 parallel Colab notebooks."""
    ts = float(now if now is not None else time.time())
    state = compute_state or load_compute_ledger()
    floor_cu = float(state.get("budget_floor_cu", 5.0))
    pools = state.get("pools") or {}
    p1 = pools.get("pool_1") or {}
    p2 = pools.get("pool_2") or {}

    p1_ok = _pool_available(p1, floor_cu, ts)
    p2_ok = _pool_available(p2, floor_cu, ts)
    est = estimate_job_compute(jobs, gpu_tier=str(p1.get("gpu_tier", "L4")))

    if not jobs:
        return {
            "worker_count": 1,
            "reason": "no_jobs_fallback_single",
            "pool_1_jobs": [],
            "pool_2_jobs": [],
            "estimated_cu": 0.0,
            "estimated_minutes": 0.0,
            "gpu_tier": str(p1.get("gpu_tier", "L4")),
        }

    # Single small job or only 1 pool available -> 1 notebook
    if len(jobs) <= 1 or not (p1_ok and p2_ok):
        reason = "single_small_job" if len(jobs) <= 1 else "only_one_pool_within_budget"
        return {
            "worker_count": 1,
            "reason": reason,
            "pool_1_jobs": [asdict(j) for j in jobs],
            "pool_2_jobs": [],
            "estimated_cu": est["estimated_cu"],
            "estimated_minutes": est["estimated_minutes"],
            "gpu_tier": str(p1.get("gpu_tier", "L4")),
        }

    # Multiple independent jobs + both pools healthy -> split across 2 parallel Colab notebooks
    # Balance by estimated minutes (greedy 2-way partition)
    sorted_jobs = sorted(jobs, key=lambda j: j.estimated_minutes, reverse=True)
    g1: List[ColabJobSpec] = []
    g2: List[ColabJobSpec] = []
    m1, m2 = 0.0, 0.0
    for j in sorted_jobs:
        if m1 <= m2:
            g1.append(j)
            m1 += j.estimated_minutes
        else:
            g2.append(j)
            m2 += j.estimated_minutes

    return {
        "worker_count": 2,
        "reason": f"parallel_split_{len(jobs)}_jobs_across_2_pools",
        "pool_1_jobs": [asdict(j) for j in g1],
        "pool_2_jobs": [asdict(j) for j in g2],
        "estimated_cu": est["estimated_cu"],
        "estimated_minutes": round(max(m1, m2), 1),
        "gpu_tier": str(p1.get("gpu_tier", "L4")),
    }


def _dataset_row_count(dataset_path: str, job: Optional[Dict[str, Any]] = None) -> int:
    p = Path(dataset_path)
    if not p.is_absolute():
        cand = MULTI_DIR / dataset_path
        if cand.is_file():
            p = cand
    if p.is_file():
        try:
            return sum(1 for ln in p.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip())
        except Exception:
            pass
    return int((job or {}).get("rows") or 0)


def _quant_for_job(job: Dict[str, Any]) -> str:
    tier = int(job.get("tier", 2))
    return "f16" if tier == 1 else "q8_0"


def _rank_for_job(job: Dict[str, Any]) -> int:
    return 4 if int(job.get("tier", 2)) == 1 else 32


def build_colab_notebook_json(pool_id: str, jobs: List[Dict[str, Any]], *, gpu_tier: str = "L4") -> Dict[str, Any]:
    """Build a clean, ready-to-execute Colab .ipynb dict for the assigned job list."""
    cmds = [
        "!nvidia-smi",
        "%cd /content/MultiAgenticSenik",
    ]
    md_lines = [
        f"# Senik Auto-Train ({pool_id}, {gpu_tier})\n",
        "Generated by `senik_colab_orchestrator.py`.\n",
        "- Target base node: **KNOX `:18091`** — `senik-architect-3b-v2`\n",
        "- Base GGUF: `senik-architect-3b-v2-q4_k_m.gguf` | SHA16: `0bbaab0744b1ff64`\n",
        "- Mounted artifacts: `./minted_cartridges/*.gguf` ready for `--lora-scaled` deployment.\n",
    ]
    for j in jobs:
        ds = str(j.get("dataset_path", "training/datasets/cartridge_bundles/coder_multi_patch_sft.jsonl"))
        cid = str(j.get("id", "coder_multi_patch"))
        tier = int(j.get("tier", 2))
        target_node = "jetson_8082" if j.get("target_model") == "core_4b" else "knox_18091"
        base = BASE_GGUF_BY_NODE.get(target_node, BASE_GGUF_BY_NODE["knox_18091"])
        quant = _quant_for_job(j)
        rank = _rank_for_job(j)
        rows = _dataset_row_count(ds, j)
        out_gguf = f"{cid}_{quant}.gguf"
        domain = str(j.get("domain") or {
            "steering_tool_json": "tool_steering",
            "coder_multi_patch": "python_coding",
            "ops_specialist": "ops_logistics_audit",
        }.get(cid, "python_coding"))
        cmds.append(
            f"# {cid} | dataset={ds} | rows={rows} | preset r={rank} {quant.upper()} | "
            f"base={base['base_gguf']} | sha16={base['base_sha16']}"
        )
        cmds.append(
            f"!python training/colab/mint_senik_cartridges.py --tier {tier} "
            f"--cartridge-id {cid} --domain {domain} --target-node {target_node} "
            f"--dataset {ds} --out-dir ./minted_cartridges"
        )
        cmds.append(
            f"!python -c \"from pathlib import Path; p=Path('./minted_cartridges/{out_gguf}'); "
            f"assert p.is_file() and p.stat().st_size > 0, 'missing {out_gguf}'; "
            f"print('READY_TO_MOUNT', p.name, p.stat().st_size)\""
        )
        md_lines.append(f"- `{cid}`: `{ds}` ({rows} rows, r={rank} {quant.upper()}) → `./minted_cartridges/{out_gguf}`\n")
    return {
        "nbformat": 4,
        "nbformat_minor": 0,
        "metadata": {
            "colab": {"provenance": [], "gpuType": gpu_tier},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "senik_pool": pool_id,
            "senik_base_gguf": "senik-architect-3b-v2-q4_k_m.gguf",
            "senik_base_sha16": "0bbaab0744b1ff64",
        },
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": md_lines,
            },
            {
                "cell_type": "code",
                "metadata": {},
                "execution_count": None,
                "outputs": [],
                "source": [line + "\n" for line in cmds],
            },
        ],
    }


def stage_colab_notebooks(plan: Dict[str, Any], *, out_dir: Optional[Path] = None) -> Dict[str, str]:
    target_dir = Path(out_dir) if out_dir else DEFAULT_COLAB_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    staged: Dict[str, str] = {}
    gpu = str(plan.get("gpu_tier") or "L4")
    p1_path = target_dir / "senik_auto_train_pool1.ipynb"
    p1_path.write_text(json.dumps(build_colab_notebook_json("pool_1", plan.get("pool_1_jobs") or [], gpu_tier=gpu), indent=2), encoding="utf-8")
    staged["pool_1"] = str(p1_path)
    if int(plan.get("worker_count", 1)) >= 2 and plan.get("pool_2_jobs"):
        p2_path = target_dir / "senik_auto_train_pool2.ipynb"
        p2_path.write_text(json.dumps(build_colab_notebook_json("pool_2", plan.get("pool_2_jobs") or [], gpu_tier=gpu), indent=2), encoding="utf-8")
        staged["pool_2"] = str(p2_path)
    return staged
