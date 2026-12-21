"""Opt-in local hardware diagnostics and tailored profile generator for Senik.

Strictly permission-gated: no OS, CPU, RAM, GPU, disk, runtime, or companion-node
probe executes unless ``consent is True`` is passed explicitly.
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import socket
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, Literal, Optional, Tuple

DEFAULT_PROFILE_PATH = Path(__file__).resolve().parent / "state" / "hardware_profile.json"

HardwareTier = Literal[
    "dual_node_edge",
    "apple_silicon_unified",
    "gpu_16gb_plus_max",
    "gpu_8_12gb_pro",
    "gpu_4gb_compact",
    "cpu_standard",
    "cpu_minimal",
]

_PROFILE_LOCK = threading.RLock()
_RUNTIME_NAMES: Tuple[str, ...] = ("python", "git", "llama-server", "ollama")


def _subprocess_creationflags() -> int:
    if os.name == "nt":
        return int(getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000))
    return 0


def _run_probe_cmd(args: list[str], timeout_s: float = 2.5) -> Optional[str]:
    try:
        proc = subprocess.run(
            args,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
            creationflags=_subprocess_creationflags(),
        )
    except Exception:
        return None
    if proc.returncode != 0:
        return None
    out = (proc.stdout or "").strip()
    return out or None


def _probe_memory() -> Tuple[float, float]:
    try:
        import psutil  # type: ignore[import-untyped]

        vm = psutil.virtual_memory()
        return round(vm.total / (1024**3), 2), round(vm.available / (1024**3), 2)
    except Exception:
        pass

    if os.name == "nt":
        try:
            import ctypes

            class _MemStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemStatus()
            stat.dwLength = ctypes.sizeof(_MemStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return (
                    round(stat.ullTotalPhys / (1024**3), 2),
                    round(stat.ullAvailPhys / (1024**3), 2),
                )
        except Exception:
            pass
    elif Path("/proc/meminfo").is_file():
        try:
            total_kb = avail_kb = 0.0
            for line in Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemTotal:"):
                    total_kb = float(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    avail_kb = float(line.split()[1])
            if total_kb > 0:
                return round(total_kb / (1024**2), 2), round(avail_kb / (1024**2), 2)
        except Exception:
            pass

    return 0.0, 0.0


def _probe_cpu_physical(logical: int) -> int:
    try:
        import psutil  # type: ignore[import-untyped]

        count = psutil.cpu_count(logical=False)
        if count and count > 0:
            return int(count)
    except Exception:
        pass
    return max(1, logical // 2) if logical > 1 else max(1, logical)


def _probe_gpu(os_name: str, arch: str, ram_total_gb: float) -> Dict[str, Any]:
    if shutil.which("nvidia-smi"):
        out = _run_probe_cmd(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            timeout_s=3.0,
        )
        if out:
            names: list[str] = []
            max_vram = 0
            for raw_line in out.splitlines():
                parts = [p.strip() for p in raw_line.split(",")]
                if not parts or not parts[0]:
                    continue
                names.append(parts[0])
                if len(parts) >= 2:
                    try:
                        max_vram = max(max_vram, int(float(parts[1])))
                    except ValueError:
                        pass
            if names:
                return {
                    "vendor": "nvidia",
                    "name": names[0],
                    "vram_mb": max_vram,
                    "unified_memory": False,
                    "gpu_count": len(names),
                }

    if os_name.lower() == "darwin" and arch.lower() in ("arm64", "aarch64"):
        brand = _run_probe_cmd(["sysctl", "-n", "machdep.cpu.brand_string"], timeout_s=2.0) or "Apple Silicon"
        return {
            "vendor": "apple",
            "name": brand,
            "vram_mb": int(round(max(0.0, ram_total_gb) * 1024)),
            "unified_memory": True,
            "gpu_count": 1,
        }

    if shutil.which("rocm-smi"):
        out = _run_probe_cmd(["rocm-smi", "--showmeminfo", "vram", "--json"], timeout_s=3.0)
        if out:
            vram_mb = 0
            try:
                parsed = json.loads(out)
                if isinstance(parsed, dict):
                    for val in parsed.values():
                        if isinstance(val, dict):
                            total_b = val.get("VRAM Total Memory (B)")
                            if total_b is not None:
                                vram_mb = max(vram_mb, int(float(total_b) / (1024**2)))
            except Exception:
                pass
            return {
                "vendor": "amd",
                "name": "AMD ROCm GPU",
                "vram_mb": vram_mb,
                "unified_memory": False,
                "gpu_count": 1,
            }

    return {
        "vendor": "cpu",
        "name": None,
        "vram_mb": 0,
        "unified_memory": False,
        "gpu_count": 0,
    }


def _probe_disk_gb(target: Path) -> float:
    try:
        anchor = target if target.exists() else target.parent
        usage = shutil.disk_usage(anchor if anchor.exists() else Path.cwd())
        return round(usage.free / (1024**3), 2)
    except Exception:
        return 0.0


def _probe_runtimes() -> Dict[str, Optional[str]]:
    return {name: shutil.which(name) for name in _RUNTIME_NAMES}


def _probe_jetson_companion(timeout_s: float = 0.4) -> bool:
    host = (os.environ.get("JETSON_HOST") or "192.168.55.1").strip()
    if not host:
        return False
    try:
        port = int(os.environ.get("JETSON_LLAMA_PORT") or 8082)
    except ValueError:
        port = 8082
    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return True
    except OSError:
        return False


def _probe_real_hardware(profile_path: Path) -> Dict[str, Any]:
    os_name = platform.system()
    arch = platform.machine()
    cpu_logical = int(os.cpu_count() or 1)
    cpu_physical = _probe_cpu_physical(cpu_logical)
    ram_total_gb, ram_free_gb = _probe_memory()
    gpu = _probe_gpu(os_name, arch, ram_total_gb)
    disk_free_gb = _probe_disk_gb(profile_path)
    runtimes = _probe_runtimes()
    jetson_reachable = _probe_jetson_companion()
    return {
        "os": os_name,
        "os_release": platform.release(),
        "arch": arch,
        "cpu_physical": cpu_physical,
        "cpu_logical": cpu_logical,
        "ram_total_gb": ram_total_gb,
        "ram_free_gb": ram_free_gb,
        "disk_free_gb": disk_free_gb,
        "gpu": gpu,
        "runtimes": runtimes,
        "jetson_reachable": jetson_reachable,
        "dual_node": jetson_reachable,
    }


def _normalize_override(raw: Dict[str, Any]) -> Dict[str, Any]:
    os_name = str(raw.get("os") or raw.get("platform") or platform.system())
    arch = str(raw.get("arch") or raw.get("machine") or platform.machine())
    cpu_logical = int(raw.get("cpu_logical") or raw.get("cpu_cores") or os.cpu_count() or 1)
    cpu_physical = int(raw.get("cpu_physical") or max(1, cpu_logical // 2) or 1)
    ram_total_gb = float(raw.get("ram_total_gb") if raw.get("ram_total_gb") is not None else raw.get("ram_gb", 0.0))
    ram_free_gb = float(raw.get("ram_free_gb") if raw.get("ram_free_gb") is not None else ram_total_gb * 0.5)
    disk_free_gb = float(raw.get("disk_free_gb") or 0.0)

    raw_gpu = raw.get("gpu") if isinstance(raw.get("gpu"), dict) else {}
    vendor = str(raw_gpu.get("vendor") or raw.get("gpu_vendor") or "cpu").lower()
    gpu_name = raw_gpu.get("name") if "name" in raw_gpu else raw.get("gpu_name")
    vram_raw = raw_gpu.get("vram_mb") if "vram_mb" in raw_gpu else raw.get("vram_mb", raw.get("gpu_vram_mb", 0))
    vram_mb = int(float(vram_raw or 0))
    unified = bool(
        raw_gpu.get("unified_memory")
        or raw.get("unified_memory")
        or (os_name.lower() == "darwin" and arch.lower() in ("arm64", "aarch64"))
    )
    if unified and vendor == "cpu":
        vendor = "apple"
    gpu_count = int(raw_gpu.get("gpu_count") if "gpu_count" in raw_gpu else (1 if vram_mb > 0 or unified else 0))

    raw_runtimes = raw.get("runtimes") if isinstance(raw.get("runtimes"), dict) else {}
    runtimes = {name: raw_runtimes.get(name) for name in _RUNTIME_NAMES}
    jetson_reachable = bool(raw.get("jetson_reachable") or raw.get("dual_node"))
    dual_node = bool(raw.get("dual_node") or jetson_reachable)

    return {
        "os": os_name,
        "os_release": str(raw.get("os_release") or ""),
        "arch": arch,
        "cpu_physical": cpu_physical,
        "cpu_logical": cpu_logical,
        "ram_total_gb": round(ram_total_gb, 2),
        "ram_free_gb": round(ram_free_gb, 2),
        "disk_free_gb": round(disk_free_gb, 2),
        "gpu": {
            "vendor": vendor,
            "name": gpu_name,
            "vram_mb": vram_mb,
            "unified_memory": unified,
            "gpu_count": gpu_count,
        },
        "runtimes": runtimes,
        "jetson_reachable": jetson_reachable,
        "dual_node": dual_node,
    }


def classify_hardware_tier(hardware: Dict[str, Any]) -> HardwareTier:
    """Map normalized hardware facts into a Senik HardwareTier."""
    if hardware.get("dual_node") or hardware.get("jetson_reachable"):
        return "dual_node_edge"

    os_name = str(hardware.get("os") or "").lower()
    arch = str(hardware.get("arch") or "").lower()
    gpu = hardware.get("gpu") if isinstance(hardware.get("gpu"), dict) else {}
    vendor = str(gpu.get("vendor") or "cpu").lower()
    vram_mb = int(gpu.get("vram_mb") or 0)
    unified = bool(gpu.get("unified_memory"))
    ram_total_gb = float(hardware.get("ram_total_gb") or 0.0)

    if (os_name == "darwin" and arch in ("arm64", "aarch64")) or unified:
        return "apple_silicon_unified"

    if vendor in ("nvidia", "amd") or vram_mb > 0:
        if vram_mb >= 15000:
            return "gpu_16gb_plus_max"
        if vram_mb >= 7500:
            return "gpu_8_12gb_pro"
        if vram_mb >= 3500:
            return "gpu_4gb_compact"

    return "cpu_standard" if ram_total_gb >= 12.0 else "cpu_minimal"


def _build_tailoring(
    tier: HardwareTier,
    hardware: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    ram_gb = float(hardware.get("ram_total_gb") or 0.0)

    if tier == "dual_node_edge":
        recs = {
            "model_tier": "dual_edge_4b_plus_3b",
            "quantization": "Q4_K_M",
            "kv_cache": "q4_0",
            "max_ctx": 16384,
            "concurrency": 2,
        }
        patch = {
            "engine": {"max_steps": 16, "sovereign_local": True},
            "vision": {"enabled": True},
            "hardware": {
                "lora_norm_cap": 1.0,
                "max_local_ctx": 16384,
                "max_local_scale": 1.0,
                "active_profile_tier": tier,
            },
        }
    elif tier == "apple_silicon_unified":
        if ram_gb >= 32.0:
            max_ctx, max_steps, model_tier, concurrency = 32768, 16, "unified_7b_to_14b", 2
        elif ram_gb >= 16.0:
            max_ctx, max_steps, model_tier, concurrency = 16384, 14, "unified_4b_to_7b", 1
        else:
            max_ctx, max_steps, model_tier, concurrency = 8192, 10, "unified_3b_to_4b", 1
        recs = {
            "model_tier": model_tier,
            "quantization": "Q4_K_M",
            "kv_cache": "q8_0",
            "max_ctx": max_ctx,
            "concurrency": concurrency,
        }
        patch = {
            "engine": {"max_steps": max_steps, "sovereign_local": True},
            "vision": {"enabled": ram_gb >= 16.0},
            "hardware": {
                "lora_norm_cap": 1.0 if ram_gb >= 16.0 else 0.8,
                "max_local_ctx": max_ctx,
                "max_local_scale": 1.0,
                "active_profile_tier": tier,
            },
        }
    elif tier == "gpu_16gb_plus_max":
        recs = {
            "model_tier": "dense_14b_or_moe",
            "quantization": "Q4_K_M",
            "kv_cache": "q8_0",
            "max_ctx": 32768,
            "concurrency": 3,
        }
        patch = {
            "engine": {"max_steps": 20, "sovereign_local": True},
            "vision": {"enabled": True},
            "hardware": {
                "lora_norm_cap": 1.0,
                "max_local_ctx": 32768,
                "max_local_scale": 1.0,
                "active_profile_tier": tier,
            },
        }
    elif tier == "gpu_8_12gb_pro":
        recs = {
            "model_tier": "compact_7b_to_8b",
            "quantization": "Q4_K_M",
            "kv_cache": "q4_0",
            "max_ctx": 16384,
            "concurrency": 2,
        }
        patch = {
            "engine": {"max_steps": 14, "sovereign_local": True},
            "vision": {"enabled": True},
            "hardware": {
                "lora_norm_cap": 0.9,
                "max_local_ctx": 16384,
                "max_local_scale": 1.0,
                "active_profile_tier": tier,
            },
        }
    elif tier == "gpu_4gb_compact":
        recs = {
            "model_tier": "compact_3b",
            "quantization": "Q4_K_M",
            "kv_cache": "q4_0",
            "max_ctx": 8192,
            "concurrency": 1,
        }
        patch = {
            "engine": {"max_steps": 10, "sovereign_local": True},
            "vision": {"enabled": False},
            "hardware": {
                "lora_norm_cap": 0.75,
                "max_local_ctx": 8192,
                "max_local_scale": 0.85,
                "active_profile_tier": tier,
            },
        }
    elif tier == "cpu_standard":
        recs = {
            "model_tier": "cpu_compact_1_7b_to_3b",
            "quantization": "Q4_K_M",
            "kv_cache": "q4_0",
            "max_ctx": 4096,
            "concurrency": 1,
        }
        patch = {
            "engine": {"max_steps": 8, "sovereign_local": False},
            "vision": {"enabled": False},
            "hardware": {
                "lora_norm_cap": 0.6,
                "max_local_ctx": 4096,
                "max_local_scale": 0.7,
                "active_profile_tier": tier,
            },
        }
    else:
        recs = {
            "model_tier": "cpu_tiny_1_5b",
            "quantization": "Q4_0",
            "kv_cache": "q4_0",
            "max_ctx": 2048,
            "concurrency": 1,
        }
        patch = {
            "engine": {"max_steps": 6, "sovereign_local": False},
            "vision": {"enabled": False},
            "hardware": {
                "lora_norm_cap": 0.5,
                "max_local_ctx": 2048,
                "max_local_scale": 0.5,
                "active_profile_tier": tier,
            },
        }

    return recs, patch


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, indent=2, sort_keys=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.stem}_", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def run_system_diagnostic(
    consent: bool,
    *,
    probe_override: Optional[Dict[str, Any]] = None,
    profile_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run opt-in hardware diagnostic and atomically save the tailored profile.

    Refuses to touch hardware unless ``consent is True``.
    """
    if consent is not True:
        return {
            "ok": False,
            "error": "consent_required",
            "message": "Explicit user consent is required before probing system hardware.",
        }

    target_path = Path(profile_path) if profile_path is not None else DEFAULT_PROFILE_PATH
    hardware = (
        _normalize_override(probe_override)
        if probe_override is not None
        else _probe_real_hardware(target_path)
    )
    tier = classify_hardware_tier(hardware)
    recommendations, config_patch = _build_tailoring(tier, hardware)

    result: Dict[str, Any] = {
        "ok": True,
        "calibrated": True,
        "tier": tier,
        "hardware": hardware,
        "recommendations": recommendations,
        "config_patch": config_patch,
        "profile_path": str(target_path),
        "diagnosed_at": time.time(),
    }
    with _PROFILE_LOCK:
        _atomic_write_json(target_path, result)
    return result


def load_saved_profile(profile_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load the persisted hardware profile, or report uncalibrated cleanly."""
    target_path = Path(profile_path) if profile_path is not None else DEFAULT_PROFILE_PATH
    with _PROFILE_LOCK:
        if not target_path.is_file():
            return {"ok": True, "calibrated": False}
        try:
            data = json.loads(target_path.read_text(encoding="utf-8"))
        except Exception:
            return {"ok": True, "calibrated": False}
    if not isinstance(data, dict) or not data.get("tier"):
        return {"ok": True, "calibrated": False}
    return data


def apply_tailored_profile(config_store: Any, diag_result: Dict[str, Any]) -> Dict[str, Any]:
    """Apply a diagnostic result's ``config_patch`` to a ``SystemConfigStore``."""
    if not isinstance(diag_result, dict) or not diag_result.get("ok"):
        return {
            "ok": False,
            "error": "invalid_diagnostic",
            "message": "Diagnostic result must succeed before applying a tailored profile.",
        }
    patch = diag_result.get("config_patch")
    if not isinstance(patch, dict) or not patch:
        return {
            "ok": False,
            "error": "missing_config_patch",
            "message": "Diagnostic result does not contain a config_patch.",
        }
    updated = config_store.patch(patch)
    return {
        "ok": True,
        "tier": diag_result.get("tier"),
        "applied_patch": patch,
        "config": updated,
    }


__all__ = [
    "DEFAULT_PROFILE_PATH",
    "HardwareTier",
    "apply_tailored_profile",
    "classify_hardware_tier",
    "load_saved_profile",
    "run_system_diagnostic",
]
