"""Edge telemetry, llama-server capability probing, and prefix-cache benchmark utilities."""
from __future__ import annotations

import ctypes
import json
import os
import subprocess
import time
import urllib.request
from typing import Any, Dict, Optional

DEFAULT_KNOX_URL = "http://127.0.0.1:18091"
DEFAULT_JETSON_URL = "http://192.168.55.1:8082"

_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0

_STATIC_PREFIX = (
    "You are Senik, a deterministic local systems assistant operating on edge hardware. "
    "Always prefer concise, verified facts grounded in tool output rather than speculation. "
    "Preserve exact identifiers, file paths, exit codes, and numeric values verbatim. "
    "When inspecting repositories, read target slices before editing and verify with targeted tests. "
) * 8  # ~400+ tokens static prefix for KV cache reuse measurement


def _normalize_base_url(url: str) -> str:
    u = str(url or "").strip().rstrip("/")
    for suffix in ("/v1/chat/completions", "/health", "/props"):
        if u.endswith(suffix):
            u = u[: -len(suffix)].rstrip("/")
    return u


def _http_get_json(url: str, timeout_s: float) -> tuple[bool, int, Any, str]:
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            code = int(getattr(resp, "status", None) or resp.getcode() or 0)
            body = resp.read().decode("utf-8", errors="replace")
            try:
                data = json.loads(body) if body.strip() else {}
            except json.JSONDecodeError:
                data = {}
            return code == 200, code, data, ""
    except Exception as exc:
        return False, 0, None, f"{type(exc).__name__}: {exc}"


def _probe_gpu(timeout_s: float) -> Dict[str, Any]:
    cmd = [
        "nvidia-smi",
        "--query-gpu=name,memory.used,memory.total,temperature.gpu,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    kwargs: Dict[str, Any] = {
        "capture_output": True,
        "text": True,
        "timeout": max(0.5, float(timeout_s)),
        "encoding": "utf-8",
        "errors": "replace",
    }
    if _CREATE_NO_WINDOW:
        kwargs["creationflags"] = _CREATE_NO_WINDOW
    try:
        proc = subprocess.run(cmd, **kwargs)
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    if proc.returncode != 0 or not (proc.stdout or "").strip():
        return {"ok": False, "error": (proc.stderr or "nvidia-smi unavailable").strip()[:200]}
    line = proc.stdout.strip().splitlines()[0]
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < 5:
        return {"ok": False, "error": f"unexpected nvidia-smi output: {line[:120]}"}

    def _to_float(val: str) -> Optional[float]:
        try:
            return float(val)
        except ValueError:
            return None

    return {
        "ok": True,
        "name": parts[0],
        "memory_used_mib": _to_float(parts[1]),
        "memory_total_mib": _to_float(parts[2]),
        "temperature_c": _to_float(parts[3]),
        "utilization_pct": _to_float(parts[4]),
    }


def _probe_ram() -> Dict[str, Any]:
    try:
        import psutil  # type: ignore

        vm = psutil.virtual_memory()
        return {
            "ok": True,
            "total_mib": round(vm.total / (1024.0 * 1024.0), 1),
            "available_mib": round(vm.available / (1024.0 * 1024.0), 1),
            "used_pct": float(vm.percent),
        }
    except Exception:
        pass

    if os.name == "nt":
        try:
            class _MEMORYSTATUSEX(ctypes.Structure):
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

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return {
                    "ok": True,
                    "total_mib": round(stat.ullTotalPhys / (1024.0 * 1024.0), 1),
                    "available_mib": round(stat.ullAvailPhys / (1024.0 * 1024.0), 1),
                    "used_pct": float(stat.dwMemoryLoad),
                }
        except Exception as exc:
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    else:
        try:
            info: Dict[str, int] = {}
            with open("/proc/meminfo", "r", encoding="utf-8") as fh:
                for ln in fh:
                    if ":" in ln:
                        k, rest = ln.split(":", 1)
                        toks = rest.strip().split()
                        if toks and toks[0].isdigit():
                            info[k] = int(toks[0])
            total_kb = info.get("MemTotal", 0)
            avail_kb = info.get("MemAvailable", 0)
            if total_kb > 0:
                return {
                    "ok": True,
                    "total_mib": round(total_kb / 1024.0, 1),
                    "available_mib": round(avail_kb / 1024.0, 1),
                    "used_pct": round((1.0 - (avail_kb / total_kb)) * 100.0, 1),
                }
        except Exception as exc:
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    return {"ok": False, "error": "ram_probe_unavailable"}


def probe_llama_server_capabilities(url: str, timeout_s: float = 2.0) -> Dict[str, Any]:
    """Probe /health and /props on a llama-server endpoint (fail-open)."""
    base = _normalize_base_url(url)
    if not base:
        return {"ok": False, "url": "", "healthy": False, "props_ok": False, "error": "empty_url"}

    timeout = max(0.2, float(timeout_s))
    healthy, code, _, health_err = _http_get_json(f"{base}/health", timeout)
    props_ok, _, props, props_err = _http_get_json(f"{base}/props", timeout)
    props_dict = props if isinstance(props, dict) else {}
    gen_settings = props_dict.get("default_generation_settings")
    gen_params = gen_settings.get("params") if isinstance(gen_settings, dict) else {}
    n_ctx = None
    if isinstance(gen_settings, dict) and gen_settings.get("n_ctx") is not None:
        n_ctx = gen_settings.get("n_ctx")
    elif props_dict.get("n_ctx") is not None:
        n_ctx = props_dict.get("n_ctx")
    cache_reuse = props_dict.get("cache_reuse")
    if cache_reuse is None and isinstance(gen_params, dict):
        cache_reuse = gen_params.get("cache_reuse")
    kv_reuse_active = bool(cache_reuse) if cache_reuse is not None else bool(props_ok)

    return {
        "ok": healthy,
        "url": base,
        "healthy": healthy,
        "status_code": code,
        "props_ok": props_ok,
        "total_slots": props_dict.get("total_slots"),
        "n_ctx": n_ctx,
        "cache_reuse": cache_reuse,
        "kv_cache_reuse_active": kv_reuse_active,
        "model": props_dict.get("model_path") or props_dict.get("model") or "",
        "error": health_err or ("" if props_ok else props_err),
    }


def collect_edge_telemetry(config_store: Optional[Any] = None, timeout_s: float = 2.0) -> Dict[str, Any]:
    """Collect KNOX GPU, OS RAM, KNOX :18091, and Jetson :8082 edge telemetry."""
    knox_url = DEFAULT_KNOX_URL
    jetson_url = DEFAULT_JETSON_URL
    sovereign_local = False
    if config_store is not None:
        try:
            cfg = config_store.get()
            hw = cfg.get("hardware") or {}
            eng = cfg.get("engine") or {}
            knox_url = str(hw.get("knox_url") or knox_url)
            jetson_url = str(hw.get("jetson_url") or jetson_url)
            sovereign_local = bool(eng.get("sovereign_local", False))
        except Exception:
            pass

    timeout = max(0.2, float(timeout_s))
    gpu = _probe_gpu(timeout)
    ram = _probe_ram()
    knox = probe_llama_server_capabilities(knox_url, timeout_s=timeout)
    jetson = probe_llama_server_capabilities(jetson_url, timeout_s=timeout)
    kv_reuse_active = bool(
        knox.get("kv_cache_reuse_active") or jetson.get("kv_cache_reuse_active")
    )

    return {
        "ok": True,
        "sovereign_local": sovereign_local,
        "kv_cache_reuse_active": kv_reuse_active,
        "gpu": gpu,
        "ram": ram,
        "knox": knox,
        "jetson": jetson,
        "checked_at": time.time(),
    }


def measure_prefix_cache_speedup(
    url: str = "http://127.0.0.1:18091/v1/chat/completions",
    timeout_s: float = 30.0,
) -> Dict[str, Any]:
    """Send two short requests sharing a ~400-token prefix with cache_prompt=True."""
    target = str(url or "").strip()
    if not target:
        return {"ok": False, "cold_ms": 0.0, "warm_ms": 0.0, "speedup_x": 0.0, "error": "empty_url"}
    if not target.endswith("/v1/chat/completions"):
        target = f"{_normalize_base_url(target)}/v1/chat/completions"

    def _send(user_text: str) -> float:
        payload = {
            "model": "senik",
            "messages": [
                {"role": "system", "content": _STATIC_PREFIX},
                {"role": "user", "content": user_text},
            ],
            "cache_prompt": True,
            "max_tokens": 8,
            "temperature": 0.0,
            "stream": False,
        }
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            target,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=max(1.0, float(timeout_s))) as resp:
            resp.read()
        return (time.perf_counter() - t0) * 1000.0

    try:
        cold_ms = _send("Acknowledge with OK.")
        warm_ms = _send("Reply with READY.")
    except Exception as exc:
        return {
            "ok": False,
            "url": target,
            "cold_ms": 0.0,
            "warm_ms": 0.0,
            "speedup_x": 0.0,
            "error": f"{type(exc).__name__}: {exc}",
        }

    speedup_x = round(cold_ms / max(warm_ms, 0.1), 2)
    return {
        "ok": True,
        "url": target,
        "cold_ms": round(cold_ms, 1),
        "warm_ms": round(warm_ms, 1),
        "speedup_x": speedup_x,
    }
