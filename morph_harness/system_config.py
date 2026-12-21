"""Thread-safe runtime system configuration store with schema validation and presets."""
from __future__ import annotations

import copy
import json
import math
import os
import tempfile
import threading
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "state" / "system_config.json"

DEFAULT_CONFIG: Dict[str, Any] = {
    "vision": {
        "enabled": True,
        "privacy_shutter": False,
        "motion_threshold": 0.15,
        "capture_interval_ms": 1500,
        "proactive_commentary": False,
        "target_backend": "jetson_8082",
    },
    "voice_face": {
        "tts_enabled": True,
        "barge_in_enabled": True,
        "face_bridge_enabled": True,
        "cognitive_decay_sec": 600,
    },
    "engine": {
        "sovereign_local": False,
        "web_search_enabled": True,
        "fetch_url_enabled": True,
        "tier0_enabled": True,
        "tier1_enabled": True,
        "tier2_enabled": True,
        "escalate_on_stall": False,
        "max_steps": 10,
    },
    "agency": {
        "enabled": False,
        "interval_sec": 300,
        "watchers": {
            "repo_tests": True,
            "cluster_health": True,
            "distillation_ready": True,
        },
        "watched_workspaces": [],
    },
    "safety": {
        "agent_tx_enabled": True,
        "blast_radius_threshold": 0.7,
        "strict_identity_isolation": True,
        "distillation_harvester_enabled": True,
    },
    "hardware": {
        "knox_url": "http://127.0.0.1:18091",
        "jetson_url": "http://192.168.55.1:8082",
        "lora_norm_cap": 0.65,
        "lora_lane_override": "auto",
        "max_local_ctx": 12288,
        "max_local_scale": 0.5,
        "extra_pause_services": [],
        "active_profile_tier": "uncalibrated",
    },
}

PRESETS: Dict[str, Dict[str, Any]] = {
    "sovereign_local_ide": {
        "engine": {
            "sovereign_local": True,
            "web_search_enabled": False,
            "fetch_url_enabled": False,
            "escalate_on_stall": True,
        },
        "safety": {
            "agent_tx_enabled": True,
        },
    },
    "companion_vision": {
        "vision": {
            "enabled": True,
            "privacy_shutter": False,
            "proactive_commentary": True,
        },
        "voice_face": {
            "tts_enabled": True,
            "face_bridge_enabled": True,
        },
    },
    "max_safety_lockdown": {
        "engine": {
            "sovereign_local": True,
            "web_search_enabled": False,
            "fetch_url_enabled": False,
        },
        "vision": {
            "enabled": False,
            "privacy_shutter": True,
        },
        "safety": {
            "agent_tx_enabled": True,
            "blast_radius_threshold": 0.35,
            "strict_identity_isolation": True,
        },
        "agency": {
            "enabled": False,
        },
    },
    "full_autonomous": {
        "engine": {
            "sovereign_local": False,
            "web_search_enabled": True,
            "fetch_url_enabled": True,
            "escalate_on_stall": True,
            "max_steps": 12,
        },
        "agency": {
            "enabled": True,
        },
    },
}

_NUMERIC_BOUNDS: Dict[str, Tuple[float, float]] = {
    "engine.max_steps": (1, 24),
    "safety.blast_radius_threshold": (0.0, 1.0),
    "hardware.lora_norm_cap": (0.0, 2.0),
    "hardware.max_local_scale": (0.0, 2.0),
    "hardware.max_local_ctx": (512, 131072),
    "vision.motion_threshold": (0.0, 1.0),
    "voice_face.cognitive_decay_sec": (10, float("inf")),
    "agency.interval_sec": (10, float("inf")),
    "vision.capture_interval_ms": (100, float("inf")),
}


def _deep_merge(base: Dict[str, Any], updates: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in updates.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _is_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _validate_value_type(path: str, value: Any, schema_val: Any) -> None:
    if isinstance(schema_val, bool):
        if not isinstance(value, bool):
            raise ValueError(f"Expected bool for '{path}', got {type(value).__name__}")
        return
    if isinstance(schema_val, int):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"Expected int for '{path}', got {type(value).__name__}")
        return
    if isinstance(schema_val, float):
        if not _is_number(value) or not math.isfinite(float(value)):
            raise ValueError(f"Expected finite number for '{path}', got {value!r}")
        return
    if isinstance(schema_val, str):
        if not isinstance(value, str):
            raise ValueError(f"Expected str for '{path}', got {type(value).__name__}")
        return
    if isinstance(schema_val, list):
        if not isinstance(value, list) or not all(isinstance(x, str) for x in value):
            raise ValueError(f"Expected list[str] for '{path}', got {type(value).__name__}")
        return
    if isinstance(schema_val, dict):
        if not isinstance(value, dict):
            raise ValueError(f"Expected dict for '{path}', got {type(value).__name__}")
        for sub_k, sub_v in value.items():
            if sub_k not in schema_val:
                raise ValueError(f"Unknown key '{path}.{sub_k}'")
            _validate_value_type(f"{path}.{sub_k}", sub_v, schema_val[sub_k])


def validate_config(cfg: Dict[str, Any]) -> None:
    """Validate top-level sections, key types, and numeric bounds; raises ValueError on failure."""
    if not isinstance(cfg, dict):
        raise ValueError("Config must be a dict")
    for section, value in cfg.items():
        if section not in DEFAULT_CONFIG:
            raise ValueError(f"Unknown config section '{section}'")
        _validate_value_type(section, value, DEFAULT_CONFIG[section])
    for dot_key, (lo, hi) in _NUMERIC_BOUNDS.items():
        sec, key = dot_key.split(".", 1)
        sec_map = cfg.get(sec)
        if not isinstance(sec_map, dict) or key not in sec_map:
            continue
        raw = sec_map[key]
        if not _is_number(raw):
            raise ValueError(f"Expected numeric value for '{dot_key}'")
        fval = float(raw)
        if not math.isfinite(fval) or fval < lo or fval > hi:
            raise ValueError(f"Value {raw!r} for '{dot_key}' out of bounds [{lo}, {hi}]")
    eng = cfg.get("engine")
    if isinstance(eng, dict):
        if (
            eng.get("tier0_enabled") is False
            and eng.get("tier1_enabled") is False
            and eng.get("tier2_enabled") is False
        ):
            raise ValueError("At least one engine tier (tier0, tier1, or tier2) must remain enabled.")


def _atomic_write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".senik_syscfg_", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, ensure_ascii=False)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


class SystemConfigStore:
    """Thread-safe persistent runtime config store with presets and live subscribers."""

    def __init__(self, config_path: Optional[Path | str] = None) -> None:
        self.config_path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
        self._lock = threading.RLock()
        self._subscribers: List[Callable[[Dict[str, Any]], None]] = []
        self._version: int = 0
        self._config: Dict[str, Any] = self._load_initial()

    def _load_initial(self) -> Dict[str, Any]:
        defaults = copy.deepcopy(DEFAULT_CONFIG)
        if not self.config_path.exists():
            return defaults
        try:
            raw = json.loads(self.config_path.read_text(encoding="utf-8"))
        except Exception:
            return defaults
        if not isinstance(raw, dict):
            return defaults
        # Filter unknown top-level keys on load so corrupt/stale files fail open cleanly.
        filtered = {k: v for k, v in raw.items() if k in DEFAULT_CONFIG}
        merged = _deep_merge(defaults, filtered)
        try:
            validate_config(merged)
            return merged
        except ValueError:
            return defaults

    @property
    def version(self) -> int:
        with self._lock:
            return self._version

    def get(self) -> Dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self._config)

    def get_value(self, dot_key: str, default: Any = None) -> Any:
        parts = [p for p in str(dot_key or "").split(".") if p]
        if not parts:
            return default
        with self._lock:
            cur: Any = self._config
            for part in parts:
                if isinstance(cur, dict) and part in cur:
                    cur = cur[part]
                else:
                    return default
            return copy.deepcopy(cur)

    def patch(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(updates, dict):
            raise ValueError("updates must be a dict")
        for section in updates:
            if section not in DEFAULT_CONFIG:
                raise ValueError(f"Unknown config section '{section}'")
        with self._lock:
            candidate = _deep_merge(self._config, updates)
            validate_config(candidate)
            _atomic_write_json(self.config_path, candidate)
            self._config = candidate
            self._version += 1
            snapshot = copy.deepcopy(self._config)
            subs = list(self._subscribers)
        self._notify(subs, snapshot)
        return snapshot

    def apply_preset(self, name: str) -> Dict[str, Any]:
        key = str(name or "").strip()
        if key not in PRESETS:
            raise ValueError(f"Unknown preset '{key}'. Available: {', '.join(sorted(PRESETS))}")
        return self.patch(PRESETS[key])

    def reset(self) -> Dict[str, Any]:
        with self._lock:
            candidate = copy.deepcopy(DEFAULT_CONFIG)
            _atomic_write_json(self.config_path, candidate)
            self._config = candidate
            self._version += 1
            snapshot = copy.deepcopy(self._config)
            subs = list(self._subscribers)
        self._notify(subs, snapshot)
        return snapshot

    def subscribe(self, fn: Callable[[Dict[str, Any]], None]) -> None:
        if not callable(fn):
            raise ValueError("subscriber must be callable")
        with self._lock:
            if fn not in self._subscribers:
                self._subscribers.append(fn)

    @staticmethod
    def _notify(subs: List[Callable[[Dict[str, Any]], None]], snapshot: Dict[str, Any]) -> None:
        for fn in subs:
            try:
                fn(copy.deepcopy(snapshot))
            except Exception:
                pass
