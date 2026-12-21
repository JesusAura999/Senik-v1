"""Unified console entrypoint for Senik (`senik`, `senik-gateway`, `senik-init`, `senik-do`)."""
from __future__ import annotations

import argparse
import importlib
import json
import os
import shutil
import sys
import tempfile
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .system_diagnostics import (
    DEFAULT_PROFILE_PATH,
    apply_tailored_profile,
    load_saved_profile,
    run_system_diagnostic,
)

DEFAULT_GATEWAY_HOST = "127.0.0.1"
DEFAULT_GATEWAY_PORT = 18080
DEFAULT_GATEWAY_URL = f"http://{DEFAULT_GATEWAY_HOST}:{DEFAULT_GATEWAY_PORT}"
_STATE_DIR = Path(__file__).resolve().parent / "state"
_FALLBACK_CONFIG_PATH = _STATE_DIR / "system_config.json"


def _ensure_repo_parent_on_path() -> Path:
    repo_root = Path(__file__).resolve().parents[1]
    parent = repo_root.parent
    parent_str = str(parent)
    if parent_str not in sys.path:
        sys.path.insert(0, parent_str)
    return repo_root


def _deep_merge(base: Dict[str, Any], patch: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(base)
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


class _LocalJsonConfigStore:
    """Minimal atomic fallback store when SystemConfigStore is not yet importable."""

    def __init__(self, path: Path = _FALLBACK_CONFIG_PATH) -> None:
        self.path = path
        self._lock = threading.RLock()

    def get(self) -> Dict[str, Any]:
        with self._lock:
            if not self.path.is_file():
                return {}
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                return data if isinstance(data, dict) else {}
            except Exception:
                return {}

    def _write(self, data: Dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        raw = json.dumps(data, indent=2) + "\n"
        fd, tmp_name = tempfile.mkstemp(prefix=".cfg_", suffix=".tmp", dir=str(self.path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(raw)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, self.path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    def patch(self, update: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            merged = _deep_merge(self.get(), update)
            self._write(merged)
            return merged

    def reset(self) -> Dict[str, Any]:
        with self._lock:
            self._write({})
            return {}

    def apply_preset(self, name: str) -> Dict[str, Any]:
        raise RuntimeError(
            f"Preset '{name}' requires the live SystemConfigStore module or a running Gateway."
        )


def _get_config_store() -> Any:
    _ensure_repo_parent_on_path()
    candidates = (
        "MultiAgenticSenik.morph_harness.system_config",
        "morph_harness.system_config",
        "MultiAgenticSenik.morph_harness.system_config_store",
        "morph_harness.system_config_store",
    )
    for mod_name in candidates:
        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            continue
        store_cls = getattr(mod, "SystemConfigStore", None)
        if store_cls is not None:
            return store_cls()
    return _LocalJsonConfigStore()


def _http_json(
    method: str,
    url: str,
    payload: Optional[Dict[str, Any]] = None,
    timeout: float = 2.0,
) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace") or "{}"
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {"value": parsed}


def _parse_cli_value(raw: str) -> Any:
    low = raw.strip().lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in ("none", "null"):
        return None
    try:
        return json.loads(raw)
    except Exception:
        return raw


def _dot_key_to_patch(dot_key: str, value: Any) -> Dict[str, Any]:
    parts = [p.strip() for p in dot_key.split(".") if p.strip()]
    if not parts:
        raise ValueError("Config key must not be empty.")
    node: Dict[str, Any] = {parts[-1]: value}
    for part in reversed(parts[:-1]):
        node = {part: node}
    return node


DEFAULT_MODELS_CATALOG = {
    "core": [
        ("Lysandra999/Senik-Core-4B-GGUF", "senik-core-4b-v6-q4_k_m.gguf", "core/senik-core-4b-v6-q4_k_m.gguf"),
        ("Lysandra999/Senik-Core-4B-GGUF", "senik-core-4b-mmproj-q8_0.gguf", "core/senik-core-4b-mmproj-q8_0.gguf"),
    ],
    "architect": [
        ("Lysandra999/Senik-Architect-3B-GGUF", "senik-architect-3b-v2-q4_k_m.gguf", "architect/senik-architect-3b-v2-q4_k_m.gguf"),
    ],
    "embed": [
        ("Lysandra999/Senik-Embed-300M-GGUF", "embeddinggemma-2.gguf", "embed/embeddinggemma-2.gguf"),
    ],
}


def _default_models_dir() -> Path:
    env_dir = os.environ.get("SENIK_DATA_DIR")
    if env_dir:
        return Path(env_dir) / "models"
    legacy = Path(r"C:\SenikTempData")
    if legacy.exists():
        return legacy / "models"
    return Path.home() / ".senik" / "data" / "models"


def _download_senik_models(models_dir: Path, selection: str = "all", dry_run: bool = False) -> int:
    keys = ["core", "architect", "embed"] if selection == "all" else [k.strip() for k in selection.split(",") if k.strip()]
    targets = []
    for k in keys:
        if k not in DEFAULT_MODELS_CATALOG:
            print(f"Unknown model set '{k}'. Choose from: all, core, architect, embed", file=sys.stderr)
            return 2
        targets.extend(DEFAULT_MODELS_CATALOG[k])

    models_dir.mkdir(parents=True, exist_ok=True)
    for repo_id, filename, rel_dst in targets:
        dst = models_dir / rel_dst
        if dry_run:
            print(f"[dry-run] {repo_id}/{filename} -> {dst}")
            continue
        if dst.is_file() and dst.stat().st_size > 1_000_000:
            print(f"[skip] Already exists: {dst} ({dst.stat().st_size / (1024**2):.1f} MB)")
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        print(f"[download] {repo_id}/{filename} -> {dst}")
        try:
            from huggingface_hub import hf_hub_download  # type: ignore
            cached = hf_hub_download(repo_id=repo_id, filename=filename)
            shutil.copy2(cached, dst)
        except ImportError:
            url = f"https://huggingface.co/{repo_id}/resolve/main/{filename}"
            with urllib.request.urlopen(url, timeout=60) as resp, open(dst, "wb") as out:
                shutil.copyfileobj(resp, out, length=4 * 1024 * 1024)
        except Exception as exc:
            print(f"[error] Failed downloading {repo_id}/{filename}: {exc}", file=sys.stderr)
            return 1
        print(f"[ok] Saved {dst} ({dst.stat().st_size / (1024**2):.1f} MB)")
    return 0


def _cmd_init(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(prog="senik init", description="Opt-in hardware calibration for Senik")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--yes", action="store_true", help="Grant hardware diagnostic consent non-interactively")
    group.add_argument("--no", action="store_true", help="Decline hardware diagnostic consent")
    parser.add_argument("--profile-path", default=None, help="Optional override path for hardware_profile.json")
    parser.add_argument("--download-models", action="store_true", help="Download public Senik GGUF models from Hugging Face")
    parser.add_argument("--models-dir", default=None, help="Target directory for downloaded GGUF models")
    parser.add_argument("--models-set", default="all", help="Which models to fetch: all, core, architect, embed (comma-separated)")
    parser.add_argument("--models-dry-run", action="store_true", help="Print model download plan without fetching files")
    args = parser.parse_args(list(argv))

    if args.yes:
        consent = True
    elif args.no:
        consent = False
    else:
        try:
            answer = input(
                "Allow Senik to inspect local OS, CPU, RAM, GPU, disk, and installed runtimes "
                "to tailor settings? [y/N]: "
            )
            consent = answer.strip().lower() in ("y", "yes")
        except (EOFError, KeyboardInterrupt):
            consent = False

    profile_path = Path(args.profile_path) if args.profile_path else DEFAULT_PROFILE_PATH
    diag = run_system_diagnostic(consent=consent, profile_path=profile_path)
    if not diag.get("ok"):
        print(diag.get("message") or "Hardware diagnostic cancelled.")
        return 1

    hw = diag["hardware"]
    gpu = hw.get("gpu") or {}
    recs = diag["recommendations"]
    print(f"Detected tier: {diag['tier']}")
    print(
        f"Hardware: {hw.get('os')} {hw.get('arch')} | "
        f"CPU {hw.get('cpu_physical')}C/{hw.get('cpu_logical')}T | "
        f"RAM {hw.get('ram_total_gb')} GB ({hw.get('ram_free_gb')} GB free) | "
        f"GPU {gpu.get('name') or 'CPU-only'} ({gpu.get('vram_mb', 0)} MB) | "
        f"Disk {hw.get('disk_free_gb')} GB free"
    )
    print(
        f"Recommendations: model={recs['model_tier']} quant={recs['quantization']} "
        f"kv={recs['kv_cache']} ctx={recs['max_ctx']} concurrency={recs['concurrency']}"
    )
    print(f"Saved profile: {diag['profile_path']}")

    store = _get_config_store()
    applied = apply_tailored_profile(store, diag)
    if applied.get("ok"):
        print("Applied tailored configuration patch.")
    else:
        print(f"Note: profile saved, config patch skipped ({applied.get('message')}).")

    if args.download_models or args.models_dry_run:
        m_dir = Path(args.models_dir) if args.models_dir else _default_models_dir()
        return _download_senik_models(m_dir, selection=args.models_set, dry_run=args.models_dry_run)
    return 0


def _cmd_doctor(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(prog="senik doctor", description="Non-destructive Senik health check")
    parser.add_argument("--gateway", default=DEFAULT_GATEWAY_URL)
    args = parser.parse_args(list(argv))

    gateway = str(args.gateway).rstrip("/")
    try:
        status = _http_json("GET", f"{gateway}/watchdog/status", timeout=2.0)
        print(json.dumps(status, indent=2))
        return 0 if status.get("ok", True) else 1
    except Exception:
        profile = load_saved_profile()
        report = {
            "ok": False,
            "gateway": gateway,
            "gateway_reachable": False,
            "python": sys.executable,
            "runtimes": {name: bool(shutil.which(name)) for name in ("python", "git", "llama-server", "ollama")},
            "hardware_profile_calibrated": bool(profile.get("calibrated")),
            "hardware_tier": profile.get("tier"),
            "hint": "Start the gateway with `senik start` to enable live cluster probes.",
        }
        print(json.dumps(report, indent=2))
        return 1


def _cmd_start(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(prog="senik start", description="Start the Senik Unified Gateway")
    parser.add_argument("--host", default=DEFAULT_GATEWAY_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_GATEWAY_PORT)
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args(list(argv))

    _ensure_repo_parent_on_path()
    import uvicorn  # type: ignore[import-untyped]

    print(f"Senik Web UI: http://{args.host}:{args.port}/ui", flush=True)
    uvicorn.run(
        "MultiAgenticSenik.morph_harness.senik_gateway:app",
        host=args.host,
        port=int(args.port),
        reload=bool(args.reload),
    )
    return 0


def _cmd_do(argv: Sequence[str]) -> int:
    from . import cli_repl

    return int(cli_repl.main(list(argv)) or 0)


def _cmd_repl(argv: Sequence[str]) -> int:
    from . import cli_repl

    return int(cli_repl.main(["--repl", *argv]) or 0)


def _cmd_config(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(prog="senik config", description="Read or update Senik configuration")
    parser.add_argument("--gateway", default=DEFAULT_GATEWAY_URL)
    parser.add_argument("action", nargs="?", default="show", choices=("show", "set", "preset", "reset"))
    parser.add_argument("rest", nargs="*")
    args = parser.parse_args(list(argv))

    gateway = str(args.gateway).rstrip("/")
    action = args.action
    rest = list(args.rest)

    if action == "show":
        try:
            data = _http_json("GET", f"{gateway}/config", timeout=1.5)
        except Exception:
            data = _get_config_store().get()
        print(json.dumps(data, indent=2))
        return 0

    if action == "set":
        if len(rest) < 2:
            parser.error("config set requires <dot.key> <value>")
        dot_key = rest[0]
        value = _parse_cli_value(" ".join(rest[1:]))
        patch = _dot_key_to_patch(dot_key, value)
        try:
            data = _http_json("PATCH", f"{gateway}/config", patch, timeout=2.0)
        except Exception:
            data = _get_config_store().patch(patch)
        print(json.dumps(data, indent=2))
        return 0

    if action == "preset":
        if len(rest) != 1:
            parser.error("config preset requires <name>")
        preset_name = rest[0]
        try:
            data = _http_json("POST", f"{gateway}/config/preset", {"preset": preset_name}, timeout=2.0)
        except urllib.error.HTTPError as exc:
            print(f"Gateway rejected preset '{preset_name}': HTTP {exc.code}", file=sys.stderr)
            return 1
        except Exception:
            store = _get_config_store()
            if not hasattr(store, "apply_preset"):
                print(f"Preset '{preset_name}' is not supported by local config store.", file=sys.stderr)
                return 1
            try:
                data = store.apply_preset(preset_name)
            except Exception as exc:
                print(f"Preset error: {exc}", file=sys.stderr)
                return 1
        print(json.dumps(data, indent=2))
        return 0

    if action == "reset":
        try:
            data = _http_json("POST", f"{gateway}/config/reset", {}, timeout=2.0)
        except Exception:
            data = _get_config_store().reset()
        print(json.dumps(data, indent=2))
        return 0

    return 1


def main(argv: Optional[List[str]] = None) -> int:
    """Primary `senik` CLI dispatcher."""
    raw_args = list(sys.argv[1:] if argv is None else argv)
    if not raw_args:
        return _cmd_repl(["--workspace", str(Path.cwd())])
    if raw_args[0] in ("-h", "--help"):
        print(
            "usage: senik [command] [args]\n\n"
            "Running bare `senik` launches the interactive REPL in the current directory.\n\n"
            "commands:\n"
            "  init [--yes|--no] [--download-models]  Opt-in hardware calibration & model fetch\n"
            "  doctor [--gateway URL]       Non-destructive health check\n"
            "  start [--port 18080]         Launch the Senik Unified Gateway\n"
            "  do <prompt...> [--auto-start]  Run an autonomous task via Gateway (supports stdin piping)\n"
            "  repl [--auto-start]          Interactive autonomous task REPL\n"
            "  config [show|set|preset|reset]  Read or update Senik configuration"
        )
        return 0

    cmd, rest = raw_args[0], raw_args[1:]
    if cmd == "init":
        return _cmd_init(rest)
    if cmd == "doctor":
        return _cmd_doctor(rest)
    if cmd == "start":
        return _cmd_start(rest)
    if cmd == "do":
        return _cmd_do(rest)
    if cmd == "repl":
        return _cmd_repl(rest)
    if cmd == "config":
        return _cmd_config(rest)

    print(f"Unknown command: {cmd}. Run `senik --help` for usage.", file=sys.stderr)
    return 2


def gateway_main(argv: Optional[List[str]] = None) -> int:
    """Console entrypoint for `senik-gateway`."""
    return _cmd_start(list(sys.argv[1:] if argv is None else argv))


def init_main(argv: Optional[List[str]] = None) -> int:
    """Console entrypoint for `senik-init`."""
    return _cmd_init(list(sys.argv[1:] if argv is None else argv))


def do_main(argv: Optional[List[str]] = None) -> int:
    """Console entrypoint for `senik-do`."""
    return _cmd_do(list(sys.argv[1:] if argv is None else argv))


if __name__ == "__main__":
    raise SystemExit(main())
