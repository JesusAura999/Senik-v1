"""Rich cyber-cyan CLI & REPL for Senik's async SSE autonomous engine."""
from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

try:
    from prompt_toolkit import PromptSession
    from prompt_toolkit.completion import Completer, Completion
    from prompt_toolkit.history import FileHistory
    from prompt_toolkit.key_binding import KeyBindings

    _HAS_PROMPT_TOOLKIT = True
except ImportError:  # pragma: no cover - graceful fallback when prompt_toolkit is absent
    _HAS_PROMPT_TOOLKIT = False
    PromptSession = None  # type: ignore[assignment,misc]
    Completer = object  # type: ignore[assignment,misc]
    Completion = None  # type: ignore[assignment,misc]
    FileHistory = None  # type: ignore[assignment,misc]
    KeyBindings = None  # type: ignore[assignment,misc]

try:
    from rich import box
    from rich.console import Console, Group
    from rich.markdown import Markdown
    from rich.panel import Panel
    from rich.syntax import Syntax
    from rich.table import Table
    from rich.text import Text
    from rich.tree import Tree

    _HAS_RICH = True
except ImportError:  # pragma: no cover - graceful fallback when rich is absent
    _HAS_RICH = False

DEFAULT_GATEWAY = "http://127.0.0.1:18080"
TERMINAL_STATUSES = {"completed", "failed", "cancelled"}
APP_TITLE = "SENIK // AUTONOMOUS OS v1.0"
_STDIN_PIPE_LIMIT_BYTES = 32 * 1024
_SHELL_DISPLAY_LIMIT = 8000
_SHELL_ATTACH_LIMIT = 16000
_IGNORE_DIRS = {
    ".git",
    "venv",
    ".venv",
    "__pycache__",
    "node_modules",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
}
_VALID_MODES: Tuple[str, ...] = ("casual", "standard", "deep", "code", "research", "maximum")
_PRESET_NAMES: Tuple[str, ...] = (
    "sovereign_local_ide",
    "companion_vision",
    "max_safety_lockdown",
    "full_autonomous",
)
_TOGGLE_KEYS: Tuple[str, ...] = (
    "engine.sovereign_local",
    "engine.web_search_enabled",
    "engine.escalate_on_stall",
    "engine.max_steps",
    "vision.enabled",
    "vision.privacy_shutter",
    "voice_face.tts_enabled",
    "voice_face.face_bridge_enabled",
    "agency.enabled",
)
_SLASH_COMMANDS: Tuple[str, ...] = (
    "/help",
    "/mode",
    "/cd",
    "/tree",
    "/view",
    "/diff",
    "/revert",
    "/sessions",
    "/new",
    "/use",
    "/files",
    "/plan",
    "/config",
    "/preset",
    "/toggle",
    "/vision",
    "/voice",
    "/face",
    "/local",
    "/escalate",
    "/edge",
    "/watchdog",
    "/agency",
    "/diagnose",
    "/status",
    "/attach",
    "/clear",
    "/exit",
)
_VISION_SUBCMDS: Tuple[str, ...] = ("on", "off", "shutter", "unshutter", "status")

# Cyber-cyan / deep-blue palette
C_CYAN = "#00e5ff"
C_BLUE = "#38bdf8"
C_BORDER = "#0ea5e9"
C_DEEP = "#1e3a5f"
C_OK = "#34d399"
C_WARN = "#fbbf24"
C_ERR = "#f87171"
C_MUTED = "#94a3b8"
C_VIOLET = "#818cf8"

# Known tool badge colors for crisp visual scanning
_TOOL_STYLES: Dict[str, str] = {
    "web_search": "bold #38bdf8",
    "fetch_url": "bold #38bdf8",
    "get_system_config": "bold #818cf8",
    "run_device_diagnostic": "bold #a78bfa",
    "read_file": "bold #00e5ff",
    "edit_file": "bold #fbbf24",
    "write_file": "bold #fbbf24",
    "run_command": "bold #34d399",
    "list_dir": "bold #00e5ff",
    "search_files": "bold #00e5ff",
}

_HELP_ENTRIES: List[Tuple[str, str, str]] = [
    ("Core", "/status", "Cluster health, inner state & LoRA blend table"),
    ("Core", "/mode <name>", "Switch mode: casual|standard|deep|code|research|maximum"),
    ("Core", "/attach", "Attach last !<cmd> output to the next prompt (@last_cmd)"),
    ("Core", "!<command>", "Run a local shell command inside the active workspace"),
    ("Core", "/clear", "Clear local in-memory turn history"),
    ("Core", "/help, /?", "Show this command reference"),
    ("Core", "/exit, quit", "Exit the Senik REPL"),
    ("Workspace", "/cd <path>", "Switch active workspace directory"),
    ("Workspace", "/tree [depth]", "Show local workspace file tree (ignores venv/.git)"),
    ("Workspace", "/view <path> [a:b]", "Syntax-highlighted file viewer with line numbers"),
    ("Workspace", "/diff", "Show last turn unified diff or live git diff"),
    ("Workspace", "/files", "Browse workspace file tree via gateway"),
    ("Workspace", "/plan", "Show latest active Task Plan checklist (if any)"),
    ("Sessions", "/sessions", "List recorded gateway sessions"),
    ("Sessions", "/new [title]", "Create and attach a new persistent session"),
    ("Sessions", "/use <id>", "Switch active session & workspace"),
    ("Sessions", "/revert", "Revert last transactional run in active session"),
    ("Control", "/config [section]", "Show active Senik system configuration table"),
    ("Control", "/preset <name>", "Apply a named configuration preset"),
    ("Control", "/toggle <sec.key> on|off", "Toggle a boolean configuration key"),
    ("Control", "/vision <action>", "on|off|shutter|unshutter|status"),
    ("Control", "/voice on|off", "Toggle TTS playback"),
    ("Control", "/face on|off", "Toggle face bridge"),
    ("Control", "/local [on|off]", "View or toggle sovereign local-only mode"),
    ("Control", "/escalate [on|off]", "View or toggle stall escalation"),
    ("Telemetry", "/watchdog", "Show watchdog health & distillation queue"),
    ("Telemetry", "/edge", "Show GPU, RAM, KNOX & Jetson telemetry"),
    ("Telemetry", "/agency [tick|watch <dir>]", "Status, sweep, or watch workspace"),
    ("Telemetry", "/diagnose [--apply|--yes]", "Consent-gated hardware diagnostic & tailor"),
]


def _color_enabled() -> bool:
    return not bool(os.environ.get("NO_COLOR"))


def _supports_utf8(stream: Any = None) -> bool:
    target = stream or sys.stdout
    enc = (getattr(target, "encoding", None) or "").lower().replace("-", "")
    return enc in ("utf8", "utf16", "utf32")


_ASCII_FALLBACKS = str.maketrans(
    {
        "\u2713": "[OK]",
        "\u2714": "[OK]",
        "\u2717": "[X]",
        "\u2718": "[X]",
        "\u27f3": "[~]",
        "\u25cb": "[ ]",
        "\u2192": "->",
        "\u2190": "<-",
        "\u2014": "--",
        "\u2013": "-",
        "\u2026": "...",
        "\u276f": ">",
    }
)


def _safe_text(text: str, stream: Any = None) -> str:
    """Replace characters unencodable by the target stream encoding (e.g. cp1252)."""
    target = stream or sys.stdout
    enc = getattr(target, "encoding", None)
    if not enc:
        return text
    if enc.lower().replace("-", "") in ("utf8", "utf16", "utf32"):
        return text
    try:
        text.encode(enc)
        return text
    except (UnicodeEncodeError, LookupError):
        mapped = text.translate(_ASCII_FALLBACKS)
        try:
            return mapped.encode(enc, errors="replace").decode(enc, errors="replace")
        except LookupError:
            return mapped.encode("ascii", errors="replace").decode("ascii", errors="replace")


def _is_tty(stream: Any = None) -> bool:
    target = stream or sys.stdout
    try:
        return bool(target.isatty())
    except Exception:
        return False


def _prompt_arrow() -> str:
    return "\u276f" if _supports_utf8(sys.stdout) else ">"


def _ansi(text: str, code: str) -> str:
    if not _color_enabled():
        return text
    return f"\033[{code}m{text}\033[0m"


def _make_console(*, stderr: bool = False) -> Any:
    if not _HAS_RICH:
        return None
    stream = sys.stderr if stderr else sys.stdout
    return Console(
        file=stream,
        no_color=not _color_enabled(),
        legacy_windows=None,
        soft_wrap=False,
    )


def _table_box() -> Any:
    if not _HAS_RICH:
        return None
    return box.ROUNDED if _supports_utf8(sys.stdout) else box.ASCII


def _panel_box() -> Any:
    if not _HAS_RICH:
        return None
    return box.ROUNDED if _supports_utf8(sys.stdout) else box.ASCII


def _spinner_name() -> str:
    return "dots" if _supports_utf8(sys.stdout) else "line"


def _http_json(
    method: str,
    url: str,
    payload: Optional[Dict[str, Any]] = None,
    timeout: Optional[float] = 120.0,
) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method=method,
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace") or "{}")


def _short_ws(workspace: Optional[str], max_len: int = 34) -> str:
    raw = (workspace or "").strip()
    if not raw:
        return "default"
    norm = raw.rstrip("\\/")
    if len(norm) <= max_len:
        return norm
    base = os.path.basename(norm)
    if base and len(base) + 4 <= max_len:
        return f".../{base}"
    return "..." + norm[-(max_len - 3) :]


def _short_model(path_str: Any) -> str:
    raw = str(path_str or "").strip()
    if not raw:
        return "-"
    return os.path.basename(raw.rstrip("\\/")) or raw


def _fmt_ts(ts: Any) -> str:
    if ts is None or ts == "":
        return "-"
    if isinstance(ts, (int, float)):
        try:
            return datetime.datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")
        except Exception:
            return str(ts)
    return str(ts)


def _status_pill(label: str, ok: Optional[bool], *, true_txt: str = "OK", false_txt: str = "OFF") -> Any:
    if _HAS_RICH:
        t = Text()
        t.append(f" {label} ", style=f"bold {C_MUTED}")
        if ok is True:
            t.append(f"[{true_txt}]", style=f"bold {C_OK}")
        elif ok is False:
            t.append(f"[{false_txt}]", style=f"bold {C_ERR}")
        else:
            t.append("[?]", style=f"bold {C_WARN}")
        return t
    state = true_txt if ok is True else (false_txt if ok is False else "?")
    code = "32" if ok is True else ("31" if ok is False else "33")
    return f"{label}:{_ansi(state, code)}"


def _value_pill(label: str, value: str, color: str = C_CYAN) -> Any:
    if _HAS_RICH:
        t = Text()
        t.append(f" {label} ", style=f"bold {C_MUTED}")
        t.append(f"[{value}]", style=f"bold {color}")
        return t
    return f"{label}:{_ansi(value, '36')}"


def _print_error(prefix: str, exc: Any) -> None:
    msg = f"[{prefix}] {type(exc).__name__}: {exc}" if isinstance(exc, BaseException) else f"[{prefix}] {exc}"
    msg = _safe_text(msg, sys.stderr)
    console = _make_console(stderr=True)
    if console is not None:
        console.print(msg, style=f"bold {C_ERR}", markup=False)
    else:
        print(_ansi(msg, "31"), file=sys.stderr, flush=True)


def _print_info(msg: str, style: str = C_CYAN, ansi_code: str = "36") -> None:
    safe_msg = _safe_text(msg, sys.stdout)
    console = _make_console()
    if console is not None:
        console.print(safe_msg, style=style, markup=False)
    else:
        print(_ansi(safe_msg, ansi_code), flush=True)


def _format_step_text(step: Dict[str, Any], default_backend: str = "") -> str:
    num = step.get("step", "?")
    backend = str(step.get("backend") or default_backend or "auto")
    tool = str(step.get("tool") or "unknown")
    detail = f" ({step['detail']})" if step.get("detail") else ""
    ok = bool(step.get("ok"))
    tag = _ansi("ok", "32") if ok else _ansi("err", "31")
    head = _ansi(f"[step {num} | {backend}]", "36")
    return _safe_text(f"{head} {tool}{detail} -> {tag}", sys.stdout)


def _print_step(
    step: Dict[str, Any],
    seen_keys: set[Tuple[Any, Any, Any]],
    default_backend: str = "",
    *,
    console: Any = None,
) -> Optional[int]:
    key = (step.get("step"), step.get("tool"), step.get("detail"))
    if key in seen_keys:
        return None
    seen_keys.add(key)
    num = step.get("step")
    step_num: Optional[int] = int(num) if isinstance(num, int) or (isinstance(num, str) and num.isdigit()) else None

    if _HAS_RICH:
        target = console or _make_console()
        target_stream = getattr(target, "file", None) or sys.stdout
        backend = _safe_text(str(step.get("backend") or default_backend or "auto"), target_stream)
        tool = _safe_text(str(step.get("tool") or "unknown"), target_stream)
        detail = _safe_text(str(step.get("detail") or "").strip(), target_stream)
        ok = bool(step.get("ok"))
        tool_style = _TOOL_STYLES.get(tool, f"bold {C_BLUE}")

        line = Text()
        line.append(f"[step {num if num is not None else '?'} | {backend}] ", style=f"dim {C_CYAN}")
        line.append(f" {tool} ", style=f"{tool_style} on #0f172a")
        if detail:
            if len(detail) > 120:
                detail = detail[:117] + "..."
            line.append(f" {detail}", style=C_MUTED)
        line.append("  ")
        line.append("OK" if ok else "ERR", style=f"bold {C_OK}" if ok else f"bold {C_ERR}")
        try:
            target.print(line)
        except UnicodeEncodeError:
            plain = _safe_text(line.plain, target_stream)
            target.print(_safe_text(plain, sys.stdout), markup=False)
    else:
        print(_format_step_text(step, default_backend=default_backend), flush=True)
    return step_num


def _format_diff_ansi(diff_preview: str) -> str:
    lines: List[str] = []
    for line in diff_preview.splitlines():
        if line.startswith("+++") or line.startswith("---"):
            lines.append(_ansi(line, "1"))
        elif line.startswith("@@"):
            lines.append(_ansi(line, "36"))
        elif line.startswith("+"):
            lines.append(_ansi(line, "32"))
        elif line.startswith("-"):
            lines.append(_ansi(line, "31"))
        else:
            lines.append(line)
    return "\n".join(lines)


def _print_diff_panel(diff_preview: str, console: Any = None) -> None:
    if _HAS_RICH:
        target = console or _make_console()
        target_stream = getattr(target, "file", None) or sys.stdout
        safe_diff = _safe_text(diff_preview, target_stream)
        syn = Syntax(safe_diff, "diff", theme="monokai", word_wrap=True)
        target.print(
            Panel(
                syn,
                title=f"[bold {C_CYAN}]Diff Preview[/]",
                border_style=C_DEEP,
                box=_panel_box(),
                padding=(0, 1),
            )
        )
    else:
        print(_ansi("[diff_preview]", "1"))
        print(_format_diff_ansi(_safe_text(diff_preview, sys.stdout)))


def _cancel_run(gateway: str, run_id: str) -> None:
    _print_info(f"\n[cancel] Cancelling run {run_id}...", style=C_WARN, ansi_code="33")
    try:
        resp = _http_json("POST", f"{gateway}/run/{run_id}/cancel", {}, timeout=10.0)
        tx_state = str(resp.get("tx_state") or "").strip()
        rolled_back = resp.get("rolled_back")
        status = str(resp.get("status") or "cancelled")
        msg = f"[cancelled] run_id={run_id} status={status}"
        if tx_state:
            msg += f" tx={tx_state}"
        if rolled_back or tx_state.upper() == "ROLLED_BACK" or "rollback" in str(resp.get("message") or "").lower():
            msg += " (AgentTransaction rolled back)"
        _print_info(msg, style=C_WARN, ansi_code="33")
    except Exception as exc:
        _print_error("cancel warn", exc)


def _format_plan_ansi(plan: List[Dict[str, Any]]) -> str:
    lines: List[str] = [_ansi("[plan] Task Plan Checklist", "1")]
    for item in plan:
        if not isinstance(item, dict):
            continue
        status = str(item.get("status") or "pending").lower()
        title = str(item.get("title") or item.get("id") or "step")
        if status == "done":
            mark = _ansi("[x]", "32")
        elif status == "in_progress":
            mark = _ansi("[~]", "36")
        elif status == "failed":
            mark = _ansi("[!]", "31")
        else:
            mark = _ansi("[ ]", "2")
        lines.append(f"  {mark} {title}")
    return "\n".join(lines)


def _print_plan_panel(plan: List[Dict[str, Any]], console: Any = None) -> None:
    clean = [item for item in plan if isinstance(item, dict)]
    if not clean:
        return
    if _HAS_RICH:
        target = console or _make_console()
        target_stream = getattr(target, "file", None) or sys.stdout
        utf8 = _supports_utf8(target_stream)
        body = Text()
        for idx, item in enumerate(clean):
            if idx:
                body.append("\n")
            status = str(item.get("status") or "pending").lower()
            title = _safe_text(str(item.get("title") or item.get("id") or "step"), target_stream)
            if status == "done":
                mark, style, txt_style = ("\u2713", f"bold {C_OK}", "dim") if utf8 else ("[x]", f"bold {C_OK}", "dim")
            elif status == "in_progress":
                mark, style, txt_style = ("\u27f3", f"bold {C_CYAN}", "bold") if utf8 else ("[~]", f"bold {C_CYAN}", "bold")
            elif status == "failed":
                mark, style, txt_style = ("\u2717", f"bold {C_ERR}", C_ERR) if utf8 else ("[!]", f"bold {C_ERR}", C_ERR)
            else:
                mark, style, txt_style = ("\u25cb", C_MUTED, "") if utf8 else ("[ ]", C_MUTED, "")
            body.append(f" {mark} ", style=style)
            body.append(title, style=txt_style)
        target.print(
            Panel(
                body,
                title=f"[bold {C_BLUE}]Task Plan[/]",
                border_style=C_BORDER,
                box=_panel_box(),
                padding=(0, 1),
            )
        )
    else:
        print(_format_plan_ansi(clean), flush=True)


def _plan_signature(plan: List[Dict[str, Any]]) -> Tuple[Tuple[str, str, str], ...]:
    sig: List[Tuple[str, str, str]] = []
    for item in plan:
        if not isinstance(item, dict):
            continue
        sig.append((str(item.get("id") or ""), str(item.get("title") or ""), str(item.get("status") or "pending")))
    return tuple(sig)


def _record_and_print_plan(
    plan: Any,
    last_sig: List[Tuple[Tuple[str, str, str], ...]],
    last_plan: Optional[List[Dict[str, Any]]] = None,
    *,
    console: Any = None,
    tier: str = "",
) -> None:
    if tier and tier != "tier2_agentic":
        return
    if not isinstance(plan, list) or not plan:
        return
    clean = [item for item in plan if isinstance(item, dict)]
    if not clean:
        return
    if last_plan is not None:
        last_plan[:] = clean
    sig = _plan_signature(clean)
    if sig == last_sig[0]:
        return
    last_sig[0] = sig
    _print_plan_panel(clean, console=console)


def _unwrap_result(payload: Dict[str, Any]) -> Dict[str, Any]:
    if isinstance(payload.get("result"), dict):
        merged = dict(payload["result"])
        for k in (
            "status",
            "tier",
            "active_backend",
            "tx_state",
            "approval_id",
            "needs_approval",
            "escalated_to",
            "plan",
            "referenced_files",
            "blocked_mentions",
        ):
            if k in payload and k not in merged:
                merged[k] = payload[k]
        return merged
    return payload


def _format_status_label(tier: str, backend: str, step_num: int) -> str:
    t = tier or "auto"
    b = backend or "auto"
    if _HAS_RICH:
        return f"[bold {C_CYAN}][{t} | {b} | step {step_num}][/] [dim {C_MUTED}]working...[/]"
    return f"[{t} | {b} | step {step_num}] working..."


def _poll_until_done(
    gateway: str,
    run_id: str,
    seen_keys: set[Tuple[Any, Any, Any]],
    last_backend: str = "",
    last_plan_sig: Optional[List[Tuple[Tuple[str, str, str], ...]]] = None,
    last_plan: Optional[List[Dict[str, Any]]] = None,
    *,
    console: Any = None,
    status_obj: Any = None,
    tier_hint: str = "",
    step_counter: Optional[List[int]] = None,
) -> Dict[str, Any]:
    if last_plan_sig is None:
        last_plan_sig = [()]
    if step_counter is None:
        step_counter = [0]
    current_tier = tier_hint
    while True:
        try:
            snap = _http_json("GET", f"{gateway}/run/{run_id}/status", timeout=15.0)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                time.sleep(0.5)
                continue
            raise
        if snap.get("tier"):
            current_tier = str(snap["tier"])
        backend = str(snap.get("active_backend") or last_backend or "")
        if backend:
            last_backend = backend
        if snap.get("plan"):
            _record_and_print_plan(snap.get("plan"), last_plan_sig, last_plan, console=console, tier=current_tier)
        for step in snap.get("steps") or []:
            if isinstance(step, dict):
                snum = _print_step(step, seen_keys, default_backend=last_backend, console=console)
                if snum is not None:
                    step_counter[0] = max(step_counter[0], snum)
        if status_obj is not None:
            status_obj.update(_format_status_label(current_tier, last_backend, step_counter[0]))
        status = str(snap.get("status") or "").lower()
        if snap.get("needs_approval") and snap.get("approval_id"):
            return _unwrap_result(snap)
        if status in TERMINAL_STATUSES:
            return _unwrap_result(snap)
        time.sleep(0.5)


def _stream_sse(
    gateway: str,
    run_id: str,
    seen_keys: set[Tuple[Any, Any, Any]],
    last_plan_sig: Optional[List[Tuple[Tuple[str, str, str], ...]]] = None,
    last_plan: Optional[List[Dict[str, Any]]] = None,
    *,
    console: Any = None,
    status_obj: Any = None,
    tier_hint: str = "",
    step_counter: Optional[List[int]] = None,
) -> Tuple[Optional[Dict[str, Any]], str]:
    if last_plan_sig is None:
        last_plan_sig = [()]
    if step_counter is None:
        step_counter = [0]
    url = f"{gateway}/run/{run_id}/stream"
    req = urllib.request.Request(url, headers={"Accept": "text/event-stream"}, method="GET")
    last_backend = ""
    last_status = ""
    current_tier = tier_hint
    event_name = "message"
    data_lines: List[str] = []

    def _dispatch(ev: str, raw_data: str) -> Optional[Dict[str, Any]]:
        nonlocal last_backend, last_status, current_tier
        if not raw_data:
            return None
        try:
            payload = json.loads(raw_data)
        except json.JSONDecodeError:
            return None
        if not isinstance(payload, dict):
            return None
        if payload.get("tier"):
            current_tier = str(payload["tier"])
        if payload.get("active_backend"):
            last_backend = str(payload["active_backend"])
        if payload.get("status"):
            last_status = str(payload["status"]).lower()
        if status_obj is not None:
            status_obj.update(_format_status_label(current_tier, last_backend, step_counter[0]))

        if ev == "plan":
            _record_and_print_plan(payload.get("plan"), last_plan_sig, last_plan, console=console, tier=current_tier)
            return None
        if ev == "status":
            if payload.get("plan"):
                _record_and_print_plan(payload.get("plan"), last_plan_sig, last_plan, console=console, tier=current_tier)
            for s in payload.get("steps") or []:
                if isinstance(s, dict):
                    snum = _print_step(s, seen_keys, default_backend=last_backend, console=console)
                    if snum is not None:
                        step_counter[0] = max(step_counter[0], snum)
            if status_obj is not None:
                status_obj.update(_format_status_label(current_tier, last_backend, step_counter[0]))
            if payload.get("status") in TERMINAL_STATUSES and isinstance(payload.get("result"), dict):
                return _unwrap_result(payload)
            return None
        if ev == "step":
            step_obj = payload.get("step") if isinstance(payload.get("step"), dict) else payload
            snum = _print_step(step_obj, seen_keys, default_backend=last_backend, console=console)
            if snum is not None:
                step_counter[0] = max(step_counter[0], snum)
            if status_obj is not None:
                status_obj.update(_format_status_label(current_tier, last_backend, step_counter[0]))
            return None
        if ev == "approval":
            res = _unwrap_result(payload)
            res.setdefault("needs_approval", True)
            return res
        if ev == "done":
            return _unwrap_result(payload)
        return None

    with urllib.request.urlopen(req, timeout=None) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
            if not line:
                if data_lines:
                    result = _dispatch(event_name, "\n".join(data_lines))
                    event_name = "message"
                    data_lines = []
                    if result is not None:
                        return result, last_backend
                continue
            if line.startswith(":"):
                continue
            if line.startswith("event:"):
                event_name = line[6:].strip() or "message"
            elif line.startswith("data:"):
                data_lines.append(line[5:].lstrip())
        if data_lines:
            result = _dispatch(event_name, "\n".join(data_lines))
            if result is not None:
                return result, last_backend
    if last_status in TERMINAL_STATUSES:
        return None, last_backend
    return None, last_backend


def _gateway_reachable(gateway: str, timeout: float = 1.5) -> bool:
    try:
        _http_json("GET", f"{gateway}/health", timeout=timeout)
        return True
    except urllib.error.HTTPError as exc:
        return exc.code < 500
    except Exception:
        return False


def _spawn_gateway_and_wait(gateway: str, wait_sec: float = 20.0) -> bool:
    parsed = urllib.parse.urlparse(gateway)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 18080
    repo_root = Path(__file__).resolve().parents[1]
    parent_dir = repo_root.parent
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "MultiAgenticSenik.morph_harness.senik_gateway:app",
        "--host",
        host,
        "--port",
        str(port),
    ]
    _print_info(f"[auto-start] Starting Gateway at {gateway}...", style=C_CYAN, ansi_code="36")
    try:
        kwargs: Dict[str, Any] = {
            "cwd": str(parent_dir),
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
            "stdin": subprocess.DEVNULL,
        }
        if os.name == "nt":
            kwargs["creationflags"] = creationflags
        else:
            kwargs["start_new_session"] = True
        subprocess.Popen(cmd, **kwargs)
    except Exception as exc:
        _print_error("auto-start error", exc)
        return False

    deadline = time.monotonic() + wait_sec
    while time.monotonic() < deadline:
        if _gateway_reachable(gateway, timeout=1.0):
            _print_info(f"[auto-start] Gateway online at {gateway}.", style=C_OK, ansi_code="32")
            return True
        time.sleep(0.4)
    _print_error("auto-start", f"Gateway did not respond at {gateway}/health within {int(wait_sec)}s.")
    return False


def _ensure_gateway_ready(gateway: str, auto_start: bool) -> bool:
    if _gateway_reachable(gateway):
        return True
    if not auto_start:
        dash = "\u2014" if _supports_utf8(sys.stdout) else "--"
        _print_info(
            f"Gateway offline {dash} run 'senik start' or pass --auto-start",
            style=C_WARN,
            ansi_code="33",
        )
        return False
    return _spawn_gateway_and_wait(gateway, wait_sec=20.0)


def _collect_workspace_files(workspace: Optional[str], cap: int = 400) -> List[str]:
    root = Path(workspace) if workspace else Path.cwd()
    if not root.is_dir():
        return []
    out: List[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in _IGNORE_DIRS)
        rel_dir = Path(dirpath).relative_to(root)
        for fname in sorted(filenames):
            rel = (rel_dir / fname).as_posix() if str(rel_dir) != "." else fname
            out.append(rel)
            if len(out) >= cap:
                return out
    return out


def _strip_bom(text: str) -> str:
    """Strip UTF-8 BOM and cp1252-decoded UTF-8 BOM prefixes from piped input."""
    cleaned = text.lstrip("\ufeff")
    if cleaned.startswith("\u00ef\u00bb\u00bf"):
        cleaned = cleaned[3:]
    return cleaned


def get_repl_completions(text: str, workspace: Optional[str] = None) -> List[str]:
    """Return Tab-completion candidates for the current REPL input buffer."""
    raw = _strip_bom(text)
    stripped = raw.lstrip()
    low = stripped.lower()

    if low.startswith("/preset "):
        prefix = stripped[len("/preset ") :].lstrip().lower()
        return [p for p in _PRESET_NAMES if p.startswith(prefix)]
    if low.startswith("/toggle "):
        after = stripped[len("/toggle ") :].lstrip()
        if " " not in after:
            prefix = after.lower()
            return [k for k in _TOGGLE_KEYS if k.startswith(prefix)]
        return []
    if low.startswith("/mode "):
        prefix = stripped[len("/mode ") :].lstrip().lower()
        return [m for m in _VALID_MODES if m.startswith(prefix)]
    if low.startswith("/vision "):
        prefix = stripped[len("/vision ") :].lstrip().lower()
        return [v for v in _VISION_SUBCMDS if v.startswith(prefix)]
    for bool_cmd in ("/voice ", "/face ", "/local ", "/escalate "):
        if low.startswith(bool_cmd):
            prefix = stripped[len(bool_cmd) :].lstrip().lower()
            return [v for v in ("on", "off") if v.startswith(prefix)]

    # Live @file and @last_cmd completions at the end of input
    at_match = re.search(r"(?:^|\s)(@[^\s]*)$", raw)
    if at_match:
        token = at_match.group(1)
        prefix = token[1:].lower()
        candidates = ["@last_cmd"] + [f"@{rel}" for rel in _collect_workspace_files(workspace, cap=400)]
        return [c for c in candidates if c[1:].lower().startswith(prefix)]

    # Leading / command completion
    if stripped.startswith("/") and " " not in stripped:
        return [cmd for cmd in _SLASH_COMMANDS if cmd.startswith(low)]
    return []


if _HAS_PROMPT_TOOLKIT:

    class _SenikCompleter(Completer):  # type: ignore[misc]
        def __init__(self, get_workspace: Callable[[], Optional[str]]) -> None:
            self._get_workspace = get_workspace

        def get_completions(self, document: Any, complete_event: Any) -> Any:
            before = document.text_before_cursor
            matches = get_repl_completions(before, workspace=self._get_workspace())
            if not matches:
                return
            if before.lstrip().startswith("/") and " " in before.lstrip() and not re.search(r"@[^\s]*$", before):
                word = before.rsplit(" ", 1)[-1]
                start_pos = -len(word)
            elif re.search(r"(?:^|\s)(@[^\s]*)$", before):
                m = re.search(r"(?:^|\s)(@[^\s]*)$", before)
                start_pos = -len(m.group(1)) if m else 0
            else:
                word = before.lstrip()
                start_pos = -len(word)
            for item in matches:
                yield Completion(item, start_position=start_pos)


def _make_prompt_session(get_workspace: Callable[[], Optional[str]]) -> Any:
    if not (_HAS_PROMPT_TOOLKIT and _is_tty(sys.stdin)):
        return None
    hist_obj = None
    try:
        hist_path = Path.home() / ".senik" / "repl_history"
        hist_path.parent.mkdir(parents=True, exist_ok=True)
        hist_obj = FileHistory(str(hist_path))
    except Exception:
        hist_obj = None

    kb = KeyBindings()

    @kb.add("escape", "enter")
    def _newline(event: Any) -> None:
        event.current_buffer.insert_text("\n")

    try:
        return PromptSession(
            history=hist_obj,
            completer=_SenikCompleter(get_workspace),
            complete_while_typing=False,
            key_bindings=kb,
        )
    except Exception:
        return None


def _read_repl_line(tag: str, session: Any) -> str:
    def _ask(prompt_txt: str) -> str:
        if session is not None:
            return str(session.prompt(prompt_txt))
        return input(prompt_txt)

    line = _strip_bom(_ask(tag))
    parts: List[str] = []
    while True:
        rstripped = line.rstrip()
        if rstripped.endswith("\\") and not rstripped.endswith("\\\\"):
            parts.append(rstripped[:-1])
            line = _strip_bom(_ask("... "))
            continue
        parts.append(line)
        break
    return "\n".join(parts).strip()


def _resolve_safe_workspace_path(workspace: Optional[str], raw_rel: str) -> Tuple[Optional[Path], Optional[str]]:
    ws_root = Path(workspace or Path.cwd()).resolve()
    raw = raw_rel.strip().strip('"').strip("'")
    if not raw:
        return None, "Path is required."
    candidate = (ws_root / raw).resolve() if not Path(raw).is_absolute() else Path(raw).resolve()
    try:
        candidate.relative_to(ws_root)
    except ValueError:
        return None, f"Path escapes active workspace ({ws_root})."
    return candidate, None


def _print_local_tree(workspace: Optional[str], depth: int = 3) -> None:
    root = Path(workspace or Path.cwd()).resolve()
    if not root.is_dir():
        _print_error("tree error", f"Directory not found: {root}")
        return
    max_depth = max(1, min(int(depth), 6))
    budget = [200]
    utf8 = _supports_utf8(sys.stdout)

    def _walk_rich(cur: Path, parent: Any, level: int) -> None:
        if level > max_depth or budget[0] <= 0:
            return
        try:
            children = sorted(cur.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        except OSError:
            return
        for child in children:
            if child.is_dir() and child.name in _IGNORE_DIRS:
                continue
            if budget[0] <= 0:
                parent.add(Text("... (truncated)", style=f"dim {C_MUTED}"))
                return
            budget[0] -= 1
            if child.is_dir():
                branch = parent.add(Text(f"{child.name}/", style=f"bold {C_CYAN}"))
                _walk_rich(child, branch, level + 1)
            else:
                parent.add(Text(child.name, style="white"))

    def _walk_ascii(cur: Path, prefix: str, level: int) -> None:
        if level > max_depth or budget[0] <= 0:
            return
        try:
            children = [
                c
                for c in sorted(cur.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
                if not (c.is_dir() and c.name in _IGNORE_DIRS)
            ]
        except OSError:
            return
        for idx, child in enumerate(children):
            if budget[0] <= 0:
                print(prefix + "... (truncated)")
                return
            budget[0] -= 1
            is_last = idx == len(children) - 1
            branch_txt = "`-- " if is_last else "|-- "
            next_prefix = prefix + ("    " if is_last else "|   ")
            label = f"{child.name}/" if child.is_dir() else child.name
            print(prefix + branch_txt + label)
            if child.is_dir():
                _walk_ascii(child, next_prefix, level + 1)

    if _HAS_RICH and utf8:
        console = _make_console()
        tree = Tree(Text(str(root), style=f"bold {C_CYAN}"), guide_style=C_DEEP)
        _walk_rich(root, tree, 1)
        console.print(Panel(tree, title=f"[bold {C_BLUE}]Workspace Tree (depth={max_depth})[/]", border_style=C_DEEP, box=_panel_box()))
    else:
        print(f"[tree] {root} (depth={max_depth})")
        _walk_ascii(root, "", 1)


def _print_view_file(workspace: Optional[str], args_str: str) -> None:
    parts = args_str.strip().split(None, 1)
    if not parts:
        _print_info("Usage: /view <path> [start:end]", style=C_WARN, ansi_code="33")
        return
    target_path, err = _resolve_safe_workspace_path(workspace, parts[0])
    if err or target_path is None:
        _print_error("view error", err or "invalid path")
        return
    if not target_path.is_file():
        _print_error("view error", f"File not found: {parts[0]}")
        return

    all_lines = target_path.read_text(encoding="utf-8", errors="replace").splitlines()
    total = len(all_lines)
    start_line = 1
    end_line = total
    if len(parts) > 1 and parts[1].strip():
        rng = parts[1].strip()
        if ":" in rng:
            left, right = rng.split(":", 1)
            try:
                if left.strip():
                    start_line = max(1, int(left.strip()))
                if right.strip():
                    end_line = min(total, int(right.strip()))
            except ValueError:
                _print_info("Usage: /view <path> [start:end]", style=C_WARN, ansi_code="33")
                return
        else:
            try:
                start_line = max(1, int(rng))
                end_line = min(total, start_line + 80)
            except ValueError:
                _print_info("Usage: /view <path> [start:end]", style=C_WARN, ansi_code="33")
                return
    if end_line - start_line + 1 > 400:
        end_line = start_line + 399
        truncated = True
    else:
        truncated = False
    snippet_lines = all_lines[start_line - 1 : end_line]
    snippet = "\n".join(snippet_lines)
    title = f"{parts[0]} ({start_line}-{end_line}/{total})" + (" [truncated]" if truncated else "")

    if _HAS_RICH:
        console = _make_console()
        _ext_lexers = {
            ".py": "python",
            ".js": "javascript",
            ".ts": "typescript",
            ".tsx": "tsx",
            ".jsx": "jsx",
            ".json": "json",
            ".toml": "toml",
            ".yaml": "yaml",
            ".yml": "yaml",
            ".md": "markdown",
            ".html": "html",
            ".css": "css",
            ".sh": "bash",
            ".ps1": "powershell",
            ".bat": "batch",
            ".rs": "rust",
            ".go": "go",
            ".c": "c",
            ".h": "c",
            ".cpp": "cpp",
            ".sql": "sql",
            ".ini": "ini",
            ".cfg": "ini",
            ".txt": "text",
        }
        try:
            lexer = _ext_lexers.get(target_path.suffix.lower()) or Syntax.guess_lexer(str(target_path), code=snippet)
            syn = Syntax(
                snippet,
                lexer,
                theme="monokai",
                line_numbers=True,
                start_line=start_line,
                word_wrap=False,
            )
            console.print(Panel(syn, title=f"[bold {C_CYAN}]{title}[/]", border_style=C_DEEP, box=_panel_box(), padding=(0, 1)))
            return
        except Exception:
            pass
    print(f"=== {title} ===")
    for offset, line_txt in enumerate(snippet_lines):
        print(f"{start_line + offset:5d} | {line_txt}")


def _print_last_or_git_diff(workspace: Optional[str], last_diff_preview: str) -> None:
    if last_diff_preview.strip():
        _print_diff_panel(last_diff_preview)
        return
    ws_dir = str(Path(workspace or Path.cwd()).resolve())
    try:
        proc = subprocess.run(
            ["git", "diff"],
            cwd=ws_dir,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
        )
        diff_txt = (proc.stdout or "").strip()
        if diff_txt:
            _print_diff_panel(diff_txt)
        else:
            _print_info("(no diff)", style=C_MUTED, ansi_code="2")
    except Exception as exc:
        _print_error("diff error", exc)


def _run_shell_escape(cmd: str, workspace: Optional[str]) -> str:
    ws_dir = str(Path(workspace or Path.cwd()).resolve())
    _print_info(f"[shell] {cmd} (cwd={ws_dir})", style=f"dim {C_CYAN}", ansi_code="36")
    try:
        proc = subprocess.run(
            cmd,
            shell=True,
            cwd=ws_dir,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
        )
    except subprocess.TimeoutExpired:
        _print_error("shell error", "command timed out after 120s")
        return f"$ {cmd}\n[error: timed out after 120s]"
    except Exception as exc:
        _print_error("shell error", exc)
        return f"$ {cmd}\n[error: {exc}]"

    out = (proc.stdout or "").rstrip()
    err = (proc.stderr or "").rstrip()
    console = _make_console()
    if out:
        shown = out[:_SHELL_DISPLAY_LIMIT] + ("\n... (truncated)" if len(out) > _SHELL_DISPLAY_LIMIT else "")
        if console is not None:
            console.print(shown, markup=False)
        else:
            print(shown, flush=True)
    if err:
        shown_err = err[:_SHELL_DISPLAY_LIMIT] + ("\n... (truncated)" if len(err) > _SHELL_DISPLAY_LIMIT else "")
        err_console = _make_console(stderr=True)
        if err_console is not None:
            err_console.print(shown_err, style=C_ERR, markup=False)
        else:
            print(shown_err, file=sys.stderr, flush=True)
    rc_style = C_OK if proc.returncode == 0 else C_WARN
    _print_info(f"[exit {proc.returncode}]", style=rc_style, ansi_code="32" if proc.returncode == 0 else "33")

    combined = f"$ {cmd}\n[exit_code={proc.returncode}]"
    if out:
        combined += f"\n--- stdout ---\n{out}"
    if err:
        combined += f"\n--- stderr ---\n{err}"
    if len(combined) > _SHELL_ATTACH_LIMIT:
        combined = combined[:_SHELL_ATTACH_LIMIT] + "\n... (truncated)"
    return combined


def _handle_vision_cmd(gateway: str, arg: str) -> None:
    sub = arg.strip().lower() or "status"
    try:
        if sub == "status":
            cfg = _unwrap_config_dict(_http_json("GET", f"{gateway}/config", timeout=10.0))
            v = cfg.get("vision") or {}
            _print_info(
                f"vision: enabled={'on' if v.get('enabled') else 'off'} | "
                f"privacy_shutter={'on' if v.get('privacy_shutter') else 'off'} | "
                f"backend={v.get('target_backend') or '-'}",
                style=C_CYAN,
                ansi_code="36",
            )
            return
        mapping = {
            "on": {"vision": {"enabled": True}},
            "off": {"vision": {"enabled": False}},
            "shutter": {"vision": {"privacy_shutter": True}},
            "unshutter": {"vision": {"privacy_shutter": False}},
        }
        patch = mapping.get(sub)
        if patch is None:
            _print_info("Usage: /vision on|off|shutter|unshutter|status", style=C_WARN, ansi_code="33")
            return
        resp = _http_json("PATCH", f"{gateway}/config", patch, timeout=15.0)
        if resp.get("ok") is False:
            _print_error("vision error", resp.get("error") or "failed")
            return
        _print_info(f"[vision] {sub}", style=C_OK, ansi_code="32")
    except Exception as exc:
        _print_error("vision error", exc)


def _handle_bool_patch_cmd(gateway: str, label: str, section: str, key: str, raw_arg: str) -> None:
    norm = raw_arg.strip().lower()
    if not norm:
        try:
            cfg = _unwrap_config_dict(_http_json("GET", f"{gateway}/config", timeout=10.0))
            cur = bool((cfg.get(section) or {}).get(key))
            _print_info(f"{section}.{key}={'on' if cur else 'off'}", style=C_CYAN, ansi_code="36")
        except Exception as exc:
            _print_error(f"{label} error", exc)
        return
    if norm in ("on", "true", "1"):
        val = True
    elif norm in ("off", "false", "0"):
        val = False
    else:
        _print_info(f"Usage: /{label} on|off", style=C_WARN, ansi_code="33")
        return
    try:
        resp = _http_json("PATCH", f"{gateway}/config", {section: {key: val}}, timeout=15.0)
        if resp.get("ok") is False:
            _print_error(f"{label} error", resp.get("error") or "failed")
            return
        _print_info(f"[{label}] {section}.{key}={'on' if val else 'off'}", style=C_OK, ansi_code="32")
    except Exception as exc:
        _print_error(f"{label} error", exc)


def _read_piped_stdin(limit_bytes: int = _STDIN_PIPE_LIMIT_BYTES) -> str:
    if _is_tty(sys.stdin):
        return ""
    try:
        buf = getattr(sys.stdin, "buffer", None)
        if buf is not None:
            raw_bytes = buf.read(limit_bytes)
            text = raw_bytes.decode("utf-8", errors="replace")
        else:
            text = sys.stdin.read(limit_bytes)
    except Exception:
        return ""
    return _strip_bom(text).strip()


def _print_banner(
    gateway: str,
    active_session: Optional[str],
    active_workspace: Optional[str],
) -> None:
    hj: Dict[str, Any] = {}
    cfg: Dict[str, Any] = {}
    try:
        hj = _http_json("GET", f"{gateway}/ui/api/health-summary", timeout=2.0)
    except Exception:
        hj = {}
    try:
        cfg = _unwrap_config_dict(_http_json("GET", f"{gateway}/config", timeout=2.0))
    except Exception:
        cfg = {}

    gw_ok: Optional[bool] = bool(hj.get("gateway")) if hj else False
    knox_ok: Optional[bool] = bool(hj.get("knox_18091")) if hj else None
    jetson_ok: Optional[bool] = bool(hj.get("jetson_8082")) if hj else None
    sovereign = bool((cfg.get("engine") or {}).get("sovereign_local")) if cfg else False
    session_label = active_session[:14] if active_session else "none"
    ws_label = _short_ws(active_workspace)

    if _HAS_RICH:
        console = _make_console()
        header = Text(APP_TITLE, style=f"bold {C_CYAN}")
        sub = Text(f"  {gateway}", style=f"dim {C_MUTED}")
        title_line = Text.assemble(header, sub)

        row1 = Text()
        row1.append(_status_pill("Gateway", gw_ok))
        row1.append("   ")
        row1.append(_status_pill("KNOX", knox_ok))
        row1.append("   ")
        row1.append(_status_pill("Jetson", jetson_ok))
        row1.append("   ")
        row1.append(
            _value_pill(
                "Sovereign Mode",
                "LOCAL-ONLY" if sovereign else "HYBRID",
                color=C_WARN if sovereign else C_BLUE,
            )
        )

        row2 = Text()
        row2.append(_value_pill("Active Session", session_label, color=C_VIOLET))
        row2.append("   ")
        row2.append(_value_pill("Workspace", ws_label, color=C_CYAN))

        hints = Text(
            "Type a plain-English task, /help for commands, or /exit to quit.",
            style=f"dim {C_MUTED}",
        )

        console.print(
            Panel(
                Group(title_line, Text(""), row1, row2, Text(""), hints),
                border_style=C_BORDER,
                box=_panel_box(),
                padding=(0, 1),
            )
        )
    else:
        print(f"=== {APP_TITLE} ({gateway}) ===")
        print(
            " | ".join(
                [
                    _status_pill("Gateway", gw_ok),
                    _status_pill("KNOX", knox_ok),
                    _status_pill("Jetson", jetson_ok),
                    f"Sovereign:{'LOCAL' if sovereign else 'HYBRID'}",
                    f"Session:{session_label}",
                    f"Workspace:{ws_label}",
                ]
            )
        )
        print("Type a plain-English task, /help for commands, or /exit to quit.")


def _print_help() -> None:
    if _HAS_RICH:
        console = _make_console()
        tbl = Table(
            title=f"[bold {C_CYAN}]Senik REPL Commands[/]",
            box=_table_box(),
            border_style=C_DEEP,
            header_style=f"bold {C_BLUE}",
            show_lines=False,
        )
        tbl.add_column("Group", style=f"dim {C_VIOLET}", no_wrap=True)
        tbl.add_column("Command", style=f"bold {C_CYAN}", no_wrap=True)
        tbl.add_column("Description", style="white")
        prev_group = ""
        for group, cmd, desc in _HELP_ENTRIES:
            show_group = group if group != prev_group else ""
            if prev_group and group != prev_group:
                tbl.add_section()
            tbl.add_row(show_group, Text(cmd, style=f"bold {C_CYAN}"), Text(desc, style="white"))
            prev_group = group
        console.print(tbl)
    else:
        print("Commands:")
        for group, cmd, desc in _HELP_ENTRIES:
            print(f"  [{group}] {cmd:<28} {desc}")


def _print_health_summary(gateway: str) -> None:
    try:
        hj = _http_json("GET", f"{gateway}/ui/api/health-summary", timeout=10.0)
        st = hj.get("inner_state") or {}
        lb = hj.get("lora_blend") or {}
        scales = lb.get("scales") or {}
        scale_str = ", ".join(f"{k}={v}" for k, v in scales.items()) if isinstance(scales, dict) and scales else "-"
        if _HAS_RICH:
            console = _make_console()
            tbl = Table(
                title=f"[bold {C_CYAN}]Cluster Status[/]",
                box=_table_box(),
                border_style=C_DEEP,
                header_style=f"bold {C_BLUE}",
            )
            tbl.add_column("Component", style=f"bold {C_CYAN}", no_wrap=True)
            tbl.add_column("State", no_wrap=True)
            tbl.add_column("Detail", style=C_MUTED)
            tbl.add_row("Gateway", _yn(hj.get("gateway")), gateway)
            tbl.add_row("KNOX :18091", _yn(hj.get("knox_18091")), "Local coding node")
            tbl.add_row("Jetson :8082", _yn(hj.get("jetson_8082")), "Edge chat & vision node")
            tbl.add_row("Edge Health", _yn(hj.get("edge_ok") is not False), "Telemetry channel")
            tbl.add_section()
            tbl.add_row("Surface", f"[bold {C_BLUE}]{st.get('active_surface') or '-'}[/]", f"task={st.get('current_task') or 'idle'}")
            tbl.add_row("Cognitive Load", f"[bold {C_CYAN}]{float(st.get('cognitive_load') or 0.0):.2f}[/]", f"active_tx={st.get('active_tx_id') or 'none'}")
            tbl.add_row("LoRA Blend", f"[bold {C_VIOLET}]{lb.get('lane') or 'default'}[/]", scale_str)
            console.print(tbl)
        else:
            print(
                f"GW:{'OK' if hj.get('gateway') else 'OFF'} | "
                f"KNOX:{'OK' if hj.get('knox_18091') else 'OFF'} | "
                f"Jetson:{'OK' if hj.get('jetson_8082') else 'OFF'} | "
                f"Edge:{'OK' if hj.get('edge_ok') is not False else 'OFF'} | "
                f"Load:{float(st.get('cognitive_load') or 0.0):.2f} | "
                f"LoRA:{lb.get('lane') or 'default'}"
            )
    except Exception as exc:
        _print_error("status error", exc)


def _yn(val: Any, ok_txt: str = "OK", off_txt: str = "OFF") -> str:
    if bool(val):
        return f"[bold {C_OK}]{ok_txt}[/]"
    return f"[bold {C_ERR}]{off_txt}[/]"


def _print_watchdog_status(gateway: str) -> None:
    try:
        wj = _http_json("GET", f"{gateway}/watchdog/status", timeout=10.0)
        degraded = [str(n) for n in (wj.get("degraded_nodes") or []) if n]
        ready = int(wj.get("distillation_queue_ready") or 0)
        pending = int(wj.get("distillation_queue_pending") or 0)
        overall_ok = (wj.get("ok") is not False) and not degraded

        if _HAS_RICH:
            console = _make_console()
            tbl = Table(
                title=f"[bold {C_CYAN}]Watchdog Status[/]",
                box=_table_box(),
                border_style=C_DEEP,
                header_style=f"bold {C_BLUE}",
            )
            tbl.add_column("Check", style=f"bold {C_CYAN}", no_wrap=True)
            tbl.add_column("Status", no_wrap=True)
            tbl.add_column("Detail", style=C_MUTED)
            tbl.add_row(
                "Overall",
                f"[bold {C_OK}]OK[/]" if overall_ok else f"[bold {C_ERR}]DEGRADED[/]",
                ", ".join(degraded) if degraded else "All probes nominal",
            )
            tbl.add_row("Gateway :18080", _yn(wj.get("gateway_18080")), "Unified control plane")
            tbl.add_row("KNOX :18091", _yn(wj.get("knox_18091")), "Local coding engine")
            tbl.add_row("Jetson :8082", _yn(wj.get("jetson_8082")), "Edge reasoning node")
            if "edge_ok" in wj:
                tbl.add_row("Edge Telemetry", _yn(wj.get("edge_ok") is not False), "Hardware sensor feed")
            tbl.add_section()
            tbl.add_row("DPO Queue Ready", f"[bold {C_OK if ready else C_MUTED}]{ready}[/]", "Ready for distillation")
            tbl.add_row("DPO Queue Pending", f"[bold {C_WARN if pending else C_MUTED}]{pending}[/]", "Queued candidates")
            tbl.add_row("Checked At", f"[dim]{_fmt_ts(wj.get('checked_at'))}[/]", "")
            console.print(tbl)
        else:
            state = _ansi(f"DEGRADED ({', '.join(degraded)})", "31") if degraded else _ansi("OK", "32")
            if not overall_ok and not degraded:
                state = _ansi("DEGRADED", "31")
            print(
                f"Watchdog: {state} | "
                f"GW:{'OK' if wj.get('gateway_18080') else 'OFF'} | "
                f"KNOX:{'OK' if wj.get('knox_18091') else 'OFF'} | "
                f"Jetson:{'OK' if wj.get('jetson_8082') else 'OFF'} | "
                f"DPO Ready:{ready} | Pending:{pending}"
            )
    except Exception as exc:
        _print_error("watchdog error", exc)


def _create_session(gateway: str, workspace: Optional[str], title: str) -> Dict[str, Any]:
    return _http_json(
        "POST",
        f"{gateway}/sessions",
        {"workspace_root": workspace or "", "title": title, "surface": "alacritty"},
        timeout=15.0,
    )


def _print_sessions(gateway: str, active_session: Optional[str]) -> None:
    try:
        resp = _http_json("GET", f"{gateway}/sessions", timeout=10.0)
        sessions = resp.get("sessions") or []
        if not sessions:
            _print_info("(no sessions)", style=C_MUTED, ansi_code="2")
            return
        if _HAS_RICH:
            console = _make_console()
            tbl = Table(
                title=f"[bold {C_CYAN}]Sessions ({len(sessions)})[/]",
                box=_table_box(),
                border_style=C_DEEP,
                header_style=f"bold {C_BLUE}",
            )
            tbl.add_column("*", justify="center", width=3, no_wrap=True)
            tbl.add_column("Session ID", style=f"bold {C_CYAN}", no_wrap=True)
            tbl.add_column("Turns", justify="right", style=C_BLUE, no_wrap=True)
            tbl.add_column("Surface / Status", style=C_MUTED, no_wrap=True)
            tbl.add_column("Title", style="white")
            tbl.add_column("Workspace", style=f"dim {C_MUTED}")
            for s in sessions:
                sid = str(s.get("session_id") or "")
                is_active = bool(sid and sid == active_session)
                mark = f"[bold {C_OK}]*[/]" if is_active else ""
                turns = str(s.get("turn_count", 0))
                surf = str(s.get("last_surface") or "-")
                status = str(s.get("last_status") or "-")
                title = str(s.get("title") or sid)
                ws = _short_ws(s.get("workspace_root") or "", max_len=36)
                tbl.add_row(
                    mark,
                    Text(sid, style=f"bold {C_CYAN}"),
                    turns,
                    Text(f"{surf}/{status}", style=C_MUTED),
                    Text(title, style="white"),
                    Text(ws, style=f"dim {C_MUTED}"),
                )
            console.print(tbl)
        else:
            for s in sessions:
                sid = str(s.get("session_id") or "")
                mark = _ansi("*", "36") if sid and sid == active_session else " "
                turns = s.get("turn_count", 0)
                surf = s.get("last_surface") or "-"
                status = s.get("last_status") or "-"
                title = s.get("title") or sid
                ws = s.get("workspace_root") or ""
                ws_str = f" [{ws}]" if ws else ""
                print(f"{mark} {sid} | turns={turns} | {surf}/{status} | {title}{ws_str}")
    except Exception as exc:
        _print_error("sessions error", exc)


def _use_session(gateway: str, sid: str) -> Optional[Dict[str, Any]]:
    try:
        detail = _http_json("GET", f"{gateway}/sessions/{urllib.parse.quote(sid, safe='')}", timeout=10.0)
        if detail.get("ok") is False:
            _print_error("use error", detail.get("error") or "session not found")
            return None
        turns = detail.get("turns") or []
        ws = detail.get("workspace_root") or "default"
        _print_info(
            f"[session {detail.get('session_id') or sid}] title={detail.get('title') or ''} turns={len(turns)} workspace={ws}",
            style=C_CYAN,
            ansi_code="36",
        )
        return detail
    except Exception as exc:
        _print_error("use error", exc)
        return None


def _revert_session(gateway: str, sid: Optional[str]) -> None:
    if not sid:
        _print_info("[revert] No active session. Use --session/--new-session or /use <id>.", style=C_WARN, ansi_code="33")
        return
    try:
        resp = _http_json(
            "POST",
            f"{gateway}/sessions/{urllib.parse.quote(sid, safe='')}/revert",
            {"run_id": None},
            timeout=20.0,
        )
        if resp.get("ok") is False:
            _print_error("revert error", resp.get("error") or "revert failed")
            return
        restored = resp.get("files_restored") or []
        rid = resp.get("reverted_run_id") or "last"
        msg = f"[reverted] session={sid} run_id={rid}"
        msg += f" files_restored={', '.join(restored)}" if restored else " files_restored=(none)"
        _print_info(msg, style=C_OK, ansi_code="32")
    except Exception as exc:
        _print_error("revert error", exc)


def _print_tree_entries_ansi(entries: List[Dict[str, Any]], indent: int = 0, budget: Optional[List[int]] = None) -> None:
    if budget is None:
        budget = [120]
    for entry in entries:
        if budget[0] <= 0:
            print("  " * indent + "... (truncated)")
            return
        if not isinstance(entry, dict):
            continue
        budget[0] -= 1
        name = str(entry.get("name") or entry.get("path") or "?")
        is_dir = entry.get("type") in ("dir", "directory")
        prefix = "  " * indent
        if is_dir:
            print(prefix + _ansi(f"{name}/", "36"))
            children = entry.get("children") or []
            if isinstance(children, list) and children:
                _print_tree_entries_ansi(children, indent + 1, budget)
        else:
            print(prefix + name)


def _build_rich_tree(entries: List[Dict[str, Any]], parent: Any, budget: List[int]) -> None:
    for entry in entries:
        if budget[0] <= 0:
            parent.add(f"[dim {C_MUTED}]... (truncated)[/]")
            return
        if not isinstance(entry, dict):
            continue
        budget[0] -= 1
        name = str(entry.get("name") or entry.get("path") or "?")
        is_dir = entry.get("type") in ("dir", "directory")
        if is_dir:
            branch = parent.add(f"[bold {C_CYAN}]{name}/[/]")
            children = entry.get("children") or []
            if isinstance(children, list) and children:
                _build_rich_tree(children, branch, budget)
        else:
            parent.add(Text(name, style="white"))


def _build_nested_patch(path: str, value: Any) -> Dict[str, Any]:
    parts = [p.strip() for p in path.split(".") if p.strip()]
    if not parts:
        raise ValueError("empty config key path")
    root: Dict[str, Any] = {}
    cur = root
    for part in parts[:-1]:
        nxt: Dict[str, Any] = {}
        cur[part] = nxt
        cur = nxt
    cur[parts[-1]] = value
    return root


def _unwrap_config_dict(payload: Dict[str, Any]) -> Dict[str, Any]:
    if isinstance(payload.get("config"), dict):
        return payload["config"]
    return payload


def _flatten_config(data: Dict[str, Any], prefix: str = "") -> List[Tuple[str, str]]:
    rows: List[Tuple[str, str]] = []
    for key in sorted(data.keys()):
        val = data[key]
        full = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(val, dict) and val:
            rows.extend(_flatten_config(val, full))
        elif isinstance(val, dict):
            rows.append((full, "(empty)"))
        elif isinstance(val, list):
            rows.append((full, ", ".join(str(x) for x in val) if val else "(none)"))
        else:
            rows.append((full, val))
    return rows


def _fmt_cfg_val(val: Any) -> str:
    if isinstance(val, bool):
        return f"[bold {C_OK}]ON[/]" if val else f"[dim {C_MUTED}]OFF[/]"
    if isinstance(val, (int, float)):
        return f"[bold {C_CYAN}]{val}[/]"
    if val is None:
        return f"[dim {C_MUTED}]none[/]"
    return str(val)


def _print_config(gateway: str, section_filter: Optional[str] = None) -> None:
    try:
        resp = _http_json("GET", f"{gateway}/config", timeout=10.0)
        cfg = _unwrap_config_dict(resp)
        ver = resp.get("version")
        flt = (section_filter or "").strip().lower()
        if flt:
            cfg = {k: v for k, v in cfg.items() if k.lower() == flt}
            if not cfg:
                _print_info(f"No config section matching '{section_filter}'.", style=C_WARN, ansi_code="33")
                return
        if _HAS_RICH:
            console = _make_console()
            title = f"[bold {C_CYAN}]System Configuration[/]" + (f" [{flt}]" if flt else "") + (f" [dim {C_MUTED}](v{ver})[/]" if ver is not None else "")
            tbl = Table(
                title=title,
                box=_table_box(),
                border_style=C_DEEP,
                header_style=f"bold {C_BLUE}",
            )
            tbl.add_column("Section", style=f"bold {C_VIOLET}", no_wrap=True)
            tbl.add_column("Key", style=f"bold {C_CYAN}", no_wrap=True)
            tbl.add_column("Value", style="white")
            prev_sec = ""
            for full_key, val in _flatten_config(cfg):
                if "." in full_key:
                    sec, leaf = full_key.split(".", 1)
                else:
                    sec, leaf = "root", full_key
                if prev_sec and sec != prev_sec:
                    tbl.add_section()
                tbl.add_row(
                    sec if sec != prev_sec else "",
                    Text(leaf, style=f"bold {C_CYAN}"),
                    _fmt_cfg_val(val) if isinstance(val, (bool, int, float)) or val is None else Text(str(val), style="white"),
                )
                prev_sec = sec
            console.print(tbl)
        else:
            print("System Configuration" + (f" (v{ver})" if ver is not None else ""))
            for full_key, val in _flatten_config(cfg):
                disp = ("ON" if val else "OFF") if isinstance(val, bool) else str(val)
                print(f"  {full_key:<36} {disp}")
    except Exception as exc:
        _print_error("config error", exc)


def _apply_preset(gateway: str, preset: str) -> None:
    try:
        resp = _http_json("POST", f"{gateway}/config/preset", {"preset": preset}, timeout=15.0)
        if resp.get("ok") is False:
            _print_error("preset error", resp.get("error") or "failed")
            return
        _print_info(f"[preset] Applied '{preset}'", style=C_OK, ansi_code="32")
    except Exception as exc:
        _print_error("preset error", exc)


def _toggle_config(gateway: str, path: str, raw_state: str) -> None:
    norm = raw_state.strip().lower()
    if norm in ("on", "true", "1"):
        val = True
    elif norm in ("off", "false", "0"):
        val = False
    else:
        _print_info("Usage: /toggle <section.key> on|off", style=C_WARN, ansi_code="33")
        return
    try:
        patch = _build_nested_patch(path, val)
        resp = _http_json("PATCH", f"{gateway}/config", patch, timeout=15.0)
        if resp.get("ok") is False:
            _print_error("toggle error", resp.get("error") or "failed")
            return
        _print_info(f"[config] {path} = {'on' if val else 'off'}", style=C_OK, ansi_code="32")
    except Exception as exc:
        _print_error("toggle error", exc)


def _print_edge_telemetry(gateway: str) -> None:
    try:
        resp = _http_json("GET", f"{gateway}/edge/telemetry", timeout=10.0)
        gpu = resp.get("gpu") if isinstance(resp.get("gpu"), dict) else {}
        ram = resp.get("ram") if isinstance(resp.get("ram"), dict) else {}
        knox = resp.get("knox") if isinstance(resp.get("knox"), dict) else {}
        jetson = resp.get("jetson") if isinstance(resp.get("jetson"), dict) else {}

        gpu_detail = (
            f"{gpu.get('name') or 'GPU'} | "
            f"VRAM {gpu.get('memory_used_mib', 0):.0f}/{gpu.get('memory_total_mib', 0):.0f} MiB | "
            f"{gpu.get('temperature_c', 0):.0f}C | util {gpu.get('utilization_pct', 0):.0f}%"
            if gpu
            else "unavailable"
        )
        ram_detail = (
            f"{ram.get('used_pct', 0):.1f}% used | "
            f"avail {ram.get('available_mib', 0):.0f}/{ram.get('total_mib', 0):.0f} MiB"
            if ram
            else "unavailable"
        )
        knox_detail = (
            f"{knox.get('url') or '-'} | slots={knox.get('total_slots', '-')} | "
            f"ctx={knox.get('n_ctx', '-')} | {_short_model(knox.get('model'))}"
            if knox
            else "unavailable"
        )
        jetson_detail = (
            f"{jetson.get('url') or '-'} | slots={jetson.get('total_slots', '-')} | "
            f"ctx={jetson.get('n_ctx', '-')} | {_short_model(jetson.get('model'))}"
            if jetson
            else "unavailable"
        )

        if _HAS_RICH:
            console = _make_console()
            tbl = Table(
                title=f"[bold {C_CYAN}]Edge Telemetry[/]",
                box=_table_box(),
                border_style=C_DEEP,
                header_style=f"bold {C_BLUE}",
            )
            tbl.add_column("Subsystem", style=f"bold {C_CYAN}", no_wrap=True)
            tbl.add_column("Status", no_wrap=True)
            tbl.add_column("Metrics", style="white")
            tbl.add_row(
                "Sovereign Mode",
                f"[bold {C_WARN}]LOCAL[/]" if resp.get("sovereign_local") else f"[bold {C_BLUE}]HYBRID[/]",
                f"kv_cache_reuse={'ON' if resp.get('kv_cache_reuse_active') else 'OFF'}",
            )
            tbl.add_section()
            tbl.add_row("GPU", _yn(gpu.get("ok")), gpu_detail)
            tbl.add_row("RAM", _yn(ram.get("ok")), ram_detail)
            tbl.add_row("KNOX Node", _yn(knox.get("healthy", knox.get("ok"))), knox_detail)
            tbl.add_row("Jetson Node", _yn(jetson.get("healthy", jetson.get("ok"))), jetson_detail)
            if resp.get("checked_at") is not None:
                tbl.add_section()
                tbl.add_row("Checked At", f"[dim]{_fmt_ts(resp.get('checked_at'))}[/]", "")
            console.print(tbl)
        else:
            print(f"Edge Telemetry | Sovereign:{'LOCAL' if resp.get('sovereign_local') else 'HYBRID'} | KVReuse:{'ON' if resp.get('kv_cache_reuse_active') else 'OFF'}")
            print(f"  GPU:    {'OK' if gpu.get('ok') else 'OFF'} | {gpu_detail}")
            print(f"  RAM:    {'OK' if ram.get('ok') else 'OFF'} | {ram_detail}")
            print(f"  KNOX:   {'OK' if knox.get('healthy', knox.get('ok')) else 'OFF'} | {knox_detail}")
            print(f"  Jetson: {'OK' if jetson.get('healthy', jetson.get('ok')) else 'OFF'} | {jetson_detail}")
    except Exception as exc:
        _print_error("edge error", exc)


def _handle_agency(gateway: str, tick: bool = False, watch_dir: Optional[str] = None) -> None:
    try:
        if watch_dir is not None:
            resolved = str(Path(watch_dir).resolve())
            cfg_resp = _http_json("GET", f"{gateway}/config", timeout=10.0)
            cfg = _unwrap_config_dict(cfg_resp)
            watched = list(((cfg.get("agency") or {}).get("watched_workspaces")) or [])
            if resolved not in watched:
                watched.append(resolved)
                _http_json("PATCH", f"{gateway}/config", {"agency": {"watched_workspaces": watched}}, timeout=15.0)
                _print_info(f"[agency] Watching workspace: {resolved}", style=C_OK, ansi_code="32")
            else:
                _print_info(f"[agency] Already watching: {resolved}", style=C_MUTED, ansi_code="2")
            return
        if tick:
            resp = _http_json("POST", f"{gateway}/agency/tick", {}, timeout=30.0)
            _print_info("[agency] Sweep completed", style=C_OK, ansi_code="32")
        else:
            resp = _http_json("GET", f"{gateway}/agency/status", timeout=10.0)
        alerts = resp.get("alerts")
        if alerts is None:
            alerts = resp.get("recent_alerts")
        watchers = resp.get("watchers") if isinstance(resp.get("watchers"), dict) else {}

        if _HAS_RICH:
            console = _make_console()
            tbl = Table(
                title=f"[bold {C_CYAN}]Proactive Agency[/]",
                box=_table_box(),
                border_style=C_DEEP,
                header_style=f"bold {C_BLUE}",
            )
            tbl.add_column("Field", style=f"bold {C_CYAN}", no_wrap=True)
            tbl.add_column("Value", style="white")
            tbl.add_row("Enabled", _fmt_cfg_val(bool(resp.get("enabled"))))
            if resp.get("interval_sec") is not None:
                tbl.add_row("Interval (sec)", f"[bold {C_CYAN}]{resp.get('interval_sec')}[/]")
            if resp.get("ticks_run") is not None:
                tbl.add_row("Ticks Run", f"[bold {C_BLUE}]{resp.get('ticks_run')}[/]")
            if resp.get("last_tick_ts") is not None:
                tbl.add_row("Last Tick", _fmt_ts(resp.get("last_tick_ts")))
            if watchers:
                for wk, wv in sorted(watchers.items()):
                    tbl.add_row(f"Watcher: {wk}", _fmt_cfg_val(bool(wv)))
            tbl.add_row("Alerts", str(len(alerts) if isinstance(alerts, list) else 0))
            console.print(tbl)

            if isinstance(alerts, list) and alerts:
                atbl = Table(
                    title=f"[bold {C_WARN}]Recent Alerts[/]",
                    box=_table_box(),
                    border_style=C_DEEP,
                    header_style=f"bold {C_WARN}",
                )
                atbl.add_column("Source", style=f"bold {C_WARN}", no_wrap=True)
                atbl.add_column("Message", style="white")
                for item in alerts[:10]:
                    if isinstance(item, dict):
                        kind = str(item.get("watcher") or item.get("source") or item.get("severity") or "alert")
                        msg = str(item.get("message") or item.get("summary") or item.get("detail") or item)
                        atbl.add_row(Text(kind, style=f"bold {C_WARN}"), Text(msg, style="white"))
                    else:
                        atbl.add_row("alert", Text(str(item), style="white"))
                console.print(atbl)
        else:
            header = f"[agency] enabled={resp.get('enabled')} ticks={resp.get('ticks_run', '-')}"
            if isinstance(alerts, list):
                header += f" alerts={len(alerts)}"
                print(header)
                for item in alerts[:10]:
                    if isinstance(item, dict):
                        kind = item.get("watcher") or item.get("source") or item.get("severity") or "alert"
                        msg = item.get("message") or item.get("summary") or item.get("detail") or str(item)
                        print(f"  - [{kind}] {msg}")
                    else:
                        print(f"  - {item}")
            else:
                print(header)
    except Exception as exc:
        _print_error("agency error", exc)


def _run_diagnose(gateway: str, *, apply_profile: bool = True, auto_yes: bool = False) -> None:
    if not auto_yes:
        if _HAS_RICH:
            _make_console().print(
                Panel(
                    "Inspect local hardware (OS / CPU / RAM / GPU / VRAM) and apply tailored settings?",
                    title=f"[bold {C_WARN}]Diagnostic Consent[/]",
                    border_style=C_WARN,
                    box=_panel_box(),
                    padding=(0, 1),
                )
            )
        try:
            reply = input("Proceed? [y/N]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if reply not in ("y", "yes"):
            _print_info("[diagnose] Cancelled (consent not granted).", style=C_WARN, ansi_code="33")
            return
    try:
        resp = _http_json(
            "POST",
            f"{gateway}/system/diagnose",
            {"consent": True, "apply": bool(apply_profile)},
            timeout=30.0,
        )
        if resp.get("ok") is False:
            _print_error("diagnose error", resp.get("error") or resp.get("detail") or "failed")
            return
        prof = resp.get("profile") if isinstance(resp.get("profile"), dict) else resp
        tier = str(prof.get("tier") or prof.get("assigned_tier") or "unknown")
        hw = prof.get("hardware") if isinstance(prof.get("hardware"), dict) else prof
        keys = (
            "os",
            "os_release",
            "arch",
            "platform",
            "cpu",
            "cpu_model",
            "cpu_physical",
            "cpu_logical",
            "cpu_cores",
            "ram_total_gb",
            "ram_gb",
            "gpu",
            "gpu_name",
            "vram_gb",
            "vram_mb",
        )
        rows: List[Tuple[str, str]] = [("assigned_tier", tier)]
        for key in keys:
            if key in hw and hw[key] is not None:
                val = hw[key]
                if key == "gpu" and isinstance(val, dict):
                    g_name = val.get("name") or val.get("vendor") or "none"
                    vram = val.get("vram_mb")
                    rows.append((key, f"{g_name}" + (f" ({vram} MB VRAM)" if vram else "")))
                else:
                    rows.append((key, str(val)))
        recs = prof.get("recommendations")
        if _HAS_RICH:
            console = _make_console()
            tbl = Table(
                title=f"[bold {C_CYAN}]Hardware Diagnostic[/]",
                box=_table_box(),
                border_style=C_DEEP,
                header_style=f"bold {C_BLUE}",
            )
            tbl.add_column("Property", style=f"bold {C_CYAN}", no_wrap=True)
            tbl.add_column("Value", style="white")
            for k, v in rows:
                tbl.add_row(k, f"[bold {C_OK}]{v}[/]" if k == "assigned_tier" else v)
            if isinstance(recs, dict) and recs:
                tbl.add_section()
                for rk, rv in sorted(recs.items()):
                    tbl.add_row(f"rec.{rk}", f"[bold {C_BLUE}]{rv}[/]")
            console.print(tbl)
            if isinstance(recs, list) and recs:
                rtbl = Table(
                    title=f"[bold {C_BLUE}]Recommendations[/]",
                    box=_table_box(),
                    border_style=C_DEEP,
                    header_style=f"bold {C_BLUE}",
                )
                rtbl.add_column("#", style=C_MUTED, no_wrap=True)
                rtbl.add_column("Recommendation", style="white")
                for i, rec in enumerate(recs, 1):
                    rtbl.add_row(str(i), str(rec))
                console.print(rtbl)
        else:
            print(_ansi(f"[diagnose] Assigned tier: {tier}", "32"))
            for k, v in rows[1:]:
                print(f"  {k}: {v}")
            if isinstance(recs, dict) and recs:
                print(_ansi("Recommendations:", "36"))
                for rk, rv in sorted(recs.items()):
                    print(f"  - {rk}: {rv}")
            elif isinstance(recs, list) and recs:
                print(_ansi("Recommendations:", "36"))
                for rec in recs:
                    print(f"  - {rec}")
    except Exception as exc:
        _print_error("diagnose error", exc)


def _apply_local_only(gateway: str) -> None:
    try:
        resp = _http_json(
            "PATCH",
            f"{gateway}/config",
            {"engine": {"sovereign_local": True}},
            timeout=10.0,
        )
        if resp.get("ok") is False:
            _print_info(
                f"[local-only warn] {resp.get('error') or 'gateway rejected patch'}",
                style=C_WARN,
                ansi_code="33",
            )
            return
        _print_info("[local-only] sovereign_local=True applied via gateway", style=C_CYAN, ansi_code="36")
    except Exception as exc:
        _print_info(
            f"[local-only warn] Could not reach gateway to patch config ({type(exc).__name__}: {exc}); continuing in local-only mode.",
            style=C_WARN,
            ansi_code="33",
        )


def _print_files(gateway: str, workspace: Optional[str], depth: int = 3) -> None:
    params: Dict[str, str] = {"depth": str(depth)}
    if workspace:
        params["workspace"] = workspace
    url = f"{gateway}/ui/api/tree?{urllib.parse.urlencode(params)}"
    try:
        resp = _http_json("GET", url, timeout=15.0)
        if resp.get("ok") is False:
            _print_error("files error", resp.get("error") or "tree unavailable")
            return
        ws_label = str(resp.get("workspace") or workspace or "default")
        entries = resp.get("entries") or []
        if _HAS_RICH:
            console = _make_console()
            tree = Tree(f"[bold {C_CYAN}]{ws_label}[/]", guide_style=C_DEEP)
            if not entries:
                tree.add(f"[dim {C_MUTED}](empty)[/]")
            else:
                _build_rich_tree(entries, tree, [120])
            console.print(Panel(tree, title=f"[bold {C_BLUE}]Workspace Files[/]", border_style=C_DEEP, box=_panel_box()))
        else:
            print(_ansi(f"[files] {ws_label}", "1"))
            if not entries:
                print("  (empty)")
                return
            _print_tree_entries_ansi(entries)
    except Exception as exc:
        _print_error("files error", exc)


def _prompt_approval(msg: str, aid: str, auto_approve: bool, auto_deny: bool) -> str:
    if _HAS_RICH:
        console = _make_console()
        console.print(
            Panel(
                Text.assemble(
                    (msg, "white"),
                    ("\n\nApproval ID: ", f"dim {C_MUTED}"),
                    (aid, f"bold {C_CYAN}"),
                    ("\n[y] Approve   [n] Deny   [a] Auto-approve session", f"bold {C_WARN}"),
                ),
                title=f"[bold {C_WARN}]Approval Required[/]",
                border_style=C_WARN,
                box=_panel_box(),
                padding=(0, 1),
            )
        )
    else:
        print(_ansi(f"\n[approval required] {msg} (id={aid})", "33"))
        print("[y] Approve / [n] Deny / [a] Auto-approve session")
    if auto_approve:
        return "approve"
    if auto_deny:
        return "deny"
    try:
        reply = input("Choice [y/n/a]: ").strip().lower()
    except EOFError:
        reply = "n"
    if reply in ("a", "all", "auto"):
        return "approve_session"
    return "approve" if reply in ("y", "yes") else "deny"


def _render_result(res: Dict[str, Any], *, json_mode: bool = False) -> None:
    if json_mode:
        print(json.dumps(res, indent=2, default=str), flush=True)
        return

    answer = str(res.get("answer") or "(no answer)")
    referenced = res.get("referenced_files") or []
    blocked = res.get("blocked_mentions") or []
    files = res.get("files_modified") or []
    diff_preview = str(res.get("diff_preview") or "").strip()
    tools = ", ".join(str(t) for t in (res.get("tools_used") or [])) or "none"
    tier = res.get("tier")
    verified = res.get("verified")
    tx_state = res.get("tx_state")
    elapsed = res.get("elapsed_ms")
    escalated = res.get("escalated_to")

    if _HAS_RICH:
        console = _make_console()
        safe_answer = _safe_text(answer, getattr(console, "file", None) or sys.stdout)
        console.print(
            Panel(
                Markdown(safe_answer),
                title=f"[bold {C_CYAN}]Senik[/]",
                border_style=C_BORDER,
                box=_panel_box(),
                padding=(0, 1),
            )
        )
        meta_lines: List[Text] = []
        if referenced:
            t = Text()
            t.append("referenced: ", style=f"bold {C_CYAN}")
            t.append(", ".join(str(x) for x in referenced), style=C_MUTED)
            meta_lines.append(t)
        if blocked:
            t = Text()
            t.append("blocked: ", style=f"bold {C_ERR}")
            t.append(", ".join(str(x) for x in blocked), style=C_ERR)
            meta_lines.append(t)
        if files:
            t = Text()
            t.append("files_modified: ", style=f"bold {C_BLUE}")
            t.append(", ".join(str(x) for x in files), style="white")
            meta_lines.append(t)
        for ml in meta_lines:
            console.print(ml)

        if diff_preview:
            _print_diff_panel(diff_preview, console=console)

        footer = Text()
        footer.append("tier=", style=f"dim {C_MUTED}")
        footer.append(str(tier), style=f"bold {C_CYAN}")
        footer.append(" | verified=", style=f"dim {C_MUTED}")
        footer.append(str(verified), style=f"bold {C_OK}" if verified else f"bold {C_MUTED}")
        footer.append(" | tx=", style=f"dim {C_MUTED}")
        footer.append(str(tx_state), style=C_BLUE)
        footer.append(" | tools=", style=f"dim {C_MUTED}")
        footer.append(tools, style="white")
        footer.append(" | elapsed=", style=f"dim {C_MUTED}")
        footer.append(f"{elapsed}ms", style=C_CYAN)
        if escalated:
            footer.append(" | escalated=", style=f"dim {C_MUTED}")
            footer.append(str(escalated), style=f"bold {C_WARN}")
        console.print(footer)
    else:
        print(f"\n{_safe_text(answer, sys.stdout)}")
        if referenced:
            print(_ansi(f"[referenced] {', '.join(str(x) for x in referenced)}", "36"))
        if blocked:
            print(_ansi(f"[blocked] {', '.join(str(x) for x in blocked)}", "31"))
        if files:
            print(_ansi(f"[files_modified] {', '.join(str(x) for x in files)}", "36"))
        if diff_preview:
            _print_diff_panel(diff_preview)
        summary = (
            f"[tier={tier} | verified={verified} | tx={tx_state} | "
            f"tools={tools} | elapsed={elapsed}ms"
        )
        if escalated:
            summary += f" | escalated={escalated}"
        summary += "]"
        print(summary)


def _execute_turn(
    prompt: str,
    *,
    gateway: str,
    workspace: Optional[str],
    speaker: Optional[str],
    scope: str,
    max_steps: int,
    auto_approve: bool,
    auto_deny: bool,
    escalate_on_stall: bool,
    session_id: Optional[str] = None,
    last_plan: Optional[List[Dict[str, Any]]] = None,
    json_mode: bool = False,
    mode: Optional[str] = None,
    session_flags: Optional[Dict[str, Any]] = None,
    last_diff_holder: Optional[List[str]] = None,
) -> Dict[str, Any]:
    run_id = f"run_{uuid.uuid4().hex[:10]}"
    payload: Dict[str, Any] = {
        "prompt": prompt,
        "surface": "alacritty",
        "speaker_id": speaker,
        "channel_scope": scope,
        "workspace_root": workspace,
        "max_steps": max_steps,
        "run_id": run_id,
        "escalate_on_stall": escalate_on_stall,
    }
    if mode:
        payload["mode"] = mode
    launch_url = (
        f"{gateway}/sessions/{urllib.parse.quote(session_id, safe='')}/run"
        if session_id
        else f"{gateway}/run/async"
    )
    accepted = _http_json("POST", launch_url, payload, timeout=30.0)
    run_id = str(accepted.get("run_id") or run_id)
    tier_hint = str(accepted.get("tier") or "")
    status_hint = str(accepted.get("status") or "queued")

    if not json_mode:
        _print_info(
            f"[run {run_id}] status={status_hint}" + (f" tier={tier_hint}" if tier_hint else ""),
            style=f"dim {C_CYAN}",
            ansi_code="36",
        )

    seen_keys: set[Tuple[Any, Any, Any]] = set()
    last_plan_sig: List[Tuple[Tuple[str, str, str], ...]] = [()]
    step_counter: List[int] = [0]
    res: Optional[Dict[str, Any]] = None
    last_backend = ""
    console = _make_console() if not json_mode else None
    use_spinner = bool(_HAS_RICH and not json_mode and _is_tty(sys.stdout))

    def _run_stream(status_obj: Any = None) -> Tuple[Optional[Dict[str, Any]], str]:
        nonlocal last_backend
        r: Optional[Dict[str, Any]] = None
        if json_mode:
            # Suppress Rich/ANSI step prints during --json mode by polling silently.
            while True:
                snap = _http_json("GET", f"{gateway}/run/{run_id}/status", timeout=15.0)
                st = str(snap.get("status") or "").lower()
                if (snap.get("needs_approval") and snap.get("approval_id")) or st in TERMINAL_STATUSES:
                    return _unwrap_result(snap), str(snap.get("active_backend") or "")
                time.sleep(0.35)
        try:
            r, last_backend = _stream_sse(
                gateway,
                run_id,
                seen_keys,
                last_plan_sig=last_plan_sig,
                last_plan=last_plan,
                console=console,
                status_obj=status_obj,
                tier_hint=tier_hint,
                step_counter=step_counter,
            )
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            _print_info(f"[sse fallback] {type(exc).__name__}: polling /status...", style=C_WARN, ansi_code="33")
        if r is None:
            r = _poll_until_done(
                gateway,
                run_id,
                seen_keys,
                last_backend=last_backend,
                last_plan_sig=last_plan_sig,
                last_plan=last_plan,
                console=console,
                status_obj=status_obj,
                tier_hint=tier_hint,
                step_counter=step_counter,
            )
        return r, last_backend

    try:
        if use_spinner and console is not None:
            with console.status(
                _format_status_label(tier_hint, "auto", 0),
                spinner=_spinner_name(),
                spinner_style=C_CYAN,
            ) as status_obj:
                res, last_backend = _run_stream(status_obj=status_obj)
        else:
            res, last_backend = _run_stream(status_obj=None)
    except KeyboardInterrupt:
        _cancel_run(gateway, run_id)
        raise

    if res.get("needs_approval") and res.get("approval_id"):
        aid = str(res["approval_id"])
        msg = str(res.get("answer") or res.get("message") or "confirm action")
        decision = _prompt_approval(msg, aid, auto_approve=auto_approve, auto_deny=auto_deny)
        if decision == "approve_session":
            if session_flags is not None:
                session_flags["auto_approve"] = True
            decision = "approve"
        res = _http_json("POST", f"{gateway}/run/approve", {"approval_id": aid, "decision": decision}, timeout=None)

    if last_diff_holder is not None and res.get("diff_preview"):
        last_diff_holder[0] = str(res.get("diff_preview") or "")

    if not json_mode and res.get("plan"):
        _record_and_print_plan(
            res.get("plan"),
            last_plan_sig,
            last_plan,
            console=console,
            tier=str(res.get("tier") or tier_hint),
        )
    _render_result(res, json_mode=json_mode)
    return res


def _build_prompt_label(
    active_session: Optional[str],
    active_workspace: Optional[str],
    active_mode: str = "standard",
) -> str:
    arrow = _prompt_arrow()
    sess_part = active_session[:10] if active_session else "local"
    ws_base = os.path.basename((active_workspace or "").rstrip("\\/")) or "ws"
    mode_part = f"|{active_mode}" if active_mode and active_mode != "standard" else ""
    return f"senik [{sess_part}|{ws_base}{mode_part}] {arrow} "


def run_repl(
    *,
    gateway: str,
    active_workspace: Optional[str],
    active_session: Optional[str],
    speaker: Optional[str],
    scope: str,
    max_steps: int,
    auto_approve: bool,
    auto_deny: bool,
    escalate_on_stall: bool,
    active_mode: str = "standard",
) -> int:
    history: List[str] = []
    last_plan: List[Dict[str, Any]] = []
    last_diff_holder: List[str] = [""]
    last_shell_output = ""
    attach_next_shell = False
    session_flags: Dict[str, Any] = {"auto_approve": bool(auto_approve)}
    current_ws = active_workspace or str(Path.cwd())
    prompt_session = _make_prompt_session(lambda: current_ws)
    _print_banner(gateway, active_session, current_ws)

    while True:
        tag = _build_prompt_label(active_session, current_ws, active_mode)
        try:
            line = _read_repl_line(tag, prompt_session)
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue

        # Instant local shell escape: !<command>
        if line.startswith("!"):
            shell_cmd = line[1:].strip()
            if not shell_cmd:
                _print_info("Usage: !<command>", style=C_WARN, ansi_code="33")
                continue
            last_shell_output = _run_shell_escape(shell_cmd, current_ws)
            continue

        low = line.lower()
        if low in ("/exit", "exit", "quit"):
            break
        if low in ("/help", "/?"):
            _print_help()
            continue
        if low == "/clear":
            history.clear()
            _print_info("History cleared.", style=C_MUTED, ansi_code="2")
            continue
        if low == "/status":
            _print_info(f"mode={active_mode} | workspace={current_ws} | session={active_session or 'local'}", style=C_CYAN, ansi_code="36")
            _print_health_summary(gateway)
            continue
        if low == "/mode" or low.startswith("/mode "):
            parts = low.split(None, 1)
            if len(parts) < 2 or not parts[1].strip():
                _print_info(f"mode={active_mode} (valid: {', '.join(_VALID_MODES)})", style=C_CYAN, ansi_code="36")
                continue
            cand = parts[1].strip()
            if cand not in _VALID_MODES:
                _print_info(f"Unknown mode '{cand}'. Choose from: {', '.join(_VALID_MODES)}", style=C_WARN, ansi_code="33")
                continue
            active_mode = cand
            _print_info(f"[mode] active_mode={active_mode}", style=C_OK, ansi_code="32")
            continue
        if low == "/cd" or low.startswith("/cd "):
            parts = line.split(None, 1)
            if len(parts) < 2 or not parts[1].strip():
                _print_info(f"workspace={current_ws}", style=C_CYAN, ansi_code="36")
                continue
            raw_target = parts[1].strip().strip('"').strip("'")
            target = (Path(current_ws) / raw_target).resolve() if not Path(raw_target).is_absolute() else Path(raw_target).resolve()
            if not target.is_dir():
                _print_error("cd error", f"Directory not found: {target}")
                continue
            current_ws = str(target)
            active_workspace = current_ws
            _print_info(f"[cd] workspace={current_ws}", style=C_OK, ansi_code="32")
            continue
        if low == "/tree" or low.startswith("/tree "):
            parts = line.split(None, 1)
            depth = 3
            if len(parts) > 1 and parts[1].strip():
                try:
                    depth = int(parts[1].strip())
                except ValueError:
                    _print_info("Usage: /tree [depth]", style=C_WARN, ansi_code="33")
                    continue
            _print_local_tree(current_ws, depth=depth)
            continue
        if low == "/view" or low.startswith("/view "):
            parts = line.split(None, 1)
            if len(parts) < 2 or not parts[1].strip():
                _print_info("Usage: /view <path> [start:end]", style=C_WARN, ansi_code="33")
                continue
            _print_view_file(current_ws, parts[1])
            continue
        if low == "/diff":
            _print_last_or_git_diff(current_ws, last_diff_holder[0])
            continue
        if low == "/attach":
            if not last_shell_output:
                _print_info("(no shell output to attach -- run !<command> first)", style=C_WARN, ansi_code="33")
            else:
                attach_next_shell = True
                _print_info("[attach] Last shell output will be attached to your next prompt.", style=C_OK, ansi_code="32")
            continue
        if low == "/new" or low.startswith("/new "):
            parts = line.split(None, 1)
            title = parts[1].strip() if len(parts) > 1 and parts[1].strip() else (Path(current_ws.rstrip("\\/")).name or "CLI Session")
            try:
                created = _create_session(gateway, current_ws, title)
                active_session = str(created.get("session_id") or "").strip() or None
                if created.get("workspace_root"):
                    current_ws = str(created["workspace_root"])
                    active_workspace = current_ws
                _print_info(f"[session {active_session}] created (workspace={current_ws})", style=C_OK, ansi_code="32")
            except Exception as exc:
                _print_error("new session error", exc)
            continue
        if low == "/sessions":
            _print_sessions(gateway, active_session)
            continue
        if low.startswith("/use"):
            parts = line.split(None, 1)
            if len(parts) < 2 or not parts[1].strip():
                _print_info("Usage: /use <session_id>", style=C_WARN, ansi_code="33")
                continue
            target_sid = parts[1].strip()
            detail = _use_session(gateway, target_sid)
            if detail is not None:
                active_session = str(detail.get("session_id") or target_sid)
                if detail.get("workspace_root"):
                    current_ws = str(detail["workspace_root"])
                    active_workspace = current_ws
            continue
        if low == "/revert":
            _revert_session(gateway, active_session)
            continue
        if low == "/files":
            _print_files(gateway, current_ws)
            continue
        if low == "/plan":
            if not last_plan:
                _print_info("(no plan recorded yet)", style=C_MUTED, ansi_code="2")
            else:
                _print_plan_panel(last_plan)
            continue
        if low == "/watchdog":
            _print_watchdog_status(gateway)
            continue
        if low == "/config" or low.startswith("/config "):
            parts = line.split(None, 1)
            sec_filter = parts[1].strip() if len(parts) > 1 and parts[1].strip() else None
            _print_config(gateway, section_filter=sec_filter)
            continue
        if low == "/preset" or low.startswith("/preset "):
            parts = line.split(None, 1)
            if len(parts) < 2 or not parts[1].strip():
                _print_info(f"Usage: /preset <name> (options: {', '.join(_PRESET_NAMES)})", style=C_WARN, ansi_code="33")
                continue
            _apply_preset(gateway, parts[1].strip())
            continue
        if low.startswith("/toggle"):
            parts = line.split()
            if len(parts) != 3:
                _print_info("Usage: /toggle <section.key> on|off", style=C_WARN, ansi_code="33")
                continue
            _toggle_config(gateway, parts[1].strip(), parts[2].strip())
            continue
        if low == "/vision" or low.startswith("/vision "):
            parts = line.split(None, 1)
            _handle_vision_cmd(gateway, parts[1] if len(parts) > 1 else "status")
            continue
        if low == "/voice" or low.startswith("/voice "):
            parts = line.split(None, 1)
            _handle_bool_patch_cmd(gateway, "voice", "voice_face", "tts_enabled", parts[1] if len(parts) > 1 else "")
            continue
        if low == "/face" or low.startswith("/face "):
            parts = line.split(None, 1)
            _handle_bool_patch_cmd(gateway, "face", "voice_face", "face_bridge_enabled", parts[1] if len(parts) > 1 else "")
            continue
        if low == "/local" or low.startswith("/local "):
            parts = line.split(None, 1)
            _handle_bool_patch_cmd(gateway, "local", "engine", "sovereign_local", parts[1] if len(parts) > 1 else "")
            continue
        if low == "/edge":
            _print_edge_telemetry(gateway)
            continue
        if low == "/agency" or low.startswith("/agency "):
            parts = line.split(None, 2)
            if len(parts) == 1:
                _handle_agency(gateway, tick=False)
            elif len(parts) == 2 and parts[1].lower() == "tick":
                _handle_agency(gateway, tick=True)
            elif len(parts) >= 3 and parts[1].lower() == "watch":
                watch_raw = line.split(None, 2)[2].strip().strip('"').strip("'")
                wpath = (Path(current_ws) / watch_raw).resolve() if not Path(watch_raw).is_absolute() else Path(watch_raw).resolve()
                _handle_agency(gateway, watch_dir=str(wpath))
            else:
                _print_info("Usage: /agency [tick|watch <dir>]", style=C_WARN, ansi_code="33")
            continue
        if low == "/diagnose" or low.startswith("/diagnose "):
            flags = set(low.split()[1:])
            unknown_flags = flags - {"--apply", "--yes", "--no-apply"}
            if unknown_flags:
                _print_info("Usage: /diagnose [--apply|--yes]", style=C_WARN, ansi_code="33")
                continue
            _run_diagnose(gateway, apply_profile=("--no-apply" not in flags), auto_yes=("--yes" in flags))
            continue
        if low.startswith("/escalate"):
            parts = low.split(None, 1)
            if len(parts) < 2:
                _print_info(f"escalate_on_stall={'on' if escalate_on_stall else 'off'}", style=C_CYAN, ansi_code="36")
            elif parts[1] in ("on", "true", "1"):
                escalate_on_stall = True
                _print_info("escalate_on_stall=on", style=C_OK, ansi_code="32")
            elif parts[1] in ("off", "false", "0"):
                escalate_on_stall = False
                _print_info("escalate_on_stall=off", style=C_MUTED, ansi_code="2")
            else:
                _print_info("Usage: /escalate on|off", style=C_WARN, ansi_code="33")
            continue
        if line.startswith("/"):
            bad_cmd = line.split()[0]
            _print_info(f"Unknown command '{bad_cmd}'. Type /help to see available commands.", style=C_WARN, ansi_code="33")
            continue

        user_prompt = line
        attached_block = ""
        if attach_next_shell or "@last_cmd" in user_prompt:
            if last_shell_output:
                attached_block = f"[Attached shell output]\n```\n{last_shell_output}\n```\n\n"
            user_prompt = re.sub(r"@last_cmd\b", "", user_prompt).strip() or "Analyze the attached command output."
            attach_next_shell = False

        ctx_prompt = (
            f"{attached_block}{user_prompt}"
            if active_session or not history
            else f"{attached_block}[Prior context: {' | '.join(history[-3:])}]\n{user_prompt}"
        )
        try:
            res = _execute_turn(
                ctx_prompt,
                gateway=gateway,
                workspace=current_ws,
                speaker=speaker,
                scope=scope,
                max_steps=max_steps,
                auto_approve=bool(session_flags.get("auto_approve")),
                auto_deny=auto_deny,
                escalate_on_stall=escalate_on_stall,
                session_id=active_session,
                last_plan=last_plan,
                mode=active_mode,
                session_flags=session_flags,
                last_diff_holder=last_diff_holder,
            )
            ans_text = str(res.get("answer") or "")
            if ans_text and not ans_text.startswith("File not found in workspace:"):
                safe_u = user_prompt[:80].replace("@", "")
                safe_a = ans_text[:80].replace("@", "")
                history.append(f"U: {safe_u} -> A: {safe_a}")
        except KeyboardInterrupt:
            _print_info("[turn cancelled] Returning to REPL.", style=C_WARN, ansi_code="33")
            continue
        except Exception as exc:
            _print_error("error", exc)
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Send plain-English tasks to Senik POST /run/async")
    parser.add_argument("prompt", nargs="*", help="Plain-English task or question")
    parser.add_argument("--gateway", default=DEFAULT_GATEWAY)
    parser.add_argument("--workspace", default=None)
    parser.add_argument("--speaker", default=None)
    parser.add_argument("--scope", default="repo_work")
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument("--mode", choices=_VALID_MODES, default=None, help="Execution mode hint")
    parser.add_argument("--repl", action="store_true", help="Interactive REPL mode")
    parser.add_argument("--auto-start", action="store_true", help="Spawn Gateway in background if offline and wait up to 20s")
    parser.add_argument("--auto-approve", action="store_true", help="Auto-approve gated commands (automated tests)")
    parser.add_argument("--auto-deny", action="store_true", help="Auto-deny gated commands (automated tests)")
    parser.add_argument("--escalate-on-stall", "--escalate", dest="escalate_on_stall", action="store_true", help="Escalate stalled tier2 runs to Max Local")
    parser.add_argument("--local-only", action="store_true", help="Enable sovereign local-only mode via PATCH /config")
    parser.add_argument("--session", default=None, help="Bind run to an existing session id")
    parser.add_argument("--new-session", action="store_true", help="Create a new session before running and print session_id")
    parser.add_argument("--json", action="store_true", help="Emit raw JSON result for single-turn execution")
    args = parser.parse_args(argv)

    if args.session and args.new_session:
        parser.error("use either --session or --new-session, not both")

    gateway = str(args.gateway).rstrip("/")
    active_session: Optional[str] = str(args.session).strip() if args.session else None
    active_workspace: Optional[str] = args.workspace
    escalate_on_stall: bool = bool(args.escalate_on_stall)
    active_mode: str = args.mode or "standard"

    gw_ready = _ensure_gateway_ready(gateway, auto_start=bool(args.auto_start))
    if not gw_ready and not args.repl:
        return 1

    if args.local_only:
        _apply_local_only(gateway)

    if args.new_session:
        prompt_hint = " ".join(args.prompt).strip()[:40]
        title = prompt_hint or (Path(active_workspace.rstrip("\\/")).name if active_workspace else "CLI Session")
        try:
            created = _create_session(gateway, active_workspace, title)
            active_session = str(created.get("session_id") or "").strip() or None
            if created.get("workspace_root") and not active_workspace:
                active_workspace = str(created["workspace_root"])
            if not args.json:
                _print_info(
                    f"[session {active_session}] created (workspace={active_workspace or 'default'})",
                    style=C_CYAN,
                    ansi_code="36",
                )
        except urllib.error.HTTPError as exc:
            _print_error("error", f"HTTP {exc.code}: {exc.read().decode('utf-8', errors='replace')[:300]}")
            return 1
        except Exception as exc:
            _print_error("error", exc)
            return 1

    if args.repl:
        return run_repl(
            gateway=gateway,
            active_workspace=active_workspace,
            active_session=active_session,
            speaker=args.speaker,
            scope=args.scope,
            max_steps=args.max_steps,
            auto_approve=args.auto_approve,
            auto_deny=args.auto_deny,
            escalate_on_stall=escalate_on_stall,
            active_mode=active_mode,
        )

    prompt = " ".join(args.prompt).strip()
    piped_stdin = _read_piped_stdin(_STDIN_PIPE_LIMIT_BYTES)
    if piped_stdin:
        if prompt:
            prompt = f"[Piped stdin context]\n```\n{piped_stdin}\n```\n\n{prompt}"
        else:
            prompt = piped_stdin
    if not prompt:
        parser.error("prompt is required unless --repl is set")
    try:
        res = _execute_turn(
            prompt,
            gateway=gateway,
            workspace=active_workspace,
            speaker=args.speaker,
            scope=args.scope,
            max_steps=args.max_steps,
            auto_approve=args.auto_approve,
            auto_deny=args.auto_deny,
            escalate_on_stall=escalate_on_stall,
            session_id=active_session,
            json_mode=bool(args.json),
            mode=active_mode if args.mode else None,
        )
    except KeyboardInterrupt:
        return 130
    except urllib.error.HTTPError as exc:
        _print_error("error", f"HTTP {exc.code}: {exc.read().decode('utf-8', errors='replace')[:300]}")
        return 1
    except Exception as exc:
        _print_error("error", exc)
        return 1
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
