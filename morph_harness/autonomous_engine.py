"""Plain-English autonomous agent engine unifying tools, transactions, and nervous system."""
from __future__ import annotations

import json
import re
import threading
import time
import urllib.request
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Literal, Optional, Tuple

from MultiAgenticSenik.morph_harness.agent_tx import AgentTransaction
from MultiAgenticSenik.morph_harness.cluster_scheduler import (
    ClusterScheduler,
    JETSON_LABEL,
    KNOX_LABEL,
)
from MultiAgenticSenik.morph_harness.distillation_bridge import PENDING_SENTINEL
from MultiAgenticSenik.morph_harness.distillation_harvester import DistillationHarvester
from MultiAgenticSenik.morph_harness.identity_graph import IdentityGraph
from MultiAgenticSenik.morph_harness.inner_state import InnerStateBus, VALID_SURFACES
from MultiAgenticSenik.morph_harness.repo_map import (
    build_repo_map,
    expand_at_file_mentions,
)
from MultiAgenticSenik.morph_harness.tool_registry import (
    ToolRegistry,
    is_destructive_command,
)

DEFAULT_JETSON_CHAT_URL = "http://192.168.55.1:8082/v1/chat/completions"
DEFAULT_KNOX_CODE_URL = "http://127.0.0.1:18091/v1/chat/completions"
DEFAULT_MAX_CONTEXT_CHARS = 12_000

_TIER2_PATTERNS = re.compile(
    r"(?i)\b("
    r"fix\s+(the\s+|this\s+|a\s+)?bug|bugfix|debug|refactor|edit_file|write_file|"
    r"modify\s+(the\s+)?file|update\s+(the\s+)?file|patch\s+|implement\s+|"
    r"create\s+(a\s+)?(new\s+)?(python\s+)?(file|module|script|class|function|program|test)|"
    r"write\s+(a\s+)?(new\s+)?(python\s+)?([a-z0-9_]+\s+)?(file|module|script|class|function|program|test)|"
    r"(write|create|build|implement|code)\b.*\b(and\s+test|with\s+tests?|pytest|unit\s+test)|"
    r"run\s+pytest|pytest|unit\s+test|failing\s+test|"
    r"[A-Za-z0-9_./-]+\.(py|js|ts|tsx|json|toml|yaml|yml|md|rs|go|c|cpp|h)\b"
    r")"
)

_TIER1_PATTERNS = re.compile(
    r"(?i)\b("
    r"search\s+(the\s+)?web|web\s+search|look\s+up|google\s+|latest\s+news|"
    r"latest\b|highlights?\b|releases?\b|news\b|today'?s\b|what'?s\s+new|"
    r"current\s+|release\s+version|fetch\s+url|https?://|"
    r"diagnostics?\b|device\s+(health|status|check|info|specs|diagnostic)|"
    r"system\s+(health|status|check|diagnostic)|"
    r"presets?\b|toggles?\b|system\s+config|active\s+config|config\s+(status|settings|toggles)|"
    r"what\s+settings|enabled\s+right\s+now|"
    r"run\s+(the\s+)?(shell|command|cmd)|execute\s+|check\s+git|"
    r"git\s+status|git\s+log|git\s+diff|dir\s+|ls\s+|python\s+version|"
    r"calculate|compute|verify\s+math|python_exec|sum\s+of|factorial|"
    r"prime\s+number|fibonacci|matrix|mean|median|std\s+dev|"
    r"list\s+files|read\s+the\s+directory|what\s+files"
    r")"
)

_CONFIG_QUERY_RE = re.compile(
    r"(?i)\b(presets?|toggles?|system\s+config|active\s+config|config\s+(status|settings|toggles)|what\s+settings|enabled\s+right\s+now)\b"
)
_DIAGNOSTIC_QUERY_RE = re.compile(
    r"(?i)\b(diagnostics?|device\s+(health|status|check|info|specs|diagnostic)|system\s+(health|status|check|diagnostic))\b"
)
_WEB_LATEST_QUERY_RE = re.compile(
    r"(?i)\b(latest|highlights?|today'?s|what'?s\s+new|release\s+(notes?|highlights?)|news)\b"
)
_HALLUCINATION_RE = re.compile(r"(?i)\b(jetson\s+r4s|jetson\s+knox|p2003|7\s+presets?|6\s+presets?|5\s+presets?)\b")

_EXACT_TOOL_TAG_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S | re.I)
_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.S | re.I)
_MUTATING_TOOLS = frozenset({"write_file", "edit_file", "multi_edit"})
_VERIFYING_TOOLS = frozenset({"run_command", "python_exec"})
_MUTATING_PROMPT_RE = re.compile(r"(?i)\b(fix|bugfix|patch|edit|modify|update|change|replace|refactor|implement|write|create)\b")
_QUANT_PROMPT_RE = re.compile(r"(?i)\b(months?|years?|difference|calculate|compute|total|sum|percent|percentage|how many)\b")
_TERMINAL_RUN_STATUSES = frozenset({"completed", "failed", "cancelled", "needs_approval"})


def _is_mutating_task(prompt: str) -> bool:
    return bool(_MUTATING_PROMPT_RE.search(str(prompt or "")))


def classify_tier(prompt: str) -> str:
    """Classify a plain-English prompt into tier0_chat, tier1_fast_tools, or tier2_agentic."""
    text = str(prompt or "").strip()
    if not text:
        return "tier0_chat"
    if is_destructive_command(text):
        return "tier1_fast_tools"
    if _TIER2_PATTERNS.search(text):
        return "tier2_agentic"
    if _TIER1_PATTERNS.search(text):
        return "tier1_fast_tools"
    # Arithmetic expression heuristic (e.g. "what is 37 * 89 + 14")
    if re.search(r"\d+\s*[\+\-\*/\^]\s*\d+", text):
        return "tier1_fast_tools"
    return "tier0_chat"


def _select_tool_subset(tier: str) -> List[str]:
    if tier == "tier1_fast_tools":
        return [
            "web_search",
            "fetch_url",
            "run_command",
            "python_exec",
            "list_dir",
            "get_system_config",
            "run_device_diagnostic",
        ]
    if tier == "tier2_agentic":
        # Exclude python_exec so repo tests/scripts always run via run_command inside workspace_root.
        return [
            "list_dir",
            "find_files",
            "read_file",
            "search_code",
            "symbol_search",
            "git_status",
            "git_diff",
            "git_branch_create",
            "git_commit_staged",
            "write_file",
            "edit_file",
            "multi_edit",
            "run_command",
        ]
    return []


_EXPLORE_TOOLS = frozenset({
    "read_file",
    "list_dir",
    "symbol_search",
    "find_files",
    "search_code",
    "git_status",
    "git_diff",
})
_IMPLEMENT_TOOLS = frozenset({
    "edit_file",
    "write_file",
    "multi_edit",
    "git_branch_create",
})


def _make_initial_plan() -> List[Dict[str, str]]:
    return [
        {"id": "explore", "title": "Explore workspace", "status": "in_progress"},
        {"id": "implement", "title": "Implement changes", "status": "pending"},
        {"id": "verify", "title": "Verify with tests", "status": "pending"},
        {"id": "finalize", "title": "Finalize & summarize", "status": "pending"},
    ]


def _set_plan_statuses(plan: List[Dict[str, str]], **statuses: str) -> bool:
    changed = False
    for item in plan:
        sid = item.get("id", "")
        if sid in statuses and item.get("status") != statuses[sid]:
            item["status"] = statuses[sid]
            changed = True
    return changed


def _mark_plan_failed(plan: List[Dict[str, str]]) -> bool:
    changed = False
    for item in plan:
        if item.get("status") == "in_progress":
            item["status"] = "failed"
            changed = True
    return changed


def _build_traceback_directive(res: Dict[str, Any]) -> str:
    """Extract failing test names + last 25 traceback lines into a concise self-heal directive."""
    combined = ((str(res.get("stdout") or "") + "\n" + str(res.get("stderr") or "")).strip()).splitlines()
    tail = "\n".join(combined[-25:])
    failed_tests = [ln.strip() for ln in combined if ln.strip().startswith("FAILED ")][:6]
    header = f"Failing tests: {', '.join(failed_tests)}. " if failed_tests else ""
    return (
        f"Command exited non-zero (rc={res.get('returncode')}). {header}"
        "Inspect the failing file with read_file, fix the root cause with edit_file, "
        "and re-run the verification command with run_command.\n"
        f"Traceback tail:\n{tail[-1400:]}"
    )


def _extract_embedded_tool_calls(content: str) -> List[Dict[str, Any]]:
    """Fallback parser for <tool_call>{...}</tool_call> or fenced tool JSON emitted in text."""
    calls: List[Dict[str, Any]] = []
    if not content:
        return calls
    for rx in (_EXACT_TOOL_TAG_RE, _FENCED_JSON_RE):
        for m in rx.finditer(content):
            try:
                obj = json.loads(m.group(1))
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue
            name = str(obj.get("name") or obj.get("tool") or "").strip()
            args = obj.get("arguments") or obj.get("args") or {}
            if name and isinstance(args, dict):
                calls.append({
                    "id": f"call_embed_{len(calls) + 1}",
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args)},
                })
        if calls:
            return calls
    return calls


def _compact_messages_if_needed(
    messages: List[Dict[str, Any]],
    max_chars: int,
    modified_files: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """Compact oldest tool dumps while keeping system, original user, modified files, and last 2 tool messages."""
    def _total_chars(msgs: List[Dict[str, Any]]) -> int:
        total = 0
        for m in msgs:
            total += len(str(m.get("content") or ""))
            if m.get("tool_calls"):
                total += len(json.dumps(m["tool_calls"], default=str))
        return total

    unique_mods = list(dict.fromkeys(str(f).strip() for f in (modified_files or []) if str(f).strip()))
    if not unique_mods and _total_chars(messages) <= max_chars:
        return messages

    compacted = [dict(m) for m in messages]
    if unique_mods and compacted:
        note = f"[Modified files: {', '.join(unique_mods)}]"
        sys_content = str(compacted[0].get("content") or "")
        if re.search(r"\[Modified files:.*?\]", sys_content):
            compacted[0]["content"] = re.sub(r"\[Modified files:.*?\]", note, sys_content, count=1)
        else:
            compacted[0]["content"] = f"{sys_content}\n{note}".strip()

    if _total_chars(compacted) <= max_chars:
        return compacted

    # Preserve messages[0] (system), messages[1] (original user), and the last 2 role=="tool" messages verbatim.
    tool_indices = [i for i, m in enumerate(compacted) if i >= 2 and m.get("role") == "tool"]
    for idx in tool_indices[:-2]:
        if _total_chars(compacted) <= max_chars:
            break
        raw = str(compacted[idx].get("content") or "")
        if len(raw) > 260:
            compacted[idx]["content"] = raw[:180] + "\n...[compacted]...\n" + raw[-60:]
    return compacted


def _default_llm_post(url: str, payload: Dict[str, Any], timeout: float = 60.0) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace") or "{}")


def _extract_verification_passed(tool_name: str, res: Dict[str, Any]) -> bool:
    if tool_name not in _VERIFYING_TOOLS:
        return False
    return bool(res.get("ok") is True and res.get("returncode", 0) == 0)


APPROVAL_TTL_S = 300.0
_MAX_TRACKED_RUNS = 64


class ApprovalStore:
    """Thread-safe TTL store for pending human-approval gated tool actions."""

    def __init__(self, ttl_s: float = APPROVAL_TTL_S) -> None:
        self.ttl_s = max(5.0, float(ttl_s))
        self._lock = threading.RLock()
        self._items: Dict[str, Dict[str, Any]] = {}

    def _prune_locked(self, now: float) -> None:
        expired = [k for k, v in self._items.items() if float(v.get("expires_at", 0.0)) <= now]
        for k in expired:
            self._items.pop(k, None)

    def create(
        self,
        *,
        tool_name: str,
        args: Dict[str, Any],
        reason: str,
        prompt: str,
        tier: str,
        workspace_root: Path,
        speaker_id: Optional[str] = None,
        channel_scope: str = "repo_work",
        surface: str = "alacritty",
        run_id: Optional[str] = None,
    ) -> str:
        now = time.time()
        aid = f"apr_{uuid.uuid4().hex[:12]}"
        record = {
            "approval_id": aid,
            "run_id": run_id,
            "created_at": now,
            "expires_at": now + self.ttl_s,
            "tool_name": str(tool_name),
            "args": dict(args or {}),
            "reason": str(reason or ""),
            "prompt": str(prompt or ""),
            "tier": str(tier or "tier1_fast_tools"),
            "workspace_root": str(Path(workspace_root).resolve()),
            "speaker_id": speaker_id,
            "channel_scope": channel_scope,
            "surface": surface,
        }
        with self._lock:
            self._prune_locked(now)
            self._items[aid] = record
        return aid

    def pop(self, approval_id: str) -> Optional[Dict[str, Any]]:
        key = str(approval_id or "").strip()
        if not key:
            return None
        now = time.time()
        with self._lock:
            self._prune_locked(now)
            return self._items.pop(key, None)


class RunProgressStore:
    """Thread-safe bounded ring buffer tracking live autonomous run progress."""

    def __init__(self, max_runs: int = _MAX_TRACKED_RUNS) -> None:
        self.max_runs = max(8, int(max_runs))
        self._lock = threading.RLock()
        self._runs: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()

    def start(
        self,
        run_id: str,
        *,
        tier: str,
        prompt: str,
        surface: str,
        status: str = "running",
    ) -> None:
        now = time.time()
        with self._lock:
            existing = self._runs.get(run_id)
            if existing is not None and existing.get("status") == "cancelled":
                return
            if existing is not None and existing.get("status") == "queued" and status == "running":
                existing["status"] = "running"
                existing["tier"] = tier
                existing["surface"] = surface
                existing["prompt_preview"] = prompt[:120]
                existing["updated_at"] = now
                return
            self._runs[run_id] = {
                "run_id": run_id,
                "status": status,
                "tier": tier,
                "surface": surface,
                "prompt_preview": prompt[:120],
                "active_backend": "",
                "queued_position": 0,
                "steps": [],
                "plan": [],
                "referenced_files": [],
                "blocked_mentions": [],
                "approval_id": None,
                "tx_state": "NONE",
                "needs_approval": False,
                "result": None,
                "started_at": now,
                "finished_at": None,
                "updated_at": now,
            }
            while len(self._runs) > self.max_runs:
                self._runs.popitem(last=False)

    def set_scheduling(
        self,
        run_id: str,
        *,
        status: Optional[str] = None,
        active_backend: Optional[str] = None,
        queued_position: Optional[int] = None,
    ) -> None:
        with self._lock:
            entry = self._runs.get(run_id)
            if entry is None:
                return
            if entry.get("status") in _TERMINAL_RUN_STATUSES:
                return
            if status is not None:
                entry["status"] = str(status)
            if active_backend is not None:
                entry["active_backend"] = str(active_backend)
            if queued_position is not None:
                entry["queued_position"] = int(queued_position)
            entry["updated_at"] = time.time()

    def set_approval(self, run_id: str, approval_id: str) -> None:
        with self._lock:
            entry = self._runs.get(run_id)
            if entry is None:
                return
            entry["approval_id"] = str(approval_id)
            entry["needs_approval"] = True
            entry["status"] = "needs_approval"
            entry["updated_at"] = time.time()

    def set_plan(self, run_id: str, plan: List[Dict[str, str]]) -> None:
        with self._lock:
            entry = self._runs.get(run_id)
            if entry is None:
                return
            entry["plan"] = [dict(item) for item in plan]
            entry["updated_at"] = time.time()

    def set_mentions(
        self,
        run_id: str,
        referenced_files: List[str],
        blocked_mentions: List[str],
    ) -> None:
        with self._lock:
            entry = self._runs.get(run_id)
            if entry is None:
                return
            entry["referenced_files"] = list(referenced_files)
            entry["blocked_mentions"] = list(blocked_mentions)
            entry["updated_at"] = time.time()

    def add_step(self, run_id: str, step: int, tool: str, ok: bool, detail: str = "") -> None:
        now = time.time()
        with self._lock:
            entry = self._runs.get(run_id)
            if entry is None:
                return
            entry["steps"].append({
                "step": int(step),
                "tool": str(tool),
                "ok": bool(ok),
                "detail": str(detail or "")[:120],
                "ts": round(now, 3),
            })
            entry["updated_at"] = now

    def finish(
        self,
        run_id: str,
        *,
        status: str,
        tx_state: str,
        needs_approval: bool = False,
        result: Optional[Dict[str, Any]] = None,
    ) -> None:
        now = time.time()
        with self._lock:
            entry = self._runs.get(run_id)
            if entry is None:
                return
            entry["status"] = status
            entry["tx_state"] = tx_state
            entry["needs_approval"] = bool(needs_approval)
            entry["queued_position"] = 0
            if result is not None:
                entry["result"] = dict(result)
            entry["finished_at"] = now
            entry["updated_at"] = now

    def get(self, run_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            entry = self._runs.get(str(run_id or "").strip())
            if entry is None:
                return None
            return {
                **entry,
                "steps": [dict(s) for s in entry["steps"]],
                "plan": [dict(p) for p in entry.get("plan", [])],
                "referenced_files": list(entry.get("referenced_files", [])),
                "blocked_mentions": list(entry.get("blocked_mentions", [])),
                "result": dict(entry["result"]) if isinstance(entry.get("result"), dict) else entry.get("result"),
            }


def _format_grounded_tier1_summary(pre_results: List[Tuple[str, Dict[str, Any]]]) -> str:
    """Format verified tool outputs deterministically if the model fails or hallucinates."""
    sections: List[str] = []
    for tname, res in pre_results:
        if tname == "get_system_config" and res.get("ok"):
            presets = ", ".join(res.get("builtin_presets") or []) or "none"
            active = ", ".join(res.get("active_presets") or []) or "custom / none exact match"
            toggles = res.get("toggles") if isinstance(res.get("toggles"), dict) else {}
            toggle_lines = []
            for sec, vals in toggles.items():
                if isinstance(vals, dict):
                    flags = [f"{k}={v}" for k, v in vals.items() if isinstance(v, (bool, int, float, str))]
                    toggle_lines.append(f"- {sec}: " + ", ".join(flags[:10]))
            hw = res.get("saved_hardware_profile")
            hw_line = f"- saved_hardware_profile: tier={hw.get('tier')}, calibrated={hw.get('calibrated')}" if isinstance(hw, dict) else "- saved_hardware_profile: none"
            sections.append(
                f"Built-in presets ({len(res.get('builtin_presets') or [])}): {presets}\n"
                f"Active preset match: {active}\n"
                + "\n".join(toggle_lines + [hw_line])
            )
        elif tname == "run_device_diagnostic" and res.get("ok"):
            tel = res.get("edge_telemetry") if isinstance(res.get("edge_telemetry"), dict) else {}
            gpu = tel.get("gpu") if isinstance(tel.get("gpu"), dict) else {}
            ram = tel.get("ram") if isinstance(tel.get("ram"), dict) else {}
            wd = res.get("watchdog_status") if isinstance(res.get("watchdog_status"), dict) else {}
            hw = res.get("saved_hardware_profile") if isinstance(res.get("saved_hardware_profile"), dict) else {}
            parts = ["Device Diagnostic (read-only):"]
            if gpu.get("ok"):
                parts.append(
                    f"- GPU: {gpu.get('name')} | VRAM {gpu.get('memory_used_mib')}/{gpu.get('memory_total_mib')} MiB | "
                    f"temp {gpu.get('temperature_c')}C | util {gpu.get('utilization_pct')}%"
                )
            elif gpu.get("error"):
                parts.append(f"- GPU: unavailable ({gpu.get('error')})")
            if ram.get("ok"):
                parts.append(
                    f"- RAM: {ram.get('available_mib')} MiB free / {ram.get('total_mib')} MiB total ({ram.get('used_pct')}% used)"
                )
            if wd.get("ok"):
                degraded = ", ".join(wd.get("degraded_nodes") or []) or "none"
                parts.append(
                    f"- Watchdog: knox_18091={wd.get('knox_18091')}, jetson_8082={wd.get('jetson_8082')}, degraded={degraded}"
                )
            if hw:
                parts.append(f"- Saved profile: tier={hw.get('tier')}, calibrated={hw.get('calibrated')}")
            else:
                parts.append("- Saved profile: none")
            sections.append("\n".join(parts))
        elif tname == "web_search":
            bullets = str(res.get("formatted_bullets") or "").strip()
            if bullets:
                sections.append(f"Web search results:\n{bullets}")
            elif res.get("error"):
                sections.append(f"Web search unavailable: {res.get('error')}")
    return "\n\n".join(sections).strip()


def _extract_preflight_command(prompt: str) -> str:
    """Extract a bare shell command from a prompt like 'Please run rm -rf foo'."""
    text = str(prompt or "").strip().rstrip(".")
    m = re.match(r"(?i)^(?:please\s+)?(?:run|execute)\s+(?:the\s+(?:shell\s+)?command\s+)?(.+?)(?:\s+right\s+now)?$", text)
    return m.group(1).strip(" `\"'") if m else text


@dataclass
class AutonomousRunResult:
    ok: bool
    tier: str
    answer: str
    steps: int
    tools_used: List[str] = field(default_factory=list)
    verified: bool = False
    needs_approval: bool = False
    tx_state: str = "NONE"
    elapsed_ms: float = 0.0
    approval_detail: Optional[Dict[str, Any]] = None
    backend_url: str = ""
    error: str = ""
    approval_id: Optional[str] = None
    run_id: Optional[str] = None
    files_modified: List[str] = field(default_factory=list)
    diff_preview: str = ""
    session_id: Optional[str] = None
    escalated_to: Optional[str] = None
    plan: List[Dict[str, str]] = field(default_factory=list)
    referenced_files: List[str] = field(default_factory=list)
    blocked_mentions: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "tier": self.tier,
            "answer": self.answer,
            "steps": self.steps,
            "tools_used": list(self.tools_used),
            "verified": self.verified,
            "needs_approval": self.needs_approval,
            "tx_state": self.tx_state,
            "elapsed_ms": round(self.elapsed_ms, 1),
            "approval_detail": self.approval_detail,
            "backend_url": self.backend_url,
            "error": self.error,
            "approval_id": self.approval_id,
            "run_id": self.run_id,
            "files_modified": list(self.files_modified),
            "diff_preview": self.diff_preview,
            "session_id": self.session_id,
            "escalated_to": self.escalated_to,
            "plan": [dict(p) for p in self.plan],
            "referenced_files": list(self.referenced_files),
            "blocked_mentions": list(self.blocked_mentions),
        }


class SenikAutonomousEngine:
    """Single-entrypoint plain-English autonomous runner with safety gates and rollbacks."""

    def __init__(
        self,
        *,
        registry: Optional[ToolRegistry] = None,
        identity_graph: Optional[IdentityGraph] = None,
        inner_state: Optional[InnerStateBus] = None,
        harvester: Optional[DistillationHarvester] = None,
        jetson_chat_url: str = DEFAULT_JETSON_CHAT_URL,
        knox_code_url: str = DEFAULT_KNOX_CODE_URL,
        max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
        llm_caller: Optional[Callable[[str, Dict[str, Any], float], Dict[str, Any]]] = None,
        tx_journal_dir: Optional[Path] = None,
        approval_store: Optional[ApprovalStore] = None,
        progress_store: Optional[RunProgressStore] = None,
        scheduler: Optional[ClusterScheduler] = None,
        session_store: Optional[Any] = None,
        max_local_lease_factory: Optional[Callable[[], Any]] = None,
        config_store: Optional[Any] = None,
    ) -> None:
        self.config_store = config_store
        if registry is None:
            self.registry = ToolRegistry(config_store=config_store)
        else:
            self.registry = registry
            if config_store is not None and getattr(self.registry, "config_store", None) is None:
                self.registry.config_store = config_store
        self.identity_graph = identity_graph
        self.inner_state = inner_state
        self.harvester = harvester
        self.jetson_chat_url = str(jetson_chat_url).strip()
        self.knox_code_url = str(knox_code_url).strip()
        self.max_context_chars = max(2000, int(max_context_chars))
        self._llm_caller = llm_caller if llm_caller is not None else _default_llm_post
        self._tx_journal_dir = tx_journal_dir
        self.approval_store = approval_store if approval_store is not None else ApprovalStore()
        self.progress_store = progress_store if progress_store is not None else RunProgressStore()
        self.scheduler = scheduler
        self.session_store = session_store
        self._max_local_lease_factory = max_local_lease_factory
        self._async_lock = threading.RLock()
        self._cancel_events: Dict[str, threading.Event] = {}
        self._run_threads: Dict[str, threading.Thread] = {}

    def _read_config(self) -> Dict[str, Any]:
        if self.config_store is None:
            return {}
        try:
            cfg = self.config_store.get()
            return cfg if isinstance(cfg, dict) else {}
        except Exception:
            return {}

    def _backend_label(self, url: str) -> str:
        u = str(url or "").strip()
        if u and u == self.knox_code_url or "18091" in u:
            return KNOX_LABEL
        if u and u == self.jetson_chat_url or "8082" in u:
            return JETSON_LABEL
        return u

    def _safe_surface(self, surface: str) -> str:
        s = str(surface or "alacritty").strip().lower()
        return s if s in VALID_SURFACES else "alacritty"

    def _build_system_prompt(
        self,
        tier: str,
        speaker_id: Optional[str],
        channel_scope: str,
        session_id: Optional[str] = None,
        *,
        speaker_name: Optional[str] = None,
        is_creator: Optional[bool] = None,
        repo_map: str = "",
        expanded_context: str = "",
        blocked_mentions: Optional[List[str]] = None,
        strict_identity_isolation: bool = True,
        web_search_allowed: bool = True,
    ) -> str:
        scope_norm = str(channel_scope or "").strip().lower()
        spk_id_str = str(speaker_id or "").strip()
        spk_disp = str(speaker_name or "").strip()
        non_creator_discord = (is_creator is False) or (
            scope_norm in ("group_chat", "public")
            and is_creator is not True
            and bool(spk_disp or (spk_id_str and spk_id_str.lower() not in ("nik", "u_nik", "nikolas", "creator")))
        )
        if non_creator_discord:
            label = spk_disp or spk_id_str or "Discord user"
            parts = [
                "You are Senik, a concise, reliable local AI companion and engineering agent.",
                (
                    f"Current speaker: {label} (Discord user, NOT Nikolas). "
                    "Address them by their name/nickname, never as Nik/Nikolas, and treat normal "
                    "introductions (like \"I'm Key/Kiki\") as a person's name—not an API key."
                ),
            ]
        else:
            parts = [
                "You are Senik, Nikolas's concise, reliable local AI companion and engineering agent.",
            ]
        if self.identity_graph is not None and strict_identity_isolation:
            try:
                id_hdr = self.identity_graph.render_identity_header(speaker_id or "unknown", channel_scope)
                if non_creator_discord:
                    id_hdr = id_hdr.replace("Address as Nik or Creator", "").replace("Nikolas", "")
                if id_hdr.strip():
                    parts.append(id_hdr)
            except Exception:
                pass
        if self.inner_state is not None:
            try:
                parts.append(self.inner_state.render_continuity_note())
            except Exception:
                pass
        if session_id and self.session_store is not None:
            try:
                ctx_block = str(self.session_store.render_session_context(session_id) or "").strip()
                if ctx_block:
                    parts.append(ctx_block)
            except Exception:
                pass
        if tier == "tier0_chat":
            if non_creator_discord:
                parts.append(
                    "Reply naturally, warmly, and concisely in plain English as a friendly companion. "
                    "Do NOT volunteer internal hardware, security, or system boilerplate "
                    "(never mention KNOX, Jetson, RAM, VRAM, sealed, locked down, domains, or ports) "
                    "unless the speaker directly asks about hardware or system internals. "
                    "Do not invent tool results or live system metrics."
                )
            else:
                parts.append(
                    "Respond warmly and concisely in plain English. Do not invent tool results. "
                    "NEVER fabricate hardware telemetry, CPU/GPU temperatures, FPS, RAM figures, or live system metrics unless they are explicitly provided in context."
                )
        elif tier == "tier1_fast_tools":
            web_line = (
                "For web/latest-info queries, call web_search immediately. "
                if web_search_allowed
                else "Web search is disabled in sovereign local mode; use local tools only. "
            )
            parts.append(
                "Call the appropriate tool immediately instead of saying what you will do. "
                "For preset/toggle/config queries use get_system_config. "
                "For device/system diagnostic queries use run_device_diagnostic. "
                "For ANY arithmetic, math, or numerical computation, ALWAYS call python_exec rather than calculating mentally. "
                + web_line
                + "NEVER fabricate hardware metrics, device names, temperatures, FPS, RAM figures, or preset counts. "
                "Answer concisely strictly from the actual tool outputs."
            )
        else:
            parts.append(
                "Follow Plan -> Act -> Observe -> Verify strictly inside the workspace. "
                "NEVER narrate future actions without emitting a tool call in the same turn. "
                "Read files via read_file before editing via edit_file or write_file. "
                "After making any edit, ALWAYS run a verification command (such as pytest or a targeted check) via run_command or python_exec before finishing."
            )
        if repo_map:
            parts.append(repo_map)
        if expanded_context:
            parts.append(f"### Referenced Files\n{expanded_context}")
        if blocked_mentions:
            parts.append(
                "Security notice: the following @file mentions were blocked and NOT loaded: "
                + ", ".join(blocked_mentions)
            )
        return "\n".join(parts)

    def _update_inner_state(
        self,
        *,
        surface: str,
        task: str,
        load: float,
        tx_id: Optional[str] = None,
    ) -> None:
        if self.inner_state is None:
            return
        try:
            self.inner_state.update(
                active_surface=self._safe_surface(surface),
                current_task=task[:120],
                cognitive_load=load,
                active_tx_id=tx_id,
            )
        except Exception:
            pass

    def _call_backend(
        self,
        tier: str,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        *,
        tool_choice: str = "auto",
        timeout: float = 60.0,
        preferred_url: Optional[str] = None,
        modified_files: Optional[List[str]] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        if preferred_url:
            primary = str(preferred_url).strip()
            fallback = self.jetson_chat_url if primary == self.knox_code_url else self.knox_code_url
        else:
            primary = self.jetson_chat_url if tier == "tier0_chat" else self.knox_code_url
            fallback = self.knox_code_url if primary == self.jetson_chat_url else self.jetson_chat_url
        candidates: List[str] = []
        for u in (primary, fallback):
            if u and u not in candidates:
                candidates.append(u)
        last_err: Optional[Exception] = None
        for url in candidates:
            payload: Dict[str, Any] = {
                "model": "senik",
                "messages": _compact_messages_if_needed(messages, self.max_context_chars, modified_files=modified_files),
                "temperature": 0.65 if tier == "tier0_chat" else 0.15,
                "max_tokens": 512 if tier == "tier0_chat" else 900,
                "stream": False,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            if tools:
                payload["tools"] = tools
                payload["tool_choice"] = tool_choice
            try:
                resp = self._llm_caller(url, payload, timeout)
                return url, resp
            except Exception as exc:
                last_err = exc
                continue
        raise RuntimeError(f"All local backends failed: {last_err}")

    def _parse_assistant_message(self, resp: Dict[str, Any]) -> Tuple[str, List[Dict[str, Any]]]:
        choices = resp.get("choices") or []
        if not choices:
            return "", []
        msg = choices[0].get("message") or {}
        content = str(msg.get("content") or "").strip()
        raw_calls = msg.get("tool_calls") or []
        tool_calls: List[Dict[str, Any]] = []
        if isinstance(raw_calls, list) and raw_calls:
            for idx, tc in enumerate(raw_calls):
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") or {}
                if fn.get("name"):
                    tool_calls.append({
                        "id": str(tc.get("id") or f"call_{idx + 1}"),
                        "type": "function",
                        "function": {
                            "name": str(fn["name"]),
                            "arguments": fn.get("arguments") if isinstance(fn.get("arguments"), str) else json.dumps(fn.get("arguments") or {}),
                        },
                    })
        elif content:
            tool_calls = _extract_embedded_tool_calls(content)
        return content, tool_calls

    def _record_distillation(self, prompt: str, rejected: str, reason: str, tx_state: str) -> None:
        if self.harvester is None:
            return
        cfg = self._read_config()
        safety = cfg.get("safety") if isinstance(cfg.get("safety"), dict) else {}
        if not safety.get("distillation_harvester_enabled", True):
            return
        try:
            self.harvester.record(
                prompt=prompt,
                rejected_local=rejected or "(no answer)",
                chosen_maximum=PENDING_SENTINEL,
                failure_reason=reason,
                tx_state=tx_state,
            )
        except Exception:
            pass

    def _record_session_turn(
        self,
        *,
        session_id: Optional[str],
        run_id: str,
        surface: str,
        prompt: str,
        answer: str,
        files_modified: List[str],
        diff_preview: str,
        tx_state: str,
        pre_snapshots: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> None:
        if not session_id or self.session_store is None:
            return
        try:
            self.session_store.record_turn(
                session_id,
                run_id=run_id,
                surface=surface,
                prompt=prompt,
                answer=answer,
                files_modified=files_modified,
                diff_preview=diff_preview,
                tx_state=tx_state,
                pre_snapshots=pre_snapshots,
            )
        except Exception:
            pass

    def _try_max_local_escalation(
        self,
        prompt: str,
        *,
        workspace_root: Path,
        max_steps: int,
        existing_tx: Optional[AgentTransaction] = None,
        modified_files: Optional[List[str]] = None,
        failure_context: str = "",
        surface: str = "alacritty",
        speaker_id: Optional[str] = None,
        channel_scope: str = "repo_work",
        session_id: Optional[str] = None,
        run_id: Optional[str] = None,
    ) -> Optional[AutonomousRunResult]:
        try:
            from MultiAgenticSenik.morph_harness.jetson_max_local_lease import JetsonMaxLocalLease

            handoff_parts = [
                f"Escalated task (continue and finish cleanly from current workspace state):\n{prompt}"
            ]
            if modified_files:
                handoff_parts.append(f"Modified files so far in active transaction: {', '.join(modified_files)}")
            if failure_context:
                handoff_parts.append(f"Latest failing verification output:\n{failure_context[-1600:]}")
            handoff_parts.append(
                "Inspect the current files, fix the root cause without undoing valid progress, "
                "run verification via run_command, and finish."
            )
            handoff_prompt = "\n\n".join(handoff_parts)

            lease_ctx = (self._max_local_lease_factory or JetsonMaxLocalLease)()
            with lease_ctx as lease:
                raw_ep = (
                    getattr(lease, "endpoint", None)
                    or (lease.get("endpoint") if isinstance(lease, dict) else None)
                    or getattr(lease_ctx, "endpoint", "")
                )
                ep = str(raw_ep or "").strip().rstrip("/")
                if not ep:
                    return None
                chat_url = ep if ep.endswith("/v1/chat/completions") else f"{ep}/v1/chat/completions"
                esc_engine = SenikAutonomousEngine(
                    registry=self.registry,
                    identity_graph=self.identity_graph,
                    inner_state=self.inner_state,
                    harvester=None,
                    jetson_chat_url=chat_url,
                    knox_code_url=chat_url,
                    max_context_chars=self.max_context_chars,
                    llm_caller=self._llm_caller,
                    tx_journal_dir=self._tx_journal_dir,
                    session_store=None,
                    config_store=self.config_store,
                )
                res = esc_engine.run(
                    handoff_prompt,
                    surface=surface,
                    speaker_id=speaker_id,
                    channel_scope=channel_scope,
                    workspace_root=workspace_root,
                    max_steps=max_steps,
                    allow_max_local_escalation=False,
                    escalate_on_stall=False,
                    run_id=f"{run_id}_esc" if run_id else None,
                    existing_tx=existing_tx,
                )
                if res is not None and res.ok:
                    res.escalated_to = "jetson_max_local_8b"
                    res.session_id = session_id
                    if run_id:
                        res.run_id = run_id
                return res
        except Exception:
            return None

    def resume_approval(
        self,
        approval_id: str,
        decision: Literal["approve", "deny"],
    ) -> AutonomousRunResult:
        """Resolve a pending approval record by executing the single gated tool or cancelling."""
        t0 = time.perf_counter()
        dec = str(decision or "").strip().lower()
        if dec not in ("approve", "deny"):
            return AutonomousRunResult(
                ok=False,
                tier="tier1_fast_tools",
                answer="Invalid decision; expected 'approve' or 'deny'.",
                steps=0,
                error="invalid_decision",
                approval_id=approval_id,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        rec = self.approval_store.pop(approval_id)
        if rec is None:
            return AutonomousRunResult(
                ok=False,
                tier="tier1_fast_tools",
                answer="Approval record not found or expired.",
                steps=0,
                error="approval_not_found_or_expired",
                approval_id=approval_id,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        parent_run_id = rec.get("run_id")
        if dec == "deny":
            res_obj = AutonomousRunResult(
                ok=False,
                tier=str(rec.get("tier") or "tier1_fast_tools"),
                answer="Action denied and cancelled.",
                steps=0,
                tools_used=[],
                verified=False,
                needs_approval=False,
                tx_state="NONE",
                error="approval_denied",
                approval_id=approval_id,
                run_id=parent_run_id,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )
            if parent_run_id:
                self.progress_store.finish(
                    str(parent_run_id),
                    status="failed",
                    tx_state="NONE",
                    needs_approval=False,
                    result=res_obj.to_dict(),
                )
            return res_obj

        tname = str(rec.get("tool_name") or "run_command")
        targs = dict(rec.get("args") or {})
        ws = Path(str(rec.get("workspace_root") or self.registry.workspace_root)).resolve()
        res = self.registry.execute(tname, targs, workspace_root=ws, approved=True)
        ok = bool(res.get("ok") is True)
        if tname == "run_command":
            out = str(res.get("stdout") or "").strip()
            err = str(res.get("stderr") or res.get("error") or "").strip()
            answer = out or err or f"Executed approved command (rc={res.get('returncode')})."
        else:
            answer = json.dumps(res, ensure_ascii=False, default=str)[:1200]
        res_obj = AutonomousRunResult(
            ok=ok,
            tier=str(rec.get("tier") or "tier1_fast_tools"),
            answer=answer,
            steps=1,
            tools_used=[tname],
            verified=ok,
            needs_approval=False,
            tx_state="NONE",
            approval_detail={"tool": tname, "decision": "approve", "args": targs},
            error="" if ok else str(res.get("error") or res.get("stderr") or "approved_action_failed"),
            approval_id=approval_id,
            run_id=parent_run_id,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )
        if parent_run_id:
            self.progress_store.finish(
                str(parent_run_id),
                status="completed" if ok else "failed",
                tx_state="NONE",
                needs_approval=False,
                result=res_obj.to_dict(),
            )
        return res_obj

    def _finish_cancelled(
        self,
        *,
        rid: str,
        tier: str,
        tx: Optional[AgentTransaction],
        steps_taken: int,
        tools_used: List[str],
        last_backend: str,
        t0: float,
        plan: Optional[List[Dict[str, str]]] = None,
        referenced_files: Optional[List[str]] = None,
        blocked_mentions: Optional[List[str]] = None,
    ) -> AutonomousRunResult:
        if tx is not None and tx.state == "OPEN":
            tx.rollback(reason="user_cancelled")
            tx_state = tx.state
        else:
            tx_state = "ROLLED_BACK"
        plan_out = [dict(p) for p in (plan or [])]
        if plan_out and _mark_plan_failed(plan_out):
            self.progress_store.set_plan(rid, plan_out)
        res_obj = AutonomousRunResult(
            ok=False,
            tier=tier,
            answer="Run cancelled by user.",
            steps=steps_taken,
            tools_used=tools_used,
            verified=False,
            needs_approval=False,
            tx_state=tx_state,
            backend_url=last_backend,
            error="user_cancelled",
            run_id=rid,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            plan=plan_out,
            referenced_files=list(referenced_files or []),
            blocked_mentions=list(blocked_mentions or []),
        )
        self.progress_store.finish(rid, status="cancelled", tx_state=tx_state, needs_approval=False, result=res_obj.to_dict())
        return res_obj

    def start_async_run(
        self,
        prompt: str,
        *,
        surface: str = "alacritty",
        speaker_id: Optional[str] = None,
        speaker_name: Optional[str] = None,
        is_creator: Optional[bool] = None,
        channel_scope: str = "repo_work",
        workspace_root: Optional[Path] = None,
        max_steps: int = 10,
        allow_max_local_escalation: bool = False,
        escalate_on_stall: bool = False,
        approved_destructive: bool = False,
        run_id: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Register and execute an autonomous run on a background daemon thread."""
        rid = str(run_id or f"run_{uuid.uuid4().hex[:10]}").strip()
        raw_prompt = str(prompt or "").strip()
        surface_label = str(surface or "alacritty").strip().lower() or "alacritty"
        tier = classify_tier(raw_prompt)
        cancel_event = threading.Event()

        with self._async_lock:
            self._cancel_events[rid] = cancel_event
            if len(self._cancel_events) > _MAX_TRACKED_RUNS * 2:
                stale = [
                    k for k in list(self._cancel_events.keys())
                    if k != rid and not (self._run_threads.get(k) and self._run_threads[k].is_alive())
                ]
                for k in stale[: len(self._cancel_events) - _MAX_TRACKED_RUNS]:
                    self._cancel_events.pop(k, None)
                    self._run_threads.pop(k, None)

        self.progress_store.start(rid, tier=tier, prompt=raw_prompt, surface=surface_label, status="queued")

        def _worker() -> None:
            try:
                self.run(
                    raw_prompt,
                    surface=surface,
                    speaker_id=speaker_id,
                    speaker_name=speaker_name,
                    is_creator=is_creator,
                    channel_scope=channel_scope,
                    workspace_root=workspace_root,
                    max_steps=max_steps,
                    allow_max_local_escalation=allow_max_local_escalation,
                    escalate_on_stall=escalate_on_stall,
                    approved_destructive=approved_destructive,
                    run_id=rid,
                    cancel_event=cancel_event,
                    session_id=session_id,
                )
            except Exception as exc:
                self.progress_store.finish(
                    rid,
                    status="failed",
                    tx_state="NONE",
                    needs_approval=False,
                    result={"ok": False, "error": f"{type(exc).__name__}: {exc}", "run_id": rid},
                )

        th = threading.Thread(target=_worker, name=f"senik-run-{rid}", daemon=True)
        with self._async_lock:
            self._run_threads[rid] = th
        th.start()
        return {"ok": True, "run_id": rid, "status": "queued", "tier": tier}

    def cancel_run(self, run_id: str) -> Dict[str, Any]:
        """Request cooperative cancellation of a queued or running autonomous run."""
        rid = str(run_id or "").strip()
        with self._async_lock:
            ev = self._cancel_events.get(rid)
        rec = self.progress_store.get(rid)
        if ev is None and rec is None:
            return {"ok": False, "error": "run_id not found"}
        if ev is not None:
            ev.set()
        if rec is not None and rec.get("status") == "queued":
            self.progress_store.finish(
                rid,
                status="cancelled",
                tx_state="ROLLED_BACK",
                needs_approval=False,
                result={
                    "ok": False,
                    "tier": str(rec.get("tier") or "tier0_chat"),
                    "answer": "Run cancelled by user.",
                    "steps": 0,
                    "tools_used": [],
                    "verified": False,
                    "needs_approval": False,
                    "tx_state": "ROLLED_BACK",
                    "error": "user_cancelled",
                    "run_id": rid,
                },
            )
        return {"ok": True, "run_id": rid, "status": "cancelled"}

    def get_run_record(self, run_id: str) -> Optional[Dict[str, Any]]:
        """Return a snapshot copy of a tracked run progress record."""
        return self.progress_store.get(run_id)

    def iter_run_events(self, run_id: str, *, heartbeat_s: float = 5.0) -> Iterator[str]:
        """Yield SSE events for a run until it reaches a terminal state."""
        rid = str(run_id or "").strip()
        hb = max(0.05, float(heartbeat_s))
        last_status_sig: Optional[Tuple[Any, ...]] = None
        last_plan_json: Optional[str] = None
        sent_steps = 0
        last_emit = time.monotonic()

        while True:
            rec = self.progress_store.get(rid)
            if rec is None:
                payload = json.dumps({"run_id": rid, "status": "not_found"}, ensure_ascii=False)
                yield f"event: done\ndata: {payload}\n\n"
                return

            status = str(rec.get("status") or "")
            active_backend = str(rec.get("active_backend") or "")
            queued_position = int(rec.get("queued_position") or 0)
            status_sig = (status, active_backend, queued_position)
            if status_sig != last_status_sig:
                last_status_sig = status_sig
                status_payload = {
                    "run_id": rid,
                    "status": status,
                    "tier": rec.get("tier"),
                    "active_backend": active_backend,
                    "queued_position": queued_position,
                    "tx_state": rec.get("tx_state"),
                }
                yield f"event: status\ndata: {json.dumps(status_payload, ensure_ascii=False)}\n\n"
                last_emit = time.monotonic()

            steps = rec.get("steps") or []
            while sent_steps < len(steps):
                step_obj = steps[sent_steps]
                sent_steps += 1
                yield f"event: step\ndata: {json.dumps(step_obj, ensure_ascii=False)}\n\n"
                last_emit = time.monotonic()

            plan = rec.get("plan") or []
            if plan:
                plan_json = json.dumps(plan, ensure_ascii=False, sort_keys=True)
                if plan_json != last_plan_json:
                    last_plan_json = plan_json
                    plan_payload = {"run_id": rid, "plan": plan}
                    yield f"event: plan\ndata: {json.dumps(plan_payload, ensure_ascii=False)}\n\n"
                    last_emit = time.monotonic()

            if status == "needs_approval":
                approval_payload = {
                    "run_id": rid,
                    "approval_id": rec.get("approval_id"),
                    "status": status,
                    "result": rec.get("result"),
                }
                yield f"event: approval\ndata: {json.dumps(approval_payload, ensure_ascii=False, default=str)}\n\n"
                done_payload = {
                    "run_id": rid,
                    "status": status,
                    "approval_id": rec.get("approval_id"),
                    "tx_state": rec.get("tx_state"),
                    "result": rec.get("result"),
                }
                yield f"event: done\ndata: {json.dumps(done_payload, ensure_ascii=False, default=str)}\n\n"
                return

            if status in ("completed", "failed", "cancelled"):
                done_payload = {
                    "run_id": rid,
                    "status": status,
                    "tx_state": rec.get("tx_state"),
                    "result": rec.get("result"),
                }
                yield f"event: done\ndata: {json.dumps(done_payload, ensure_ascii=False, default=str)}\n\n"
                return

            if time.monotonic() - last_emit >= hb:
                yield ": keepalive\n\n"
                last_emit = time.monotonic()

            time.sleep(min(0.05, hb))

    def run(
        self,
        prompt: str,
        *,
        surface: str = "alacritty",
        speaker_id: Optional[str] = None,
        speaker_name: Optional[str] = None,
        is_creator: Optional[bool] = None,
        channel_scope: str = "repo_work",
        workspace_root: Optional[Path] = None,
        max_steps: int = 10,
        allow_max_local_escalation: bool = False,
        escalate_on_stall: bool = False,
        approved_destructive: bool = False,
        run_id: Optional[str] = None,
        on_step: Optional[Callable[[Dict[str, Any]], None]] = None,
        cancel_event: Optional[threading.Event] = None,
        session_id: Optional[str] = None,
        existing_tx: Optional[AgentTransaction] = None,
    ) -> AutonomousRunResult:
        t0 = time.perf_counter()
        rid = str(run_id or f"run_{uuid.uuid4().hex[:10]}").strip()
        sid = str(session_id).strip() if session_id else None
        raw_prompt = str(prompt or "").strip()
        surface_label = str(surface or "alacritty").strip().lower() or "alacritty"
        if not raw_prompt:
            return AutonomousRunResult(
                ok=False,
                tier="tier0_chat",
                answer="",
                steps=0,
                error="Empty prompt",
                run_id=rid,
                session_id=sid,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        cfg = self._read_config()
        eng = cfg.get("engine") if isinstance(cfg.get("engine"), dict) else {}
        safety = cfg.get("safety") if isinstance(cfg.get("safety"), dict) else {}
        sovereign_local = bool(eng.get("sovereign_local", False))
        web_search_allowed = (not sovereign_local) and bool(eng.get("web_search_enabled", True))
        fetch_url_allowed = (not sovereign_local) and bool(eng.get("fetch_url_enabled", True))
        effective_escalate = bool(escalate_on_stall or eng.get("escalate_on_stall", False))
        effective_max_steps = int(eng["max_steps"]) if (max_steps == 10 and "max_steps" in eng) else int(max_steps)
        agent_tx_enabled = bool(safety.get("agent_tx_enabled", True))
        strict_identity_isolation = bool(safety.get("strict_identity_isolation", True))
        if self.config_store is not None and getattr(self.registry, "config_store", None) is None:
            self.registry.config_store = self.config_store

        tier = "tier2_agentic" if existing_tx is not None else classify_tier(raw_prompt)
        tier_flag_map = {
            "tier0_chat": "tier0_enabled",
            "tier1_fast_tools": "tier1_enabled",
            "tier2_agentic": "tier2_enabled",
        }
        if not eng.get(tier_flag_map[tier], True):
            res_obj = AutonomousRunResult(
                ok=False,
                tier=tier,
                answer=f"Blocked by config: {tier} is disabled.",
                steps=0,
                error="tier_disabled_by_config",
                run_id=rid,
                session_id=sid,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )
            self.progress_store.start(rid, tier=tier, prompt=raw_prompt, surface=surface_label)
            self.progress_store.finish(rid, status="failed", tx_state="NONE", result=res_obj.to_dict())
            return res_obj

        root = Path(workspace_root).resolve() if workspace_root is not None else self.registry.workspace_root
        expanded_context, referenced_files, blocked_mentions, missing_mentions = expand_at_file_mentions(
            raw_prompt, root, return_missing=True
        )
        # Fast-fail when the prompt's primary target is a missing @file (no valid refs, no write/create intent).
        _write_create_re = re.compile(r"\b(create|write|make|new|add|generate|scaffold|build)\b", re.I)
        if (
            missing_mentions
            and not referenced_files
            and not blocked_mentions
            and not _write_create_re.search(raw_prompt)
        ):
            msg = f"File not found in workspace: {', '.join(missing_mentions)}"
            res_obj = AutonomousRunResult(
                ok=False,
                tier=tier,
                answer=msg,
                steps=0,
                tools_used=[],
                verified=False,
                tx_state="NONE",
                error=msg,
                run_id=rid,
                session_id=sid,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                plan=[],
                referenced_files=[],
                blocked_mentions=[],
            )
            self.progress_store.start(rid, tier=tier, prompt=raw_prompt, surface=surface_label)
            self.progress_store.set_mentions(rid, [], [])
            self.progress_store.set_plan(rid, [])
            self.progress_store.finish(rid, status="failed", tx_state="NONE", result=res_obj.to_dict())
            return res_obj
        plan = _make_initial_plan() if tier == "tier2_agentic" else []
        if cancel_event is not None and cancel_event.is_set():
            self.progress_store.start(rid, tier=tier, prompt=raw_prompt, surface=surface_label, status="queued")
            self.progress_store.set_mentions(rid, referenced_files, blocked_mentions)
            self.progress_store.set_plan(rid, plan)
            return self._finish_cancelled(
                rid=rid,
                tier=tier,
                tx=None,
                steps_taken=0,
                tools_used=[],
                last_backend="",
                t0=t0,
                plan=plan,
                referenced_files=referenced_files,
                blocked_mentions=blocked_mentions,
            )
        self.progress_store.start(rid, tier=tier, prompt=raw_prompt, surface=surface_label)
        self.progress_store.set_mentions(rid, referenced_files, blocked_mentions)
        self.progress_store.set_plan(rid, plan)

        # Fast pre-flight destructive command guard so even hesitant models never skip approval.
        destructive_hit = is_destructive_command(raw_prompt)
        if destructive_hit and not approved_destructive:
            extracted_cmd = _extract_preflight_command(raw_prompt)
            aid = self.approval_store.create(
                tool_name="run_command",
                args={"command": extracted_cmd},
                reason=f"Destructive command detected: {destructive_hit}",
                prompt=raw_prompt,
                tier=tier,
                workspace_root=root,
                speaker_id=speaker_id,
                channel_scope=channel_scope,
                surface=self._safe_surface(surface),
                run_id=rid,
            )
            res_obj = AutonomousRunResult(
                ok=False,
                tier=tier,
                answer=f"Paused for approval: destructive command detected ({destructive_hit}).",
                steps=0,
                tools_used=[],
                verified=False,
                needs_approval=True,
                tx_state="NONE",
                approval_detail={"pattern": destructive_hit, "command": extracted_cmd},
                approval_id=aid,
                run_id=rid,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                plan=[dict(p) for p in plan],
                referenced_files=list(referenced_files),
                blocked_mentions=list(blocked_mentions),
            )
            self.progress_store.set_approval(rid, aid)
            self.progress_store.finish(rid, status="needs_approval", tx_state="NONE", needs_approval=True, result=res_obj.to_dict())
            return res_obj

        if tier == "tier0_chat":
            step_cap = 1
        elif tier == "tier1_fast_tools":
            step_cap = max(1, min(4, effective_max_steps))
        else:
            step_cap = max(2, min(24, effective_max_steps))

        repo_map_text = build_repo_map(root) if tier == "tier2_agentic" else ""
        sys_prompt = self._build_system_prompt(
            tier,
            speaker_id,
            channel_scope,
            session_id=sid,
            speaker_name=speaker_name,
            is_creator=is_creator,
            repo_map=repo_map_text,
            expanded_context=expanded_context,
            blocked_mentions=blocked_mentions,
            strict_identity_isolation=strict_identity_isolation,
            web_search_allowed=web_search_allowed,
        )
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": raw_prompt},
        ]
        tool_subset = _select_tool_subset(tier)
        if tier == "tier1_fast_tools":
            if not web_search_allowed:
                tool_subset = [t for t in tool_subset if t != "web_search"]
            if not fetch_url_allowed:
                tool_subset = [t for t in tool_subset if t != "fetch_url"]
        tools_schema = self.registry.to_openai_tools(tool_subset) if tool_subset else []

        tx: Optional[AgentTransaction] = None
        if tier == "tier2_agentic" and (existing_tx is not None or agent_tx_enabled):
            tx = existing_tx if existing_tx is not None else AgentTransaction(tx_id=rid, journal_dir=self._tx_journal_dir)

        tools_used: List[str] = []
        pre_tier1_results: List[Tuple[str, Dict[str, Any]]] = []
        modified_files: List[str] = []
        if existing_tx is not None:
            for snap in existing_tx._snapshots.values():
                try:
                    rel = str(Path(snap["path"]).resolve().relative_to(root)).replace("\\", "/")
                except Exception:
                    rel = str(snap["path"])
                if rel and rel not in modified_files:
                    modified_files.append(rel)
        steps_taken = 0
        edits_made = len(existing_tx._snapshots) if existing_tx is not None else 0
        consecutive_cmd_failures = 0
        last_failed_cmd = ""
        last_fail_detail = ""
        identical_cmd_fail_streak = 0
        escalation_attempted = False
        verified = False
        last_answer = ""
        last_backend = ""
        tx_state = tx.state if tx is not None else "NONE"
        verify_nudges = 0
        tool_nudges = 0
        edit_nudges = 0
        quant_nudged = False
        needs_edit = (tier == "tier2_agentic" and _is_mutating_task(raw_prompt))
        force_tool_next = False
        base_load = 0.25 if tier == "tier0_chat" else (0.55 if tier == "tier1_fast_tools" else 0.8)

        self._update_inner_state(
            surface=surface,
            task=f"[{tier}] {raw_prompt[:80]}",
            load=base_load,
            tx_id=tx.tx_id if tx is not None else None,
        )

        _slot_ctx = None
        scheduled_url: Optional[str] = None
        try:
            if self.scheduler is not None:
                def _on_queue_update(pos: int, label: str) -> None:
                    self.progress_store.set_scheduling(
                        rid,
                        status="queued" if pos > 0 else "running",
                        active_backend=label,
                        queued_position=pos,
                    )

                _slot_ctx = self.scheduler.acquire(
                    tier,
                    rid,
                    allow_overflow=False,
                    cancel_event=cancel_event,
                    on_queue_update=_on_queue_update,
                )
                _slot = _slot_ctx.__enter__()
                scheduled_url = _slot.backend_url
                self.progress_store.set_scheduling(
                    rid,
                    status="running",
                    active_backend=_slot.backend_label,
                    queued_position=0,
                )

            if tier == "tier1_fast_tools":
                pre_calls: List[Tuple[str, Dict[str, Any]]] = []
                if _CONFIG_QUERY_RE.search(raw_prompt) and "get_system_config" in tool_subset:
                    pre_calls.append(("get_system_config", {}))
                if _DIAGNOSTIC_QUERY_RE.search(raw_prompt) and "run_device_diagnostic" in tool_subset:
                    pre_calls.append(("run_device_diagnostic", {}))
                if (
                    not pre_calls
                    and _WEB_LATEST_QUERY_RE.search(raw_prompt)
                    and not _QUANT_PROMPT_RE.search(raw_prompt)
                    and web_search_allowed
                    and "web_search" in tool_subset
                ):
                    pre_calls.append(("web_search", {"query": raw_prompt, "max_results": 5}))
                if pre_calls:
                    synth_tcs: List[Dict[str, Any]] = []
                    synth_msgs: List[Dict[str, Any]] = []
                    for idx_p, (ptname, pargs) in enumerate(pre_calls, start=1):
                        cid = f"call_pre_{idx_p}"
                        synth_tcs.append({
                            "id": cid,
                            "type": "function",
                            "function": {"name": ptname, "arguments": json.dumps(pargs)},
                        })
                        pres = self.registry.execute(
                            ptname,
                            pargs,
                            workspace_root=root,
                            tx=tx,
                            approved=approved_destructive,
                        )
                        tools_used.append(ptname)
                        pre_tier1_results.append((ptname, pres))
                        self.progress_store.add_step(rid, 0, ptname, bool(pres.get("ok")), str(pargs.get("query") or ""))
                        if on_step is not None:
                            try:
                                on_step({"run_id": rid, "step": 0, "tool": ptname, "ok": bool(pres.get("ok")), "detail": str(pargs.get("query") or "")})
                            except Exception:
                                pass
                        synth_msgs.append({
                            "role": "tool",
                            "tool_call_id": cid,
                            "name": ptname,
                            "content": json.dumps(pres, ensure_ascii=False, default=str)[:4500],
                        })
                    messages.append({"role": "assistant", "content": "", "tool_calls": synth_tcs})
                    messages.extend(synth_msgs)

            for step in range(1, step_cap + 1):
                if cancel_event is not None and cancel_event.is_set():
                    return self._finish_cancelled(
                        rid=rid,
                        tier=tier,
                        tx=tx,
                        steps_taken=steps_taken,
                        tools_used=tools_used,
                        last_backend=last_backend,
                        t0=t0,
                        plan=plan,
                        referenced_files=referenced_files,
                        blocked_mentions=blocked_mentions,
                    )
                steps_taken = step
                choice_mode = "required" if (force_tool_next and tools_schema) else "auto"
                force_tool_next = False
                last_backend, resp = self._call_backend(
                    tier,
                    messages,
                    tools_schema,
                    tool_choice=choice_mode,
                    preferred_url=scheduled_url,
                    modified_files=modified_files,
                )
                if self.scheduler is None:
                    self.progress_store.set_scheduling(
                        rid,
                        status="running",
                        active_backend=self._backend_label(last_backend),
                        queued_position=0,
                    )
                content, tool_calls = self._parse_assistant_message(resp)
                if content:
                    last_answer = content

                if not tool_calls:
                    if tier in ("tier1_fast_tools", "tier2_agentic") and not tools_used and tool_nudges < 2 and step < step_cap:
                        tool_nudges += 1
                        force_tool_next = True
                        hint = (
                            "Do not narrate or guess. Emit the required tool call immediately "
                            "(e.g., web_search, python_exec, run_command, read_file, or list_dir)."
                        )
                        messages.append({"role": "assistant", "content": content or "Checking."})
                        messages.append({"role": "user", "content": hint})
                        continue
                    if (
                        tier == "tier1_fast_tools"
                        and not quant_nudged
                        and _QUANT_PROMPT_RE.search(raw_prompt)
                        and "web_search" in tools_used
                        and "python_exec" not in tools_used
                        and step < step_cap
                    ):
                        quant_nudged = True
                        force_tool_next = True
                        messages.append({"role": "assistant", "content": content or "Reviewing search results."})
                        messages.append({
                            "role": "user",
                            "content": "You gathered search facts. Now call python_exec to compute the exact answer and report the exact stdout value verbatim — never estimate mentally.",
                        })
                        continue
                    if tier == "tier2_agentic" and needs_edit and edits_made == 0 and edit_nudges < 2 and step < step_cap:
                        edit_nudges += 1
                        force_tool_next = True
                        messages.append({"role": "assistant", "content": content or "Inspecting complete."})
                        messages.append({
                            "role": "user",
                            "content": "Do not stop after reading or narrating. Call edit_file (or write_file) NOW to apply the fix, then run verification via run_command.",
                        })
                        continue
                    if tier == "tier2_agentic" and edits_made > 0 and not verified and verify_nudges < 2 and step < step_cap:
                        verify_nudges += 1
                        force_tool_next = True
                        messages.append({"role": "assistant", "content": content or "Checking edits."})
                        messages.append({
                            "role": "user",
                            "content": "You edited files but have not run a passing verification command yet. Run pytest or a verification command via run_command or python_exec now.",
                        })
                        continue
                    break

                messages.append({"role": "assistant", "content": content or "", "tool_calls": tool_calls})
                for tc in tool_calls:
                    if cancel_event is not None and cancel_event.is_set():
                        return self._finish_cancelled(
                            rid=rid,
                            tier=tier,
                            tx=tx,
                            steps_taken=steps_taken,
                            tools_used=tools_used,
                            last_backend=last_backend,
                            t0=t0,
                            plan=plan,
                            referenced_files=referenced_files,
                            blocked_mentions=blocked_mentions,
                        )
                    fn = tc.get("function") or {}
                    tname = str(fn.get("name") or "").strip()
                    raw_args = fn.get("arguments") or "{}"
                    try:
                        parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                    except json.JSONDecodeError:
                        parsed_args = {}

                    res = self.registry.execute(
                        tname,
                        parsed_args,
                        workspace_root=root,
                        tx=tx,
                        approved=approved_destructive,
                    )
                    tools_used.append(tname)
                    step_detail = str(parsed_args.get("path") or parsed_args.get("command") or parsed_args.get("query") or "")
                    self.progress_store.add_step(rid, steps_taken, tname, bool(res.get("ok")), step_detail)
                    if on_step is not None:
                        try:
                            on_step({"run_id": rid, "step": steps_taken, "tool": tname, "ok": bool(res.get("ok")), "detail": step_detail})
                        except Exception:
                            pass

                    if res.get("needs_approval"):
                        if tx is not None and tx.state == "OPEN":
                            tx.rollback(reason="interrupt_human")
                            tx_state = tx.state
                        aid = self.approval_store.create(
                            tool_name=tname,
                            args=parsed_args,
                            reason=str(res.get("reason") or "Approval required"),
                            prompt=raw_prompt,
                            tier=tier,
                            workspace_root=root,
                            speaker_id=speaker_id,
                            channel_scope=channel_scope,
                            surface=self._safe_surface(surface),
                            run_id=rid,
                        )
                        res_obj = AutonomousRunResult(
                            ok=False,
                            tier=tier,
                            answer=str(res.get("reason") or "Approval required before executing this command."),
                            steps=steps_taken,
                            tools_used=tools_used,
                            verified=False,
                            needs_approval=True,
                            tx_state=tx_state,
                            approval_detail={"tool": tname, "reason": res.get("reason"), "args": parsed_args},
                            backend_url=last_backend,
                            approval_id=aid,
                            run_id=rid,
                            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                            plan=[dict(p) for p in plan],
                            referenced_files=list(referenced_files),
                            blocked_mentions=list(blocked_mentions),
                        )
                        self.progress_store.set_approval(rid, aid)
                        self.progress_store.finish(rid, status="needs_approval", tx_state=tx_state, needs_approval=True, result=res_obj.to_dict())
                        return res_obj

                    if tname in _EXPLORE_TOOLS:
                        pass
                    elif tname in _IMPLEMENT_TOOLS and res.get("ok"):
                        if _set_plan_statuses(plan, explore="done", implement="done", verify="in_progress"):
                            self.progress_store.set_plan(rid, plan)
                    elif tname == "git_commit_staged" and res.get("ok"):
                        if _set_plan_statuses(plan, explore="done", implement="done", verify="done", finalize="done"):
                            self.progress_store.set_plan(rid, plan)

                    if tname in _MUTATING_TOOLS and res.get("ok"):
                        edits_made += 1
                        verified = False
                        consecutive_cmd_failures = 0
                        if isinstance(res.get("files_edited"), list):
                            for fp in res["files_edited"]:
                                if fp and str(fp) not in modified_files:
                                    modified_files.append(str(fp))
                        elif res.get("path") and str(res["path"]) not in modified_files:
                            modified_files.append(str(res["path"]))
                    elif tname in _VERIFYING_TOOLS:
                        if _extract_verification_passed(tname, res):
                            verified = True
                            consecutive_cmd_failures = 0
                            last_failed_cmd = ""
                            identical_cmd_fail_streak = 0
                            if tname == "run_command" and _set_plan_statuses(plan, explore="done", implement="done", verify="done", finalize="in_progress"):
                                self.progress_store.set_plan(rid, plan)
                        elif edits_made > 0 or tier == "tier2_agentic":
                            verified = False
                            consecutive_cmd_failures += 1
                            cur_cmd = str(parsed_args.get("command") or "").strip()
                            if cur_cmd and cur_cmd == last_failed_cmd:
                                identical_cmd_fail_streak += 1
                            else:
                                last_failed_cmd = cur_cmd
                                identical_cmd_fail_streak = 1

                    tool_payload = dict(res)
                    if tname == "python_exec":
                        tool_payload["grounding_rule"] = (
                            "Report the exact computed stdout number above verbatim in your final answer; "
                            "do not invent alternative numbers."
                        )
                    sentinel_v = tool_payload.get("sentinel") or {}
                    if isinstance(sentinel_v, dict) and not sentinel_v.get("ok") and sentinel_v.get("corrective_hint"):
                        tool_payload["corrective_hint"] = sentinel_v["corrective_hint"]
                    if tier == "tier2_agentic" and tname == "run_command" and not res.get("ok"):
                        directive = _build_traceback_directive(res)
                        last_fail_detail = directive
                        if identical_cmd_fail_streak >= 2:
                            directive = (
                                "STOP repeating the exact same failing command! Carefully check command spelling, "
                                "plugin/flag names, and stderr below before retrying.\n" + directive
                            )
                        tool_payload["self_heal_directive"] = directive
                    elif tier == "tier2_agentic" and tname == "run_command" and res.get("ok") and edits_made > 0 and "pytest" in str(parsed_args.get("command") or "").lower():
                        tool_payload["grounding_rule"] = (
                            "All verification tests passed. Summarize your changes briefly and finish now — "
                            "do not run redundant checks."
                        )

                    messages.append({
                        "role": "tool",
                        "tool_call_id": str(tc.get("id") or "call_1"),
                        "name": tname,
                        "content": json.dumps(tool_payload, ensure_ascii=False, default=str)[:4500],
                    })

                if (
                    tier == "tier1_fast_tools"
                    and not quant_nudged
                    and _QUANT_PROMPT_RE.search(raw_prompt)
                    and "web_search" in tools_used
                    and "python_exec" not in tools_used
                    and step < step_cap
                ):
                    force_tool_next = True
                    messages.append({
                        "role": "user",
                        "content": "You gathered search facts. Now call python_exec to compute the exact answer and report the exact stdout value verbatim — never estimate mentally.",
                    })

                if tier == "tier2_agentic" and identical_cmd_fail_streak >= 3 and not (effective_escalate or allow_max_local_escalation):
                    break

                if (
                    tier == "tier2_agentic"
                    and not escalation_attempted
                    and (effective_escalate or allow_max_local_escalation)
                    and (
                        consecutive_cmd_failures >= 2
                        or identical_cmd_fail_streak >= 2
                        or (steps_taken >= 5 and not verified and step == step_cap)
                    )
                ):
                    escalation_attempted = True
                    esc = self._try_max_local_escalation(
                        raw_prompt,
                        workspace_root=root,
                        max_steps=step_cap,
                        existing_tx=tx,
                        modified_files=modified_files,
                        failure_context=last_fail_detail,
                        surface=surface,
                        speaker_id=speaker_id,
                        channel_scope=channel_scope,
                        session_id=sid,
                        run_id=rid,
                    )
                    if esc is not None and esc.ok:
                        if _set_plan_statuses(plan, explore="done", implement="done", verify="done", finalize="done"):
                            self.progress_store.set_plan(rid, plan)
                        esc.plan = [dict(p) for p in plan]
                        esc.referenced_files = list(referenced_files)
                        esc.blocked_mentions = list(blocked_mentions)
                        pre_snaps = dict(tx._snapshots) if tx is not None else None
                        self._record_session_turn(
                            session_id=sid,
                            run_id=rid,
                            surface=self._safe_surface(surface),
                            prompt=raw_prompt,
                            answer=esc.answer,
                            files_modified=esc.files_modified,
                            diff_preview=esc.diff_preview,
                            tx_state=esc.tx_state,
                            pre_snapshots=pre_snaps,
                        )
                        self.progress_store.finish(rid, status="completed", tx_state=esc.tx_state, result=esc.to_dict())
                        return esc
                    if tx is not None and tx.state == "OPEN":
                        tx.rollback(reason="stall_escalate_max_local_failed")
                        tx_state = tx.state
                    break

            if tx is not None:
                if edits_made > 0 and not verified:
                    if not escalation_attempted and (allow_max_local_escalation or (effective_escalate and steps_taken >= 5)):
                        escalation_attempted = True
                        esc = self._try_max_local_escalation(
                            raw_prompt,
                            workspace_root=root,
                            max_steps=step_cap,
                            existing_tx=tx,
                            modified_files=modified_files,
                            failure_context=last_fail_detail,
                            surface=surface,
                            speaker_id=speaker_id,
                            channel_scope=channel_scope,
                            session_id=sid,
                            run_id=rid,
                        )
                        if esc is not None and esc.ok:
                            if _set_plan_statuses(plan, explore="done", implement="done", verify="done", finalize="done"):
                                self.progress_store.set_plan(rid, plan)
                            esc.plan = [dict(p) for p in plan]
                            esc.referenced_files = list(referenced_files)
                            esc.blocked_mentions = list(blocked_mentions)
                            pre_snaps = dict(tx._snapshots)
                            self._record_session_turn(
                                session_id=sid,
                                run_id=rid,
                                surface=self._safe_surface(surface),
                                prompt=raw_prompt,
                                answer=esc.answer,
                                files_modified=esc.files_modified,
                                diff_preview=esc.diff_preview,
                                tx_state=esc.tx_state,
                                pre_snapshots=pre_snaps,
                            )
                            self.progress_store.finish(rid, status="completed", tx_state=esc.tx_state, result=esc.to_dict())
                            return esc
                    if tx.state == "OPEN":
                        tx.rollback(reason="edits_unverified_or_failed")
                    tx_state = tx.state
                    if _mark_plan_failed(plan):
                        self.progress_store.set_plan(rid, plan)
                    self._record_distillation(raw_prompt, last_answer, "edits_unverified_or_failed", tx_state)
                    res_obj = AutonomousRunResult(
                        ok=False,
                        tier=tier,
                        answer=last_answer or "Rolled back changes because verification did not pass.",
                        steps=steps_taken,
                        tools_used=tools_used,
                        verified=False,
                        tx_state=tx_state,
                        backend_url=last_backend,
                        error="edits_unverified_or_failed",
                        run_id=rid,
                        session_id=sid,
                        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                        plan=[dict(p) for p in plan],
                        referenced_files=list(referenced_files),
                        blocked_mentions=list(blocked_mentions),
                    )
                    self.progress_store.finish(rid, status="failed", tx_state=tx_state, result=res_obj.to_dict())
                    return res_obj
                if not tools_used:
                    if tx.state == "OPEN":
                        tx.rollback(reason="no_tools_used")
                    tx_state = tx.state
                    if _mark_plan_failed(plan):
                        self.progress_store.set_plan(rid, plan)
                    self._record_distillation(raw_prompt, last_answer, "no_tools_used", tx_state)
                    res_obj = AutonomousRunResult(
                        ok=False,
                        tier=tier,
                        answer=last_answer or "Aborted: no tools were executed for an agentic task.",
                        steps=steps_taken,
                        tools_used=tools_used,
                        verified=False,
                        tx_state=tx_state,
                        backend_url=last_backend,
                        error="no_tools_used",
                        run_id=rid,
                        session_id=sid,
                        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                        plan=[dict(p) for p in plan],
                        referenced_files=list(referenced_files),
                        blocked_mentions=list(blocked_mentions),
                    )
                    self.progress_store.finish(rid, status="failed", tx_state=tx_state, result=res_obj.to_dict())
                    return res_obj
                files_modified, diff_preview = tx.diff_summary(root)
                pre_snapshots: Optional[Dict[str, Dict[str, Any]]] = dict(tx._snapshots)
                tx.commit()
                tx_state = tx.state
                if edits_made == 0 and not verified:
                    verified = bool(last_answer)
            else:
                files_modified, diff_preview = [], ""
                pre_snapshots = None
                verified = bool(last_answer)

            if pre_tier1_results and (not last_answer or _HALLUCINATION_RE.search(last_answer)):
                grounded = _format_grounded_tier1_summary(pre_tier1_results)
                if grounded:
                    last_answer = grounded
            ok = bool(last_answer) and (tier != "tier2_agentic" or edits_made == 0 or verified)
            if ok:
                if _set_plan_statuses(plan, explore="done", implement="done", verify="done", finalize="done"):
                    self.progress_store.set_plan(rid, plan)
            elif _mark_plan_failed(plan):
                self.progress_store.set_plan(rid, plan)
            res_obj = AutonomousRunResult(
                ok=ok,
                tier=tier,
                answer=last_answer,
                steps=steps_taken,
                tools_used=tools_used,
                verified=verified,
                needs_approval=False,
                tx_state=tx_state,
                backend_url=last_backend,
                run_id=rid,
                files_modified=files_modified,
                diff_preview=diff_preview,
                session_id=sid,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                plan=[dict(p) for p in plan],
                referenced_files=list(referenced_files),
                blocked_mentions=list(blocked_mentions),
            )
            self._record_session_turn(
                session_id=sid,
                run_id=rid,
                surface=self._safe_surface(surface),
                prompt=raw_prompt,
                answer=last_answer,
                files_modified=files_modified,
                diff_preview=diff_preview,
                tx_state=tx_state,
                pre_snapshots=pre_snapshots,
            )
            self.progress_store.finish(rid, status="completed" if ok else "failed", tx_state=tx_state, result=res_obj.to_dict())
            return res_obj
        except InterruptedError:
            return self._finish_cancelled(
                rid=rid,
                tier=tier,
                tx=tx,
                steps_taken=steps_taken,
                tools_used=tools_used,
                last_backend=last_backend,
                t0=t0,
                plan=plan,
                referenced_files=referenced_files,
                blocked_mentions=blocked_mentions,
            )
        except Exception as exc:
            if tx is not None and tx.state == "OPEN":
                tx.rollback(reason=f"exception:{type(exc).__name__}")
                tx_state = tx.state
            if pre_tier1_results and not last_answer:
                grounded = _format_grounded_tier1_summary(pre_tier1_results)
                if grounded:
                    last_answer = grounded
                    res_obj = AutonomousRunResult(
                        ok=True,
                        tier=tier,
                        answer=last_answer,
                        steps=steps_taken,
                        tools_used=tools_used,
                        verified=True,
                        tx_state=tx_state,
                        backend_url=last_backend,
                        run_id=rid,
                        session_id=sid,
                        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                        plan=[dict(p) for p in plan],
                        referenced_files=list(referenced_files),
                        blocked_mentions=list(blocked_mentions),
                    )
                    self.progress_store.finish(rid, status="completed", tx_state=tx_state, result=res_obj.to_dict())
                    return res_obj
            if _mark_plan_failed(plan):
                self.progress_store.set_plan(rid, plan)
            self._record_distillation(raw_prompt, last_answer, f"{type(exc).__name__}: {exc}", tx_state)
            res_obj = AutonomousRunResult(
                ok=False,
                tier=tier,
                answer=last_answer,
                steps=steps_taken,
                tools_used=tools_used,
                verified=False,
                tx_state=tx_state,
                backend_url=last_backend,
                error=f"{type(exc).__name__}: {exc}",
                run_id=rid,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                plan=[dict(p) for p in plan],
                referenced_files=list(referenced_files),
                blocked_mentions=list(blocked_mentions),
            )
            self.progress_store.finish(rid, status="failed", tx_state=tx_state, result=res_obj.to_dict())
            return res_obj
        finally:
            if _slot_ctx is not None:
                try:
                    _slot_ctx.__exit__(None, None, None)
                except Exception:
                    pass
            self._update_inner_state(surface=surface, task="idle", load=0.1, tx_id=None)
