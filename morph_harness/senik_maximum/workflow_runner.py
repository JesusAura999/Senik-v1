#!/usr/bin/env python3
"""Unified Senik Maximum Multi-Turn IDE Tool Workflow Runner (Path-Jailed, Creator-Gated)."""
from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from MultiAgenticSenik.morph_harness.senik_maximum.client import MaximumResult, SenikMaximumClient
from MultiAgenticSenik.morph_harness.senik_maximum.identity_firewall import clean_senik_voice_output
from MultiAgenticSenik.morph_harness.senik_maximum.privacy_gate import sanitize_outbound_packet

MULTI_DIR = Path(__file__).resolve().parents[2]
_FORBIDDEN_EXTS = {".env", ".secret", ".db", ".sqlite", ".sqlite3", ".key", ".pem", ".pfx"}
_FORBIDDEN_SUBPATHS = ("training/colab", "senik_trio", ".git", "discord_person_memory.db")

_WRITE_TOOLS = {"edit_file", "write_file"}
_READ_ONLY_PLAN_TOOLS = {"list_dir", "read_file", "search_workspace_readonly"}

LOCAL_TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "List files and subdirectories inside a workspace directory.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a bounded line slice (default 1..200) of a workspace file with line numbers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer", "default": 1},
                    "end_line": {"type": "integer", "default": 200},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Exact-match scoped replacement in a workspace file with .py syntax validation and auto-revert.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_text": {"type": "string"},
                    "new_text": {"type": "string"},
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a workspace file with .py syntax verification.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_pytest_targeted",
            "description": "Run pytest -q on a specific test file or directory (ignoring morph_harness/test_fixtures).",
            "parameters": {"type": "object", "properties": {"test_path": {"type": "string"}}, "required": ["test_path"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_node_check",
            "description": "Run node --check on a .js file or inline <script> of an .html file.",
            "parameters": {"type": "object", "properties": {"html_or_js_path": {"type": "string"}}, "required": ["html_or_js_path"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_workspace_readonly",
            "description": "Search local MultiAgenticSenik source files for a symbol or pattern.",
            "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_python_calc",
            "description": "Evaluate an exact arithmetic expression safely in Python.",
            "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]},
        },
    },
]


def _resolve_jailed_path(raw_path: str, *, workspace_root: Optional[Path] = None) -> Path:
    """Resolve a path strictly inside MultiAgenticSenik and reject secrets/forbidden paths."""
    root = (workspace_root or MULTI_DIR).resolve()
    raw = str(raw_path or "").strip().replace("\\", "/")
    if not raw or ".." in Path(raw).parts:
        raise ValueError(f"Path traversal or empty path blocked: {raw_path!r}")
    if raw.startswith("MultiAgenticSenik/"):
        raw = raw[len("MultiAgenticSenik/"):]
    p = Path(raw)
    if not p.is_absolute():
        p = (root / p).resolve()
    else:
        p = p.resolve()
    try:
        rel = p.relative_to(root).as_posix().lower()
    except ValueError as exc:
        raise ValueError(f"Path outside workspace jail: {raw_path!r}") from exc
    name_low = p.name.lower()
    if name_low == ".env" or name_low.startswith(".env.") or p.suffix.lower() in _FORBIDDEN_EXTS:
        raise ValueError(f"Secret or database file blocked: {rel}")
    for bad in _FORBIDDEN_SUBPATHS:
        if bad in rel:
            raise ValueError(f"Protected path blocked ({bad}): {rel}")
    return p


def tool_list_dir(path: str, *, workspace_root: Optional[Path] = None) -> Dict[str, Any]:
    p = _resolve_jailed_path(path or ".", workspace_root=workspace_root)
    if not p.is_dir():
        return {"ok": False, "error": f"Not a directory: {path}"}
    entries = []
    for child in sorted(p.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower()))[:80]:
        entries.append(child.name + ("/" if child.is_dir() else ""))
    return {"ok": True, "path": str(path), "entries": entries}


def tool_read_file(
    path: str,
    start_line: int = 1,
    end_line: int = 200,
    *,
    workspace_root: Optional[Path] = None,
) -> Dict[str, Any]:
    p = _resolve_jailed_path(path, workspace_root=workspace_root)
    if not p.is_file():
        return {"ok": False, "error": f"File not found: {path}"}
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    s = max(1, int(start_line or 1))
    e = min(len(lines), max(s, int(end_line or (s + 199))))
    if (e - s) > 250:
        e = s + 250
    numbered = "\n".join(f"{i}: {lines[i - 1]}" for i in range(s, e + 1))
    scrubbed, _, _ = sanitize_outbound_packet(numbered)
    return {"ok": True, "path": str(path), "start_line": s, "end_line": e, "total_lines": len(lines), "content": scrubbed}


def _strip_line_number_prefixes(text: str) -> str:
    lines = (text or "").replace("\r\n", "\n").split("\n")
    non_empty = [ln for ln in lines if ln.strip()]
    if non_empty and all(re.match(r"^\s*\d+\s*[:|]\s?", ln) for ln in non_empty):
        return "\n".join(re.sub(r"^\s*\d+\s*[:|]\s?", "", ln) for ln in lines)
    return (text or "").replace("\r\n", "\n")


def tool_edit_file(
    path: str,
    old_text: str,
    new_text: str,
    *,
    workspace_root: Optional[Path] = None,
) -> Dict[str, Any]:
    p = _resolve_jailed_path(path, workspace_root=workspace_root)
    if not p.is_file():
        return {"ok": False, "error": f"File not found: {path}"}
    orig = p.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")
    clean_old = _strip_line_number_prefixes(old_text)
    clean_new = _strip_line_number_prefixes(new_text)
    updated: Optional[str] = None
    if clean_old and clean_old in orig:
        updated = orig.replace(clean_old, clean_new, 1)
    elif clean_old:
        # Fallback: unique whitespace-trimmed line-block match
        orig_lines = orig.split("\n")
        target_lines = [ln.strip() for ln in clean_old.split("\n")]
        n = len(target_lines)
        matches = [
            i for i in range(len(orig_lines) - n + 1)
            if [ln.strip() for ln in orig_lines[i:i + n]] == target_lines
        ]
        if len(matches) == 1:
            idx = matches[0]
            updated = "\n".join(orig_lines[:idx] + clean_new.split("\n") + orig_lines[idx + n:])
    if updated is None:
        orig_lines = orig.split("\n")
        hint = "Use write_file for small (<250-line) files." if len(orig_lines) < 250 else "Re-read exact lines with read_file."
        preview = "\n".join(f"{i+1}: {ln}" for i, ln in enumerate(orig_lines[:25]))
        return {"ok": False, "error": f"old_text not found in {path}. {hint}\nTop lines:\n{preview[:800]}"}
    bak = p.with_suffix(p.suffix + ".bak")
    bak.write_text(orig, encoding="utf-8")
    try:
        if p.suffix.lower() == ".py":
            ast.parse(updated)
        p.write_text(updated, encoding="utf-8")
        bak.unlink(missing_ok=True)
        return {"ok": True, "path": str(path), "chars_delta": len(updated) - len(orig)}
    except SyntaxError as exc:
        p.write_text(orig, encoding="utf-8")
        bak.unlink(missing_ok=True)
        return {"ok": False, "reverted": True, "error": f"SyntaxError (reverted): {exc.msg} line {exc.lineno}"}


def tool_write_file(
    path: str,
    content: str,
    *,
    workspace_root: Optional[Path] = None,
) -> Dict[str, Any]:
    p = _resolve_jailed_path(path, workspace_root=workspace_root)
    text = str(content or "")
    if p.suffix.lower() == ".py":
        try:
            ast.parse(text)
        except SyntaxError as exc:
            return {"ok": False, "error": f"SyntaxError (write rejected): {exc.msg} line {exc.lineno}"}
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return {"ok": True, "path": str(path), "bytes_written": len(text.encode("utf-8"))}


def tool_run_pytest_targeted(test_path: str, *, workspace_root: Optional[Path] = None) -> Dict[str, Any]:
    root = (workspace_root or MULTI_DIR).resolve()
    p = _resolve_jailed_path(test_path, workspace_root=root)
    if not p.exists():
        return {"ok": False, "error": f"Test path not found: {test_path}"}
    cmd = [
        sys.executable, "-m", "pytest", "-p", "no:xonsh", "-q",
        "--ignore=morph_harness/test_fixtures",
        str(p),
    ]
    proc = subprocess.run(cmd, cwd=str(root), capture_output=True, text=True, timeout=45)
    out = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
    return {"ok": proc.returncode == 0, "returncode": proc.returncode, "output": out[-2200:]}


def tool_run_node_check(html_or_js_path: str, *, workspace_root: Optional[Path] = None) -> Dict[str, Any]:
    p = _resolve_jailed_path(html_or_js_path, workspace_root=workspace_root)
    if not p.is_file():
        return {"ok": False, "error": f"File not found: {html_or_js_path}"}
    tmp_js: Optional[Path] = None
    try:
        target = p
        if p.suffix.lower() in {".html", ".htm"}:
            html = p.read_text(encoding="utf-8", errors="replace")
            m = re.search(r"<script[^>]*>([\s\S]*?)</script>", html, re.I)
            if not m:
                return {"ok": True, "note": "No inline <script> block found"}
            fd, tmp_name = tempfile.mkstemp(suffix=".js")
            os.close(fd)
            tmp_js = Path(tmp_name)
            tmp_js.write_text(m.group(1), encoding="utf-8")
            target = tmp_js
        proc = subprocess.run(["node", "--check", str(target)], capture_output=True, text=True, timeout=20)
        return {"ok": proc.returncode == 0, "returncode": proc.returncode, "output": (proc.stderr or proc.stdout or "OK").strip()[:1200]}
    finally:
        if tmp_js is not None:
            tmp_js.unlink(missing_ok=True)


_INTERNAL_TOOL_TAG_RE = re.compile(
    r"</?(?:think|thinking|tool_call|tool_response|function_call|function_calls|arg_key|arg_value|arguments)[^>]*>",
    re.I,
)


def _clean_tool_arg(value: Any) -> str:
    txt = str(value or "")
    txt = _INTERNAL_TOOL_TAG_RE.sub("", txt)
    txt = re.sub(r"<\|[^|>]{1,64}\|>", "", txt)
    return txt.strip()


def _normalize_tool_args(name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(args or {})
    path_val = (
        out.get("path") or out.get("file_path") or out.get("filepath")
        or out.get("filename") or out.get("dir_path") or out.get("directory") or ""
    )
    if name == "run_pytest_targeted":
        tp = out.get("test_path") or path_val or out.get("target") or out.get("file") or ""
        out["test_path"] = _clean_tool_arg(tp)
    elif name == "run_node_check":
        out["html_or_js_path"] = _clean_tool_arg(out.get("html_or_js_path") or path_val)
    elif name in {"read_file", "list_dir", "edit_file", "write_file"}:
        out["path"] = _clean_tool_arg(path_val)
    if "query" in out:
        out["query"] = _clean_tool_arg(out.get("query"))
    if "expression" in out:
        out["expression"] = _clean_tool_arg(out.get("expression"))
    if name == "edit_file":
        if "old_text" not in out or not out.get("old_text"):
            out["old_text"] = out.get("old_str") or out.get("old_string") or out.get("search") or ""
        if "new_text" not in out or out.get("new_text") is None:
            for k in ("new_str", "new_string", "replace"):
                if k in out:
                    out["new_text"] = out[k]
                    break
    if name == "write_file":
        if "content" not in out or out.get("content") is None:
            for k in ("text", "code", "body"):
                if k in out:
                    out["content"] = out[k]
                    break
    return out


def execute_local_tool_call(
    tool_call: Dict[str, Any],
    *,
    allow_write_tools: bool = True,
    workspace_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Validate and execute a structured tool_call strictly via Senik's path-jailed local tools."""
    fn = tool_call.get("function") if isinstance(tool_call.get("function"), dict) else {}
    name = _clean_tool_arg(fn.get("name") or tool_call.get("name") or tool_call.get("tool") or "")
    raw_args = fn.get("arguments") if "arguments" in fn else (tool_call.get("arguments") or tool_call.get("args") or {})
    if isinstance(raw_args, str):
        raw_s = raw_args.strip()
        if not raw_s:
            args = {}
        else:
            try:
                parsed_args = json.loads(raw_s)
            except Exception:
                return {"tool": name or "tool", "ok": False, "error": "Invalid JSON tool arguments"}
            if not isinstance(parsed_args, dict):
                return {"tool": name or "tool", "ok": False, "error": "Tool arguments must be a JSON object"}
            args = parsed_args
    elif isinstance(raw_args, dict):
        args = raw_args
    elif raw_args is None:
        args = {}
    else:
        return {"tool": name or "tool", "ok": False, "error": "Tool arguments must be a JSON object"}
    if not name:
        return {"tool": "unknown", "ok": False, "error": "Missing tool name"}
    args = _normalize_tool_args(name, args)

    if name in _WRITE_TOOLS and not allow_write_tools:
        return {"tool": name, "ok": False, "error": "Write tools disabled for non-creator request"}

    try:
        if name == "list_dir":
            return {"tool": name, "result": tool_list_dir(str(args.get("path") or "."), workspace_root=workspace_root)}
        if name == "read_file":
            if not args.get("path"):
                return {"tool": name, "ok": False, "error": 'Missing required "path". Example: {"path": "morph_harness/foo.py"}'}
            try:
                start_line = int(args.get("start_line") or 1)
                end_line = int(args.get("end_line") or 200)
            except (TypeError, ValueError):
                return {"tool": name, "ok": False, "error": '"start_line" and "end_line" must be integers'}
            if start_line < 1 or end_line < start_line or (end_line - start_line) > 250:
                return {"tool": name, "ok": False, "error": '"start_line"/"end_line" out of bounds (max 250 lines per read)'}
            return {"tool": name, "result": tool_read_file(
                str(args.get("path") or ""),
                start_line,
                end_line,
                workspace_root=workspace_root,
            )}
        if name == "edit_file":
            if not args.get("path"):
                return {"tool": name, "ok": False, "error": 'Missing required "path". Example: {"path": "foo.py", "old_text": "...", "new_text": "..."}'}
            if not str(args.get("old_text") or ""):
                return {"tool": name, "ok": False, "error": 'Missing required non-empty "old_text". Example: {"path": "foo.py", "old_text": "...", "new_text": "..."}'}
            if "new_text" not in args or args.get("new_text") is None:
                return {"tool": name, "ok": False, "error": 'Missing required "new_text". Example: {"path": "foo.py", "old_text": "...", "new_text": "..."}'}
            return {"tool": name, "result": tool_edit_file(
                str(args.get("path") or ""),
                str(args.get("old_text") or ""),
                str(args.get("new_text") or ""),
                workspace_root=workspace_root,
            )}
        if name == "write_file":
            if not args.get("path"):
                return {"tool": name, "ok": False, "error": 'Missing required "path". Example: {"path": "foo.py", "content": "..."}'}
            if "content" not in args or args.get("content") is None:
                return {"tool": name, "ok": False, "error": 'Missing required "content". Example: {"path": "foo.py", "content": "..."}'}
            return {"tool": name, "result": tool_write_file(
                str(args.get("path") or ""),
                str(args.get("content") or ""),
                workspace_root=workspace_root,
            )}
        if name == "run_pytest_targeted":
            if not args.get("test_path"):
                return {"tool": name, "ok": False, "error": 'Missing required "test_path". Example: {"test_path": "path/to/test_file.py"}'}
            return {"tool": name, "result": tool_run_pytest_targeted(str(args.get("test_path") or ""), workspace_root=workspace_root)}
        if name == "run_node_check":
            if not args.get("html_or_js_path"):
                return {"tool": name, "ok": False, "error": 'Missing required "html_or_js_path". Example: {"html_or_js_path": "index.html"}'}
            return {"tool": name, "result": tool_run_node_check(str(args.get("html_or_js_path") or ""), workspace_root=workspace_root)}
        if name == "search_workspace_readonly":
            q = str(args.get("query") or "").strip()
            if len(q) < 2:
                return {"tool": name, "ok": False, "error": 'Missing required "query" (at least 2 characters)'}
            from MultiAgenticSenik.morph_harness.senik_abilities import search_workspace_readonly
            return {"tool": name, "result": search_workspace_readonly(q, max_hits=5)}
        if name == "run_python_calc":
            expr = str(args.get("expression") or "").strip()
            if not expr or len(expr) > 600:
                return {"tool": name, "ok": False, "error": 'Missing required "expression" (1-600 characters)'}
            from MultiAgenticSenik.morph_harness.senik_abilities import run_python_calc
            return {"tool": name, "result": run_python_calc(expr)}
        return {"tool": name, "ok": False, "error": f"Unsupported local tool: {name}"}
    except Exception as exc:
        return {"tool": name, "ok": False, "error": str(exc)}


def extract_tool_calls_dual(res: MaximumResult) -> List[Dict[str, Any]]:
    """Extract native OpenAI tool_calls first, or parse raw/fenced JSON tool blocks in content."""
    if res.tool_calls:
        return list(res.tool_calls)
    text = (res.answer or "").strip()
    if not text or ("{" not in text):
        return []
    found: List[Dict[str, Any]] = []
    # Scan JSON objects line-by-line or fenced blocks
    cleaned = re.sub(r"```(?:json)?\s*", "", text, flags=re.I).replace("```", "")
    dec = json.JSONDecoder()
    idx = 0
    while idx < len(cleaned):
        brace = cleaned.find("{", idx)
        if brace < 0:
            break
        try:
            obj, end = dec.raw_decode(cleaned, brace)
            idx = end
            if isinstance(obj, dict) and (obj.get("tool") or obj.get("name")):
                tname = str(obj.get("tool") or obj.get("name") or "").strip()
                targs = obj.get("args") if "args" in obj else obj.get("arguments", {})
                if tname:
                    found.append({"function": {"name": tname, "arguments": targs}})
        except Exception:
            idx = brace + 1
    return found


def _prompt_needs_ide_tools(prompt: str) -> bool:
    low = (prompt or "").lower()
    markers = (
        "read_file", "edit_file", "write_file", "list_dir", "pytest", "node --check",
        ".py", ".html", ".js", "plan", "implement", "fix ", "refactor", "sandbox",
        "search workspace", "find in repo", "locate symbol", "calculate ", "compute ",
    )
    return any(m in low for m in markers)


def _is_short_ack_stall(prompt: str, answer: str) -> bool:
    low_p = (prompt or "").lower()
    wants_substance = any(k in low_p for k in ("plan", "implement", "fix", "edit", "diff", "test", "read ", "inspect"))
    if not wants_substance:
        return False
    ans = (answer or "").strip()
    if len(ans) >= 220 or "```" in ans or "\n- " in ans or "\n1." in ans:
        return False
    return True


def _is_plan_only_prompt(prompt: str) -> bool:
    low = (prompt or "").lower()
    explicit_exec = any(k in low for k in (
        "execute all", "execute the full", "using edit_file", "using write_file",
        "apply the edits", "run_pytest_targeted", "now execute", "edit ",
    ))
    if explicit_exec:
        return False
    return any(k in low for k in (
        "implementation plan", "propose a plan", "output a concrete", "do not edit",
        "plan only", "review only", "inspect ", "analyze ",
    ))


def _is_write_and_verify_task(prompt: str) -> bool:
    if _is_plan_only_prompt(prompt):
        return False
    low = (prompt or "").lower()
    has_write = any(k in low for k in ("edit_file", "write_file", "execute the full", "execute all", "implement", "fix ", "add 3 new", "add 3 unit"))
    has_verify = any(k in low for k in ("pytest", "run_pytest_targeted", "verify all", "tests pass"))
    return bool(has_write and has_verify)


_SURRENDER_RE = re.compile(
    r"\b(impossible|unable to|cannot complete|can't complete|can't fix|give up|giving up|"
    r"not possible to|i am unable|i cannot|cannot be done|can't be done)\b",
    re.I,
)
_UNBLOCK_RE = re.compile(
    r"\b(unblock|next step|workaround|fix by|install|grant|increase|switch to|enable|configure|to resolve)\b",
    re.I,
)
_CONCRETE_ERR_KEY_RE = re.compile(
    r"(exit\s*code|returncode|stderr|traceback|error|exception|failed|oom|timeout|denied|not found|mib|mb|gb)",
    re.I,
)


class ImpossibilityProof:
    """Validated evidence required before an agent may terminate with a surrender claim."""

    def __init__(self, distinct_failures: List[Dict[str, Any]], unblock_path: str = "") -> None:
        self.distinct_failures = list(distinct_failures)
        self.unblock_path = (unblock_path or "").strip()

    @property
    def attempt_count(self) -> int:
        return len(self.distinct_failures)

    def is_valid(self) -> bool:
        return self.attempt_count >= 3 and bool(self.unblock_path)


def is_surrender_reply(answer: str) -> bool:
    """Return True if an assistant reply claims the task is impossible or gives up."""
    return bool(_SURRENDER_RE.search(answer or ""))


def validate_impossibility_proof(
    answer: str,
    step_trace: List[Dict[str, Any]],
) -> tuple[bool, str, List[str]]:
    """Enforce >= 3 distinct logged tool-call failures + unblock path on surrender replies."""
    text = (answer or "").strip()
    if not is_surrender_reply(text):
        return True, "", []

    seen: set[tuple[str, str, str]] = set()
    distinct_failures: List[Dict[str, Any]] = []
    err_summaries: List[str] = []
    for entry in step_trace or []:
        if not isinstance(entry, dict) or entry.get("ok"):
            continue
        tool = str(entry.get("tool") or "").strip()
        if not tool or tool.startswith("_"):
            continue
        err_blob = str(entry.get("error") or entry.get("stderr") or "").strip()
        rc = entry.get("returncode")
        metric = entry.get("metric")
        has_concrete = (
            (bool(err_blob) and bool(_CONCRETE_ERR_KEY_RE.search(err_blob) or len(err_blob) >= 8))
            or (rc is not None and int(rc) != 0)
            or bool(metric)
        )
        if not has_concrete:
            continue
        target = str(entry.get("path") or entry.get("cmd") or "").strip()
        sig = (tool, target, err_blob[:60])
        if sig in seen:
            continue
        seen.add(sig)
        distinct_failures.append(entry)
        label = f"{tool}({target}): {err_blob or f'returncode={rc}' or str(metric)}"
        err_summaries.append(label[:180])

    unblock_match = _UNBLOCK_RE.search(text)
    unblock_path = text[unblock_match.start():unblock_match.start() + 180] if unblock_match else ""
    proof = ImpossibilityProof(distinct_failures, unblock_path=unblock_path)
    if proof.is_valid():
        return True, "", err_summaries

    missing: List[str] = []
    if proof.attempt_count < 3:
        missing.append(f"need >=3 distinct logged tool failures (got {proof.attempt_count})")
    if not proof.unblock_path:
        missing.append("missing concrete unblock path/next step")
    return False, "; ".join(missing), err_summaries


def _call_local_knox_tool_step(
    prompt: str,
    history: List[Dict[str, str]],
    tools: Optional[List[Dict[str, Any]]],
    *,
    timeout_s: float = 25.0,
) -> MaximumResult:
    """Tier-0 Local KNOX Architect-3B (:18091) tool-loop fallback using compact JSON tool calls."""
    import urllib.request
    knox_url = os.environ.get("SENIK_KNOX_LLM_URL", "http://127.0.0.1:18091").rstrip("/")
    tool_names = [s["function"]["name"] for s in (tools or []) if isinstance(s, dict) and isinstance(s.get("function"), dict)]
    sys_msg = (
        "You are Senik (local KNOX Architect-3B Tier-0). "
        f"Available tools: {', '.join(tool_names)}. "
        'To call a tool, output ONLY a JSON object on its own line: {"tool": "<name>", "args": {...}}. '
        "After all edits and pytest pass, reply concisely in plain text."
    )
    msgs: List[Dict[str, str]] = [{"role": "system", "content": sys_msg}]
    for h in (history or [])[-6:]:
        if isinstance(h, dict) and h.get("role") in ("user", "assistant"):
            msgs.append({"role": h["role"], "content": str(h.get("content") or "")[:3000]})
    msgs.append({"role": "user", "content": prompt[:6000]})
    payload = {
        "model": "senik-architect-3b-v2",
        "messages": msgs,
        "max_tokens": 2048,
        "temperature": 0.15,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    t0 = time.perf_counter()
    try:
        req = urllib.request.Request(
            f"{knox_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as r:
            data = json.loads(r.read().decode("utf-8", errors="replace"))
        txt = str(((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
        return MaximumResult(
            ok=bool(txt),
            answer=clean_senik_voice_output(txt),
            elapsed_s=round(time.perf_counter() - t0, 2),
            transport="senik_local_fallback_knox",
        )
    except Exception as exc:
        return MaximumResult(ok=False, answer="", elapsed_s=round(time.perf_counter() - t0, 2), error=str(exc))


def run_maximum_workflow(
    prompt: str,
    *,
    client: Optional[SenikMaximumClient] = None,
    history: Optional[List[Dict[str, str]]] = None,
    memory_context: str = "",
    enable_tools: bool = True,
    allow_write_tools: bool = True,
    scope: str = "private",
    timeout_s: float = 30.0,
    overall_timeout_s: Optional[float] = None,
    max_steps: int = 16,
    pace_s: float = 2.5,
    workspace_root: Optional[Path] = None,
    local_fallback_fn: Optional[Any] = None,
    use_tx: bool = True,
    tx_journal_dir: Optional[Path] = None,
    inner_state_bus: Optional[Any] = None,
    harvester: Optional[Any] = None,
) -> MaximumResult:
    """Bounded multi-turn IDE tool loop (max_steps=16) with Tier-0 KNOX local tool-loop fallback."""
    cli = client or SenikMaximumClient()
    workflow_deadline = time.monotonic() + max(1.0, float(overall_timeout_s) if overall_timeout_s is not None else 45.0)
    use_tools = bool(enable_tools and _prompt_needs_ide_tools(prompt))
    plan_only = _is_plan_only_prompt(prompt)
    effective_allow_write = bool(allow_write_tools and not plan_only)
    sentinel: Optional[Any] = None
    try:
        from MultiAgenticSenik.morph_harness.behavioral_sentinel import BehavioralSentinel, score_interrupt_need
        sentinel = BehavioralSentinel()
    except Exception:
        score_interrupt_need = None  # type: ignore[assignment]
    tx: Optional[Any] = None
    if use_tx and use_tools and effective_allow_write:
        try:
            from MultiAgenticSenik.morph_harness.agent_tx import AgentTransaction
            tx = AgentTransaction(journal_dir=tx_journal_dir)
            if inner_state_bus is not None:
                inner_state_bus.update(active_tx_id=tx.tx_id, current_task=prompt[:100], cognitive_load=0.8)
            else:
                from MultiAgenticSenik.morph_harness.inner_state import InnerStateBus
                InnerStateBus().update(active_tx_id=tx.tx_id, current_task=prompt[:100], cognitive_load=0.8)
        except Exception:
            tx = None
    schemas = None
    if use_tools:
        if plan_only:
            schemas = [s for s in LOCAL_TOOL_SCHEMAS if s["function"]["name"] in _READ_ONLY_PLAN_TOOLS]
        else:
            schemas = [
                s for s in LOCAL_TOOL_SCHEMAS
                if effective_allow_write or s["function"]["name"] not in _WRITE_TOOLS
            ]

    is_write_verify = bool(use_tools and effective_allow_write and _is_write_and_verify_task(prompt))
    loop_history: List[Dict[str, str]] = list(history or [])
    current_prompt = prompt
    all_tool_events: List[str] = []
    step_trace: List[Dict[str, Any]] = []
    edit_failures_by_path: Dict[str, int] = {}
    last_read_test_path: str = ""
    edits_succeeded = 0
    pytest_passed_after_last_edit = False
    nudged_short = False
    write_nudges = 0
    surrender_rejections = 0
    using_local_fallback = False
    local_start_t: Optional[float] = None
    last_res = MaximumResult(ok=False, answer="", elapsed_s=0.0, error="No steps executed")

    for step in range(1, max(1, int(max_steps)) + 1):
        remaining_budget = workflow_deadline - time.monotonic()
        if remaining_budget <= 0:
            last_res = MaximumResult(
                ok=False,
                answer="",
                elapsed_s=0.0,
                error="timeout: maximum workflow budget exhausted; routing through local Senik nodes.",
                maximum_fallback_local=True,
            )
            break
        if step > 1 and pace_s > 0 and not using_local_fallback:
            time.sleep(min(float(pace_s), max(0.0, remaining_budget)))
        if using_local_fallback:
            if local_start_t is not None and (time.perf_counter() - local_start_t) > 55.0:
                break
            fb_fn = local_fallback_fn or _call_local_knox_tool_step
            res = fb_fn(current_prompt, loop_history, schemas)
        else:
            step_timeout = min(float(timeout_s), max(0.2, workflow_deadline - time.monotonic()))
            res = cli.run_maximum(
                current_prompt,
                history=loop_history,
                memory_context=memory_context,
                tools=schemas,
                scope=scope,
                timeout_s=step_timeout,
            )
            if not res.ok and use_tools:
                using_local_fallback = True
                local_start_t = time.perf_counter()
                fb_fn = local_fallback_fn or _call_local_knox_tool_step
                res = fb_fn(current_prompt, loop_history, schemas)
        last_res = res
        if not res.ok:
            break

        calls = extract_tool_calls_dual(res) if use_tools else []
        if calls:
            outputs: List[str] = []
            for tc in calls:
                fn_obj = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                tc_name = str(fn_obj.get("name") or tc.get("name") or tc.get("tool") or "").strip()
                raw_a = fn_obj.get("arguments") if "arguments" in fn_obj else (tc.get("arguments") or tc.get("args") or {})
                if isinstance(raw_a, str):
                    try:
                        raw_a = json.loads(raw_a)
                    except Exception:
                        raw_a = {}
                if not isinstance(raw_a, dict):
                    raw_a = {}
                norm_a = _normalize_tool_args(tc_name, raw_a)
                if tc_name == "run_pytest_targeted" and not norm_a.get("test_path") and last_read_test_path:
                    norm_a["test_path"] = last_read_test_path
                    tc = {"function": {"name": tc_name, "arguments": norm_a}}
                if tx is not None and tc_name in _WRITE_TOOLS and effective_allow_write:
                    try:
                        _raw_p = str(norm_a.get("path") or "").strip()
                        if _raw_p:
                            tx._snapshot_once(_resolve_jailed_path(_raw_p, workspace_root=workspace_root))
                    except Exception:
                        pass
                if score_interrupt_need is not None:
                    _is_rev = (tc_name in _WRITE_TOOLS) or (tc_name in _READ_ONLY_PLAN_TOOLS) or (tc_name in ("run_pytest_targeted", "run_node_check", "run_python_calc"))
                    _blast = 0.4 if tc_name in _WRITE_TOOLS else 0.15
                    _conf = 0.9 if _is_rev else 0.5
                    if score_interrupt_need(tc_name, reversible=_is_rev, confidence=_conf, blast_radius=_blast) == "interrupt_human":
                        step_trace.append({"step": step, "tool": tc_name, "ok": False, "paused": "interrupt_human"})
                        outputs.append(json.dumps({
                            "tool": tc_name,
                            "ok": False,
                            "paused": True,
                            "error": f"[INTERRUPT_HUMAN]: {tc_name} is irreversible/high-risk and requires explicit human approval.",
                        }, ensure_ascii=False))
                        continue
                out = execute_local_tool_call(tc, allow_write_tools=effective_allow_write, workspace_root=workspace_root)
                tname = str(out.get("tool") or tc_name or "tool")
                all_tool_events.append(tname)
                r_inner = out.get("result") if isinstance(out.get("result"), dict) else out
                ok_flag = bool(r_inner.get("ok", False))
                resolved_path = str(
                    r_inner.get("path")
                    or norm_a.get("test_path")
                    or norm_a.get("path")
                    or norm_a.get("html_or_js_path")
                    or ""
                )
                if sentinel is not None:
                    s_verdict = sentinel.inspect_tool_result(tname, norm_a, r_inner, workspace_root=workspace_root)
                    if not s_verdict.get("ok"):
                        r_inner["sentinel_anomaly"] = s_verdict.get("anomaly_kind")
                        r_inner["corrective_hint"] = s_verdict.get("corrective_hint")
                if tname == "read_file" and ok_flag and Path(resolved_path).name.startswith("test_") and resolved_path.endswith(".py"):
                    last_read_test_path = resolved_path
                trace_entry: Dict[str, Any] = {"step": step, "tool": tname, "ok": ok_flag, "path": resolved_path}
                if not ok_flag:
                    err_txt = str(r_inner.get("error") or "failed")[:160]
                    trace_entry["error"] = err_txt
                    if tname == "edit_file":
                        edit_failures_by_path[resolved_path] = edit_failures_by_path.get(resolved_path, 0) + 1
                        if edit_failures_by_path[resolved_path] >= 2:
                            guidance = "Use write_file(path, full_content) to update this file cleanly in one step instead of retrying edit_file."
                            r_inner["guidance"] = guidance
                            trace_entry["guidance"] = guidance
                step_trace.append(trace_entry)
                if tname in _WRITE_TOOLS and ok_flag:
                    edits_succeeded += 1
                    pytest_passed_after_last_edit = False
                elif tname == "run_pytest_targeted":
                    if edits_succeeded > 0:
                        pytest_passed_after_last_edit = ok_flag
                    else:
                        pytest_passed_after_last_edit = False
                out_str = json.dumps(out, ensure_ascii=False)[:2400]
                if tname == "run_pytest_targeted" and is_write_verify and edits_succeeded == 0:
                    out_str += (
                        "\n[HARNESS NOTE: Baseline pytest ran with 0 files edited on disk so far. "
                        "You MUST now apply the requested code and test changes using edit_file or write_file, "
                        "and then re-run run_pytest_targeted to verify all new tests pass.]"
                    )
                outputs.append(out_str)
            loop_history.append({"role": "user", "content": current_prompt})
            loop_history.append({"role": "assistant", "content": res.answer or f"[Executed tools: {', '.join(all_tool_events[-len(calls):])}]"})
            current_prompt = (
                "[LOCAL TOOL RESULTS]\n" + "\n".join(outputs) + "\n\n"
                "Continue executing any remaining edits/tests using tools, or if all requested work is verified complete, provide your concise final summary."
            )
            continue

        if is_write_verify and write_nudges < 4:
            if edits_succeeded == 0:
                write_nudges += 1
                step_trace.append({"step": step, "tool": "_nudge_text_only", "ok": False, "chars": len(res.answer or ""), "preview": (res.answer or "")[:80], "edits_so_far": edits_succeeded})
                loop_history.append({"role": "user", "content": current_prompt})
                loop_history.append({"role": "assistant", "content": res.answer[:600]})
                current_prompt = (
                    "Do NOT print code in chat. You have live `edit_file` and `write_file` tools — "
                    "apply the edits directly to disk now and then call `run_pytest_targeted`."
                )
                continue
            if not pytest_passed_after_last_edit:
                write_nudges += 1
                step_trace.append({"step": step, "tool": "_nudge_text_only", "ok": False, "chars": len(res.answer or ""), "preview": (res.answer or "")[:80], "edits_so_far": edits_succeeded})
                loop_history.append({"role": "user", "content": current_prompt})
                loop_history.append({"role": "assistant", "content": res.answer[:600]})
                current_prompt = (
                    "Apply any remaining edits and run `run_pytest_targeted` now until all tests pass "
                    "before giving your final summary."
                )
                continue

        if use_tools and surrender_rejections < 2:
            proof_ok, proof_reason, proof_errs = validate_impossibility_proof(res.answer or "", step_trace)
            if not proof_ok:
                surrender_rejections += 1
                last_err = proof_errs[-1] if proof_errs else "no logged tool-call failure recorded yet"
                step_trace.append({
                    "step": step,
                    "tool": "_impossibility_rejected",
                    "ok": False,
                    "reason": proof_reason,
                    "distinct_failures": len(proof_errs),
                    "last_error": last_err[:160],
                })
                loop_history.append({"role": "user", "content": current_prompt})
                loop_history.append({"role": "assistant", "content": (res.answer or "")[:600]})
                current_prompt = (
                    f"[ANTI-SURRENDER GATE REJECTED]: {proof_reason}. "
                    f"Last concrete error: {last_err}. "
                    "Do not give up yet — try a different tool strategy now, or provide a verified ImpossibilityProof "
                    "only after >=3 distinct logged tool failures with a concrete unblock path."
                )
                continue

        if plan_only and not nudged_short and len((res.answer or "").strip()) < 250:
            nudged_short = True
            loop_history.append({"role": "user", "content": current_prompt})
            loop_history.append({"role": "assistant", "content": res.answer})
            current_prompt = (
                "Output the complete concrete multi-file Markdown plan referencing the exact classes/functions you just read."
            )
            continue

        if not nudged_short and _is_short_ack_stall(prompt, res.answer):
            nudged_short = True
            loop_history.append({"role": "user", "content": current_prompt})
            loop_history.append({"role": "assistant", "content": res.answer})
            current_prompt = (
                "Do not narrate intent — invoke read_file/edit_file/write_file/run_pytest_targeted tools now "
                "or output the complete requested plan directly."
            )
            continue

        break

    tx_state = "NONE"
    tx_id = tx.tx_id if tx is not None else None
    if tx is not None:
        should_rollback = (
            (not last_res.ok)
            or (is_write_verify and edits_succeeded > 0 and not pytest_passed_after_last_edit)
            or (use_tools and is_surrender_reply(last_res.answer or ""))
        )
        try:
            if should_rollback:
                rb_reason = "verification_failed" if (is_write_verify and edits_succeeded > 0 and not pytest_passed_after_last_edit) else "workflow_failed_or_surrendered"
                tx.rollback(reason=rb_reason)
                tx_state = "ROLLED_BACK"
                try:
                    from MultiAgenticSenik.morph_harness.distillation_harvester import DistillationHarvester
                    h_obj = harvester if harvester is not None else DistillationHarvester()
                    h_obj.record(
                        prompt=prompt,
                        rejected_local=(last_res.answer or rb_reason)[:1200],
                        chosen_maximum="[PENDING_MAXIMUM_RESCUE]",
                        failure_reason=rb_reason,
                        tx_state=tx_state,
                    )
                except Exception:
                    pass
            else:
                tx.commit()
                tx_state = "COMMITTED"
                try:
                    from MultiAgenticSenik.morph_harness.distillation_bridge import (
                        prompt_sha16,
                        resolve_pending_rescue,
                    )
                    q_path = getattr(harvester, "queue_path", None) if harvester is not None else None
                    if (last_res.answer or "").strip():
                        resolve_pending_rescue(q_path, prompt_sha16(prompt), last_res.answer)
                except Exception:
                    pass
        except Exception:
            tx_state = tx.state
        try:
            if inner_state_bus is not None:
                inner_state_bus.update(active_tx_id=None, cognitive_load=0.25)
            else:
                from MultiAgenticSenik.morph_harness.inner_state import InnerStateBus
                InnerStateBus().update(active_tx_id=None, cognitive_load=0.25)
        except Exception:
            pass

    last_res.tool_events = all_tool_events
    setattr(last_res, "step_trace", step_trace)
    setattr(last_res, "tx_id", tx_id)
    setattr(last_res, "tx_state", tx_state)
    return last_res


def run_with_jetson_max_local_lease(
    prompt: str,
    *,
    lease: Optional[Any] = None,
    inner_state_bus: Optional[Any] = None,
    workflow_fn: Optional[Any] = None,
    **workflow_kwargs: Any,
) -> MaximumResult:
    """Acquire Jetson Maximum Local swapped lease, execute workflow, and unconditionally release."""
    from MultiAgenticSenik.morph_harness.jetson_max_local_lease import JetsonMaxLocalLease

    lease_obj = lease if lease is not None else JetsonMaxLocalLease()
    bus = inner_state_bus
    if bus is None:
        try:
            from MultiAgenticSenik.morph_harness.inner_state import InnerStateBus
            bus = InnerStateBus()
        except Exception:
            bus = None

    acquired = False
    try:
        lease_obj.acquire()
        acquired = True
        if bus is not None:
            try:
                bus.update(current_task="maximum_local_lease", cognitive_load=0.85)
            except Exception:
                pass
        runner = workflow_fn or run_maximum_workflow
        return runner(prompt, inner_state_bus=bus, **workflow_kwargs)
    finally:
        if acquired:
            try:
                lease_obj.release()
            except Exception:
                pass
        if bus is not None:
            try:
                bus.update(current_task="idle", cognitive_load=0.2, active_tx_id=None)
            except Exception:
                pass


def harvest_maximum_teacher_rescue(
    *,
    prompt: str,
    maximum_fix: str,
    architect_failed_draft: str,
    speaker_id: str = "u_nik",
    scope: str = "private",
    source_channel_id: str = "default",
    harvest_dir: Optional[Path] = None,
) -> bool:
    """Record verified (Architect-3B fail -> Senik Maximum fix) DPO pair into compaction_dpo.jsonl."""
    from MultiAgenticSenik.morph_harness.compaction_harvester import harvest_dpo_pair

    return harvest_dpo_pair(
        prompt=prompt,
        chosen=clean_senik_voice_output(maximum_fix),
        rejected=architect_failed_draft,
        signal_type="maximum_teacher_rescue",
        target_model="architect3b",
        speaker_id=speaker_id,
        scope=scope,
        source_channel_id=source_channel_id,
        harvest_dir=harvest_dir,
    )
