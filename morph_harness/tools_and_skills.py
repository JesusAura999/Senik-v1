"""
Deferred Tool Loading (BM25 tool_search), Schema Coercion, Command Runner & SKILL.md Engine
===========================================================================================
Implements production SOTA harness subsystems (Barbaste et al., Codex, Hermes, BFCL V4):
  1. Deferred Tool Loading: exposes ONLY 6 compact core tools initially (~320 tokens) so
     8GB Jetson / small models never suffer prompt-bloat OOM; specialized & MultiAgenticSenik
     tools are discovered dynamically via BM25 `tool_search` and promoted on demand!
  2. Automatic Schema-Drift Coercion (`"42" -> 42`, `"true" -> True`, case-insensitive enum
     snap, unknown-kwarg stripping) + Fuzzy-Cascade File Patching + Shell Policy Guard +
     Indirect Prompt-Injection Sanitization on ALL tool outputs.
  3. `SkillManager`: Three-tier progressive-disclosure `SKILL.md` loader & autonomous
     `create_skill()` authoring engine so Senik can write, validate, persist, and hot-activate
     his own reusable skills!
"""

from __future__ import annotations

import json
import math
import os
import re
import socket
import subprocess
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from MultiAgenticSenik.morph_harness.core_immutable import SafetyGuardrails


# ---------------------------------------------------------------------------
# 1. Tool Specification & Deferred BM25 Tool Registry
# ---------------------------------------------------------------------------
@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: Dict[str, Any]
    handler: Callable[..., Any]
    core: bool = False  # Core tools are always visible; non-core tools load via `tool_search`
    regimes: Tuple[str, ...] = ()
    tags: Tuple[str, ...] = ()
    hidden_predicate: Optional[Callable[[], bool]] = None

    def is_visible(self) -> bool:
        if self.hidden_predicate is None:
            return True
        try:
            return not bool(self.hidden_predicate())
        except Exception:
            return False

    def to_compact_schema(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }


class DeferredToolRegistry:
    """Compact core toolset + BM25 on-demand deferred tool discovery + schema coercion."""

    def __init__(
        self,
        workspace_dir: Path,
        safety: SafetyGuardrails,
        python_exe: Optional[str] = None,
    ) -> None:
        self.workspace_dir = Path(workspace_dir).resolve()
        self.safety = safety
        self.python_exe = python_exe or sys.executable
        self._tools: Dict[str, ToolSpec] = {}
        self._promoted: set[str] = set()
        self._register_builtin_tools()

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def promote(self, tool_names: List[str]) -> List[str]:
        added = []
        for n in tool_names:
            if n in self._tools and not self._tools[n].core and n not in self._promoted:
                self._promoted.add(n)
                added.append(n)
        return added

    CHAT_ALLOWED_TOOLS: Tuple[str, ...] = (
        "query_local_edge",
        "read_file",
        "search_code",
        "list_files",
        "run_command",
        "web_search",
        "search_web",
        "memory_ops",
        "system_metrics",
        "xsenik_status",
        "sensory_ops",
        "tool_search",
        "finish",
    )

    def active_tools(self, max_count: int = 8, regime: Optional[str] = None) -> List[ToolSpec]:
        is_chat = (regime or "").upper() in ("FAST_CHAT", "DEEP_CHAT")
        allowed = set(self.CHAT_ALLOWED_TOOLS) if is_chat else None
        cores = [
            t for t in self._tools.values()
            if t.core and t.is_visible() and (allowed is None or t.name in allowed)
        ]
        extras = [
            self._tools[n] for n in sorted(self._promoted)
            if n in self._tools and self._tools[n].is_visible() and (allowed is None or n in allowed)
        ]
        return (cores + extras)[: max(len(cores), max_count)]

    def render_compact_manifest(self, max_tokens_budget: int = 600, regime: Optional[str] = None) -> str:
        """Renders active tools tightly inside `max_tokens_budget` (Jetson 8GB OOM protection!)."""
        lines: List[str] = [
            'Call a tool with JSON: {"name": "<tool>", "arguments": {...}}',
        ]
        budget_chars = max(400, max_tokens_budget * 4)
        for t in self.active_tools(max_count=24, regime=regime):
            props = (t.parameters.get("properties") or {})
            req = set(t.parameters.get("required") or [])
            arg_sig = ", ".join(
                f"{k}{'*' if k in req else ''}:{v.get('type', 'any')}" for k, v in props.items()
            )
            entry = f"- {t.name}({arg_sig}): {t.description}"
            if sum(len(x) + 1 for x in lines) + len(entry) > budget_chars:
                break
            lines.append(entry)
        deferred_count = sum(1 for t in self._tools.values() if not t.core and t.name not in self._promoted)
        if deferred_count > 0:
            lines.append(f"(+{deferred_count} specialized tools available via tool_search(query=...))")
        return "\n".join(lines)

    # ── BM25 Deferred Tool Discovery ────────────────────────────────────────
    def search_tools(self, query: str, top_k: int = 4, auto_promote: bool = True) -> List[Dict[str, Any]]:
        q_toks = re.findall(r"[a-z0-9_]{2,}", (query or "").lower())
        if not q_toks:
            return []
        specs = [t for t in self._tools.values() if t.is_visible()]
        docs = [
            re.findall(
                r"[a-z0-9_]{2,}",
                f"{t.name.replace('_', ' ')} {t.description} {' '.join(t.tags)} {' '.join(t.regimes)}".lower(),
            )
            for t in specs
        ]
        n_docs = len(docs)
        avgdl = max(1.0, sum(len(d) for d in docs) / max(1, n_docs))
        df: Counter[str] = Counter()
        for d in docs:
            for tok in set(d):
                df[tok] += 1

        scored: List[Tuple[float, ToolSpec]] = []
        k1, b = 1.4, 0.75
        for idx, spec in enumerate(specs):
            d = docs[idx]
            tf = Counter(d)
            score = 0.0
            for qt in set(q_toks):
                if tf[qt] == 0:
                    continue
                idf = math.log(1.0 + (n_docs - df[qt] + 0.5) / (df[qt] + 0.5))
                denom = tf[qt] + k1 * (1.0 - b + b * (len(d) / avgdl))
                score += idf * ((tf[qt] * (k1 + 1.0)) / max(1e-6, denom))
            if score > 0:
                scored.append((score, spec))

        scored.sort(key=lambda kv: kv[0], reverse=True)
        hits = [s for _, s in scored[:top_k]]
        if auto_promote:
            self.promote([h.name for h in hits])
        return [
            {
                "name": h.name,
                "description": h.description,
                "parameters": h.parameters,
                "promoted": h.name in self._promoted or h.core,
            }
            for h in hits
        ]

    # ── Schema-Drift Coercion & Safe Execution ──────────────────────────────
    def coerce_and_validate(self, tool_name: str, raw_args: Any) -> Tuple[bool, List[str], Dict[str, Any]]:
        if tool_name not in self._tools:
            return False, [f"unknown_tool:{tool_name}"], {}
        if isinstance(raw_args, str):
            try:
                raw_args = json.loads(raw_args) if raw_args.strip() else {}
            except Exception as exc:
                return False, [f"invalid_json_arguments:{exc}"], {}
        if not isinstance(raw_args, dict):
            raw_args = {}

        spec = self._tools[tool_name]
        props = (spec.parameters or {}).get("properties") or {}
        required = (spec.parameters or {}).get("required") or []
        coerced: Dict[str, Any] = {}
        errors: List[str] = []

        for k, v in raw_args.items():
            if props and k not in props:
                # Silently strip hallucinated kwargs instead of crashing small models
                continue
            exp_t = (props.get(k) or {}).get("type")
            val = v
            if exp_t == "integer" and not isinstance(val, bool):
                if isinstance(val, str) and re.fullmatch(r"-?\d+", val.strip()):
                    val = int(val.strip())
                elif isinstance(val, float) and val.is_integer():
                    val = int(val)
                if not isinstance(val, int):
                    errors.append(f"type_mismatch:{k}:expected_integer")
            elif exp_t == "number" and not isinstance(val, bool):
                if isinstance(val, str):
                    try:
                        val = float(val.strip())
                    except ValueError:
                        pass
                if not isinstance(val, (int, float)):
                    errors.append(f"type_mismatch:{k}:expected_number")
            elif exp_t == "boolean":
                if isinstance(val, str) and val.lower() in ("true", "false"):
                    val = val.lower() == "true"
                if not isinstance(val, bool):
                    errors.append(f"type_mismatch:{k}:expected_boolean")
            elif exp_t == "string" and val is not None and not isinstance(val, str):
                val = str(val)

            enum_vals = (props.get(k) or {}).get("enum")
            if enum_vals and val not in enum_vals:
                snap = [e for e in enum_vals if str(e).lower() == str(val).lower()]
                if snap:
                    val = snap[0]
                else:
                    errors.append(f"invalid_enum:{k}:{val}")
            coerced[k] = val

        for req_k in required:
            if req_k not in coerced or coerced[req_k] is None:
                errors.append(f"missing_required:{req_k}")

        return (len(errors) == 0), errors, coerced

    def execute(self, tool_name: str, raw_args: Any) -> Dict[str, Any]:
        t0 = time.perf_counter()
        ok, errs, args = self.coerce_and_validate(tool_name, raw_args)
        if not ok:
            return {
                "ok": False,
                "tool": tool_name,
                "error": f"Schema validation failed: {errs}",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        spec = self._tools[tool_name]
        try:
            result = spec.handler(**args)
            serialized = json.dumps(result, default=str) if not isinstance(result, str) else result
            sanitized, poison_flagged = self.safety.sanitize_untrusted_output(serialized)
            if poison_flagged:
                result = {"sanitized_output": sanitized, "indirect_injection_redacted": True}
            return {
                "ok": True,
                "tool": tool_name,
                "arguments": args,
                "result": result,
                "indirect_injection_redacted": poison_flagged,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        except Exception as exc:
            return {
                "ok": False,
                "tool": tool_name,
                "arguments": args,
                "error": f"{type(exc).__name__}: {exc}",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

    # ── Built-in Core + Deferred Workspace & MultiAgenticSenik Tools ────────
    def _safe_resolve(self, rel_path: str) -> Path:
        import difflib
        p = Path(rel_path)
        target = p.resolve() if p.is_absolute() else (self.workspace_dir / p).resolve()
        # Self-heal 1-token path typos (e.g. morph_harwall -> morph_harness) inside workspace
        if not target.exists() and not p.is_absolute():
            cur = self.workspace_dir
            parts = list(p.parts)
            repaired = False
            for idx, seg in enumerate(parts):
                nxt = cur / seg
                if nxt.exists() or idx == len(parts) - 1:
                    cur = nxt
                    continue
                if cur.is_dir():
                    siblings = [c.name for c in cur.iterdir()]
                    matches = difflib.get_close_matches(seg, siblings, n=1, cutoff=0.72)
                    if matches:
                        cur = cur / matches[0]
                        repaired = True
                        continue
                cur = nxt
            if repaired:
                target = cur.resolve()
        try:
            target.relative_to(self.workspace_dir)
        except ValueError:
            raise PermissionError(f"Path '{rel_path}' escapes workspace root '{self.workspace_dir}'.")
        return target

    def _register_builtin_tools(self) -> None:
        # 1. CORE: tool_search
        self.register(ToolSpec(
            name="tool_search",
            description="Discover and activate specialized tools by keyword (BM25).",
            parameters={
                "type": "object",
                "properties": {"query": {"type": "string"}, "top_k": {"type": "integer"}},
                "required": ["query"],
            },
            handler=lambda query, top_k=4: self.search_tools(query, top_k=int(top_k), auto_promote=True),
            core=True,
            tags=("search", "discover", "tools", "bm25"),
        ))

        # 2. CORE: read_file
        def _read_file(path: str, start_line: int = 1, end_line: int = 200) -> Dict[str, Any]:
            fp = self._safe_resolve(path)
            if not fp.is_file():
                raise FileNotFoundError(f"File not found: {path}")
            lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
            s = max(1, int(start_line)) - 1
            e = min(len(lines), int(end_line))
            return {
                "path": path,
                "total_lines": len(lines),
                "content": "\n".join(f"{i + 1}: {lines[i]}" for i in range(s, e)),
            }

        self.register(ToolSpec(
            name="read_file",
            description="Read numbered lines from a file inside the workspace.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["path"],
            },
            handler=_read_file,
            core=True,
            tags=("file", "read", "inspect", "code"),
        ))

        # 3. CORE: edit_file (Exact + Multi-Hunk Atomic + Fuzzy-Cascade Matcher)
        def _edit_file(
            path: str = "",
            target: str = "",
            replacement: str = "",
            edits: Optional[List[Dict[str, str]]] = None,
            **aliases: Any,
        ) -> Dict[str, Any]:
            # Normalize common LLM parameter aliases (old_text/new_text, old_str/new_str, search/replace, file_path)
            path = path or str(aliases.get("file_path") or aliases.get("filename") or aliases.get("file") or "")
            if not path:
                raise ValueError("Missing required parameter `path`.")
            if not target:
                for k in ("old_text", "old_str", "old_string", "search", "find", "before"):
                    if aliases.get(k):
                        target = str(aliases[k])
                        break
            if not replacement:
                for k in ("new_text", "new_str", "new_string", "replace", "after", "content"):
                    if k in aliases and aliases[k] is not None:
                        replacement = str(aliases[k])
                        break

            fp = self._safe_resolve(path)
            if not fp.is_file():
                raise FileNotFoundError(f"File not found: {path}")
            src = fp.read_text(encoding="utf-8").replace("\r\n", "\n")
            target = target.replace("\r\n", "\n")
            replacement = replacement.replace("\r\n", "\n")

            # Atomic multi-hunk mode (`edits=[{"target": ..., "replacement": ...}, ...]`)
            if edits:
                missing = []
                for idx, h in enumerate(edits):
                    t = str(h.get("target") or h.get("old_text") or h.get("search") or "").replace("\r\n", "\n")
                    if not t or t not in src:
                        missing.append(idx)
                if missing:
                    raise ValueError(f"Multi-hunk edit aborted; targets missing for hunk indices {missing} in {path}.")
                new_src = src
                for h in edits:
                    t = str(h.get("target") or h.get("old_text") or h.get("search") or "").replace("\r\n", "\n")
                    r = str(h.get("replacement") if "replacement" in h else (h.get("new_text") or h.get("replace") or "")).replace("\r\n", "\n")
                    new_src = new_src.replace(t, r, 1)
                fp.write_text(new_src, encoding="utf-8")
                return {"status": "patched_multi_hunk", "path": path, "hunks_applied": len(edits)}

            if not target:
                preview = "\n".join(f"{idx+1}: {ln}" for idx, ln in enumerate(src.splitlines()[:25]))
                raise ValueError(
                    f"Missing `target` text for `edit_file` on {path}. Current file contents:\n{preview}"
                )

            cnt = src.count(target)
            if cnt == 1:
                fp.write_text(src.replace(target, replacement, 1), encoding="utf-8")
                return {"status": "patched_exact", "path": path}
            if cnt > 1:
                raise ValueError(f"Target matched {cnt} times in {path}; provide more surrounding lines.")
            # Cascade 2: whitespace-trimmed line sequence match
            src_lines = src.splitlines()
            tgt_lines = [ln.strip() for ln in target.splitlines() if ln.strip()]
            if tgt_lines:
                for i in range(len(src_lines) - len(tgt_lines) + 1):
                    window = [src_lines[i + j].strip() for j in range(len(tgt_lines))]
                    if window == tgt_lines:
                        new_lines = src_lines[:i] + replacement.splitlines() + src_lines[i + len(tgt_lines) :]
                        fp.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
                        return {"status": "patched_fuzzy_lines", "path": path, "line": i + 1}
            preview = "\n".join(f"{idx+1}: {ln}" for idx, ln in enumerate(src_lines[:25]))
            raise ValueError(
                f"Target matched 0 times in {path}.\n"
                f"Expected target:\n{target}\n"
                f"Actual file lines:\n{preview}\n"
                "Retry `edit_file` using exact lines from the actual file above."
            )

        self.register(ToolSpec(
            name="edit_file",
            description="Patch a file via exact, multi-hunk atomic (`edits`), or fuzzy replacement.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "target": {"type": "string"},
                    "replacement": {"type": "string"},
                    "edits": {"type": "array", "items": {"type": "object"}},
                },
                "required": ["path"],
            },
            handler=_edit_file,
            core=True,
            tags=("file", "edit", "patch", "code", "multi-hunk"),
        ))

        # 4. CORE: run_command (Policy-Guarded PowerShell with Background Task Support)
        def _run_command(
            command: str,
            timeout_s: Optional[int] = None,
            wait_ms_before_async: int = 10000,
            is_daemon: bool = False,
            notification_timeout_seconds: Optional[int] = None,
        ) -> Dict[str, Any]:
            allowed, msg = self.safety.check_shell_command_policy(command)
            if not allowed:
                raise PermissionError(msg)
            mgr = getattr(self, "task_manager", None)
            if mgr is not None and (is_daemon or notification_timeout_seconds is not None or wait_ms_before_async < 10000):
                return mgr.run_shell(
                    command=command,
                    cwd=self.workspace_dir,
                    wait_ms_before_async=int(wait_ms_before_async),
                    is_daemon=bool(is_daemon),
                    notification_timeout_seconds=notification_timeout_seconds,
                    timeout_s=timeout_s,
                )
            run_cmd: Any = command
            use_shell = True
            if sys.platform == "win32":
                run_cmd = ["powershell", "-NoProfile", "-NonInteractive", "-Command", command]
                use_shell = False
            proc = subprocess.run(
                run_cmd,
                shell=use_shell,
                cwd=str(self.workspace_dir),
                capture_output=True,
                text=True,
                errors="replace",
                timeout=min(120, max(1, int(timeout_s if timeout_s is not None else 45))),
            )
            return {
                "exit_code": proc.returncode,
                "stdout": (proc.stdout or "")[-4000:],
                "stderr": (proc.stderr or "")[-2000:],
            }

        self.register(ToolSpec(
            name="run_command",
            description="Execute a policy-guarded PowerShell command with optional background task/daemon support.",
            parameters={
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout_s": {"type": "integer"},
                    "wait_ms_before_async": {"type": "integer"},
                    "is_daemon": {"type": "boolean"},
                    "notification_timeout_seconds": {"type": "integer"},
                },
                "required": ["command"],
            },
            handler=_run_command,
            core=True,
            tags=("shell", "terminal", "command", "exec", "cli", "powershell", "background"),
        ))

        # 5. CORE: finish
        self.register(ToolSpec(
            name="finish",
            description="Complete the agent loop with a verified summary.",
            parameters={
                "type": "object",
                "properties": {"summary": {"type": "string"}},
                "required": ["summary"],
            },
            handler=lambda summary: {"done": True, "summary": summary},
            core=True,
            tags=("finish", "done", "complete"),
        ))

        # 6. DEFERRED: write_file (Overwrite + Append + Empty-String Safe)
        def _write_file(
            path: str,
            content: str = "",
            overwrite: bool = True,
            append: bool = False,
        ) -> Dict[str, Any]:
            fp = self._safe_resolve(path)
            if fp.exists() and not overwrite and not append:
                raise FileExistsError(f"File already exists and overwrite=False: {path}")
            fp.parent.mkdir(parents=True, exist_ok=True)
            if append:
                with fp.open("a", encoding="utf-8") as f:
                    f.write(content)
                return {"status": "appended", "path": path, "bytes": len(content.encode("utf-8"))}
            fp.write_text(content, encoding="utf-8")
            return {"status": "written", "path": path, "bytes": len(content.encode("utf-8"))}

        self.register(ToolSpec(
            name="write_file",
            description="Create, overwrite, or append to a file inside the workspace.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                    "overwrite": {"type": "boolean"},
                    "append": {"type": "boolean"},
                },
                "required": ["path", "content"],
            },
            handler=_write_file,
            core=False,
            tags=("file", "write", "create", "append", "code"),
        ))

        # 7. DEFERRED: list_files
        def _list_files(path: str = ".", pattern: str = "*") -> Dict[str, Any]:
            base = self._safe_resolve(path)
            if not base.is_dir():
                raise NotADirectoryError(f"Not a directory: {path}")
            items = [
                str(p.relative_to(self.workspace_dir).as_posix())
                for p in sorted(base.rglob(pattern))
                if p.is_file() and "__pycache__" not in p.parts
            ][:150]
            return {"count": len(items), "files": items}

        self.register(ToolSpec(
            name="list_files",
            description="List files in a workspace directory matching an optional glob pattern.",
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string"}, "pattern": {"type": "string"}},
            },
            handler=_list_files,
            core=False,
            tags=("list", "files", "glob", "explore"),
        ))

        # 8. DEFERRED: search_code (deterministic regex grep — zero vector RAG for code!)
        def _search_code(query: str, path: str = ".", max_hits: int = 30) -> Dict[str, Any]:
            base = self._safe_resolve(path)
            rx = re.compile(query, re.I)
            hits: List[Dict[str, Any]] = []
            for fp in sorted(base.rglob("*")):
                if not fp.is_file() or "__pycache__" in fp.parts or fp.suffix.lower() in (".pyc", ".gguf", ".bin", ".png", ".jpg", ".db"):
                    continue
                try:
                    for idx, line in enumerate(fp.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                        if rx.search(line):
                            hits.append({
                                "file": fp.relative_to(self.workspace_dir).as_posix(),
                                "line": idx,
                                "text": line.strip()[:160],
                            })
                            if len(hits) >= int(max_hits):
                                return {"hits": hits, "truncated": True}
                except Exception:
                    continue
            return {"hits": hits, "truncated": False}

        self.register(ToolSpec(
            name="search_code",
            description="Deterministic regex search across workspace source files (ripgrep-style).",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "path": {"type": "string"},
                    "max_hits": {"type": "integer"},
                },
                "required": ["query"],
            },
            handler=_search_code,
            core=False,
            tags=("grep", "ripgrep", "search", "code", "find"),
        ))

        # 9. DEFERRED: run_pytest
        def _run_pytest(target: str = ".") -> Dict[str, Any]:
            fp = self._safe_resolve(target)
            env = dict(os.environ)
            env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
            proc = subprocess.run(
                [self.python_exe, "-m", "pytest", "-p", "no:xonsh", "--no-header", "-q", str(fp)],
                cwd=str(self.workspace_dir),
                capture_output=True,
                text=True,
                errors="replace",
                timeout=180,
                env=env,
            )
            combined = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
            tail = "\n".join(combined.splitlines()[-12:])
            m_pass = re.search(r"(\d+)\s+passed", combined)
            m_fail = re.search(r"(\d+)\s+failed", combined)
            m_err = re.search(r"(\d+)\s+error", combined)
            return {
                "passed": proc.returncode == 0,
                "exit_code": proc.returncode,
                "target": target,
                "tests_passed": int(m_pass.group(1)) if m_pass else (0 if m_fail or m_err else None),
                "tests_failed": int(m_fail.group(1)) if m_fail else 0,
                "tests_errors": int(m_err.group(1)) if m_err else 0,
                "summary": tail[-1200:],
                "output": combined[-3000:],
            }

        self.register(ToolSpec(
            name="run_pytest",
            description="Run pytest on a file or directory inside the workspace.",
            parameters={
                "type": "object",
                "properties": {"target": {"type": "string"}},
            },
            handler=_run_pytest,
            core=False,
            tags=("pytest", "test", "verify", "code"),
        ))

        # 10. DEFERRED: web_search (3-Tier OS web extremity levels 1/2/3 via ddgs BM25 reranker)
        def _web_search(query: str, top_k: int = 4, level: int = 1) -> Dict[str, Any]:
            from MultiAgenticSenik.hybrid_harness.abstention_and_context import WebSearchRelevancyEngine
            lvl = max(1, min(3, int(level)))
            effective_k = max(int(top_k), 4 if lvl == 1 else (6 if lvl == 2 else 10))
            eng = WebSearchRelevancyEngine()
            res = eng.search_and_rerank(query, top_k=effective_k)
            if isinstance(res, dict):
                res["web_level"] = lvl
            return res

        self.register(ToolSpec(
            name="web_search",
            description="Live ddgs web search reranked with BM25. Supports 3-Tier OS extremity level=1 (quick fact), 2 (multi-source), 3 (deep research).",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "top_k": {"type": "integer"},
                    "level": {"type": "integer", "enum": [1, 2, 3]},
                },
                "required": ["query"],
            },
            handler=_web_search,
            core=False,
            tags=("web", "search", "research", "ddgs", "internet"),
        ))

        # 11. DEFERRED: multiagentic_tool (Bridge to ALL MultiAgenticSenik/tools/dispatcher.py tools!)
        def _multiagentic_tool(tool_name: str, arguments: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
            from MultiAgenticSenik.tools.dispatcher import execute_tool
            return execute_tool(tool_name, arguments or {})

        self.register(ToolSpec(
            name="multiagentic_tool",
            description="Invoke any tool registered in MultiAgenticSenik's universal dispatcher (vision, diagram, octen, jetson telemetry, compound mission).",
            parameters={
                "type": "object",
                "properties": {
                    "tool_name": {"type": "string"},
                    "arguments": {"type": "object"},
                },
                "required": ["tool_name"],
            },
            handler=_multiagentic_tool,
            core=False,
            tags=("multiagentic", "vision", "diagram", "jetson", "compound", "octen", "face"),
        ))

        # 12. DEFERRED: system_metrics (LIVE CPU/GPU/RAM/disk/uptime telemetry)
        def _system_metrics() -> Dict[str, Any]:
            import platform

            ts = time.time()
            data: Dict[str, Any] = {
                "platform": platform.system(),
                "host": platform.node(),
                "timestamp": round(ts, 3),
                "cpu_percent": None,
                "ram_total_gb": None,
                "ram_available_gb": None,
                "ram_used_percent": None,
                "uptime_seconds": None,
                "uptime_hours": None,
                "uptime_human": None,
                "gpus": [],
                "gpu_count": 0,
            }
            try:
                import psutil  # type: ignore

                vm = psutil.virtual_memory()
                data["cpu_percent"] = round(psutil.cpu_percent(interval=0.35), 1)
                data["cpu_cores_logical"] = psutil.cpu_count(logical=True)
                data["ram_total_gb"] = round(vm.total / (1024 ** 3), 2)
                data["ram_available_gb"] = round(vm.available / (1024 ** 3), 2)
                data["ram_used_percent"] = round(vm.percent, 1)
                up = max(0.0, ts - psutil.boot_time())
                data["uptime_seconds"] = round(up, 1)
                data["uptime_hours"] = round(up / 3600.0, 2)
                d, h, m = int(up // 86400), int((up % 86400) // 3600), int((up % 3600) // 60)
                data["uptime_human"] = f"{d}d {h}h {m}m"
                try:
                    du = psutil.disk_usage(str(self.workspace_dir.anchor or "/"))
                    data["disk_total_gb"] = round(du.total / (1024 ** 3), 2)
                    data["disk_free_gb"] = round(du.free / (1024 ** 3), 2)
                    data["disk_used_percent"] = round(du.percent, 1)
                except Exception:
                    pass
            except Exception as exc:
                data["psutil_error"] = f"{type(exc).__name__}: {exc}"
                if sys.platform == "win32":
                    try:
                        import ctypes

                        up = ctypes.windll.kernel32.GetTickCount64() / 1000.0
                        d, h, m = int(up // 86400), int((up % 86400) // 3600), int((up % 3600) // 60)
                        data["uptime_seconds"] = round(up, 1)
                        data["uptime_hours"] = round(up / 3600.0, 2)
                        data["uptime_human"] = f"{d}d {h}h {m}m"
                    except Exception:
                        pass

            gpus: List[Dict[str, Any]] = []
            try:
                proc = subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    errors="replace",
                    timeout=12,
                )
                if proc.returncode == 0:
                    for line in (proc.stdout or "").splitlines():
                        parts = [p.strip() for p in line.split(",")]
                        if len(parts) < 5:
                            continue

                        def _num(x: str) -> Optional[float]:
                            try:
                                return float(x)
                            except Exception:
                                return None

                        gpus.append({
                            "name": parts[0],
                            "utilization_pct": _num(parts[1]),
                            "memory_used_mb": _num(parts[2]),
                            "memory_total_mb": _num(parts[3]),
                            "temperature_c": _num(parts[4]),
                            "source": "nvidia-smi",
                        })
            except Exception:
                pass

            if not gpus and sys.platform == "win32":
                try:
                    proc = subprocess.run(
                        [
                            "powershell",
                            "-NoProfile",
                            "-NonInteractive",
                            "-Command",
                            "Get-CimInstance Win32_VideoController | "
                            "Select-Object -Property Name,AdapterRAM | ConvertTo-Json -Compress",
                        ],
                        capture_output=True,
                        text=True,
                        errors="replace",
                        timeout=20,
                    )
                    raw = (proc.stdout or "").strip()
                    if raw:
                        parsed = json.loads(raw)
                        if isinstance(parsed, dict):
                            parsed = [parsed]
                        for g in parsed:
                            if not isinstance(g, dict):
                                continue
                            ram = g.get("AdapterRAM")

                            def _mb(val: Any) -> Optional[float]:
                                try:
                                    return round(float(val) / 1048576.0, 0)
                                except Exception:
                                    return None

                            gpus.append({
                                "name": g.get("Name"),
                                "utilization_pct": None,
                                "memory_used_mb": None,
                                "memory_total_mb": _mb(ram),
                                "temperature_c": None,
                                "source": "Win32_VideoController",
                            })
                except Exception:
                    pass

            data["gpus"] = gpus
            data["gpu_count"] = len(gpus)
            return data

        self.register(ToolSpec(
            name="system_metrics",
            description="Live CPU/GPU/RAM/disk/uptime telemetry from the host machine (psutil + nvidia-smi).",
            parameters={"type": "object", "properties": {}},
            handler=_system_metrics,
            core=False,
            tags=("cpu", "gpu", "uptime", "ram", "memory", "disk", "telemetry", "system", "health", "status"),
        ))

        # 13. DEFERRED: check_fleet_health (LIVE organ reachability probes)
        def _tcp_probe(host: str, port: int, timeout: float = 0.6) -> Dict[str, Any]:
            t0 = time.perf_counter()
            try:
                with socket.create_connection((host, int(port)), timeout=timeout):
                    ok = True
            except Exception:
                ok = False
            return {"reachable": ok, "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1)}

        def _check_fleet_health() -> Dict[str, Any]:
            jetson = os.environ.get("JETSON_HOST", "192.168.55.1")
            xhost = os.environ.get("XSENIK_HOST", "10.0.0.29")
            xport = int(os.environ.get("XSENIK_LLM_PORT", "11434"))
            xpport = int(os.environ.get("XSENIK_PORTAL_PORT", "11443"))
            targets: List[Tuple[str, str, int, str]] = [
                ("knox_minicpm5_coder", "127.0.0.1", 18089, "KNOX Tier-2 Coding Worker (MiniCPM5-15B + DSpark :18089)"),
                ("laptop_vulkan_core", "127.0.0.1", 8088, "Senik Vulkan Core (llama.cpp :8088)"),
                ("jetson_morph_hybrid", jetson, 8082, "Senik-Omni-Morph-1.7B-Hybrid (:8082)"),
                ("jetson_morph_lora", jetson, 8086, "Omni-Morph LoRA / telemetry (:8086)"),
                ("jetson_vision", jetson, 8085, "Dual-Tier Vision (:8085)"),
                ("jetson_voice", jetson, 8083, "Voice Lobe (:8083)"),
                ("jetson_senik_max", jetson, 18080, "Senik-Max-27B (:18080)"),
                ("laptop_dense_2b", "127.0.0.1", 18086, "Omni-Morph-2B-Dense (:18086)"),
                ("xsenik_xbox_llm", xhost, xport, "XSenik Xbox Series X (xllama :11434)"),
                ("xsenik_xbox_portal", xhost, xpport, "Xbox Device Portal (:11443)"),
                ("jetson_chameleon_llm", jetson, int(os.environ.get("JETSON_CHAMELEON_PORT", "11434")), "Jetson Chameleon LLM (:11434)"),
                ("jetson_model_manager", jetson, int(os.environ.get("JETSON_ADMIN_PORT", "11435")), "Jetson Auto-Swap Admin (:11435)"),
            ]
            organs: List[Dict[str, Any]] = []
            for name, host, port, role in targets:
                probe = _tcp_probe(host, port)
                organs.append({
                    "name": name,
                    "host": host,
                    "port": port,
                    "role": role,
                    "reachable": probe["reachable"],
                    "latency_ms": probe["latency_ms"],
                })
            organs.append({
                "name": "local_edge_pulse_v2",
                "host": "in-process",
                "port": 0,
                "role": "SENIK-PULSE v2.13 reflex (1.63 MB)",
                "reachable": True,
                "latency_ms": 0.0,
            })
            online = [o["name"] for o in organs if o["reachable"]]
            offline = [o["name"] for o in organs if not o["reachable"]]
            return {
                "jetson_host": jetson,
                "organs": organs,
                "online": online,
                "offline": offline,
                "online_count": len(online),
                "offline_count": len(offline),
            }

        self.register(ToolSpec(
            name="check_fleet_health",
            description="Probe live reachability of the Senik fleet (KNOX MiniCPM5-15B, laptop Vulkan, Jetson morph/vision/voice/max, Xbox Series X XSenik, local_edge).",
            parameters={"type": "object", "properties": {}},
            handler=_check_fleet_health,
            core=False,
            tags=("fleet", "health", "reachable", "jetson", "xbox", "xsenik", "organs", "network", "port", "status", "check"),
        ))

        def _xsenik_status() -> Dict[str, Any]:
            from MultiAgenticSenik.core.xsenik_node import XSenikNode
            node = XSenikNode()
            tel = node.get_telemetry()
            return {
                "mode": node.detect_xbox_mode(tel),
                "host": node.host,
                "reachable": tel.reachable,
                "llm_online": tel.llm_online,
                "active_models": tel.active_models,
                "running_apps": tel.running_apps,
                "cpu_load_pct": tel.cpu_load_pct,
                "gpu_load_pct": tel.gpu_load_pct,
                "ram_used_mb": tel.ram_used_mb,
                "ram_total_mb": tel.ram_total_mb,
                "vram_used_mb": tel.vram_used_mb,
                "app_memory_limit_mb": tel.app_memory_limit_mb,
            }

        self.register(ToolSpec(
            name="xsenik_status",
            description="Query live Xbox Series X XSenik telemetry, active models, running apps, and GAMING_PRIORITY vs SENIK_PRIORITY mode.",
            parameters={"type": "object", "properties": {}},
            handler=_xsenik_status,
            core=False,
            tags=("xbox", "xsenik", "console", "gaming", "telemetry", "vram", "rdna2", "status"),
        ))

        # 14. DEFERRED: knox_guard (Native Rust KNOX Process & RAM Manager CLI)
        def _knox_guard(
            action: str = "status",
            target: str = "",
            top: int = 12,
            filter_tier: str = "all",
        ) -> Dict[str, Any]:
            exe = Path.home() / ".cargo" / "bin" / "knox-guard.exe"
            if not exe.exists():
                return {"ok": False, "error": f"knox-guard.exe not found at {exe}"}
            act = (action or "status").strip().lower()
            allowed = {"status", "list", "inspect", "simulate", "trim", "stop", "ai-mode", "restore"}
            if act not in allowed:
                return {"ok": False, "error": f"Unsupported action '{act}'. Allowed: {sorted(allowed)}"}
            cmd = [str(exe), "--json", act]
            if act == "list":
                cmd.extend(["--top", str(max(1, min(50, int(top)))), "--filter", str(filter_tier or "all")])
            elif act in {"inspect", "stop"}:
                if not target.strip():
                    return {"ok": False, "error": f"action='{act}' requires a non-empty target."}
                cmd.append(target.strip())
            elif act == "simulate":
                parts = [p for p in re.split(r"[,\s]+", target.strip()) if p]
                if not parts:
                    return {"ok": False, "error": "action='simulate' requires one or more target names."}
                cmd.extend(parts)
            elif act == "trim" and target.strip():
                cmd.append(target.strip())
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=25,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            raw = (proc.stdout or "").strip()
            try:
                parsed = json.loads(raw) if raw else {}
            except Exception:
                parsed = {"raw_output": raw}
            return {
                "ok": proc.returncode == 0,
                "action": act,
                "exit_code": proc.returncode,
                "result": parsed,
                "stderr": (proc.stderr or "").strip()[:400],
            }

        self.register(ToolSpec(
            name="knox_guard",
            description="Control KNOX Guard native Rust RAM & process manager (status, list, inspect, simulate, trim, stop non-OS apps, ai-mode, restore).",
            parameters={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["status", "list", "inspect", "simulate", "trim", "stop", "ai-mode", "restore"],
                    },
                    "target": {"type": "string"},
                    "top": {"type": "integer"},
                    "filter_tier": {"type": "string"},
                },
                "required": ["action"],
            },
            handler=_knox_guard,
            core=False,
            tags=("knox", "guard", "ram", "memory", "process", "trim", "stop", "ai-mode", "cleanup", "system"),
        ))

        # 15. DEFERRED: apply_search_replace (Agentless AST Skeleton + Tolerant SEARCH/REPLACE Patcher)
        def _apply_search_replace_tool(path: str, patch_text: str, check_ast: bool = True) -> Dict[str, Any]:
            from MultiAgenticSenik.morph_harness.agentless_patcher import (
                apply_search_replace,
                extract_ast_skeleton,
                parse_search_replace_blocks,
            )
            p = self._safe_resolve(path)
            if not p.exists():
                return {"ok": False, "error": f"File not found: {path}"}
            src = p.read_text(encoding="utf-8", errors="replace")
            blocks = parse_search_replace_blocks(patch_text, default_file=path)
            if not blocks:
                return {"ok": False, "error": "No SEARCH/REPLACE blocks parsed", "skeleton": extract_ast_skeleton(src)[:800]}
            res = apply_search_replace(src, blocks, check_ast=bool(check_ast) and p.suffix == ".py")
            if res["all_applied"] and res["ast_ok"]:
                p.write_text(res["patched_source"], encoding="utf-8")
                return {"ok": True, "path": path, "applied": res["applied"], "methods": res["methods"], "ast_ok": res["ast_ok"]}
            return {"ok": False, "path": path, "applied": res["applied"], "methods": res["methods"], "ast_ok": res["ast_ok"], "ast_error": res["ast_error"]}

        self.register(ToolSpec(
            name="apply_search_replace",
            description="Apply fenced SEARCH/REPLACE blocks (4-level fuzzy cascade + AST check) to a workspace file.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "patch_text": {"type": "string"},
                    "check_ast": {"type": "boolean"},
                },
                "required": ["path", "patch_text"],
            },
            handler=_apply_search_replace_tool,
            core=False,
            tags=("patch", "search", "replace", "edit", "code", "swebench", "ast", "diff"),
        ))

        # 15a. DEFERRED: git_ops (safe read-only git inspection)
        def _git_ops(action: str = "status", path: str = ".", max_lines: int = 60) -> Dict[str, Any]:
            act = (action or "status").strip().lower()
            cmd_map = {
                "status": ["git", "status", "-sb"],
                "diff": ["git", "diff", "--stat"],
                "log": ["git", "log", "--oneline", "-n", "12"],
                "branch": ["git", "branch", "-vv"],
            }
            if act not in cmd_map:
                return {"ok": False, "error": f"Unsupported git_ops action '{act}'. Allowed: {sorted(cmd_map)}"}
            cwd = self._safe_resolve(path)
            if cwd.is_file():
                cwd = cwd.parent
            proc = subprocess.run(
                cmd_map[act],
                cwd=str(cwd),
                capture_output=True,
                text=True,
                errors="replace",
                timeout=15,
            )
            out = (proc.stdout or proc.stderr or "").strip().splitlines()
            return {
                "ok": proc.returncode == 0,
                "action": act,
                "exit_code": proc.returncode,
                "lines": out[: max(1, min(200, int(max_lines)))],
            }

        self.register(ToolSpec(
            name="git_ops",
            description="Safe read-only git inspection inside workspace (status, diff, log, branch).",
            parameters={
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["status", "diff", "log", "branch"]},
                    "path": {"type": "string"},
                    "max_lines": {"type": "integer"},
                },
            },
            handler=_git_ops,
            core=False,
            tags=("git", "status", "diff", "log", "branch", "repo", "vcs"),
        ))

        # 15b. DEFERRED: python_check (AST + py_compile pre-flight verification)
        def _python_check(path: str) -> Dict[str, Any]:
            import ast as _ast
            import py_compile as _pyc

            fp = self._safe_resolve(path)
            if not fp.is_file():
                raise FileNotFoundError(f"File not found: {path}")
            src = fp.read_text(encoding="utf-8", errors="replace")
            try:
                tree = _ast.parse(src, filename=str(fp))
                _pyc.compile(str(fp), doraise=True)
            except SyntaxError as exc:
                return {
                    "ok": False,
                    "path": path,
                    "error": f"SyntaxError at line {exc.lineno}, col {exc.offset}: {exc.msg}",
                    "lineno": exc.lineno,
                }
            except Exception as exc:
                return {"ok": False, "path": path, "error": str(exc)}
            funcs = [n.name for n in _ast.walk(tree) if isinstance(n, (_ast.FunctionDef, _ast.AsyncFunctionDef))]
            classes = [n.name for n in _ast.walk(tree) if isinstance(n, _ast.ClassDef)]
            return {
                "ok": True,
                "path": path,
                "lines": len(src.splitlines()),
                "classes": classes[:30],
                "functions": funcs[:40],
            }

        self.register(ToolSpec(
            name="python_check",
            description="Verify Python syntax (AST + py_compile) and report classes/functions with exact error lines.",
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
            handler=_python_check,
            core=False,
            tags=("python", "ast", "syntax", "compile", "lint", "verify", "check"),
        ))

        # 15c. DEFERRED: fetch_url (clean HTTP/HTML text reader with scheme guard)
        def _fetch_url(url: str, max_chars: int = 2500) -> Dict[str, Any]:
            import urllib.request as _ureq
            u = (url or "").strip()
            if not re.match(r"^https?://", u, re.I):
                return {"ok": False, "error": "Only http:// and https:// URLs are allowed."}
            req = _ureq.Request(u, headers={"User-Agent": "SenikMorphHarness/1.0"})
            with _ureq.urlopen(req, timeout=10.0) as resp:
                raw = resp.read(250_000).decode("utf-8", errors="replace")
                status = int(resp.status)
            txt = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw, flags=re.S | re.I)
            txt = re.sub(r"<[^>]+>", " ", txt)
            txt = re.sub(r"\s+", " ", txt).strip()
            return {"ok": status == 200, "status": status, "url": u, "text": txt[: max(100, min(8000, int(max_chars)))]}

        self.register(ToolSpec(
            name="fetch_url",
            description="Fetch a web page over HTTP/HTTPS and return cleaned readable text.",
            parameters={
                "type": "object",
                "properties": {
                    "url": {"type": "string"},
                    "max_chars": {"type": "integer"},
                },
                "required": ["url"],
            },
            handler=_fetch_url,
            core=False,
            tags=("http", "url", "web", "fetch", "docs", "read"),
        ))

        # 15d. DEFERRED: workspace_snapshot (compact tree + counts)
        def _workspace_snapshot(max_depth: int = 2, max_entries: int = 60) -> Dict[str, Any]:
            md = max(1, min(4, int(max_depth)))
            me = max(10, min(200, int(max_entries)))
            entries: List[str] = []
            for p in sorted(self.workspace_dir.rglob("*")):
                rel = p.relative_to(self.workspace_dir)
                if any(part.startswith(".") or part in ("__pycache__", "node_modules", "venv") for part in rel.parts):
                    continue
                if len(rel.parts) > md:
                    continue
                entries.append(str(rel).replace("\\", "/") + ("/" if p.is_dir() else ""))
                if len(entries) >= me:
                    break
            return {"workspace": str(self.workspace_dir), "count": len(entries), "entries": entries}

        self.register(ToolSpec(
            name="workspace_snapshot",
            description="Return a compact directory tree snapshot of the current workspace.",
            parameters={
                "type": "object",
                "properties": {
                    "max_depth": {"type": "integer"},
                    "max_entries": {"type": "integer"},
                },
            },
            handler=_workspace_snapshot,
            core=False,
            tags=("workspace", "tree", "snapshot", "structure", "files"),
        ))

        # 15e. DEFERRED: doc_showcase (generate verified Markdown engineering report)
        def _doc_showcase(
            title: str,
            summary: str,
            files_changed: Optional[List[str]] = None,
            test_results: str = "",
            output_path: str = "",
        ) -> Dict[str, Any]:
            files_md = "\n".join(f"- `{f}`" for f in (files_changed or [])) or "- (none)"
            doc = (
                f"# {title.strip()}\n\n"
                f"**Generated:** {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n"
                f"## Summary\n{summary.strip()}\n\n"
                f"## Files Changed\n{files_md}\n\n"
                f"## Verification & Test Results\n{test_results.strip() or 'Verified.'}\n"
            )
            written = ""
            if output_path.strip():
                fp = self._safe_resolve(output_path.strip())
                fp.parent.mkdir(parents=True, exist_ok=True)
                fp.write_text(doc, encoding="utf-8")
                written = str(fp)
            return {"ok": True, "title": title, "written_path": written, "markdown": doc}

        self.register(ToolSpec(
            name="doc_showcase",
            description="Generate a structured Markdown engineering showcase & verification report (optionally saving to a file).",
            parameters={
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "summary": {"type": "string"},
                    "files_changed": {"type": "array", "items": {"type": "string"}},
                    "test_results": {"type": "string"},
                    "output_path": {"type": "string"},
                },
                "required": ["title", "summary"],
            },
            handler=_doc_showcase,
            core=False,
            tags=("doc", "document", "showcase", "report", "markdown", "summary"),
        ))

        # 16+. Antigravity-Grade Tool Suite (manage_task, schedule, search_web, colab-mcp, tokenade, UI, skills)
        from MultiAgenticSenik.morph_harness.antigravity_tools import register_antigravity_tools
        register_antigravity_tools(self)

    def list_all_names(self, include_hidden: bool = False) -> List[str]:
        if include_hidden:
            return sorted(self._tools.keys())
        return sorted(name for name, spec in self._tools.items() if spec.is_visible())


# ---------------------------------------------------------------------------
# 2. SKILL.md Progressive-Disclosure Skill Manager & Self-Authoring Engine
# ---------------------------------------------------------------------------
@dataclass
class SkillBundle:
    name: str
    description: str
    regimes: List[str]
    triggers: List[str]
    version: str
    author: str
    body: str
    path: Path

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "regimes": self.regimes,
            "triggers": self.triggers,
            "version": self.version,
            "author": self.author,
            "path": str(self.path),
        }


class SkillManager:
    """Three-tier progressive-disclosure SKILL.md registry + autonomous skill creator."""

    def __init__(self, skills_dir: Path) -> None:
        self.skills_dir = Path(skills_dir).resolve()
        self.skills_dir.mkdir(parents=True, exist_ok=True)
        self._skills: Dict[str, SkillBundle] = {}
        self._seed_default_skills()
        self.reload()

    def _seed_default_skills(self) -> None:
        seeds = {
            "senik-code-surgeon": (
                "---\n"
                "name: senik-code-surgeon\n"
                "description: Precision multi-file coding, AST pre-flight, and test-driven patching.\n"
                "regimes: [CODE_SURGEON, PLAN_ARCHITECT]\n"
                "triggers: [python, pytest, bug, fix, refactor, patch, syntax]\n"
                "version: 1.0\n"
                "author: Senik\n"
                "---\n"
                "# Senik Code Surgeon Procedure\n"
                "1. Inspect exact target symbols via `read_file` or `search_code` before editing.\n"
                "2. Check edge cases (empty inputs, None, boundary indices, encoding).\n"
                "3. Apply clean atomic edits and run `run_pytest` or AST syntax verification before finishing.\n"
            ),
            "senik-self-evolution": (
                "---\n"
                "name: senik-self-evolution\n"
                "description: Two-timescale PACE + RRSI harness evolution with Full SIM provenance.\n"
                "regimes: [PLAN_ARCHITECT, SYSTEM_OPS]\n"
                "triggers: [evolve, harness, improve yourself, self-improve, sim, pace, retrain]\n"
                "version: 1.0\n"
                "author: Senik\n"
                "---\n"
                "# Senik Self-Evolution Procedure\n"
                "1. Cluster raw execution traces by `(verifier_cause, causal_status, agent_mechanism)`.\n"
                "2. Run Prompt Evolution (`prompt_overlays.json`) until saturation (epsilon=0.01).\n"
                "3. Only then propose atomic Python hook updates gated by dynamic holdout (delta=0.02) and AXIOM leakage critic.\n"
                "4. Append EVERY attempt (accepted or regressed) to Full SIM and harvest HELIX SFT/DPO trajectories.\n"
            ),
            "senik-jetson-edge-ops": (
                "---\n"
                "name: senik-jetson-edge-ops\n"
                "description: Jetson Orin Nano 8GB unified RAM safety and LoRA hot-swap hygiene.\n"
                "regimes: [SYSTEM_OPS, OMNI_COMPOUND]\n"
                "triggers: [jetson, 192.168.55.1, lora, vram, oom, 8082, 8086, senik-max]\n"
                "version: 1.0\n"
                "author: Senik\n"
                "---\n"
                "# Jetson Orin Nano Edge Hygiene\n"
                "- Unified RAM ceiling is 7,619 MiB; keep tool manifests <= 550 tokens when running Senik-Max-27B on Jetson.\n"
                "- Always serialize `:8082/:8086` LoRA hot-swaps and clear adapters back to 0.0 after completion.\n"
                "- Restore `15W` power mode after any `MAXN_SUPER` burst.\n"
            ),
        }
        for slug, content in seeds.items():
            skill_file = self.skills_dir / slug / "SKILL.md"
            if not skill_file.is_file():
                skill_file.parent.mkdir(parents=True, exist_ok=True)
                skill_file.write_text(content, encoding="utf-8")

    @staticmethod
    def _parse_frontmatter(text: str) -> Tuple[Dict[str, Any], str]:
        m = re.match(r"^---\s*\r?\n(.*?)\r?\n---\s*\r?\n(.*)$", text, flags=re.S)
        if not m:
            return {}, text.strip()
        fm_raw, body = m.group(1), m.group(2).strip()
        meta: Dict[str, Any] = {}
        for ln in fm_raw.splitlines():
            if ":" not in ln:
                continue
            k, v = ln.split(":", 1)
            k, v = k.strip(), v.strip()
            if v.startswith("[") and v.endswith("]"):
                meta[k] = [x.strip().strip("'\"") for x in v[1:-1].split(",") if x.strip()]
            else:
                meta[k] = v.strip("'\"")
        return meta, body

    def reload(self) -> int:
        self._skills.clear()
        repo_root = Path(__file__).resolve().parents[2]
        skill_roots = [
            self.skills_dir,
            repo_root / ".agents" / "skills",
            Path.home() / ".gemini" / "config" / "skills",
        ]
        for sroot in skill_roots:
            if not sroot.is_dir():
                continue
            is_local = sroot.resolve() == self.skills_dir.resolve()
            for sf in sorted(sroot.glob("*/SKILL.md")):
                try:
                    raw_text = sf.read_text(encoding="utf-8", errors="replace")
                    meta, body = self._parse_frontmatter(raw_text)
                    name = str(meta.get("name") or sf.parent.name).strip()
                    if not name or name in self._skills:
                        continue
                    # For global ~/.gemini/config/skills, only sync Senik/Quota skills
                    if not is_local and sroot == Path.home() / ".gemini" / "config" / "skills":
                        low_n = name.lower()
                        if not any(k in low_n for k in ("senik", "quota", "diagram", "pdf")):
                            continue
                    desc = str(meta.get("description") or "")
                    trigs = [str(t).lower() for t in (meta.get("triggers") or [])]
                    if not trigs:
                        trigs = [
                            tok for tok in re.findall(r"[a-z0-9]{3,}", f"{name.replace('-', ' ')} {desc[:180]}".lower())
                            if tok not in {"the", "and", "for", "with", "use", "when", "this", "that", "from", "into", "your"}
                        ][:10]
                    regs = [str(r).upper() for r in (meta.get("regimes") or [])] or ["CODE_SURGEON", "PLAN_ARCHITECT", "SYSTEM_OPS"]
                    self._skills[name] = SkillBundle(
                        name=name,
                        description=desc[:260],
                        regimes=regs,
                        triggers=trigs,
                        version=str(meta.get("version") or "1.0"),
                        author=str(meta.get("author") or "Senik"),
                        body=body[:1200],
                        path=sf,
                    )
                except Exception:
                    continue
        return len(self._skills)

    def create_skill(
        self,
        name: str,
        description: str,
        instructions: str,
        regimes: Optional[List[str]] = None,
        triggers: Optional[List[str]] = None,
        author: str = "Senik (Autonomous)",
    ) -> SkillBundle:
        """Lets Senik author, persist, and hot-activate a brand new SKILL.md bundle!"""
        slug = re.sub(r"[^a-z0-9_-]+", "-", (name or "").strip().lower()).strip("-")
        if not slug:
            raise ValueError("Skill name must contain alphanumeric characters.")
        reg_list = [r.strip().upper() for r in (regimes or ["CODE_SURGEON", "PLAN_ARCHITECT"]) if r.strip()]
        trig_list = [t.strip().lower() for t in (triggers or slug.split("-")) if t.strip()]

        md = (
            "---\n"
            f"name: {slug}\n"
            f"description: {description.strip()}\n"
            f"regimes: [{', '.join(reg_list)}]\n"
            f"triggers: [{', '.join(trig_list)}]\n"
            "version: 1.0\n"
            f"author: {author}\n"
            "---\n"
            f"{instructions.strip()}\n"
        )
        sf = self.skills_dir / slug / "SKILL.md"
        sf.parent.mkdir(parents=True, exist_ok=True)
        sf.write_text(md, encoding="utf-8")
        self.reload()
        return self._skills[slug]

    def activate_for_turn(self, prompt: str, regime_name: str, max_active: int = 2) -> Tuple[List[SkillBundle], str]:
        """Progressive disclosure: injects full body ONLY for matched skills; compact index otherwise."""
        low = (prompt or "").lower()
        scored: List[Tuple[int, SkillBundle]] = []
        for sk in self._skills.values():
            score = 0
            if regime_name.upper() in sk.regimes:
                score += 2
            score += sum(3 for t in sk.triggers if t in low)
            if sk.name.replace("-", " ") in low or sk.name in low:
                score += 5
            if score >= 3:
                scored.append((score, sk))

        scored.sort(key=lambda kv: kv[0], reverse=True)
        active = [s for _, s in scored[:max_active]]
        if not active:
            return [], ""
        blocks = [f"### SKILL: {s.name} (v{s.version})\n{s.body}" for s in active]
        return active, "\n\n".join(blocks)

    def list_skills(self) -> List[Dict[str, Any]]:
        return [s.to_summary_dict() for s in self._skills.values()]
