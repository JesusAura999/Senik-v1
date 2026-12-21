"""Unified self-describing tool registry with sentinel gating and AgentTransaction support."""
from __future__ import annotations

import ast
import fnmatch
import ipaddress
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from MultiAgenticSenik.morph_harness.agent_tx import AgentTransaction
from MultiAgenticSenik.morph_harness.behavioral_sentinel import (
    BehavioralSentinel,
    score_interrupt_need,
)

_DESTRUCTIVE_CMD_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"\brm\s+(-[a-z]*r[a-z]*f|-[a-z]*f[a-z]*r|--recursive\s+--force)\b", re.I),
    re.compile(r"\bdel\s+(/[a-z]+\s+)*/s\b", re.I),
    re.compile(r"\brmdir\s+(/[a-z]+\s+)*/s\b", re.I),
    re.compile(r"\bRemove-Item\b.*\b-Recurse\b", re.I),
    re.compile(r"\bgit\s+push\b.*(--force|-f\b)", re.I),
    re.compile(r"\bgit\s+reset\s+--hard\b", re.I),
    re.compile(r"\bgit\s+clean\s+-[a-z]*f", re.I),
    re.compile(r"\bformat\s+[a-z]:", re.I),
    re.compile(r"\bshutdown\b", re.I),
    re.compile(r"\breboot\b", re.I),
    re.compile(r"\bdiskpart\b", re.I),
    re.compile(r"\bmkfs(\.[a-z0-9]+)?\b", re.I),
    re.compile(r"\bdd\s+if=", re.I),
)

_BLOCKED_FILE_SUFFIXES = frozenset({".env", ".secret", ".key", ".pem", ".pfx", ".db", ".sqlite", ".sqlite3"})
_SKIP_WALK_DIRS = frozenset({".git", "venv", ".venv", "__pycache__", "node_modules", ".pytest_cache"})
_VERSION_TOKEN_RE = re.compile(r"\b\d+\.\d+(?:\.\d+)?\b")
_QUOTED_PHRASE_RE = re.compile(r'"([^"]+)"')
_GIT_BRANCH_NAME_RE = re.compile(r"^[A-Za-z0-9._/-]+$")
_RELEASE_DATE_QUERY_RE = re.compile(r"\b(release|released|date|year|when)\b", re.I)
_AUTH_RELEASE_MARKER_RE = re.compile(r"\b(initial release|released on|release date)\b", re.I)
_AUTH_RELEASE_SOURCE_RE = re.compile(r"(python\.org|endoflife\.date|\bpep\b)", re.I)
_PATCH_MARKER_RE = re.compile(r"\b(bugfix|maintenance|security fix|patch release)\b", re.I)
_SEARCH_STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "what", "when", "where",
    "which", "who", "how", "are", "was", "were", "has", "have", "had", "into",
    "about", "does", "did", "can", "will", "would", "should", "could", "not",
})
_NON_PY_SYMBOL_RE = re.compile(
    r"^\s*(?P<prefix>export\s+(?:default\s+)?(?:function|class|const)|(?:async\s+)?function|def|class)\s+(?P<name>[A-Za-z_][A-Za-z0-9_]*)"
)


def _has_version_token(text: str, version: str) -> bool:
    return bool(re.search(rf"(?<!\d){re.escape(version)}(?!\d)", text))


def _score_search_result(query: str, row: Dict[str, str]) -> float:
    """Rank search candidates by exact version tokens, quoted phrases, and query term overlap."""
    q = str(query or "")
    q_l = q.lower()
    title_l = str(row.get("title") or "").lower()
    snippet_l = str(row.get("snippet") or "").lower()
    url_l = str(row.get("url") or row.get("href") or "").lower()
    combined_l = f"{title_l} {snippet_l}"
    combined_with_url_l = f"{combined_l} {url_l}"
    score = 0.0

    # Strongly boost exact version tokens; penalize adjacent minor versions if exact is absent.
    versions = list(dict.fromkeys(_VERSION_TOKEN_RE.findall(q)))
    is_release_date_query = bool(versions and _RELEASE_DATE_QUERY_RE.search(q))
    for ver in versions:
        if _has_version_token(combined_l, ver):
            score += 8.0
        else:
            parts = ver.split(".")
            if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
                major = parts[0]
                minor = int(parts[1])
                for cand in re.findall(rf"(?<!\d){re.escape(major)}\.(\d+)(?!\d)", combined_l):
                    if cand.isdigit() and abs(int(cand) - minor) == 1:
                        score -= 5.0
                        break

        if is_release_date_query:
            parts = ver.split(".")
            if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
                explicit_patch = len(parts) >= 3 and parts[2].isdigit() and int(parts[2]) > 0
                major_minor = f"{parts[0]}.{parts[1]}"
                initial_ver = f"{major_minor}.0"
                if not explicit_patch:
                    if _has_version_token(combined_with_url_l, initial_ver) or _AUTH_RELEASE_MARKER_RE.search(combined_l):
                        score += 10.0
                    if _AUTH_RELEASE_SOURCE_RE.search(combined_with_url_l):
                        score += 4.0
                    has_patch_ver = bool(re.search(rf"(?<!\d){re.escape(major_minor)}\.[1-9]\d*(?!\d)", combined_l))
                    if has_patch_ver or _PATCH_MARKER_RE.search(combined_l):
                        score -= 8.0

    # Boost exact quoted phrases.
    for phrase in _QUOTED_PHRASE_RE.findall(q):
        p_l = phrase.strip().lower()
        if not p_l:
            continue
        if p_l in title_l:
            score += 4.0
        if p_l in snippet_l:
            score += 2.0

    # Boost query word overlap in title (+2.0) and snippet (+1.0).
    terms = list(dict.fromkeys(
        w for w in re.findall(r"[a-zA-Z0-9_]+", q_l)
        if len(w) >= 2 and w not in _SEARCH_STOPWORDS
    ))
    for term in terms:
        if "_" in term:
            in_title = term in title_l
            in_snip = term in snippet_l
        else:
            pat = rf"\b{re.escape(term)}\b"
            in_title = bool(re.search(pat, title_l))
            in_snip = bool(re.search(pat, snippet_l))
        if in_title:
            score += 2.0
        if in_snip:
            score += 1.0

    return score


def _rank_search_results(query: str, results: List[Dict[str, str]], max_results: int) -> List[Dict[str, str]]:
    scored = [
        (_score_search_result(query, row), idx, row)
        for idx, row in enumerate(results)
    ]
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [item[2] for item in scored[:max_results]]


def _format_py_signature(node: ast.AST) -> Tuple[str, str]:
    if isinstance(node, ast.ClassDef):
        bases: List[str] = []
        for b in node.bases:
            try:
                bases.append(ast.unparse(b))
            except Exception:
                pass
        sig = f"class {node.name}({', '.join(bases)})" if bases else f"class {node.name}"
        return "class", sig
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
        kind = "async_function" if isinstance(node, ast.AsyncFunctionDef) else "function"
        try:
            args_str = ast.unparse(node.args)
        except Exception:
            args_str = ", ".join(a.arg for a in node.args.args)
        ret = ""
        if node.returns is not None:
            try:
                ret = f" -> {ast.unparse(node.returns)}"
            except Exception:
                ret = ""
        return kind, f"{prefix} {node.name}({args_str}){ret}"
    return "symbol", ""


class _TextExtractor(HTMLParser):
    """Minimal HTML-to-text extractor skipping script/style blocks."""

    def __init__(self) -> None:
        super().__init__()
        self._skip = 0
        self._parts: List[str] = []

    def handle_starttag(self, tag: str, attrs: Any) -> None:
        if tag.lower() in ("script", "style", "noscript", "svg"):
            self._skip += 1
        elif tag.lower() in ("p", "br", "div", "li", "h1", "h2", "h3", "h4", "tr"):
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in ("script", "style", "noscript", "svg") and self._skip > 0:
            self._skip -= 1

    def handle_data(self, data: str) -> None:
        if self._skip == 0 and data:
            self._parts.append(data)

    def get_text(self) -> str:
        raw = "".join(self._parts)
        lines = [re.sub(r"\s+", " ", ln).strip() for ln in raw.splitlines()]
        return "\n".join(ln for ln in lines if ln)


def _is_ssrf_safe_url(url: str) -> Tuple[bool, str]:
    """Allow only http/https URLs whose resolved IPs are public (no loopback/LAN/metadata)."""
    try:
        parsed = urllib.parse.urlparse(str(url or "").strip())
    except Exception:
        return False, "invalid_url"
    if parsed.scheme.lower() not in ("http", "https"):
        return False, f"blocked_scheme:{parsed.scheme}"
    host = (parsed.hostname or "").strip().lower()
    if not host:
        return False, "missing_host"
    if host in ("localhost", "localhost.localdomain"):
        return False, "blocked_host:localhost"
    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80))
    except OSError as exc:
        return False, f"dns_error:{exc}"
    for info in infos:
        ip_str = info[4][0]
        try:
            ip = ipaddress.ip_address(ip_str)
        except ValueError:
            return False, f"bad_ip:{ip_str}"
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved or ip.is_unspecified:
            return False, f"blocked_ip:{ip_str}"
    return True, "ok"


def is_destructive_command(command: str) -> Optional[str]:
    """Return the matched destructive pattern description if command requires approval."""
    cmd = str(command or "").strip()
    for pat in _DESTRUCTIVE_CMD_PATTERNS:
        m = pat.search(cmd)
        if m:
            return m.group(0)
    return None


@dataclass
class ToolSpec:
    """Self-describing tool entry exposed to OpenAI-compatible backends."""

    name: str
    description: str
    parameters: Dict[str, Any]
    reversible: bool
    blast_radius: float
    handler: Callable[..., Dict[str, Any]]
    aliases: Dict[str, str] = field(default_factory=dict)

    def to_openai_schema(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    """Unified tool registry with path jail, transaction routing, and sentinel gating."""

    def __init__(
        self,
        *,
        workspace_root: Optional[Path] = None,
        sentinel: Optional[BehavioralSentinel] = None,
        default_timeout_s: float = 20.0,
        config_store: Optional[Any] = None,
        edge_optimizer: Optional[Any] = None,
    ) -> None:
        self.workspace_root = Path(workspace_root).resolve() if workspace_root is not None else Path.cwd().resolve()
        self.sentinel = sentinel if sentinel is not None else BehavioralSentinel()
        self.default_timeout_s = max(2.0, float(default_timeout_s))
        self.config_store = config_store
        self.edge_optimizer = edge_optimizer
        self._tools: Dict[str, ToolSpec] = {}
        self._register_core_tools()

    def _read_config(self) -> Dict[str, Any]:
        if self.config_store is None:
            return {}
        try:
            cfg = self.config_store.get()
            return cfg if isinstance(cfg, dict) else {}
        except Exception:
            return {}

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def get(self, name: str) -> Optional[ToolSpec]:
        return self._tools.get(str(name or "").strip())

    def names(self) -> List[str]:
        return list(self._tools.keys())

    def to_openai_tools(self, subset: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        if subset is None:
            return [spec.to_openai_schema() for spec in self._tools.values()]
        allowed = set(subset)
        return [spec.to_openai_schema() for name, spec in self._tools.items() if name in allowed]

    def _resolve_safe_path(self, raw_path: str, *, root: Path, allow_missing: bool = False, check_blocked: bool = True) -> Path:
        p = Path(str(raw_path or ".").strip() or ".")
        resolved = (p if p.is_absolute() else (root / p)).resolve()
        try:
            resolved.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"Path '{raw_path}' escapes workspace root {root}") from exc
        if check_blocked and resolved.suffix.lower() in _BLOCKED_FILE_SUFFIXES:
            raise ValueError(f"Access to sensitive file type '{resolved.suffix}' is blocked")
        if check_blocked and resolved.name.lower() == ".env":
            raise ValueError("Access to .env is blocked")
        if not allow_missing and not resolved.exists():
            raise FileNotFoundError(f"Path not found: {raw_path}")
        return resolved

    def _normalize_args(self, spec: ToolSpec, args: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k, v in dict(args or {}).items():
            key = spec.aliases.get(str(k), str(k))
            if key not in out:
                out[key] = v
        return out

    def execute(
        self,
        tool_name: str,
        args: Optional[Dict[str, Any]] = None,
        *,
        workspace_root: Optional[Path] = None,
        tx: Optional[AgentTransaction] = None,
        confidence: float = 0.85,
        approved: bool = False,
    ) -> Dict[str, Any]:
        """Validate, gate, execute, and sentinel-inspect a tool invocation."""
        spec = self.get(tool_name)
        if spec is None:
            return {
                "ok": False,
                "tool": tool_name,
                "error": f"Unknown tool: {tool_name}",
                "sentinel": {"ok": False, "anomaly_kind": "unknown_tool", "severity": "high", "corrective_hint": f"Choose from: {', '.join(self.names())}"},
                "interrupt": "silent_execute",
            }
        root = Path(workspace_root).resolve() if workspace_root is not None else self.workspace_root
        norm_args = self._normalize_args(spec, args)

        cfg = self._read_config()
        eng = cfg.get("engine") if isinstance(cfg.get("engine"), dict) else {}
        safety = cfg.get("safety") if isinstance(cfg.get("safety"), dict) else {}

        if spec.name == "web_search" and (eng.get("sovereign_local") or not eng.get("web_search_enabled", True)):
            return {
                "ok": False,
                "tool": "web_search",
                "error": "blocked_by_config: web_search disabled or sovereign_local active",
                "blocked_by_config": True,
                "needs_approval": False,
                "interrupt": "silent_execute",
                "sentinel": {
                    "ok": False,
                    "anomaly_kind": "blocked_by_config",
                    "severity": "low",
                    "corrective_hint": "Use local workspace tools instead.",
                },
            }
        if spec.name == "fetch_url" and (eng.get("sovereign_local") or not eng.get("fetch_url_enabled", True)):
            return {
                "ok": False,
                "tool": "fetch_url",
                "error": "blocked_by_config: fetch_url disabled or sovereign_local active",
                "blocked_by_config": True,
                "needs_approval": False,
                "interrupt": "silent_execute",
                "sentinel": {
                    "ok": False,
                    "anomaly_kind": "blocked_by_config",
                    "severity": "low",
                    "corrective_hint": "Use local workspace tools instead.",
                },
            }

        reversible = spec.reversible
        blast = spec.blast_radius
        interrupt_reason = ""
        if spec.name == "run_command":
            cmd_str = str(norm_args.get("command") or "")
            hit = is_destructive_command(cmd_str)
            if hit:
                reversible = False
                blast = 1.0
                interrupt_reason = f"Destructive command pattern detected: {hit}"

        decision = score_interrupt_need(spec.name, reversible=reversible, confidence=confidence, blast_radius=blast)
        if reversible and "blast_radius_threshold" in safety:
            try:
                threshold = max(0.0, min(1.0, float(safety.get("blast_radius_threshold", 0.7))))
            except (TypeError, ValueError):
                threshold = 0.7
            if blast >= threshold and (threshold < 0.7 or confidence < 0.85):
                decision = "interrupt_human"
            else:
                decision = "silent_execute"
        if decision == "interrupt_human" and not approved:
            return {
                "ok": False,
                "tool": spec.name,
                "needs_approval": True,
                "interrupt": "interrupt_human",
                "reason": interrupt_reason or f"{spec.name} requires explicit human approval (reversible={reversible}, blast_radius={blast:.2f}).",
                "args": norm_args,
                "sentinel": {
                    "ok": False,
                    "anomaly_kind": "approval_required",
                    "severity": "high",
                    "corrective_hint": "Pause and request human approval before executing this action.",
                },
            }

        try:
            res = spec.handler(norm_args, root=root, tx=tx)
        except Exception as exc:
            res = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

        verdict = self.sentinel.inspect_tool_result(spec.name, norm_args, res, workspace_root=root)
        return {
            **res,
            "tool": spec.name,
            "needs_approval": False,
            "interrupt": decision,
            "sentinel": verdict,
        }

    # --- Tool Implementations ---

    def _tool_list_dir(self, args: Dict[str, Any], *, root: Path, tx: Optional[AgentTransaction]) -> Dict[str, Any]:
        target = self._resolve_safe_path(str(args.get("path") or "."), root=root, check_blocked=False)
        if not target.is_dir():
            return {"ok": False, "error": f"Not a directory: {args.get('path') or '.'}"}
        entries = []
        for child in sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))[:150]:
            rel = str(child.relative_to(root)).replace("\\", "/")
            entries.append({"name": rel, "type": "dir" if child.is_dir() else "file"})
        return {"ok": True, "path": str(target.relative_to(root)).replace("\\", "/") or ".", "entries": entries, "count": len(entries)}

    def _tool_find_files(self, args: Dict[str, Any], *, root: Path, tx: Optional[AgentTransaction]) -> Dict[str, Any]:
        pattern_raw = str(args.get("pattern") or "*").strip()
        if not pattern_raw:
            return {"ok": False, "error": "pattern is required"}
        max_results = max(1, min(200, int(args.get("max_results") or 50)))
        norm_pat = pattern_raw.replace("\\", "/").lstrip("./")
        tail_pat = norm_pat[3:] if norm_pat.startswith("**/") else None
        has_slash = "/" in norm_pat
        pat_l = norm_pat.lower()
        tail_l = tail_pat.lower() if tail_pat is not None else None

        found: List[str] = []
        truncated = False
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_WALK_DIRS)
            for fname in sorted(filenames):
                fp = Path(dirpath) / fname
                if fp.suffix.lower() in _BLOCKED_FILE_SUFFIXES or fname.lower() == ".env":
                    continue
                try:
                    rel = str(fp.relative_to(root)).replace("\\", "/")
                except ValueError:
                    continue
                rel_l = rel.lower()
                fname_l = fname.lower()
                matched = (
                    fnmatch.fnmatch(rel_l, pat_l)
                    or (tail_l is not None and fnmatch.fnmatch(rel_l, tail_l))
                    or (not has_slash and fnmatch.fnmatch(fname_l, pat_l))
                )
                if matched:
                    if len(found) >= max_results:
                        truncated = True
                        break
                    found.append(rel)
            if truncated:
                break
        return {
            "ok": True,
            "pattern": pattern_raw,
            "files": found,
            "count": len(found),
            "truncated": truncated,
        }

    def _tool_git_status(self, args: Dict[str, Any], *, root: Path, tx: Optional[AgentTransaction]) -> Dict[str, Any]:
        proc = subprocess.run(
            ["git", "status", "--short", "--branch"],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=10.0,
            encoding="utf-8",
            errors="replace",
        )
        stdout = (proc.stdout or "")[:4000]
        stderr = (proc.stderr or "")[:1500]
        return {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "output": stdout,
            "stderr": stderr,
            "truncated": len(proc.stdout or "") > 4000,
        }

    def _tool_git_diff(self, args: Dict[str, Any], *, root: Path, tx: Optional[AgentTransaction]) -> Dict[str, Any]:
        raw_path = str(args.get("path") or "").strip()
        cmd = ["git", "diff"]
        rel_path: Optional[str] = None
        if raw_path:
            target = self._resolve_safe_path(raw_path, root=root, allow_missing=True, check_blocked=True)
            rel_path = str(target.relative_to(root)).replace("\\", "/")
            cmd.extend(["--", rel_path])
        proc = subprocess.run(
            cmd,
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=10.0,
            encoding="utf-8",
            errors="replace",
        )
        raw_diff = proc.stdout or ""
        diff_out = raw_diff[:6000]
        stderr = (proc.stderr or "")[:1500]
        return {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "path": rel_path,
            "diff": diff_out,
            "truncated": len(raw_diff) > 6000,
            "stderr": stderr,
        }

    def _tool_git_branch_create(self, args: Dict[str, Any], *, root: Path, tx: Optional[AgentTransaction]) -> Dict[str, Any]:
        branch_name = str(args.get("branch_name") or "").strip()
        if (
            not branch_name
            or branch_name.startswith("-")
            or ".." in branch_name
            or branch_name.lower() in ("main", "master")
            or not _GIT_BRANCH_NAME_RE.match(branch_name)
        ):
            return {"ok": False, "error": f"Invalid or disallowed branch name: {branch_name!r}"}
        proc = subprocess.run(
            ["git", "checkout", "-b", branch_name],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=10.0,
            encoding="utf-8",
            errors="replace",
        )
        return {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "branch": branch_name,
            "output": (proc.stdout or "")[:2000],
            "stderr": (proc.stderr or "")[:1500],
        }

    def _tool_git_commit_staged(self, args: Dict[str, Any], *, root: Path, tx: Optional[AgentTransaction]) -> Dict[str, Any]:
        message = str(args.get("message") or "").strip()
        if not message:
            return {"ok": False, "error": "Commit message must not be empty"}
        if len(message) > 240:
            return {"ok": False, "error": f"Commit message exceeds 240 chars ({len(message)})"}
        raw_paths = args.get("paths")
        safe_rels: Optional[List[str]] = None
        if raw_paths is not None:
            if not isinstance(raw_paths, list):
                return {"ok": False, "error": "paths must be a list of relative file paths"}
            if len(raw_paths) == 0:
                return {"ok": False, "error": "paths must not be empty when provided"}
            safe_rels = []
            for p in raw_paths:
                target = self._resolve_safe_path(str(p), root=root, allow_missing=True, check_blocked=True)
                safe_rels.append(str(target.relative_to(root)).replace("\\", "/"))
            add_cmd = ["git", "add", "--", *safe_rels]
        else:
            add_cmd = ["git", "add", "-A"]
        add_proc = subprocess.run(
            add_cmd,
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=15.0,
            encoding="utf-8",
            errors="replace",
        )
        if add_proc.returncode != 0:
            return {
                "ok": False,
                "returncode": add_proc.returncode,
                "stage": "add",
                "paths": safe_rels,
                "output": (add_proc.stdout or "")[:2000],
                "stderr": (add_proc.stderr or "")[:1500],
            }
        commit_proc = subprocess.run(
            ["git", "commit", "-m", message],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=15.0,
            encoding="utf-8",
            errors="replace",
        )
        return {
            "ok": commit_proc.returncode == 0,
            "returncode": commit_proc.returncode,
            "stage": "commit",
            "message": message,
            "paths": safe_rels,
            "output": (commit_proc.stdout or "")[:2000],
            "stderr": (commit_proc.stderr or "")[:1500],
        }

    def _tool_read_file(self, args: Dict[str, Any], *, root: Path, tx: Optional[AgentTransaction]) -> Dict[str, Any]:
        target = self._resolve_safe_path(str(args.get("path") or ""), root=root)
        if not target.is_file():
            return {"ok": False, "error": f"Not a file: {args.get('path')}"}
        start = max(1, int(args.get("start_line") or 1))
        end = max(start, min(start + 399, int(args.get("end_line") or (start + 199))))
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        slice_lines = lines[start - 1 : end]
        numbered = "\n".join(f"{i}: {ln}" for i, ln in enumerate(slice_lines, start=start))
        return {
            "ok": True,
            "path": str(target.relative_to(root)).replace("\\", "/"),
            "start_line": start,
            "end_line": min(end, len(lines)),
            "total_lines": len(lines),
            "content": numbered[:12000],
        }

    def _tool_search_code(self, args: Dict[str, Any], *, root: Path, tx: Optional[AgentTransaction]) -> Dict[str, Any]:
        pattern_raw = str(args.get("pattern") or "").strip()
        if not pattern_raw:
            return {"ok": False, "error": "pattern is required"}
        sub = self._resolve_safe_path(str(args.get("path") or "."), root=root, check_blocked=False)
        max_hits = max(1, min(100, int(args.get("max_results") or 30)))
        try:
            rx = re.compile(pattern_raw, re.I)
        except re.error as exc:
            return {"ok": False, "error": f"Invalid regex: {exc}"}
        matches: List[Dict[str, Any]] = []
        skip_dirs = {".git", "__pycache__", "node_modules", ".venv", "venv", ".pytest_cache"}
        files = [sub] if sub.is_file() else sub.rglob("*")
        for fp in files:
            if len(matches) >= max_hits:
                break
            if not fp.is_file():
                continue
            if any(part in skip_dirs for part in fp.parts):
                continue
            if fp.suffix.lower() in _BLOCKED_FILE_SUFFIXES or fp.name.lower() == ".env":
                continue
            try:
                if fp.stat().st_size > 1_000_000:
                    continue
                text = fp.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            rel = str(fp.relative_to(root)).replace("\\", "/")
            for idx, line in enumerate(text.splitlines(), start=1):
                if rx.search(line):
                    matches.append({"file": rel, "line": idx, "text": line.strip()[:220]})
                    if len(matches) >= max_hits:
                        break
        return {"ok": True, "pattern": pattern_raw, "matches": matches, "count": len(matches)}

    def _tool_symbol_search(self, args: Dict[str, Any], *, root: Path, tx: Optional[AgentTransaction]) -> Dict[str, Any]:
        symbol_raw = str(args.get("symbol") or "").strip()
        if not symbol_raw:
            return {"ok": False, "error": "symbol is required"}
        sub = self._resolve_safe_path(str(args.get("path") or "."), root=root, check_blocked=False)
        max_hits = max(1, min(100, int(args.get("max_results") or 30)))
        sym_l = symbol_raw.lower()

        exact_matches: List[Dict[str, Any]] = []
        partial_matches: List[Dict[str, Any]] = []

        if sub.is_file():
            file_list = [sub]
        else:
            file_list = []
            for dirpath, dirnames, filenames in os.walk(sub):
                dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_WALK_DIRS)
                for fname in sorted(filenames):
                    file_list.append(Path(dirpath) / fname)

        for fp in file_list:
            if len(exact_matches) >= max_hits:
                break
            if not fp.is_file():
                continue
            if any(part in _SKIP_WALK_DIRS for part in fp.parts):
                continue
            if fp.suffix.lower() in _BLOCKED_FILE_SUFFIXES or fp.name.lower() == ".env":
                continue
            try:
                if fp.stat().st_size > 1_000_000:
                    continue
                text = fp.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            try:
                rel = str(fp.relative_to(root)).replace("\\", "/")
            except ValueError:
                rel = str(fp).replace("\\", "/")

            if fp.suffix.lower() == ".py":
                try:
                    tree = ast.parse(text, filename=rel)
                except SyntaxError:
                    continue
                for node in ast.walk(tree):
                    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        continue
                    name_l = node.name.lower()
                    is_exact = name_l == sym_l
                    if not is_exact and sym_l not in name_l:
                        continue
                    kind, signature = _format_py_signature(node)
                    entry = {
                        "file": rel,
                        "line": int(getattr(node, "lineno", 1)),
                        "kind": kind,
                        "name": node.name,
                        "signature": signature[:220],
                    }
                    if is_exact:
                        exact_matches.append(entry)
                    elif len(partial_matches) < max_hits:
                        partial_matches.append(entry)
            else:
                for idx, line in enumerate(text.splitlines(), start=1):
                    m = _NON_PY_SYMBOL_RE.match(line)
                    if not m:
                        continue
                    sym_name = m.group("name")
                    name_l = sym_name.lower()
                    is_exact = name_l == sym_l
                    if not is_exact and sym_l not in name_l:
                        continue
                    prefix = m.group("prefix").lower()
                    if "class" in prefix:
                        kind = "class"
                    elif "const" in prefix:
                        kind = "const"
                    else:
                        kind = "function"
                    entry = {
                        "file": rel,
                        "line": idx,
                        "kind": kind,
                        "name": sym_name,
                        "signature": line.strip()[:220],
                    }
                    if is_exact:
                        exact_matches.append(entry)
                    elif len(partial_matches) < max_hits:
                        partial_matches.append(entry)

        exact_matches.sort(key=lambda m: (m["file"], m["line"], m["name"]))
        partial_matches.sort(key=lambda m: (m["file"], m["line"], m["name"]))
        matches = exact_matches[:max_hits] if exact_matches else partial_matches[:max_hits]
        return {"ok": True, "symbol": symbol_raw, "matches": matches, "count": len(matches)}

    def _tool_write_file(self, args: Dict[str, Any], *, root: Path, tx: Optional[AgentTransaction]) -> Dict[str, Any]:
        raw_path = str(args.get("path") or "").strip()
        if not raw_path:
            return {"ok": False, "error": "path is required"}
        content = "" if args.get("content") is None else str(args.get("content"))
        target = self._resolve_safe_path(raw_path, root=root, allow_missing=True)
        if tx is not None:
            tx.write_file(target, content)
            via_tx = tx.tx_id
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            via_tx = None
        return {
            "ok": True,
            "path": str(target.relative_to(root)).replace("\\", "/"),
            "bytes": len(content.encode("utf-8")),
            "tx_id": via_tx,
        }

    def _tool_edit_file(self, args: Dict[str, Any], *, root: Path, tx: Optional[AgentTransaction]) -> Dict[str, Any]:
        raw_path = str(args.get("path") or "").strip()
        old_text = str(args.get("old_text") or "")
        new_text = "" if args.get("new_text") is None else str(args.get("new_text"))
        if not raw_path or not old_text:
            return {"ok": False, "error": "path and old_text are required"}
        target = self._resolve_safe_path(raw_path, root=root)
        orig = target.read_text(encoding="utf-8", errors="replace")
        matched_old = old_text
        matched_new = new_text
        if matched_old not in orig:
            # Retry with normalized LF line endings or stripped read_file line-number prefixes ("1: ")
            norm_old = matched_old.replace("\r\n", "\n")
            norm_new = matched_new.replace("\r\n", "\n")
            stripped_old = "\n".join(re.sub(r"^\s*\d+:\s?", "", ln) for ln in norm_old.splitlines())
            stripped_new = "\n".join(re.sub(r"^\s*\d+:\s?", "", ln) for ln in norm_new.splitlines())
            if norm_old in orig:
                matched_old, matched_new = norm_old, norm_new
            elif stripped_old and stripped_old in orig:
                matched_old, matched_new = stripped_old, stripped_new
            elif stripped_old.strip() and stripped_old.strip() in orig:
                matched_old, matched_new = stripped_old.strip(), stripped_new.strip()
            else:
                # Unique whitespace-normalized line-span recovery preserving file indentation.
                orig_lines = orig.splitlines(keepends=True)
                cand_lines = (stripped_old if stripped_old else norm_old).splitlines()
                new_lines = (stripped_new if stripped_new else norm_new).splitlines()
                cand_norm = [ln.strip() for ln in cand_lines]
                hits: List[int] = []
                if cand_norm and any(cand_norm):
                    span_len = len(cand_norm)
                    for i in range(0, len(orig_lines) - span_len + 1):
                        if [orig_lines[i + j].strip() for j in range(span_len)] == cand_norm:
                            hits.append(i)
                if len(hits) == 1:
                    idx = hits[0]
                    orig_span = "".join(orig_lines[idx : idx + len(cand_norm)])
                    eol = "\r\n" if "\r\n" in orig_span else "\n"
                    trailing_nl = orig_span.endswith(("\n", "\r\n"))

                    def _leading_ws(s: str) -> str:
                        return s[: len(s) - len(s.lstrip(" \t"))]

                    file_indent = next(
                        (_leading_ws(ln) for ln in orig_lines[idx : idx + len(cand_norm)] if ln.strip()),
                        "",
                    )
                    cand_indent = next((_leading_ws(ln) for ln in cand_lines if ln.strip()), "")
                    reindented: List[str] = []
                    for ln in new_lines:
                        if not ln.strip():
                            reindented.append("")
                        elif cand_indent and ln.startswith(cand_indent):
                            reindented.append(file_indent + ln[len(cand_indent):])
                        elif not cand_indent:
                            reindented.append(file_indent + ln)
                        else:
                            reindented.append(file_indent + ln.lstrip(" \t"))
                    matched_old = orig_span
                    matched_new = eol.join(reindented) + (eol if trailing_nl else "")
                else:
                    anchor_idx = 0
                    first_nonempty = next((c for c in cand_norm if c), "")
                    if first_nonempty:
                        for i, ln in enumerate(orig_lines):
                            if first_nonempty in ln or ln.strip() == first_nonempty:
                                anchor_idx = i
                                break
                    start_i = max(0, anchor_idx - 3)
                    end_i = min(len(orig_lines), start_i + 10)
                    preview = "\n".join(
                        f"{lineno}: {orig_lines[lineno - 1].rstrip()}"
                        for lineno in range(start_i + 1, end_i + 1)
                    )
                    reason = (
                        f"ambiguous whitespace-normalized match ({len(hits)} matches)"
                        if len(hits) > 1
                        else f"old_text not found in {raw_path}"
                    )
                    hint = f"\nSurrounding lines:\n{preview}" if preview else ""
                    return {
                        "ok": False,
                        "error": f"{reason} — copy exact lines without line-number prefixes or use write_file{hint}",
                    }
        if tx is not None:
            tx.patch_file(target, matched_old, matched_new)
            via_tx = tx.tx_id
        else:
            target.write_text(orig.replace(matched_old, matched_new, 1), encoding="utf-8")
            via_tx = None
        return {
            "ok": True,
            "path": str(target.relative_to(root)).replace("\\", "/"),
            "delta": len(matched_new) - len(matched_old),
            "tx_id": via_tx,
        }

    def _tool_multi_edit(self, args: Dict[str, Any], *, root: Path, tx: Optional[AgentTransaction]) -> Dict[str, Any]:
        edits = args.get("edits")
        tx_id = tx.tx_id if tx is not None else None
        if not isinstance(edits, list) or not edits:
            return {"ok": False, "error": "edits must be a non-empty list", "files_edited": [], "count": 0, "tx_id": tx_id}

        originals: Dict[Path, str] = {}
        simulated: Dict[Path, str] = {}
        ordered_targets: List[Path] = []
        rel_map: Dict[Path, str] = {}

        # Phase 1: Validate ALL paths, existence, and old_text in simulated content before writing anything.
        for idx, raw_item in enumerate(edits):
            if not isinstance(raw_item, dict):
                return {"ok": False, "error": f"Edit #{idx} must be an object", "files_edited": [], "count": 0, "tx_id": tx_id}
            raw_path = str(raw_item.get("path") or raw_item.get("file_path") or raw_item.get("filepath") or "").strip()
            old_raw = raw_item.get("old_text")
            if old_raw is None:
                old_raw = raw_item.get("old_str") if raw_item.get("old_str") is not None else raw_item.get("old_string")
            new_raw = raw_item.get("new_text")
            if new_raw is None:
                new_raw = raw_item.get("new_str") if raw_item.get("new_str") is not None else raw_item.get("new_string")
            old_text = "" if old_raw is None else str(old_raw)
            new_text = "" if new_raw is None else str(new_raw)
            if not raw_path or not old_text:
                return {"ok": False, "error": f"Edit #{idx}: path and old_text are required", "files_edited": [], "count": 0, "tx_id": tx_id}
            try:
                target = self._resolve_safe_path(raw_path, root=root, allow_missing=False, check_blocked=True)
            except Exception as exc:
                return {"ok": False, "error": f"Edit #{idx}: {exc}", "files_edited": [], "count": 0, "tx_id": tx_id}
            if not target.is_file():
                return {"ok": False, "error": f"Edit #{idx}: not a file: {raw_path}", "files_edited": [], "count": 0, "tx_id": tx_id}
            rel = str(target.relative_to(root)).replace("\\", "/")
            if target not in simulated:
                try:
                    content = target.read_text(encoding="utf-8")
                except Exception as exc:
                    return {"ok": False, "error": f"Edit #{idx}: failed reading {rel}: {exc}", "files_edited": [], "count": 0, "tx_id": tx_id}
                originals[target] = content
                simulated[target] = content
                ordered_targets.append(target)
                rel_map[target] = rel
            if old_text not in simulated[target]:
                return {"ok": False, "error": f"Edit #{idx}: old_text not found in {rel}", "files_edited": [], "count": 0, "tx_id": tx_id}
            simulated[target] = simulated[target].replace(old_text, new_text, 1)

        # Phase 2: Commit all validated edits atomically (rolling back any partial write in this call on error).
        written: List[Path] = []
        try:
            for target in ordered_targets:
                new_content = simulated[target]
                if tx is not None:
                    tx.write_file(target, new_content)
                else:
                    target.write_text(new_content, encoding="utf-8")
                written.append(target)
        except Exception as exc:
            for wt in written:
                try:
                    if tx is not None and tx.state == "OPEN":
                        tx.write_file(wt, originals[wt])
                    else:
                        wt.write_text(originals[wt], encoding="utf-8")
                except Exception:
                    pass
            return {"ok": False, "error": f"multi_edit aborted during write: {exc}", "files_edited": [], "count": 0, "tx_id": tx_id}

        return {
            "ok": True,
            "files_edited": [rel_map[t] for t in ordered_targets],
            "count": len(edits),
            "tx_id": tx_id,
        }

    def _tool_run_command(self, args: Dict[str, Any], *, root: Path, tx: Optional[AgentTransaction]) -> Dict[str, Any]:
        cmd = str(args.get("command") or "").strip()
        if not cmd:
            return {"ok": False, "error": "command is required"}
        timeout = max(1.0, min(120.0, float(args.get("timeout") or self.default_timeout_s)))
        proc = subprocess.run(
            cmd,
            shell=True,
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=timeout,
            encoding="utf-8",
            errors="replace",
        )
        stdout = (proc.stdout or "")[-4000:]
        stderr = (proc.stderr or "")[-2500:]
        return {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "stdout": stdout,
            "stderr": stderr,
            "command": cmd,
        }

    def _tool_python_exec(self, args: Dict[str, Any], *, root: Path, tx: Optional[AgentTransaction]) -> Dict[str, Any]:
        code = str(args.get("code") or "").strip()
        if not code:
            return {"ok": False, "error": "code is required"}
        timeout = max(1.0, min(60.0, float(args.get("timeout") or 15.0)))
        with tempfile.TemporaryDirectory(prefix="senik_pyexec_") as tmp:
            script = Path(tmp) / "run.py"
            script.write_text(code, encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, str(script)],
                cwd=tmp,
                capture_output=True,
                text=True,
                timeout=timeout,
                encoding="utf-8",
                errors="replace",
            )
        return {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "stdout": (proc.stdout or "")[-4000:],
            "stderr": (proc.stderr or "")[-2000:],
        }

    def _tool_web_search(self, args: Dict[str, Any], *, root: Path, tx: Optional[AgentTransaction]) -> Dict[str, Any]:
        query = str(args.get("query") or "").strip()
        if not query:
            return {"ok": False, "error": "query is required"}
        max_results = max(1, min(8, int(args.get("max_results") or 5)))
        fetch_count = min(10, max(max_results, 6))
        timeout = max(3.0, min(20.0, float(args.get("timeout") or 12.0)))
        raw_results: List[Dict[str, str]] = []
        # Primary: ddgs package
        try:
            from ddgs import DDGS
            with DDGS(timeout=timeout) as ddgs:
                for row in ddgs.text(query, max_results=fetch_count):
                    raw_results.append({
                        "title": str(row.get("title") or "").strip(),
                        "url": str(row.get("href") or row.get("url") or "").strip(),
                        "snippet": str(row.get("body") or row.get("snippet") or "").strip()[:280],
                    })
        except Exception:
            raw_results = []
        # Fallback: DuckDuckGo Lite HTML
        if not raw_results:
            try:
                q_enc = urllib.parse.urlencode({"q": query})
                req = urllib.request.Request(
                    f"https://lite.duckduckgo.com/lite/?{q_enc}",
                    headers={"User-Agent": "Mozilla/5.0 (compatible; SenikBot/1.0)"},
                )
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    html = resp.read().decode("utf-8", errors="replace")
                links = re.findall(r'<a[^>]+href="([^"]+)"[^>]*class="result-link"[^>]*>(.*?)</a>', html, re.I | re.S)
                snips = re.findall(r'<td[^>]*class="result-snippet"[^>]*>(.*?)</td>', html, re.I | re.S)
                for idx, (href, title_html) in enumerate(links[:fetch_count]):
                    title = re.sub(r"<[^>]+>", "", title_html).strip()
                    snippet = re.sub(r"<[^>]+>", "", snips[idx]).strip()[:280] if idx < len(snips) else ""
                    raw_results.append({"title": title, "url": href, "snippet": snippet})
            except Exception as exc:
                return {"ok": False, "error": f"web_search failed: {exc}", "results": []}

        results = _rank_search_results(query, raw_results, max_results)
        formatted_bullets = "\n".join(
            f"[{r['title']}] ({r['url']}) — {r['snippet']}"
            for r in results
        )
        out: Dict[str, Any] = {
            "ok": bool(results),
            "query": query,
            "results": results,
            "count": len(results),
            "formatted_bullets": formatted_bullets,
        }
        if results and len(results[0].get("snippet") or "") < 60:
            top_url = str(results[0].get("url") or "").strip()
            if top_url:
                safe, _ = _is_ssrf_safe_url(top_url)
                if safe:
                    try:
                        fetched = self._tool_fetch_url(
                            {"url": top_url, "max_chars": 1200, "timeout": min(timeout, 8.0)},
                            root=root,
                            tx=tx,
                        )
                        if fetched.get("ok") and fetched.get("text"):
                            out["top_page_excerpt"] = str(fetched["text"])[:1200]
                    except Exception:
                        pass
        return out

    def _tool_fetch_url(self, args: Dict[str, Any], *, root: Path, tx: Optional[AgentTransaction]) -> Dict[str, Any]:
        url = str(args.get("url") or "").strip()
        safe, reason = _is_ssrf_safe_url(url)
        if not safe:
            return {"ok": False, "error": f"SSRF check blocked URL: {reason}", "url": url}
        timeout = max(3.0, min(20.0, float(args.get("timeout") or 10.0)))
        max_chars = max(500, min(12000, int(args.get("max_chars") or 5000)))
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; SenikBot/1.0)"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read(250_000)
            ctype = str(resp.headers.get("Content-Type") or "")
        text = raw.decode("utf-8", errors="replace")
        if "html" in ctype.lower() or "<html" in text[:500].lower():
            parser = _TextExtractor()
            parser.feed(text)
            text = parser.get_text()
        return {"ok": True, "url": url, "content_type": ctype, "text": text[:max_chars], "truncated": len(text) > max_chars}

    def _load_saved_hardware_profile(self) -> Optional[Dict[str, Any]]:
        profile_path = Path(__file__).resolve().parent / "state" / "hardware_profile.json"
        if not profile_path.is_file():
            return None
        try:
            data = json.loads(profile_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return None
            return {
                "profile_path": str(profile_path),
                "calibrated": bool(data.get("calibrated", False)),
                "tier": data.get("tier"),
                "hardware": data.get("hardware"),
                "recommendations": data.get("recommendations"),
                "diagnosed_at": data.get("diagnosed_at"),
            }
        except Exception:
            return None

    @staticmethod
    def _local_gateway_get_json(path: str, timeout_s: float = 1.5) -> Optional[Dict[str, Any]]:
        base = os.environ.get("SENIK_GATEWAY_URL", "http://127.0.0.1:18080").rstrip("/")
        url = f"{base}{path}"
        req = urllib.request.Request(url, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=max(0.2, float(timeout_s))) as resp:
                code = int(getattr(resp, "status", None) or resp.getcode() or 0)
                if code != 200:
                    return None
                raw = resp.read().decode("utf-8", errors="replace")
                parsed = json.loads(raw) if raw.strip() else {}
                return parsed if isinstance(parsed, dict) else None
        except Exception:
            return None

    @staticmethod
    def _match_active_presets(cfg: Dict[str, Any], presets: Dict[str, Dict[str, Any]]) -> List[str]:
        matched: List[str] = []
        for name, spec in presets.items():
            ok = True
            for section, kv in spec.items():
                cur_sec = cfg.get(section)
                if not isinstance(cur_sec, dict):
                    ok = False
                    break
                for k, v in kv.items():
                    if cur_sec.get(k) != v:
                        ok = False
                        break
                if not ok:
                    break
            if ok:
                matched.append(name)
        return matched

    def _tool_get_system_config(self, args: Dict[str, Any], *, root: Path, tx: Optional[AgentTransaction]) -> Dict[str, Any]:
        from MultiAgenticSenik.morph_harness.system_config import PRESETS, SystemConfigStore

        store = self.config_store
        cfg: Dict[str, Any] = {}
        version: Optional[int] = None
        source = "config_store"
        if store is None:
            source = "SystemConfigStore"
            try:
                store = SystemConfigStore()
            except Exception as exc:
                return {"ok": False, "error": f"Failed to load SystemConfigStore: {exc}"}
        try:
            raw_cfg = store.get()
            cfg = raw_cfg if isinstance(raw_cfg, dict) else {}
            version = getattr(store, "version", None)
        except Exception as exc:
            return {"ok": False, "error": f"Failed to read config store: {exc}"}

        security_cfg = cfg.get("safety") if isinstance(cfg.get("safety"), dict) else {}
        toggles = {
            "vision": cfg.get("vision") if isinstance(cfg.get("vision"), dict) else {},
            "engine": cfg.get("engine") if isinstance(cfg.get("engine"), dict) else {},
            "voice_face": cfg.get("voice_face") if isinstance(cfg.get("voice_face"), dict) else {},
            "agency": cfg.get("agency") if isinstance(cfg.get("agency"), dict) else {},
            "security": security_cfg,
        }
        builtin_presets = list(PRESETS.keys())
        active_presets = self._match_active_presets(cfg, PRESETS)
        hw_profile = self._load_saved_hardware_profile()
        return {
            "ok": True,
            "source": source,
            "config_version": version,
            "builtin_presets": builtin_presets,
            "builtin_preset_count": len(builtin_presets),
            "active_presets": active_presets,
            "toggles": toggles,
            "hardware_config": cfg.get("hardware") if isinstance(cfg.get("hardware"), dict) else {},
            "saved_hardware_profile": hw_profile,
            "grounding_rule": (
                "Report ONLY the exact preset names, count, and toggle values above. "
                "Do NOT invent additional presets or toggle states."
            ),
        }

    def _tool_run_device_diagnostic(self, args: Dict[str, Any], *, root: Path, tx: Optional[AgentTransaction]) -> Dict[str, Any]:
        # Strictly read-only: never triggers unconsented hardware scanning and never fabricates specs.
        telemetry: Optional[Dict[str, Any]] = None
        telemetry_source = ""
        if self.edge_optimizer is not None:
            try:
                if callable(self.edge_optimizer):
                    raw = self.edge_optimizer()
                elif hasattr(self.edge_optimizer, "collect_edge_telemetry"):
                    raw = self.edge_optimizer.collect_edge_telemetry(config_store=self.config_store, timeout_s=1.5)
                elif hasattr(self.edge_optimizer, "get_telemetry"):
                    raw = self.edge_optimizer.get_telemetry()
                else:
                    raw = None
                if isinstance(raw, dict):
                    telemetry = raw
                    telemetry_source = "edge_optimizer"
            except Exception as exc:
                telemetry = {"ok": False, "error": f"edge_optimizer_error: {exc}"}
                telemetry_source = "edge_optimizer"
        if telemetry is None:
            gw_tel = self._local_gateway_get_json("/edge/telemetry", timeout_s=1.5)
            if isinstance(gw_tel, dict):
                telemetry = gw_tel
                telemetry_source = "gateway:/edge/telemetry"
        if telemetry is None:
            try:
                from MultiAgenticSenik.morph_harness.edge_optimizer import collect_edge_telemetry
                telemetry = collect_edge_telemetry(config_store=self.config_store, timeout_s=1.5)
                telemetry_source = "collect_edge_telemetry"
            except Exception as exc:
                telemetry = {"ok": False, "error": f"edge_telemetry_unavailable: {exc}"}
                telemetry_source = "unavailable"

        hw_profile = self._load_saved_hardware_profile()

        watchdog_status = self._local_gateway_get_json("/watchdog/status", timeout_s=1.5)
        watchdog_source = "gateway:/watchdog/status"
        if watchdog_status is None:
            try:
                from MultiAgenticSenik.morph_harness.watchdog import ClusterWatchdog
                cfg = self._read_config()
                hw = cfg.get("hardware") if isinstance(cfg.get("hardware"), dict) else {}
                knox_url = str(hw.get("knox_url") or "http://127.0.0.1:18091")
                jetson_url = str(hw.get("jetson_url") or "http://192.168.55.1:8082")
                watchdog_status = ClusterWatchdog(
                    knox_url=knox_url,
                    jetson_chat_url=jetson_url,
                    timeout_s=1.2,
                ).check_status()
                watchdog_source = "ClusterWatchdog"
            except Exception as exc:
                watchdog_status = {"ok": False, "error": f"watchdog_unavailable: {exc}"}
                watchdog_source = "unavailable"

        return {
            "ok": True,
            "read_only": True,
            "scanned_hardware": False,
            "telemetry_source": telemetry_source,
            "edge_telemetry": telemetry,
            "saved_hardware_profile": hw_profile,
            "watchdog_source": watchdog_source,
            "watchdog_status": watchdog_status,
            "grounding_rule": (
                "Report ONLY the exact verified hardware, memory, GPU, temperature, and node status values above. "
                "If a field is null/unavailable, say it is unavailable. NEVER invent device names or metrics."
            ),
        }

    def _register_core_tools(self) -> None:
        self.register(ToolSpec(
            name="list_dir",
            description="List files and directories inside the workspace root.",
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string", "description": "Relative directory path (default '.')"}},
            },
            reversible=True,
            blast_radius=0.05,
            handler=self._tool_list_dir,
            aliases={"dir_path": "path", "directory": "path"},
        ))
        self.register(ToolSpec(
            name="find_files",
            description="Find files matching a glob pattern inside the workspace (ignores .git, venv, __pycache__, node_modules, sensitive files).",
            parameters={
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Glob pattern such as '*.py' or 'src/**/*.js'"},
                    "max_results": {"type": "integer", "description": "Maximum files to return (default 50)"},
                },
                "required": ["pattern"],
            },
            reversible=True,
            blast_radius=0.05,
            handler=self._tool_find_files,
            aliases={"glob": "pattern", "query": "pattern"},
        ))
        self.register(ToolSpec(
            name="git_status",
            description="Read-only git status --short --branch in the workspace root.",
            parameters={
                "type": "object",
                "properties": {},
            },
            reversible=True,
            blast_radius=0.05,
            handler=self._tool_git_status,
        ))
        self.register(ToolSpec(
            name="git_diff",
            description="Read-only git diff in the workspace root, optionally scoped to one safe relative path.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Optional relative file path to diff"},
                },
            },
            reversible=True,
            blast_radius=0.05,
            handler=self._tool_git_diff,
            aliases={"file_path": "path", "filepath": "path"},
        ))
        self.register(ToolSpec(
            name="git_branch_create",
            description="Create and switch to a new local git branch inside the workspace root (disallows main/master).",
            parameters={
                "type": "object",
                "properties": {
                    "branch_name": {"type": "string", "description": "New branch name (letters, digits, ., _, /, -)"},
                },
                "required": ["branch_name"],
            },
            reversible=True,
            blast_radius=0.25,
            handler=self._tool_git_branch_create,
            aliases={"branch": "branch_name", "name": "branch_name"},
        ))
        self.register(ToolSpec(
            name="git_commit_staged",
            description="Stage specified safe paths (or all changes) and create a local git commit (never pushes).",
            parameters={
                "type": "object",
                "properties": {
                    "message": {"type": "string", "description": "Non-empty commit message (max 240 chars)"},
                    "paths": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional list of safe relative paths to stage before committing",
                    },
                },
                "required": ["message"],
            },
            reversible=True,
            blast_radius=0.35,
            handler=self._tool_git_commit_staged,
            aliases={"msg": "message"},
        ))
        self.register(ToolSpec(
            name="read_file",
            description="Read a numbered slice of a text file inside the workspace.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["path"],
            },
            reversible=True,
            blast_radius=0.05,
            handler=self._tool_read_file,
            aliases={"file_path": "path", "filepath": "path", "filename": "path"},
        ))
        self.register(ToolSpec(
            name="search_code",
            description="Search files in the workspace with a case-insensitive regex pattern.",
            parameters={
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "path": {"type": "string"},
                    "max_results": {"type": "integer"},
                },
                "required": ["pattern"],
            },
            reversible=True,
            blast_radius=0.05,
            handler=self._tool_search_code,
            aliases={"query": "pattern", "regex": "pattern"},
        ))
        self.register(ToolSpec(
            name="symbol_search",
            description="Search Python AST (functions/classes) and non-Python definitions (def/class/function/export) by symbol name.",
            parameters={
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "description": "Symbol name to locate"},
                    "path": {"type": "string", "description": "Optional relative path or directory (default '.')"},
                    "max_results": {"type": "integer", "description": "Maximum matches to return (default 30)"},
                },
                "required": ["symbol"],
            },
            reversible=True,
            blast_radius=0.05,
            handler=self._tool_symbol_search,
            aliases={"name": "symbol", "query": "symbol"},
        ))
        self.register(ToolSpec(
            name="write_file",
            description="Create or overwrite a file inside the workspace (routed via AgentTransaction when active).",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
            reversible=True,
            blast_radius=0.4,
            handler=self._tool_write_file,
            aliases={"file_path": "path", "filepath": "path", "text": "content"},
        ))
        self.register(ToolSpec(
            name="edit_file",
            description="Replace an exact snippet once inside a workspace file (routed via AgentTransaction when active).",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_text": {"type": "string"},
                    "new_text": {"type": "string"},
                },
                "required": ["path", "old_text", "new_text"],
            },
            reversible=True,
            blast_radius=0.4,
            handler=self._tool_edit_file,
            aliases={
                "file_path": "path",
                "filepath": "path",
                "old_str": "old_text",
                "old_string": "old_text",
                "search": "old_text",
                "new_str": "new_text",
                "new_string": "new_text",
                "replace": "new_text",
            },
        ))
        self.register(ToolSpec(
            name="multi_edit",
            description="Atomically validate and apply multiple exact-text replacements across one or more workspace files (routed via AgentTransaction when active).",
            parameters={
                "type": "object",
                "properties": {
                    "edits": {
                        "type": "array",
                        "items": {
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
                "required": ["edits"],
            },
            reversible=True,
            blast_radius=0.4,
            handler=self._tool_multi_edit,
        ))
        self.register(ToolSpec(
            name="run_command",
            description="Run a shell command scoped to the workspace directory with timeout.",
            parameters={
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout": {"type": "number"},
                },
                "required": ["command"],
            },
            reversible=True,
            blast_radius=0.5,
            handler=self._tool_run_command,
            aliases={"cmd": "command"},
        ))
        self.register(ToolSpec(
            name="python_exec",
            description="Execute a short Python snippet in an isolated temp directory for math/data verification.",
            parameters={
                "type": "object",
                "properties": {
                    "code": {"type": "string"},
                    "timeout": {"type": "number"},
                },
                "required": ["code"],
            },
            reversible=True,
            blast_radius=0.15,
            handler=self._tool_python_exec,
            aliases={"script": "code"},
        ))
        self.register(ToolSpec(
            name="web_search",
            description="Search the public web for up-to-date facts and return titled snippets.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "max_results": {"type": "integer"},
                },
                "required": ["query"],
            },
            reversible=True,
            blast_radius=0.05,
            handler=self._tool_web_search,
            aliases={"q": "query"},
        ))
        self.register(ToolSpec(
            name="fetch_url",
            description="Fetch and extract clean text from a public HTTP/HTTPS URL (SSRF-safe).",
            parameters={
                "type": "object",
                "properties": {
                    "url": {"type": "string"},
                    "max_chars": {"type": "integer"},
                },
                "required": ["url"],
            },
            reversible=True,
            blast_radius=0.05,
            handler=self._tool_fetch_url,
            aliases={"href": "url"},
        ))
        self.register(ToolSpec(
            name="get_system_config",
            description="Read active runtime configuration toggles (vision, engine, voice_face, agency, security), all 4 built-in presets, and saved hardware profile summary.",
            parameters={
                "type": "object",
                "properties": {},
            },
            reversible=True,
            blast_radius=0.0,
            handler=self._tool_get_system_config,
        ))
        self.register(ToolSpec(
            name="run_device_diagnostic",
            description="Read-only device diagnostic returning live edge telemetry, saved hardware profile summary (never scans hardware), and live ClusterWatchdog node status.",
            parameters={
                "type": "object",
                "properties": {},
            },
            reversible=True,
            blast_radius=0.0,
            handler=self._tool_run_device_diagnostic,
        ))
