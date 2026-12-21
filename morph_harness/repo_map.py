"""Bounded repository map generator and safe @file mention expansion."""
from __future__ import annotations

import ast
import fnmatch
import os
import re
from pathlib import Path
from typing import List, Set, Tuple

_IGNORE_DIRS = frozenset({
    ".git",
    "venv",
    ".venv",
    "__pycache__",
    "node_modules",
    ".pytest_cache",
})

_JS_TS_EXTS = frozenset({".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs"})

_JS_TS_SYMBOL_RE = re.compile(
    r"^(?:export\s+(?:default\s+)?(?:async\s+)?(function|class|const)|(?:async\s+)?(function)|(class))\s+"
    r"([A-Za-z_$][A-Za-z0-9_$]*)",
    re.M,
)

# Boundary prevents matching email addresses like user@example.com.
_AT_MENTION_RE = re.compile(r"(?<![A-Za-z0-9._%+-])@([A-Za-z0-9_./\\-]+)")

_SECRET_SUFFIXES = frozenset({".pem", ".key", ".secret", ".pfx", ".db"})

_PRIOR_CTX_OPEN_RE = re.compile(r"\[\s*prior\s+context\s*:", re.I)


def _strip_prior_context_blocks(text: str) -> str:
    """Remove all `[Prior context: ...]` blocks (multi-line, nested, or unclosed), case-insensitive."""
    if not text or "[" not in text:
        return text
    out: List[str] = []
    pos = 0
    n = len(text)
    while pos < n:
        m = _PRIOR_CTX_OPEN_RE.search(text, pos)
        if m is None:
            out.append(text[pos:])
            break
        out.append(text[pos : m.start()])
        depth = 1
        j = m.end()
        while j < n and depth > 0:
            ch = text[j]
            if ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
            j += 1
        if depth == 0:
            while j < n and text[j] in " \t\r\n":
                j += 1
            # Keep a space separator so adjacent tokens cannot merge into email-like strings.
            out.append(" ")
        pos = j
    return "".join(out)


def _load_senikignore(root: Path) -> List[str]:
    ignore_file = root / ".senikignore"
    if not ignore_file.is_file():
        return []
    patterns: List[str] = []
    try:
        for raw_line in ignore_file.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            patterns.append(line.replace("\\", "/"))
    except OSError:
        return []
    return patterns


def _is_ignored(rel_posix: str, name: str, patterns: List[str], *, is_dir: bool = False) -> bool:
    if is_dir and name in _IGNORE_DIRS:
        return True
    if not patterns:
        return False
    parts = rel_posix.split("/") if rel_posix else []
    for raw_pat in patterns:
        dir_only = raw_pat.endswith("/")
        pat = raw_pat.rstrip("/")
        if not pat:
            continue
        if dir_only and not is_dir:
            if any(fnmatch.fnmatch(p, pat) for p in parts[:-1]):
                return True
            continue
        if "/" in pat:
            if fnmatch.fnmatch(rel_posix, pat):
                return True
            if is_dir and fnmatch.fnmatch(f"{rel_posix}/", f"{pat}/"):
                return True
        else:
            if fnmatch.fnmatch(name, pat) or fnmatch.fnmatch(rel_posix, pat):
                return True
            if any(fnmatch.fnmatch(p, pat) for p in parts):
                return True
    return False


def _is_secret_name(name: str) -> bool:
    low = str(name or "").lower()
    if not low:
        return False
    if low == ".env" or low.startswith(".env."):
        return True
    if low.startswith("credentials"):
        return True
    _, ext = os.path.splitext(low)
    if ext in _SECRET_SUFFIXES:
        return True
    if ".sqlite" in low and (low.endswith(".sqlite") or ".sqlite" == ext or re.search(r"\.sqlite[a-z0-9_-]*$", low)):
        return True
    return False


def _extract_python_symbols(path: Path, max_symbols: int = 12) -> List[str]:
    try:
        src = path.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(src, filename=str(path))
    except (OSError, SyntaxError, ValueError):
        return []
    symbols: List[str] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            symbols.append(f"class {node.name}")
        elif isinstance(node, ast.AsyncFunctionDef):
            symbols.append(f"async def {node.name}")
        elif isinstance(node, ast.FunctionDef):
            symbols.append(f"def {node.name}")
        if len(symbols) >= max_symbols:
            break
    return symbols


def _extract_js_symbols(path: Path, max_symbols: int = 12) -> List[str]:
    try:
        src = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    symbols: List[str] = []
    seen: Set[str] = set()
    for m in _JS_TS_SYMBOL_RE.finditer(src):
        kind = m.group(1) or m.group(2) or m.group(3)
        name = m.group(4)
        label = f"{kind} {name}"
        if label not in seen:
            seen.add(label)
            symbols.append(label)
            if len(symbols) >= max_symbols:
                break
    return symbols


def build_repo_map(
    workspace_root: str | Path,
    *,
    max_chars: int = 3000,
    max_files: int = 60,
) -> str:
    """Build a compact, bounded repository map with AGENTS.md excerpt and top-level symbols."""
    limit = max(0, int(max_chars))
    if limit == 0:
        return ""
    file_limit = max(0, int(max_files))
    root = Path(workspace_root).resolve()
    if not root.exists() or not root.is_dir():
        return ""

    ignore_patterns = _load_senikignore(root)
    sections: List[str] = []

    agents_md = root / "AGENTS.md"
    if agents_md.is_file() and not _is_secret_name(agents_md.name):
        try:
            excerpt = agents_md.read_text(encoding="utf-8", errors="replace").strip()
            if excerpt:
                if len(excerpt) > 800:
                    excerpt = excerpt[:797].rstrip() + "..."
                sections.append(f"### AGENTS.md\n{excerpt}")
        except OSError:
            pass

    lines: List[str] = []
    file_count = 0
    truncated_files = False

    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = Path(dirpath).resolve().relative_to(root)
        rel_dir_posix = "" if str(rel_dir) == "." else str(rel_dir).replace("\\", "/")

        kept_dirs: List[str] = []
        for d in sorted(dirnames):
            d_rel = f"{rel_dir_posix}/{d}" if rel_dir_posix else d
            if not _is_ignored(d_rel, d, ignore_patterns, is_dir=True):
                kept_dirs.append(d)
        dirnames[:] = kept_dirs

        for fname in sorted(filenames):
            if _is_secret_name(fname):
                continue
            f_rel = f"{rel_dir_posix}/{fname}" if rel_dir_posix else fname
            if _is_ignored(f_rel, fname, ignore_patterns, is_dir=False):
                continue
            if file_count >= file_limit:
                truncated_files = True
                break
            fpath = Path(dirpath) / fname
            ext = fpath.suffix.lower()
            syms: List[str] = []
            if ext == ".py":
                syms = _extract_python_symbols(fpath)
            elif ext in _JS_TS_EXTS:
                syms = _extract_js_symbols(fpath)
            if syms:
                lines.append(f"- {f_rel}: {', '.join(syms)}")
            else:
                lines.append(f"- {f_rel}")
            file_count += 1
        if truncated_files:
            break

    if lines:
        header = "### Repo Map"
        if truncated_files:
            header += f" (capped at {file_limit} files)"
        sections.append(header + "\n" + "\n".join(lines))

    result = "\n\n".join(sections).strip()
    if len(result) > limit:
        if limit <= 3:
            return result[:limit]
        return result[: limit - 3].rstrip() + "..."
    return result


def _is_win_absolute(raw: str) -> bool:
    return bool(re.match(r"^[A-Za-z]:[\\/]", raw)) or raw.startswith("\\\\")


def expand_at_file_mentions(
    prompt: str,
    workspace_root: str | Path,
    *,
    max_files: int = 4,
    max_bytes: int = 8192,
    return_missing: bool = False,
) -> Any:
    """Safely expand @path mentions inside workspace_root.

    Returns (expanded_context, referenced_files, blocked_mentions),
    or (expanded_context, referenced_files, blocked_mentions, missing_mentions) when return_missing=True.
    """
    text = str(prompt or "")
    # Never scan historical context blocks for @file mentions (prevents missing-file carryover poisoning).
    text = _strip_prior_context_blocks(text)
    if "@" not in text:
        return ("", [], [], []) if return_missing else ("", [], [])

    root = Path(workspace_root).resolve()
    file_limit = max(0, int(max_files))
    byte_limit = max(1, int(max_bytes))

    referenced: List[str] = []
    blocked: List[str] = []
    missing: List[str] = []
    blocks: List[str] = []
    seen_raw: Set[str] = set()
    seen_rel: Set[str] = set()

    for m in _AT_MENTION_RE.finditer(text):
        raw_token = m.group(1).rstrip(".,;:!?)")
        if not raw_token or raw_token in seen_raw:
            continue
        seen_raw.add(raw_token)

        norm_parts = [p for p in re.split(r"[\\/]+", raw_token) if p]
        if ".." in norm_parts:
            blocked.append(raw_token)
            continue

        raw_name = norm_parts[-1] if norm_parts else raw_token
        if _is_secret_name(raw_name):
            blocked.append(raw_token)
            continue

        candidate = Path(raw_token)
        if candidate.is_absolute() or _is_win_absolute(raw_token):
            try:
                resolved = candidate.resolve()
                resolved.relative_to(root)
            except (OSError, ValueError):
                blocked.append(raw_token)
                continue
        else:
            try:
                joined = root / raw_token
                resolved = joined.resolve()
                resolved.relative_to(root)
            except (OSError, ValueError):
                blocked.append(raw_token)
                continue

        if _is_secret_name(resolved.name):
            blocked.append(raw_token)
            continue

        if not resolved.is_file():
            missing.append(raw_token)
            continue

        rel_posix = str(resolved.relative_to(root)).replace("\\", "/")
        if rel_posix in seen_rel or len(referenced) >= file_limit:
            continue

        try:
            with resolved.open("rb") as fh:
                sample = fh.read(min(1024, byte_limit))
                if b"\x00" in sample:
                    continue
                rest = fh.read(max(0, byte_limit - len(sample)))
            raw_bytes = sample + rest
            content = raw_bytes.decode("utf-8", errors="replace")
        except OSError:
            continue

        seen_rel.add(rel_posix)
        referenced.append(rel_posix)
        ext = resolved.suffix.lower().lstrip(".")
        lang = ext if ext.isalnum() else ""
        blocks.append(f"#### @{rel_posix}\n```{lang}\n{content}\n```")

    expanded = "\n\n".join(blocks)
    if return_missing:
        return expanded, referenced, blocked, missing
    return expanded, referenced, blocked
