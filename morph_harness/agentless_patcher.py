"""
Agentless 3-Stage AST Skeletonizer & Tolerant SEARCH/REPLACE Patcher
====================================================================
Implements:
  1. `extract_ast_skeleton(source)` — compact class/def signature map with exact line ranges
  2. `slice_lines(source, start, end)` — targeted function/hunk line slicer
  3. `parse_search_replace_blocks(text)` — 3-tier tolerant parser:
       - Tier 1: `<<<<<<< SEARCH` / `=======` / `>>>>>>> REPLACE` (3-9 marker chars, optional fences)
       - Tier 2: `SEARCH:` / `REPLACE:` fenced code blocks
       - Tier 3: Unified diff (`-` / `+`) auto-conversion into SearchReplaceBlock
  4. `apply_search_replace(source, blocks)` — 4-level fuzzy cascade applier (exact -> rstrip ->
     indent-normalized -> SequenceMatcher >= 0.85) with optional Python AST post-check
"""

from __future__ import annotations

import ast
import difflib
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class SearchReplaceBlock:
    file_path: str
    search: str
    replace: str
    format_used: str = "conflict_markers"


def extract_ast_skeleton(source: str, max_chars: int = 2400) -> str:
    """Returns a compact class/function skeleton with line numbers (Agentless Stage 2)."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        # Fallback for partial hunk slices that are not complete standalone modules
        lines = [
            f"L{i}: {ln.rstrip()}"
            for i, ln in enumerate(source.splitlines(), 1)
            if re.match(r"^\s*(class |def |async def |# HUNK:)", ln)
        ]
        return "\n".join(lines)[:max_chars] or source[:max_chars]

    out: List[str] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            end = getattr(node, "end_lineno", node.lineno)
            out.append(f"L{node.lineno}-L{end}: class {node.name}:")
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    iend = getattr(item, "end_lineno", item.lineno)
                    args = [a.arg for a in item.args.args]
                    prefix = "async def" if isinstance(item, ast.AsyncFunctionDef) else "def"
                    out.append(f"  L{item.lineno}-L{iend}: {prefix} {item.name}({', '.join(args)})")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            end = getattr(node, "end_lineno", node.lineno)
            args = [a.arg for a in node.args.args]
            prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
            out.append(f"L{node.lineno}-L{end}: {prefix} {node.name}({', '.join(args)})")
    return "\n".join(out)[:max_chars]


def slice_lines(source: str, start_line: int, end_line: int, pad: int = 4) -> str:
    lines = source.splitlines()
    lo = max(1, start_line - pad)
    hi = min(len(lines), end_line + pad)
    return "\n".join(lines[lo - 1 : hi])


def parse_search_replace_blocks(text: str, default_file: str = "") -> List[SearchReplaceBlock]:
    """3-tier tolerant SEARCH/REPLACE extractor."""
    blocks: List[SearchReplaceBlock] = []
    file_m = re.search(r"^\s*(?:FILE|File|Path):\s*`?([^\s`]+)`?", text, flags=re.M)
    fpath = file_m.group(1).strip() if file_m else default_file

    # Tier 1: Standard or slightly relaxed conflict markers (3 to 10 marker chars)
    pat1 = re.compile(
        r"<{3,10}\s*(?:SEARCH)?[^\n]*\n(.*?)\n={3,10}[^\n]*\n(.*?)\n>{3,10}\s*(?:REPLACE)?",
        flags=re.S,
    )
    for m in pat1.finditer(text):
        s_txt = _strip_fences(m.group(1))
        r_txt = _strip_fences(m.group(2))
        if s_txt.strip() and s_txt.strip() != r_txt.strip():
            blocks.append(SearchReplaceBlock(file_path=fpath, search=s_txt, replace=r_txt, format_used="conflict_markers"))
    if blocks:
        return blocks

    # Tier 2: Explicit SEARCH: ```...``` / REPLACE: ```...``` blocks
    pat2 = re.compile(
        r"SEARCH\s*:?\s*\n```[^\n]*\n(.*?)```\s*\n+REPLACE\s*:?\s*\n```[^\n]*\n(.*?)```",
        flags=re.S | re.I,
    )
    for m in pat2.finditer(text):
        s_txt, r_txt = m.group(1).rstrip("\n"), m.group(2).rstrip("\n")
        if s_txt.strip() and s_txt.strip() != r_txt.strip():
            blocks.append(SearchReplaceBlock(file_path=fpath, search=s_txt, replace=r_txt, format_used="fenced_search_replace"))
    if blocks:
        return blocks

    # Tier 3: Unified diff auto-converter (`-` lines -> search, `+` lines -> replace)
    diff_lines = text.splitlines()
    s_buf: List[str] = []
    r_buf: List[str] = []
    has_minus = False
    has_plus = False
    for ln in diff_lines:
        if ln.startswith(("--- ", "+++ ", "diff --git", "index ", "```")):
            continue
        if ln.startswith("-") and not ln.startswith("---"):
            s_buf.append(ln[1:])
            has_minus = True
        elif ln.startswith("+") and not ln.startswith("+++"):
            r_buf.append(ln[1:])
            has_plus = True
        elif ln.startswith(" ") and (has_minus or has_plus):
            s_buf.append(ln[1:])
            r_buf.append(ln[1:])
    if has_minus and has_plus:
        s_txt = "\n".join(s_buf).strip("\n")
        r_txt = "\n".join(r_buf).strip("\n")
        if s_txt.strip() and s_txt.strip() != r_txt.strip():
            blocks.append(SearchReplaceBlock(file_path=fpath, search=s_txt, replace=r_txt, format_used="unified_diff_fallback"))
    return blocks


def apply_search_replace(
    source: str,
    blocks: List[SearchReplaceBlock],
    check_ast: bool = False,
) -> Dict[str, Any]:
    """Applies SEARCH/REPLACE blocks with a 4-level fuzzy cascade."""
    updated = source
    applied = 0
    methods: List[str] = []

    for blk in blocks:
        # Level 1: Exact substring match
        if blk.search in updated:
            updated = updated.replace(blk.search, blk.replace, 1)
            applied += 1
            methods.append("exact")
            continue

        # Level 2: Trailing-whitespace normalized line match
        src_lines = updated.splitlines()
        s_lines = [l.rstrip() for l in blk.search.splitlines()]
        r_lines = blk.replace.splitlines()
        matched_idx = _find_line_window(src_lines, s_lines, strip_both=False)
        if matched_idx is not None:
            src_lines[matched_idx : matched_idx + len(s_lines)] = r_lines
            updated = "\n".join(src_lines)
            applied += 1
            methods.append("rstrip")
            continue

        # Level 3: Indentation-tolerant strip match (preserves original base indent)
        s_stripped = [l.strip() for l in blk.search.splitlines() if l.strip()]
        matched_idx = _find_line_window(src_lines, s_stripped, strip_both=True)
        if matched_idx is not None:
            base_indent = len(src_lines[matched_idx]) - len(src_lines[matched_idx].lstrip())
            indented_r = _reindent(r_lines, base_indent)
            src_lines[matched_idx : matched_idx + len(s_stripped)] = indented_r
            updated = "\n".join(src_lines)
            applied += 1
            methods.append("indent_normalized")
            continue

        # Level 4: SequenceMatcher fuzzy window (>= 0.82 similarity)
        win = max(1, len(s_lines))
        best_ratio, best_i = 0.0, -1
        needle = "\n".join(s_lines)
        for i in range(0, max(1, len(src_lines) - win + 1)):
            cand = "\n".join(l.rstrip() for l in src_lines[i : i + win])
            ratio = difflib.SequenceMatcher(None, needle, cand).ratio()
            if ratio > best_ratio:
                best_ratio, best_i = ratio, i
        if best_ratio >= 0.82 and best_i >= 0:
            src_lines[best_i : best_i + win] = r_lines
            updated = "\n".join(src_lines)
            applied += 1
            methods.append(f"fuzzy_{best_ratio:.2f}")

    ast_ok = True
    ast_err = ""
    if check_ast and applied > 0:
        try:
            ast.parse(updated)
        except SyntaxError as exc:
            ast_ok = False
            ast_err = str(exc)

    return {
        "applied": applied,
        "total_blocks": len(blocks),
        "all_applied": applied == len(blocks) and applied > 0,
        "methods": methods,
        "ast_ok": ast_ok,
        "ast_error": ast_err,
        "patched_source": updated,
    }


def _strip_fences(s: str) -> str:
    s = s.strip("\n")
    s = re.sub(r"^```[a-zA-Z0-9_]*\n", "", s)
    s = re.sub(r"\n```$", "", s)
    return s


def _find_line_window(src_lines: List[str], needle: List[str], strip_both: bool) -> Optional[int]:
    if not needle:
        return None
    w = len(needle)
    for i in range(0, len(src_lines) - w + 1):
        seg = [l.strip() if strip_both else l.rstrip() for l in src_lines[i : i + w]]
        if seg == needle:
            return i
    return None


def _reindent(lines: List[str], target_indent: int) -> List[str]:
    non_empty = [l for l in lines if l.strip()]
    min_ind = min((len(l) - len(l.lstrip()) for l in non_empty), default=0)
    pad = " " * target_indent
    return [pad + l[min_ind:] if l.strip() else "" for l in lines]
