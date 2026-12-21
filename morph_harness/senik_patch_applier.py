#!/usr/bin/env python3
"""Deterministic 4-tier SEARCH/REPLACE patch applier for Senik-Architect-3B.

Tiers:
  1. exact                 — exact unique substring match (refuses ambiguous multi-matches)
  2. whitespace_normalized — normalizes CRLF/LF, trailing spaces, and stray blank edge lines
  3. indentation_preserving — matches stripped line sequences and preserves target base indent
  4. unique_block_anchor   — matches unique first+last anchor lines with >=0.80 interior similarity
"""
from __future__ import annotations

import ast
import difflib
import re
from typing import List, Tuple

_BLOCK_RE = re.compile(
    r"<<<<<<<\s*SEARCH[^\n]*\r?\n([\s\S]*?)\r?\n=======\s*\r?\n([\s\S]*?)\r?\n>>>>>>>\s*REPLACE",
    re.MULTILINE,
)


def extract_search_replace_blocks(reply: str) -> List[Tuple[str, str]]:
    """Extract all (search, replace) pairs from an LLM reply."""
    return [(m.group(1), m.group(2)) for m in _BLOCK_RE.finditer(reply or "")]


def _leading_ws(line: str) -> str:
    return line[: len(line) - len(line.lstrip(" \t"))]


def _reindent_block(lines: List[str], target_indent: str) -> List[str]:
    non_empty = [ln for ln in lines if ln.strip()]
    if not non_empty:
        return list(lines)
    min_src = min(len(_leading_ws(ln)) for ln in non_empty)
    out: List[str] = []
    for ln in lines:
        if not ln.strip():
            out.append("")
        else:
            out.append(target_indent + ln[min_src:])
    return out


def _apply_single_block(
    original: str,
    search: str,
    replace: str,
) -> Tuple[bool, str, str, str]:
    eol = "\r\n" if "\r\n" in original else "\n"
    norm_orig = original.replace("\r\n", "\n")
    norm_search = search.replace("\r\n", "\n")
    norm_replace = replace.replace("\r\n", "\n")

    if not norm_search.strip():
        return False, "none", original, "Empty SEARCH block"

    # Tier 1: Exact unique substring match
    cnt = norm_orig.count(norm_search)
    if cnt > 1:
        return False, "exact", original, f"Ambiguous SEARCH match ({cnt} occurrences)"
    if cnt == 1:
        updated = norm_orig.replace(norm_search, norm_replace, 1)
        return True, "exact", updated.replace("\n", eol), ""

    # Prepare line arrays
    orig_lines = norm_orig.split("\n")
    s_lines = norm_search.split("\n")
    r_lines = norm_replace.split("\n")

    # Trim stray blank leading/trailing lines inside SEARCH (keep aligned REPLACE trim if symmetric)
    while s_lines and not s_lines[0].strip():
        s_lines.pop(0)
        if r_lines and not r_lines[0].strip():
            r_lines.pop(0)
    while s_lines and not s_lines[-1].strip():
        s_lines.pop()
        if r_lines and not r_lines[-1].strip():
            r_lines.pop()

    n = len(s_lines)
    if n == 0:
        return False, "none", original, "Empty SEARCH block after trimming"

    # Tier 2: Whitespace-normalized (ignore trailing spaces per line)
    orig_r = [ln.rstrip() for ln in orig_lines]
    s_r = [ln.rstrip() for ln in s_lines]
    t2_hits = [i for i in range(len(orig_r) - n + 1) if orig_r[i : i + n] == s_r]
    if len(t2_hits) > 1:
        return False, "whitespace_normalized", original, f"Ambiguous Tier-2 match ({len(t2_hits)} occurrences)"
    if len(t2_hits) == 1:
        idx = t2_hits[0]
        new_lines = orig_lines[:idx] + r_lines + orig_lines[idx + n :]
        return True, "whitespace_normalized", "\n".join(new_lines).replace("\n", eol), ""

    # Tier 3: Indentation-preserving (match stripped lines, preserve target base indentation)
    orig_s = [ln.strip() for ln in orig_lines]
    s_s = [ln.strip() for ln in s_lines]
    t3_hits = [i for i in range(len(orig_s) - n + 1) if orig_s[i : i + n] == s_s]
    if len(t3_hits) > 1:
        return False, "indentation_preserving", original, f"Ambiguous Tier-3 match ({len(t3_hits)} occurrences)"
    if len(t3_hits) == 1:
        idx = t3_hits[0]
        first_non_empty = next((ln for ln in orig_lines[idx : idx + n] if ln.strip()), "")
        base_indent = _leading_ws(first_non_empty)
        reindented = _reindent_block(r_lines, base_indent)
        new_lines = orig_lines[:idx] + reindented + orig_lines[idx + n :]
        return True, "indentation_preserving", "\n".join(new_lines).replace("\n", eol), ""

    # Tier 4: Unique block-anchor (exact stripped first & last anchor lines + >=0.80 interior similarity)
    if n >= 3:
        first_a, last_a = s_s[0], s_s[-1]
        interior_s = "\n".join(s_s[1:-1])
        t4_hits: List[Tuple[int, int]] = []
        for i in range(len(orig_s)):
            if orig_s[i] != first_a:
                continue
            for j in range(i + 2, min(len(orig_s), i + n + 4)):
                if orig_s[j] != last_a:
                    continue
                interior_o = "\n".join(orig_s[i + 1 : j])
                sim = difflib.SequenceMatcher(None, interior_s, interior_o).ratio()
                if sim >= 0.80:
                    t4_hits.append((i, j))
        if len(t4_hits) > 1:
            return False, "unique_block_anchor", original, f"Ambiguous Tier-4 anchor match ({len(t4_hits)} candidates)"
        if len(t4_hits) == 1:
            i, j = t4_hits[0]
            base_indent = _leading_ws(orig_lines[i])
            reindented = _reindent_block(r_lines, base_indent)
            new_lines = orig_lines[:i] + reindented + orig_lines[j + 1 :]
            return True, "unique_block_anchor", "\n".join(new_lines).replace("\n", eol), ""

    return False, "none", original, "SEARCH block did not match target across Tiers 1-4"


def apply_flexible_patch(
    original: str,
    reply: str,
    *,
    validate_python: bool = False,
) -> Tuple[bool, str, str, str]:
    """Apply all SEARCH/REPLACE blocks in reply using Tiers 1-4; optionally validate Python AST."""
    blocks = extract_search_replace_blocks(reply)
    if not blocks:
        return False, "none", original, "No valid SEARCH/REPLACE block found"

    cur = original
    tiers_used: List[str] = []
    for search, replace in blocks:
        ok, tier, nxt, err = _apply_single_block(cur, search, replace)
        if not ok:
            return False, tier, original, err
        cur = nxt
        tiers_used.append(tier)

    if validate_python:
        try:
            ast.parse(cur)
        except SyntaxError as exc:
            return False, tiers_used[-1], original, f"Python SyntaxError after patch: {exc}"

    return True, tiers_used[0] if len(tiers_used) == 1 else ",".join(tiers_used), cur, ""
