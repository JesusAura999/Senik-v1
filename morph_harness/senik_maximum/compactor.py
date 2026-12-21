#!/usr/bin/env python3
"""Rule B — 18K-20K Token Hard Cap History Compactor for Senik Maximum.

Prevents 413 Payload Too Large failures during long multi-turn sessions or mid-loop
accelerator failover by compacting displaced older turns once estimated context > 18,000 tokens
(strict hard ceiling <= 20,000 tokens).
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

SOFT_COMPACT_TOKENS = 18_000
HARD_CEILING_TOKENS = 20_000


def estimate_tokens(text: str) -> int:
    """Fast conservative token estimator (~3.6 chars/token + overhead)."""
    if not text:
        return 0
    return int(math.ceil(len(text) / 3.6)) + 4


def estimate_messages_tokens(messages: List[Dict[str, str]]) -> int:
    return sum(estimate_tokens(str(m.get("content") or "")) + 6 for m in (messages or []))


def compact_maximum_messages(
    messages: List[Dict[str, str]],
    *,
    soft_limit: int = SOFT_COMPACT_TOKENS,
    hard_limit: int = HARD_CEILING_TOKENS,
    keep_recent: int = 6,
) -> Tuple[List[Dict[str, str]], Dict[str, int]]:
    """Deterministically compact older turns while preserving messages[0] system card & recent turns."""
    if not messages:
        return [], {"before_tokens": 0, "after_tokens": 0, "compacted": 0, "displaced_turns": 0}

    before_toks = estimate_messages_tokens(messages)
    if before_toks <= soft_limit:
        return list(messages), {
            "before_tokens": before_toks,
            "after_tokens": before_toks,
            "compacted": 0,
            "displaced_turns": 0,
        }

    has_sys = (messages[0].get("role") == "system")
    sys_msg = [messages[0]] if has_sys else []
    body = messages[1:] if has_sys else list(messages)

    if len(body) <= keep_recent:
        # Single huge message -> trim middle of oldest user turn to respect hard_limit
        trimmed = list(sys_msg)
        budget_chars = max(2000, int((hard_limit - 1200) * 3.4))
        per_msg = max(800, budget_chars // max(1, len(body)))
        for m in body:
            c = str(m.get("content") or "")
            if len(c) > per_msg:
                half = per_msg // 2
                c = c[:half] + "\n...[compacted middle context]...\n" + c[-half:]
            trimmed.append({"role": str(m.get("role") or "user"), "content": c})
        after_toks = estimate_messages_tokens(trimmed)
        return trimmed, {
            "before_tokens": before_toks,
            "after_tokens": after_toks,
            "compacted": 1,
            "displaced_turns": 0,
        }

    displaced = body[:-keep_recent]
    recent = body[-keep_recent:]
    summary_lines: List[str] = ["[COMPACTED EARLIER CONTEXT — KEY POINTS]"]
    for idx, m in enumerate(displaced, 1):
        role = str(m.get("role") or "user").upper()
        first_line = str(m.get("content") or "").strip().splitlines()[0][:160] if str(m.get("content") or "").strip() else ""
        if first_line:
            summary_lines.append(f"- T{idx} {role}: {first_line}")
    summary_blob = "\n".join(summary_lines[:24])
    if len(summary_blob) > 3600:
        summary_blob = summary_blob[:3600] + "\n...[summary trimmed]"

    compacted = list(sys_msg) + [{"role": "system", "content": summary_blob}] + list(recent)
    # Enforce hard_limit strictly even if recent turns are huge
    while estimate_messages_tokens(compacted) > hard_limit and len(compacted) > (len(sys_msg) + 2):
        compacted.pop(len(sys_msg) + 1)
    if estimate_messages_tokens(compacted) > hard_limit:
        last = compacted[-1]
        c = str(last.get("content") or "")
        max_c = max(1200, int((hard_limit - 2000) * 3.4))
        if len(c) > max_c:
            compacted[-1] = {"role": str(last.get("role") or "user"), "content": c[-max_c:]}

    after_toks = estimate_messages_tokens(compacted)
    return compacted, {
        "before_tokens": before_toks,
        "after_tokens": after_toks,
        "compacted": 1,
        "displaced_turns": len(displaced),
    }
