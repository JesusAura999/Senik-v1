#!/usr/bin/env python3
"""Thin vendor-free compatibility shim delegating to morph_harness.senik_maximum."""
from __future__ import annotations

from typing import List, Tuple

from MultiAgenticSenik.morph_harness.senik_maximum import (
    DEFAULT_MAXIMUM_ENDPOINT as DEFAULT_TIER3_URL,
    MaximumResult,
    SenikMaximumClient as SenikMaximumBridge,
    clean_senik_voice_output as mask_maximum_output,
    harvest_maximum_teacher_rescue,
    in_character_senik_identity_reply,
    load_maximum_bearer_token as load_tier3_bearer_token,
    mask_upstream_error,
    restore_workspace_paths as restore_anonymized_paths,
    sanitize_outbound_packet as sanitize_outbound_maximum_packet,
)


def sanitize_outbound_prompt(prompt: str, *, scope: str = "private") -> Tuple[str, int]:
    cleaned, count, _ = sanitize_outbound_maximum_packet(prompt, scope=scope)
    return cleaned, count


def verify_senik_identity_integrity(raw_text: str, *, user_prompt: str = "", allow_local_rewrite: bool = False) -> Tuple[str, bool, List[str]]:
    cleaned = mask_maximum_output(raw_text)
    if not cleaned:
        return in_character_senik_identity_reply(user_prompt), True, ["empty_output"]
    return cleaned, False, []
