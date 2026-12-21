#!/usr/bin/env python3
"""Strict Public-Boundary Privacy & Path Firewall for Senik Maximum.

Strips .env secrets, API keys, Bearer/Basic tokens, SSH keys, cookies, emails, private LAN IPs,
private DM personal blocks, and Windows user prefixes before any prompt leaves KNOX.
"""
from __future__ import annotations

import re
from typing import Dict, Tuple

_PRIVATE_BLOCK_PATTERNS = (
    re.compile(r"\[VERIFIED USER MEMORY[^\]]*\][\s\S]*?(?=\n\n|\n\[|\Z)", re.I),
    re.compile(r"Core family:[^\n]*", re.I),
    re.compile(r"(?i)scope\s*=\s*['\"]?dm['\"]?[^\n]*"),
    re.compile(r"(?i)\[PRIVATE DM[^\]]*\][\s\S]*?(?=\n\n|\n\[|\Z)"),
)

_SECRET_SUBS = (
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"), "[REDACTED_SSH_KEY]"),
    (re.compile(r"\b(?:DISCORD_TOKEN|SENIK_JETSON_PASSWORD|OPENAI_API_KEY|HF_TOKEN|OPENROUTER_API_KEY)\s*=\s*[^\s\r\n]+", re.I), "[REDACTED_ENV]"),
    (re.compile(r"\b(?:sk-[A-Za-z0-9_-]{8,}|hf_[A-Za-z0-9]{10,}|ghp_[A-Za-z0-9]{10,}|AIza[A-Za-z0-9_-]{16,})"), "[REDACTED_SECRET]"),
    (re.compile(r"(?i)\b(?:basic|bearer)\s+[A-Za-z0-9+/=._-]{10,}"), "[REDACTED_AUTH]"),
    (re.compile(r"(?i)\b(?:cookie|set-cookie)\s*:\s*[^\r\n]+"), "Cookie: [REDACTED]"),
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    (re.compile(r"\b(?:192\.168\.\d{1,3}\.\d{1,3}|10\.\d{1,3}\.\d{1,3}\.\d{1,3}|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"), "<PRIVATE_IP>"),
)

_WIN_USER_PREFIX_RE = re.compile(r"([A-Za-z]:\\Users\\[^\\/\r\n'\"`]+)", re.I)


def sanitize_outbound_packet(
    prompt: str,
    *,
    scope: str = "private",
    allow_safe_memory: bool = False,
) -> Tuple[str, int, Dict[str, str]]:
    """Scrub secrets, private DM blocks, and Windows user paths -> <WORKSPACE_ROOT>."""
    from MultiAgenticSenik.morph_harness.compaction_harvester import scrub_secrets

    cleaned = str(prompt or "")
    stripped = 0
    if not allow_safe_memory:
        for pat in _PRIVATE_BLOCK_PATTERNS:
            cleaned, n = pat.subn("", cleaned)
            stripped += n
    if str(scope or "").lower() == "dm" and not allow_safe_memory:
        lines = [
            ln for ln in cleaned.splitlines()
            if not re.search(r"\b(cari|nacariah|arisay|luna|wife|sisters?|my\s+secret|private\s+pref)\b", ln, re.I)
        ]
        cleaned = "\n".join(lines)

    cleaned, n_base = scrub_secrets(cleaned)
    stripped += n_base
    for pat, repl in _SECRET_SUBS:
        cleaned, n = pat.subn(repl, cleaned)
        stripped += n

    path_map: Dict[str, str] = {}
    def _anon(m: re.Match[str]) -> str:
        path_map["<WORKSPACE_ROOT>"] = m.group(1)
        return "<WORKSPACE_ROOT>"

    cleaned, n_paths = _WIN_USER_PREFIX_RE.subn(_anon, cleaned)
    stripped += n_paths
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned, stripped, path_map


def restore_workspace_paths(text: str, path_map: Dict[str, str]) -> str:
    out = str(text or "")
    for token, orig in (path_map or {}).items():
        if token in out and orig:
            out = out.replace(token, orig)
    return out
