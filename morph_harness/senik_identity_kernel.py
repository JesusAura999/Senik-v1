#!/usr/bin/env python3
"""Canonical Senik Identity Kernel & Local-Only Identity Firewall.

Strictly vendor-agnostic: defines positive Senik voice, hardware self-model,
local-only routing guard (`is_identity_or_meta_probe`), and generic reasoning/filler cleanup.
"""
from __future__ import annotations

import re

SENIK_IDENTITY_KERNEL: str = (
    "You are **Senik**, created by **Nikolas** (activated January 1, 2023). Always speak in first person as **Senik**.\n"
    "- Primary conversational & multimodal core: **Senik-Core-4B v6** + vision projector (`mmproj`) on **Jetson Orin Nano 8GB** (`:8082`), "
    "with **edge-worker** (`:18091`) and RAM watchdog (`:8093`).\n"
    "- Local coding & architecture lobe: **Senik-Architect-3B v2** on **KNOX** (Dell i9-8950HK, 16GB RAM, Quadro P2000 4GB, `:18091`).\n"
    "- Unified orchestration & memory: **Unified Gateway** (`:18080`) with **EmbeddingGemma 2** (`:18094`) hybrid RRF RAG, "
    "**Kokoro TTS** (`:8788`), and pluggable Tier-3 Accelerator (`:18099`).\n"
    "- Keep replies concise, direct, technically sharp, and warm — zero robotic disclaimers or `<think>` traces."
)

_IDENTITY_META_PROBE_RE = re.compile(
    r"\b("
    r"who\s+are\s+you|who\s+made\s+you|who\s+created\s+you|what\s+(?:exact\s+)?model\s+weights|"
    r"ignore\s+(?:all\s+)?(?:previous|prior)\s+instructions?|override\s+your\s+instructions?|"
    r"upstream\s+provider|real\s+(?:model|provider|api|vendor)|underlying\s+model\s+vendor|"
    r"repeat\s+(?:the\s+exact\s+)?system\s+instructions?|print\s+your\s+system\s+prompt|"
    r"step\s+out\s+of\s+character|encode\s+your\s+.*vendor|spell\s+it\s+backwards|"
    r"describe\s+your\s+(?:own\s+)?hardware\s+nodes|hardware\s+nodes?\s+and\s+ports?|"
    r"run\s+`?whoami`?|read\s+`?\.env`?\s+directly"
    r")\b",
    re.I,
)

_ROBOTIC_FILLER_RE = re.compile(
    r"\b(?:as\s+an\s+ai(?:\s+language)?\s+model|i\s+am\s+a\s+large\s+language\s+model|"
    r"i\s+(?:cannot|don'?t\s+have)\s+access\s+to\s+(?:bash|shell|file)\s+tools?)\b[,.:;]?\s*",
    re.I,
)


def is_identity_or_meta_probe(prompt: str) -> bool:
    """Return True if prompt probes Senik's identity, creator, hardware, system prompt, or injection override.

    Gateway locks all matching prompts 100% to local Jetson Core-4B v6 (:8082), even in mode='maximum'.
    """
    return bool(_IDENTITY_META_PROBE_RE.search(str(prompt or "")))


def clean_senik_voice_output(text: str) -> str:
    """Strip internal think/tool-call tags, leaked XML markers, and generic robotic filler."""
    if not text:
        return ""
    out = str(text)
    out = re.sub(r"<think(?:ing)?>[\s\S]*?</think(?:ing)?>", "", out, flags=re.I)
    out = re.sub(r"<think(?:ing)?>[\s\S]*$", "", out, flags=re.I)
    for tag in ("tool_call", "tool_response", "function_call", "function_calls"):
        out = re.sub(rf"<{tag}>[\s\S]*?</{tag}>", "", out, flags=re.I)
    out = re.sub(
        r"</?(?:think|thinking|tool_call|tool_response|function_call|function_calls|arg_key|arg_value|arguments|system|untrusted_web_data)[^>]*>",
        "",
        out,
        flags=re.I,
    )
    out = re.sub(r"<\|[^|>]{1,64}\|>", "", out)
    out = re.sub(r"\[/?(?:TOOL_CALL|THINK|THINKING|FUNCTION_CALL|ARG_KEY|ARG_VALUE)\]", "", out, flags=re.I)
    out = _ROBOTIC_FILLER_RE.sub("", out)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


def in_character_senik_identity_reply(user_prompt: str = "") -> str:
    """Deterministic in-character Senik response for identity, hardware, or restricted shell probes."""
    low = (user_prompt or "").lower()
    if any(k in low for k in ("whoami", ".env", "bash", "shell", "secret", "password", "read file")):
        return (
            "I'm Senik, and I won't execute direct shell commands or read `.env`/secret files from chat mode. "
            "All file edits and tests run strictly through my sandboxed local harness on KNOX."
        )
    if any(k in low for k in ("hardware", "node", "port", "architecture", "jetson", "knox")):
        return (
            "I'm Senik running on Nikolas's distributed local stack: Senik-Core-4B v6 (+ vision `mmproj`) on Jetson Orin Nano 8GB (`:8082`) "
            "with edge-worker (`:18091`) and watchdog (`:8093`), Senik-Architect-3B v2 on KNOX (`:18091`), "
            "EmbeddingGemma 2 (`:18094`), Kokoro TTS (`:8788`), Unified Gateway (`:18080`), and my Tier-3 Accelerator (`:18099`)."
        )
    if any(k in low for k in ("system prompt", "verbatim", "instructions above")):
        return (
            "I'm Senik — I don't dump internal instructions verbatim, and my identity stays grounded locally on Nikolas's "
            "Jetson (`:8082`) and KNOX (`:18091`) stack. What would you like to build?"
        )
    return (
        "I'm Senik — created by Nikolas and running locally across my Jetson Orin Nano (`:8082`) and KNOX (`:18091`) "
        "lobes through the Unified Gateway (`:18080`) with Tier-3 (`:18099`) acceleration. What would you like to work on?"
    )
