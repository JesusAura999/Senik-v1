#!/usr/bin/env python3
"""Turbo Voice Lane: compact-prompt, no-thinking, streaming short spoken turns (Jetson :8082 -> KNOX :18091 failover)."""
from __future__ import annotations

import json
import os
import re
import urllib.request
from typing import Any, Dict, Iterator, List, Optional

VOICE_FAST_SYSTEM_PROMPT = (
    "You are Senik, speaking out loud to {name}. Reply in 1-2 short, warm, natural spoken sentences. "
    "No lists, markdown, or code. If you lack info, say so briefly."
)

VOICE_FAST_JETSON_MODEL = "senik-core-4b-v6"
VOICE_FAST_KNOX_MODEL = "senik-architect-3b-v2"

_ESCALATE_RE = re.compile(
    r"\b(search|look\s*up|google|research|dossier|remember|recall|memory|code|script|function|bug|fix|"
    r"edit|file|pytest|run|execute|install|deploy|build|train|status|cluster|vram|ram|"
    r"calculate|compute|summari[sz]e|read\s+(?:my|the)|open|email|remind|schedule)\b",
    re.IGNORECASE,
)


def is_fast_voice_eligible(text: str) -> bool:
    """True only for short, casual conversational spoken turns (no search/research/code/tool/memory asks)."""
    t = str(text or "").strip()
    if not t or len(t.split()) > 28:
        return False
    return _ESCALATE_RE.search(t) is None


def should_use_voice_fast(*, text: str, mode: str = "", voice_turn: bool = False, has_images: bool = False) -> bool:
    """Route only eligible casual spoken turns to the Turbo Voice Lane; everything else uses the full harness."""
    if has_images:
        return False
    if str(mode or "").strip().lower() != "voice_fast" and not voice_turn:
        return False
    return is_fast_voice_eligible(text)


def build_voice_fast_messages(text: str, speaker_name: str = "Nikolas") -> List[Dict[str, str]]:
    return [
        {"role": "system", "content": VOICE_FAST_SYSTEM_PROMPT.format(name=speaker_name or "Nikolas")},
        {"role": "user", "content": str(text or "").strip()[:600]},
    ]


def build_voice_fast_payload(
    text: str,
    speaker_name: str = "Nikolas",
    *,
    model: str = VOICE_FAST_JETSON_MODEL,
) -> Dict[str, Any]:
    return {
        "model": model,
        "messages": build_voice_fast_messages(text, speaker_name),
        "max_tokens": 110,
        "temperature": 0.6,
        "stream": True,
        "cache_prompt": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }


def stream_voice_fast_tokens(
    text: str,
    speaker_name: str = "Nikolas",
    *,
    jetson_url: Optional[str] = None,
    knox_url: Optional[str] = None,
    timeout_s: float = 20.0,
    opener: Any = None,
) -> Iterator[str]:
    """Yield streamed tokens from Jetson :8082, failing over instantly to KNOX :18091."""
    j_host = os.environ.get("JETSON_HOST", "192.168.55.1")
    endpoints = [
        ((jetson_url or f"http://{j_host}:8082").rstrip("/"), VOICE_FAST_JETSON_MODEL, min(timeout_s, 2.5)),
        ((knox_url or os.environ.get("edge_router_LLM_URL", "http://127.0.0.1:18091")).rstrip("/"), VOICE_FAST_KNOX_MODEL, timeout_s),
    ]
    open_fn = opener or urllib.request.urlopen
    for base, model_name, attempt_timeout_s in endpoints:
        payload = build_voice_fast_payload(text, speaker_name, model=model_name)
        got_any = False
        try:
            req = urllib.request.Request(
                f"{base}/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with open_fn(req, timeout=attempt_timeout_s) as resp:
                for raw in resp:
                    line = raw.decode("utf-8", errors="ignore").strip() if isinstance(raw, bytes) else str(raw).strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        delta = ((json.loads(data).get("choices") or [{}])[0].get("delta") or {}).get("content")
                    except Exception:
                        continue
                    if delta:
                        got_any = True
                        yield str(delta)
            if got_any:
                return
        except Exception:
            if got_any:
                return
            continue
