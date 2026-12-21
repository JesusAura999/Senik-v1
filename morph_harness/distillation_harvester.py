"""Closed-loop distillation harvester capturing local failures vs winning escalations."""
from __future__ import annotations

import json
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

DEFAULT_QUEUE_PATH = Path(__file__).resolve().parent / "state" / "distillation_queue.jsonl"

_SECRET_PATTERNS = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{10,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{16,}\b"),
    re.compile(r"\bBearer\s+[A-Za-z0-9._-]{16,}\b", re.I),
    re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    re.compile(r"(?i)(api[_-]?key|password|secret|token)\s*[:=]\s*['\"]?[^\s'\"]{8,}"),
)

_FORBIDDEN_INTERNAL_MARKERS = (
    "creator_device_vault.json",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def scrub_text(text: str, *, extra_forbidden: Iterable[str] = ()) -> tuple[str, int]:
    """Redact secrets, tokens, emails, and forbidden internal markers from text."""
    out = str(text or "")
    redactions = 0
    for pat in _SECRET_PATTERNS:
        out, n = pat.subn("[REDACTED]", out)
        redactions += n
    low_forbidden = [m.lower() for m in (*_FORBIDDEN_INTERNAL_MARKERS, *extra_forbidden) if m]
    for marker in low_forbidden:
        if marker in out.lower():
            out = re.sub(re.escape(marker), "[INTERNAL_REDACTED]", out, flags=re.I)
            redactions += 1
    return out, redactions


class DistillationHarvester:
    """Thread-safe JSONL queue recording scrubbed DPO-ready escalation pairs."""

    def __init__(self, queue_path: Optional[Path] = None) -> None:
        self.queue_path = Path(queue_path) if queue_path is not None else DEFAULT_QUEUE_PATH
        self.queue_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def record(
        self,
        *,
        prompt: str,
        rejected_local: str,
        chosen_maximum: str,
        failure_reason: str,
        tx_state: str = "NONE",
        extra_forbidden: Iterable[str] = (),
    ) -> Dict[str, Any]:
        """Scrub and atomically append a (rejected_local -> chosen_maximum) record."""
        p_clean, r1 = scrub_text(prompt, extra_forbidden=extra_forbidden)
        rej_clean, r2 = scrub_text(rejected_local, extra_forbidden=extra_forbidden)
        cho_clean, r3 = scrub_text(chosen_maximum, extra_forbidden=extra_forbidden)
        rsn_clean, r4 = scrub_text(failure_reason, extra_forbidden=extra_forbidden)

        if not p_clean.strip() or not cho_clean.strip():
            return {"ok": False, "reason": "empty_prompt_or_chosen", "redactions": r1 + r2 + r3 + r4}

        entry = {
            "ts": _utc_now(),
            "prompt": p_clean.strip(),
            "rejected_local": rej_clean.strip(),
            "chosen_maximum": cho_clean.strip(),
            "failure_reason": rsn_clean.strip(),
            "tx_state": str(tx_state or "NONE").strip(),
            "redactions": r1 + r2 + r3 + r4,
        }
        line = json.dumps(entry, ensure_ascii=False) + "\n"
        with self._lock:
            with self.queue_path.open("a", encoding="utf-8") as f:
                f.write(line)
                f.flush()
        return {"ok": True, "path": str(self.queue_path), "redactions": entry["redactions"], "tx_state": entry["tx_state"]}
