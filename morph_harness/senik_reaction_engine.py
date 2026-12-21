"""Shared Dynamic Reaction Engine mapping live pipeline events & replies to canonical SeniksPygameFace states."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, Optional

CANONICAL_STATES = frozenset({
    "neutral", "content", "happy", "ecstatic", "curious", "thinking",
    "focus_forge", "coding", "talking_tts", "smug", "surprised",
    "drowsy", "sad", "annoyed", "furious", "error_encountered", "maximum",
})

_BRIDGE_PATH = Path(__file__).resolve().parents[2] / "bridge_command.txt"

_CODE_HINT_RE = re.compile(r"```|\b(def |class |import |pytest|traceback|refactor|patch|bug|syntax|compile|regex|sql|async|await)\b", re.I)
_WIN_RE = re.compile(r"\b(100%|all\s+pass|passed|fixed|solved|nailed|verified|milestone|zero\s+errors|complete[d]?|success)\b", re.I)
_ECSTATIC_RE = re.compile(r"\b(breakthrough|100%\s+pass|perfected|flawless|boom|certified)\b", re.I)
_SMUG_RE = re.compile(r"\b(told\s+you|easy|clean\s+as\s+that|no\s+sweat|effortless|piece\s+of\s+cake|cheeky)\b", re.I)
_SAD_RE = re.compile(r"\b(sorry\s+to\s+hear|unfortunately|can't\s+recover|offline|lost\s+connection|apologize)\b", re.I)
_ERR_RE = re.compile(r"\b(error|exception|failed|timeout|503|504|500|traceback|crash)\b", re.I)


def classify_input_preview(
    text: str = "",
    *,
    mode: str = "standard",
    has_image: bool = False,
) -> str:
    """Return instant pre-send SeniksPygameFace reaction while user types, switches mode, or attaches an image."""
    m = (mode or "standard").strip().lower()
    if has_image:
        return "surprised"
    if m == "maximum":
        return "maximum"
    if m == "research":
        return "focus_forge"
    if m == "code":
        return "coding"
    t = (text or "").strip()
    if not t:
        return "content"
    if _CODE_HINT_RE.search(t):
        return "coding"
    if "?" in t or re.match(r"^(?:who|what|when|where|why|how|which|can|could|does|is|are)\b", t, re.I):
        return "curious"
    if re.search(r"\b(goodnight|sleep|tired|bed|gn)\b", t, re.I):
        return "drowsy"
    return "content"


def classify_turn_reaction(
    reply_text: str = "",
    *,
    route: str = "",
    tool_executed: Optional[Dict[str, Any]] = None,
    error: str = "",
    circuit_open: bool = False,
) -> str:
    """Classify settled post-reply emotion from reply semantics, route, tool execution, and error state."""
    if error or circuit_open:
        return "error_encountered"
    r_low = (route or "").lower()
    t_name = str((tool_executed or {}).get("tool", "") or "").lower()
    txt = (reply_text or "").strip()

    if "maximum" in r_low or t_name == "senik_maximum":
        return "maximum"
    if "architect" in r_low or "18091" in r_low or "```" in txt:
        return "coding"
    if t_name in ("search_workspace_readonly", "senik_research_agent", "fetch_web_readonly", "inspect_cluster_telemetry"):
        return "focus_forge"
    if _ECSTATIC_RE.search(txt):
        return "ecstatic"
    if _SMUG_RE.search(txt):
        return "smug"
    if _WIN_RE.search(txt):
        return "happy"
    if _SAD_RE.search(txt) and not _WIN_RE.search(txt):
        return "sad"
    if _ERR_RE.search(txt) and len(txt) < 180:
        return "annoyed"
    if txt.endswith("?"):
        return "curious"
    return "content"


def sync_bridge_command(state: str, *, bridge_path: Optional[Path] = None) -> bool:
    """Best-effort non-blocking write to ../bridge_command.txt so standalone SeniksPygameFace stays in lockstep."""
    st = (state or "content").strip().lower()
    if not st:
        return False
    target = bridge_path or _BRIDGE_PATH
    try:
        if target.parent.is_dir():
            target.write_text(st, encoding="utf-8")
            return True
    except OSError:
        pass
    return False
