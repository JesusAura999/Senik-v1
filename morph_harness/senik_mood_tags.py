"""Streaming-safe parser/stripper for inline Senik mood tags like [thinking] [curious]."""
from __future__ import annotations

import re
from typing import List, Tuple

MOOD_TAGS = (
    "neutral",
    "content",
    "happy",
    "ecstatic",
    "curious",
    "thinking",
    "focus_forge",
    "coding",
    "talking_tts",
    "smug",
    "surprised",
    "drowsy",
    "sad",
    "annoyed",
    "furious",
    "error_encountered",
    "maximum",
)
MOOD_TAG_SET = frozenset(MOOD_TAGS)
_MOOD_ALT = "|".join(sorted(MOOD_TAGS, key=len, reverse=True))
_TAG_RE = re.compile(rf"\[\s*({_MOOD_ALT})\s*\]", re.I)
_TAG_WITH_SPACE_RE = re.compile(rf"[ \t]*\[\s*({_MOOD_ALT})\s*\][ \t]*", re.I)
_MAX_TAG_LEN = max(len(x) for x in MOOD_TAGS) + 4


def normalize_mood_tag(tag: str) -> str:
    t = (tag or "").strip().strip("[]").strip().lower()
    if t in MOOD_TAG_SET:
        return t
    if t == "focus":
        return "focus_forge"
    return ""


def extract_mood_tags(text: str) -> List[str]:
    out: List[str] = []
    for m in _TAG_RE.finditer(text or ""):
        mood = normalize_mood_tag(m.group(1))
        if mood:
            out.append(mood)
    return out


def _collapse_inline_ws_line(line: str) -> str:
    m = re.match(r"^[ \t]*", line)
    lead = m.group(0) if m else ""
    rest = line[len(lead):]
    rest = re.sub(r"[ \t]{2,}", " ", rest)
    return lead + rest


def strip_mood_tags(text: str) -> str:
    t = _TAG_WITH_SPACE_RE.sub(" ", text or "")
    t = "\n".join(_collapse_inline_ws_line(ln) for ln in t.split("\n"))
    t = re.sub(r"^[ \t]+", "", t)
    t = re.sub(r"[ \t]+$", "", t)
    return t


def extract_and_strip_mood_tags(text: str) -> Tuple[str, List[str]]:
    return strip_mood_tags(text), extract_mood_tags(text)


def _looks_like_partial_tag(tail: str) -> bool:
    if not tail or tail[0] != "[" or "]" in tail:
        return False
    if len(tail) > _MAX_TAG_LEN:
        return False
    inner = tail[1:].strip().lower()
    if not inner:
        return True
    return any(m.startswith(inner) for m in MOOD_TAGS)


class MoodTagStreamFilter:
    """Buffer split tags across streamed chunks, exposing moods and safe text."""

    def __init__(self) -> None:
        self._buf = ""
        self._emitted_any = False
        self.moods: List[str] = []

    def _drain(self, final: bool = False) -> str:
        buf = self._buf
        if not buf:
            return ""
        if not final:
            tail_start = buf.rfind("[")
            if tail_start >= 0 and _looks_like_partial_tag(buf[tail_start:]):
                head = buf[:tail_start]
                self._buf = buf[tail_start:]
            else:
                head = buf
                self._buf = ""
        else:
            head = buf
            self._buf = ""
        if not head:
            return ""
        tags = extract_mood_tags(head)
        self.moods.extend(tags)
        clean = _TAG_WITH_SPACE_RE.sub(" ", head)
        clean = re.sub(r"[ \t]{2,}", " ", clean)
        if not self._emitted_any:
            if not clean.strip():
                return ""
            clean = clean.lstrip()
            self._emitted_any = True
        return clean

    def feed(self, chunk: str) -> str:
        self._buf += chunk or ""
        return self._drain(final=False)

    def flush(self) -> str:
        return self._drain(final=True)
