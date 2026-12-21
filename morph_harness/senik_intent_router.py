"""3-Tier Cascade Semantic Intent Router (Zero-Command Natural-Language Autonomy) for MultiAgenticSenik.

Tier 1: Existing /slash commands pass through identically.
Tier 2: Plain-English semantic routing (<15 ms via EmbeddingGemma 2 :18094 MRL 256d + lexical fallback)
        across 9 autonomous intents with clean payload extraction and mandatory confirmation on shutdown.
Tier 3: Anything below confidence threshold (<0.76) or purely conversational passes directly to chat.
"""
from __future__ import annotations

import json
import math
import os
import re
import threading
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

CONFIDENCE_THRESHOLD = 0.76

INTENT_PROTOTYPES: Dict[str, List[str]] = {
    "cluster_status": [
        "check how Jetson and KNOX are doing",
        "show cluster health",
        "open cluster telemetry",
        "check system status and node vitals",
        "how is the cluster doing right now",
        "check pulse status and service health",
        "are Jetson and KNOX online and healthy",
    ],
    "deep_research": [
        "do deep research on a topic",
        "research this subject and save a dossier",
        "run multi stage verified research and index it",
        "look up the latest news and information on a topic",
        "search the web for current updates",
        "deep dive into this subject with sources",
    ],
    "knowledge_lookup": [
        "search the SenikDocs for this topic",
        "look up the documentation about this module",
        "what do our docs say about this",
        "query the local knowledge base and cite the passage",
        "find this in the repository docs",
    ],
    "escalate_maximum": [
        "bring in Senik Maximum to solve this",
        "use maximum mode on this hard coding task",
        "escalate this problem to Senik Maximum",
    ],
    "switch_mode": [
        "switch to deep mode",
        "change mode to code or casual or standard or auto",
        "set chat mode to maximum or research",
    ],
    "voice_control": [
        "lets hop on a voice call",
        "speak out loud with Kokoro voice",
        "mute your voice and stop talking",
    ],
    "memory_ops": [
        "remember that my favorite tool is neovim",
        "what do you remember about my setup",
        "forget my saved memory about that",
    ],
    "face_and_ui_control": [
        "show your mini face or hide mini face",
        "switch to classic face or enhanced face",
        "look smug happy focused curious or replay boot animation",
    ],
    "clear_chat": [
        "clear the screen",
        "clear the chat history",
        "wipe this conversation view",
    ],
    "clean_shutdown": [
        "shut down the whole Senik system cleanly",
        "power everything off and stop all Senik daemons",
        "cleanly shut down gateway and services now",
    ],
}

_CASUAL_SHUTDOWN_RE = re.compile(
    r"\b(i'?m\s+shutting\s+down|shutting\s+down\s+for\s+the\s+night|going\s+to\s+bed|sleep|goodnight|my\s+brain\s+is\s+shutting)\b",
    re.I,
)

_CASUAL_GREETING_RE = re.compile(
    r"^\s*(?:hey|hi|hello|yo|sup|hiya)\b[\s,!?.]*(?:senik\b)?[\s,!?.]*$",
    re.I,
)


def _cosine(a: List[float], b: List[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return (dot / (na * nb)) if (na > 1e-9 and nb > 1e-9) else 0.0


def _embed_batch(texts: List[str], url: str, timeout: float = 0.9) -> Optional[List[List[float]]]:
    if not url or not texts:
        return None
    try:
        req = urllib.request.Request(
            f"{url.rstrip('/')}/v1/embeddings",
            data=json.dumps({"input": texts}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8"))
        rows = data.get("data") or []
        vecs = [list(row.get("embedding") or [])[:256] for row in rows]
        return vecs if len(vecs) == len(texts) and all(vecs) else None
    except Exception:
        return None


class SenikIntentRouter:
    """Fast 3-tier semantic + deterministic natural-language intent router."""

    def __init__(self, embedding_url: Optional[str] = None) -> None:
        self.embedding_url = (embedding_url or os.environ.get("SENIK_EMBEDDING_URL", "http://127.0.0.1:18094")).rstrip("/")
        self._lock = threading.Lock()
        self._proto_vecs: Dict[str, List[List[float]]] = {}
        self._proto_attempted = False

    def _ensure_prototypes(self) -> None:
        if self._proto_attempted:
            return
        with self._lock:
            if self._proto_attempted:
                return
            self._proto_attempted = True
            flat_texts: List[str] = []
            owners: List[str] = []
            for intent, samples in INTENT_PROTOTYPES.items():
                for s in samples:
                    flat_texts.append(f"title: {intent} | text: {s}")
                    owners.append(intent)
            vecs = _embed_batch(flat_texts, self.embedding_url, timeout=1.2)
            if vecs:
                for intent, vec in zip(owners, vecs):
                    self._proto_vecs.setdefault(intent, []).append(vec)

    def _extract_args(self, intent: str, text: str) -> Dict[str, Any]:
        t = (text or "").strip()
        low = t.lower()
        if intent == "deep_research":
            topic = t
            patterns = (
                r"(?:do\s+)?(?:deep\s+research|deep\s+dive|investigate)\s+(?:on|into|about)?\s*(.+)$",
                r"^\s*research\s+(?:on|into|about)?\s*(.+)$",
                r"(?:search\s+the\s+web|web\s+search|look\s*up|find|get|gather|fetch)\s+(?:for\s+)?(?:the\s+)?(?:latest|recent|current|live|up[- ]to[- ]date)?\s*(?:news|updates?|info|information|details|facts|data|report|web|internet)?\s*(?:on|about|for|regarding)?\s*(.+)$",
                r"(?:what(?:'s|\s+is)\s+)?(?:the\s+)?(?:latest|recent|current)\s+(?:news|updates?|info|information|developments?|findings?)?\s*(?:on|about|regarding|for)\s+(.+)$",
            )
            for pat in patterns:
                m = re.search(pat, t, re.I)
                if m and m.group(1).strip(" .?!\"'"):
                    topic = m.group(1).strip(" .?!\"'")
                    break
            topic = re.sub(r"\s+and\s+(?:save|summarize|index|cite).*$", "", topic, flags=re.I).strip(" .?!")
            return {"topic": topic or t}
        if intent == "knowledge_lookup":
            q = t
            patterns = (
                r"(?:search|look\s*up|check|find|query|retrieve|scan|consult|pull\s+up|show\s+me)\s+(?:in\s+|from\s+|through\s+)?(?:the\s+|our\s+|your\s+)?(?:senik\s*)?(?:docs?|documentation|senikdocs|knowledge\s*base|knowledge\s*vault|repo|repository|codebase|workspace)\s*(?:for|on|about|regarding|:)?\s*(.+)$",
                r"(?:what|which)\s+(?:do|does)\s+(?:the\s+|our\s+|your\s+)?(?:senik\s*)?(?:docs?|documentation|senikdocs|knowledge\s*base|knowledge\s*vault|repo|repository|codebase|workspace)\s+(?:say|contain|have|mention|know)\s+(?:about|on|regarding|for)?\s*(.+)$",
                r"(?:rag|knowledge|doc|docs|documentation)\s+(?:lookup|look\s*up|search|query|retrieve)\s*(?:for|on|about|:)?\s*(.+)$",
            )
            for pat in patterns:
                m = re.search(pat, t, re.I)
                if m and m.group(1).strip(" .?!\"'"):
                    q = m.group(1).strip(" .?!\"'")
                    break
            return {"query": q or t}
        if intent == "escalate_maximum":
            m = re.search(
                r"(?:(?:switch|change|set)\s+(?:chat\s+)?(?:mode\s+)?to\s+maximum(?:\s+mode)?|use\s+maximum(?:\s+mode)?|senik\s+maximum|maximum\s+mode)\s*(?:to|on|for|:)?\s*(.*)$",
                t,
                re.I,
            )
            return {"task": (m.group(1).strip() if m and m.group(1).strip() else t)}
        if intent == "switch_mode":
            m = re.search(r"\b(auto|casual|standard|deep|code|research|maximum)\b", low)
            return {"mode": m.group(1) if m else "standard"}
        if intent == "voice_control":
            if re.search(r"\b(voice\s+call|hop\s+on\s+a\s+call|call\s+mode)\b", low):
                return {"action": "start_call"}
            if re.search(r"\b(stop\s+talking|barge|be\s+quiet|shut\s+up)\b", low):
                return {"action": "barge_in"}
            if re.search(r"\b(mute|silent|turn\s+off\s+voice|disable\s+voice)\b", low):
                return {"action": "mute"}
            return {"action": "speak_on"}
        if intent == "memory_ops":
            if re.search(r"\bforget\b", low):
                return {"op": "forget", "query": t}
            if re.search(r"\bremember\s+that\b", low):
                return {"op": "remember", "text": t}
            return {"op": "recall", "query": t}
        if intent == "idle_clock_control":
            if re.search(r"\b(radio\s+mode|ambient\s+radio|sleep\s+with\s+radio|turn\s+on\s+(?:the\s+)?radio)\b", low):
                return {"action": "radio_clock"}
            if re.search(r"\b(wake\s+up|good\s+morning|rise\s+and\s+shine)\b", low):
                return {"action": "wake"}
            if re.search(r"\b(what\s+idle\s+animation|which\s+idle\s+animation)\b", low):
                return {"action": "status"}
            if re.search(r"\b(random\s+idle|next\s+idle|new\s+idle\s+animation|show\s+me\s+.*idle\s+animation)\b", low):
                return {"action": "next_scene"}
            return {"action": "sleep_clock"}
        if intent == "face_and_ui_control":
            if re.search(r"\bhide\s+mini\s*-?\s*face\b", low):
                return {"action": "mini_face", "enabled": False}
            if re.search(r"\bshow\s+(?:your\s+)?mini\s*-?\s*face\b", low):
                return {"action": "mini_face", "enabled": True}
            if re.search(r"\bclassic\s+face\b", low):
                return {"action": "face_style", "style": "classic"}
            if re.search(r"\benhanced\s+face\b", low):
                return {"action": "face_style", "style": "enhanced"}
            if re.search(r"\breplay\s+(?:boot\s+)?anim", low):
                return {"action": "replay_anim"}
            m_mood = re.search(
                r"\b(neutral|content|happy|ecstatic|curious|thinking|focus_forge|coding|smug|surprised|drowsy|sad|annoyed|furious|maximum|focused|sleepy|alert)\b",
                low,
            )
            return {"action": "set_mood", "mood": m_mood.group(1) if m_mood else "content"}
        return {}

    def _lexical_match(self, text: str) -> Optional[Tuple[str, float]]:
        low = (text or "").strip().lower()
        if not low:
            return None
        # Explicit sleep-clock / radio / wake-up commands checked BEFORE casual-shutdown filter
        if re.search(r"\b(go\s+to\s+sleep|turn\s+into\s+a\s+clock|enter\s+idle\s+mode|take\s+a\s+nap|sleep\s+clock|radio\s+mode|put\s+on\s+ambient\s+radio|sleep\s+with\s+radio|wake\s+up\s+senik|good\s+morning\s+senik|^good\s+morning[!.]?$|show\s+me\s+a?\s*random\s+idle\s+animation|what\s+idle\s+animation\s+are\s+you\s+doing|next\s+idle\s+animation)\b", low):
            return ("idle_clock_control", 0.93)
        # Safety guard: casual personal "shutting down for the night" NEVER triggers system shutdown
        if _CASUAL_SHUTDOWN_RE.search(low):
            return None
        if re.search(r"\b(shut\s*down|power\s+off|stop\s+all)\b.*\b(senik|system|gateway|daemons?|services?|everything)\b", low):
            return ("clean_shutdown", 0.94)
        if re.search(r"\b(clear|wipe)\s+(the\s+)?(screen|chat|terminal|history)\b", low):
            return ("clear_chat", 0.93)
        if re.search(r"\b(export|save|compile).*\.(pdf)\b|\b(real\s+pdf|as\s+a\s+pdf)\b", low):
            return ("export_pdf_report", 0.93)
        if re.search(r"\b(html\s+report|standalone\s+html|\.html)\b", low):
            return ("write_html_report", 0.92)
        if re.search(r"\b(draft\s+an?\s+email|email\s+to\s+.+\s+(?:summarizing|about|regarding)|queue\s+it\s+for\s+my\s+approval)\b", low):
            return ("draft_email_hitl", 0.93)
        if re.search(r"\b(fix\s+the\s+bug|make\s+pytest\s+pass|inspect\s+.+\.py)\b", low):
            return ("autonomous_code_fix", 0.91)
        deep_research_re = (
            r"\b(do\s+(?:deep\s+)?research|deep\s+research\s+(?:on|into|about)|research\s+.+\s+dossier)\b"
            r"|\b(?:do\s+(?:a\s+)?deep\s+dive|deep\s+dive\s+(?:on|into|about)|investigate\s+(?:on|into|about)?)\b"
            r"|\b(?:search\s+the\s+web|web\s+search|internet\s+search|web\s+research|web\s+lookup)\b"
            r"|\b(?:look\s*up|find|gather|fetch|get)\s+(?:the\s+)?(?:latest|recent|current|live|up[- ]to[- ]date)\b"
            r"|\b(?:latest|recent|current)\s+(?:news|updates?|developments?|findings?|info|information)\b"
            r"|\b(?:research|investigate)\s+(?!(?:mode|docs?|documentation|senikdocs|repo|repository|codebase|workspace|knowledge\s*base|the\s+docs|our\s+docs|the\s+repo|our\s+repo)\b)\S+"
            r"|\b(?:look\s*up|find|gather|fetch)\s+(?:info|information|facts?|details?|news|updates?|data|report)\s+(?:on|about|regarding|for)\b"
            r"|\b(?:what(?:'s|\s+is)\s+the\s+latest\s+(?:on|about|regarding))\b"
        )
        if re.search(deep_research_re, low):
            return ("deep_research", 0.91)
        # Do not hijack multi-step prompts (e.g. "check cluster health, compute X, and write checklist") into a UI-only popover
        try:
            from MultiAgenticSenik.morph_harness.senik_agent_loop import detect_multi_step_plan
            if len(detect_multi_step_plan(text)) >= 2:
                return None
        except Exception:
            pass
        cluster_status_re = (
            r"\b(?:cluster|system|node|nodes|fleet|rig)\s+(?:health|status|telemetry|vitals|pulse|check|report)\b"
            r"|\b(?:check|show|get|run|open|refresh)\s+(?:the\s+)?(?:cluster|system|nodes?|vitals|health|telemetry|pulse|service\s+health|service\s+status|senik\s+health)\b"
            r"|\bhow's\s+(?:the\s+|my\s+|our\s+)?(?:cluster|jetson|knox|nodes?|machines?|servers?|system|rig|services?)\b"
            r"|\bhow\s+(?:(?:is|are)\s+)?(?:the\s+|my\s+|our\s+)?(?:cluster|jetson|knox|nodes?|machines?|servers?|system|rig|services?)\b"
            r"|\b(?:is|are)\s+(?:the\s+)?(?:jetson|knox|kokoro|cluster|nodes?|services?|gateway)\s+(?:up|online|ok|okay|healthy|alive|running|reachable)\b"
            r"|\b(?:pulse|vitals)\s+(?:status|check|report|summary)\b"
            r"|\bhow\s+(?:are|is)\s+jetson\s+and\s+knox\b"
        )
        if re.search(cluster_status_re, low):
            return ("cluster_status", 0.92)
        # Explicit docs / repository RAG lookups (web research checked above so web queries prefer research)
        knowledge_lookup_re = (
            r"\b(?:search|look\s*up|check|find|query|retrieve|scan|consult|pull\s+up|show\s+me)\b[^.?!\n]{0,90}\b(?:docs?|documentation|senikdocs|knowledge\s*base|knowledge\s*vault|repo|repository|codebase|workspace)\b"
            r"|\b(?:what|which)\s+(?:do|does)\s+(?:the\s+|our\s+|your\s+)?(?:senik\s*)?(?:docs?|documentation|senikdocs|knowledge\s*base|knowledge\s*vault|repo|repository|codebase|workspace)\s+(?:say|contain|have|mention|know)\b"
            r"|\b(?:rag|knowledge|doc|docs|documentation)\s+(?:lookup|look\s*up|search|query|retrieve)\b"
        )
        if re.search(knowledge_lookup_re, low) and not re.search(r"\b(?:latest|news|web\s+search|search\s+the\s+web|online)\b", low):
            return ("knowledge_lookup", 0.9)
        if re.search(
            r"\b(bring\s+in\s+(?:senik\s+)?maximum|escalate\b.*\bmaximum|switch\s+to\s+maximum(?:\s+mode)?|use\s+maximum(?:\s+mode)?|maximum\s+mode)\b",
            low,
        ):
            return ("escalate_maximum", 0.91)
        if re.search(
            r"\b(?:switch|change|set|enter|use|go\s+(?:in)?to)\s+(?:the\s+|chat\s+)?(?:mode\s+)?(?:to\s+)?(auto|casual|standard|deep|code|research|maximum)(?:\s+mode)?\b"
            r"|\b(auto|casual|standard|deep|code|research)\s+mode\b",
            low,
        ):
            return ("switch_mode", 0.92)
        if re.search(r"\b(hop\s+on\s+a\s+voice\s+call|start\s+voice\s+call|speak\s+out\s+loud|mute\s+(?:your\s+)?voice|stop\s+talking)\b", low):
            return ("voice_control", 0.92)
        if re.search(r"\b(go\s+to\s+sleep|turn\s+into\s+a\s+clock|enter\s+idle\s+mode|take\s+a\s+nap|sleep\s+clock|radio\s+mode|put\s+on\s+ambient\s+radio|sleep\s+with\s+radio|wake\s+up\s+senik|good\s+morning\s+senik|^good\s+morning[!.]?$|show\s+me\s+a?\s*random\s+idle\s+animation|what\s+idle\s+animation\s+are\s+you\s+doing|next\s+idle\s+animation)\b", low):
            return ("idle_clock_control", 0.93)
        if re.search(
            r"\b(show\s+(?:your\s+)?mini\s*-?\s*face|hide\s+mini\s*-?\s*face|switch\s+to\s+(?:classic|enhanced)\s+face|replay\s+(?:boot\s+)?anim)\b"
            r"|\b(?:look|be|act|appear)\s+(?:neutral|content|happy|ecstatic|curious|thinking|focus_forge|coding|smug|surprised|drowsy|sad|annoyed|furious|maximum|focused|sleepy|alert)\b"
            r"|\b(?:show|play|run|start|do|display|select|switch\s+to|change\s+to|set\s+(?:your\s+)?(?:face|mood|expression)\s+to)\s+(?:me\s+)?(?:a\s+|the\s+|your\s+)?(?:smug|happy|focused|curious|sad|angry|ecstatic|drowsy|surprised|maximum|content|neutral|thinking|focus_forge|coding|annoyed|furious|sleepy|alert)\s*(?:face|expression|mood|animation|anim)?\b",
            low,
        ):
            return ("face_and_ui_control", 0.91)
        if re.search(
            r"^(?:please\s+)?(?:remember\s+that|what\s+do\s+you\s+remember\s+about|forget\s+(?:my|that))\b"
            r"|\b(?:what\s+do\s+you\s+(?:know|have\s+saved|remember)\s+about\s+(?:my|me|our)|recall\b|"
            r"(?:search|check|look\s*up|find)\s+(?:your\s+|my\s+)?(?:memory|saved\s+(?:facts?|notes?|memories)))\b",
            low,
        ):
            return ("memory_ops", 0.88)
        return None

    def resolve(self, text: str) -> Dict[str, Any]:
        """Resolve user text through Tier 1 (/slash) -> Tier 2 (semantic/lexical) -> Tier 3 (chat passthrough)."""
        raw = (text or "").strip()
        if not raw:
            return {"tier": 3, "intent": "chat", "confidence": 0.0, "args": {}, "requires_confirmation": False}
        if raw.startswith("/"):
            parts = raw.split(maxsplit=1)
            return {
                "tier": 1,
                "intent": "slash_command",
                "command": parts[0].lower(),
                "arg": parts[1].strip() if len(parts) > 1 else "",
                "confidence": 1.0,
                "args": {},
                "requires_confirmation": False,
            }
        if _CASUAL_GREETING_RE.match(raw):
            return {"tier": 3, "intent": "chat", "confidence": 0.0, "args": {}, "requires_confirmation": False, "source": "greeting_passthrough"}

        # Multi-step guard BEFORE Tier 2A lexical & Tier 2B semantic matching:
        # compound prompts must reach Gateway's run_multi_step_agent_loop, never a UI popover.
        try:
            from MultiAgenticSenik.morph_harness.senik_agent_loop import detect_multi_step_plan
            if len(detect_multi_step_plan(raw)) >= 2:
                return {"tier": 3, "intent": "chat", "confidence": 0.0, "args": {}, "requires_confirmation": False, "source": "multi_step_passthrough"}
        except Exception:
            pass

        # Tier 2A: Deterministic lexical high-precision match
        lex = self._lexical_match(raw)
        if lex is not None:
            intent, conf = lex
            return {
                "tier": 2,
                "intent": intent,
                "confidence": round(conf, 3),
                "args": self._extract_args(intent, raw),
                "requires_confirmation": (intent == "clean_shutdown"),
                "source": "lexical",
            }

        # Tier 2B: EmbeddingGemma 2 (:18094 MRL 256d) semantic similarity if available
        if _CASUAL_SHUTDOWN_RE.search(raw):
            return {"tier": 3, "intent": "chat", "confidence": 0.0, "args": {}, "requires_confirmation": False}

        self._ensure_prototypes()
        if self._proto_vecs:
            q_vecs = _embed_batch([f"task: search result | query: {raw}"], self.embedding_url, timeout=0.6)
            if q_vecs:
                qv = q_vecs[0]
                best_intent = "chat"
                best_score = 0.0
                for intent, pvecs in self._proto_vecs.items():
                    sc = max(_cosine(qv, pv) for pv in pvecs)
                    if sc > best_score:
                        best_score = sc
                        best_intent = intent
                if best_score >= CONFIDENCE_THRESHOLD:
                    return {
                        "tier": 2,
                        "intent": best_intent,
                        "confidence": round(best_score, 3),
                        "args": self._extract_args(best_intent, raw),
                        "requires_confirmation": (best_intent == "clean_shutdown"),
                        "source": "embedding_gemma_256d",
                    }

        return {"tier": 3, "intent": "chat", "confidence": 0.0, "args": {}, "requires_confirmation": False}
