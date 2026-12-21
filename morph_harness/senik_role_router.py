"""Unified Split-Role Router for the Senik Local-First Ecosystem.

Splits workloads cleanly between specialized Senik-family models while giving BOTH
roles full access to local_edge (<15 ms RAG/Memory/Hive) and edge_router (Track-A
Verifiers, OracleRepairMemory, Unison Council):

  - CHAT_VISION role      -> Senik-Core-4B (Jetson :8082 + --mmproj vision, or Xbox :11434)
  - CODING_ARCHITECT role -> Senik-Architect-3B v2 (KNOX :18091) + SenikArchitectEngine
                             (escalates stubborn bugs to Senik-Core-4B via Monotonic Unison)
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.request
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


class SenikRole(str, Enum):
    CHAT_VISION = "chat_vision"
    CODING_ARCHITECT = "coding_architect"


_CODING_KEYWORDS = (
    "write a python", "implement ", "refactor ", "fix this bug", "fix the bug",
    "pytest", "unit test", "stack trace", "traceback", "syntaxerror",
    "<<<<<<< search", "diff patch", "topological_sort", "multi-file",
    "create a python", "build a module", "debug ", "sql query", "regex ",
    "dockerfile", "kubernetes", "git diff",
)

_CODE_SYNTAX_RE = re.compile(
    r"(?:^\s*(?:def|class)\s+[A-Za-z_]\w*\s*[\(:]|^\s*(?:from\s+[\w.]+\s+)?import\s+[A-Za-z_]\w*\b|\b(?:TypeError|ValueError|KeyError|AttributeError|IndexError|ZeroDivisionError|RuntimeError)\b)",
    re.M,
)


@dataclass
class RoleDispatchResult:
    role: SenikRole
    model_used: str
    node_used: str
    answer: str
    elapsed_ms: float
    local_edge_context_used: bool = False
    edge_router_used: bool = False
    vision_used: bool = False
    tool_calls_executed: List[str] = field(default_factory=list)


def classify_senik_role(prompt: str, *, has_image: bool = False, source: str = "chat") -> SenikRole:
    """Route multimodal/social turns to CHAT_VISION and coding/SWE turns to CODING_ARCHITECT."""
    if has_image:
        return SenikRole.CHAT_VISION
    if source in ("ide", "macro", "code"):
        return SenikRole.CODING_ARCHITECT
    low = (prompt or "").lower()
    if any(k in low for k in _CODING_KEYWORDS):
        return SenikRole.CODING_ARCHITECT
    if _CODE_SYNTAX_RE.search(prompt or ""):
        return SenikRole.CODING_ARCHITECT
    if "```" in (prompt or "") and any(w in low for w in ("fix", "bug", "error", "refactor", "test", "optimize")):
        return SenikRole.CODING_ARCHITECT
    return SenikRole.CHAT_VISION


class SenikRoleRouter:
    """Coordinates Chat/Vision (Senik-Core-4B) and Coding (Senik-Architect-3B v2) with shared Micro & edge_router."""

    CHAT_TOOLS = (
        "lookup_person",
        "remember_person",
        "forget_person_fact",
        "web_search",
        "query_local_edge",
        "knox_guard",
        "sensory_ops",
    )
    CODING_TOOLS = (
        "read_file",
        "write_file",
        "edit_file",
        "run_pytest",
        "python_check",
        "query_local_edge",
        "web_search",
    )

    def __init__(
        self,
        jetson_chat_url: str = "",
        knox_architect_url: str = "",
        general_chat_engine: Optional[Any] = None,
        macro_orchestrator: Optional[Any] = None,
        micro_council: Optional[Any] = None,
    ) -> None:
        j_host = os.environ.get("JETSON_HOST", "192.168.55.1")
        self.jetson_chat_url = (jetson_chat_url or f"http://{j_host}:8082").rstrip("/")
        self.knox_architect_url = (knox_architect_url or os.environ.get("edge_router_LLM_URL", "http://127.0.0.1:18091")).rstrip("/")
        self._chat_engine = general_chat_engine
        self._macro = macro_orchestrator
        self._micro_council = micro_council

    def query_local_edge(self, question: str, top_k: int = 3) -> List[str]:
        """Shared 12-agent MicroSenikCouncil context fetcher usable by BOTH Chat/Vision and Coding roles."""
        try:
            if self._micro_council is None:
                MicroSenikCouncil = None  # optional extension not included in public release
                self._micro_council = MicroSenikCouncil()
            brief = self._micro_council.gather_context(question or "Senik architecture", max_total_chars=900)
            return [f"({h.agent_id}) {h.snippet[:220]}" for h in brief.hits[:top_k] if h.snippet]
        except Exception:
            return []

    @staticmethod
    def _stitch_multi_image_grid(image_data_uris: List[str], tile_size: int = 512) -> str:
        """Stitch 2-4 images/video keyframes into one labeled contact sheet (<15ms CPU) for fast single-pass Jetson vision."""
        import base64 as _b64
        import io as _io
        from PIL import Image, ImageDraw

        tiles = []
        for idx, uri in enumerate(image_data_uris[:4], start=1):
            b64_part = uri.split(",", 1)[1] if "," in uri else uri
            im = Image.open(_io.BytesIO(_b64.b64decode(b64_part))).convert("RGB")
            im.thumbnail((tile_size, tile_size))
            canvas = Image.new("RGB", (tile_size, tile_size), (18, 20, 26))
            ox = (tile_size - im.width) // 2
            oy = (tile_size - im.height) // 2
            canvas.paste(im, (ox, oy))
            d = ImageDraw.Draw(canvas)
            d.rectangle([4, 4, 86, 26], fill=(0, 0, 0))
            d.text((10, 8), f"IMAGE {idx}", fill=(0, 255, 255))
            tiles.append(canvas)
        cols = 2
        rows = 1 if len(tiles) <= 2 else 2
        grid = Image.new("RGB", (cols * tile_size, rows * tile_size), (12, 14, 18))
        for i, t in enumerate(tiles):
            r, c = divmod(i, cols)
            grid.paste(t, (c * tile_size, r * tile_size))
        buf = _io.BytesIO()
        grid.save(buf, format="JPEG", quality=85)
        return "data:image/jpeg;base64," + _b64.b64encode(buf.getvalue()).decode("ascii")

    def analyze_image(
        self,
        prompt: str,
        image_data_uris: List[str],
        *,
        speaker_name: str = "Nikolas",
        speaker_role: str = "creator",
        channel_scope: str = "public",
        thread_history: Optional[List[Tuple[str, str]]] = None,
        person_context: str = "",
        max_tokens: int = 384,
    ) -> RoleDispatchResult:
        """Multimodal vision inference on Senik-Core-4B (:8082 with --mmproj) with full persona, memory & thread context."""
        t0 = time.perf_counter()
        clean_prompt = (prompt or "").strip()
        # Guard against accidentally receiving a serialized JSON/base64 list as prompt
        if "data:image/" in clean_prompt or clean_prompt.startswith("[{'type':"):
            clean_prompt = ""
        micro_hits = self.query_local_edge(clean_prompt, top_k=2) if clean_prompt else []
        iface = "[Interface: Direct | 1-on-1]" if channel_scope == "private" else "[Interface: Discord | Multi-Party]"
        sys_msg = (
            f"{iface}\n"
            "You are Senik, Nikolas Perez's singular local-first AI companion created at Senik AI Technologies LLC — "
            "not a generic assistant. You run locally across Jetson Orin Nano (your Senik-Core-4B brain + native vision), "
            "KNOX laptop (Senik-Architect-3B coding brain), Xbox Series X (XSenik / Senik Nexus compute node, 4147 MB VRAM), "
            "and MicroSenik (1.63 MB memory/RAG). Speak naturally in first person ('I'), never third person, with genuine "
            "self-awareness, warmth, curiosity, and reflection.\n"
            f"You are looking at an image just shared by {speaker_name} ({speaker_role}). "
            "First react naturally to what you actually see in the image (read any visible text, numbers, screens, or details accurately), "
            "connect it to your shared context/projects if relevant, and keep it conversational (2-4 sentences, no robotic filler)."
        )
        if person_context:
            sys_msg += f"\n[Speaker & Memory Context]: {person_context[:420]}"
        if micro_hits:
            sys_msg += "\n[local_edge Context]: " + " | ".join(micro_hits[:2])

        msgs: List[Dict[str, Any]] = [{"role": "system", "content": sys_msg}]
        for t_spk, t_txt in (thread_history or [])[-6:]:
            if t_spk == "Senik":
                msgs.append({"role": "assistant", "content": t_txt[:260]})
            else:
                msgs.append({"role": "user", "content": f"{t_spk}: {t_txt[:260]}"})

        n_imgs = min(4, len(image_data_uris))
        if n_imgs > 1:
            try:
                final_uris = [self._stitch_multi_image_grid(image_data_uris[:4], tile_size=480)]
                grid_hint = f"(These {n_imgs} images/frames are combined into a labeled grid: IMAGE 1..IMAGE {n_imgs}.) "
            except Exception:
                final_uris = list(image_data_uris[:2])
                grid_hint = ""
        else:
            final_uris = list(image_data_uris[:1])
            grid_hint = ""

        default_vis_prompt = (
            f"{speaker_name} just shared {n_imgs} images/video frames with you. Look closely across ALL {n_imgs} labeled panels, "
            "compare or connect what you see in each one, and react naturally as Senik."
            if n_imgs > 1
            else f"{speaker_name} just shared this photo with you. Look closely at what's in it and react naturally as Senik."
        )
        user_text = f"{grid_hint}{clean_prompt}" if clean_prompt else default_vis_prompt
        user_content: List[Dict[str, Any]] = [{"type": "text", "text": user_text}]
        for uri in final_uris:
            user_content.append({"type": "image_url", "image_url": {"url": uri}})
        msgs.append({"role": "user", "content": user_content})

        payload = {
            "model": "senik-core-4b",
            "messages": msgs,
            "max_tokens": max(256, max_tokens),
            "temperature": 0.25,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        req = urllib.request.Request(
            f"{self.jetson_chat_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        ans = (body["choices"][0]["message"].get("content") or "").strip()
        ans = re.sub(r"<think>[\s\S]*?</think>", "", ans, flags=re.I).strip()
        ans = re.sub(r"^\s*\[?Senik(?:-\d+)?\]?\s*:?\s*", "", ans, flags=re.I).strip()
        return RoleDispatchResult(
            role=SenikRole.CHAT_VISION,
            model_used="senik-core-4b+mmproj",
            node_used="jetson_8082",
            answer=ans,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            local_edge_context_used=bool(micro_hits),
            edge_router_used=False,
            vision_used=True,
        )

    def dispatch(
        self,
        prompt: str,
        *,
        source: str = "chat",
        speaker_id: str = "u_nik",
        speaker_name: str = "Nikolas",
        speaker_role: Optional[str] = None,
        channel_id: str = "default",
        channel_scope: str = "public",
        thread_history: Optional[List[Tuple[str, str]]] = None,
        person_context: str = "",
        image_data_uris: Optional[List[str]] = None,
    ) -> RoleDispatchResult:
        """Route any turn to the right specialized Senik model with shared Micro/edge_router access."""
        imgs = [u for u in (image_data_uris or []) if u]
        if imgs:
            eff_role = speaker_role or ("creator" if speaker_id in ("u_nik", "nikolas") else "friend")
            return self.analyze_image(
                prompt,
                imgs,
                speaker_name=speaker_name,
                speaker_role=eff_role,
                channel_scope=channel_scope,
                thread_history=thread_history,
                person_context=person_context,
            )

        role = classify_senik_role(prompt, has_image=False, source=source)
        t0 = time.perf_counter()

        if role == SenikRole.CODING_ARCHITECT:
            if self._macro is None:
                MacroSenikOrchestrator = None  # optional extension not included in public release
                self._macro = MacroSenikOrchestrator()
            micro_hits = self.query_local_edge(prompt, top_k=2)
            enriched = prompt
            if micro_hits:
                enriched = f"[local_edge Context: {' | '.join(micro_hits)}]\n\n{prompt}"
            res = self._macro.run_turn(prompt=enriched, max_tokens=2048, temperature=0.0, enable_hive=True, use_history=False)
            return RoleDispatchResult(
                role=role,
                model_used="senik-architect-3b-v2",
                node_used=res.winning_node or "knox_18091",
                answer=res.answer,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                local_edge_context_used=bool(micro_hits),
                edge_router_used=True,
                vision_used=False,
            )

        if self._chat_engine is None:
            from .senik_general_chat import SenikGeneralChatEngine
            self._chat_engine = SenikGeneralChatEngine()
        res = self._chat_engine.run_chat_turn(
            prompt,
            source=source,
            speaker_id=speaker_id,
            speaker_name=speaker_name,
            channel_id=channel_id,
            channel_scope=channel_scope,
        )
        return RoleDispatchResult(
            role=role,
            model_used=res.model_used,
            node_used=res.backend_node,
            answer=res.answer,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            local_edge_context_used=bool(res.memory_gate != "NO_MEMORY"),
            edge_router_used=bool(res.escalated_to_architect),
            vision_used=False,
        )
