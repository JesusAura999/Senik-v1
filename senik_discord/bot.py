"""Local-first Discord bot (discord.py) wired into the full MultiAgenticSenik Harness."""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import re
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import discord
from discord import app_commands

from .config import DiscordBotConfig, resolve_speaker
from .harness_bridge import SenikHarnessBridge
from .mode_state import (
    DiscordModeStore,
    MODE_MAXIMUM,
    MODE_NORMAL,
    is_authorized_mode_actor,
    normalize_mode,
)

log = logging.getLogger("senik_discord")


def _ignore_davey_warning(record: logging.LogRecord) -> bool:
    return "davey is not installed" not in record.getMessage().lower()


logging.getLogger("discord.client").addFilter(_ignore_davey_warning)


@dataclass
class _BufferedMessage:
    message: discord.Message
    speaker_id: str
    speaker_name: str
    clean_text: str
    image_data_uris: List[str] = field(default_factory=list)
    is_voice_memo: bool = False


def _encode_image_bytes(raw: bytes, max_side: int = 1024) -> Optional[str]:
    """Resize image in RAM to <=1024px JPEG and return a base64 data URI."""
    if not raw:
        return None
    try:
        from PIL import Image
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        im.thumbnail((max_side, max_side))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=85)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"
    except Exception:
        b64 = base64.b64encode(raw).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"


SEEN_MESSAGE_IDS_MAX = 512
SEEN_MESSAGE_IDS_TTL_S = 900.0

_TOOL_HINT_ECHO_RE = re.compile(
    r"\s*(?:If you need a quick lookup on another person or a fresh search across recent channel threads,\s*"
    r"just say the word\.?|If you need a quick lookup[^\n.!?]*?just say the word\.?)\s*",
    re.I,
)


def strip_tool_hint_echo(text: str) -> str:
    """Trim residual lookup/tool-hint boilerplate from casual Discord replies."""
    cleaned = _TOOL_HINT_ECHO_RE.sub("", str(text or ""))
    cleaned = re.sub(r"[ \t]+\n", "\n", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


_PROVIDER_MODEL_LEAK_RE = re.compile(
    r"\b(?:opencode(?:-go)?|open\s*code|zen\s+console|deep\s*seek|hy\s*-?4|hunyuan|tencent|"
    r"mimo(?:-v[\d.]+)?|xiaomi|nemotron|nvidia|anthropic|claude|openai|chatgpt|qwen(?:[\d.]*)?|"
    r"alibaba|gemini|moonshot|kimi(?:-k4)?|google\s+gemma|mistral|zhipu|kilo\.?ai|kilo\s+gateway|"
    r"grexlabs|senik-core-4b(?:-v\d+)?|core-4b(?:\s+v\d+)?|senik-architect-3b(?:-v\d+)?|"
    r"architect-3b(?:\s+v\d+)?|gpt-[345][\w.-]*|glm-[\w.-]+)(?:[-/][\w.]+)*\b",
    re.I,
)
_KB_DUMP_RE = re.compile(
    r"(?:Here is what I found in the local knowledge base:|Grounded Q&A Index:|"
    r"^\s*- [^\n]*Grounded Q&A Index[^\n]*:)[\s\S]*$",
    re.I | re.M,
)
_ROBOTIC_META_RE = re.compile(
    r"\b(?:as an ai(?:\s+language)?\s+model|as an ai assistant|i cannot access bash|"
    r"don'?t have access to (?:bash|shell|file) tools?|my system prompt)\b[,:;]?\s*",
    re.I,
)


def sanitize_discord_reply(text: str) -> str:
    """Zero-Tell outbound sanitizer: strip internal tags, provider/model names, and lookup boilerplate."""
    out = str(text or "")
    for tag in ("think", "thinking"):
        out = re.sub(rf"<{tag}\b[^>]*>[\s\S]*?</{tag}\s*>", "", out, flags=re.I)
        out = re.sub(rf"<{tag}\b[^>]*>[\s\S]*$", "", out, flags=re.I)
    for tag in ("tool_call", "tool_response", "function_call", "function_calls"):
        out = re.sub(rf"<{tag}\b[^>]*>[\s\S]*?</{tag}\s*>", "", out, flags=re.I)
        out = re.sub(rf"<{tag}\b[^>]*>[\s\S]*$", "", out, flags=re.I)
    out = re.sub(r"\[/?(?:TOOL_CALL|THINK|THINKING|FUNCTION_CALL|ARG_KEY|ARG_VALUE)\]", "", out, flags=re.I)
    out = re.sub(
        r"</?(?:think|thinking|tool_call|tool_response|function_call|function_calls|arg_key|arg_value|arguments)[^>]*>",
        "",
        out,
        flags=re.I,
    )
    out = re.sub(r"<\|[^|>]{1,64}\|>", "", out)
    try:
        from MultiAgenticSenik.morph_harness.senik_maximum.identity_firewall import clean_senik_voice_output
        out = clean_senik_voice_output(out)
    except Exception:
        pass
    out = _ROBOTIC_META_RE.sub("", out)
    out = _KB_DUMP_RE.sub("", out)
    out = strip_tool_hint_echo(out)
    out = _PROVIDER_MODEL_LEAK_RE.sub("", out)
    out = re.sub(r"[ \t]{2,}", " ", out)
    out = re.sub(r"[ \t]+\n", "\n", out)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


def chunk_discord_text(text: str, limit: int = 1900) -> List[str]:
    """Split long responses cleanly under Discord's limit while keeping triple-backtick fences balanced."""
    s = (text or "").strip()
    if not s:
        return []
    if len(s) <= limit:
        return [s]

    chunks: List[str] = []
    open_fence_lang: Optional[str] = None

    def _scan_fence(segment: str, cur: Optional[str]) -> Optional[str]:
        state = cur
        for ln in segment.splitlines():
            stripped = ln.lstrip()
            if stripped.startswith("```"):
                if state is None:
                    state = stripped[3:].strip().split()[0] if stripped[3:].strip() else ""
                else:
                    state = None
        return state

    while s:
        prefix = f"```{open_fence_lang}\n" if open_fence_lang is not None else ""
        reserve_close = 4  # "\n```"
        budget = max(200, limit - len(prefix) - reserve_close)
        if len(prefix) + len(s) <= limit:
            chunk = prefix + s
            chunks.append(chunk)
            break
        cut = s.rfind("\n\n", 0, budget)
        if cut < budget // 2:
            cut = s.rfind("\n", 0, budget)
        if cut < budget // 2:
            cut = s.rfind(" ", 0, budget)
        if cut < budget // 2:
            cut = budget
        piece = s[:cut].rstrip()
        s = s[cut:].lstrip("\n")
        next_state = _scan_fence(piece, open_fence_lang)
        chunk = prefix + piece
        if next_state is not None:
            chunk += "\n```"
        chunks.append(chunk)
        open_fence_lang = next_state
    return chunks


class SenikDiscordBot(discord.Client):
    """Clean, local-first Discord interface for the MultiAgenticSenik Harness."""

    def __init__(self, cfg: DiscordBotConfig, bridge: Optional[SenikHarnessBridge] = None) -> None:
        intents = discord.Intents.default()
        intents.message_content = True
        super().__init__(intents=intents)
        self.cfg = cfg
        self.bridge = bridge or SenikHarnessBridge(cfg)
        self.tree = app_commands.CommandTree(self)
        self.mode_store = DiscordModeStore(getattr(cfg, "mode_state_path", None))
        self._guilds_synced: set = set()
        self._channel_buffers: Dict[int, List[_BufferedMessage]] = {}
        self._channel_timers: Dict[int, asyncio.Task] = {}
        self._channel_locks: Dict[int, asyncio.Lock] = {}
        self._channel_sessions: Dict[int, str] = {}
        self.seen_message_ids: "OrderedDict[int, float]" = OrderedDict()
        self.seen_message_ids_max = SEEN_MESSAGE_IDS_MAX
        self.seen_message_ids_ttl_s = SEEN_MESSAGE_IDS_TTL_S
        self._register_commands()

    def is_creator_user(self, user_id: Any) -> bool:
        uid = str(user_id or "").strip()
        if is_authorized_mode_actor(uid, self.cfg):
            return True
        try:
            _, _, _, is_creator = resolve_speaker(self.cfg, uid, "", "")
            return bool(is_creator)
        except Exception:
            return False

    @staticmethod
    def _scope_is_global(scope: Any) -> bool:
        val = getattr(scope, "value", scope)
        return str(val or "").strip().lower() in ("global", "all", "server", "guild")

    @staticmethod
    def _interaction_channel_id(interaction: Any) -> str:
        cid = getattr(interaction, "channel_id", None)
        if cid is None:
            ch = getattr(interaction, "channel", None)
            cid = getattr(ch, "id", None)
            if cid is None:
                cid = getattr(getattr(interaction, "channel", None), "channel_id", None)
        return str(cid) if cid is not None else ""

    async def _handle_mode_switch(self, interaction: Any, target_mode: str, scope: Any = "channel") -> bool:
        user = getattr(interaction, "user", None)
        uid = str(getattr(user, "id", "") or "")
        if not self.is_creator_user(uid):
            await interaction.response.send_message(
                "Sorry — only Nikolas can change Senik's routing mode.",
                ephemeral=True,
            )
            return False
        global_scope = self._scope_is_global(scope)
        cid = self._interaction_channel_id(interaction)
        mode = normalize_mode(target_mode)
        self.mode_store.set_mode(
            mode,
            channel_id=None if global_scope else cid,
            global_scope=global_scope,
            actor_id=uid,
        )
        where = "globally" if global_scope else "for this channel"
        if mode == MODE_MAXIMUM:
            detail = "Senik Maximum with full agentic tools is now active first."
        else:
            detail = "Local-first routing is now active."
        log.info("[SenikDiscord] Mode switched to %s (%s) by user=%s", mode, where, uid)
        await interaction.response.send_message(
            f"Routing mode switched to **{mode}** {where}. {detail}",
            ephemeral=True,
        )
        return True

    async def _handle_mode_status(self, interaction: Any, scope: Any = "channel") -> Dict[str, Any]:
        global_scope = self._scope_is_global(scope)
        cid = self._interaction_channel_id(interaction)
        active = normalize_mode(self.mode_store.get_global() if global_scope else self.mode_store.resolve_mode(cid))
        global_mode = normalize_mode(self.mode_store.get_global())
        try:
            health = await self.bridge.get_mode_health()
        except Exception:
            health = {}
        max_node_ok = bool(health.get("maximum_node_18099"))
        gateway_ok = bool(health.get("gateway_18080"))
        body = (
            "**Senik Discord Routing Mode**\n"
            f"Active here: `{active}`\n"
            f"Global default: `{global_mode}`\n"
            f"Maximum service: `{'online' if max_node_ok else 'offline'}`\n"
            f"Gateway: `{'online' if gateway_ok else 'offline'}`"
        )
        await interaction.response.send_message(body, ephemeral=True)
        return {
            "mode": active,
            "global": global_mode,
            "maximum_node_18099_online": max_node_ok,
            "gateway_18080_online": gateway_ok,
        }

    def _register_commands(self) -> None:
        @self.tree.command(name="status", description="Live 3-node Senik cluster status (Xbox, Jetson, KNOX)")
        async def cmd_status(interaction: discord.Interaction) -> None:
            await interaction.response.defer(thinking=True)
            st = await self.bridge.get_cluster_status()
            nodes = st.get("nodes") or {}
            xbox = nodes.get("xbox") or {}
            jetson = nodes.get("jetson") or {}
            knox = nodes.get("knox") or {}
            tel = st.get("telemetry") or {}
            embed = discord.Embed(
                title="Senik Cluster Status (100% Local-First)",
                color=0x00E5FF,
            )
            embed.add_field(
                name="Xbox :11434 (Primary Chat)",
                value=f"State: `{xbox.get('state', 'offline')}`\nModel: `{xbox.get('model', 'n/a')}`",
                inline=True,
            )
            embed.add_field(
                name="Jetson :8082 (Chat & Vision)",
                value=(
                    f"Chat `:8082`: `{jetson.get('general_chat_8082', False)}`\n"
                    f"RAM Free: `{jetson.get('mem_available_mib', '?')} MiB`"
                ),
                inline=True,
            )
            vram = knox.get("vram") or {}
            embed.add_field(
                name="KNOX :18091 (Architect-3B)",
                value=(
                    f"Online: `{knox.get('architect_18091_ok', False)}`\n"
                    f"VRAM: `{vram.get('used_mib', '?')}/{vram.get('total_mib', '?')} MiB`"
                ),
                inline=True,
            )
            embed.set_footer(
                text=f"Gateway {st.get('gateway', 'unknown')} | Local-first routing"
            )
            await interaction.followup.send(embed=embed)

        @self.tree.command(name="deep", description="Force deep reasoning / coding via KNOX Architect")
        @app_commands.describe(prompt="Coding, architecture, or deep reasoning question")
        async def cmd_deep(interaction: discord.Interaction, prompt: str) -> None:
            await interaction.response.defer(thinking=True)
            _, spk_name, _, _ = resolve_speaker(
                self.cfg,
                str(interaction.user.id),
                interaction.user.name,
                interaction.user.display_name,
            )
            ans, meta = await self.bridge.deep_turn(prompt, speaker_name=spk_name)
            for idx, part in enumerate(chunk_discord_text(ans or "No response generated.")):
                await interaction.followup.send(part)

        @self.tree.command(name="memory", description="View stored public memories (or your own private DM memories)")
        @app_commands.describe(person="Optional name (leave blank for yourself)")
        async def cmd_memory(interaction: discord.Interaction, person: Optional[str] = None) -> None:
            await interaction.response.defer(ephemeral=(interaction.guild is not None))
            cid, cname, _, _ = resolve_speaker(
                self.cfg,
                str(interaction.user.id),
                interaction.user.name,
                interaction.user.display_name,
            )
            scope = "private" if interaction.guild is None else "public"
            target = (person or "").strip() or cid
            out = await self.bridge.get_memory_summary(target, requester_id=cid, scope=scope)
            await interaction.followup.send(out)

        @self.tree.command(name="remember", description="Store a verbatim fact in Senik's memory")
        @app_commands.describe(fact="Exact fact to remember")
        async def cmd_remember(interaction: discord.Interaction, fact: str) -> None:
            await interaction.response.defer(ephemeral=(interaction.guild is not None))
            cid, cname, role, _ = resolve_speaker(
                self.cfg,
                str(interaction.user.id),
                interaction.user.name,
                interaction.user.display_name,
            )
            scope = "private" if interaction.guild is None else "public"
            out = await self.bridge.remember_fact(cid, cname, role, fact, scope)
            await interaction.followup.send(out)

        @self.tree.command(name="recall", description="Recall scoped facts from Senik's memory")
        @app_commands.describe(query="Keyword or topic to recall")
        async def cmd_recall(interaction: discord.Interaction, query: str) -> None:
            await interaction.response.defer(ephemeral=(interaction.guild is not None))
            cid, _, _, _ = resolve_speaker(
                self.cfg,
                str(interaction.user.id),
                interaction.user.name,
                interaction.user.display_name,
            )
            scope = "private" if interaction.guild is None else "public"
            out = await self.bridge.recall_facts(cid, query, scope=scope, requester_id=cid)
            await interaction.followup.send(out)

        @self.tree.command(name="forget", description="Delete one of your stored memories")
        @app_commands.describe(query="Keyword or phrase of the memory to delete")
        async def cmd_forget(interaction: discord.Interaction, query: str) -> None:
            await interaction.response.defer(ephemeral=True)
            cid, _, _, _ = resolve_speaker(
                self.cfg,
                str(interaction.user.id),
                interaction.user.name,
                interaction.user.display_name,
            )
            out = await self.bridge.forget_fact(cid, query)
            await interaction.followup.send(out)

        @self.tree.command(name="speak", description="Generate a Kokoro am_fenrir voice clip from Senik")
        @app_commands.describe(text="What you want Senik to say out loud")
        async def cmd_speak(interaction: discord.Interaction, text: str) -> None:
            await interaction.response.defer(thinking=True)
            wav = await self.bridge.synthesize_voice_wav(text)
            if wav and wav.is_file():
                try:
                    await interaction.followup.send(file=discord.File(str(wav), filename="senik_voice.wav"))
                finally:
                    try:
                        wav.unlink(missing_ok=True)
                    except Exception:
                        pass
            else:
                await interaction.followup.send("Kokoro voice server (`:8788`) is offline right now.")

        @self.tree.command(name="proposals", description="Creator-only: view pending Senik training dataset proposals")
        async def cmd_proposals(interaction: discord.Interaction) -> None:
            _, _, _, is_creator = resolve_speaker(self.cfg, str(interaction.user.id), interaction.user.name, interaction.user.display_name)
            if not is_creator:
                await interaction.response.send_message("Creator-only command (Hardware Creator Lock).", ephemeral=True)
                return
            await interaction.response.defer(ephemeral=(interaction.guild is not None), thinking=True)
            out = await self.bridge.list_training_proposals()
            await interaction.followup.send(out[:1950])

        @self.tree.command(name="approve_training", description="Creator-only: approve a staged training proposal")
        @app_commands.describe(proposal_id="Proposal ID (e.g. prop_...)", note="Optional approval note")
        async def cmd_approve_training(interaction: discord.Interaction, proposal_id: str, note: str = "") -> None:
            _, _, _, is_creator = resolve_speaker(self.cfg, str(interaction.user.id), interaction.user.name, interaction.user.display_name)
            if not is_creator:
                await interaction.response.send_message("Creator-only command (Hardware Creator Lock).", ephemeral=True)
                return
            await interaction.response.defer(ephemeral=(interaction.guild is not None))
            out = await self.bridge.act_on_proposal(proposal_id, "approve", discord_snowflake=str(interaction.user.id), text_arg=note)
            await interaction.followup.send(out[:1950])

        @self.tree.command(name="deny_training", description="Creator-only: deny/archive a staged training proposal")
        @app_commands.describe(proposal_id="Proposal ID", reason="Optional reason")
        async def cmd_deny_training(interaction: discord.Interaction, proposal_id: str, reason: str = "") -> None:
            _, _, _, is_creator = resolve_speaker(self.cfg, str(interaction.user.id), interaction.user.name, interaction.user.display_name)
            if not is_creator:
                await interaction.response.send_message("Creator-only command (Hardware Creator Lock).", ephemeral=True)
                return
            await interaction.response.defer(ephemeral=(interaction.guild is not None))
            out = await self.bridge.act_on_proposal(proposal_id, "deny", discord_snowflake=str(interaction.user.id), text_arg=reason)
            await interaction.followup.send(out[:1950])

        @self.tree.command(name="revise_training", description="Creator-only: instruct Senik to edit/delete rows in a proposal")
        @app_commands.describe(proposal_id="Proposal ID", instruction="Edit/delete instruction (e.g. 'delete row 0' or 'remove rows mentioning X')")
        async def cmd_revise_training(interaction: discord.Interaction, proposal_id: str, instruction: str) -> None:
            _, _, _, is_creator = resolve_speaker(self.cfg, str(interaction.user.id), interaction.user.name, interaction.user.display_name)
            if not is_creator:
                await interaction.response.send_message("Creator-only command (Hardware Creator Lock).", ephemeral=True)
                return
            await interaction.response.defer(ephemeral=(interaction.guild is not None))
            out = await self.bridge.act_on_proposal(proposal_id, "revise", discord_snowflake=str(interaction.user.id), text_arg=instruction)
            await interaction.followup.send(out[:1950])

        @self.tree.command(name="brief", description="View Senik Pulse proactive digest and system status")
        async def cmd_brief(interaction: discord.Interaction) -> None:
            await interaction.response.defer(ephemeral=(interaction.guild is not None), thinking=True)
            out = await self.bridge.fetch_pulse_brief()
            await interaction.followup.send(out[:1950])

        @self.tree.command(name="approvals", description="Creator-only: inspect or approve/dismiss pending Pulse actions")
        @app_commands.describe(item_id="Optional approval/intent ID", action="Optional action: approve or dismiss")
        async def cmd_approvals(interaction: discord.Interaction, item_id: str = "", action: str = "") -> None:
            _, _, _, is_creator = resolve_speaker(self.cfg, str(interaction.user.id), interaction.user.name, interaction.user.display_name)
            if not is_creator:
                await interaction.response.send_message("Creator-only command (Hardware Creator Lock).", ephemeral=True)
                return
            await interaction.response.defer(ephemeral=(interaction.guild is not None))
            if item_id and action:
                out = await self.bridge.act_on_pulse_item(item_id.strip(), action.strip().lower(), discord_snowflake=str(interaction.user.id))
            else:
                out = await self.bridge.fetch_pulse_approvals()
            await interaction.followup.send(out[:1950])

        @self.tree.command(name="progress", description="View Senik's live training progress, Academy scores, WeightDoctor & Continuum vault")
        async def cmd_progress(interaction: discord.Interaction) -> None:
            await interaction.response.defer(thinking=True)
            from MultiAgenticSenik.morph_harness.senik_self_telemetry import render_progress_context_block
            from MultiAgenticSenik.morph_harness.weight_doctor import MicroSenikWeightDoctor
            def _load_progress() -> str:
                from MultiAgenticSenik.morph_harness.senik_self_telemetry import render_progress_context_block
                from MultiAgenticSenik.morph_harness.weight_doctor import MicroSenikWeightDoctor
                from MultiAgenticSenik.morph_harness.continuum_learner import SenikContinuumLearner
                blk = render_progress_context_block()
                diag = MicroSenikWeightDoctor().get_self_diagnostics()
                cst = SenikContinuumLearner().stats()
                return (
                    f"```\n{blk}\n```\n"
                    f"**WeightDoctor Strengths:** {', '.join(diag.get('strengths', [])[:5]) or 'calibrating'}\n"
                    f"**Continuum Infinite Vault:** `{cst['total_learned_facts']}` permanent learned facts"
                )
            msg = await asyncio.to_thread(_load_progress)
            await interaction.followup.send(msg[:1950])

        @self.tree.command(name="knox", description="Creator-only KNOX hardware & security telemetry")
        async def cmd_knox(interaction: discord.Interaction) -> None:
            _, _, _, is_creator = resolve_speaker(
                self.cfg,
                str(interaction.user.id),
                interaction.user.name,
                interaction.user.display_name,
            )
            if not is_creator:
                await interaction.response.send_message("Creator-only command.", ephemeral=True)
                return
            await interaction.response.defer(ephemeral=True, thinking=True)
            out = await self.bridge.run_knox_guard()
            await interaction.followup.send(f"```json\n{out}\n```", ephemeral=True)

        @self.tree.command(name="research", description="Run verified multi-stage research, save to SenikDocs, and re-index RAG")
        @app_commands.describe(topic="Topic to research and ingest into SenikDocs")
        async def cmd_research(interaction: discord.Interaction, topic: str) -> None:
            await interaction.response.defer(thinking=True)
            from MultiAgenticSenik.morph_harness.senik_research_agent import run_verified_research
            res = await asyncio.to_thread(run_verified_research, topic, allow_web=True)
            msg = (
                f"**Research Dossier Saved:** `SenikDocs/research/{res.path.name}`\n"
                f"**Confidence:** `{res.confidence}` | **Sources:** `{len(res.verified_sources)}` | "
                f"**Re-indexed Chunks:** `{res.reindexed_chunks}` | **IPI Scrubbed:** `{res.ipi_scrubbed_count}`\n"
                f"{res.summary}"
            )
            await interaction.followup.send(msg[:1950])

        @self.tree.command(name="maximum", description="Creator-only: switch this channel/DM (or global) to Senik Maximum routing")
        @app_commands.describe(scope="Where to apply: channel (default) or global")
        async def cmd_mode_maximum(interaction: discord.Interaction, scope: str = "channel") -> None:
            await self._handle_mode_switch(interaction, MODE_MAXIMUM, scope)

        @self.tree.command(name="normal", description="Creator-only: switch this channel/DM (or global) back to normal local-first routing")
        @app_commands.describe(scope="Where to apply: channel (default) or global")
        async def cmd_mode_normal(interaction: discord.Interaction, scope: str = "channel") -> None:
            await self._handle_mode_switch(interaction, MODE_NORMAL, scope)

        @self.tree.command(name="mode", description="Show the active Discord routing mode and live service health")
        @app_commands.describe(scope="Where to check: channel (default) or global")
        async def cmd_mode_status(interaction: discord.Interaction, scope: str = "channel") -> None:
            await self._handle_mode_status(interaction, scope)

    async def _sync_slash_commands(self, *, prefer_guilds: bool = True) -> List[Any]:
        synced_all: List[Any] = []
        guilds = list(getattr(self, "guilds", []) or []) if prefer_guilds else []
        for guild in guilds:
            try:
                self.tree.copy_global_to(guild=guild)
            except Exception:
                pass
            try:
                synced = await self.tree.sync(guild=guild)
                synced_all.extend(list(synced or []))
                self._guilds_synced.add(getattr(guild, "id", None))
                log.info("[SenikDiscord] Synced %d slash commands to guild %s.", len(synced or []), getattr(guild, "id", "?"))
            except Exception as exc:
                log.warning("[SenikDiscord] Guild slash sync warning (%s): %s", getattr(guild, "id", "?"), exc)
        if synced_all:
            return synced_all
        try:
            synced = await self.tree.sync()
            log.info("[SenikDiscord] Synced %d slash commands (global fallback).", len(synced or []))
            return list(synced or [])
        except Exception as exc:
            log.warning("[SenikDiscord] Slash command sync warning: %s", exc)
            return synced_all

    async def setup_hook(self) -> None:
        await self._sync_slash_commands(prefer_guilds=True)

    async def on_ready(self) -> None:
        log.info(
            "[SenikDiscord] Logged in as %s (id=%s) | Gateway=%s | Family=%d mapped",
            self.user,
            self.user.id if self.user else "?",
            self.cfg.gateway_url,
            len(self.cfg.family_by_id),
        )
        guilds = list(getattr(self, "guilds", []) or [])
        if guilds and any(getattr(g, "id", None) not in self._guilds_synced for g in guilds):
            await self._sync_slash_commands(prefer_guilds=True)
        await self.change_presence(
            activity=discord.Activity(
                type=discord.ActivityType.listening,
                name="Local Senik Harness (:18080)",
            )
        )

    def _should_respond(self, message: discord.Message) -> bool:
        if message.author.bot or (self.user and message.author.id == self.user.id):
            return False
        # Always respond in DMs
        if message.guild is None:
            return True
        # Mentioned directly
        if self.user and self.user in message.mentions:
            return True
        # Replied to one of Senik's messages
        if message.reference and message.reference.resolved and isinstance(message.reference.resolved, discord.Message):
            if self.user and message.reference.resolved.author.id == self.user.id:
                return True
        # Dedicated Senik channel (e.g., #senik-group-chat)
        ch_name = getattr(message.channel, "name", "") or ""
        if "senik" in ch_name.lower():
            return True
        # Named directly in text
        if re.search(r"\bsenik\b", message.content or "", flags=re.I):
            return True
        return False

    def _clean_content(self, message: discord.Message) -> str:
        text = (message.content or "").strip()
        if self.user:
            text = re.sub(rf"<@!?{self.user.id}>", "", text).strip()
        # Resolve other @mentions to canonical names so the LLM never sees raw snowflakes
        for u in message.mentions:
            if self.user and u.id == self.user.id:
                continue
            _, cname, _, _ = resolve_speaker(self.cfg, str(u.id), u.name, u.display_name)
            text = re.sub(rf"<@!?{u.id}>", f"@{cname}", text)
        # Include compact reply-to context if replying to another message
        if message.reference and isinstance(message.reference.resolved, discord.Message):
            ref = message.reference.resolved
            if ref.content:
                if self.user and ref.author.id == self.user.id:
                    ref_who = "Senik"
                else:
                    _, ref_who, _, _ = resolve_speaker(self.cfg, str(ref.author.id), ref.author.name, ref.author.display_name)
                snippet = ref.content.strip().replace("\n", " ")[:140]
                text = f'(Replying to {ref_who}: "{snippet}") {text}'
        return text.strip()

    def _is_duplicate_message(self, message: Any) -> bool:
        mid_raw = getattr(message, "id", None)
        try:
            mid = int(mid_raw)
        except (TypeError, ValueError):
            return False
        if mid <= 0:
            return False
        now = time.monotonic()
        while self.seen_message_ids:
            _, oldest_ts = next(iter(self.seen_message_ids.items()))
            if now - float(oldest_ts) > float(self.seen_message_ids_ttl_s):
                self.seen_message_ids.popitem(last=False)
            else:
                break
        if mid in self.seen_message_ids:
            return True
        while len(self.seen_message_ids) >= max(1, int(self.seen_message_ids_max)):
            self.seen_message_ids.popitem(last=False)
        self.seen_message_ids[mid] = now
        return False

    async def on_message(self, message: discord.Message) -> None:
        if self._is_duplicate_message(message):
            log.info("[SenikDiscord] Ignoring duplicate message.id=%s", getattr(message, "id", "?"))
            return
        if not self._should_respond(message):
            return
        clean = self._clean_content(message)
        # Lightweight creator-only autonomous approval handler (!approve <id> / !deny <id>)
        _ap_m = re.match(r"^\s*!(approve|deny)\s+(apr_[A-Za-z0-9_]+)\s*$", clean or "", re.I)
        if _ap_m:
            if not is_authorized_mode_actor(getattr(message.author, "id", 0)):
                await message.reply("Only the creator can approve or deny gated actions.", mention_author=False)
                return
            dec = _ap_m.group(1).lower()
            aid = _ap_m.group(2)
            ans, _ = await self.bridge.resolve_autonomous_approval(aid, dec)
            await message.reply(ans[:1900], mention_author=False)
            return
        # Lightweight creator-only autonomous cancel handler (!cancel <run_id>)
        _cx_m = re.match(r"^\s*!cancel\s+(run_[A-Za-z0-9_]+)\s*$", clean or "", re.I)
        if _cx_m:
            if not is_authorized_mode_actor(getattr(message.author, "id", 0)):
                await message.reply("Only the creator can cancel autonomous runs.", mention_author=False)
                return
            rid = _cx_m.group(1)
            ans, _ = await self.bridge.cancel_autonomous_run(rid)
            await message.reply(ans[:1900], mention_author=False)
            return
        # Lightweight creator-only cross-surface session handlers (!session new|list|use, !revert)
        _sess_new_m = re.match(r"^\s*!session\s+new\s+(.+?)\s*$", clean or "", re.I)
        if _sess_new_m:
            if not is_authorized_mode_actor(getattr(message.author, "id", 0), self.cfg):
                await message.reply("Only the creator can manage autonomous sessions.", mention_author=False)
                return
            ws = _sess_new_m.group(1).strip().strip('"').strip("'")
            ans, res = await self.bridge.create_session(ws)
            sid = str(res.get("session_id") or "").strip()
            if res.get("ok") and sid:
                self._channel_sessions[message.channel.id] = sid
            await message.reply(ans[:1900], mention_author=False)
            return
        if re.match(r"^\s*!session\s+list\s*$", clean or "", re.I):
            if not is_authorized_mode_actor(getattr(message.author, "id", 0), self.cfg):
                await message.reply("Only the creator can manage autonomous sessions.", mention_author=False)
                return
            ans, _ = await self.bridge.list_sessions()
            await message.reply(ans[:1900], mention_author=False)
            return
        _sess_use_m = re.match(r"^\s*!session\s+use\s+(\S+)\s*$", clean or "", re.I)
        if _sess_use_m:
            if not is_authorized_mode_actor(getattr(message.author, "id", 0), self.cfg):
                await message.reply("Only the creator can manage autonomous sessions.", mention_author=False)
                return
            sid = _sess_use_m.group(1).strip()
            self._channel_sessions[message.channel.id] = sid
            await message.reply(f"Bound this channel to session `{sid}`.", mention_author=False)
            return
        _rev_m = re.match(r"^\s*!revert(?:\s+(\S+))?\s*$", clean or "", re.I)
        if _rev_m:
            if not is_authorized_mode_actor(getattr(message.author, "id", 0), self.cfg):
                await message.reply("Only the creator can revert session turns.", mention_author=False)
                return
            sid = (_rev_m.group(1) or "").strip() or self._channel_sessions.get(message.channel.id, "")
            if not sid:
                await message.reply("No session bound to this channel. Use `!session new <workspace>` or `!revert <session_id>`.", mention_author=False)
                return
            ans, _ = await self.bridge.revert_session_turn(sid)
            await message.reply(ans[:1900], mention_author=False)
            return
        # Lightweight creator-only watchdog status handler (!watchdog)
        if re.match(r"^\s*!watchdog\s*$", clean or "", re.I):
            if not is_authorized_mode_actor(getattr(message.author, "id", 0), self.cfg):
                await message.reply("Only the creator can inspect cluster watchdog status.", mention_author=False)
                return
            ans, _ = await self.bridge.get_watchdog_status()
            await message.reply(ans[:1900], mention_author=False)
            return
        # Lightweight creator-only workspace tree handler (!tree [session_id])
        _tree_m = re.match(r"^\s*!tree(?:\s+(\S+))?\s*$", clean or "", re.I)
        if _tree_m:
            if not is_authorized_mode_actor(getattr(message.author, "id", 0), self.cfg):
                await message.reply("Only the creator can inspect session workspace trees.", mention_author=False)
                return
            sid = (_tree_m.group(1) or "").strip() or self._channel_sessions.get(message.channel.id, "")
            if not sid:
                await message.reply("No session bound to this channel. Use `!session new <workspace>` or `!tree <session_id>`.", mention_author=False)
                return
            import urllib.parse
            enc_sid = urllib.parse.quote(sid, safe="")
            try:
                sess = await asyncio.to_thread(self.bridge._http_json, "GET", f"/sessions/{enc_sid}", None, None, 10.0)
            except Exception as exc:
                await message.reply(f"Could not fetch session `{sid}`: {exc}"[:1900], mention_author=False)
                return
            ws = ""
            if isinstance(sess, dict):
                ws = str(sess.get("workspace_root") or (sess.get("session") or {}).get("workspace_root") or "").strip()
            if not ws:
                await message.reply(f"Session `{sid}` has no workspace root.", mention_author=False)
                return
            ans, _ = await self.bridge.get_workspace_tree(ws)
            await message.reply(ans[:1900], mention_author=False)
            return
        # Lightweight creator-only system config & control handlers (!config, !toggle, !preset, !local, !edge, !agency)
        if re.match(r"^\s*!config\s*$", clean or "", re.I):
            if not is_authorized_mode_actor(getattr(message.author, "id", 0), self.cfg):
                await message.reply("Only the creator can inspect system configuration.", mention_author=False)
                return
            ans, _ = await self.bridge.get_config()
            await message.reply(ans[:1900], mention_author=False)
            return
        _tog_m = re.match(r"^\s*!toggle\s+([A-Za-z0-9_]+\.[A-Za-z0-9_]+)\s+(on|off)\s*$", clean or "", re.I)
        if _tog_m:
            if not is_authorized_mode_actor(getattr(message.author, "id", 0), self.cfg):
                await message.reply("Only the creator can modify system configuration.", mention_author=False)
                return
            section, key = _tog_m.group(1).split(".", 1)
            enabled = _tog_m.group(2).lower() == "on"
            ans, _ = await self.bridge.patch_config({section: {key: enabled}})
            await message.reply(ans[:1900], mention_author=False)
            return
        _pre_m = re.match(r"^\s*!preset\s+([A-Za-z0-9_-]+)\s*$", clean or "", re.I)
        if _pre_m:
            if not is_authorized_mode_actor(getattr(message.author, "id", 0), self.cfg):
                await message.reply("Only the creator can apply configuration presets.", mention_author=False)
                return
            ans, _ = await self.bridge.apply_preset(_pre_m.group(1).strip())
            await message.reply(ans[:1900], mention_author=False)
            return
        _loc_m = re.match(r"^\s*!local\s+(on|off)\s*$", clean or "", re.I)
        if _loc_m:
            if not is_authorized_mode_actor(getattr(message.author, "id", 0), self.cfg):
                await message.reply("Only the creator can toggle sovereign local mode.", mention_author=False)
                return
            enabled = _loc_m.group(1).lower() == "on"
            ans, _ = await self.bridge.patch_config({"engine": {"sovereign_local": enabled}})
            await message.reply(ans[:1900], mention_author=False)
            return
        if re.match(r"^\s*!edge\s*$", clean or "", re.I):
            if not is_authorized_mode_actor(getattr(message.author, "id", 0), self.cfg):
                await message.reply("Only the creator can inspect edge telemetry.", mention_author=False)
                return
            ans, _ = await self.bridge.get_edge_telemetry()
            await message.reply(ans[:1900], mention_author=False)
            return
        _ag_m = re.match(r"^\s*!agency(?:\s+(tick))?\s*$", clean or "", re.I)
        if _ag_m:
            if not is_authorized_mode_actor(getattr(message.author, "id", 0), self.cfg):
                await message.reply("Only the creator can inspect or trigger the local agency daemon.", mention_author=False)
                return
            if _ag_m.group(1):
                ans, _ = await self.bridge.trigger_agency_tick()
            else:
                ans, _ = await self.bridge.get_agency_status()
            await message.reply(ans[:1900], mention_author=False)
            return
        img_uris: List[str] = []
        is_voice_memo = False
        voice_transcripts: List[str] = []
        video_notes: List[str] = []

        atts = list(message.attachments or [])
        img_atts = [
            a for a in atts
            if (a.content_type or "").lower().startswith("image/")
            or (a.filename or "").lower().endswith((".png", ".jpg", ".jpeg", ".webp"))
        ]
        # Smart resolution scaling: 1024px for 1-2 images, 768px for 3-4 images so Jetson 8192 ctx stays snappy
        img_max_side = 768 if len(img_atts) >= 3 else 1024
        for att in img_atts[:4]:
            try:
                raw_bytes = await att.read()
                uri = await asyncio.to_thread(_encode_image_bytes, raw_bytes, img_max_side)
                if uri:
                    img_uris.append(uri)
            except Exception as exc:
                log.warning("[SenikDiscord] Image attachment read error: %s", exc)

        # Video attachments (.mp4/.mov/.webm/.mkv) -> multi-frame extraction (enforce <= 25 MB cap)
        _MAX_VIDEO_BYTES = 25 * 1024 * 1024
        for att in atts:
            ct = (att.content_type or "").lower()
            fn = (att.filename or "").lower()
            if (ct.startswith("video/") or fn.endswith((".mp4", ".mov", ".webm", ".mkv"))) and len(img_uris) < 4:
                if getattr(att, "size", 0) and int(att.size) > _MAX_VIDEO_BYTES:
                    log.warning("[SenikDiscord] Skipping oversized video %s (%d bytes > 25 MB)", att.filename, int(att.size))
                    video_notes.append(f"[Skipped oversized video `{att.filename}` (>25 MB limit)]")
                    continue
                try:
                    raw_v = await att.read()
                    if len(raw_v) > _MAX_VIDEO_BYTES:
                        log.warning("[SenikDiscord] Skipping oversized video payload %s (%d bytes)", att.filename, len(raw_v))
                        continue
                    from MultiAgenticSenik.morph_harness.senik_video_engine import extract_video_keyframes
                    v_frames = await asyncio.to_thread(extract_video_keyframes, raw_v, att.filename or "clip.mp4", 4 - len(img_uris), 768)
                    if v_frames:
                        img_uris.extend(v_frames)
                        video_notes.append(f"[Attached video `{att.filename}` — {len(v_frames)} chronological keyframes extracted]")
                except Exception as exc:
                    log.warning("[SenikDiscord] Video extract error: %s", exc)

        # Voice Memo / Audio attachments (.ogg/.mp3/.wav/.m4a) -> Lysandra999/Senik-Wake-STT-Small
        for att in atts:
            ct = (att.content_type or "").lower()
            fn = (att.filename or "").lower()
            if ct.startswith("audio/") or fn.endswith((".ogg", ".opus", ".mp3", ".wav", ".m4a")):
                try:
                    raw_a = await att.read()
                    from MultiAgenticSenik.morph_harness.senik_voice_bridge import SenikVoiceBridge
                    if not hasattr(self, "_voice_bridge"):
                        self._voice_bridge = SenikVoiceBridge()
                    tr, stt_be = await asyncio.to_thread(self._voice_bridge.transcribe_audio_bytes, raw_a, att.filename or "voice-message.ogg")
                    if tr:
                        is_voice_memo = True
                        voice_transcripts.append(tr)
                        log.info("[SenikDiscord] Voice Memo STT (%s): %r", stt_be, tr[:120])
                except Exception as exc:
                    log.warning("[SenikDiscord] Voice memo STT error: %s", exc)

        if voice_transcripts:
            vt_joined = " ".join(voice_transcripts)
            clean = f"{clean} {vt_joined}".strip() if clean else vt_joined
        if video_notes:
            vn_joined = " ".join(video_notes)
            clean = f"{vn_joined} {clean}".strip() if clean else f"{vn_joined} Describe what happens across these video frames."

        if not clean and not img_uris:
            return

        cid, cname, _, _ = resolve_speaker(
            self.cfg,
            str(message.author.id),
            message.author.name,
            message.author.display_name,
        )
        ch_id = message.channel.id
        buf = self._channel_buffers.setdefault(ch_id, [])
        buf.append(_BufferedMessage(message=message, speaker_id=cid, speaker_name=cname, clean_text=clean, image_data_uris=img_uris, is_voice_memo=is_voice_memo))

        # Reset 1.5s debounce timer for this channel (coalesce rapid bursts)
        prior = self._channel_timers.get(ch_id)
        if prior and not prior.done():
            prior.cancel()
        self._channel_timers[ch_id] = asyncio.create_task(self._flush_channel_after_debounce(ch_id))

    async def _flush_channel_after_debounce(self, ch_id: int) -> None:
        try:
            await asyncio.sleep(self.cfg.debounce_seconds)
        except asyncio.CancelledError:
            return

        ch_lock = self._channel_locks.setdefault(ch_id, asyncio.Lock())
        async with ch_lock:
            items = self._channel_buffers.pop(ch_id, [])
            self._channel_timers.pop(ch_id, None)
            if not items:
                return
            await self._execute_debounced_turn(ch_id, items)

    async def _execute_debounced_turn(self, ch_id: int, items: List[_BufferedMessage]) -> None:
        last = items[-1]
        is_dm = last.message.guild is None
        scope = "private" if is_dm else "public"

        unique_speakers = {it.speaker_id for it in items}
        if len(items) == 1:
            combined_text = last.clean_text
        elif len(unique_speakers) == 1:
            combined_text = "\n".join(it.clean_text for it in items)
        else:
            # Multi-user burst: preserve explicit per-line speaker attribution
            combined_text = "\n".join(f"[{it.speaker_name} ({it.speaker_id})]: {it.clean_text}" for it in items)

        discord_mode = normalize_mode(self.mode_store.resolve_mode(ch_id))
        log.info(
            "[SenikDiscord] Turn ch=%s scope=%s mode=%s speaker=%s[%s] msgs=%d text=%r",
            ch_id,
            scope,
            discord_mode,
            last.speaker_name,
            last.speaker_id,
            len(items),
            combined_text[:100],
        )

        all_imgs: List[str] = []
        any_voice_memo = False
        for it in items:
            all_imgs.extend(it.image_data_uris)
            if it.is_voice_memo:
                any_voice_memo = True

        # Fetch last 6 live channel messages so Senik has full conversational awareness even across restarts
        recent_history: List[Dict[str, str]] = []
        try:
            hist_msgs = []
            async for hm in last.message.channel.history(limit=6, before=items[0].message):
                hist_msgs.append(hm)
            for hm in reversed(hist_msgs):
                h_txt = (hm.content or "").strip()
                has_img = any(
                    ((a.content_type or "").lower().startswith("image/") or (a.filename or "").lower().endswith((".png", ".jpg", ".jpeg", ".webp")))
                    for a in (hm.attachments or [])
                )
                if has_img:
                    h_txt = f"[Shared a photo] {h_txt}".strip()
                if not h_txt:
                    continue
                if self.user and hm.author.id == self.user.id:
                    recent_history.append({"role": "assistant", "content": h_txt[:260]})
                else:
                    _, h_name, _, _ = resolve_speaker(self.cfg, str(hm.author.id), hm.author.name, hm.author.display_name)
                    recent_history.append({"role": "user", "content": f"{h_name}: {h_txt[:260]}"})
        except Exception as exc:
            log.debug("[SenikDiscord] History fetch skipped: %s", exc)

        async with last.message.channel.typing():
            try:
                use_autonomous = (
                    not all_imgs
                    and discord_mode != MODE_MAXIMUM
                    and not any_voice_memo
                )
                if use_autonomous:
                    bound_sid = self._channel_sessions.get(ch_id) or None
                    author_id_str = str(last.message.author.id)
                    author_display = str(getattr(last.message.author, "display_name", "") or last.speaker_name or "").strip()
                    author_is_creator = bool(self.is_creator_user(last.message.author.id))
                    auto_scope = "private_dm" if is_dm else "group_chat"
                    reply, meta = await self.bridge.run_autonomous_turn(
                        combined_text,
                        speaker_id=author_id_str,
                        speaker_name=author_display,
                        is_creator=author_is_creator,
                        channel_id=str(ch_id),
                        channel_scope=auto_scope,
                        session_id=bound_sid,
                    )
                    if isinstance(meta, dict) and meta.get("runner_unavailable"):
                        log.warning(
                            "[SenikDiscord] Autonomous runner unavailable ch=%s; falling back to chat_turn: %s",
                            ch_id,
                            meta.get("error", "unknown"),
                        )
                        reply, meta = await self.bridge.chat_turn(
                            combined_text,
                            speaker_id=last.speaker_id,
                            speaker_name=last.speaker_name,
                            channel_id=str(ch_id),
                            channel_scope=scope,
                            discord_snowflake=str(last.message.author.id),
                            image_data_uris=None,
                            recent_history=recent_history,
                            mode=discord_mode,
                        )
                else:
                    reply, meta = await self.bridge.chat_turn(
                        combined_text,
                        speaker_id=last.speaker_id,
                        speaker_name=last.speaker_name,
                        channel_id=str(ch_id),
                        channel_scope=scope,
                        discord_snowflake=str(last.message.author.id),
                        image_data_uris=all_imgs[:4] if all_imgs else None,
                        recent_history=recent_history,
                        mode=discord_mode,
                    )
            except Exception as exc:
                log.exception("[SenikDiscord] Harness error: %s", exc)
                await last.message.reply("Hit a quick snag reaching the local harness — try again in a sec.", mention_author=False)
                return

        reply = sanitize_discord_reply(reply)

        log.info(
            "[SenikDiscord] Reply ch=%s mode=%s route=%s node=%s vision=%s voice_memo=%s len=%d",
            ch_id,
            discord_mode,
            meta.get("route") or meta.get("tier") or meta.get("via", "?"),
            meta.get("backend_node") or meta.get("active_backend") or meta.get("node", "?"),
            meta.get("vision_used", False),
            any_voice_memo,
            len(reply or ""),
        )

        # If user sent a Voice Memo, synthesize Senik's spoken reply via Lysandra999/Senik-Voice-82M (:8788)!
        wav_path: Optional[Path] = None
        wav_file: Optional[discord.File] = None
        if any_voice_memo and reply:
            try:
                from MultiAgenticSenik.morph_harness.senik_voice_bridge import SenikVoiceBridge
                if not hasattr(self, "_voice_bridge"):
                    self._voice_bridge = SenikVoiceBridge()
                wav_path = await asyncio.to_thread(self._voice_bridge.synthesize_voice_wav, reply)
                if wav_path and wav_path.is_file():
                    wav_file = discord.File(str(wav_path), filename="senik_reply.wav")
            except Exception as exc:
                log.warning("[SenikDiscord] Voice memo TTS synthesis error: %s", exc)

        t_exec = meta.get("tool_executed")
        if isinstance(t_exec, dict) and t_exec.get("tool") in (
            "inspect_cluster_telemetry",
            "run_python_calc",
            "search_workspace_readonly",
            "manage_memory_and_reminders",
            "fetch_web_readonly",
        ):
            reply = f"{(reply or '').rstrip()}\n-# Grounded via `{t_exec['tool']}`"

        parts = chunk_discord_text(reply or "I'm here — say that again?")
        try:
            for idx, part in enumerate(parts):
                if idx == 0:
                    if wav_file is not None:
                        await last.message.reply(part, file=wav_file, mention_author=False)
                    else:
                        await last.message.reply(part, mention_author=False)
                else:
                    await last.message.channel.send(part)
        finally:
            if wav_path is not None:
                try:
                    wav_path.unlink(missing_ok=True)
                except Exception:
                    pass
