"""Direct bridge connecting senik_discord to the full MultiAgenticSenik Harness."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .config import DiscordBotConfig, MULTI_DIR, ROOT_DIR

# Ensure MultiAgenticSenik is importable without shadowing stdlib inspect.py
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))


def _format_plan(plan: List[Dict[str, Any]]) -> str:
    """Render an execution plan list as compact checkbox lines for Discord."""
    if not plan:
        return ""
    lines: List[str] = []
    for item in plan:
        if isinstance(item, dict):
            status = str(item.get("status") or "pending").strip().lower()
            title = str(
                item.get("title")
                or item.get("step")
                or item.get("name")
                or item.get("task")
                or item.get("description")
                or item.get("id")
                or "Step"
            ).strip()
        else:
            status = "pending"
            title = str(item).strip()
        if not title:
            continue
        if status in ("completed", "complete", "done", "passed", "ok"):
            box = "[x]"
        elif status in ("in_progress", "running", "active", "working"):
            box = "[~]"
        elif status in ("failed", "error", "blocked", "cancelled", "canceled"):
            box = "[!]"
        else:
            box = "[ ]"
        lines.append(f"{box} {title}")
    return "\n".join(lines)


def _format_tree_data(data: Any, max_lines: int = 80) -> str:
    """Format a workspace tree payload (dict, list, or str) into compact bounded lines."""
    if isinstance(data, str):
        lines = [ln for ln in data.splitlines() if ln.strip()]
        if len(lines) > max_lines:
            return "\n".join(lines[:max_lines] + [f"... ({len(lines) - max_lines} more)"])
        return "\n".join(lines)

    out: List[str] = []

    def _walk(node: Any, prefix: str = "") -> None:
        if len(out) >= max_lines:
            return
        if isinstance(node, str):
            out.append(f"{prefix}{node}")
            return
        if isinstance(node, list):
            for child in node:
                _walk(child, prefix)
                if len(out) >= max_lines:
                    return
            return
        if isinstance(node, dict):
            name = str(node.get("name") or node.get("path") or "").strip()
            ntype = str(node.get("type") or "").strip().lower()
            children = node.get("children")
            if name:
                suffix = "/" if (ntype in ("dir", "directory") or isinstance(children, list)) and not name.endswith("/") else ""
                out.append(f"{prefix}{name}{suffix}")
                next_prefix = prefix + "  "
            else:
                next_prefix = prefix
            if isinstance(children, list):
                for child in children:
                    _walk(child, next_prefix)
                    if len(out) >= max_lines:
                        return
            elif not name:
                for k, v in node.items():
                    if len(out) >= max_lines:
                        return
                    if isinstance(v, (dict, list)):
                        out.append(f"{prefix}{k}/")
                        _walk(v, prefix + "  ")
                    else:
                        out.append(f"{prefix}{k}")

    _walk(data)
    return "\n".join(out)


class SenikHarnessBridge:
    """Routes Discord turns, slash commands, memory, voice, and deep tasks through the Senik Harness."""

    def __init__(self, cfg: DiscordBotConfig) -> None:
        self.cfg = cfg
        self._local_chat_engine = None
        self._person_store = None
        self._seeded = False

    def _get_person_store(self):
        if self._person_store is None:
            from MultiAgenticSenik.morph_harness.discord_memory import DiscordPersonMemoryStore
            self._person_store = DiscordPersonMemoryStore()
            self._seed_family_once()
        return self._person_store

    def _seed_family_once(self) -> None:
        if self._seeded or self._person_store is None:
            return
        self._seeded = True
        try:
            self._person_store.seed_from_family_registry()
        except Exception:
            pass

    def _get_local_chat_engine(self):
        if self._local_chat_engine is None:
            from MultiAgenticSenik.morph_harness.senik_general_chat import SenikGeneralChatEngine
            self._local_chat_engine = SenikGeneralChatEngine(person_store=self._get_person_store())
        return self._local_chat_engine

    def _http_json(
        self,
        method: str,
        path: str,
        payload: Optional[Dict[str, Any]] = None,
        headers: Optional[Dict[str, str]] = None,
        timeout: float = 35.0,
        sign_proof: bool = False,
    ) -> Dict[str, Any]:
        url = f"{self.cfg.gateway_url}{path}"
        hdrs = {"Content-Type": "application/json"}
        if headers:
            hdrs.update(headers)
        data = json.dumps(payload).encode("utf-8") if payload is not None else b""
        if sign_proof:
            url_path = path.split("?", 1)[0]
            proof = self._local_knox_proof(method=method, path=url_path, body_bytes=data)
            if proof:
                hdrs["X-Senik-Device-Proof"] = proof
        req = urllib.request.Request(url, data=(data if payload is not None else None), headers=hdrs, method=method)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))

    def _local_knox_proof(self, *, method: str = "", path: str = "", body_bytes: bytes = b"") -> str:
        try:
            from MultiAgenticSenik.core.creator_device_lock import CreatorDeviceVault
            return CreatorDeviceVault().sign_device_proof(
                "knox_laptop",
                method=method,
                path=path,
                body_bytes=body_bytes,
            )
        except Exception:
            return ""

    async def chat_turn(
        self,
        text: str,
        *,
        speaker_id: str,
        speaker_name: str,
        channel_id: str,
        channel_scope: str,
        discord_snowflake: str = "",
        max_tokens: int = 384,
        temperature: float = 0.45,
        image_data_uris: Optional[List[str]] = None,
        recent_history: Optional[List[Dict[str, str]]] = None,
        mode: str = "normal",
    ) -> Tuple[str, Dict[str, Any]]:
        """Send a clean, raw user turn (text or multimodal images) + recent channel history through Unified Gateway :18080."""
        imgs = [u for u in (image_data_uris or []) if u]
        mode_norm = "maximum" if str(mode or "").strip().lower() == "maximum" else "normal"

        def _sync_call() -> Tuple[str, Dict[str, Any]]:
            self._get_person_store()  # ensure family seeded off event loop
            if imgs:
                n_i = min(4, len(imgs))
                default_txt = (
                    f"{speaker_name} just shared {n_i} images/frames with you. Look across all of them and react naturally."
                    if n_i > 1
                    else f"{speaker_name} just shared a photo with you. React naturally to what you see in it."
                )
                user_content: Any = [{"type": "text", "text": text or default_txt}] + [
                    {"type": "image_url", "image_url": {"url": u}} for u in imgs[:4]
                ]
            else:
                user_content = text
            req_messages: List[Dict[str, Any]] = []
            # Fail-open nervous-system continuity + deterministic identity header injection
            try:
                from MultiAgenticSenik.morph_harness.identity_graph import IdentityGraph
                from MultiAgenticSenik.morph_harness.inner_state import InnerStateBus
                ig = getattr(self, "_identity_graph", None) or IdentityGraph()
                self._identity_graph = ig
                bus = getattr(self, "_inner_state_bus", None) or InnerStateBus()
                self._inner_state_bus = bus
                id_hdr = ig.render_identity_header(speaker_id, channel_scope)
                cont_note = bus.render_continuity_note()
                bus.update(
                    active_surface="discord",
                    current_task=(text or "image_turn")[:100],
                    cognitive_load=(0.75 if mode_norm == "maximum" else 0.45),
                )
                req_messages.append({"role": "system", "content": f"{id_hdr}\n{cont_note}"})
            except Exception:
                pass
            for h in (recent_history or [])[-6:]:
                if h.get("role") in ("user", "assistant") and h.get("content"):
                    req_messages.append({"role": h["role"], "content": str(h["content"])[:280]})
            req_messages.append({"role": "user", "content": user_content})

            # Primary: Unified Gateway :18080 so /dashboard tracks every Discord turn live
            try:
                chat_payload: Dict[str, Any] = {
                    "model": "senik-core-4b",
                    "messages": req_messages,
                    "max_tokens": max(320, max_tokens) if imgs else max_tokens,
                    "temperature": temperature,
                }
                if mode_norm == "maximum":
                    chat_payload["mode"] = "maximum"
                    chat_payload["timeout_s"] = 30.0
                body = self._http_json(
                    "POST",
                    "/v1/chat/completions",
                    payload=chat_payload,
                    headers={
                        "X-Senik-Source": "discord",
                        "X-Senik-User-Id": speaker_id,
                        "X-Senik-User-Name": speaker_name,
                        "X-Senik-Channel-Id": channel_id,
                        "X-Senik-Channel-Scope": channel_scope,
                        "X-Senik-Discord-Snowflake": str(discord_snowflake or ""),
                    },
                    timeout=(70.0 if mode_norm == "maximum" else (65.0 if imgs else 35.0)),
                    sign_proof=True,
                )
                ans = (body["choices"][0]["message"].get("content") or "").strip()
                meta = dict(body.get("senik_meta") or {"via": "gateway_18080"})
                meta.setdefault("discord_mode", mode_norm)
                if ans:
                    return ans, meta
            except Exception as exc:
                gw_err = str(exc)
            else:
                gw_err = "empty_reply"

            # Fallback: preserve vision if images were attached!
            if imgs:
                try:
                    from MultiAgenticSenik.morph_harness.senik_role_router import SenikRoleRouter
                    vis = SenikRoleRouter().analyze_image(
                        prompt=text,
                        image_data_uris=imgs,
                        speaker_name=speaker_name,
                        channel_scope=channel_scope,
                        max_tokens=max(320, max_tokens),
                    )
                    if vis.answer:
                        return vis.answer, {
                            "via": "in_process_vision_fallback",
                            "gateway_err": gw_err,
                            "node": vis.node_used,
                            "model": vis.model_used,
                        }
                except Exception as vexc:
                    gw_err = f"{gw_err} | vision_fallback={vexc}"

            # Text fallback: direct in-process SenikGeneralChatEngine
            eng = self._get_local_chat_engine()
            res = eng.run_chat_turn(
                text,
                source="discord",
                speaker_id=speaker_id,
                speaker_name=speaker_name,
                channel_id=channel_id,
                channel_scope=channel_scope,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            return res.answer, {
                "via": "in_process_fallback",
                "gateway_err": gw_err,
                "node": res.backend_node,
                "model": res.model_used,
                "gate": res.memory_gate,
                "discord_mode": mode_norm,
            }

        return await asyncio.to_thread(_sync_call)

    async def deep_turn(self, prompt: str, *, speaker_name: str) -> Tuple[str, Dict[str, Any]]:
        """Force deep reasoning / coding / architecture via KNOX Architect / Jetson Core."""
        def _sync_deep() -> Tuple[str, Dict[str, Any]]:
            try:
                body = self._http_json(
                    "POST",
                    "/v1/chat/completions",
                    payload={
                        "model": "senik-architect-3b-v2",
                        "messages": [{"role": "user", "content": prompt}],
                        "max_tokens": 2048,
                        "temperature": 0.1,
                    },
                    headers={
                        "X-Senik-Source": "ide",
                        "X-Senik-User-Name": speaker_name,
                    },
                    timeout=90.0,
                    sign_proof=True,
                )
                ans = (body["choices"][0]["message"].get("content") or "").strip()
                if ans:
                    return ans, body.get("senik_meta") or {"via": "gateway_architect"}
            except Exception:
                pass
            eng = self._get_local_chat_engine()
            res = eng.run_chat_turn(
                prompt,
                source="discord",
                speaker_id="u_nik",
                speaker_name=speaker_name,
                channel_scope="private",
                max_tokens=2048,
                temperature=0.1,
            )
            return res.answer, {"via": "in_process_deep_fallback", "node": res.backend_node}

        return await asyncio.to_thread(_sync_deep)

    async def get_cluster_status(self) -> Dict[str, Any]:
        """Fetch live 3-node cluster status from Gateway :18080/status."""
        def _sync_st() -> Dict[str, Any]:
            try:
                return self._http_json("GET", "/status", timeout=6.0)
            except Exception as exc:
                return {"status": "degraded", "error": str(exc)}
        return await asyncio.to_thread(_sync_st)

    async def get_mode_health(self) -> Dict[str, Any]:
        """Probe gateway :18080 and maximum accelerator :18099 health without exposing secrets or model IDs."""
        def _sync_health() -> Dict[str, Any]:
            max_base = (
                os.environ.get("SENIK_MAXIMUM_ENDPOINT")
                or os.environ.get("SENIK_TIER3_URL")
                or "http://127.0.0.1:18099"
            ).rstrip("/")
            result: Dict[str, Any] = {"gateway_18080": False, "maximum_node_18099": False}
            for key, url in (
                ("gateway_18080", f"{self.cfg.gateway_url}/health"),
                ("maximum_node_18099", f"{max_base}/health"),
            ):
                try:
                    with urllib.request.urlopen(url, timeout=2.5) as resp:
                        result[key] = 200 <= int(getattr(resp, "status", 200)) < 300
                except Exception:
                    result[key] = False
            result["ok"] = bool(result["gateway_18080"])
            return result
        return await asyncio.to_thread(_sync_health)

    async def get_memory_summary(self, target_id_or_name: str, *, requester_id: str, scope: str) -> str:
        """Return privacy-safe stored facts for a person (never leaks private facts in public channels)."""
        def _sync_mem() -> str:
            store = self._get_person_store()
            rec = store.get_person(target_id_or_name) or store.find_by_name_or_alias(target_id_or_name)
            if rec is None:
                return f"No stored memory profile found for `{target_id_or_name}`."
            # Enforce hard privacy rule: private facts ONLY visible to that same user in a private DM
            eff_scope = "private" if (scope == "private" and rec.user_id == requester_id) else "public"
            facts = store.get_scoped_facts(rec.user_id, channel_scope=eff_scope, requester_id=requester_id)
            if not facts:
                return f"**{rec.display_name}** ({rec.relationship}) — no active `{eff_scope}` facts stored yet."
            lines = [f"**{rec.display_name}** ({rec.relationship}) — `{eff_scope}` memories:"]
            for k, v in list(facts.items())[:12]:
                lines.append(f"- `{k}`: {v[:240]}")
            return "\n".join(lines)
        return await asyncio.to_thread(_sync_mem)

    async def remember_fact(self, user_id: str, display_name: str, role: str, fact_text: str, scope: str) -> str:
        """Explicitly store a verbatim fact in DiscordPersonMemoryStore with bi-temporal supersession."""
        def _sync_rem() -> str:
            store = self._get_person_store()
            parsed = store.parse_temporal_fact_update(fact_text)
            key = parsed[0] if parsed else f"note_{abs(hash(fact_text.lower().strip())) % 100000}"
            val = parsed[1] if parsed else fact_text.strip()
            store.upsert_person(
                user_id=user_id,
                display_name=display_name,
                relationship=role,
                verbatim_facts={key: val},
                scope=scope,
            )
            return f"Saved (`{scope}`, `{key}`) for **{display_name}**: `{val[:200]}`"
        return await asyncio.to_thread(_sync_rem)

    async def recall_facts(self, user_id: str, query: str, *, scope: str = "public", requester_id: Optional[str] = None) -> str:
        """Recall matching scoped facts from DiscordPersonMemoryStore."""
        def _sync_rec() -> str:
            store = self._get_person_store()
            hits = store.recall_scoped_facts(
                user_id,
                query,
                channel_scope=scope,
                requester_id=requester_id or user_id,
            )
            if not hits:
                return f"No `{scope}` memories matched `{query}`."
            lines = [f"- **{k}**: {v}" for k, v in hits[:8]]
            return f"**Recalled (`{scope}`)**\n" + "\n".join(lines)
        return await asyncio.to_thread(_sync_rec)

    async def forget_fact(self, user_id: str, query: str) -> str:
        """Delete matching facts for a user."""
        def _sync_fg() -> str:
            store = self._get_person_store()
            res = store.forget_fact(user_id, query)
            if res and res.get("deleted_count", 0) > 0:
                return f"Removed matching memory (`{query}`) cleanly."
            return f"No matching active memory found for `{query}`."
        return await asyncio.to_thread(_sync_fg)

    async def synthesize_voice_wav(self, text: str) -> Optional[Path]:
        """Generate a Kokoro am_fenrir WAV file via SenikVoiceBridge (/synthesize) with unique temp file."""
        def _sync_tts() -> Optional[Path]:
            from MultiAgenticSenik.morph_harness.senik_voice_bridge import SenikVoiceBridge
            return SenikVoiceBridge().synthesize_voice_wav(text)
        return await asyncio.to_thread(_sync_tts)

    async def list_training_proposals(self) -> str:
        """Fetch staged training proposals from Gateway :18080."""
        def _sync_lp() -> str:
            try:
                data = self._http_json("GET", "/api/proposals?status=pending_review", timeout=6.0)
                props = data.get("proposals") or []
                if not props:
                    return "No pending training proposals right now."
                return "\n\n".join(p.get("showcase") or p.get("proposal_id", "") for p in props[:3])
            except Exception as exc:
                return f"Could not fetch proposals: {exc}"
        return await asyncio.to_thread(_sync_lp)

    async def act_on_proposal(self, proposal_id: str, action: str, *, discord_snowflake: str, text_arg: str = "") -> str:
        """Creator-Locked approve / deny / revise action on a staged training proposal."""
        def _sync_act() -> str:
            key = "instruction" if action == "revise" else ("reason" if action == "deny" else "note")
            try:
                res = self._http_json(
                    "POST",
                    f"/api/proposals/{proposal_id}/{action}",
                    payload={key: text_arg},
                    headers={
                        "X-Senik-Source": "discord",
                        "X-Senik-Discord-Snowflake": str(discord_snowflake),
                    },
                    timeout=10.0,
                    sign_proof=True,
                )
                return res.get("showcase") or f"Proposal `{proposal_id}` -> `{res.get('status')}`."
            except Exception as exc:
                return f"Action `{action}` denied/failed: {exc}"
        return await asyncio.to_thread(_sync_act)

    async def fetch_pulse_brief(self) -> str:
        """Fetch proactive intents & Pulse status from Gateway :18080."""
        def _sync_pb() -> str:
            try:
                st = self._http_json("GET", "/api/pulse/status", timeout=5.0)
                data = self._http_json("GET", "/api/pulse/intents?limit=5", timeout=5.0)
                items = data.get("intents") or []
                hdr = f"**Senik Pulse Brief** (`mode={st.get('active_mode')}`, `quiet={st.get('quiet_hours')}`, `pending_approvals={st.get('pending_approvals')}`)"
                if not items:
                    return f"{hdr}\nNo proactive intents drafted right now."
                lines = [f"- `{i['intent_id']}` [{i['route_tier']}/{i['status']}] **{i['title']}**: {i['body'][:140]}" for i in items]
                return hdr + "\n" + "\n".join(lines)
            except Exception as exc:
                return f"Could not fetch Pulse brief: {exc}"
        return await asyncio.to_thread(_sync_pb)

    async def fetch_pulse_approvals(self) -> str:
        """Fetch pending mutating/untrusted ToolIntent approvals from Gateway :18080."""
        def _sync_pa() -> str:
            try:
                data = self._http_json("GET", "/api/pulse/approvals?status=pending&limit=8", timeout=5.0)
                items = data.get("approvals") or []
                if not items:
                    return "No pending Pulse approvals right now."
                lines = [f"- `{a['approval_id']}` `{a['tool_name']}` (`{a['intent_type']}`, `{a['taint']}`)" for a in items]
                return "**Pending Pulse Approvals**\n" + "\n".join(lines)
            except Exception as exc:
                return f"Could not fetch approvals: {exc}"
        return await asyncio.to_thread(_sync_pa)

    async def act_on_pulse_item(self, item_id: str, action: str, *, discord_snowflake: str) -> str:
        """Creator-Locked approve/dismiss on a Pulse approval or proactive intent."""
        def _sync_pa_act() -> str:
            try:
                res = self._http_json(
                    "POST",
                    f"/api/pulse/{item_id}/{action}",
                    payload={},
                    headers={
                        "X-Senik-Source": "discord",
                        "X-Senik-Discord-Snowflake": str(discord_snowflake),
                    },
                    timeout=8.0,
                    sign_proof=True,
                )
                return f"Pulse `{item_id}` -> `{res.get('status')}`."
            except Exception as exc:
                return f"Pulse `{action}` denied/failed: {exc}"
        return await asyncio.to_thread(_sync_pa_act)

    async def run_knox_guard(self) -> str:
        """Creator-only hardware & security telemetry via native knox-guard.exe --json."""
        def _sync_knox() -> str:
            try:
                proc = subprocess.run(
                    ["knox-guard.exe", "--json"],
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                out = (proc.stdout or proc.stderr or "").strip()
                return out[:1800] if out else "knox-guard returned no output."
            except Exception as exc:
                return f"knox-guard unavailable: {exc}"
        return await asyncio.to_thread(_sync_knox)

    async def create_session(
        self,
        workspace_root: str,
        *,
        title: Optional[str] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        """Create a cross-surface autonomous session via Gateway POST /sessions."""
        ws = str(workspace_root or "").strip()
        if not ws:
            return "Missing workspace path.", {"ok": False, "error": "missing_workspace_root"}
        eff_title = str(title or "").strip() or Path(ws).name or "session"

        def _sync_create() -> Tuple[str, Dict[str, Any]]:
            try:
                res = self._http_json(
                    "POST",
                    "/sessions",
                    payload={"workspace_root": ws, "title": eff_title, "surface": "discord"},
                    timeout=10.0,
                )
                sid = str(res.get("session_id") or "").strip()
                if not sid or res.get("ok") is False:
                    return f"Could not create session: {res.get('error') or 'missing session_id'}", res
                return (
                    f"Created session `{sid}` (`{res.get('title') or eff_title}`) for `{res.get('workspace_root') or ws}`.",
                    res,
                )
            except Exception as exc:
                return f"Could not create session: {exc}", {"ok": False, "error": str(exc)}

        return await asyncio.to_thread(_sync_create)

    async def list_sessions(self) -> Tuple[str, Dict[str, Any]]:
        """List cross-surface autonomous sessions via Gateway GET /sessions."""
        def _sync_list() -> Tuple[str, Dict[str, Any]]:
            try:
                res = self._http_json("GET", "/sessions", timeout=10.0)
                sessions = list(res.get("sessions") or [])
                if not sessions:
                    return "No sessions found.", res
                lines = ["**Autonomous Sessions**"]
                for s in sessions[:20]:
                    sid = str(s.get("session_id") or "?")
                    ttl = str(s.get("title") or sid)
                    ws = str(s.get("workspace_root") or "")
                    tc = s.get("turn_count")
                    extra = f" — {tc} turn(s)" if tc is not None else ""
                    ws_part = f" (`{ws}`)" if ws else ""
                    lines.append(f"- `{sid}` **{ttl}**{ws_part}{extra}")
                return "\n".join(lines)[:1900], res
            except Exception as exc:
                return f"Could not list sessions: {exc}", {"ok": False, "error": str(exc)}

        return await asyncio.to_thread(_sync_list)

    async def revert_session_turn(
        self,
        session_id: str,
        *,
        run_id: Optional[str] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        """Revert the latest (or specified) turn of a session via Gateway POST /sessions/{id}/revert."""
        import urllib.parse

        sid = str(session_id or "").strip()
        if not sid:
            return "Missing session ID to revert.", {"ok": False, "error": "missing_session_id"}
        enc_sid = urllib.parse.quote(sid, safe="")
        payload: Dict[str, Any] = {}
        if run_id:
            payload["run_id"] = str(run_id).strip()

        def _sync_revert() -> Tuple[str, Dict[str, Any]]:
            try:
                res = self._http_json("POST", f"/sessions/{enc_sid}/revert", payload=payload, timeout=15.0)
                if res.get("ok") is False:
                    return f"Revert failed for `{sid}`: {res.get('error') or 'unknown error'}", res
                rev_id = str(res.get("reverted_run_id") or "latest")
                files = list(res.get("files_restored") or [])
                if files:
                    file_list = ", ".join(f"`{f}`" for f in files)
                    return f"Reverted `{rev_id}` in session `{sid}`. Restored: {file_list}", res
                return f"Reverted `{rev_id}` in session `{sid}` (no files modified).", res
            except Exception as exc:
                return f"Could not revert session `{sid}`: {exc}", {"ok": False, "error": str(exc), "session_id": sid}

        return await asyncio.to_thread(_sync_revert)

    async def run_autonomous_turn(
        self,
        prompt: str,
        *,
        speaker_id: str,
        speaker_name: Optional[str] = None,
        is_creator: Optional[bool] = None,
        channel_id: Optional[str] = None,
        channel_scope: str = "group_chat",
        workspace_root: Optional[str] = None,
        max_steps: int = 8,
        run_id: Optional[str] = None,
        session_id: Optional[str] = None,
        on_progress: Optional[Any] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        """Submit via POST /sessions/{id}/run (when session_id given) or POST /run/async and poll GET /run/{id}/status."""
        import urllib.parse
        import uuid

        rid = str(run_id or f"run_{uuid.uuid4().hex[:10]}").strip()
        sid = str(session_id or "").strip() or None
        submit_path = f"/sessions/{urllib.parse.quote(sid, safe='')}/run" if sid else "/run/async"
        poll_interval_s = 0.5
        max_wall_s = 600.0
        terminal_states = frozenset({"completed", "failed", "cancelled", "needs_approval", "error"})

        def _emit(evt: Dict[str, Any]) -> None:
            if on_progress is None:
                return
            try:
                on_progress(evt)
            except Exception:
                pass

        def _sync_run() -> Tuple[str, Dict[str, Any]]:
            nonlocal rid
            payload: Dict[str, Any] = {
                "prompt": str(prompt or "").strip(),
                "surface": "discord",
                "speaker_id": str(speaker_id or "").strip() or None,
                "channel_scope": str(channel_scope or "group_chat").strip(),
                "max_steps": int(max_steps),
                "run_id": rid,
            }
            if speaker_name:
                payload["speaker_name"] = str(speaker_name).strip()
            if is_creator is not None:
                payload["is_creator"] = bool(is_creator)
            if channel_id:
                payload["channel_id"] = str(channel_id).strip()
            if workspace_root:
                payload["workspace_root"] = str(workspace_root)

            try:
                submitted = self._http_json("POST", submit_path, payload=payload, timeout=15.0)
            except Exception as exc:
                return (
                    f"Autonomous runner unavailable: {exc}",
                    {"ok": False, "error": str(exc), "run_id": rid, "runner_unavailable": True},
                )

            rid = str(submitted.get("run_id") or rid).strip()
            seen = 0
            last_meta_sig: Optional[Tuple[Any, ...]] = None
            last_status = str(submitted.get("status") or "queued").strip().lower()
            consec_errors = 0
            snap: Dict[str, Any] = {}
            last_plan: List[Dict[str, Any]] = []
            deadline = time.monotonic() + max_wall_s

            while True:
                if time.monotonic() >= deadline:
                    return (
                        f"Run `{rid}` timed out after {int(max_wall_s)}s waiting for completion.",
                        {"ok": False, "error": "poll_timeout", "run_id": rid, "status": last_status},
                    )
                try:
                    snap = self._http_json("GET", f"/run/{rid}/status", timeout=10.0)
                    consec_errors = 0
                except Exception as exc:
                    consec_errors += 1
                    if consec_errors >= 5:
                        return (
                            f"Autonomous runner unavailable while polling `{rid}`: {exc}",
                            {"ok": False, "error": str(exc), "run_id": rid, "status": last_status},
                        )
                    remaining = deadline - time.monotonic()
                    if remaining > 0:
                        time.sleep(min(poll_interval_s, remaining))
                    continue

                status = str(snap.get("status") or "").strip().lower()
                last_status = status
                active_backend = str(snap.get("active_backend") or "")
                queued_position = int(snap.get("queued_position") or 0)
                steps = list(snap.get("steps") or [])
                raw_plan = snap.get("plan")
                plan: List[Dict[str, Any]] = list(raw_plan) if isinstance(raw_plan, list) else []
                if plan:
                    last_plan = plan
                plan_sig = tuple(
                    (
                        str(p.get("id") or ""),
                        str(p.get("status") or ""),
                        str(p.get("title") or p.get("step") or p.get("name") or ""),
                    )
                    if isinstance(p, dict)
                    else ("", "", str(p))
                    for p in plan
                )
                meta: Dict[str, Any] = {
                    "run_id": rid,
                    "status": status,
                    "active_backend": active_backend,
                    "queued_position": queued_position,
                    "steps_count": len(steps),
                    "plan": plan,
                }

                if on_progress is not None:
                    new_steps = steps[seen:]
                    meta_sig = (status, queued_position, active_backend, plan_sig)
                    if new_steps:
                        for s in new_steps:
                            evt = dict(s) if isinstance(s, dict) else {"detail": str(s)}
                            evt.update(meta)
                            _emit(evt)
                        seen = len(steps)
                        last_meta_sig = meta_sig
                    elif meta_sig != last_meta_sig:
                        _emit(dict(meta))
                        last_meta_sig = meta_sig

                if status in terminal_states:
                    break

                remaining = deadline - time.monotonic()
                if remaining > 0:
                    time.sleep(min(poll_interval_s, remaining))

            res: Dict[str, Any] = dict(snap.get("result") or {})
            res.setdefault("run_id", rid)
            if sid or submitted.get("session_id"):
                res.setdefault("session_id", str(submitted.get("session_id") or sid))
            res.setdefault("status", last_status)
            tx_state = str(res.get("tx_state") or snap.get("tx_state") or "NONE")
            res.setdefault("tx_state", tx_state)
            escalated_to = str(res.get("escalated_to") or snap.get("escalated_to") or "").strip()
            if escalated_to:
                res.setdefault("escalated_to", escalated_to)
            final_plan = list(res.get("plan") or last_plan or [])
            if final_plan:
                res.setdefault("plan", final_plan)
            if snap.get("needs_approval") and not res.get("needs_approval"):
                res["needs_approval"] = True
            if snap.get("approval_id") and not res.get("approval_id"):
                res["approval_id"] = snap.get("approval_id")

            if last_status == "cancelled":
                res.setdefault("ok", False)
                res.setdefault("error", "user_cancelled")
                return f"Run `{rid}` cancelled (tx={tx_state}).", res

            if res.get("needs_approval") or last_status == "needs_approval":
                aid = res.get("approval_id") or snap.get("approval_id") or "unknown"
                msg = (
                    f"Approval required before running that action: {res.get('answer') or snap.get('answer') or 'Approval required.'}\n"
                    f"Approval ID: `{aid}` — reply `!approve {aid}` or `!deny {aid}`."
                )
                return msg, res

            ans = str(res.get("answer") or "").strip() or "(no answer)"
            if final_plan:
                plan_txt = _format_plan(final_plan)
                if plan_txt:
                    ans += f"\n\n**Plan:**\n{plan_txt}"
            if escalated_to:
                ans += f"\n\n**Escalated:** `{escalated_to}`"
            files = res.get("files_modified") or []
            if files:
                file_list = ", ".join(f"`{f}`" for f in files)
                ans += f"\n\n**Modified:** {file_list} (`tx={tx_state}`)"
            diff_preview = str(res.get("diff_preview") or "").strip()
            if diff_preview:
                if len(diff_preview) > 900:
                    diff_preview = diff_preview[:885].rstrip() + "\n... [truncated]"
                ans += f"\n```diff\n{diff_preview}\n```"
            return ans, res

        return await asyncio.to_thread(_sync_run)

    async def cancel_autonomous_run(self, run_id: str) -> Tuple[str, Dict[str, Any]]:
        """Cancel a queued or running autonomous run via Gateway POST /run/{run_id}/cancel."""
        rid = str(run_id or "").strip()
        if not rid:
            return "Missing run ID to cancel.", {"ok": False, "error": "missing_run_id"}

        def _sync_cancel() -> Tuple[str, Dict[str, Any]]:
            try:
                res = self._http_json("POST", f"/run/{rid}/cancel", payload={}, timeout=10.0)
                st = str(res.get("status") or "cancelled")
                return f"Cancel requested for `{rid}` (`status={st}`).", res
            except Exception as exc:
                return f"Could not cancel `{rid}`: {exc}", {"ok": False, "error": str(exc), "run_id": rid}

        return await asyncio.to_thread(_sync_cancel)

    async def resolve_autonomous_approval(
        self,
        approval_id: str,
        decision: str,
    ) -> Tuple[str, Dict[str, Any]]:
        """Approve or deny a pending autonomous action from Discord."""
        def _sync_res() -> Tuple[str, Dict[str, Any]]:
            try:
                res = self._http_json(
                    "POST",
                    "/run/approve",
                    payload={"approval_id": str(approval_id).strip(), "decision": str(decision).strip().lower()},
                    timeout=60.0,
                )
                return str(res.get("answer") or f"Decision '{decision}' processed."), res
            except Exception as exc:
                return f"Approval action failed: {exc}", {"ok": False, "error": str(exc)}

        return await asyncio.to_thread(_sync_res)

    async def get_watchdog_status(self) -> Tuple[str, Dict[str, Any]]:
        """Fetch parallel cluster health and distillation queue counts from GET /watchdog/status."""
        def _sync_wd() -> Tuple[str, Dict[str, Any]]:
            try:
                res = self._http_json("GET", "/watchdog/status", timeout=8.0)
                if not isinstance(res, dict):
                    return "Watchdog returned an unexpected response.", {"ok": False, "error": "bad_payload"}
                degraded = list(res.get("degraded_nodes") or [])
                deg_str = ", ".join(f"`{n}`" for n in degraded) if degraded else "none"
                ready = int(res.get("distillation_queue_ready") or 0)
                pending = int(res.get("distillation_queue_pending") or 0)
                lines = [
                    "**Cluster Watchdog**",
                    f"- Gateway `:18080`: `{'ok' if res.get('gateway_18080') else 'down'}`",
                    f"- KNOX `:18091`: `{'ok' if res.get('knox_18091') else 'down'}`",
                    f"- Jetson `:8082`: `{'ok' if res.get('jetson_8082') else 'down'}`",
                    f"- Degraded: {deg_str}",
                    f"- DPO Queue: `{ready}` ready / `{pending}` pending",
                ]
                return "\n".join(lines)[:1900], res
            except Exception as exc:
                return f"Could not fetch watchdog status: {exc}", {"ok": False, "error": str(exc)}

        return await asyncio.to_thread(_sync_wd)

    async def get_workspace_tree(self, workspace: str, depth: int = 2) -> Tuple[str, Dict[str, Any]]:
        """Fetch a bounded directory tree for a workspace from GET /ui/api/tree."""
        import urllib.parse

        ws = str(workspace or "").strip()
        if not ws:
            return "Missing workspace path.", {"ok": False, "error": "missing_workspace"}
        d = max(1, min(6, int(depth)))
        enc_ws = urllib.parse.quote(ws, safe="")

        def _sync_tree() -> Tuple[str, Dict[str, Any]]:
            try:
                res = self._http_json("GET", f"/ui/api/tree?workspace={enc_ws}&depth={d}", timeout=10.0)
                if not isinstance(res, dict) or res.get("ok") is False:
                    err = (res.get("error") if isinstance(res, dict) else "bad_payload") or "unknown error"
                    return f"Could not read tree for `{ws}`: {err}", (res if isinstance(res, dict) else {"ok": False, "error": str(err)})
                raw_tree = res.get("tree")
                if raw_tree is None:
                    raw_tree = res.get("entries") or res.get("items") or res.get("nodes") or []
                rendered = _format_tree_data(raw_tree).strip() or "(empty)"
                header = f"**Workspace Tree:** `{ws}` (depth={d})\n```\n"
                budget = max(100, 1890 - len(header) - 4)
                if len(rendered) > budget:
                    rendered = rendered[: budget - 16].rstrip() + "\n... [truncated]"
                return f"{header}{rendered}\n```", res
            except Exception as exc:
                return f"Could not read tree for `{ws}`: {exc}", {"ok": False, "error": str(exc)}

        return await asyncio.to_thread(_sync_tree)

    async def get_config(self) -> Tuple[str, Dict[str, Any]]:
        """Fetch live system configuration from Gateway GET /config."""
        def _sync_get() -> Tuple[str, Dict[str, Any]]:
            try:
                res = self._http_json("GET", "/config", timeout=8.0)
                if not isinstance(res, dict):
                    return "Config endpoint returned an unexpected response.", {"ok": False, "error": "bad_payload"}
                cfg = res.get("config") if isinstance(res.get("config"), dict) else res
                ver = res.get("version") if "version" in res else cfg.get("version")
                preset = res.get("preset") or cfg.get("active_preset") or ""
                hdr = "**System Config**"
                meta: List[str] = []
                if ver is not None:
                    meta.append(f"v{ver}")
                if preset:
                    meta.append(f"preset=`{preset}`")
                if meta:
                    hdr += f" ({', '.join(meta)})"
                lines = [hdr]
                for sec, val in cfg.items():
                    if sec in ("ok", "version", "active_preset", "preset"):
                        continue
                    if isinstance(val, dict):
                        items = ", ".join(f"`{k}={v}`" for k, v in val.items())
                        lines.append(f"- **{sec}**: {items}")
                    else:
                        lines.append(f"- **{sec}**: `{val}`")
                return "\n".join(lines)[:1900], res
            except Exception as exc:
                return f"Could not fetch config: {exc}", {"ok": False, "error": str(exc)}

        return await asyncio.to_thread(_sync_get)

    async def patch_config(self, patch: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
        """Apply a partial system configuration patch via Gateway PATCH /config."""
        if not isinstance(patch, dict) or not patch:
            return "Config patch must be a non-empty object.", {"ok": False, "error": "empty_patch"}

        def _sync_patch() -> Tuple[str, Dict[str, Any]]:
            try:
                res = self._http_json("PATCH", "/config", payload=patch, timeout=10.0)
                if not isinstance(res, dict) or res.get("ok") is False:
                    err = (res.get("error") if isinstance(res, dict) else "bad_payload") or "unknown error"
                    return f"Config patch failed: {err}", (res if isinstance(res, dict) else {"ok": False, "error": str(err)})
                ver = res.get("version")
                ver_txt = f" (v{ver})" if ver is not None else ""
                summary = json.dumps(patch, separators=(",", ":"))
                if len(summary) > 1200:
                    summary = summary[:1185] + "..."
                return f"Updated config{ver_txt}: `{summary}`", res
            except Exception as exc:
                return f"Could not patch config: {exc}", {"ok": False, "error": str(exc)}

        return await asyncio.to_thread(_sync_patch)

    async def apply_preset(self, preset: str) -> Tuple[str, Dict[str, Any]]:
        """Apply a named system configuration preset via Gateway POST /config/preset."""
        name = str(preset or "").strip()
        if not name:
            return "Missing preset name.", {"ok": False, "error": "missing_preset"}

        def _sync_preset() -> Tuple[str, Dict[str, Any]]:
            try:
                res = self._http_json("POST", "/config/preset", payload={"preset": name}, timeout=10.0)
                if not isinstance(res, dict) or res.get("ok") is False:
                    err = (res.get("error") if isinstance(res, dict) else "bad_payload") or "unknown error"
                    return f"Could not apply preset `{name}`: {err}", (res if isinstance(res, dict) else {"ok": False, "error": str(err)})
                ver = res.get("version")
                ver_txt = f" (v{ver})" if ver is not None else ""
                return f"Applied preset `{res.get('preset') or name}`{ver_txt}.", res
            except Exception as exc:
                return f"Could not apply preset `{name}`: {exc}", {"ok": False, "error": str(exc)}

        return await asyncio.to_thread(_sync_preset)

    async def get_edge_telemetry(self) -> Tuple[str, Dict[str, Any]]:
        """Fetch edge hardware and optimization telemetry from Gateway GET /edge/telemetry."""
        def _sync_edge() -> Tuple[str, Dict[str, Any]]:
            try:
                res = self._http_json("GET", "/edge/telemetry", timeout=8.0)
                if not isinstance(res, dict):
                    return "Edge telemetry returned an unexpected response.", {"ok": False, "error": "bad_payload"}
                lines = ["**Edge Telemetry**"]
                for k, v in res.items():
                    if k == "ok":
                        continue
                    if isinstance(v, dict):
                        compact = ", ".join(f"`{sk}={sv}`" for sk, sv in list(v.items())[:8])
                        lines.append(f"- **{k}**: {compact}")
                    else:
                        lines.append(f"- **{k}**: `{v}`")
                return "\n".join(lines)[:1900], res
            except Exception as exc:
                return f"Could not fetch edge telemetry: {exc}", {"ok": False, "error": str(exc)}

        return await asyncio.to_thread(_sync_edge)

    async def get_agency_status(self) -> Tuple[str, Dict[str, Any]]:
        """Fetch local agency daemon status and recent alerts from Gateway GET /agency/status."""
        def _sync_agency() -> Tuple[str, Dict[str, Any]]:
            try:
                res = self._http_json("GET", "/agency/status", timeout=8.0)
                if not isinstance(res, dict):
                    return "Agency status returned an unexpected response.", {"ok": False, "error": "bad_payload"}
                enabled = res.get("enabled")
                running = res.get("running")
                ticks = res.get("tick_count") if "tick_count" in res else res.get("ticks")
                alerts = list(res.get("alerts") or [])
                hdr = f"**Local Agency** (`enabled={enabled}`, `running={running}`"
                if ticks is not None:
                    hdr += f", `ticks={ticks}`"
                hdr += ")"
                lines = [hdr, f"- Alerts: `{len(alerts)}`"]
                for a in alerts[-5:]:
                    if isinstance(a, dict):
                        kind = str(a.get("kind") or a.get("type") or "alert")
                        msg = str(a.get("message") or a.get("summary") or "")[:140]
                        lines.append(f"  - `{kind}`: {msg}" if msg else f"  - `{kind}`")
                    else:
                        lines.append(f"  - {str(a)[:140]}")
                return "\n".join(lines)[:1900], res
            except Exception as exc:
                return f"Could not fetch agency status: {exc}", {"ok": False, "error": str(exc)}

        return await asyncio.to_thread(_sync_agency)

    async def trigger_agency_tick(self) -> Tuple[str, Dict[str, Any]]:
        """Trigger an immediate local agency daemon tick via Gateway POST /agency/tick."""
        def _sync_tick() -> Tuple[str, Dict[str, Any]]:
            try:
                res = self._http_json("POST", "/agency/tick", payload={}, timeout=20.0)
                if not isinstance(res, dict) or res.get("ok") is False:
                    err = (res.get("error") if isinstance(res, dict) else "bad_payload") or "unknown error"
                    return f"Agency tick failed: {err}", (res if isinstance(res, dict) else {"ok": False, "error": str(err)})
                alerts = list(res.get("alerts") or res.get("new_alerts") or [])
                skipped = res.get("skipped")
                if skipped:
                    return f"Agency tick skipped (`{res.get('reason') or skipped}`).", res
                lines = [f"Agency tick completed (`{len(alerts)}` alert(s))."]
                for a in alerts[-5:]:
                    if isinstance(a, dict):
                        kind = str(a.get("kind") or a.get("type") or "alert")
                        msg = str(a.get("message") or a.get("summary") or "")[:140]
                        lines.append(f"- `{kind}`: {msg}" if msg else f"- `{kind}`")
                    else:
                        lines.append(f"- {str(a)[:140]}")
                return "\n".join(lines)[:1900], res
            except Exception as exc:
                return f"Could not trigger agency tick: {exc}", {"ok": False, "error": str(exc)}

        return await asyncio.to_thread(_sync_tick)
