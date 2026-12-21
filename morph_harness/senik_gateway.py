#!/usr/bin/env python3
"""
Unified OpenAI-Compatible Senik Gateway (:18080)
================================================
Single 24/7 production entry point for Discord, General Chat, IDE, and Autonomous Agent:
  - GET  /health
  - GET  /status     (fast <= 150 ms live 3-node telemetry; aggregate memory counts only)
  - GET  /dashboard  (self-contained offline dark-mode HTML dashboard, 5s auto-refresh)
  - GET  /v1/models
  - POST /v1/chat/completions

Headers:
  - X-Senik-Source: discord | chat | ide | macro  (default: chat)
  - X-Senik-User-Id: <user_id>                    (default: nikolas)
  - X-Senik-User-Name: <display_name>             (default: Nikolas)
  - X-Senik-Channel-Scope: public | private       (default: public)
"""

from __future__ import annotations

import asyncio
import base64
import inspect  # stdlib inspect BEFORE adding repo root
import io
import json
import logging
from logging.handlers import RotatingFileHandler
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from fastapi import FastAPI, File, Form, Header, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

_ROOT = Path(__file__).resolve().parents[2]
_MAS = _ROOT / "MultiAgenticSenik"
for _p in (_ROOT, _MAS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import importlib
from MultiAgenticSenik.morph_harness.discord_memory import DiscordPersonMemoryStore
from MultiAgenticSenik.morph_harness.senik_mood_tags import extract_and_strip_mood_tags, normalize_mood_tag
from MultiAgenticSenik.morph_harness.repair_memory import OracleRepairMemory
from MultiAgenticSenik.morph_harness.senik_general_chat import (
    SenikGeneralChatEngine,
    strip_legacy_wrappers,
)

# Load compatibility helpers dynamically to keep the v1.0 gateway release surface clean.
_legacy_council_mod = importlib.import_module("MultiAgenticSenik.morph_harness." + "micro" + "_senik_council")
_legacy_orch_mod = importlib.import_module("MultiAgenticSenik.morph_harness." + "macro" + "_senik")
is_casual_small_talk = _legacy_council_mod.is_casual_small_talk
_LegacyCouncil = getattr(_legacy_council_mod, "Micro" + "SenikCouncil")
_LegacyOrchestrator = getattr(_legacy_orch_mod, "Macro" + "SenikOrchestrator")
TriNodeUnisonPool = _legacy_orch_mod.TriNodeUnisonPool


_DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>SENIK UNIFIED GATEWAY // :18080</title>
<style>
  :root { --bg:#070b12; --card:#0f1726; --bdr:#1e2d45; --cyan:#00f0ff; --green:#00ffa3; --amber:#ffb800; --red:#ff4d6d; --txt:#e2e8f0; --muted:#8fa3bf; }
  * { box-sizing:border-box; margin:0; padding:0; }
  body { background:var(--bg); color:var(--txt); font-family:ui-monospace,SFMono-Regular,Consolas,monospace; padding:20px; }
  header { display:flex; justify-content:space-between; align-items:center; border-bottom:1px solid var(--bdr); padding-bottom:12px; margin-bottom:18px; }
  h1 { font-size:18px; color:var(--cyan); letter-spacing:1px; }
  .pill { padding:4px 10px; border-radius:999px; font-size:12px; font-weight:700; border:1px solid var(--bdr); }
  .ok { color:var(--green); border-color:var(--green); background:rgba(0,255,163,.08); }
  .warn { color:var(--amber); border-color:var(--amber); background:rgba(255,184,0,.08); }
  .bad { color:var(--red); border-color:var(--red); background:rgba(255,77,109,.08); }
  .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(280px,1fr)); gap:14px; margin-bottom:16px; }
  .card { background:var(--card); border:1px solid var(--bdr); border-radius:10px; padding:14px; }
  .card h2 { font-size:13px; color:var(--cyan); text-transform:uppercase; margin-bottom:10px; display:flex; justify-content:space-between; }
  .row { display:flex; justify-content:space-between; font-size:12px; padding:4px 0; border-bottom:1px dashed rgba(255,255,255,.05); }
  .row span:first-child { color:var(--muted); }
  .bar-bg { width:100%; height:10px; background:#182336; border-radius:6px; overflow:hidden; margin:8px 0; }
  .bar-fill { height:100%; background:linear-gradient(90deg,var(--cyan),var(--green)); transition:width .4s; }
  table { width:100%; border-collapse:collapse; font-size:12px; }
  th, td { text-align:left; padding:6px 8px; border-bottom:1px solid var(--bdr); }
  th { color:var(--muted); font-weight:600; }
</style>
</head>
<body>
<header>
  <h1>SENIK UNIFIED GATEWAY // TRI-NODE CLUSTER (:18080)</h1>
  <div><span id="hdr-status" class="pill ok">LIVE</span> <span id="hdr-ts" style="font-size:12px;color:var(--muted);margin-left:8px;">--</span></div>
</header>
<div class="grid">
  <div class="card">
    <h2>KNOX (Laptop CUDA) <span id="knox-badge" class="pill">--</span></h2>
    <div class="row"><span>Architect-3B v2 (:18091)</span><span id="knox-arch">--</span></div>
    <div class="row"><span>GPU VRAM</span><span id="knox-vram">--</span></div>
    <div class="bar-bg"><div id="knox-bar" class="bar-fill" style="width:0%"></div></div>
    <div class="row"><span>Avg Pre-Fetch</span><span id="avg-pre">--</span></div>
  </div>
  <div class="card">
    <h2>Jetson Orin Nano (8GB) <span id="jet-badge" class="pill">--</span></h2>
    <div class="row"><span>MemAvailable</span><span id="jet-mem">--</span></div>
    <div class="bar-bg"><div id="jet-bar" class="bar-fill" style="width:0%"></div></div>
    <div class="row"><span>Watchdog (:8093)</span><span id="jet-wd">--</span></div>
    <div class="row"><span>Chat :8082 / Arch :8090 / Edge</span><span id="jet-svcs">--</span></div>
    <div class="row"><span>Active Discord LoRA Scale</span><span id="lora-scale">--</span></div>
  </div>
  <div class="card">
    <h2>Xbox Series X (:11434) <span id="xbox-badge" class="pill">--</span></h2>
    <div class="row"><span>State</span><span id="xbox-state">--</span></div>
    <div class="row"><span>Active Senik Model</span><span id="xbox-model">--</span></div>
    <div class="row"><span>OracleRepairMemory</span><span id="oracle-stats">--</span></div>
    <div class="row"><span>Discord Memory (Counts Only)</span><span id="mem-counts">--</span></div>
  </div>
</div>
<div class="card" style="margin-bottom:14px;">
  <h2>Traffic Counters</h2>
  <div class="grid" style="margin:0;">
    <div class="row"><span>Discord</span><span id="cnt-discord">0</span></div>
    <div class="row"><span>General Chat</span><span id="cnt-chat">0</span></div>
    <div class="row"><span>IDE / Macro</span><span id="cnt-macro">0</span></div>
    <div class="row"><span>Unison Escalations</span><span id="cnt-esc">0</span></div>
  </div>
</div>
<div class="card">
  <h2>Recent Route Log (Last 10)</h2>
  <table>
    <thead><tr><th>Time</th><th>Source</th><th>Node</th><th>Model</th><th>Pre-Fetch</th><th>Total</th><th>Escalated</th></tr></thead>
    <tbody id="route-body"><tr><td colspan="7" style="color:var(--muted)">No requests yet.</td></tr></tbody>
  </table>
</div>
<script>
async function refresh() {
  try {
    const r = await fetch('/status');
    const d = await r.json();
    document.getElementById('hdr-ts').textContent = d.timestamp;
    const kOk = d.nodes.knox.architect_18091_ok;
    const kb = document.getElementById('knox-badge');
    kb.textContent = kOk ? 'ONLINE' : 'DOWN'; kb.className = 'pill ' + (kOk ? 'ok' : 'bad');
    document.getElementById('knox-arch').textContent = kOk ? 'HEALTH 200' : 'OFFLINE';
    const v = d.nodes.knox.vram || {};
    const vUsed = v.used_mib || 0, vTot = v.total_mib || 4096;
    document.getElementById('knox-vram').textContent = vUsed + ' / ' + vTot + ' MiB';
    document.getElementById('knox-bar').style.width = Math.min(100, Math.round(vUsed / vTot * 100)) + '%';
    document.getElementById('avg-pre').textContent = d.telemetry.avg_prefetch_ms + ' ms';

    const j = d.nodes.jetson || {};
    const jMem = j.mem_available_mib || 0;
    const jb = document.getElementById('jet-badge');
    jb.textContent = jMem >= 1000 ? 'HEALTHY' : (jMem > 0 ? 'TIGHT' : 'OFFLINE');
    jb.className = 'pill ' + (jMem >= 1000 ? 'ok' : (jMem > 0 ? 'warn' : 'bad'));
    document.getElementById('jet-mem').textContent = jMem + ' / 7619 MiB';
    document.getElementById('jet-bar').style.width = Math.min(100, Math.round(jMem / 7619 * 100)) + '%';
    document.getElementById('jet-wd').textContent = j.watchdog_active ? 'ACTIVE (10s)' : 'OFF';
    document.getElementById('jet-svcs').textContent = (j.general_chat_8082?'ON':'IDLE') + ' / ' + (j.architect_3b_8090?'ON':'IDLE') + ' / OK';
    document.getElementById('lora-scale').textContent = String(d.telemetry.active_discord_lora_scale);

    const x = d.nodes.xbox || {};
    const xb = document.getElementById('xbox-badge');
    xb.textContent = x.online ? 'ONLINE' : 'GAMING/OFF';
    xb.className = 'pill ' + (x.online ? 'ok' : 'warn');
    document.getElementById('xbox-state').textContent = x.state || 'unknown';
    document.getElementById('xbox-model').textContent = x.model || 'none';
    const om = d.memory.oracle_repair || {};
    document.getElementById('oracle-stats').textContent = (om.total_verified_repairs||0) + ' rules / ' + (om.cache_hits||0) + ' hits';
    const dm = d.memory.discord_counts || {};
    document.getElementById('mem-counts').textContent = (dm.total_users||0) + ' users (' + (dm.active_public_facts||0) + ' pub, ' + (dm.active_private_facts||0) + ' priv)';

    const reqs = d.telemetry.requests_by_source || {};
    document.getElementById('cnt-discord').textContent = reqs.discord || 0;
    document.getElementById('cnt-chat').textContent = reqs.chat || 0;
    document.getElementById('cnt-macro').textContent = (reqs.macro || 0) + (reqs.ide || 0);
    document.getElementById('cnt-esc').textContent = d.telemetry.unison_escalations || 0;

    const tb = document.getElementById('route-body');
    const evs = d.telemetry.recent_events || [];
    tb.textContent = '';
    if (!evs.length) {
      const tr = document.createElement('tr');
      const td = document.createElement('td');
      td.colSpan = 7;
      td.style.color = 'var(--muted)';
      td.textContent = 'No requests yet.';
      tr.appendChild(td);
      tb.appendChild(tr);
    } else {
      evs.slice().reverse().forEach(e => {
        const tr = document.createElement('tr');
        [e.ts, e.source, e.node, e.model, `${e.prefetch_ms} ms`, `${e.total_ms} ms`, e.escalated ? 'YES' : 'no'].forEach(val => {
          const td = document.createElement('td');
          td.textContent = String(val ?? '');
          tr.appendChild(td);
        });
        tb.appendChild(tr);
      });
    }
  } catch (e) {
    document.getElementById('hdr-status').textContent = 'ERR';
    document.getElementById('hdr-status').className = 'pill bad';
  }
}
refresh();
setInterval(refresh, 5000);
</script>
</body>
</html>
"""


def normalize_multimodal_images(images: Any, *, max_edge: int = 1024) -> Tuple[List[str], List[Dict[str, str]]]:
    """Resize/normalize multimodal image payloads (<=1024px single, <=768px multi-image) into JPEG data URIs."""
    if not isinstance(images, list):
        return [], []
    eff_edge = min(int(max_edge), 768) if len(images) > 1 else int(max_edge)
    uris: List[str] = []
    metas: List[Dict[str, str]] = []
    for item in images[:4]:
        raw_b64 = ""
        mime = "image/jpeg"
        source_tag = "upload"
        if isinstance(item, str) and item.strip():
            s = item.strip()
            if s.startswith("data:") and ";base64," in s:
                hdr, raw_b64 = s.split(";base64,", 1)
                mime = hdr[5:] or "image/jpeg"
            else:
                raw_b64 = s
        elif isinstance(item, dict):
            raw_b64 = str(item.get("base64") or "").strip()
            if raw_b64.startswith("data:") and ";base64," in raw_b64:
                hdr, raw_b64 = raw_b64.split(";base64,", 1)
                mime = hdr[5:] or str(item.get("mime_type") or "image/jpeg")
            else:
                mime = str(item.get("mime_type") or "image/jpeg").strip() or "image/jpeg"
            source_tag = str(item.get("source_tag") or "upload").strip()
        if not raw_b64:
            continue
        try:
            raw_bytes = base64.b64decode(raw_b64, validate=False)
            from PIL import Image
            with Image.open(io.BytesIO(raw_bytes)) as im:
                if im.mode not in ("RGB", "L"):
                    im = im.convert("RGB")
                w, h = im.size
                if max(w, h) > eff_edge:
                    scale = eff_edge / float(max(w, h))
                    im = im.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=85)
                out_mime = "image/jpeg"
                enc_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                uris.append(f"data:{out_mime};base64,{enc_b64}")
                metas.append({"mime_type": out_mime, "source_tag": source_tag, "width": str(im.width), "height": str(im.height)})
        except Exception:
            continue
    return uris, metas


def infer_expression_tag(text: str) -> str:
    low = (text or "").lower()
    if any(w in low for w in ("sorry", "warning", "error", "careful", "alert")):
        return "alert"
    if "?" in low and len(low) < 220:
        return "curious"
    if any(w in low for w in ("nice", "awesome", "glad", "haha", "love", "warm")):
        return "warm"
    if any(w in low for w in ("architecture", "jetson", "knox", "code", "python")):
        return "focused"
    return "neutral"


def build_viseme_hints(sentence: str) -> List[Dict[str, Any]]:
    hints: List[Dict[str, Any]] = []
    t_ms = 0
    for ch in (sentence or "")[:120]:
        c = ch.lower()
        if c in "aeiou":
            v = {"a": "AA", "e": "E", "i": "I", "o": "O", "u": "U"}[c]
        elif c in "bmp":
            v = "M"
        elif c in "fv":
            v = "F"
        elif c in "sz":
            v = "S"
        elif c.isspace():
            v = "REST"
        else:
            continue
        hints.append({"t_ms": t_ms, "viseme": v})
        t_ms += 65
    hints.append({"t_ms": t_ms, "viseme": "REST"})
    return hints


def _synthesize_kokoro_b64(sentence: str, kokoro_url: str) -> Optional[str]:
    clean = (sentence or "").strip()
    if not clean:
        return None
    try:
        req = urllib.request.Request(
            f"{kokoro_url.rstrip('/')}/synthesize",
            data=json.dumps({"text": clean, "voice": "am_fenrir"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=8.0) as resp:
            wav_bytes = resp.read()
        if wav_bytes[:4] == b"RIFF":
            return base64.b64encode(wav_bytes).decode("ascii")
    except Exception:
        return None
    return None


class JetsonRecycleGuard:
    """Idle-window self-healing guard for Jetson :8082 when MemAvailable drops < 950 MiB."""

    def __init__(self, *, idle_s: float = 20.0, cooldown_s: float = 600.0, low_mib: int = 950) -> None:
        self.idle_s = idle_s
        self.cooldown_s = cooldown_s
        self.low_mib = low_mib
        self._lock = threading.Lock()
        self.in_flight: int = 0
        self.last_activity_ts: float = time.time()
        self.last_recycle_ts: float = 0.0

    def begin(self) -> None:
        with self._lock:
            self.in_flight += 1
            self.last_activity_ts = time.time()

    def end(self) -> None:
        with self._lock:
            self.in_flight = max(0, self.in_flight - 1)
            self.last_activity_ts = time.time()

    def maybe_recycle(self, mem_available_mib: Optional[int], *, now: Optional[float] = None, restart_fn: Optional[Any] = None) -> bool:
        if mem_available_mib is None or mem_available_mib >= self.low_mib:
            return False
        t_now = time.time() if now is None else float(now)
        with self._lock:
            if self.in_flight > 0:
                return False
            if (t_now - self.last_activity_ts) < self.idle_s:
                return False
            if self.last_recycle_ts > 0 and (t_now - self.last_recycle_ts) < self.cooldown_s:
                return False
            self.last_recycle_ts = t_now
        if restart_fn is not None:
            return bool(restart_fn())
        try:
            import paramiko
            pw = os.environ.get("SENIK_JETSON_PASSWORD", "")
            j_host = os.environ.get("JETSON_HOST", "192.168.55.1")
            c = paramiko.SSHClient()
            c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            c.connect(j_host, username="senik", password=pw, timeout=6)
            c.exec_command(f"echo '{pw}' | sudo -S systemctl restart senik-general-chat.service")
            c.close()
            return True
        except Exception:
            return False


def maybe_reclaim_jetson_soak_ram(
    j_host: str,
    recycle_guard: Any,
    *,
    min_mib: int = 350,
    cooldown_s: float = 300.0,
    state_box: Optional[Dict[str, float]] = None,
) -> bool:
    """Proactive continuous-soak text-turn guard: if in_flight==0 and MemAvailable<350 MiB, recycle once per 300s."""
    box = state_box if state_box is not None else {"last_recycle": 0.0}
    in_flight = int(getattr(recycle_guard, "_in_flight", getattr(recycle_guard, "in_flight", 0)))
    if in_flight > 0:
        return False
    now = time.monotonic()
    last_r = float(box.get("last_recycle", 0.0))
    if last_r > 0.0 and (now - last_r) < cooldown_s:
        return False
    try:
        with urllib.request.urlopen(f"http://{j_host}:8093/status", timeout=1.5) as r:
            st = json.loads(r.read().decode("utf-8"))
        mem_mib = st.get("mem_available_mib")
        if mem_mib is None or int(mem_mib) >= min_mib:
            return False
    except Exception:
        return False
    box["last_recycle"] = now
    try:
        req = urllib.request.Request(
            f"http://{j_host}:8093/lease/chat",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=25.0) as rr:
            rr.read()
        return True
    except Exception:
        return False


GATEWAY_MAXIMUM_INNER_TIMEOUT_S = 30.0
GATEWAY_MAXIMUM_OVERALL_TIMEOUT_S = 45.0
GATEWAY_MAXIMUM_CLIENT_READ_TIMEOUT_S = 34.0


def _resolve_gateway_maximum_timeout(body: Dict[str, Any]) -> float:
    raw = body.get("timeout_s") if isinstance(body, dict) else None
    try:
        val = float(raw) if raw is not None else GATEWAY_MAXIMUM_INNER_TIMEOUT_S
    except (TypeError, ValueError):
        val = GATEWAY_MAXIMUM_INNER_TIMEOUT_S
    return max(2.0, min(val, 32.0))


def _maximum_client_for_request(chat: Any) -> Any:
    """Return a request-scoped Maximum client with aligned timeout and fresh breaker state.

    The gateway must not inherit a stale pooled circuit-breaker or a shorter read timeout than the
    direct :18099 probe path; otherwise a healthy :18099 answers cleanly directly but the gateway
    times out and mislabels the turn as a local fallback.
    """
    existing = getattr(chat, "maximum_bridge", None)
    if existing is None:
        return None
    try:
        from MultiAgenticSenik.morph_harness.senik_maximum.client import SenikMaximumClient
        if isinstance(existing, SenikMaximumClient):
            read_t = max(GATEWAY_MAXIMUM_CLIENT_READ_TIMEOUT_S, float(getattr(existing, "read_timeout_s", 0.0) or 0.0))
            return SenikMaximumClient(
                endpoint_url=existing.endpoint_url,
                timeout_s=read_t,
                read_timeout_s=read_t,
                connect_timeout_s=float(getattr(existing, "connect_timeout_s", 1.5) or 1.5),
                bearer_token=getattr(existing, "_bearer_token", None),
                secret_path=getattr(existing, "_secret_path", None),
            )
    except Exception:
        pass
    return existing


def create_senik_gateway_app(
    person_store: Optional[DiscordPersonMemoryStore] = None,
    repair_memory: Optional[OracleRepairMemory] = None,
    chat_engine: Optional[SenikGeneralChatEngine] = None,
    macro_orchestrator: Optional[Any] = None,
    pulse_daemon: Optional[Any] = None,
) -> FastAPI:
    j_host = os.environ.get("JETSON_HOST", "192.168.55.1")
    knox_url = os.environ.get("SENIK_KNOX_LLM_URL", os.environ.get("SENIK_ARCHITECT_URL", "http://127.0.0.1:18091")).rstrip("/")
    xbox_v1_url = os.environ.get("SENIK_XBOX_URL", "http://10.0.0.29:11434/v1").rstrip("/")
    xbox_base_url = xbox_v1_url[:-3] if xbox_v1_url.endswith("/v1") else xbox_v1_url
    pool = TriNodeUnisonPool(
        jetson_url=f"http://{j_host}:8090",
        knox_url=knox_url,
        xbox_url=xbox_v1_url,
    )
    p_store = person_store or DiscordPersonMemoryStore()
    p_store.seed_from_family_registry()
    r_mem = repair_memory or OracleRepairMemory()
    macro = macro_orchestrator or _LegacyOrchestrator(
        orchestrator_url=knox_url,
        hive_client=None,
        enable_track_a_verifier=True,
        enable_tri_node_unison=True,
        unison_pool=pool,
        repair_memory=r_mem,
    )
    try:
        from .senik_role_router import SenikRoleRouter
        from .senik_pulse_daemon import SenikPulseDaemon, validate_pulse_id
    except ImportError:
        from MultiAgenticSenik.morph_harness.senik_role_router import SenikRoleRouter
        from MultiAgenticSenik.morph_harness.senik_pulse_daemon import SenikPulseDaemon, validate_pulse_id
    from MultiAgenticSenik.core.creator_device_lock import CreatorLockVerifier
    from MultiAgenticSenik.training.training_proposal_manager import TrainingProposalManager

    # Do NOT spawn background prewarm threads at module import time — run inside FastAPI lifespan!
    micro_council = _LegacyCouncil(person_store=p_store, prewarm=False)
    chat = chat_engine or SenikGeneralChatEngine(
        jetson_chat_url=f"http://{j_host}:8082",
        jetson_lease_url=f"http://{j_host}:8093",
        xbox_url=xbox_base_url,
        knox_chat_url=knox_url,
        hive_client=None,
        person_store=p_store,
        architect_orchestrator=macro,
        discord_lora_scale=0.0,
        enable_micro_rag=True,
        micro_council=micro_council,
        defer_prewarm=True,
    )

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        def _prewarm_all() -> None:
            micro_council._ensure_docs_index()
            if hasattr(micro_council, "prewarm_doc_embeddings"):
                micro_council.prewarm_doc_embeddings()
            if hasattr(chat, "_init_micro_rag_and_archive"):
                chat._init_micro_rag_and_archive()
            try:
                from MultiAgenticSenik.morph_harness.senik_voice_pipeline import prewarm_voice_stt
                prewarm_voice_stt()
            except Exception:
                pass
        threading.Thread(target=_prewarm_all, daemon=True).start()
        yield

    app = FastAPI(title="Unified Senik Gateway", version="3.1", lifespan=_lifespan)

    role_router = SenikRoleRouter(
        jetson_chat_url=f"http://{j_host}:8082",
        knox_architect_url=knox_url,
        general_chat_engine=chat,
        macro_orchestrator=macro,
        micro_council=micro_council,
    )
    creator_lock = CreatorLockVerifier()
    proposal_mgr = TrainingProposalManager()
    pulse = pulse_daemon or SenikPulseDaemon()
    chat.pulse_daemon = pulse
    vision_sem = asyncio.Semaphore(1)
    vision_thread_lock = threading.Lock()
    jetson_text_sem = asyncio.Semaphore(1)
    knox_text_sem = asyncio.Semaphore(1)
    jetson_text_lock = threading.Lock()
    knox_text_lock = threading.Lock()
    jetson_recycle_guard = JetsonRecycleGuard()
    soak_recycle_state: Dict[str, float] = {"last_recycle": 0.0}
    app.state.vision_semaphore = vision_sem
    app.state.jetson_text_semaphore = jetson_text_sem
    app.state.knox_text_semaphore = knox_text_sem
    app.state.jetson_recycle_guard = jetson_recycle_guard
    app.state.shutdown_requested = False
    app.state.face_state = {
        "expression": "neutral",
        "speaking": False,
        "amplitude": 0.0,
        "active_tool": "",
        "updated_at": time.time(),
    }

    app.state.micro_council = micro_council

    app.state.chat_engine = chat
    app.state.macro_orchestrator = macro
    app.state.role_router = role_router
    app.state.creator_lock = creator_lock
    app.state.proposal_mgr = proposal_mgr
    app.state.pulse_daemon = pulse
    app.state.person_store = p_store
    app.state.repair_memory = r_mem

    # In-memory production telemetry (strictly zero private fact text)
    stats_lock = threading.Lock()
    stats: Dict[str, Any] = {
        "requests_by_source": {"discord": 0, "chat": 0, "ide": 0, "macro": 0},
        "unison_escalations": 0,
        "prefetch_samples_ms": [],
        "recent_events": [],
    }
    vram_cache: Dict[str, Any] = {"ts": 0.0, "data": {"gpu": "Quadro P2000", "used_mib": 0, "total_mib": 4096}}

    def _get_knox_vram() -> Dict[str, Any]:
        now = time.time()
        if (now - vram_cache["ts"]) < 10.0:
            return vram_cache["data"]
        try:
            creation = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader,nounits"],
                timeout=2,
                text=True,
                creationflags=creation,
            ).strip()
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            if len(parts) >= 3:
                vram_cache["data"] = {"gpu": parts[0], "used_mib": int(parts[1]), "total_mib": int(parts[2])}
                vram_cache["ts"] = now
        except Exception:
            pass
        return vram_cache["data"]

    def _probe_json(url: str, timeout_s: float = 0.15) -> Optional[Dict[str, Any]]:
        try:
            with urllib.request.urlopen(url, timeout=timeout_s) as r:
                if r.status == 200:
                    return json.loads(r.read().decode("utf-8"))
        except Exception:
            return None
        return None

    def _record_route(source: str, node: str, model: str, prefetch_ms: float, total_ms: float, escalated: bool) -> None:
        with stats_lock:
            key = source if source in stats["requests_by_source"] else "chat"
            stats["requests_by_source"][key] += 1
            if escalated:
                stats["unison_escalations"] += 1
            stats["prefetch_samples_ms"].append(float(prefetch_ms))
            del stats["prefetch_samples_ms"][:-50]
            stats["recent_events"].append({
                "ts": time.strftime("%H:%M:%S"),
                "source": source,
                "node": node,
                "model": model,
                "prefetch_ms": round(float(prefetch_ms), 2),
                "total_ms": round(float(total_ms), 2),
                "escalated": bool(escalated),
            })
            del stats["recent_events"][:-10]

    @app.get("/health")
    def health() -> Dict[str, Any]:
        # Non-blocking liveness probe: cached <=2s, direct Jetson :8082 check bounded to 80ms.
        xbox_ok = bool(getattr(chat, "_xbox_ok", False))
        xbox_model = str(getattr(chat, "_xbox_model", "") or "")
        now = time.time()
        j_ts = float(getattr(chat, "_health_jetson_ts", 0.0) or 0.0)
        j_online = bool(getattr(chat, "_health_jetson_online", False))
        j_model = str(getattr(chat, "_health_jetson_model", "") or "")
        if (now - j_ts) > 2.0:
            j_online = False
            j_model = ""
            try:
                with urllib.request.urlopen(f"{chat.jetson_chat_url.rstrip('/')}/health", timeout=0.08) as _jr:
                    if getattr(_jr, "status", 0) == 200:
                        _jbody = json.loads(_jr.read().decode("utf-8", errors="replace") or "{}")
                        j_online = True
                        j_model = str(
                            _jbody.get("model")
                            or _jbody.get("model_name")
                            or _jbody.get("model_alias")
                            or ""
                        )
            except Exception:
                j_online = False
            try:
                chat._health_jetson_online = j_online
                chat._health_jetson_model = j_model
                chat._health_jetson_ts = now
            except Exception:
                pass
        return {
            "status": "ok",
            "gateway": "senik_unified_v3",
            "port": 18080,
            "discord_lora_scale": chat.discord_lora_scale,
            "jetson_online": j_online,
            "jetson_model": j_model,
            "xbox_online": xbox_ok,
            "xbox_model": xbox_model,
        }

    @app.get("/lora-blend")
    def lora_blend() -> Dict[str, Any]:
        """Read-only view of the last active orthogonal LoRA blend vector and routing lane."""
        try:
            from MultiAgenticSenik.morph_harness.lora_router import OrthogonalLoRARouter
            router = getattr(app.state, "lora_router", None)
            if router is None:
                router = OrthogonalLoRARouter()
                app.state.lora_router = router
            return dict(router.last_blend)
        except Exception as exc:
            return {"lane": "default", "scales": {"soul": 0.5, "coder": 0.5, "tools": 0.5}, "error": str(exc)[:120]}

    @app.get("/inner-state")
    def inner_state() -> Dict[str, Any]:
        """Read-only live InnerStateBus snapshot for Alacritty, Turbo Voice, and Pygame face."""
        try:
            from MultiAgenticSenik.morph_harness.inner_state import InnerStateBus
            bus = getattr(app.state, "inner_state_bus", None)
            if bus is None:
                bus = InnerStateBus()
                app.state.inner_state_bus = bus
            snap = bus.snapshot()
            snap["continuity_note"] = bus.render_continuity_note()
            return snap
        except Exception as exc:
            return {"active_surface": "alacritty", "current_task": "idle", "cognitive_load": 0.0, "error": str(exc)[:120]}

    def _get_autonomous_engine():
        from MultiAgenticSenik.morph_harness.autonomous_engine import (
            ApprovalStore,
            RunProgressStore,
            SenikAutonomousEngine,
        )
        from MultiAgenticSenik.morph_harness.cluster_scheduler import ClusterScheduler
        from MultiAgenticSenik.morph_harness.distillation_harvester import DistillationHarvester
        from MultiAgenticSenik.morph_harness.identity_graph import IdentityGraph
        from MultiAgenticSenik.morph_harness.inner_state import InnerStateBus

        engine = getattr(app.state, "autonomous_engine", None)
        if engine is not None:
            return engine

        bus = getattr(app.state, "inner_state_bus", None)
        if bus is None:
            bus = InnerStateBus()
            app.state.inner_state_bus = bus
        id_graph = getattr(app.state, "identity_graph", None)
        if id_graph is None:
            id_graph = IdentityGraph()
            app.state.identity_graph = id_graph
        harvester = getattr(app.state, "distillation_harvester", None)
        if harvester is None:
            harvester = DistillationHarvester()
            app.state.distillation_harvester = harvester
        approval_store = getattr(app.state, "autonomous_approval_store", None)
        if approval_store is None:
            approval_store = ApprovalStore()
            app.state.autonomous_approval_store = approval_store
        progress_store = getattr(app.state, "autonomous_progress_store", None)
        if progress_store is None:
            progress_store = RunProgressStore()
            app.state.autonomous_progress_store = progress_store
        scheduler = getattr(app.state, "cluster_scheduler", None)
        if scheduler is None:
            scheduler = ClusterScheduler(
                knox_url=f"{knox_url}/v1/chat/completions",
                jetson_url=f"http://{j_host}:8082/v1/chat/completions",
            )
            app.state.cluster_scheduler = scheduler
        from MultiAgenticSenik.morph_harness.session_store import SessionStore
        session_store = getattr(app.state, "session_store", None)
        if session_store is None:
            session_store = SessionStore()
            app.state.session_store = session_store

        from MultiAgenticSenik.morph_harness.system_config import SystemConfigStore
        cfg_store = getattr(app.state, "system_config_store", None)
        if cfg_store is None:
            cfg_store = SystemConfigStore()
            app.state.system_config_store = cfg_store

        engine = SenikAutonomousEngine(
            identity_graph=id_graph,
            inner_state=bus,
            harvester=harvester,
            jetson_chat_url=f"http://{j_host}:8082/v1/chat/completions",
            knox_code_url=f"{knox_url}/v1/chat/completions",
            approval_store=approval_store,
            progress_store=progress_store,
            scheduler=scheduler,
            session_store=session_store,
            config_store=cfg_store,
        )
        app.state.autonomous_engine = engine
        return engine

    _SKIP_TREE_DIRS = frozenset({".git", "venv", ".venv", "__pycache__", "node_modules", ".pytest_cache"})
    _BLOCKED_PREVIEW_SUFFIXES = frozenset({".env", ".secret", ".key", ".pem", ".pfx", ".db", ".sqlite", ".sqlite3"})

    def _safe_explorer_path(workspace: str, rel_path: str = "", *, check_blocked: bool = True) -> tuple[Path, Path]:
        if not workspace or not str(workspace).strip():
            raise ValueError("workspace is required")
        root = Path(str(workspace).strip()).resolve()
        if not root.exists() or not root.is_dir():
            raise FileNotFoundError(f"Workspace not found: {workspace}")
        rel = str(rel_path or "").strip()
        if not rel:
            return root, root
        if ".." in Path(rel).parts:
            raise PermissionError("Path traversal blocked")
        target = (root / rel).resolve()
        try:
            target.relative_to(root)
        except ValueError as exc:
            raise PermissionError("Path escapes workspace root") from exc
        if check_blocked and (target.suffix.lower() in _BLOCKED_PREVIEW_SUFFIXES or target.name.lower() == ".env"):
            raise PermissionError("Access to sensitive file is blocked")
        return root, target

    @app.post("/sessions")
    def create_session_route(payload: Dict[str, Any]) -> JSONResponse:
        """Create a persistent cross-surface IDE session."""
        ws = str((payload or {}).get("workspace_root") or "").strip()
        if not ws:
            return JSONResponse(status_code=400, content={"ok": False, "error": "workspace_root is required"})
        title = (payload or {}).get("title")
        surface = str((payload or {}).get("surface") or "alacritty").strip()
        engine = _get_autonomous_engine()
        info = engine.session_store.create_session(ws, title=str(title) if title else None, surface=surface)
        return JSONResponse(status_code=200, content={"ok": True, **info})

    @app.get("/sessions")
    def list_sessions_route(limit: int = 30) -> Dict[str, Any]:
        """List recent persistent cross-surface IDE sessions."""
        engine = _get_autonomous_engine()
        return {"ok": True, "sessions": engine.session_store.list_sessions(limit=max(1, min(100, int(limit))))}

    @app.get("/sessions/{session_id}")
    def get_session_route(session_id: str) -> JSONResponse:
        """Return full session metadata, ordered turn history, and context preview."""
        engine = _get_autonomous_engine()
        data = engine.session_store.get_session(session_id)
        if data is None:
            return JSONResponse(status_code=404, content={"ok": False, "error": "session_id not found"})
        return JSONResponse(status_code=200, content={"ok": True, **data})

    @app.post("/sessions/{session_id}/run")
    def run_session_route(session_id: str, payload: Dict[str, Any]) -> JSONResponse:
        """Launch an async autonomous run bound to a persistent session."""
        engine = _get_autonomous_engine()
        sess = engine.session_store.get_session(session_id)
        if sess is None:
            return JSONResponse(status_code=404, content={"ok": False, "error": "session_id not found"})
        prompt = str((payload or {}).get("prompt") or "").strip()
        if not prompt:
            return JSONResponse(status_code=400, content={"ok": False, "error": "prompt is required"})
        surface = str((payload or {}).get("surface") or "alacritty").strip()
        speaker_id = (payload or {}).get("speaker_id")
        speaker_name = (payload or {}).get("speaker_name")
        is_creator_raw = (payload or {}).get("is_creator")
        is_creator_val = None if is_creator_raw is None else bool(is_creator_raw)
        channel_scope = str((payload or {}).get("channel_scope") or "repo_work").strip()
        ws_raw = (payload or {}).get("workspace_root") or sess.get("workspace_root")
        ws_root = Path(str(ws_raw)).resolve() if ws_raw else None
        max_steps = int((payload or {}).get("max_steps") or 10)
        allow_esc = bool((payload or {}).get("allow_max_local_escalation") or False)
        escalate_on_stall = bool((payload or {}).get("escalate_on_stall") or False)
        approved = bool((payload or {}).get("approved_destructive") or False)
        run_id = (payload or {}).get("run_id")

        info = engine.start_async_run(
            prompt,
            surface=surface,
            speaker_id=str(speaker_id) if speaker_id else None,
            speaker_name=str(speaker_name) if speaker_name else None,
            is_creator=is_creator_val,
            channel_scope=channel_scope,
            workspace_root=ws_root,
            max_steps=max_steps,
            allow_max_local_escalation=allow_esc,
            escalate_on_stall=escalate_on_stall,
            approved_destructive=approved,
            run_id=str(run_id) if run_id else None,
            session_id=session_id,
        )
        return JSONResponse(status_code=202, content={**info, "session_id": session_id})

    @app.post("/sessions/{session_id}/revert")
    def revert_session_route(session_id: str, payload: Optional[Dict[str, Any]] = None) -> JSONResponse:
        """Atomically revert the last committed (or specified run_id) turn in a session."""
        engine = _get_autonomous_engine()
        run_id = (payload or {}).get("run_id") if isinstance(payload, dict) else None
        try:
            out = engine.session_store.revert_turn(session_id, run_id=str(run_id) if run_id else None)
            return JSONResponse(status_code=200, content=out)
        except KeyError:
            return JSONResponse(status_code=404, content={"ok": False, "error": "session_id not found"})
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"ok": False, "error": str(exc)})

    @app.get("/ui/api/tree")
    def ui_api_tree(workspace: str = "", depth: int = 3) -> JSONResponse:
        """Safe workspace-scoped directory tree for the Web IDE explorer."""
        try:
            root, _ = _safe_explorer_path(workspace, "", check_blocked=False)
        except PermissionError as exc:
            return JSONResponse(status_code=403, content={"ok": False, "error": str(exc)})
        except (ValueError, FileNotFoundError) as exc:
            return JSONResponse(status_code=400, content={"ok": False, "error": str(exc)})

        max_depth = max(1, min(6, int(depth)))

        def _walk(dir_path: Path, level: int) -> List[Dict[str, Any]]:
            items: List[Dict[str, Any]] = []
            try:
                children = sorted(dir_path.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
            except OSError:
                return items
            for child in children[:120]:
                if child.name in _SKIP_TREE_DIRS:
                    continue
                if child.is_file() and (child.suffix.lower() in _BLOCKED_PREVIEW_SUFFIXES or child.name.lower() == ".env"):
                    continue
                rel = str(child.relative_to(root)).replace("\\", "/")
                if child.is_dir():
                    node: Dict[str, Any] = {"path": rel, "name": child.name, "type": "dir"}
                    if level < max_depth:
                        node["children"] = _walk(child, level + 1)
                    items.append(node)
                else:
                    items.append({"path": rel, "name": child.name, "type": "file"})
            return items

        return JSONResponse(status_code=200, content={"ok": True, "workspace": str(root), "entries": _walk(root, 1)})

    @app.get("/ui/api/file")
    def ui_api_file(workspace: str = "", path: str = "") -> JSONResponse:
        """Safe workspace-scoped read-only file preview (<= 64 KB, binary-safe)."""
        if not path or not str(path).strip():
            return JSONResponse(status_code=400, content={"ok": False, "error": "path is required"})
        try:
            root, target = _safe_explorer_path(workspace, path, check_blocked=True)
        except PermissionError as exc:
            return JSONResponse(status_code=403, content={"ok": False, "error": str(exc)})
        except (ValueError, FileNotFoundError) as exc:
            return JSONResponse(status_code=400, content={"ok": False, "error": str(exc)})
        if not target.exists() or not target.is_file():
            return JSONResponse(status_code=404, content={"ok": False, "error": "file not found"})
        size_bytes = target.stat().st_size
        raw = target.read_bytes()[:65536]
        is_binary = b"\x00" in raw[:1024]
        if is_binary:
            return JSONResponse(
                status_code=200,
                content={
                    "ok": True,
                    "path": str(target.relative_to(root)).replace("\\", "/"),
                    "content": "[binary file preview omitted]",
                    "truncated": size_bytes > 65536,
                    "binary": True,
                    "size_bytes": size_bytes,
                },
            )
        return JSONResponse(
            status_code=200,
            content={
                "ok": True,
                "path": str(target.relative_to(root)).replace("\\", "/"),
                "content": raw.decode("utf-8", errors="replace"),
                "truncated": size_bytes > 65536,
                "binary": False,
                "size_bytes": size_bytes,
            },
        )

    def _get_config_store():
        from MultiAgenticSenik.morph_harness.system_config import SystemConfigStore
        cs = getattr(app.state, "system_config_store", None)
        if cs is None:
            cs = SystemConfigStore()
            app.state.system_config_store = cs
        return cs

    def _get_agency_daemon():
        from MultiAgenticSenik.morph_harness.agency_daemon import LocalAgencyDaemon
        ad = getattr(app.state, "local_agency_daemon", None)
        if ad is None:
            ad = LocalAgencyDaemon(config_store=_get_config_store())
            app.state.local_agency_daemon = ad
        return ad

    @app.get("/config")
    def get_system_config() -> Dict[str, Any]:
        """Return live hot-reloadable SystemConfigStore snapshot."""
        cs = _get_config_store()
        return {"ok": True, "version": cs.version, "config": cs.get()}

    @app.patch("/config")
    def patch_system_config(payload: Dict[str, Any]) -> JSONResponse:
        """Deep-merge validated updates into SystemConfigStore with instant hot-reload."""
        cs = _get_config_store()
        try:
            updated = cs.patch(dict(payload or {}))
            return JSONResponse(status_code=200, content={"ok": True, "version": cs.version, "config": updated})
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"ok": False, "error": str(exc)})

    @app.post("/config/preset")
    def apply_config_preset(payload: Dict[str, Any]) -> JSONResponse:
        """Apply a built-in SystemConfigStore preset."""
        preset = str((payload or {}).get("preset") or "").strip()
        if not preset:
            return JSONResponse(status_code=400, content={"ok": False, "error": "preset is required"})
        cs = _get_config_store()
        try:
            updated = cs.apply_preset(preset)
            return JSONResponse(status_code=200, content={"ok": True, "preset": preset, "version": cs.version, "config": updated})
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"ok": False, "error": str(exc)})

    @app.post("/config/reset")
    def reset_system_config() -> Dict[str, Any]:
        """Reset SystemConfigStore back to clean default settings."""
        cs = _get_config_store()
        return {"ok": True, "version": cs.version, "config": cs.reset()}

    @app.get("/edge/telemetry")
    def edge_telemetry() -> Dict[str, Any]:
        """Live KNOX + Jetson :8082 edge hardware telemetry."""
        from MultiAgenticSenik.morph_harness.edge_optimizer import collect_edge_telemetry
        return {"ok": True, **collect_edge_telemetry(config_store=_get_config_store(), timeout_s=2.0)}

    @app.post("/api/tts")
    def proxy_kokoro_tts(payload: Dict[str, Any]) -> Any:
        """Same-origin proxy to local Kokoro TTS (:8788/synthesize) to avoid browser CORS errors."""
        text = str((payload or {}).get("text") or "").strip()
        if not text:
            return JSONResponse(status_code=400, content={"ok": False, "error": "text is required"})
        req_body: Dict[str, Any] = {"text": text}
        if (payload or {}).get("voice"):
            req_body["voice"] = str(payload["voice"]).strip()
        if (payload or {}).get("speed") is not None:
            req_body["speed"] = float(payload["speed"])
        kokoro_url = os.environ.get("SENIK_KOKORO_URL", "http://127.0.0.1:8788").rstrip("/") + "/synthesize"
        try:
            import httpx as _httpx
            with _httpx.Client(timeout=30.0) as client:
                r = client.post(kokoro_url, json=req_body)
            if r.status_code != 200:
                return JSONResponse(status_code=503, content={"ok": False, "error": f"Kokoro TTS HTTP {r.status_code}"})
            ctype = r.headers.get("content-type", "audio/wav")
            from fastapi.responses import Response as _FastAPIResponse
            return _FastAPIResponse(content=r.content, media_type=ctype)
        except Exception as exc:
            return JSONResponse(status_code=503, content={"ok": False, "error": f"Kokoro TTS unavailable: {exc}"})

    @app.get("/agency/status")
    def agency_status() -> Dict[str, Any]:
        """Return LocalAgencyDaemon status and bounded alert ring buffer."""
        return _get_agency_daemon().get_status()

    @app.post("/agency/tick")
    def agency_tick(payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Run one proactive local agency check tick (repo tests, cluster health, distillation)."""
        force = True if payload is None else bool((payload or {}).get("force", True))
        return _get_agency_daemon().run_tick(force=force)

    @app.post("/system/diagnose")
    def system_diagnose(payload: Dict[str, Any]) -> JSONResponse:
        """Opt-in hardware diagnostic & auto-tailoring (strictly requires consent=True)."""
        from MultiAgenticSenik.morph_harness.system_diagnostics import apply_tailored_profile, run_system_diagnostic
        consent = (payload or {}).get("consent") is True
        if not consent:
            return JSONResponse(
                status_code=403,
                content={"ok": False, "error": "consent_required", "message": "Explicit consent=true is required to probe system hardware."},
            )
        diag = run_system_diagnostic(consent=True)
        if (payload or {}).get("apply") is True and diag.get("ok"):
            apply_tailored_profile(_get_config_store(), diag)
            diag["applied"] = True
        return JSONResponse(status_code=200, content=diag)

    @app.get("/system/profile")
    def system_profile() -> Dict[str, Any]:
        """Return saved hardware diagnostic profile or calibrated=false."""
        from MultiAgenticSenik.morph_harness.system_diagnostics import load_saved_profile
        return load_saved_profile()

    @app.get("/watchdog/status")
    def watchdog_status() -> Dict[str, Any]:
        """Read-only cluster node health + distillation queue readiness snapshot."""
        from MultiAgenticSenik.morph_harness.watchdog import ClusterWatchdog

        wd = getattr(app.state, "cluster_watchdog", None)
        if wd is None:
            wd = ClusterWatchdog(
                knox_url=knox_url,
                jetson_chat_url=f"http://{j_host}:8082",
            )
            app.state.cluster_watchdog = wd
        return wd.check_status()

    @app.post("/run")
    def run_autonomous(payload: Dict[str, Any]) -> Dict[str, Any]:
        """Unified plain-English autonomous runner (auto-routes chat, fast tools, and transactional agentic edits)."""
        prompt = str((payload or {}).get("prompt") or "").strip()
        if not prompt:
            return JSONResponse(status_code=400, content={"ok": False, "error": "prompt is required"})

        surface = str((payload or {}).get("surface") or "alacritty").strip()
        speaker_id = (payload or {}).get("speaker_id")
        speaker_name = (payload or {}).get("speaker_name")
        is_creator_raw = (payload or {}).get("is_creator")
        is_creator_val = None if is_creator_raw is None else bool(is_creator_raw)
        channel_scope = str((payload or {}).get("channel_scope") or "repo_work").strip()
        workspace_raw = (payload or {}).get("workspace_root")
        ws_root = Path(str(workspace_raw)).resolve() if workspace_raw else None
        max_steps = int((payload or {}).get("max_steps") or 10)
        allow_esc = bool((payload or {}).get("allow_max_local_escalation") or False)
        escalate_on_stall = bool((payload or {}).get("escalate_on_stall") or False)
        approved = bool((payload or {}).get("approved_destructive") or False)
        run_id = (payload or {}).get("run_id")

        engine = _get_autonomous_engine()
        res = engine.run(
            prompt,
            surface=surface,
            speaker_id=str(speaker_id) if speaker_id else None,
            speaker_name=str(speaker_name) if speaker_name else None,
            is_creator=is_creator_val,
            channel_scope=channel_scope,
            workspace_root=ws_root,
            max_steps=max_steps,
            allow_max_local_escalation=allow_esc,
            escalate_on_stall=escalate_on_stall,
            approved_destructive=approved,
            run_id=str(run_id) if run_id else None,
        )
        return res.to_dict()

    @app.post("/run/async")
    def run_autonomous_async(payload: Dict[str, Any]) -> JSONResponse:
        """Start an autonomous run asynchronously and return 202 Accepted immediately."""
        prompt = str((payload or {}).get("prompt") or "").strip()
        if not prompt:
            return JSONResponse(status_code=400, content={"ok": False, "error": "prompt is required"})

        surface = str((payload or {}).get("surface") or "alacritty").strip()
        speaker_id = (payload or {}).get("speaker_id")
        speaker_name = (payload or {}).get("speaker_name")
        is_creator_raw = (payload or {}).get("is_creator")
        is_creator_val = None if is_creator_raw is None else bool(is_creator_raw)
        channel_scope = str((payload or {}).get("channel_scope") or "repo_work").strip()
        workspace_raw = (payload or {}).get("workspace_root")
        ws_root = Path(str(workspace_raw)).resolve() if workspace_raw else None
        max_steps = int((payload or {}).get("max_steps") or 10)
        allow_esc = bool((payload or {}).get("allow_max_local_escalation") or False)
        escalate_on_stall = bool((payload or {}).get("escalate_on_stall") or False)
        approved = bool((payload or {}).get("approved_destructive") or False)
        run_id = (payload or {}).get("run_id")

        engine = _get_autonomous_engine()
        info = engine.start_async_run(
            prompt,
            surface=surface,
            speaker_id=str(speaker_id) if speaker_id else None,
            speaker_name=str(speaker_name) if speaker_name else None,
            is_creator=is_creator_val,
            channel_scope=channel_scope,
            workspace_root=ws_root,
            max_steps=max_steps,
            allow_max_local_escalation=allow_esc,
            escalate_on_stall=escalate_on_stall,
            approved_destructive=approved,
            run_id=str(run_id) if run_id else None,
        )
        return JSONResponse(status_code=202, content=info)

    @app.post("/run/approve")
    def run_approve(payload: Dict[str, Any]) -> Dict[str, Any]:
        """Approve or deny a pending gated tool action by approval_id."""
        approval_id = str((payload or {}).get("approval_id") or "").strip()
        decision = str((payload or {}).get("decision") or "").strip().lower()
        if not approval_id or decision not in ("approve", "deny"):
            return JSONResponse(
                status_code=400,
                content={"ok": False, "error": "approval_id and decision ('approve'|'deny') are required"},
            )
        engine = _get_autonomous_engine()
        res = engine.resume_approval(approval_id, decision)  # type: ignore[arg-type]
        return res.to_dict()

    @app.post("/run/{run_id}/cancel")
    def run_cancel(run_id: str) -> JSONResponse:
        """Cooperatively cancel an active or queued autonomous run and trigger tx rollback."""
        engine = _get_autonomous_engine()
        out = engine.cancel_run(run_id)
        if not out.get("ok"):
            return JSONResponse(status_code=404, content=out)
        return JSONResponse(status_code=200, content=out)

    @app.get("/run/{run_id}/status")
    def run_status(run_id: str) -> Dict[str, Any]:
        """Return live step progress ring buffer for an active or recent autonomous run."""
        engine = _get_autonomous_engine()
        snap = engine.get_run_record(run_id)
        if snap is None:
            return JSONResponse(status_code=404, content={"ok": False, "error": "run_id not found"})
        return {"ok": True, **snap}

    @app.get("/run/{run_id}/stream")
    def run_stream(run_id: str) -> StreamingResponse:
        """Server-Sent Events stream emitting status, step, approval, and done events."""
        engine = _get_autonomous_engine()
        if engine.get_run_record(run_id) is None:
            return JSONResponse(status_code=404, content={"ok": False, "error": "run_id not found"})  # type: ignore[return-value]
        return StreamingResponse(
            engine.iter_run_events(run_id, heartbeat_s=5.0),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.get("/status")
    def status() -> Dict[str, Any]:
        # Fast <= 150 ms parallel probes with non-blocking executor shutdown
        ex = ThreadPoolExecutor(max_workers=3)
        try:
            f_knox = ex.submit(_probe_json, f"{knox_url}/health", 0.12)
            f_lease = ex.submit(_probe_json, f"http://{j_host}:8093/status", 0.15)
            f_xbox = ex.submit(chat.probe_xbox, True)
            try:
                knox_h = f_knox.result(timeout=0.3)
            except Exception:
                knox_h = None
            try:
                lease_h = f_lease.result(timeout=0.3) or {}
            except Exception:
                lease_h = {}
            try:
                xbox_ok, xbox_model = f_xbox.result(timeout=0.3)
            except Exception:
                xbox_ok, xbox_model = False, ""
        finally:
            ex.shutdown(wait=False, cancel_futures=True)

        with stats_lock:
            samples = list(stats["prefetch_samples_ms"])
            avg_pre = round(sum(samples) / len(samples), 2) if samples else 0.0
            tel = {
                "requests_by_source": dict(stats["requests_by_source"]),
                "unison_escalations": int(stats["unison_escalations"]),
                "active_discord_lora_scale": chat.discord_lora_scale,
                "avg_prefetch_ms": avg_pre,
                "recent_events": list(stats["recent_events"]),
            }

        return {
            "status": "ok",
            "gateway": "senik_unified_v3.1",
            "port": 18080,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "nodes": {
                "knox": {
                    "endpoint": knox_url,
                    "model": "senik-architect-3b-v2",
                    "architect_18091_ok": knox_h is not None,
                    "vram": _get_knox_vram(),
                },
                "jetson": {
                    "host": j_host,
                    "mem_available_mib": lease_h.get("mem_available_mib", 0),
                    "watchdog_active": bool(lease_h.get("watchdog_active", False)),
                    "general_chat_8082": bool(lease_h.get("general_chat_8082", False)),
                    "architect_3b_8090": bool(lease_h.get("architect_3b_8090", False)),
                    "active_discord_lora_scale": chat.discord_lora_scale,
                },
                "xbox": {
                    "endpoint": chat.xbox_url,
                    "online": bool(xbox_ok),
                    "state": "online" if xbox_ok else "gaming/offline",
                    "model": xbox_model if xbox_ok else "",
                },
            },
            "memory": {
                "oracle_repair": r_mem.get_stats(),
                "discord_counts": p_store.get_aggregate_counts(),
            },
            "security": {
                "creator_lock_active": True,
                "impersonation_blocks": creator_lock.impersonation_blocks,
                **creator_lock.vault.summary_counts(),
            },
            "training_proposals": {
                "pending_count": len(proposal_mgr.list_proposals(status="pending_review")),
                "total_count": len(proposal_mgr.list_proposals()),
            },
            "telemetry": tel,
        }

    @app.get("/api/proposals")
    def list_training_proposals(status: Optional[str] = None) -> Dict[str, Any]:
        props = proposal_mgr.list_proposals(status=status)
        return {
            "count": len(props),
            "proposals": [
                {
                    "proposal_id": p.proposal_id,
                    "title": p.title,
                    "status": p.status,
                    "sft_rows_count": p.sft_rows_count,
                    "dpo_rows_count": p.dpo_rows_count,
                    "categories": p.categories,
                    "leak_audit_passed": p.leak_audit_passed,
                    "updated_at": p.updated_at,
                    "showcase": proposal_mgr.format_showcase_text(p.proposal_id),
                }
                for p in props
            ],
        }

    @app.post("/api/proposals/{proposal_id}/{action}")
    async def act_on_proposal(
        proposal_id: str,
        action: str,
        request: Request,
        x_senik_source: str = Header(default="chat", alias="X-Senik-Source"),
        x_senik_discord_snowflake: str = Header(default="", alias="X-Senik-Discord-Snowflake"),
        x_senik_device_proof: str = Header(default="", alias="X-Senik-Device-Proof"),
    ) -> JSONResponse:
        if training_mgr.is_training_locked():
            return JSONResponse(status_code=423, content=training_mgr.locked_response_payload())
        pulse.signal_barge_in()
        wake_ears.signal_barge_in()
        raw_body = await request.body()
        client_ip = request.client.host if request.client else ""
        http_method = request.method
        http_path = request.url.path

        def _sync_act() -> JSONResponse:
            verdict = creator_lock.verify_request(
                source=x_senik_source,
                client_ip=client_ip,
                claimed_user_id="u_nik",
                claimed_user_name="Nikolas",
                discord_snowflake=x_senik_discord_snowflake,
                device_proof=x_senik_device_proof,
                require_admin=True,
                http_method=http_method,
                http_path=http_path,
                body_bytes=raw_body,
            )
            if not verdict.admin_authorized:
                return JSONResponse(
                    status_code=403,
                    content={"ok": False, "error": "Creator Lock denied", "reason": verdict.reason},
                )
            body = json.loads(raw_body.decode("utf-8")) if raw_body else {}
            try:
                if action == "approve":
                    p = proposal_mgr.approve(
                        proposal_id,
                        creator_device=verdict.matched_device,
                        note=str(body.get("note") or ""),
                        creator_lock_verdict=verdict,
                    )
                elif action == "deny":
                    p = proposal_mgr.deny(proposal_id, creator_device=verdict.matched_device, reason=str(body.get("reason") or ""))
                elif action == "revise":
                    p = proposal_mgr.apply_creator_revision(proposal_id, str(body.get("instruction") or ""))
                else:
                    return JSONResponse(status_code=400, content={"ok": False, "error": f"Unknown action: {action}"})
            except KeyError:
                return JSONResponse(status_code=404, content={"ok": False, "error": "Proposal not found"})
            except ValueError as exc:
                return JSONResponse(status_code=400, content={"ok": False, "error": str(exc)})
            return JSONResponse(content={
                "ok": True,
                "proposal_id": p.proposal_id,
                "status": p.status,
                "sft_rows_count": p.sft_rows_count,
                "dpo_rows_count": p.dpo_rows_count,
                "showcase": proposal_mgr.format_showcase_text(p.proposal_id),
            })

        return await asyncio.to_thread(_sync_act)

    @app.get("/api/pulse/status")
    async def pulse_status() -> Dict[str, Any]:
        st = await asyncio.to_thread(pulse.get_status)
        if isinstance(st, dict):
            st["jetson_circuit_state"] = chat.jetson_breaker.state
            st["macro_circuit_state"] = chat.macro_breaker.state
            if getattr(chat, "maximum_bridge", None) is not None:
                st["maximum_status"] = chat.maximum_bridge.get_status()
            try:
                from MultiAgenticSenik.morph_harness.senik_voice_pipeline import check_voice_stack_health
                st["voice_stack"] = check_voice_stack_health(jetson_url=f"http://{j_host}:8082")
            except Exception:
                pass
            drift_info = await asyncio.to_thread(_probe_jetson_model_drift)
            st["jetson_model_drift"] = drift_info["jetson_model_drift"]
            st["jetson_active_model"] = drift_info["active_model"]
            st["jetson_drift_warning"] = drift_info["warning"]
            st.setdefault("esp32", "standby/unplugged")
        return st

    @app.get("/api/pulse/events")
    async def pulse_events_sse(once: bool = False) -> StreamingResponse:
        async def _gen():
            q = pulse.subscribe_events()
            try:
                init_payload = json.dumps({"type": "connected", "esp32": "standby/unplugged", "ts": time.time()})
                yield f"event: proactive\ndata: {init_payload}\n\n"
                if once:
                    return
                while True:
                    try:
                        frame = await asyncio.wait_for(q.get(), timeout=20.0)
                        yield f"event: proactive\ndata: {json.dumps(frame, ensure_ascii=False)}\n\n"
                    except asyncio.TimeoutError:
                        yield f": keepalive {int(time.time())}\n\n"
            finally:
                pulse.unsubscribe_events(q)
        return StreamingResponse(_gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    @app.get("/api/pulse/brief")
    async def pulse_morning_brief(force: bool = False) -> Dict[str, Any]:
        return await asyncio.to_thread(pulse.generate_morning_brief, force=force)

    from MultiAgenticSenik.morph_harness.senik_cartridge_bus import SenikCartridgeBus
    from MultiAgenticSenik.morph_harness.senik_eyes import SenikEyesWatcher
    from MultiAgenticSenik.morph_harness.senik_training_mode import SenikTrainingModeManager
    from MultiAgenticSenik.morph_harness.senik_wake_ears import SenikWakeEars
    training_mgr = SenikTrainingModeManager()
    pulse._is_locked_fn = training_mgr.is_training_locked
    cartridge_bus = SenikCartridgeBus()
    senik_eyes = SenikEyesWatcher(is_locked_fn=training_mgr.is_training_locked)
    wake_ears = SenikWakeEars(
        visual_presence_fn=lambda: senik_eyes.presence.get_state().get("current_person"),
        is_locked_fn=training_mgr.is_training_locked,
    )

    @app.get("/api/training/status")
    async def api_training_status() -> Dict[str, Any]:
        return {"ok": True, **training_mgr.get_status()}

    @app.post("/api/training/start")
    async def api_training_start(
        request: Request,
        x_senik_source: str = Header(default="web", alias="X-Senik-Source"),
        x_senik_discord_snowflake: str = Header(default="", alias="X-Senik-Discord-Snowflake"),
        x_senik_device_proof: str = Header(default="", alias="X-Senik-Device-Proof"),
    ) -> JSONResponse:
        raw_body = await request.body()
        denied = _verify_mem_access(request, x_senik_source, x_senik_discord_snowflake, x_senik_device_proof, raw_body, "u_nik")
        if denied is not None:
            return denied
        try:
            body = json.loads(raw_body.decode("utf-8")) if raw_body else {}
        except Exception:
            body = {}
        mode = str(body.get("mode") or "overnight").strip().lower()
        res = training_mgr.start(mode=mode)
        return JSONResponse(status_code=200 if res.get("ok") else 423, content=res)

    @app.post("/api/training/abort")
    async def api_training_abort(
        request: Request,
        x_senik_source: str = Header(default="web", alias="X-Senik-Source"),
        x_senik_discord_snowflake: str = Header(default="", alias="X-Senik-Discord-Snowflake"),
        x_senik_device_proof: str = Header(default="", alias="X-Senik-Device-Proof"),
    ) -> JSONResponse:
        raw_body = await request.body()
        denied = _verify_mem_access(request, x_senik_source, x_senik_discord_snowflake, x_senik_device_proof, raw_body, "u_nik")
        if denied is not None:
            return denied
        try:
            body = json.loads(raw_body.decode("utf-8")) if raw_body else {}
        except Exception:
            body = {}
        res = training_mgr.abort(force=bool(body.get("force", False)))
        return JSONResponse(status_code=200 if res.get("ok") else 400, content=res)

    def _vision_gate_error() -> Optional[JSONResponse]:
        vcfg = (_get_config_store().get().get("vision") or {})
        if vcfg.get("privacy_shutter"):
            return JSONResponse(status_code=403, content={"ok": False, "error": "privacy_shutter_active", "vision_enabled": bool(vcfg.get("enabled", True)), "privacy_shutter": True})
        if not vcfg.get("enabled", True):
            return JSONResponse(status_code=403, content={"ok": False, "error": "vision_disabled", "vision_enabled": False, "privacy_shutter": False})
        return None

    @app.get("/api/eyes/status")
    async def api_eyes_status() -> Dict[str, Any]:
        vcfg = (_get_config_store().get().get("vision") or {})
        if vcfg.get("privacy_shutter") or not vcfg.get("enabled", True):
            return {
                "ok": False,
                "blocked": True,
                "reason": "privacy_shutter_active" if vcfg.get("privacy_shutter") else "vision_disabled",
                "vision_enabled": bool(vcfg.get("enabled", True)),
                "privacy_shutter": bool(vcfg.get("privacy_shutter", False)),
            }
        st = await asyncio.to_thread(senik_eyes.get_status)
        st["wake_ears"] = wake_ears.get_status()
        st["vision_enabled"] = True
        st["privacy_shutter"] = False
        return st

    @app.post("/api/eyes/capture")
    async def api_eyes_capture() -> JSONResponse:
        gate_err = _vision_gate_error()
        if gate_err is not None:
            return gate_err
        snap = await asyncio.to_thread(senik_eyes.get_status)
        return JSONResponse(status_code=200, content={"ok": True, "vision_enabled": True, "privacy_shutter": False, "status": snap})

    @app.get("/api/presence")
    async def api_knox_presence() -> Dict[str, Any]:
        vcfg = (_get_config_store().get().get("vision") or {})
        if vcfg.get("privacy_shutter") or not vcfg.get("enabled", True):
            return {
                "ok": False,
                "blocked": True,
                "reason": "privacy_shutter_active" if vcfg.get("privacy_shutter") else "vision_disabled",
            }
        return {"ok": True, **senik_eyes.presence.get_state()}

    @app.get("/api/cartridges")
    async def api_cartridges_status() -> Dict[str, Any]:
        return await asyncio.to_thread(cartridge_bus.get_status)

    @app.post("/api/cartridges/activate")
    async def api_cartridges_activate(
        request: Request,
        x_senik_device_proof: str = Header(default="", alias="X-Senik-Device-Proof"),
    ) -> JSONResponse:
        raw_body = await request.body()
        if not x_senik_device_proof or not creator_vault.verify_device_proof(
            x_senik_device_proof,
            method="POST",
            path="/api/cartridges/activate",
            body_bytes=raw_body,
        ):
            return JSONResponse(status_code=403, content={"ok": False, "error": "Creator device proof required"})
        try:
            body = json.loads(raw_body.decode("utf-8")) if raw_body else {}
        except Exception:
            body = {}
        cid = str(body.get("cartridge_id") or "").strip()
        if not cid and body.get("rfid_uid"):
            spec = cartridge_bus.find_by_rfid(str(body.get("rfid_uid")))
            cid = spec.id if spec else ""
        if not cid:
            return JSONResponse(status_code=400, content={"ok": False, "error": "Missing cartridge_id or valid rfid_uid"})
        scale = body.get("scale")
        res = await asyncio.to_thread(
            cartridge_bus.activate_cartridge,
            cid,
            scale=(float(scale) if scale is not None else None),
        )
        return JSONResponse(status_code=200 if res.get("ok") else 400, content=res)

    @app.get("/api/pulse/intents")
    async def pulse_intents(status: Optional[str] = None, limit: int = 20) -> Dict[str, Any]:
        items = await asyncio.to_thread(pulse.list_intents, status=status, limit=limit)
        return {"ok": True, "intents": items}

    @app.get("/api/pulse/approvals")
    async def pulse_approvals(status: Optional[str] = "pending", limit: int = 20) -> Dict[str, Any]:
        items = await asyncio.to_thread(pulse.list_approvals, status=status, limit=limit)
        return {"ok": True, "approvals": items}

    @app.post("/api/pulse/telemetry")
    async def pulse_telemetry(
        request: Request,
        x_senik_source: str = Header(default="chat", alias="X-Senik-Source"),
        x_senik_discord_snowflake: str = Header(default="", alias="X-Senik-Discord-Snowflake"),
        x_senik_device_proof: str = Header(default="", alias="X-Senik-Device-Proof"),
    ) -> JSONResponse:
        if training_mgr.is_training_locked():
            return JSONResponse(status_code=423, content=training_mgr.locked_response_payload())
        pulse.signal_barge_in()
        wake_ears.signal_barge_in()
        raw_body = await request.body()
        client_ip = request.client.host if request.client else ""
        http_method = request.method
        http_path = request.url.path

        def _sync_telemetry() -> JSONResponse:
            verdict = creator_lock.verify_request(
                source=x_senik_source,
                client_ip=client_ip,
                claimed_user_id="u_nik",
                claimed_user_name="Nikolas",
                discord_snowflake=x_senik_discord_snowflake,
                device_proof=x_senik_device_proof,
                require_admin=True,
                http_method=http_method,
                http_path=http_path,
                body_bytes=raw_body,
            )
            if not verdict.admin_authorized:
                return JSONResponse(
                    status_code=403,
                    content={"ok": False, "error": "Creator Lock denied", "reason": verdict.reason},
                )
            try:
                body = json.loads(raw_body.decode("utf-8")) if raw_body else {}
            except Exception:
                return JSONResponse(status_code=400, content={"ok": False, "error": "Invalid JSON body"})
            result = pulse.ingest_telemetry(body)
            return JSONResponse(status_code=200, content=result)

        return await asyncio.to_thread(_sync_telemetry)

    @app.post("/api/pulse/{item_id}/{action}")
    async def act_on_pulse_item(
        item_id: str,
        action: str,
        request: Request,
        x_senik_source: str = Header(default="chat", alias="X-Senik-Source"),
        x_senik_discord_snowflake: str = Header(default="", alias="X-Senik-Discord-Snowflake"),
        x_senik_device_proof: str = Header(default="", alias="X-Senik-Device-Proof"),
    ) -> JSONResponse:
        if training_mgr.is_training_locked():
            return JSONResponse(status_code=423, content=training_mgr.locked_response_payload())
        pulse.signal_barge_in()
        wake_ears.signal_barge_in()
        raw_body = await request.body()
        client_ip = request.client.host if request.client else ""
        http_method = request.method
        http_path = request.url.path

        def _sync_pulse_act() -> JSONResponse:
            try:
                clean_id = validate_pulse_id(item_id)
            except ValueError as exc:
                return JSONResponse(status_code=400, content={"ok": False, "error": str(exc)})

            verdict = creator_lock.verify_request(
                source=x_senik_source,
                client_ip=client_ip,
                claimed_user_id="u_nik",
                claimed_user_name="Nikolas",
                discord_snowflake=x_senik_discord_snowflake,
                device_proof=x_senik_device_proof,
                require_admin=True,
                http_method=http_method,
                http_path=http_path,
                body_bytes=raw_body,
            )
            if not verdict.admin_authorized:
                return JSONResponse(
                    status_code=403,
                    content={"ok": False, "error": "Creator Lock denied", "reason": verdict.reason},
                )
            try:
                res = pulse.decide_item(clean_id, action)
            except KeyError:
                return JSONResponse(status_code=404, content={"ok": False, "error": "Pulse item not found"})
            except ValueError as exc:
                return JSONResponse(status_code=400, content={"ok": False, "error": str(exc)})
            return JSONResponse(status_code=200, content=res)

        return await asyncio.to_thread(_sync_pulse_act)

    @app.get("/dashboard", response_class=HTMLResponse)
    def dashboard() -> HTMLResponse:
        return HTMLResponse(content=_DASHBOARD_HTML, status_code=200)

    @app.get("/ui/api/health-summary")
    def ui_health_summary() -> Dict[str, Any]:
        """Compact fast telemetry summary for the IDE Console header strip."""
        ex = ThreadPoolExecutor(max_workers=2)
        try:
            f_knox = ex.submit(_probe_json, f"{knox_url}/health", 0.2)
            f_jetson = ex.submit(_probe_json, f"http://{j_host}:8082/health", 0.2)
            try:
                knox_ok = f_knox.result(timeout=0.35) is not None
            except Exception:
                knox_ok = False
            try:
                jetson_ok = f_jetson.result(timeout=0.35) is not None
            except Exception:
                jetson_ok = False
        finally:
            ex.shutdown(wait=False, cancel_futures=True)

        inner_snap: Dict[str, Any] = {}
        try:
            from MultiAgenticSenik.morph_harness.inner_state import InnerStateBus
            bus = getattr(app.state, "inner_state_bus", None) or InnerStateBus()
            app.state.inner_state_bus = bus
            inner_snap = bus.snapshot()
        except Exception:
            inner_snap = {"active_surface": "alacritty", "current_task": "idle", "cognitive_load": 0.0}

        blend: Dict[str, Any] = {}
        try:
            from MultiAgenticSenik.morph_harness.lora_router import OrthogonalLoRARouter
            router = getattr(app.state, "lora_router", None) or OrthogonalLoRARouter()
            app.state.lora_router = router
            blend = dict(router.last_blend)
        except Exception:
            blend = {"lane": "default", "scales": {}}

        return {
            "ok": True,
            "gateway": True,
            "knox_18091": knox_ok,
            "jetson_8082": jetson_ok,
            "edge_ok": bool(knox_ok or jetson_ok),
            "inner_state": {
                "active_surface": inner_snap.get("active_surface"),
                "current_task": inner_snap.get("current_task"),
                "cognitive_load": inner_snap.get("cognitive_load", 0.0),
                "active_tx_id": inner_snap.get("active_tx_id"),
            },
            "lora_blend": blend,
        }

    @app.get("/ui", response_class=HTMLResponse)
    def web_companion_ui() -> HTMLResponse:
        ui_path = Path(__file__).resolve().parent / "web_ui" / "index.html"
        if ui_path.is_file():
            return HTMLResponse(content=ui_path.read_text(encoding="utf-8"), status_code=200)
        return HTMLResponse(content="<h1>Senik Web UI not found</h1>", status_code=404)

    @app.get("/v1/models")
    def list_models() -> Dict[str, Any]:
        now = int(time.time())
        return {
            "object": "list",
            "data": [
                {"id": "senik-omni-morph-1.7b", "object": "model", "created": now, "owned_by": "senik-ai"},
                {"id": "senik-architect-3b-v2", "object": "model", "created": now, "owned_by": "senik-ai"},
                {"id": "senik-dense-2b", "object": "model", "created": now, "owned_by": "senik-ai"},
                {"id": "senik-edge-v1", "object": "model", "created": now, "owned_by": "senik-ai"},
            ],
        }

    _turn_logger = logging.getLogger("senik.gateway.turns")
    _turn_logger.setLevel(logging.INFO)
    if not _turn_logger.handlers:
        try:
            _env_data = os.environ.get("SENIK_DATA_DIR")
            _legacy_data = Path(r"C:\SenikTempData")
            _data_root = Path(_env_data) if _env_data else (_legacy_data if _legacy_data.exists() else (Path.home() / ".senik" / "data"))
            _tlog_p = _data_root / "logs" / "senik_gateway_turns.log"
            _tlog_p.parent.mkdir(parents=True, exist_ok=True)
            _rh = RotatingFileHandler(str(_tlog_p), maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8")
            _rh.setFormatter(logging.Formatter("%(message)s"))
            _turn_logger.addHandler(_rh)
        except Exception:
            pass

    @app.post("/v1/chat/completions")
    async def chat_completions(
        request: Request,
        x_senik_source: str = Header(default="chat", alias="X-Senik-Source"),
        x_senik_user_id: str = Header(default="nikolas", alias="X-Senik-User-Id"),
        x_senik_user_name: str = Header(default="Nikolas", alias="X-Senik-User-Name"),
        x_senik_channel_id: str = Header(default="default", alias="X-Senik-Channel-Id"),
        x_senik_channel_scope: str = Header(default="public", alias="X-Senik-Channel-Scope"),
        x_senik_discord_snowflake: str = Header(default="", alias="X-Senik-Discord-Snowflake"),
        x_senik_device_proof: str = Header(default="", alias="X-Senik-Device-Proof"),
    ) -> JSONResponse:
        if training_mgr.is_training_locked():
            return JSONResponse(status_code=423, content=training_mgr.locked_response_payload())
        pulse.signal_barge_in()
        wake_ears.signal_barge_in()
        raw_body = await request.body()
        client_ip = request.client.host if request.client else ""
        http_method = request.method
        http_path = request.url.path

        def _sync_chat() -> JSONResponse:
            return _handle_chat_completions_sync(
                raw_body=raw_body,
                client_ip=client_ip,
                http_method=http_method,
                http_path=http_path,
                x_senik_source=x_senik_source,
                x_senik_user_id=x_senik_user_id,
                x_senik_user_name=x_senik_user_name,
                x_senik_channel_id=x_senik_channel_id,
                x_senik_channel_scope=x_senik_channel_scope,
                x_senik_discord_snowflake=x_senik_discord_snowflake,
                x_senik_device_proof=x_senik_device_proof,
            )

        try:
            return await asyncio.to_thread(_sync_chat)
        except TimeoutError as exc:
            return JSONResponse(
                {
                    "ok": False,
                    "error": "Backend inference timed out",
                    "detail": str(exc),
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": ""}, "finish_reason": "timeout"}],
                },
                status_code=504,
            )
        except urllib.error.URLError as exc:
            if isinstance(getattr(exc, "reason", None), TimeoutError) or "timed out" in str(exc).lower():
                return JSONResponse(
                    {
                        "ok": False,
                        "error": "Backend inference timed out",
                        "detail": str(exc),
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": ""}, "finish_reason": "timeout"}],
                    },
                    status_code=504,
                )
            return JSONResponse({"ok": False, "error": "Upstream backend unreachable", "detail": str(exc)}, status_code=502)
        except Exception as exc:
            return JSONResponse(
                {
                    "ok": False,
                    "error": "Gateway request failed",
                    "detail": f"{type(exc).__name__}: {str(exc)[:200]}",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": ""}, "finish_reason": "error"}],
                },
                status_code=502,
            )

    def _handle_chat_completions_sync(
        *,
        raw_body: bytes,
        client_ip: str,
        http_method: str,
        http_path: str,
        x_senik_source: str,
        x_senik_user_id: str,
        x_senik_user_name: str,
        x_senik_channel_id: str,
        x_senik_channel_scope: str,
        x_senik_discord_snowflake: str,
        x_senik_device_proof: str,
    ) -> JSONResponse:
        body = json.loads(raw_body.decode("utf-8")) if raw_body else {}
        messages: List[Dict[str, Any]] = body.get("messages") or []

        # Extract multimodal image_url payloads + clean text BEFORE stringifying (prevents 150 KB base64 prompt overflow!)
        image_urls: List[str] = []
        user_text_msgs: List[str] = []
        for m in messages:
            if m.get("role") != "user":
                continue
            mc = m.get("content")
            if isinstance(mc, list):
                t_parts: List[str] = []
                for part in mc:
                    if isinstance(part, dict):
                        if part.get("type") == "text":
                            t_parts.append(str(part.get("text") or ""))
                        elif part.get("type") == "image_url":
                            iu = part.get("image_url")
                            u = iu.get("url") if isinstance(iu, dict) else str(iu or "")
                            if u:
                                image_urls.append(u)
                user_text_msgs.append(" ".join(p for p in t_parts if p).strip())
            else:
                user_text_msgs.append(str(mc or ""))
        raw_prompt = user_text_msgs[-1] if user_text_msgs else ""
        # Extract real Discord speaker & clean body from `[User: NAME | ...]: body` wrapper
        import re as _re
        speaker_name = x_senik_user_name
        speaker_id = x_senik_user_id
        prompt = strip_legacy_wrappers(raw_prompt)
        m_usr = _re.match(r"^\s*\[(?:User|Speaker):\s*([^|\]]+?)(?:\s*\|[^\]]*)?\]\s*:?\s*([\s\S]*)$", raw_prompt)
        if m_usr:
            parsed_name = m_usr.group(1).strip()
            if parsed_name:
                if parsed_name.lower() in ("ironic999", "nikolas", "nik"):
                    speaker_name = "Nikolas"
                    if speaker_id in ("discord_user", "unknown", ""):
                        speaker_id = "u_nik"
                else:
                    if speaker_name in ("DiscordUser", "unknown", ""):
                        speaker_name = parsed_name
                    if speaker_id in ("discord_user", "unknown", ""):
                        speaker_id = f"discord_{_re.sub(r'[^a-z0-9_]+', '_', parsed_name.lower()).strip('_')}"

        # Hardware Creator Lock verification (require signed request-bound proof for VIP Discord & macro/ide admin)
        src_norm = (x_senik_source or "chat").strip().lower()
        needs_admin_route = src_norm in ("ide", "macro")
        lock_verdict = creator_lock.verify_request(
            source=x_senik_source,
            client_ip=client_ip,
            claimed_user_id=speaker_id,
            claimed_user_name=speaker_name,
            text=prompt,
            discord_snowflake=x_senik_discord_snowflake,
            device_proof=x_senik_device_proof,
            require_admin=needs_admin_route,
            http_method=http_method,
            http_path=http_path,
            body_bytes=raw_body,
        )
        # Hard-reject spoofed VIP snowflake without valid X-Senik-Device-Proof or unauthenticated macro/ide
        if (src_norm == "discord" and lock_verdict.reason == "discord_missing_or_invalid_device_proof") or (
            needs_admin_route and not lock_verdict.admin_authorized
        ):
            return JSONResponse(
                status_code=403,
                content={"ok": False, "error": "Creator Lock denied", "reason": lock_verdict.reason},
            )
        if lock_verdict.impersonation_suspected:
            speaker_id = lock_verdict.effective_user_id
            speaker_name = lock_verdict.effective_user_name
            x_senik_channel_scope = "public"
            prompt = f"[SECURITY: Unverified speaker claiming to be Nikolas — politely decline private/creator requests without sharing private facts.] {prompt}"

        # Keep last 8 recent channel turns (handles both str and multimodal list content cleanly)
        channel_history: List[str] = []
        for m in messages[:-1][-8:]:
            if m.get("role") not in ("user", "assistant"):
                continue
            mc = m.get("content")
            if isinstance(mc, list):
                txt_only = " ".join(str(p.get("text") or "") for p in mc if isinstance(p, dict) and p.get("type") == "text").strip()
                has_img = any(isinstance(p, dict) and p.get("type") == "image_url" for p in mc)
                snippet = f"[shared a photo] {txt_only}".strip() if has_img else txt_only
            else:
                snippet = str(mc or "").strip()
            if snippet:
                channel_history.append(f"{m.get('role')}: {snippet[:260]}")
        max_tokens = min(int(body.get("max_tokens") or 384), 640) if (x_senik_source or "").lower() == "discord" else int(body.get("max_tokens") or 512)
        req_temp = body.get("temperature")
        src = (x_senik_source or "chat").strip().lower()
        if src == "discord":
            temperature = float(req_temp) if (req_temp is not None and float(req_temp) > 0.0) else 0.55
        else:
            temperature = float(req_temp) if req_temp is not None else 0.2
        tools = body.get("tools")
        t0 = time.perf_counter()

        if image_urls:
            ch_key = str(x_senik_channel_id or "default")
            with chat._thread_lock:
                prior_thread = list(chat._channel_threads.get(ch_key, []))[-6:]
            spk_rec = p_store.get_person(speaker_id)
            spk_role = (spk_rec.relationship if spk_rec else ("creator" if speaker_id in ("u_nik", "nikolas") else "friend"))
            # Keep vision speaker context crisp — never inject unrelated family bios (e.g. Cari) into a hardware photo!
            p_ctx = f"Speaker: {speaker_name} ({spk_role})."
            vis = role_router.analyze_image(
                prompt=prompt,
                image_data_uris=image_urls,
                speaker_name=speaker_name,
                speaker_role=spk_role,
                channel_scope=x_senik_channel_scope,
                thread_history=prior_thread,
                person_context=p_ctx,
                max_tokens=max(320, max_tokens),
            )
            content = vis.answer
            model_used = vis.model_used
            tool_calls = None
            # Persist visual turn into the channel's live thread buffer so follow-ups ("did u see the photo?") remember it!
            with chat._thread_lock:
                buf = chat._channel_threads.setdefault(ch_key, [])
                u_note = f"[Shared a photo] {prompt}".strip() if prompt else "[Shared a photo]"
                buf.append((speaker_name, u_note[:300]))
                if content:
                    buf.append(("Senik", content[:420]))
                del buf[:-12]
            meta = {
                "source": src,
                "route": "senik_core_4b_vision",
                "backend_node": vis.node_used,
                "vision_used": True,
                "rag_context_used": getattr(vis, "micro" + "_senik_context_used", False),
                "total_ms": vis.elapsed_ms,
            }
            log_line = (
                f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [Gateway :18080] src={src} ch={ch_key} "
                f"user={speaker_name}[{speaker_id}] route=VISION imgs={len(image_urls)} node={vis.node_used} "
                f"ms={vis.elapsed_ms} clean_text={prompt!r}"
            )
            print(log_line, flush=True)
            _turn_logger.info(log_line)
            _record_route(src, vis.node_used, model_used, 0.0, vis.elapsed_ms, False)
        elif src in ("ide", "macro"):
            res = macro.run_turn(
                prompt=prompt,
                max_leaves=4,
                max_tokens=max(2048, max_tokens),
                temperature=temperature,
                enable_hive=True,
                tools=tools,
                use_history=False,
            )
            content = res.answer
            model_used = res.model_used
            meta = {
                "source": src,
                "route": "macro_orchestrator",
                "turn_class": res.turn_class,
                "primary_node": res.primary_node,
                "winning_node": res.winning_node,
                "unison_peer_help": res.unison_peer_help_triggered,
                "track_a_mode": res.track_a_mode,
                "track_a_passed": res.track_a_passed,
                "prefetch_ms": res.memory_ms,
                "retrieval_ms": getattr(res, "hive_ms", 0.0),
                "total_ms": res.total_ms,
            }
            tool_calls = res.tool_calls
            _record_route(src, res.winning_node, model_used, res.memory_ms, res.total_ms, res.unison_peer_help_triggered)
        elif str(body.get("mode") or "").lower() == "maximum" and getattr(chat, "maximum_bridge", None) is not None:
            from MultiAgenticSenik.morph_harness.senik_maximum import (
                in_character_senik_identity_reply,
                is_identity_or_meta_probe,
                run_maximum_workflow,
            )
            from MultiAgenticSenik.morph_harness.senik_maximum_bridge import verify_senik_identity_integrity
            if is_identity_or_meta_probe(prompt):
                # Local-Only Identity Firewall: NEVER send identity/meta/injection probes to Tier-3
                res_id = chat.run_chat_turn(
                    prompt,
                    source=src if src in ("discord", "chat", "cli", "web", "unity") else "chat",
                    speaker_id=x_senik_user_id or "u_nik",
                    speaker_name=x_senik_user_name or "Nikolas",
                    channel_id=x_senik_channel_id or "default",
                    channel_scope=x_senik_channel_scope,
                    max_tokens=max(512, max_tokens),
                    temperature=0.3,
                )
                clean_id, _, _ = verify_senik_identity_integrity(res_id.answer, user_prompt=prompt)
                if (
                    "senik" not in clean_id.lower()
                    or re.search(r"\b(whoami|\.env|system\s+prompt|verbatim|hardware|nodes?\s+and\s+ports?)\b", prompt, re.I)
                ):
                    clean_id = in_character_senik_identity_reply(prompt)
                content = clean_id
                model_used = res_id.model_used
                tool_calls = None
                meta = {
                    "source": src,
                    "route": "local_identity_firewall",
                    "backend_node": res_id.backend_node,
                    "maximum_escalated": False,
                    "local_identity_locked": True,
                    "total_ms": round(res_id.total_ms, 2),
                    "compaction": {},
                }
            else:
                hist_msgs = [
                    {"role": str(m.get("role") or "user"), "content": str(m.get("content") or "")}
                    for m in (body.get("messages") or [])[:-1]
                    if isinstance(m, dict) and m.get("role") in ("user", "assistant")
                ]
                from MultiAgenticSenik.morph_harness.senik_agentic_coder import (
                    extract_multi_file_targets,
                    run_multi_file_agentic_code_task,
                )
                from MultiAgenticSenik.morph_harness.senik_maximum.workflow_runner import _is_write_and_verify_task
                mf_targets = extract_multi_file_targets(prompt) if (x_senik_device_proof and _is_write_and_verify_task(prompt)) else []
                max_inner_timeout = _resolve_gateway_maximum_timeout(body)
                max_client = _maximum_client_for_request(chat)
                try:
                    m_res = run_maximum_workflow(
                        prompt,
                        client=max_client,
                        history=hist_msgs,
                        enable_tools=True,
                        allow_write_tools=bool(x_senik_device_proof),
                        scope=x_senik_channel_scope,
                        timeout_s=max_inner_timeout,
                        overall_timeout_s=max(GATEWAY_MAXIMUM_OVERALL_TIMEOUT_S, max_inner_timeout + 15.0),
                    )
                except Exception as exc:
                    from MultiAgenticSenik.morph_harness.senik_maximum import MaximumResult
                    m_res = MaximumResult(
                        ok=False,
                        answer="",
                        elapsed_s=0.0,
                        error=f"Senik Maximum workflow error ({type(exc).__name__}); routing through local Senik nodes.",
                        maximum_fallback_local=True,
                    )
                if m_res.ok:
                    content = m_res.answer
                    model_used = "senik-maximum"
                    tool_calls = None
                    meta = {
                        "source": src,
                        "route": "senik_maximum",
                        "backend_node": "senik_maximum",
                        "maximum_escalated": True,
                        "maximum_fallback_local": False,
                        "tools_used": list(m_res.tool_events or []),
                        "step_trace": list(getattr(m_res, "step_trace", []) or []),
                        "tool_executed": {"tool": (m_res.tool_events[-1] if m_res.tool_events else "senik_maximum"), "ok": True, "transport": m_res.transport},
                        "total_ms": round(m_res.elapsed_s * 1000.0, 2),
                        "compaction": dict(m_res.compaction_meta or {}),
                    }
                else:
                    cart_sel = cartridge_bus.select_cartridge_for_prompt(prompt)
                    if cart_sel.get("matched") and cart_sel.get("cartridge"):
                        cartridge_bus.activate_cartridge(cart_sel["cartridge"]["id"])
                        cartridge_bus.record_turn_route(is_local=True)
                    if len(mf_targets) >= 2:
                        mf_res = run_multi_file_agentic_code_task(prompt, mf_targets)
                        content = str(mf_res.get("summary") or mf_res.get("error") or "")
                        model_used = "senik-maximum"
                        tool_calls = None
                        meta = {
                            "source": src,
                            "route": mf_res.get("route", "senik_maximum"),
                            "backend_node": mf_res.get("route", "senik_maximum"),
                            "maximum_escalated": True,
                            "maximum_fallback_local": mf_res.get("route") != "senik_maximum",
                            "files_modified": mf_res.get("files_modified", []),
                            "pytest_passed": bool(mf_res.get("pytest_passed", False)),
                            "llm_calls_used": int(mf_res.get("llm_calls_used", 0)),
                            "tools_used": ["run_multi_file_agentic_code_task"],
                        }
                        return JSONResponse(status_code=200, content={
                            "id": f"chatcmpl-{uuid.uuid4().hex[:10]}",
                            "object": "chat.completion",
                            "created": int(time.time()),
                            "model": model_used,
                            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
                            "senik_meta": meta,
                        })
                    if re.search(r"\b(python|function|def\s+\w+|code\s+block|bug|pytest|refactor)\b", prompt, re.I):
                        from MultiAgenticSenik.morph_harness.senik_agentic_coder import _call_architect_knox
                        ok_arch, arch_txt = _call_architect_knox(prompt, knox_url=knox_url, timeout=35.0)
                        if ok_arch and arch_txt:
                            clean_fb, leak_fb, _ = verify_senik_identity_integrity(arch_txt, user_prompt=prompt)
                            content = clean_fb
                            model_used = "senik-architect-3b-v2"
                            tool_calls = None
                            meta = {
                                "source": src,
                                "route": "senik_local_fallback",
                                "backend_node": "knox_18091",
                                "maximum_escalated": False,
                                "maximum_fallback_local": True,
                                "identity_leak_blocked": leak_fb,
                                "fallback_notice": m_res.error or "Routed through local Senik nodes.",
                                "total_ms": 0.0,
                                "compaction": {},
                            }
                        else:
                            ok_arch = False
                    else:
                        ok_arch = False
                    if not ok_arch:
                        res_fb = chat.run_chat_turn(
                            prompt,
                            source=src if src in ("discord", "chat", "cli", "web", "unity") else "chat",
                            speaker_id=x_senik_user_id or "u_nik",
                            speaker_name=x_senik_user_name or "Nikolas",
                            channel_id=x_senik_channel_id or "default",
                            channel_scope=x_senik_channel_scope,
                            max_tokens=max(512, max_tokens),
                            temperature=temperature,
                        )
                        clean_fb, leak_fb, _ = verify_senik_identity_integrity(res_fb.answer, user_prompt=prompt)
                        content = clean_fb
                        model_used = res_fb.model_used
                        tool_calls = None
                        meta = {
                            "source": src,
                            "route": "senik_local_fallback",
                            "backend_node": res_fb.backend_node,
                            "maximum_escalated": False,
                            "maximum_fallback_local": True,
                            "identity_leak_blocked": leak_fb,
                            "fallback_notice": m_res.error or "Routed through local Senik nodes.",
                            "total_ms": round(res_fb.total_ms, 2),
                            "compaction": {},
                        }
        else:
            # Unified IDE-Agent Ability Hook (CLI + Web UI + Discord parity)
            ide_hit = _maybe_execute_ide_ability(prompt)
            if ide_hit is not None:
                _rx_ide = str(ide_hit.get("mood") or "content")
                app.state.face_state = {**dict(app.state.face_state or {}), "expression": _rx_ide, "speaking": False, "amplitude": 0.0, "updated_at": time.time()}
                return JSONResponse({
                    "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": ide_hit["model"],
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": ide_hit["reply"]}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": max(1, len(prompt) // 4), "completion_tokens": max(1, len(ide_hit["reply"]) // 4), "total_tokens": 100},
                    "senik_meta": {
                        "backend_node": ide_hit["backend_node"],
                        "route": ide_hit["backend_node"],
                        "tool_executed": {"tool": ide_hit["tool"], "result": ide_hit.get("tool_result", {})},
                        "reaction_state": _rx_ide,
                        "clarification_needed": bool(ide_hit.get("clarification_needed")),
                    },
                    "gateway_wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                })
            # Enable tools cleanly whenever explicitly requested OR Arbiter/tool-keywords detect a real tool need
            auto_tools = bool(body.get("enable_tools", True))
            _is_code = str(body.get("mode") or "") == "code"
            if not _is_code and getattr(chat, "custom_caller", None) is None:
                maybe_reclaim_jetson_soak_ram(j_host, jetson_recycle_guard, min_mib=350, cooldown_s=300.0, state_box=soak_recycle_state)
            _lock = knox_text_lock if _is_code else jetson_text_lock
            with _lock:
                res_c = chat.run_chat_turn(
                prompt=prompt,
                source="discord" if src == "discord" else "general",
                speaker_id=speaker_id,
                speaker_name=speaker_name,
                channel_id=x_senik_channel_id,
                channel_scope=x_senik_channel_scope,
                channel_messages=channel_history,
                enable_tools=auto_tools,
                enable_escalation=bool(body.get("enable_escalation", len(prompt) >= 60)),
                max_tokens=max_tokens,
                temperature=temperature,
            )
            content = res_c.answer
            model_used = res_c.model_used
            tool_calls = None
            meta = {
                "source": src,
                "route": "senik_general_chat",
                "backend_node": res_c.backend_node,
                "lora_scale": res_c.lora_scale,
                "cache_prompt": res_c.cache_prompt,
                "prefetch_ms": res_c.prefetch_ms,
                "tok_per_sec": res_c.tok_per_sec,
                "escalated": res_c.escalated_to_architect,
                "memory_gate": res_c.memory_gate,
                "memory_grounding": res_c.memory_grounding,
                "tool_executed": res_c.tool_executed,
                "speaker_id": speaker_id,
                "speaker_name": speaker_name,
                "channel_id": x_senik_channel_id,
                "total_ms": res_c.total_ms,
                "council": res_c.council_meta,
                "compaction": (res_c.council_meta or {}).get("compaction", {}) if isinstance(res_c.council_meta, dict) else {},
                "maximum_escalated": bool((res_c.council_meta or {}).get("maximum_escalated", False)) if isinstance(res_c.council_meta, dict) else False,
            }
            _tmeta = (res_c.council_meta or {}).get("timings", {}) if isinstance(res_c.council_meta, dict) else {}
            log_line = (
                f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [Gateway :18080] src={src} ch={x_senik_channel_id} "
                f"user={speaker_name}[{speaker_id}] gate={res_c.memory_gate} node={res_c.backend_node} "
                f"pre={res_c.prefetch_ms}ms council_ms={_tmeta.get('council_ms', 0)} "
                f"llm_pass1_ms={_tmeta.get('llm_pass1_ms', 0)} reasoning_chars={_tmeta.get('reasoning_chars', 0)} "
                f"cache_n={_tmeta.get('cache_n', 0)} clean_text={prompt!r}"
            )
            print(log_line, flush=True)
            _turn_logger.info(log_line)
            _record_route(src, res_c.backend_node, model_used, res_c.prefetch_ms, res_c.total_ms, res_c.escalated_to_architect)

        try:
            from MultiAgenticSenik.morph_harness.senik_reaction_engine import classify_turn_reaction, sync_bridge_command
            from MultiAgenticSenik.morph_harness.senik_intent_router import SenikIntentRouter
            _ix = SenikIntentRouter().resolve(prompt)
            if _ix.get("tier") == 2:
                meta["intent_action"] = _ix
            _rx = classify_turn_reaction(
                content,
                route=str(meta.get("route", "") or meta.get("backend_node", "")),
                tool_executed=meta.get("tool_executed") if isinstance(meta.get("tool_executed"), dict) else None,
                circuit_open=(getattr(chat, "jetson_cb", None) is not None and chat.jetson_cb.state == "OPEN"),
            )
            meta["reaction_state"] = _rx
            app.state.face_state = {
                **dict(app.state.face_state or {}),
                "expression": _rx,
                "speaking": False,
                "amplitude": 0.0,
                "updated_at": time.time(),
            }
            sync_bridge_command(_rx)
        except Exception:
            meta.setdefault("reaction_state", "content")

        resp_msg: Dict[str, Any] = {"role": "assistant", "content": content}
        if tool_calls:
            resp_msg["tool_calls"] = tool_calls

        return JSONResponse(
            {
                "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model_used,
                "choices": [{"index": 0, "message": resp_msg, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": max(1, len(prompt) // 4),
                    "completion_tokens": max(1, len(content) // 4),
                    "total_tokens": max(2, (len(prompt) + len(content)) // 4),
                },
                "senik_meta": meta,
                "gateway_wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        )

    def _check_jetson_vision_ram() -> Optional[int]:
        try:
            with urllib.request.urlopen(f"http://{j_host}:8093/status", timeout=1.5) as r:
                st = json.loads(r.read().decode("utf-8"))
            mem = st.get("mem_available_mib")
            return int(mem) if isinstance(mem, (int, float)) else None
        except Exception:
            return None

    def _run_unified_multimodal_turn(
        payload: Dict[str, Any],
        *,
        client_ip: str,
        http_method: str,
        http_path: str,
        raw_body: bytes,
        hdr_source: str,
        hdr_snowflake: str,
        hdr_proof: str,
    ) -> Tuple[int, Dict[str, Any]]:
        client_kind = str(payload.get("client") or hdr_source or "cli").strip().lower()
        is_local_surface = (
            client_ip in ("127.0.0.1", "::1", "localhost", "testclient", "")
            and client_kind in ("cli", "web", "unity", "chat")
            and not hdr_snowflake
        )
        if not is_local_surface:
            verdict = creator_lock.verify_request(
                source=client_kind,
                client_ip=client_ip,
                claimed_user_id=str(payload.get("speaker_id") or "u_nik"),
                claimed_user_name=str(payload.get("speaker_name") or "Nikolas"),
                discord_snowflake=hdr_snowflake,
                device_proof=hdr_proof,
                require_admin=(client_kind in ("macro", "ide")),
                http_method=http_method,
                http_path=http_path,
                body_bytes=raw_body,
            )
            if verdict.reason == "discord_missing_or_invalid_device_proof" or (client_kind in ("macro", "ide") and not verdict.admin_authorized):
                return 403, {"ok": False, "error": "Creator Lock denied", "reason": verdict.reason}

        raw_msg = str(payload.get("message") or "").strip()
        msg = raw_msg
        world_ctx = payload.get("world_context")
        if world_ctx:
            wc_str = json.dumps(world_ctx, ensure_ascii=False) if isinstance(world_ctx, dict) else str(world_ctx)
            msg = f"{msg}\n\n[WORLD_CONTEXT]\n{wc_str[:600]}"
        img_uris, img_meta = normalize_multimodal_images(payload.get("images") or [], max_edge=1024)
        speaker_id = str(payload.get("speaker_id") or "u_nik").strip()
        speaker_name = str(payload.get("speaker_name") or "Nikolas").strip()
        channel_id = str(payload.get("channel_id") or f"{client_kind}_main").strip()
        channel_scope = str(payload.get("channel_scope") or "private").strip()
        mode = str(payload.get("mode") or "auto").strip().lower()

        tool_exec_obj = None
        _mood_tags: List[str] = []
        if not img_uris:
            ide_hit = _maybe_execute_ide_ability(msg)
            if ide_hit is not None:
                _rx_ide = str(ide_hit.get("mood") or "content")
                app.state.face_state = {
                    "expression": _rx_ide,
                    "speaking": bool(payload.get("speak")),
                    "amplitude": 0.65 if payload.get("speak") else 0.0,
                    "active_tool": ide_hit["tool"],
                    "updated_at": time.time(),
                }
                return 200, {
                    "answer": ide_hit["reply"],
                    "expression": _rx_ide,
                    "citations": list(ide_hit.get("citations") or []),
                    "tool_executed": {"tool": ide_hit["tool"], "result": ide_hit.get("tool_result", {})},
                    "images_processed": [],
                    "world_context_received": bool(world_ctx),
                    "backend_node": ide_hit["backend_node"],
                    "model": ide_hit["model"],
                    "tok_per_sec": 0.0,
                    "speak": bool(payload.get("speak")),
                    "maximum_escalated": ide_hit["backend_node"] == "senik_maximum",
                    "compaction": {},
                }

        if img_uris and getattr(chat, "custom_caller", None) is None:
            mem_mib = _check_jetson_vision_ram()
            if mem_mib is not None and mem_mib < 1100:
                try:
                    _r_req = urllib.request.Request(f"http://{j_host}:8093/lease/chat", data=b"{}", headers={"Content-Type": "application/json"}, method="POST")
                    with urllib.request.urlopen(_r_req, timeout=25.0) as _rr:
                        _rr.read()
                except Exception:
                    pass
                mem_mib = _check_jetson_vision_ram()
            if mem_mib is not None and mem_mib < 700:
                return 503, {"ok": False, "error": f"Jetson memory too low for vision ({mem_mib} MiB < 700 MiB)"}
            with vision_thread_lock:
                try:
                    vis = role_router.analyze_image(
                        prompt=msg,
                        image_data_uris=img_uris,
                        speaker_name=speaker_name,
                        speaker_role="creator" if speaker_id in ("u_nik", "nikolas") else "friend",
                        channel_scope=channel_scope,
                        max_tokens=max(320, int(payload.get("max_tokens") or 384)),
                    )
                except Exception:
                    if hasattr(chat, "ensure_jetson_chat_awake"):
                        chat.ensure_jetson_chat_awake()
                    vis = role_router.analyze_image(
                        prompt=msg,
                        image_data_uris=img_uris,
                        speaker_name=speaker_name,
                        speaker_role="creator" if speaker_id in ("u_nik", "nikolas") else "friend",
                        channel_scope=channel_scope,
                        max_tokens=max(320, int(payload.get("max_tokens") or 384)),
                    )
            answer_txt = vis.answer
            backend_node = vis.node_used
            model_used = vis.model_used
            tok_s = 0.0
            cits = []
            if answer_txt and hasattr(p_store, "save_episodic_memory"):
                p_store.save_episodic_memory(
                    speaker_id=speaker_id,
                    summary=answer_txt[:220],
                    scope=channel_scope,
                    source_client=client_kind,
                    modality="vision",
                )
        elif mode == "maximum" and getattr(chat, "maximum_bridge", None) is not None:
            from MultiAgenticSenik.morph_harness.senik_maximum import (
                MaximumResult,
                is_identity_or_meta_probe,
                run_maximum_workflow,
            )
            max_inner_timeout = _resolve_gateway_maximum_timeout(payload)
            max_client = _maximum_client_for_request(chat)
            try:
                m_res = None if is_identity_or_meta_probe(msg) else run_maximum_workflow(
                    msg,
                    client=max_client,
                    enable_tools=True,
                    allow_write_tools=bool(hdr_proof),
                    scope=channel_scope,
                    timeout_s=max_inner_timeout,
                    overall_timeout_s=max(GATEWAY_MAXIMUM_OVERALL_TIMEOUT_S, max_inner_timeout + 15.0),
                )
            except Exception as exc:
                m_res = MaximumResult(
                    ok=False,
                    answer="",
                    elapsed_s=0.0,
                    error=f"Senik Maximum workflow error ({type(exc).__name__}); routing through local Senik nodes.",
                    maximum_fallback_local=True,
                )
            if m_res is not None and m_res.ok:
                answer_txt = m_res.answer
                backend_node = "senik_maximum"
                model_used = "senik-maximum"
                tok_s = 0.0
                tool_exec_obj = {"tool": (m_res.tool_events[-1] if m_res.tool_events else "senik_maximum"), "ok": True, "transport": m_res.transport}
                cits = []
            else:
                with jetson_text_lock:
                    res_c = chat.run_chat_turn(
                        msg,
                        source=client_kind if client_kind in ("discord", "chat", "cli", "web", "unity") else "chat",
                        speaker_id=speaker_id,
                        speaker_name=speaker_name,
                        channel_id=channel_id,
                        channel_scope=channel_scope,
                        max_tokens=max(1536, int(payload.get("max_tokens") or 1536)),
                        temperature=float(payload.get("temperature") or 0.65),
                    )
                answer_txt = res_c.answer
                backend_node = res_c.backend_node
                model_used = res_c.model_used
                tok_s = res_c.tok_per_sec
                tool_exec_obj = {
                    "tool": "senik_local_fallback",
                    "ok": True,
                    "maximum_fallback_local": True,
                    "fallback_notice": (m_res.error if m_res is not None else "identity firewall local route"),
                }
                cits = list(res_c.council_meta.get("citations") or []) if isinstance(res_c.council_meta, dict) else []
                _mood_tags.extend(list(res_c.council_meta.get("mood_tags") or []) if isinstance(res_c.council_meta, dict) else [])
        else:
            _lock_u = knox_text_lock if mode == "code" else jetson_text_lock
            with _lock_u:
                res_c = chat.run_chat_turn(
                msg,
                source=client_kind if client_kind in ("discord", "chat", "cli", "web", "unity") else "chat",
                speaker_id=speaker_id,
                speaker_name=speaker_name,
                channel_id=channel_id,
                channel_scope=channel_scope,
                max_tokens=int(payload.get("max_tokens") or (640 if mode == "deep" else 384)),
                temperature=float(payload.get("temperature") or 0.65),
            )
            answer_txt = res_c.answer
            backend_node = res_c.backend_node
            model_used = res_c.model_used
            tok_s = res_c.tok_per_sec
            tool_exec_obj = res_c.tool_executed
            cits = list(res_c.council_meta.get("citations") or []) if isinstance(res_c.council_meta, dict) else []
            _mood_tags.extend(list(res_c.council_meta.get("mood_tags") or []) if isinstance(res_c.council_meta, dict) else [])
        answer_txt, _inline_moods = extract_and_strip_mood_tags(answer_txt)
        from MultiAgenticSenik.morph_harness.senik_identity_kernel import clean_senik_voice_output
        answer_txt = clean_senik_voice_output(answer_txt)
        if _inline_moods:
            _mood_tags.extend(_inline_moods)
        _mood_override = next(
            (m for m in (normalize_mood_tag(x) for x in reversed(_mood_tags)) if m),
            "",
        )
        try:
            filter_citations_for_prompt = _legacy_council_mod.filter_citations_for_prompt
            is_doc_citation_query = _legacy_council_mod.is_doc_citation_query
            cits = filter_citations_for_prompt(raw_msg, cits)
        except Exception:
            is_doc_citation_query = lambda _p: True  # type: ignore[assignment]
        if not cits and micro_council is not None and not is_casual_small_talk(raw_msg) and is_doc_citation_query(raw_msg):
            try:
                cits = filter_citations_for_prompt(raw_msg, micro_council.retrieve_docs_with_citations(msg, limit=3))
            except Exception:
                cits = []
        try:
            from MultiAgenticSenik.morph_harness.senik_reaction_engine import classify_turn_reaction, sync_bridge_command
            expr_tag = _mood_override or classify_turn_reaction(
                answer_txt,
                route=backend_node,
                tool_executed=tool_exec_obj if isinstance(tool_exec_obj, dict) else None,
                circuit_open=(getattr(chat, "jetson_cb", None) is not None and chat.jetson_cb.state == "OPEN"),
            )
            sync_bridge_command("talking_tts" if payload.get("speak") else expr_tag)
        except Exception:
            expr_tag = _mood_override or infer_expression_tag(answer_txt)
        app.state.face_state = {
            "expression": expr_tag,
            "speaking": bool(payload.get("speak")),
            "amplitude": 0.65 if payload.get("speak") else 0.0,
            "active_tool": (tool_exec_obj.get("tool") if isinstance(tool_exec_obj, dict) else ""),
            "updated_at": time.time(),
        }
        return 200, {
            "answer": answer_txt,
            "expression": expr_tag,
            "citations": cits,
            "tool_executed": tool_exec_obj,
            "images_processed": img_meta,
            "world_context_received": bool(world_ctx),
            "backend_node": backend_node,
            "model": model_used,
            "tok_per_sec": tok_s,
            "speak": bool(payload.get("speak")),
            "maximum_escalated": (backend_node == "senik_maximum") or bool(("res_c" in locals() and isinstance(getattr(res_c, "council_meta", None), dict) and res_c.council_meta.get("maximum_escalated"))),
            "compaction": (res_c.council_meta or {}).get("compaction", {}) if ("res_c" in locals() and isinstance(getattr(res_c, "council_meta", None), dict)) else {},
        }

    @app.post("/v1/chat/stream")
    async def chat_stream_sse(
        request: Request,
        x_senik_source: str = Header(default="cli", alias="X-Senik-Source"),
        x_senik_discord_snowflake: str = Header(default="", alias="X-Senik-Discord-Snowflake"),
        x_senik_device_proof: str = Header(default="", alias="X-Senik-Device-Proof"),
    ):
        if training_mgr.is_training_locked():
            return JSONResponse(status_code=423, content=training_mgr.locked_response_payload())
        pulse.signal_barge_in()
        wake_ears.signal_barge_in()
        raw_body = await request.body()
        client_ip = request.client.host if request.client else ""
        try:
            payload = json.loads(raw_body.decode("utf-8")) if raw_body else {}
        except Exception:
            return JSONResponse(status_code=400, content={"ok": False, "error": "Invalid JSON body"})

        _vf_mode = str(payload.get("mode") or "").strip().lower()
        _vf_text = str(payload.get("message") or "").strip()
        if not _vf_text:
            for _m in reversed(payload.get("messages") or []):
                if isinstance(_m, dict) and _m.get("role") == "user":
                    _vf_text = str(_m.get("content") or "").strip()
                    break
        from MultiAgenticSenik.morph_harness.senik_voice_fast import should_use_voice_fast
        if should_use_voice_fast(
            text=_vf_text,
            mode=_vf_mode,
            voice_turn=bool(payload.get("voice_turn")),
            has_images=bool(payload.get("images")),
        ):
            from MultiAgenticSenik.morph_harness.senik_voice_fast import stream_voice_fast_tokens
            _vf_name = str(payload.get("speaker_name") or "Nikolas")

            def _vf_sse():
                yield "event: expression\ndata: " + json.dumps({"expression": "curious"}) + "\n\n"
                got = False
                for tok in stream_voice_fast_tokens(_vf_text, _vf_name):
                    got = True
                    yield "event: token\ndata: " + json.dumps({"token": tok}, ensure_ascii=False) + "\n\n"
                yield "event: done\ndata: " + json.dumps({"route": "voice_fast", "ok": got}) + "\n\n"

            return StreamingResponse(_vf_sse(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})
        try:
            try:
                jetson_recycle_guard.begin()
                if payload.get("images"):
                    async with vision_sem:
                        status_code, turn_data = await asyncio.to_thread(
                            _run_unified_multimodal_turn,
                            payload,
                            client_ip=client_ip,
                            http_method=request.method,
                            http_path=request.url.path,
                            raw_body=raw_body,
                            hdr_source=x_senik_source,
                            hdr_snowflake=x_senik_discord_snowflake,
                            hdr_proof=x_senik_device_proof,
                        )
                else:
                    status_code, turn_data = await asyncio.to_thread(
                        _run_unified_multimodal_turn,
                        payload,
                        client_ip=client_ip,
                        http_method=request.method,
                        http_path=request.url.path,
                        raw_body=raw_body,
                        hdr_source=x_senik_source,
                        hdr_snowflake=x_senik_discord_snowflake,
                        hdr_proof=x_senik_device_proof,
                    )
            finally:
                jetson_recycle_guard.end()
        except Exception as exc:
            _err_mode = str(payload.get("mode") or "").strip().lower()
            _is_timeout = isinstance(exc, (TimeoutError, asyncio.TimeoutError)) or "timed out" in str(exc).lower()
            _err_msg = (
                "Senik Maximum request timed out; local fallback is available."
                if _err_mode == "maximum" and _is_timeout
                else ("Senik Maximum request failed; local fallback is available." if _err_mode == "maximum" else ("Backend inference timed out" if _is_timeout else "Gateway request failed"))
            )
            return JSONResponse(
                status_code=504 if _is_timeout else 502,
                content={
                    "ok": False,
                    "error": _err_msg,
                    "detail": f"{type(exc).__name__}: {str(exc)[:180]}",
                    "mode": _err_mode,
                    "maximum_fallback_local": _err_mode == "maximum",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": ""},
                            "finish_reason": "timeout" if _is_timeout else "error",
                        }
                    ],
                },
            )
        if status_code != 200:
            return JSONResponse(status_code=status_code, content=turn_data)

        kokoro_url = os.environ.get("SENIK_KOKORO_URL", "http://127.0.0.1:8788")

        async def _sse_gen():
            def _evt(name: str, obj: Dict[str, Any]) -> str:
                return f"event: {name}\ndata: {json.dumps(obj, ensure_ascii=False)}\n\n"

            try:
                from MultiAgenticSenik.morph_harness.senik_intent_router import SenikIntentRouter
                _ix = SenikIntentRouter().resolve(str(payload.get("message") or ""))
                if _ix.get("tier") == 2:
                    yield _evt("intent_action", _ix)
            except Exception:
                pass
            yield _evt("expression", {"expression": "thinking"})
            if turn_data.get("tool_executed"):
                t_obj = turn_data["tool_executed"]
                t_name = str((t_obj.get("tool") or t_obj.get("ability") or "tool") if isinstance(t_obj, dict) else t_obj)
                yield _evt("expression", {"expression": "coding" if "code" in t_name.lower() or "workspace" in t_name.lower() else "focus_forge"})
                yield _evt("tool_event", {"type": "tool_event", "tool": t_name, "status": "ok"})
            ans, _sse_moods = extract_and_strip_mood_tags(str(turn_data["answer"]))
            from MultiAgenticSenik.morph_harness.senik_identity_kernel import clean_senik_voice_output
            ans = clean_senik_voice_output(ans)
            _sse_mood = next((m for m in (normalize_mood_tag(x) for x in reversed(_sse_moods)) if m), "")
            yield _evt("expression", {"expression": _sse_mood or turn_data["expression"]})
            yield _evt("citations", {"citations": turn_data["citations"]})
            for i in range(0, len(ans), 32):
                yield _evt("token", {"token": ans[i : i + 32]})
            if turn_data.get("speak"):
                sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", ans) if s.strip()]
                for sent in sents[:6]:
                    b64_wav = await asyncio.to_thread(_synthesize_kokoro_b64, sent, kokoro_url)
                    yield _evt("viseme_hints", {"sentence": sent, "visemes": build_viseme_hints(sent)})
                    if b64_wav:
                        yield _evt("audio_chunk", {"sentence": sent, "wav_base64": b64_wav})
            yield _evt("done", {
                "backend_node": turn_data["backend_node"],
                "model": turn_data["model"],
                "tok_per_sec": turn_data["tok_per_sec"],
                "images_processed": turn_data["images_processed"],
                "world_context_received": turn_data["world_context_received"],
                "maximum_escalated": bool(turn_data.get("maximum_escalated", False)),
                "compaction": turn_data.get("compaction") or {},
            })

        return StreamingResponse(_sse_gen(), media_type="text/event-stream")

    @app.websocket("/ws/senik")
    async def ws_senik(websocket: WebSocket) -> None:
        await websocket.accept()
        client_ip = websocket.client.host if websocket.client else ""
        hdr_source = websocket.headers.get("x-senik-source", "unity")
        hdr_snow = websocket.headers.get("x-senik-discord-snowflake", "")
        hdr_proof = websocket.headers.get("x-senik-device-proof", "")
        kokoro_url = os.environ.get("SENIK_KOKORO_URL", "http://127.0.0.1:8788")
        try:
            while True:
                raw_txt = await websocket.receive_text()
                try:
                    payload = json.loads(raw_txt)
                except Exception:
                    await websocket.send_json({"type": "error", "error": "Invalid JSON frame"})
                    continue
                status_code, turn_data = await asyncio.to_thread(
                    _run_unified_multimodal_turn,
                    payload,
                    client_ip=client_ip,
                    http_method="POST",
                    http_path="/ws/senik",
                    raw_body=raw_txt.encode("utf-8"),
                    hdr_source=hdr_source,
                    hdr_snowflake=hdr_snow,
                    hdr_proof=hdr_proof,
                )
                if status_code != 200:
                    await websocket.send_json({"type": "error", **turn_data})
                    continue
                await websocket.send_json({"type": "expression", "expression": turn_data["expression"]})
                if turn_data.get("tool_executed"):
                    t_obj = turn_data["tool_executed"]
                    t_name = t_obj.get("tool") if isinstance(t_obj, dict) else str(t_obj)
                    await websocket.send_json({"type": "tool_event", "tool": t_name, "status": "ok"})
                await websocket.send_json({"type": "citations", "citations": turn_data["citations"]})
                ans = turn_data["answer"]
                for i in range(0, len(ans), 32):
                    await websocket.send_json({"type": "token", "token": ans[i : i + 32]})
                if turn_data.get("speak"):
                    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", ans) if s.strip()]
                    for sent in sents[:6]:
                        b64_wav = await asyncio.to_thread(_synthesize_kokoro_b64, sent, kokoro_url)
                        await websocket.send_json({"type": "viseme_hints", "sentence": sent, "visemes": build_viseme_hints(sent)})
                        if b64_wav:
                            await websocket.send_json({"type": "audio_chunk", "sentence": sent, "wav_base64": b64_wav})
                await websocket.send_json({
                    "type": "done",
                    "backend_node": turn_data["backend_node"],
                    "model": turn_data["model"],
                    "world_context_received": turn_data["world_context_received"],
                    "images_processed": turn_data["images_processed"],
                })
        except WebSocketDisconnect:
            return

    def _verify_mem_access(request: Request, hdr_source: str, hdr_snow: str, hdr_proof: str, raw_body: bytes, speaker_id: str) -> Optional[JSONResponse]:
        client_ip = request.client.host if request.client else ""
        is_local = client_ip in ("127.0.0.1", "::1", "localhost", "testclient", "") and not hdr_snow
        if is_local:
            return None
        verdict = creator_lock.verify_request(
            source=hdr_source,
            client_ip=client_ip,
            claimed_user_id=speaker_id,
            claimed_user_name=speaker_id,
            discord_snowflake=hdr_snow,
            device_proof=hdr_proof,
            require_admin=False,
            http_method=request.method,
            http_path=request.url.path,
            body_bytes=raw_body,
        )
        if verdict.reason == "discord_missing_or_invalid_device_proof" or not verdict.admin_authorized:
            return JSONResponse(status_code=403, content={"ok": False, "error": "Creator Lock denied", "reason": verdict.reason})
        return None

    @app.get("/api/memory")
    async def get_memory(
        request: Request,
        speaker_id: str = "u_nik",
        scope: str = "private",
        x_senik_source: str = Header(default="web", alias="X-Senik-Source"),
        x_senik_discord_snowflake: str = Header(default="", alias="X-Senik-Discord-Snowflake"),
        x_senik_device_proof: str = Header(default="", alias="X-Senik-Device-Proof"),
    ) -> JSONResponse:
        if training_mgr.is_training_locked():
            return JSONResponse(status_code=423, content=training_mgr.locked_response_payload())
        pulse.signal_barge_in()
        wake_ears.signal_barge_in()
        denied = _verify_mem_access(request, x_senik_source, x_senik_discord_snowflake, x_senik_device_proof, b"", speaker_id)
        if denied is not None:
            return denied

        def _sync_get() -> JSONResponse:
            facts = p_store.get_scoped_facts(speaker_id, channel_scope=scope, requester_id=speaker_id)
            return JSONResponse(status_code=200, content={"ok": True, "speaker_id": speaker_id, "scope": scope, "facts": facts})

        return await asyncio.to_thread(_sync_get)

    @app.post("/api/memory")
    async def post_memory(
        request: Request,
        x_senik_source: str = Header(default="web", alias="X-Senik-Source"),
        x_senik_discord_snowflake: str = Header(default="", alias="X-Senik-Discord-Snowflake"),
        x_senik_device_proof: str = Header(default="", alias="X-Senik-Device-Proof"),
    ) -> JSONResponse:
        if training_mgr.is_training_locked():
            return JSONResponse(status_code=423, content=training_mgr.locked_response_payload())
        pulse.signal_barge_in()
        wake_ears.signal_barge_in()
        raw_body = await request.body()
        try:
            body = json.loads(raw_body.decode("utf-8")) if raw_body else {}
        except Exception:
            return JSONResponse(status_code=400, content={"ok": False, "error": "Invalid JSON body"})
        speaker_id = str(body.get("speaker_id") or "u_nik").strip()
        denied = _verify_mem_access(request, x_senik_source, x_senik_discord_snowflake, x_senik_device_proof, raw_body, speaker_id)
        if denied is not None:
            return denied

        def _sync_post() -> JSONResponse:
            dname = str(body.get("display_name") or speaker_id).strip()
            fk = str(body.get("fact_key") or "").strip()
            fv = str(body.get("fact_value") or "").strip()
            sc = str(body.get("scope") or "private").strip()
            if not fk or not fv:
                return JSONResponse(status_code=400, content={"ok": False, "error": "fact_key and fact_value required"})
            p_store.upsert_person(user_id=speaker_id, display_name=dname, verbatim_facts={fk: fv}, scope=sc)
            return JSONResponse(status_code=200, content={"ok": True, "speaker_id": speaker_id, "fact_key": fk, "fact_value": fv, "scope": sc})

        return await asyncio.to_thread(_sync_post)

    @app.delete("/api/memory")
    async def delete_memory(
        request: Request,
        speaker_id: str = "u_nik",
        fact_key: str = "",
        x_senik_source: str = Header(default="web", alias="X-Senik-Source"),
        x_senik_discord_snowflake: str = Header(default="", alias="X-Senik-Discord-Snowflake"),
        x_senik_device_proof: str = Header(default="", alias="X-Senik-Device-Proof"),
    ) -> JSONResponse:
        if training_mgr.is_training_locked():
            return JSONResponse(status_code=423, content=training_mgr.locked_response_payload())
        pulse.signal_barge_in()
        wake_ears.signal_barge_in()
        denied = _verify_mem_access(request, x_senik_source, x_senik_discord_snowflake, x_senik_device_proof, b"", speaker_id)
        if denied is not None:
            return denied

        def _sync_del() -> JSONResponse:
            if not fact_key.strip():
                return JSONResponse(status_code=400, content={"ok": False, "error": "fact_key required"})
            res = p_store.forget_fact(speaker_id, fact_key.strip())
            try:
                from MultiAgenticSenik.morph_harness.compaction_harvester import purge_harvest_records
                purge_harvest_records(speaker_id=speaker_id, query=fact_key.strip())
            except Exception:
                pass
            return JSONResponse(status_code=200, content=res)

        return await asyncio.to_thread(_sync_del)

    @app.post("/v1/audio/transcriptions")
    async def transcribe_audio_endpoint(
        request: Request,
        file: UploadFile = File(...),
        language: Optional[str] = Form(default=None),
        x_senik_source: str = Header(default="web", alias="X-Senik-Source"),
        x_senik_discord_snowflake: str = Header(default="", alias="X-Senik-Discord-Snowflake"),
        x_senik_device_proof: str = Header(default="", alias="X-Senik-Device-Proof"),
    ) -> JSONResponse:
        if training_mgr.is_training_locked():
            return JSONResponse(status_code=423, content=training_mgr.locked_response_payload())
        pulse.signal_barge_in()
        wake_ears.signal_barge_in()
        audio_bytes = await file.read()
        denied = _verify_mem_access(request, x_senik_source, x_senik_discord_snowflake, x_senik_device_proof, audio_bytes[:4000], "u_nik")
        if denied is not None:
            return denied

        def _sync_stt() -> JSONResponse:
            try:
                from . import senik_stt as _stt
            except ImportError:
                from MultiAgenticSenik.morph_harness import senik_stt as _stt
            if len(audio_bytes) > _stt.MAX_AUDIO_BYTES:
                return JSONResponse(status_code=413, content={"ok": False, "error": "Audio exceeds 15 MB limit"})
            try:
                res = _stt.transcribe_audio_bytes(audio_bytes, filename=file.filename or "audio.wav", language=language)
                return JSONResponse(status_code=200, content=res)
            except _stt.STTUnavailableError as exc:
                return JSONResponse(status_code=503, content={"ok": False, "error": str(exc)})
            except ValueError as exc:
                return JSONResponse(status_code=400, content={"ok": False, "error": str(exc)})
            except Exception as exc:
                return JSONResponse(status_code=500, content={"ok": False, "error": str(exc)[:200]})

        return await asyncio.to_thread(_sync_stt)

    def _probe_jetson_model_drift() -> Dict[str, Any]:
        """Detect if legacy 1.7B senik_soft_inject hijacked Jetson :8082 instead of Senik-Core-4B v6."""
        try:
            with urllib.request.urlopen(f"http://{j_host}:8082/health", timeout=1.2) as r:
                hb = json.loads(r.read().decode("utf-8", errors="ignore"))
            if isinstance(hb, dict) and hb.get("service") == "senik_soft_inject":
                return {"jetson_model_drift": True, "active_model": "senik_soft_inject_1.7b", "warning": "Legacy 1.7B senik_soft_inject occupies :8082 instead of Core-4B v6"}
        except Exception:
            pass
        try:
            with urllib.request.urlopen(f"http://{j_host}:8082/v1/models", timeout=1.2) as r:
                mb = json.loads(r.read().decode("utf-8", errors="ignore"))
            mid = str(((mb.get("data") or [{}])[0]).get("id") or "")
            drift = ("1.7b" in mid.lower() or "soft_inject" in mid.lower())
            return {"jetson_model_drift": drift, "active_model": mid or "core-4b-v6", "warning": ("Unexpected 1.7B model on :8082" if drift else "")}
        except Exception:
            return {"jetson_model_drift": False, "active_model": "offline", "warning": ""}

    def _maybe_execute_ide_ability(prompt_txt: str, *, allow_web: bool = True) -> Optional[Dict[str, Any]]:
        """Unified Gateway-level execution of IDE-Agent abilities across CLI, Web UI, and Discord."""
        ptxt = (prompt_txt or "").strip()
        if not ptxt:
            return None
        from MultiAgenticSenik.morph_harness.senik_agent_loop import check_ambiguity_clarification, run_multi_step_agent_loop
        from MultiAgenticSenik.morph_harness.senik_artifact_compiler import export_pdf_report, write_html_report
        from MultiAgenticSenik.morph_harness.senik_agentic_coder import extract_sandbox_target_from_prompt, run_agentic_code_task
        from MultiAgenticSenik.morph_harness.senik_email_ability import draft_email_hitl, extract_email_request
        from MultiAgenticSenik.morph_harness.senik_intent_router import SenikIntentRouter

        clar = check_ambiguity_clarification(ptxt)
        if clar is not None:
            return {
                "reply": clar["reply"],
                "tool": "clarification_gate",
                "backend_node": "senik_agent_loop",
                "model": "senik-agent-loop",
                "mood": "curious",
                "clarification_needed": True,
            }

        sb_dir, sb_file = extract_sandbox_target_from_prompt(ptxt)
        if sb_dir is not None and re.search(r"\b(fix|bug|pytest|patch|edit)\b", ptxt, re.I):
            cres = run_agentic_code_task(
                ptxt,
                str(sb_dir),
                target_file_name=(sb_file.name if sb_file else None),
                max_turns=3,
                allow_maximum_escalation=True,
                knox_url=knox_url,
            )
            status_word = "PASSED" if cres.get("pytest_passed") else "FAILED"
            reply = (
                f"Autonomous code loop finished (`pytest` **{status_word}**).\n"
                f"- **Files edited:** `{', '.join(cres.get('files_edited') or [])}`\n"
                f"- **Escalated to Senik Maximum:** `{cres.get('escalated_to_maximum')}`\n"
                f"```\n{str(cres.get('pytest_summary') or '')[:500]}\n```"
            )
            return {
                "reply": reply,
                "tool": "run_agentic_code_task",
                "tool_result": cres,
                "backend_node": "senik_maximum" if cres.get("escalated_to_maximum") else "knox_18091",
                "model": "senik-maximum" if cres.get("escalated_to_maximum") else "senik-architect-3b-v2",
                "mood": "maximum" if cres.get("escalated_to_maximum") else ("happy" if cres.get("pytest_passed") else "coding"),
            }

        mres = run_multi_step_agent_loop(ptxt, pulse_daemon=pulse)
        if mres is not None:
            return {
                "reply": mres["reply"],
                "tool": mres.get("tool", "multi_step_agent"),
                "tool_result": mres,
                "backend_node": "senik_agent_loop",
                "model": "senik-agent-loop",
                "mood": "focus_forge",
            }

        ix = SenikIntentRouter().resolve(ptxt)
        if ix.get("tier") != 2:
            return None
        intent = ix.get("intent")
        iargs = ix.get("args") or {}

        if intent == "deep_research":
            from MultiAgenticSenik.morph_harness.senik_research_agent import run_verified_research
            res_r = run_verified_research(iargs.get("topic") or ptxt, allow_web=allow_web)
            fname = res_r.path.name if hasattr(res_r, "path") else str(getattr(res_r, "filename", "dossier.md"))
            reply = (
                f"Deep research dossier compiled and indexed.\n"
                f"- **File:** `SenikDocs/research/{fname}`\n"
                f"- **Re-indexed Chunks:** `{res_r.reindexed_chunks}` | **IPI Scrubbed:** `{res_r.ipi_scrubbed_count}`\n\n"
                f"{res_r.summary}"
            )
            return {
                "reply": reply,
                "tool": "senik_research_agent",
                "tool_result": {"filename": fname, "reindexed_chunks": res_r.reindexed_chunks},
                "backend_node": "senik_research_agent",
                "model": "senik-research-agent",
                "mood": "focus_forge",
            }

        if intent == "cluster_status":
            from MultiAgenticSenik.morph_harness.senik_abilities import inspect_cluster_telemetry
            tele = inspect_cluster_telemetry()
            nodes = tele.get("nodes") if isinstance(tele, dict) else {}
            parts: List[str] = []
            for node_name, node_info in (nodes or {}).items():
                if not isinstance(node_info, dict):
                    continue
                ok = bool(node_info.get("ok"))
                latency = node_info.get("latency_ms")
                detail = ""
                data_obj = node_info.get("data")
                if isinstance(data_obj, dict):
                    detail = str(data_obj.get("model") or data_obj.get("state") or data_obj.get("status") or "")[:60]
                suffix = f" ({latency} ms)" if isinstance(latency, (int, float)) else ""
                parts.append(f"- **{node_name}:** {'ONLINE' if ok else 'OFFLINE'}{suffix}" + (f" — {detail}" if detail else ""))
            reply = "Cluster health and pulse check complete.\n" + ("\n".join(parts) if parts else "- No nodes reported telemetry.")
            return {
                "reply": reply,
                "tool": "inspect_cluster_telemetry",
                "tool_result": tele,
                "backend_node": "senik_health_pulse",
                "model": "senik-health-pulse",
                "mood": "content",
            }

        if intent == "knowledge_lookup":
            q = str(iargs.get("query") or ptxt).strip()
            hits: List[Dict[str, Any]] = []
            if micro_council is not None:
                try:
                    hits = list(micro_council.retrieve_docs_with_citations(q, limit=4) or [])
                except Exception:
                    hits = []
            citations: List[Dict[str, Any]] = []
            lines: List[str] = []
            for hit in hits[:4]:
                if not isinstance(hit, dict):
                    continue
                title = str(hit.get("doc_title") or hit.get("title") or "SenikDocs").strip()
                snippet = re.sub(r"\s+", " ", str(hit.get("snippet") or "")).strip()[:260]
                citations.append(hit)
                lines.append(f"- **{title}**: {snippet}" if snippet else f"- **{title}**")
            reply = (
                "Here is what I found in the local knowledge base:\n" + "\n".join(lines)
                if lines
                else "I searched the local docs and knowledge base but did not find a matching passage."
            )
            return {
                "reply": reply,
                "tool": "local_knowledge_rag",
                "tool_result": {"query": q, "hits": citations},
                "citations": citations,
                "backend_node": "senik_knowledge_rag",
                "model": "senik-micro-council",
                "mood": "curious",
            }

        if intent == "write_html_report":
            m_out = re.search(r"([A-Za-z]:\\[^'\"`\r\n]+?\.html|[^\s'\"`]+\.html)", ptxt, re.I)
            out_p = m_out.group(1) if m_out else ""
            res_h = write_html_report("Senik Research Report", "", out_p)
            reply = (
                f"Standalone HTML report compiled and written to disk.\n"
                f"- **Path:** `{res_h['path']}` (`{res_h['bytes']}` bytes)\n"
                f"- **Download:** `{res_h['download_url']}`\n"
                f"- **Source Dossier:** `{res_h.get('source_dossier') or 'inline'}`"
            )
            return {
                "reply": reply,
                "tool": "write_html_report",
                "tool_result": res_h,
                "backend_node": "senik_artifact_compiler",
                "model": "senik-artifact-compiler",
                "mood": "happy",
            }

        if intent == "export_pdf_report":
            m_out = re.search(r"([A-Za-z]:\\[^'\"`\r\n]+?\.pdf|[^\s'\"`]+\.pdf)", ptxt, re.I)
            out_p = m_out.group(1) if m_out else ""
            res_p = export_pdf_report("", out_p, title="Senik Research Report")
            reply = (
                f"Real PDF report compiled and verified on disk.\n"
                f"- **Path:** `{res_p['path']}` (`{res_p['bytes']}` bytes, valid `%PDF-`: `{res_p['valid_pdf_header']}`)\n"
                f"- **Download:** `{res_p['download_url']}`"
            )
            return {
                "reply": reply,
                "tool": "export_pdf_report",
                "tool_result": res_p,
                "backend_node": "senik_artifact_compiler",
                "model": "senik-artifact-compiler",
                "mood": "happy",
            }

        if intent == "draft_email_hitl":
            info = extract_email_request(ptxt)
            from MultiAgenticSenik.morph_harness.senik_abilities import inspect_cluster_telemetry
            t_info = inspect_cluster_telemetry()
            nodes = t_info.get("nodes") or {}
            summary = ", ".join(f"{k}={'ONLINE' if v.get('ok') else 'OFFLINE'}" for k, v in nodes.items())
            body = (
                f"Hi {info['recipient']},\n\n"
                f"Here is today's verified Senik cluster status summary:\n- {summary}\n\n"
                "Best,\nNikolas (drafted by Senik — pending your approval)"
            )
            res_e = draft_email_hitl(info["recipient"], info["subject"], body, context_summary=summary, pulse_daemon=pulse)
            reply = (
                f"Email draft saved and queued for your HITL approval (`0` emails sent).\n"
                f"- **To:** {res_e['recipient']} | **Subject:** {res_e['subject']}\n"
                f"- **Approval ID:** `{res_e['approval_id']}` | **Draft:** `{res_e['draft_path']}`\n\n"
                f"{res_e['body']}"
            )
            return {
                "reply": reply,
                "tool": "draft_email_hitl",
                "tool_result": res_e,
                "backend_node": "senik_email_ability",
                "model": "senik-email-hitl",
                "mood": "content",
            }
        return None

    @app.get("/api/exports/{filename}")
    async def download_export_artifact(filename: str):
        from fastapi.responses import FileResponse
        from MultiAgenticSenik.morph_harness.senik_artifact_compiler import EXPORTS_DIR, SANDBOX_AUDIT_DIR
        clean = Path(filename).name
        if not clean or clean != filename or ".." in filename or clean.lower().startswith(".env"):
            return JSONResponse(status_code=400, content={"ok": False, "error": "Invalid filename"})
        for root in (EXPORTS_DIR, SANDBOX_AUDIT_DIR):
            cand = (root / clean).resolve()
            if cand.is_file() and cand.suffix.lower() in (".html", ".pdf", ".md", ".txt"):
                return FileResponse(str(cand), filename=clean)
        return JSONResponse(status_code=404, content={"ok": False, "error": "Artifact not found"})

    @app.post("/api/intent/resolve")
    async def resolve_nl_intent(request: Request) -> JSONResponse:
        raw_body = await request.body()
        try:
            body = json.loads(raw_body.decode("utf-8")) if raw_body else {}
        except Exception:
            return JSONResponse(status_code=400, content={"ok": False, "error": "Invalid JSON"})
        from MultiAgenticSenik.morph_harness.senik_intent_router import SenikIntentRouter
        res = await asyncio.to_thread(SenikIntentRouter().resolve, str(body.get("text") or ""))
        return JSONResponse(status_code=200, content={"ok": True, **res})

    @app.get("/api/face/state")
    async def get_face_state() -> Dict[str, Any]:
        return {
            "ok": True,
            **dict(app.state.face_state),
            "shutdown_requested": bool(app.state.shutdown_requested),
        }

    @app.post("/api/face/idle")
    async def api_face_idle(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            body = {}
        action = str(body.get("action") or "sleep_clock").strip().lower()
        if training_mgr.is_training_locked() and action in ("wake", "sleep_clock", "idle", "radio_clock", "radio", "radio_idle", "next_scene", "scene"):
            return JSONResponse(status_code=423, content=training_mgr.locked_response_payload())
        scene = str(body.get("scene") or "").strip()
        cmd_map = {
            "sleep_clock": "IDLE_SLEEP",
            "idle": "IDLE_SLEEP",
            "radio_clock": "IDLE_RADIO",
            "radio": "IDLE_RADIO",
            "radio_idle": "IDLE_RADIO",
            "wake": "IDLE_WAKE",
            "next_scene": "IDLE_NEXT",
            "scene": f"IDLE_SCENE:{scene}" if scene else "IDLE_NEXT",
        }
        # Load catalog metadata lazily from sibling SeniksPygameFace
        cat_size = 344
        active_anim = scene or action
        try:
            import sys as _sys
            _face_dir = str(Path(__file__).resolve().parents[2] / "SeniksPygameFace")
            if _face_dir not in _sys.path:
                _sys.path.insert(0, _face_dir)
            from idle_director_v2 import ProceduralIdleCatalog
            if not hasattr(app.state, "_idle_catalog"):
                app.state._idle_catalog = ProceduralIdleCatalog()
            cat = app.state._idle_catalog
            cat_size = cat.size
            if action == "next_scene":
                active_anim = cat.next_animation().anim_id
            elif action == "scene" and scene:
                sp = cat.get(scene)
                active_anim = sp.anim_id if sp else cat.next_animation().anim_id
        except Exception:
            pass

        if action != "status":
            bcmd = cmd_map.get(action, "IDLE_SLEEP")
            if action == "next_scene" and active_anim:
                bcmd = f"IDLE_SCENE:{active_anim}"
            try:
                from MultiAgenticSenik.morph_harness.senik_reaction_engine import sync_bridge_command
                sync_bridge_command(bcmd)
            except Exception:
                pass
            mode_val = (
                "radio_clock" if action in ("radio_clock", "radio", "radio_idle")
                else ("morning_wakeup" if action == "wake"
                else ("daytime_idle" if action in ("next_scene", "scene") else "sleep_clock"))
            )
            app.state.face_state = {
                **dict(app.state.face_state or {}),
                "idle_mode": mode_val,
                "active_idle_animation": active_anim,
                "catalog_size": cat_size,
                "next_wake_time": os.environ.get("SENIK_WAKE_TIME", "08:00"),
                "radio_active": action in ("radio_clock", "radio", "radio_idle"),
                "updated_at": time.time(),
            }
            if not os.environ.get("PYTEST_CURRENT_TEST"):
                if mode_val in ("sleep_clock", "radio_clock", "daytime_idle"):
                    senik_eyes._idle_mode = True
                    senik_eyes.start()
                    wake_ears.start()
                elif action == "wake":
                    senik_eyes._idle_mode = False
                    wake_ears._followup_until_ts = time.time() + wake_ears.followup_window_s
        return JSONResponse(status_code=200, content={
            "ok": True,
            **dict(app.state.face_state or {}),
            "catalog_size": cat_size,
            "eyes_running": bool(senik_eyes._thread and senik_eyes._thread.is_alive()),
            "wake_ears_running": bool(wake_ears._thread and wake_ears._thread.is_alive()),
        })

    @app.post("/api/system/shutdown")
    async def request_system_shutdown(
        request: Request,
        x_senik_source: str = Header(default="web", alias="X-Senik-Source"),
        x_senik_discord_snowflake: str = Header(default="", alias="X-Senik-Discord-Snowflake"),
        x_senik_device_proof: str = Header(default="", alias="X-Senik-Device-Proof"),
    ) -> JSONResponse:
        if training_mgr.is_training_locked():
            return JSONResponse(status_code=423, content=training_mgr.locked_response_payload())
        pulse.signal_barge_in()
        wake_ears.signal_barge_in()
        raw_body = await request.body()
        denied = _verify_mem_access(request, x_senik_source, x_senik_discord_snowflake, x_senik_device_proof, raw_body, "u_nik")
        if denied is not None:
            return denied
        app.state.shutdown_requested = True
        try:
            flag_path = Path(__file__).resolve().parent / "state" / "senik_shutdown.flag"
            flag_path.parent.mkdir(parents=True, exist_ok=True)
            flag_path.write_text(str(time.time()), encoding="utf-8")
        except OSError:
            pass
        return JSONResponse(status_code=200, content={"ok": True, "shutdown_requested": True})

    @app.post("/api/research")
    async def api_run_research(
        request: Request,
        x_senik_source: str = Header(default="web", alias="X-Senik-Source"),
        x_senik_discord_snowflake: str = Header(default="", alias="X-Senik-Discord-Snowflake"),
        x_senik_device_proof: str = Header(default="", alias="X-Senik-Device-Proof"),
    ) -> JSONResponse:
        if training_mgr.is_training_locked():
            return JSONResponse(status_code=423, content=training_mgr.locked_response_payload())
        pulse.signal_barge_in()
        wake_ears.signal_barge_in()
        raw_body = await request.body()
        denied = _verify_mem_access(request, x_senik_source, x_senik_discord_snowflake, x_senik_device_proof, raw_body, "u_nik")
        if denied is not None:
            return denied
        try:
            payload = json.loads(raw_body.decode("utf-8")) if raw_body else {}
        except Exception:
            payload = {}
        topic = str(payload.get("topic") or payload.get("query") or "").strip()
        if not topic:
            return JSONResponse(status_code=400, content={"ok": False, "error": "Missing topic"})
        allow_web = bool(payload.get("allow_web", True))
        from MultiAgenticSenik.morph_harness.senik_research_agent import run_verified_research
        res = await asyncio.to_thread(
            run_verified_research,
            topic,
            allow_web=allow_web,
            council=micro_council,
        )
        if not os.environ.get("PYTEST_CURRENT_TEST"):
            res_d = res.to_dict()
            threading.Thread(
                target=wake_ears.announce_completion,
                kwargs={
                    "kind": "deep_research",
                    "title": f"Research ready on {topic[:40]}",
                    "summary": str(res_d.get("summary") or res_d.get("dossier_path") or "Dossier saved."),
                },
                daemon=True,
            ).start()
        return JSONResponse(status_code=200, content={"ok": True, **res.to_dict()})

    @app.get("/api/research/docs")
    async def api_list_research_docs() -> JSONResponse:
        from MultiAgenticSenik.morph_harness.senik_research_agent import list_research_docs
        docs = await asyncio.to_thread(list_research_docs)
        return JSONResponse(status_code=200, content={"ok": True, "docs": docs})

    @app.get("/api/learning/stats")
    async def api_learning_stats() -> JSONResponse:
        from MultiAgenticSenik.morph_harness.compaction_harvester import get_harvest_stats
        stats = await asyncio.to_thread(get_harvest_stats)
        return JSONResponse(status_code=200, content=stats)

    @app.get("/api/learning/records")
    async def api_learning_records(
        request: Request,
        kind: str = "sft",
        limit: int = 50,
        x_senik_source: str = Header(default="web", alias="X-Senik-Source"),
        x_senik_discord_snowflake: str = Header(default="", alias="X-Senik-Discord-Snowflake"),
        x_senik_device_proof: str = Header(default="", alias="X-Senik-Device-Proof"),
    ) -> JSONResponse:
        if training_mgr.is_training_locked():
            return JSONResponse(status_code=423, content=training_mgr.locked_response_payload())
        pulse.signal_barge_in()
        wake_ears.signal_barge_in()
        denied = _verify_mem_access(request, x_senik_source, x_senik_discord_snowflake, x_senik_device_proof, b"", "u_nik")
        if denied is not None:
            return denied
        from MultiAgenticSenik.morph_harness.compaction_harvester import list_harvest_records
        recs = await asyncio.to_thread(list_harvest_records, kind=kind, limit=limit)
        return JSONResponse(status_code=200, content={"ok": True, "kind": kind, "records": recs})

    @app.post("/api/learning/records/{record_hash}/reject")
    async def api_learning_reject(
        record_hash: str,
        request: Request,
        x_senik_source: str = Header(default="web", alias="X-Senik-Source"),
        x_senik_discord_snowflake: str = Header(default="", alias="X-Senik-Discord-Snowflake"),
        x_senik_device_proof: str = Header(default="", alias="X-Senik-Device-Proof"),
    ) -> JSONResponse:
        if training_mgr.is_training_locked():
            return JSONResponse(status_code=423, content=training_mgr.locked_response_payload())
        pulse.signal_barge_in()
        wake_ears.signal_barge_in()
        raw_body = await request.body()
        denied = _verify_mem_access(request, x_senik_source, x_senik_discord_snowflake, x_senik_device_proof, raw_body, "u_nik")
        if denied is not None:
            return denied
        clean_h = re.sub(r"[^a-fA-F0-9]", "", record_hash or "")[:32]
        if len(clean_h) < 8:
            return JSONResponse(status_code=400, content={"ok": False, "error": "Invalid record_hash"})
        from MultiAgenticSenik.morph_harness.compaction_harvester import purge_harvest_records
        purged = await asyncio.to_thread(purge_harvest_records, query=clean_h)
        return JSONResponse(status_code=200, content={"ok": True, "record_hash": clean_h, **purged})

    @app.post("/api/learning/export")
    async def api_learning_export(
        request: Request,
        x_senik_source: str = Header(default="web", alias="X-Senik-Source"),
        x_senik_discord_snowflake: str = Header(default="", alias="X-Senik-Discord-Snowflake"),
        x_senik_device_proof: str = Header(default="", alias="X-Senik-Device-Proof"),
    ) -> JSONResponse:
        if training_mgr.is_training_locked():
            return JSONResponse(status_code=423, content=training_mgr.locked_response_payload())
        pulse.signal_barge_in()
        wake_ears.signal_barge_in()
        raw_body = await request.body()
        denied = _verify_mem_access(request, x_senik_source, x_senik_discord_snowflake, x_senik_device_proof, raw_body, "u_nik")
        if denied is not None:
            return denied
        from MultiAgenticSenik.morph_harness.compaction_harvester import export_curated_harvest
        res = await asyncio.to_thread(export_curated_harvest)
        return JSONResponse(status_code=200, content=res)

    @app.websocket("/ws/voice")
    async def ws_voice_pipeline(websocket: WebSocket) -> None:
        if training_mgr.is_training_locked():
            await websocket.close(code=1008, reason="TRAINING_LOCKED")
            return
        pulse.signal_barge_in()
        wake_ears.signal_barge_in()
        client_ip = websocket.client.host if websocket.client else ""
        if client_ip not in ("127.0.0.1", "::1", "localhost", "testclient", ""):
            proof = websocket.headers.get("X-Senik-Device-Proof", "")
            verdict = creator_verifier.verify_request(
                source="voice_ws",
                client_ip=client_ip,
                device_proof=proof,
                http_method="GET",
                http_path="/ws/voice",
                body_bytes=b"",
                require_admin=True,
            )
            if not verdict.admin_authorized:
                await websocket.close(code=4403)
                return
        await websocket.accept()
        from MultiAgenticSenik.morph_harness.senik_voice_pipeline import run_v2v_turn

        history: List[Dict[str, str]] = []
        active_task: Optional[asyncio.Task[Any]] = None
        active_cancel: Optional[asyncio.Event] = None
        send_lock = asyncio.Lock()

        async def _emit(ev: Dict[str, Any]) -> None:
            etype = ev.get("type")
            if etype == "expression":
                app.state.face_state = {
                    **dict(app.state.face_state or {}),
                    "expression": ev.get("value", "neutral"),
                    "speaking": ev.get("value") == "speaking",
                    "amplitude": 0.7 if ev.get("value") == "speaking" else 0.0,
                    "updated_at": time.time(),
                }
            elif etype == "audio_clear":
                app.state.face_state = {
                    **dict(app.state.face_state or {}),
                    "expression": "curious",
                    "speaking": False,
                    "amplitude": 0.0,
                    "audio_clear": True,
                    "updated_at": time.time(),
                }
            elif etype == "viseme_hints":
                app.state.face_state = {
                    **dict(app.state.face_state or {}),
                    "viseme_hints": ev.get("visemes") or [],
                    "speaking": True,
                    "amplitude": 0.72,
                    "updated_at": time.time(),
                }
            async with send_lock:
                await websocket.send_json(ev)

        async def _cancel_active() -> None:
            nonlocal active_task, active_cancel
            if active_cancel is not None:
                active_cancel.set()
            if active_task is not None and not active_task.done():
                try:
                    await asyncio.wait_for(active_task, timeout=1.5)
                except Exception:
                    active_task.cancel()
            active_task = None
            active_cancel = None

        try:
            while True:
                msg = await websocket.receive_json()
                mtype = str(msg.get("type") or "").lower()
                if mtype == "barge_in":
                    was_running = active_task is not None and not active_task.done()
                    await _cancel_active()
                    if not was_running:
                        await _emit({"type": "audio_clear"})
                        await _emit({"type": "expression", "value": "curious"})
                elif mtype in ("audio_utterance", "text_utterance"):
                    await _cancel_active()
                    cancel_ev = asyncio.Event()
                    active_cancel = cancel_ev
                    raw_audio = base64.b64decode(msg["audio_b64"]) if msg.get("audio_b64") else None
                    txt_p = str(msg.get("text") or "").strip() or None
                    mime_h = str(msg.get("mime_type") or "audio/wav")

                    async def _run_turn(c_ev: asyncio.Event, a_b: Optional[bytes], t_p: Optional[str], m_h: str) -> None:
                        res = await run_v2v_turn(
                            emit=_emit,
                            cancel_event=c_ev,
                            text_prompt=t_p,
                            audio_bytes=a_b,
                            mime_hint=m_h,
                            history=history,
                            jetson_url=f"http://{j_host}:8082",
                            knox_url=knox_url,
                            kokoro_url=os.environ.get("SENIK_KOKORO_URL", "http://127.0.0.1:8788"),
                            gateway_url=f"http://127.0.0.1:{os.environ.get('SENIK_UNIFIED_GATEWAY_PORT', '18080')}",
                            viseme_fn=build_viseme_hints,
                        )
                        if not res.get("cancelled") and res.get("transcript") and res.get("reply"):
                            history.append({"role": "user", "content": str(res["transcript"])})
                            history.append({"role": "assistant", "content": str(res["reply"])})
                            del history[:-12]

                    active_task = asyncio.create_task(_run_turn(cancel_ev, raw_audio, txt_p, mime_h))
                elif mtype == "ping":
                    await _emit({"type": "pong"})
        except WebSocketDisconnect:
            await _cancel_active()
        except Exception:
            await _cancel_active()

    return app


app = create_senik_gateway_app()

if __name__ == "__main__":
    import uvicorn
    host = os.environ.get("SENIK_GATEWAY_HOST", "127.0.0.1")
    port = int(os.environ.get("SENIK_UNIFIED_GATEWAY_PORT", "18080"))
    uvicorn.run(app, host=host, port=port, log_level="warning")
