"""
Sophisticated Cyber-Cyan Glassmorphism Web Console for `SenikMorphHarness`
==========================================================================
Exposes a clean FastAPI REST + Interactive Single-Page Web Dashboard (default port 8798):
  - Live 7-Regime Morph Switcher & 3-Qubit Born-Rule Probability Visualizer
  - Interactive Chat / Code / Plan / Multi-Agent Console with Collapsible Thoughts & Tool Traces
  - One-Click PACE + RRSI Self-Evolution Trigger & Full SIM Provenance Timeline
  - Live SKILL.md Studio (view & author new skills) + Pluggable Future Model Hot-Plug Form
  - ReMem FTS5 Memory Explorer & HELIX SFT/DPO Retraining Job Builder
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from MultiAgenticSenik.morph_harness.engine import SenikMorphHarness
from MultiAgenticSenik.morph_harness.model_registry import ModelProfile, ModelTier


class TurnRequest(BaseModel):
    prompt: str
    explicit_regime: Optional[str] = None
    enable_tools: bool = True
    caller_id: str = "web_console"
    session_token: Optional[str] = None


class SkillCreateRequest(BaseModel):
    name: str
    description: str
    instructions: str
    regimes: Optional[List[str]] = None
    triggers: Optional[List[str]] = None


class ModelPlugRequest(BaseModel):
    model_id: str
    display_name: str
    endpoint_url: str
    family: str = "generic_future"
    context_window: int = 16384
    max_tool_tokens_budget: int = 1600


class OverrideRequest(BaseModel):
    regime: Optional[str] = "auto"
    model_id: Optional[str] = "auto"


class PlanRequest(BaseModel):
    goal: str
    use_llm: bool = False


DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>SENIK MORPH HARNESS · Self-Evolving Neural Console</title>
<style>
  :root {
    --bg: #07090e;
    --panel: rgba(14, 19, 30, 0.88);
    --border: rgba(0, 240, 255, 0.24);
    --cyan: #00f0ff;
    --mint: #00ffa3;
    --amber: #ffb800;
    --violet: #bd00ff;
    --pink: #ff2e93;
    --text: #e2e8f0;
    --muted: #94a3b8;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: 'Segoe UI', Inter, system-ui, sans-serif;
    background: radial-gradient(circle at 15% 10%, rgba(0,240,255,0.09), transparent 35%),
                radial-gradient(circle at 85% 85%, rgba(189,0,255,0.09), transparent 35%),
                var(--bg);
    color: var(--text); min-height: 100vh;
  }
  header {
    display: flex; align-items: center; justify-content: space-between;
    padding: 14px 24px; border-bottom: 1px solid var(--border);
    background: rgba(7, 9, 14, 0.92); backdrop-filter: blur(12px);
    position: sticky; top: 0; z-index: 10;
  }
  .brand { display: flex; align-items: center; gap: 12px; }
  .orb {
    width: 14px; height: 14px; border-radius: 50%;
    background: var(--cyan); box-shadow: 0 0 16px var(--cyan);
  }
  .brand h1 { font-size: 1.05rem; letter-spacing: 0.08em; margin: 0; color: var(--cyan); }
  .brand span { font-size: 0.78rem; color: var(--muted); }
  .pills { display: flex; gap: 10px; flex-wrap: wrap; font-size: 0.78rem; }
  .pill {
    padding: 5px 11px; border-radius: 999px; border: 1px solid var(--border);
    background: rgba(0, 240, 255, 0.06); color: var(--text);
  }
  .grid {
    display: grid; grid-template-columns: 340px 1fr 360px; gap: 16px;
    padding: 16px 20px; max-width: 1680px; margin: 0 auto;
  }
  @media (max-width: 1200px) { .grid { grid-template-columns: 1fr; } }
  .card {
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 14px; padding: 15px; display: flex; flex-direction: column; gap: 12px;
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.45);
  }
  .card h2 {
    margin: 0; font-size: 0.86rem; text-transform: uppercase; letter-spacing: 0.09em;
    color: var(--cyan); display: flex; justify-content: space-between; align-items: center;
  }
  .regime-btn {
    padding: 7px 10px; border-radius: 8px; border: 1px solid rgba(255,255,255,0.1);
    background: rgba(255,255,255,0.03); color: var(--text); cursor: pointer;
    font-size: 0.78rem; text-align: left; display: flex; justify-content: space-between;
  }
  .regime-btn.active, .regime-btn:hover { border-color: var(--cyan); background: rgba(0,240,255,0.12); }
  .bar-wrap { display: flex; flex-direction: column; gap: 5px; font-size: 0.74rem; }
  .bar-track { height: 6px; background: rgba(255,255,255,0.07); border-radius: 4px; overflow: hidden; }
  .bar-fill { height: 100%; background: linear-gradient(90deg, var(--cyan), var(--mint)); transition: width 0.35s ease; }
  #chat-log {
    height: 520px; overflow-y: auto; display: flex; flex-direction: column; gap: 12px;
    padding-right: 6px;
  }
  .msg { padding: 12px 14px; border-radius: 12px; line-height: 1.5; font-size: 0.9rem; white-space: pre-wrap; }
  .msg.user { align-self: flex-end; background: rgba(0, 240, 255, 0.13); border: 1px solid rgba(0,240,255,0.35); max-width: 85%; }
  .msg.senik { align-self: flex-start; background: rgba(255,255,255,0.04); border: 1px solid rgba(0,255,163,0.28); width: 100%; }
  .msg-meta { font-size: 0.73rem; color: var(--mint); margin-bottom: 6px; font-family: monospace; }
  .composer { display: flex; gap: 8px; }
  input, textarea, select {
    background: rgba(5, 8, 14, 0.9); border: 1px solid rgba(148,163,184,0.28);
    color: var(--text); border-radius: 9px; padding: 9px 11px; font-size: 0.85rem; width: 100%;
  }
  button.primary {
    background: linear-gradient(135deg, var(--cyan), #00a8ff); color: #041019;
    font-weight: 700; border: none; border-radius: 9px; padding: 9px 16px; cursor: pointer;
  }
  button.secondary {
    background: rgba(0,255,163,0.12); color: var(--mint);
    border: 1px solid rgba(0,255,163,0.38); border-radius: 8px; padding: 7px 12px; cursor: pointer; font-size: 0.8rem;
  }
  pre.mini {
    background: rgba(0,0,0,0.45); border: 1px solid rgba(255,255,255,0.08);
    border-radius: 8px; padding: 9px; font-size: 0.73rem; max-height: 190px; overflow: auto; margin: 0;
  }
</style>
</head>
<body>
<header>
  <div class="brand">
    <div class="orb"></div>
    <div>
      <h1>SENIK MORPH HARNESS</h1>
      <span>7-Regime Omni-Morph · PACE + RRSI · Full SIM · HELIX Co-Evolution</span>
    </div>
  </div>
  <div class="pills" id="top-pills"></div>
</header>

<div class="grid">
  <!-- LEFT COLUMN: Morph Regimes + Born PQC + Models -->
  <div style="display:flex;flex-direction:column;gap:16px;">
    <div class="card">
      <h2><span>◈ Morph Regime Control</span><span id="active-regime-label">AUTO</span></h2>
      <div id="regime-buttons" style="display:flex;flex-direction:column;gap:6px;"></div>
    </div>
    <div class="card">
      <h2><span>⚛ 3-Qubit Born-Rule PQC</span></h2>
      <div id="born-bars" class="bar-wrap">Send a turn to visualize live Born statevector probabilities.</div>
    </div>
    <div class="card">
      <h2><span>🧬 Pluggable Organs</span></h2>
      <div id="models-list" style="display:flex;flex-direction:column;gap:6px;font-size:0.78rem;"></div>
      <details>
        <summary style="cursor:pointer;font-size:0.78rem;color:var(--amber);">+ Hot-Plug Future Model</summary>
        <div style="display:flex;flex-direction:column;gap:6px;margin-top:8px;">
          <input id="pm-id" placeholder="model_id (e.g. senik_next_7b)"/>
          <input id="pm-name" placeholder="Display Name"/>
          <input id="pm-url" placeholder="http://127.0.0.1:18099"/>
          <button class="secondary" onclick="plugModel()">Register Live Organ</button>
        </div>
      </details>
    </div>
  </div>

  <!-- CENTER COLUMN: Morphing Agent Console -->
  <div class="card">
    <h2>
      <span>⚡ Singular Consciousness Stream</span>
      <span style="display:flex;gap:8px;">
        <button class="secondary" onclick="runPlan()">📐 Plan Goal</button>
        <button class="secondary" onclick="runEvolve()">🧬 Evolve Harness (PACE+SIM)</button>
        <button class="secondary" onclick="runRetrain()">🔥 Prepare HELIX Retrain</button>
      </span>
    </h2>
    <div id="chat-log"></div>
    <div class="composer">
      <input id="prompt-in" placeholder="Ask Senik to chat, code, plan, run tools, build a skill, or evolve his harness..." onkeydown="if(event.key==='Enter')sendTurn()"/>
      <button class="primary" onclick="sendTurn()">Send</button>
    </div>
  </div>

  <!-- RIGHT COLUMN: Full SIM + Skills Studio + Telemetry -->
  <div style="display:flex;flex-direction:column;gap:16px;">
    <div class="card">
      <h2><span>📜 Self-Improvement Memory (SIM)</span></h2>
      <pre class="mini" id="sim-box">Loading SIM...</pre>
    </div>
    <div class="card">
      <h2><span>🧩 SKILL.md Studio</span></h2>
      <div id="skills-list" style="font-size:0.78rem;display:flex;flex-direction:column;gap:4px;"></div>
      <details>
        <summary style="cursor:pointer;font-size:0.78rem;color:var(--mint);">+ Author New Skill</summary>
        <div style="display:flex;flex-direction:column;gap:6px;margin-top:8px;">
          <input id="sk-name" placeholder="skill-slug"/>
          <input id="sk-desc" placeholder="Short trigger description"/>
          <textarea id="sk-body" rows="3" placeholder="Step-by-step markdown procedure..."></textarea>
          <button class="secondary" onclick="createSkill()">Save & Hot-Activate Skill</button>
        </div>
      </details>
    </div>
    <div class="card">
      <h2><span>🔧 Deferred Tools & ReMem FTS5</span></h2>
      <pre class="mini" id="tools-box">Loading...</pre>
    </div>
  </div>
</div>

<script>
const REGIMES = ["AUTO","FAST_CHAT","DEEP_CHAT","CODE_SURGEON","PLAN_ARCHITECT","RESEARCH_EXPLORE","SYSTEM_OPS","OMNI_COMPOUND"];
let currentRegime = "AUTO";

async function refreshStatus() {
  const r = await fetch('/api/status');
  const s = await r.json();
  document.getElementById('top-pills').innerHTML = `
    <span class="pill">Core: ${s.core_integrity.intact ? 'SEALED ✓' : 'ALERT'}</span>
    <span class="pill">ReMem FTS5: ${s.memory.total_memories}</span>
    <span class="pill">SIM Rounds: ${s.sim.total_rounds_logged} (${s.sim.accepted_edits} ✓)</span>
    <span class="pill">HELIX: ${s.helix.sft_verified_count} SFT / ${s.helix.dpo_preference_pairs} DPO</span>
    <span class="pill">Skills: ${s.skills.length}</span>
  `;
  const rb = document.getElementById('regime-buttons');
  rb.innerHTML = REGIMES.map(rg => `
    <button class="regime-btn ${currentRegime===rg?'active':''}" onclick="setRegime('${rg}')">
      <span>${rg}</span><span>${currentRegime===rg?'●':''}</span>
    </button>`).join('');

  document.getElementById('models-list').innerHTML = s.models.map(m => `
    <div style="display:flex;justify-content:space-between;padding:4px 0;border-bottom:1px solid rgba(255,255,255,0.05);">
      <span>${m.display_name}</span>
      <span style="color:${m.online?'#00ffa3':'#64748b'}">${m.online?'ONLINE':'STANDBY'}</span>
    </div>`).join('');

  document.getElementById('skills-list').innerHTML = s.skills.map(sk =>
    `<div><b style="color:var(--cyan)">${sk.name}</b> — <span style="color:var(--muted)">${sk.description}</span></div>`
  ).join('');

  document.getElementById('tools-box').textContent =
    `Active (${s.tools.active.length}/${s.tools.all_count}): ${s.tools.active.join(', ')}\\nDeferred Catalog: ${s.tools.all.join(', ')}`;

  const simRes = await fetch('/api/sim');
  const simData = await simRes.json();
  document.getElementById('sim-box').textContent = simData.rendered;
}

async function setRegime(rg) {
  currentRegime = rg;
  document.getElementById('active-regime-label').textContent = rg;
  await fetch('/api/override', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({regime: rg})});
  refreshStatus();
}

function appendMsg(cls, meta, body) {
  const log = document.getElementById('chat-log');
  const d = document.createElement('div');
  d.className = 'msg ' + cls;
  d.innerHTML = (meta ? `<div class="msg-meta">${meta}</div>` : '') + body.replace(/</g,'&lt;');
  log.appendChild(d);
  log.scrollTop = log.scrollHeight;
}

function renderBorn(probs) {
  const entries = Object.entries(probs || {});
  if (!entries.length) return;
  document.getElementById('born-bars').innerHTML = entries.map(([k, v]) => `
    <div>
      <div style="display:flex;justify-content:space-between;"><span>${k}</span><span>${(v*100).toFixed(1)}%</span></div>
      <div class="bar-track"><div class="bar-fill" style="width:${Math.min(100, v*100)}%"></div></div>
    </div>`).join('');
}

async function sendTurn() {
  const inp = document.getElementById('prompt-in');
  const txt = inp.value.trim();
  if (!txt) return;
  inp.value = '';
  appendMsg('user', 'NIKOLAS / USER', txt);
  const r = await fetch('/api/turn', {
    method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({prompt: txt, explicit_regime: currentRegime==='AUTO' ? null : currentRegime})
  });
  const res = await r.json();
  renderBorn(res.born_probabilities);
  const meta = `${res.regime} [${res.omni_morph_branch}] · ${res.model_display_name} · Tools:${res.tool_events.length} · Verified:${res.verifier_passed} · ${res.latency_ms}ms`;
  appendMsg('senik', meta, res.answer);
  refreshStatus();
}

async function runEvolve() {
  const r = await fetch('/api/evolve', {method:'POST'});
  const d = await r.json();
  appendMsg('senik', 'PACE + RRSI SELF-EVOLUTION', JSON.stringify(d, null, 2));
  refreshStatus();
}

async function runPlan() {
  const txt = document.getElementById('prompt-in').value.trim() || 'Design and verify next Senik capability';
  const r = await fetch('/api/plan', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({goal: txt})});
  const d = await r.json();
  appendMsg('senik', `DAG PLANNER · ${d.plan_id}`, JSON.stringify(d.steps, null, 2));
}

async function runRetrain() {
  const r = await fetch('/api/retrain', {method:'POST'});
  const d = await r.json();
  appendMsg('senik', 'HELIX SELF-RETRAINING ORCHESTRATOR', JSON.stringify(d, null, 2));
  refreshStatus();
}

async function createSkill() {
  const name = document.getElementById('sk-name').value.trim();
  const description = document.getElementById('sk-desc').value.trim();
  const instructions = document.getElementById('sk-body').value.trim();
  if (!name || !description || !instructions) return;
  await fetch('/api/skills', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({name, description, instructions})});
  document.getElementById('sk-name').value = '';
  document.getElementById('sk-desc').value = '';
  document.getElementById('sk-body').value = '';
  refreshStatus();
}

async function plugModel() {
  const model_id = document.getElementById('pm-id').value.trim();
  const display_name = document.getElementById('pm-name').value.trim();
  const endpoint_url = document.getElementById('pm-url').value.trim();
  if (!model_id || !display_name || !endpoint_url) return;
  await fetch('/api/models/register', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({model_id, display_name, endpoint_url})});
  refreshStatus();
}

refreshStatus();
</script>
</body>
</html>
"""


def create_morph_web_app(harness: Optional[SenikMorphHarness] = None) -> FastAPI:
    eng = harness or SenikMorphHarness()
    app = FastAPI(title="Senik Morph Harness Console", version="1.0.0")
    app.state.harness = eng

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return DASHBOARD_HTML

    @app.get("/api/status")
    def api_status() -> Dict[str, Any]:
        return eng.status_snapshot()

    @app.get("/api/sim")
    def api_sim() -> Dict[str, Any]:
        return {
            "summary": eng.sim.summary(),
            "rendered": eng.sim.render_full_sim_for_optimizer(),
            "entries": [e.to_dict() for e in eng.sim.entries],
        }

    @app.post("/api/turn")
    def api_turn(req: TurnRequest) -> Dict[str, Any]:
        if not req.prompt.strip():
            raise HTTPException(status_code=400, detail="Prompt must not be empty.")
        res = eng.run_turn(
            prompt=req.prompt,
            explicit_regime=req.explicit_regime,
            caller_id=req.caller_id,
            session_token=req.session_token,
            enable_tools=req.enable_tools,
        )
        return res.to_dict()

    @app.post("/api/override")
    def api_override(req: OverrideRequest) -> Dict[str, Any]:
        try:
            eng.morph.set_override(regime=req.regime, model_id=req.model_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return {
            "ok": True,
            "regime_override": eng.morph.manual_regime_override.value if eng.morph.manual_regime_override else None,
            "model_override": eng.morph.manual_model_override,
        }

    @app.post("/api/plan")
    def api_plan(req: PlanRequest) -> Dict[str, Any]:
        return eng.create_plan(req.goal, use_llm=req.use_llm).to_dict()

    @app.post("/api/evolve")
    def api_evolve() -> Dict[str, Any]:
        return eng.evolve_self()

    @app.post("/api/retrain")
    def api_retrain() -> Dict[str, Any]:
        return eng.retrainer.prepare_flagship_lora_job()

    @app.post("/api/skills")
    def api_create_skill(req: SkillCreateRequest) -> Dict[str, Any]:
        bundle = eng.skills.create_skill(
            name=req.name,
            description=req.description,
            instructions=req.instructions,
            regimes=req.regimes,
            triggers=req.triggers,
        )
        return bundle.to_summary_dict()

    @app.post("/api/models/register")
    def api_register_model(req: ModelPlugRequest) -> Dict[str, Any]:
        from urllib.parse import urlparse
        parsed = urlparse(req.endpoint_url)
        prof = ModelProfile(
            model_id=req.model_id,
            display_name=req.display_name,
            family=req.family,
            tier=ModelTier.CUSTOM,
            endpoint_url=req.endpoint_url,
            host=parsed.hostname or "127.0.0.1",
            port=parsed.port or 80,
            context_window=req.context_window,
            max_tool_tokens_budget=req.max_tool_tokens_budget,
        )
        eng.registry.register_model(prof)
        return {"ok": True, "model": prof.to_public_dict()}

    return app
