"""
Senik Morph Controller — 7-Regime Dynamic Harness Morphing & 3-Qubit Born-Rule PQC
==================================================================================
Mirrors Senik's proprietary SENIK-OMNI-MORPH v3 5-regime neural architecture
(`FAST_TRI`, `BI_HARMONIC`, `DENSE_EXPERT`, `DEEP_LOOP`, `OMNI_ALL`) directly at
the agent-harness layer, dynamically morphing:
  - Active Regime (Chat, Deep Memory/Soul, Code Surgeon, Plan Architect,
    Research Explore, System Ops, Omni Compound Multi-Agent)
  - Optimal Model Organ (from `SenikModelRegistry`, including future plug-in models!)
  - Jetson Specialist LoRA (`localize`, `patch`, `verify`, `terminal`, `multifile`, `melora`)
  - Context Budget, Tool Budget (Jetson 8GB OOM protection!), Reasoning Budget & Temperature
  - Verification Depth (K=0..4 / K=0..6 self-consistency & pre-stop guards)
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from MultiAgenticSenik.morph_harness.model_registry import ModelProfile, SenikModelRegistry


class MorphRegime(str, Enum):
    FAST_CHAT = "FAST_CHAT"                # Omni-Morph: FAST_TRI / BI_HARMONIC
    DEEP_CHAT = "DEEP_CHAT"                # Omni-Morph: BI_HARMONIC (Soul + Episodic Memory)
    CODE_SURGEON = "CODE_SURGEON"          # Omni-Morph: DENSE_EXPERT (Code + AST + Pytest)
    PLAN_ARCHITECT = "PLAN_ARCHITECT"      # Omni-Morph: DEEP_LOOP (DAG Planning + AXIOM Critic)
    RESEARCH_EXPLORE = "RESEARCH_EXPLORE"  # Omni-Morph: DEEP_LOOP (ddgs + Octen + CHRONOS)
    SYSTEM_OPS = "SYSTEM_OPS"              # Omni-Morph: DENSE_EXPERT (Shell + Telemetry + Jetson)
    OMNI_COMPOUND = "OMNI_COMPOUND"        # Omni-Morph: OMNI_ALL (Multi-Lobe Swarm + Vision + Code)


@dataclass(frozen=True)
class MorphProfile:
    regime: MorphRegime
    omni_morph_branch: str  # FAST_TRI | BI_HARMONIC | DENSE_EXPERT | DEEP_LOOP | OMNI_ALL
    lobe_target: str        # CHAT | CODE | EXPLORE | SYSTEM | OMNI
    lora_hint: str          # "" | "patch" | "multifile" | "terminal" | "verify" | "localize"
    context_token_budget: int
    max_output_tokens: int
    temperature: float
    enable_thinking: bool
    reasoning_budget: int
    max_tool_steps: int
    use_pre_stop_verifier: bool
    use_multi_agent: bool
    preferred_models: Tuple[str, ...]
    directive: str
    accent_color: str       # Cyber-Cyan UI palette per morph regime!


MORPH_PROFILES: Dict[MorphRegime, MorphProfile] = {
    MorphRegime.FAST_CHAT: MorphProfile(
        regime=MorphRegime.FAST_CHAT,
        omni_morph_branch="FAST_TRI",
        lobe_target="CHAT",
        lora_hint="",
        context_token_budget=1536,
        max_output_tokens=384,
        temperature=0.45,
        enable_thinking=False,
        reasoning_budget=0,
        max_tool_steps=2,
        use_pre_stop_verifier=False,
        use_multi_agent=False,
        preferred_models=("xsenik_xbox", "jetson_senik_fallback", "omni_morph_1_7b_hybrid", "local_edge_pulse_v2"),
        directive="Fast, warm, direct conversational reply as Senik. Use only quick general-knowledge, file-inspection, command, or query_local_edge tools if needed.",
        accent_color="#00F0FF",
    ),
    MorphRegime.DEEP_CHAT: MorphProfile(
        regime=MorphRegime.DEEP_CHAT,
        omni_morph_branch="BI_HARMONIC",
        lobe_target="CHAT",
        lora_hint="",
        context_token_budget=3584,
        max_output_tokens=1792,
        temperature=0.55,
        enable_thinking=True,
        reasoning_budget=256,
        max_tool_steps=3,
        use_pre_stop_verifier=False,
        use_multi_agent=False,
        preferred_models=("xsenik_xbox", "omni_morph_1_7b_hybrid", "jetson_senik_fallback", "local_edge_pulse_v2"),
        directive="Deep, memory-grounded companion dialogue as Senik. Honor family context, past conversations, and nuance using quick conversational tools only.",
        accent_color="#00FFA3",
    ),
    MorphRegime.CODE_SURGEON: MorphProfile(
        regime=MorphRegime.CODE_SURGEON,
        omni_morph_branch="DENSE_EXPERT",
        lobe_target="CODE",
        lora_hint="patch",
        context_token_budget=8192,
        max_output_tokens=2816,
        temperature=0.12,
        enable_thinking=True,
        reasoning_budget=1024,
        max_tool_steps=8,
        use_pre_stop_verifier=True,
        use_multi_agent=False,
        preferred_models=("senik_architect_3b", "jetson_senik_peer", "omni_morph_2b_dense", "xsenik_xbox", "omni_morph_1_7b_hybrid"),
        directive="Precision engineering & coding mode. Inspect files first, patch cleanly, check AST syntax & tests before finishing.",
        accent_color="#FFB800",
    ),
    MorphRegime.PLAN_ARCHITECT: MorphProfile(
        regime=MorphRegime.PLAN_ARCHITECT,
        omni_morph_branch="DEEP_LOOP",
        lobe_target="CODE",
        lora_hint="localize",
        context_token_budget=8192,
        max_output_tokens=3072,
        temperature=0.22,
        enable_thinking=True,
        reasoning_budget=1536,
        max_tool_steps=6,
        use_pre_stop_verifier=True,
        use_multi_agent=True,
        preferred_models=("senik_architect_3b", "jetson_senik_peer", "omni_morph_2b_dense", "xsenik_xbox", "omni_morph_1_7b_hybrid"),
        directive="Architectural DAG planning mode. Break complex goals into verifiable stages, dependencies, risks, and validation gates.",
        accent_color="#BD00FF",
    ),
    MorphRegime.RESEARCH_EXPLORE: MorphProfile(
        regime=MorphRegime.RESEARCH_EXPLORE,
        omni_morph_branch="DEEP_LOOP",
        lobe_target="EXPLORE",
        lora_hint="",
        context_token_budget=6144,
        max_output_tokens=2304,
        temperature=0.25,
        enable_thinking=True,
        reasoning_budget=768,
        max_tool_steps=6,
        use_pre_stop_verifier=True,
        use_multi_agent=True,
        preferred_models=("mega_senik_18b_a3b", "omni_morph_2b_dense", "omni_morph_1_7b_hybrid", "knox_minicpm5_15b", "local_edge_pulse_v2"),
        directive="Grounded research & synthesis mode. Retrieve live sources via CHRONOS/web search, rank by authority, and cite cleanly.",
        accent_color="#38BDF8",
    ),
    MorphRegime.SYSTEM_OPS: MorphProfile(
        regime=MorphRegime.SYSTEM_OPS,
        omni_morph_branch="DENSE_EXPERT",
        lobe_target="SYSTEM",
        lora_hint="terminal",
        context_token_budget=4096,
        max_output_tokens=1792,
        temperature=0.10,
        enable_thinking=False,
        reasoning_budget=256,
        max_tool_steps=6,
        use_pre_stop_verifier=True,
        use_multi_agent=False,
        preferred_models=("omni_morph_1_7b_hybrid", "mega_senik_18b_a3b", "knox_minicpm5_15b", "omni_morph_2b_dense", "local_edge_pulse_v2"),
        directive="Deterministic CLI, shell, Jetson/hardware telemetry & automation ops. Probe before mutating; report exact exit codes.",
        accent_color="#F97316",
    ),
    MorphRegime.OMNI_COMPOUND: MorphProfile(
        regime=MorphRegime.OMNI_COMPOUND,
        omni_morph_branch="OMNI_ALL",
        lobe_target="OMNI",
        lora_hint="multifile",
        context_token_budget=12288,
        max_output_tokens=3584,
        temperature=0.20,
        enable_thinking=True,
        reasoning_budget=2048,
        max_tool_steps=10,
        use_pre_stop_verifier=True,
        use_multi_agent=True,
        preferred_models=("mega_senik_18b_a3b", "omni_morph_1_7b_hybrid", "omni_morph_2b_dense", "knox_minicpm5_15b", "senik_max_27b"),
        directive="Full Multi-Agentic OMNI_ALL synthesis: coordinate Vision, CHRONOS Research, AXIOM Critic, Memory, and Code Lobes into one cohesive Senik output.",
        accent_color="#FF2E93",
    ),
}


@dataclass
class MorphDecision:
    regime: MorphRegime
    profile: MorphProfile
    selected_model: Optional[ModelProfile]
    born_probabilities: Dict[str, float]
    confidence: float
    effective_context_budget: int
    effective_tool_budget: int
    effective_lora: str
    effective_reasoning_budget: int
    rationale: str
    override_active: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "regime": self.regime.value,
            "omni_morph_branch": self.profile.omni_morph_branch,
            "lobe_target": self.profile.lobe_target,
            "selected_model_id": self.selected_model.model_id if self.selected_model else None,
            "selected_model_name": self.selected_model.display_name if self.selected_model else "NONE",
            "born_probabilities": self.born_probabilities,
            "confidence": self.confidence,
            "effective_context_budget": self.effective_context_budget,
            "effective_tool_budget": self.effective_tool_budget,
            "effective_lora": self.effective_lora,
            "effective_reasoning_budget": self.effective_reasoning_budget,
            "rationale": self.rationale,
            "override_active": self.override_active,
            "accent_color": self.profile.accent_color,
        }


class QuantumBornArbiterLite:
    """Pure-Python 3-Qubit PQC Born-Rule Statevector (zero PyTorch overhead, < 0.3 ms)."""

    # Fixed IBM ibm_kingston QPU phase anchor matching `senik_omni_morph_v3_arch.py`
    _QPU_PHASE_SEED = "ibm_kingston:dc26eadhdvas73bln6og:senik_morph_harness_v1"

    def __init__(self) -> None:
        digest = hashlib.sha256(self._QPU_PHASE_SEED.encode("utf-8")).digest()
        self._phase_bias = [(digest[i] / 255.0 - 0.5) * 0.16 for i in range(6)]

    def evaluate(self, feature_scores: Dict[MorphRegime, float]) -> Tuple[MorphRegime, Dict[str, float], float]:
        regimes = list(MorphRegime)
        best_regime = max(regimes, key=lambda r: feature_scores.get(r, 0.0))
        best_idx = regimes.index(best_regime)  # 0..6 (fits inside 3 qubits = 8 basis states!)
        sorted_scores = sorted(feature_scores.values(), reverse=True)
        margin = (sorted_scores[0] - sorted_scores[1]) if len(sorted_scores) >= 2 else 1.0
        sharpness = min(0.96, 0.72 + 0.24 * min(1.0, margin * 2.5))

        # Encode target 3-bit basis state into Ry/Rz angles on 3 qubits
        re_s = [0.0] * 8
        im_s = [0.0] * 8
        re_s[0] = 1.0

        for q in range(3):
            bit = (best_idx >> q) & 1
            theta = math.pi * (sharpness if bit else (1.0 - sharpness)) + self._phase_bias[q]
            phi = self._phase_bias[q + 3]
            ct, st = math.cos(theta * 0.5), math.sin(theta * 0.5)
            cp, sp = math.cos(phi * 0.5), math.sin(phi * 0.5)
            step = 1 << q

            # Apply Ry(theta)
            r2, i2 = list(re_s), list(im_s)
            for idx in range(8):
                if (idx & step) == 0:
                    j = idx | step
                    r2[idx] = ct * re_s[idx] - st * re_s[j]
                    i2[idx] = ct * im_s[idx] - st * im_s[j]
                    r2[j] = st * re_s[idx] + ct * re_s[j]
                    i2[j] = st * im_s[idx] + ct * im_s[j]
            re_s, im_s = r2, i2

            # Apply Rz(phi)
            r3, i3 = list(re_s), list(im_s)
            for idx in range(8):
                if (idx & step) == 0:
                    r3[idx] = cp * re_s[idx] + sp * im_s[idx]
                    i3[idx] = cp * im_s[idx] - sp * re_s[idx]
                else:
                    r3[idx] = cp * re_s[idx] - sp * im_s[idx]
                    i3[idx] = cp * im_s[idx] + sp * re_s[idx]
            re_s, im_s = r3, i3

        probs_raw = [re_s[i] * re_s[i] + im_s[i] * im_s[i] for i in range(7)]
        total = sum(probs_raw) or 1.0
        born_map = {regimes[i].value: round(probs_raw[i] / total, 4) for i in range(7)}
        dom_prob = born_map[best_regime.value]
        return best_regime, born_map, dom_prob


class SenikMorphController:
    """Routes each turn into the optimal MorphRegime + ModelProfile + Hardware-Safe Budgets."""

    _CODE_RE = re.compile(
        r"\b(python|code|refactor|pytest|unittest|traceback|bug|fix|implement|function|class|"
        r"algorithm|regex|sql|rust|c\+\+|typescript|javascript|diff|patch|syntax|script|repo|module|api|endpoint|"
        r"cache|test_cache)\b|\.py\b",
        re.I,
    )
    _PLAN_RE = re.compile(
        r"\b(plan|architect|architecture|roadmap|design|decompose|milestone|strategy|blueprint|"
        r"migration|step[- ]by[- ]step|dag|workflow|spec|proposal)\b",
        re.I,
    )
    _RESEARCH_RE = re.compile(
        r"\b(research|search|look\s*up|latest|paper|arxiv|compare|benchmark|sources|literature|"
        r"news|verify\s+fact|investigate|web\s+search|citation|history\s+of)\b",
        re.I,
    )
    _SYSOPS_RE = re.compile(
        r"\b(shell|terminal|bash|powershell|command|jetson|vram|ram|gpu|port|daemon|systemd|"
        r"telemetry|health|status|process|docker|ssh|nvpmodel|cpu|disk|kill|restart|retrain|"
        r"evolve[\s_]+harness|evolve\b[^.]{0,40}\bharness|uptime|metrics|monitor|windows|triage|"
        r"fleet|nvidia|vulkan|load)\b",
        re.I,
    )
    _DEEP_CHAT_RE = re.compile(
        r"\b(remember|memory|cari|luna|arisay|family|feel|feeling|story|advice|reflect|philosophy|"
        r"birthday|who\s+are\s+you|soul|journal|late\s+night|stress|tired|personal|conversation)\b",
        re.I,
    )
    _VISION_OR_MEDIA_RE = re.compile(
        r"\b(camera|webcam|screenshot|image|photo|picture|diagram|render|html\s+page|dashboard|"
        r"multi[- ]agent|compound\s+mission|swarm|all\s+lobes)\b",
        re.I,
    )

    def __init__(self, registry: SenikModelRegistry) -> None:
        self.registry = registry
        self.arbiter = QuantumBornArbiterLite()
        self.manual_regime_override: Optional[MorphRegime] = None
        self.manual_model_override: Optional[str] = None

    def set_override(self, regime: Optional[str] = None, model_id: Optional[str] = None) -> None:
        if regime is None or regime.lower() in ("auto", "none", "clear"):
            self.manual_regime_override = None
        else:
            key = regime.strip().upper()
            if key not in MorphRegime.__members__:
                raise ValueError(f"Unknown MorphRegime '{regime}'. Valid: {[r.value for r in MorphRegime]}")
            self.manual_regime_override = MorphRegime[key]

        if model_id is not None:
            if model_id.lower() in ("auto", "none", "clear"):
                self.manual_model_override = None
            else:
                if self.registry.get(model_id) is None:
                    raise ValueError(f"Unknown model_id '{model_id}'.")
                self.manual_model_override = model_id

    def _score_prompt(self, prompt: str, has_image: bool = False) -> Dict[MorphRegime, float]:
        txt = (prompt or "").strip()
        words = txt.split()
        scores: Dict[MorphRegime, float] = {r: 0.10 for r in MorphRegime}

        code_hits = len(self._CODE_RE.findall(txt)) + (2 if "```" in txt else 0)
        plan_hits = len(self._PLAN_RE.findall(txt))
        res_hits = len(self._RESEARCH_RE.findall(txt))
        sys_hits = len(self._SYSOPS_RE.findall(txt))
        deep_hits = len(self._DEEP_CHAT_RE.findall(txt))
        vis_hits = len(self._VISION_OR_MEDIA_RE.findall(txt)) + (3 if has_image else 0)

        scores[MorphRegime.CODE_SURGEON] += 0.34 * code_hits
        scores[MorphRegime.PLAN_ARCHITECT] += 0.36 * plan_hits + (0.12 if len(words) > 40 else 0.0)
        scores[MorphRegime.RESEARCH_EXPLORE] += 0.36 * res_hits
        scores[MorphRegime.SYSTEM_OPS] += 0.35 * sys_hits
        scores[MorphRegime.DEEP_CHAT] += 0.35 * deep_hits + (0.16 if len(words) > 22 and code_hits == 0 else 0.0)

        # Compound multi-lobe detection
        active_modalities = sum(1 for h in (code_hits, res_hits, vis_hits, plan_hits, sys_hits) if h > 0)
        if (vis_hits > 0 and (code_hits > 0 or res_hits > 0)) or active_modalities >= 3:
            scores[MorphRegime.OMNI_COMPOUND] += 0.95 + 0.20 * active_modalities
        elif vis_hits > 0:
            scores[MorphRegime.OMNI_COMPOUND] += 0.55

        # Compound memory + self-evolution (e.g. "Remember X, then evolve the harness")
        self_evolve = bool(re.search(
            r"\b(evolve_harness|evolve\b[^.]{0,40}\bharness|self[\s-]+evolve|create_skill|retrain_senik)\b",
            txt,
            re.I,
        ))
        if self_evolve and (deep_hits > 0 or res_hits > 0 or re.search(r"\b(remember|memory|recall)\b", txt, re.I)):
            scores[MorphRegime.OMNI_COMPOUND] += 1.10

        # Fast chat wins for short casual greetings/queries with zero heavy signals
        if len(words) <= 14 and max(code_hits, plan_hits, res_hits, sys_hits, vis_hits) == 0:
            scores[MorphRegime.FAST_CHAT] += 0.85 if deep_hits == 0 else 0.30
        elif max(code_hits, plan_hits, res_hits, sys_hits, deep_hits, vis_hits) == 0:
            scores[MorphRegime.DEEP_CHAT] += 0.55

        return scores

    def decide(
        self,
        prompt: str,
        routing_overrides: Optional[Dict[str, Any]] = None,
        explicit_regime: Optional[str] = None,
        has_image: bool = False,
        require_online_model: bool = True,
    ) -> MorphDecision:
        overrides = routing_overrides or {}
        scores = self._score_prompt(prompt, has_image=has_image)
        arbiter_regime, born_probs, conf = self.arbiter.evaluate(scores)

        override_active = False
        chosen_regime = arbiter_regime
        if explicit_regime and explicit_regime.strip().upper() in MorphRegime.__members__:
            chosen_regime = MorphRegime[explicit_regime.strip().upper()]
            override_active = True
            conf = 1.0
        elif self.manual_regime_override is not None:
            chosen_regime = self.manual_regime_override
            override_active = True
            conf = 1.0

        prof = MORPH_PROFILES[chosen_regime]
        reg_ov = (overrides.get("regime_overrides") or {}).get(chosen_regime.value, {})

        # Model selection: manual override -> evolved preferred list -> default profile list -> best affinity
        selected_model: Optional[ModelProfile] = None
        if self.manual_model_override:
            cand = self.registry.get(self.manual_model_override)
            if cand and (not require_online_model or self.registry.is_available(cand.model_id)):
                selected_model = cand

        if selected_model is None:
            pref_list = list(reg_ov.get("preferred_models") or prof.preferred_models)
            selected_model = self.registry.select_best_model(
                chosen_regime.value,
                preferred_ids=pref_list,
                require_online=require_online_model,
            )

        # Hardware-aware budget clamping (protects 8 GB Jetson from 6K-10K tool-schema OOM freezes!)
        ctx_budget = int(reg_ov.get("context_token_budget", prof.context_token_budget))
        tool_budget = 1400
        reasoning_budget = int(reg_ov.get("reasoning_budget", prof.reasoning_budget))
        lora = str(reg_ov.get("lora_hint", prof.lora_hint))

        if selected_model is not None:
            ctx_budget = min(ctx_budget, max(512, int(selected_model.context_window * 0.65)))
            tool_budget = min(tool_budget, selected_model.max_tool_tokens_budget)
            if selected_model.is_jetson and selected_model.family == "senik_max":
                # Hard Jetson 8 GB safety envelope from SENIK_MAX_27B_MASTER_ARCHITECTURE_AND_JETSON_REPORT.md
                ctx_budget = min(ctx_budget, 2048)
                tool_budget = min(tool_budget, 550)
            if not selected_model.supports_thinking:
                reasoning_budget = 0
            if not selected_model.supports_lora_hotswap:
                lora = ""
            elif lora and lora not in selected_model.available_loras:
                lora = ""

        # Multi-file specialization detection on Jetson LoRA fleet
        if lora == "patch" and re.search(r"\b(multi[- ]file|across\s+files|repository|repo)\b", prompt or "", re.I):
            if selected_model and "multifile" in selected_model.available_loras:
                lora = "multifile"

        rationale = (
            f"Manual override -> {chosen_regime.value}"
            if override_active
            else f"3Q-Born PQC selected {chosen_regime.value} ({prof.omni_morph_branch}, p={conf:.2f})"
        )
        if selected_model:
            rationale += f" on {selected_model.model_id}"
            if lora:
                rationale += f" [LoRA:{lora}]"

        return MorphDecision(
            regime=chosen_regime,
            profile=prof,
            selected_model=selected_model,
            born_probabilities=born_probs,
            confidence=conf,
            effective_context_budget=ctx_budget,
            effective_tool_budget=tool_budget,
            effective_lora=lora,
            effective_reasoning_budget=reasoning_budget,
            rationale=rationale,
            override_active=override_active,
        )
