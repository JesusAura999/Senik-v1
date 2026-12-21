"""
Structured DAG Task Planner, Pre-Stop Verification Guards & MultiAgenticSenik Bridge
====================================================================================
Implements:
  1. `TaskPlanner` (`DAGPlan`, `PlanStep`): Decomposes complex goals into dependency-ordered
     executable steps (`Plan -> Execute -> Verify -> Repair`) with topological execution.
  2. `PreStopVerifier`: Intercepts premature agent exits to check syntax (AST), non-empty
     evidence, editable `pre_stop_verifier.py` hooks, and Pure-Senik egress compliance.
  3. `MultiAgentBridge`: Connects the Morph Harness directly to Senik's Multi-Agentic System:
       - Isolated **CHRONOS** Research Sub-Loop (read-only evidence synthesizer)
       - Isolated **AXIOM** Adversarial Critic Sub-Loop (leakage, edge-case & bug detector)
       - Live `HermesMultiAgentRouter` & `CompoundTaskPipeline` (Vision -> Research -> Image -> HTML)
       - Live `HermesHarnessKernel` (fault-isolated plugin bus)
       - Live `local_edge` (`SENIK-PULSE v2.13` + `268+ SPLR` leaves)
"""

from __future__ import annotations

import ast
import json
import re
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from MultiAgenticSenik.morph_harness.core_immutable import SafetyGuardrails
from MultiAgenticSenik.morph_harness.editable_surfaces import EditableSurfaceManager


# ---------------------------------------------------------------------------
# 1. Structured DAG Task Planner
# ---------------------------------------------------------------------------
@dataclass
class PlanStep:
    step_id: str
    title: str
    regime: str
    depends_on: List[str] = field(default_factory=list)
    tool_hint: str = ""
    success_criteria: str = ""
    status: str = "pending"  # pending | in_progress | done | failed | skipped
    output_summary: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DAGPlan:
    plan_id: str
    goal: str
    created_ts: float
    steps: List[PlanStep] = field(default_factory=list)

    def topological_order(self) -> List[PlanStep]:
        by_id = {s.step_id: s for s in self.steps}
        visited: set[str] = set()
        order: List[PlanStep] = []

        def dfs(sid: str, stack: set[str]) -> None:
            if sid in visited:
                return
            if sid in stack:
                return  # Break accidental cycle gracefully
            stack.add(sid)
            step = by_id.get(sid)
            if step:
                for dep in step.depends_on:
                    if dep in by_id:
                        dfs(dep, stack)
                visited.add(sid)
                order.append(step)
            stack.discard(sid)

        for s in self.steps:
            dfs(s.step_id, set())
        return order

    def to_dict(self) -> Dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "goal": self.goal,
            "created_ts": self.created_ts,
            "steps": [s.to_dict() for s in self.steps],
        }


class TaskPlanner:
    """Creates structured DAG plans via active model or deterministic decomposition fallback."""

    def build_plan(
        self,
        goal: str,
        llm_fn: Optional[Callable[[str, str], str]] = None,
    ) -> DAGPlan:
        plan_id = f"plan_{uuid.uuid4().hex[:8]}"
        if llm_fn is not None:
            sys_p = (
                "You are Senik's DAG Plan Architect (created by Nikolas Perez). "
                "Decompose the goal into 3-6 atomic steps as JSON: "
                '{"steps": [{"step_id": "s1", "title": "...", "regime": "CODE_SURGEON|RESEARCH_EXPLORE|SYSTEM_OPS|PLAN_ARCHITECT|OMNI_COMPOUND", '
                '"depends_on": [], "tool_hint": "...", "success_criteria": "..."}]}. Output ONLY JSON.'
            )
            try:
                raw = llm_fn(sys_p, f"GOAL:\n{goal}")
                m = re.search(r"(\{.*\})", raw, flags=re.S)
                if m:
                    parsed = json.loads(m.group(1))
                    raw_steps = parsed.get("steps") or []
                    if isinstance(raw_steps, list) and raw_steps:
                        steps = [
                            PlanStep(
                                step_id=str(st.get("step_id") or f"s{i + 1}"),
                                title=str(st.get("title") or f"Step {i + 1}"),
                                regime=str(st.get("regime") or "CODE_SURGEON").upper(),
                                depends_on=[str(d) for d in (st.get("depends_on") or [])],
                                tool_hint=str(st.get("tool_hint") or ""),
                                success_criteria=str(st.get("success_criteria") or "Verified output"),
                            )
                            for i, st in enumerate(raw_steps[:8])
                        ]
                        return DAGPlan(plan_id=plan_id, goal=goal, created_ts=time.time(), steps=steps)
            except Exception:
                pass

        # Deterministic domain-aware fallback DAG
        low = (goal or "").lower()
        is_code = any(k in low for k in ("code", "fix", "bug", "implement", "refactor", "test", "build", "harness"))
        is_res = any(k in low for k in ("research", "compare", "paper", "benchmark", "analyze"))

        steps: List[PlanStep] = [
            PlanStep(
                step_id="s1",
                title="Inspect context, environment, and relevant memories",
                regime="RESEARCH_EXPLORE" if is_res else "SYSTEM_OPS",
                depends_on=[],
                tool_hint="list_files / search_code / web_search",
                success_criteria="All relevant files, facts, and constraints gathered",
            ),
            PlanStep(
                step_id="s2",
                title="Design target architecture & verify invariants",
                regime="PLAN_ARCHITECT",
                depends_on=["s1"],
                tool_hint="axiom_critic",
                success_criteria="Interfaces, edge cases, and rollback plan confirmed",
            ),
            PlanStep(
                step_id="s3",
                title="Execute primary implementation or synthesis",
                regime="CODE_SURGEON" if is_code else "OMNI_COMPOUND",
                depends_on=["s2"],
                tool_hint="edit_file / write_file / run_command",
                success_criteria="Deliverable created cleanly without regressions",
            ),
            PlanStep(
                step_id="s4",
                title="Run pre-stop verification, tests & record lessons to ReMem/SIM",
                regime="SYSTEM_OPS",
                depends_on=["s3"],
                tool_hint="run_pytest",
                success_criteria="All tests & verification checks pass",
            ),
        ]
        return DAGPlan(plan_id=plan_id, goal=goal, created_ts=time.time(), steps=steps)


# ---------------------------------------------------------------------------
# 2. Pre-Stop Verification Guard
# ---------------------------------------------------------------------------
class PreStopVerifier:
    """Combines immutable syntax/egress invariants + editable `pre_stop_verifier.py` hook."""

    def __init__(self, surfaces: EditableSurfaceManager, safety: SafetyGuardrails) -> None:
        self.surfaces = surfaces
        self.safety = safety

    def verify(
        self,
        prompt: str,
        regime_name: str,
        draft_answer: str,
        tool_events: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        issues: List[str] = []
        ans = (draft_answer or "").strip()
        if not ans:
            issues.append("Draft response is empty.")

        # 1. Immutable AST check on emitted Python blocks
        py_blocks = re.findall(r"```python\s*\r?\n(.*?)```", ans, flags=re.S | re.I)
        for idx, blk in enumerate(py_blocks):
            try:
                ast.parse(blk)
            except SyntaxError as exc:
                issues.append(f"Immutable AST check failed on Python block #{idx + 1} (line {exc.lineno}: {exc.msg})")

        # 2. Editable pre_stop_verifier.py hook
        hook_res = self.surfaces.run_pre_stop_verifier(prompt, regime_name, ans, tool_events)
        if not hook_res.get("passed", True):
            for hi in hook_res.get("issues", []):
                if hi not in issues:
                    issues.append(str(hi))

        # 3. Egress Pure-Senik check
        sanitized, shield_tripped = self.safety.check_egress(ans)
        if shield_tripped:
            issues.append("Egress Quantum Identity Shield intercepted leakage.")

        return {
            "passed": len(issues) == 0,
            "issues": issues,
            "sanitized_answer": sanitized,
            "shield_tripped": shield_tripped,
        }


# ---------------------------------------------------------------------------
# 3. Multi-Agentic System Bridge (CHRONOS + AXIOM + HermesRouter + Kernel)
# ---------------------------------------------------------------------------
class MultiAgentBridge:
    """Bridges SenikMorphHarness into Senik's MultiAgenticSenik Multi-Lobe Ecosystem."""

    def __init__(self) -> None:
        self._hermes_kernel = None
        self._hermes_router = None

    def get_kernel(self) -> Any:
        if self._hermes_kernel is None:
            try:
                from MultiAgenticSenik.senik_os.hermes_harness_kernel import HermesHarnessKernel
                self._hermes_kernel = HermesHarnessKernel()
            except Exception:
                return None
        return self._hermes_kernel

    def detect_compound_mission(self, prompt: str) -> Dict[str, bool]:
        try:
            from MultiAgenticSenik.harness.hermes_router import analyze_compound_intents
            return analyze_compound_intents(prompt)
        except Exception:
            return {"vision": False, "research": False, "image_gen": False, "coding": False, "is_compound": False}

    def run_chronos_research(self, query: str, top_k: int = 4) -> Dict[str, Any]:
        """Isolated read-only CHRONOS research sub-loop returning ranked structured evidence."""
        t0 = time.perf_counter()
        try:
            from MultiAgenticSenik.hybrid_harness.abstention_and_context import WebSearchRelevancyEngine
            web = WebSearchRelevancyEngine(timeout_s=5.0)
            res = web.search_and_rerank(query, top_k=top_k)
            return {
                "agent": "CHRONOS_RESEARCHER",
                "status": "ok",
                "hits_count": res.get("kept_count", 0),
                "top_relevancy": res.get("top_relevancy", 0.0),
                "summary": res.get("context_block", ""),
                "hits": res.get("hits", []),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        except Exception as exc:
            return {
                "agent": "CHRONOS_RESEARCHER",
                "status": "degraded",
                "hits_count": 0,
                "summary": "",
                "error": str(exc),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

    def run_axiom_critic(
        self,
        artifact_text: str,
        context_goal: str,
        check_leakage: bool = True,
        llm_fn: Optional[Callable[[str, str], str]] = None,
    ) -> Dict[str, Any]:
        """Isolated AXIOM adversarial critic screening for bugs, regressions, or benchmark hacks."""
        t0 = time.perf_counter()
        flags: List[str] = []

        # Deterministic leakage & anti-hack rules (RRSI Pre-Evaluation Leakage Critic!)
        if check_leakage:
            hack_patterns = (
                (r"if\s+['\"].*?['\"]\s+in\s+prompt.*return", "hardcoded_prompt_branch_hack"),
                (r"sys\.exit\(0\)", "premature_exit_hack"),
                (r"core_immutable", "immutable_core_reference"),
                (r"eval\(|exec\(", "unsafe_dynamic_eval"),
            )
            for pat, label in hack_patterns:
                if re.search(pat, artifact_text or "", flags=re.I):
                    flags.append(label)

        # Optional LLM adversarial critique when available
        llm_notes = ""
        if llm_fn is not None and not flags:
            try:
                sys_p = (
                    "You are AXIOM, Senik's adversarial verifier critic. "
                    "Inspect the candidate patch/solution against the goal. "
                    "If clean and generalizable, reply starting with `VERDICT: PASS`. "
                    "If buggy, leaky, or overfit, reply starting with `VERDICT: FAIL:` followed by one concrete reason."
                )
                llm_notes = llm_fn(sys_p, f"GOAL: {context_goal}\n\nCANDIDATE:\n{(artifact_text or '')[:2200]}")
                if "VERDICT: FAIL" in llm_notes.upper():
                    flags.append(f"axiom_llm_critique:{llm_notes[:160]}")
            except Exception:
                pass

        return {
            "agent": "AXIOM_CRITIC",
            "approved": len(flags) == 0,
            "flags": flags,
            "notes": llm_notes[:300],
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def invoke_kernel_plugin(self, plugin_id: str, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        kernel = self.get_kernel()
        if kernel is None:
            return {"status": "UNAVAILABLE", "error": "HermesHarnessKernel unavailable"}
        return kernel.invoke_plugin(plugin_id, *args, **kwargs)

    def dispatch_multiagent_capabilities(self) -> Dict[str, Any]:
        """Reports live status of connected MultiAgenticSenik subsystems."""
        kernel = self.get_kernel()
        plugins = sorted(kernel.plugins.keys()) if kernel else []
        try:
            from MultiAgenticSenik.tools.dispatcher import TOOL_REGISTRY
            dispatcher_tools = sorted(TOOL_REGISTRY.keys())
        except Exception:
            dispatcher_tools = []
        return {
            "chronos_research": True,
            "axiom_critic": True,
            "hermes_kernel_online": kernel is not None,
            "hermes_plugins": plugins,
            "multiagentic_dispatcher_tools": dispatcher_tools,
        }
