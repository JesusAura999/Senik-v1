"""
Phase 2: Adaptive Test-Time Looped Reasoning Engine for SenikMorphHarness
=========================================================================
Dynamically allocates inference depth (1 pass vs 2-3 verified refinement loops)
based on task regime and objective deterministic verifiers:
  - FAST_CHAT / simple tool calls -> 1 pass (zero latency overhead)
  - CODE_SURGEON / PLAN_ARCHITECT / OMNI_COMPOUND -> up to `max_loops=3`
    adaptive `Generate -> Verify (AST / SEARCH-REPLACE / pytest / Policy) -> Loop`
    with early-exit on the first verified pass and honest `<|escalate:user|>`
    after `max_loops` failures.

Also defines `LoopedArchitectureSpec` for future full-weight middle-layer
recurrent-depth fine-tuning of Senik-Max-15B-MoE.
"""

from __future__ import annotations

import ast
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class LoopedArchitectureSpec:
    """Declarative blueprint for adaptive middle-layer looped reasoning (Phase 2B full-weight)."""
    base_layers: int = 28
    loop_start_layer: int = 8
    loop_end_layer: int = 19
    min_passes: int = 1
    max_passes: int = 3
    halt_entropy_threshold: float = 0.22
    fast_regimes: Tuple[str, ...] = ("FAST_CHAT",)
    loop_regimes: Tuple[str, ...] = ("CODE_SURGEON", "PLAN_ARCHITECT", "OMNI_COMPOUND", "DEEP_CHAT")


@dataclass
class LoopTraceStep:
    loop_idx: int
    passed: bool
    verifier_name: str
    feedback: str
    wall_s: float


@dataclass
class AdaptiveLoopResult:
    regime: str
    loops_used: int
    max_loops_allocated: int
    converged: bool
    escalated: bool
    final_output: str
    total_wall_s: float
    traces: List[LoopTraceStep] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class AdaptiveLoopedReasoner:
    """Test-time adaptive compute controller: 1-pass for fast chat, verifier-gated loops for hard tasks."""

    def __init__(self, spec: Optional[LoopedArchitectureSpec] = None) -> None:
        self.spec = spec or LoopedArchitectureSpec()

    def allocate_max_loops(self, regime: str, difficulty_hint: str = "normal") -> int:
        reg = (regime or "FAST_CHAT").upper()
        if reg in self.spec.fast_regimes and difficulty_hint != "hard":
            return self.spec.min_passes
        if reg in self.spec.loop_regimes or difficulty_hint == "hard":
            return self.spec.max_passes
        return 2

    def run(
        self,
        regime: str,
        prompt: str,
        generate_fn: Callable[[str, int], str],
        verifier_fn: Optional[Callable[[str], Tuple[bool, str]]] = None,
        verifier_name: str = "deterministic_verifier",
        difficulty_hint: str = "normal",
    ) -> AdaptiveLoopResult:
        """
        Executes adaptive test-time looped reasoning:
          - Always runs Pass 1.
          - If `verifier_fn` is None or returns `(True, ...)`, exits immediately (zero wasted compute).
          - On failure, feeds ONLY the compact verifier diagnostic into Pass k+1 up to `max_loops`.
          - If all `max_loops` fail, returns an honest `<|escalate:user|>` diagnostic.
        """
        max_loops = self.allocate_max_loops(regime, difficulty_hint=difficulty_hint)
        traces: List[LoopTraceStep] = []
        current_prompt = prompt
        last_output = ""
        t_total = time.perf_counter()

        for loop_idx in range(1, max_loops + 1):
            t0 = time.perf_counter()
            out = generate_fn(current_prompt, loop_idx)
            last_output = out

            if verifier_fn is None:
                traces.append(LoopTraceStep(loop_idx, True, "none", "single_pass", round(time.perf_counter() - t0, 3)))
                return AdaptiveLoopResult(
                    regime=regime,
                    loops_used=loop_idx,
                    max_loops_allocated=max_loops,
                    converged=True,
                    escalated=False,
                    final_output=out,
                    total_wall_s=round(time.perf_counter() - t_total, 3),
                    traces=traces,
                )

            ok, feedback = verifier_fn(out)
            traces.append(LoopTraceStep(loop_idx, bool(ok), verifier_name, str(feedback)[:300], round(time.perf_counter() - t0, 3)))
            if ok:
                return AdaptiveLoopResult(
                    regime=regime,
                    loops_used=loop_idx,
                    max_loops_allocated=max_loops,
                    converged=True,
                    escalated=False,
                    final_output=out,
                    total_wall_s=round(time.perf_counter() - t_total, 3),
                    traces=traces,
                )

            current_prompt = (
                f"{prompt}\n\n"
                f"[ADAPTIVE LOOP {loop_idx}/{max_loops} VERIFIER FAILURE ({verifier_name})]\n"
                f"{feedback}\n"
                "Fix the exact failure above without introducing unrelated changes."
            )

        escalated_out = (
            f"<|escalate:user|> Failed to converge after {max_loops} adaptive loops ({verifier_name}). "
            f"Last diagnostic: {traces[-1].feedback if traces else 'unknown'}\n\n{last_output}"
        )
        return AdaptiveLoopResult(
            regime=regime,
            loops_used=max_loops,
            max_loops_allocated=max_loops,
            converged=False,
            escalated=True,
            final_output=escalated_out,
            total_wall_s=round(time.perf_counter() - t_total, 3),
            traces=traces,
        )


def python_ast_verifier(output: str) -> Tuple[bool, str]:
    """Zero-cost deterministic Python AST verifier for CODE_SURGEON loops."""
    import re
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", output or "", flags=re.S)
    code = blocks[0] if blocks else (output or "")
    if not code.strip():
        return False, "Empty code output"
    try:
        ast.parse(code)
        return True, "AST_OK"
    except SyntaxError as exc:
        return False, f"SyntaxError line {exc.lineno}: {exc.msg}"
