"""
SENIK MORPH HARNESS — Self-Evolving, Morphing Multi-Agentic Harness
===================================================================
Author: Nikolas Perez (SENIK AI TECHNOLOGIES LLC)

Tailored specifically to Senik's 5-Regime OMNI-MORPH architecture, Senik-Max-27B,
local edge runtime, and MultiAgenticSenik Multi-Lobe Cluster,
while allowing zero-friction plug-in of future models and autonomous self-improvement.
"""

import sys
import types
from pathlib import Path

_SENIK_PARENT = str(Path(__file__).resolve().parent.parent.parent)
if (Path(_SENIK_PARENT) / "MultiAgenticSenik").is_dir() and _SENIK_PARENT not in sys.path:
    sys.path.insert(0, _SENIK_PARENT)

# Standalone wheel compatibility: alias MultiAgenticSenik.morph_harness -> this package
if "MultiAgenticSenik" not in sys.modules:
    try:
        import MultiAgenticSenik  # noqa: F401
    except ModuleNotFoundError:
        _pkg = types.ModuleType("MultiAgenticSenik")
        _pkg.__path__ = [str(Path(__file__).resolve().parent.parent)]
        sys.modules["MultiAgenticSenik"] = _pkg
if "MultiAgenticSenik.morph_harness" not in sys.modules:
    sys.modules["MultiAgenticSenik.morph_harness"] = sys.modules[__name__]
    setattr(sys.modules["MultiAgenticSenik"], "morph_harness", sys.modules[__name__])

from MultiAgenticSenik.morph_harness.core_immutable import (
    CacheBoundaryPrompt,
    CoreIntegrityGuard,
    MODEL_FAMILY_PROMPT_MATRIX,
    SENIK_CORE_SOUL_PREFIX,
    SafetyGuardrails,
    build_cache_stable_prompt,
    sanitize_identity_and_thinking,
)
from MultiAgenticSenik.morph_harness.model_registry import (
    ModelProfile,
    ModelTier,
    SenikModelRegistry,
)
from MultiAgenticSenik.morph_harness.morph_controller import (
    MorphDecision,
    MorphProfile,
    MorphRegime,
    SenikMorphController,
)
from MultiAgenticSenik.morph_harness.memory_system import (
    AnchoredContextCompactor,
    ReMemFTS5Store,
    SIMEntry,
    SelfImprovementMemory,
)
from MultiAgenticSenik.morph_harness.tools_and_skills import (
    DeferredToolRegistry,
    SkillManager,
    ToolSpec,
)
from MultiAgenticSenik.morph_harness.planner_and_agents import (
    DAGPlan,
    MultiAgentBridge,
    PlanStep,
    PreStopVerifier,
    TaskPlanner,
)
from MultiAgenticSenik.morph_harness.editable_surfaces import (
    EditableSurfaceManager,
)
from MultiAgenticSenik.morph_harness.rsi_evolver import (
    FailureCluster,
    HelixTrajectoryHarvester,
    PACERegularizedEvolver,
    SelfRetrainingOrchestrator,
    TraceLogger,
)
from MultiAgenticSenik.morph_harness.engine import (
    MorphTurnResult,
    SenikMorphHarness,
)

__all__ = [
    "AnchoredContextCompactor",
    "CacheBoundaryPrompt",
    "CoreIntegrityGuard",
    "DAGPlan",
    "DeferredToolRegistry",
    "EditableSurfaceManager",
    "FailureCluster",
    "HelixTrajectoryHarvester",
    "MODEL_FAMILY_PROMPT_MATRIX",
    "ModelProfile",
    "ModelTier",
    "MorphDecision",
    "MorphProfile",
    "MorphRegime",
    "MorphTurnResult",
    "MultiAgentBridge",
    "PACERegularizedEvolver",
    "PlanStep",
    "PreStopVerifier",
    "ReMemFTS5Store",
    "SENIK_CORE_SOUL_PREFIX",
    "SIMEntry",
    "SafetyGuardrails",
    "SelfImprovementMemory",
    "SelfRetrainingOrchestrator",
    "SenikModelRegistry",
    "SenikMorphController",
    "SenikMorphHarness",
    "SkillManager",
    "TaskPlanner",
    "ToolSpec",
    "TraceLogger",
    "build_cache_stable_prompt",
    "sanitize_identity_and_thinking",
]
