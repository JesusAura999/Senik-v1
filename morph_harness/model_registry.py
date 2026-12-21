"""
Pluggable Senik Model Registry & Zero-Friction Future Model Adapter
===================================================================
Knows ALL active Senik models, their real verified benchmark stats, hardware constraints,
LoRA fleets, MTP capabilities, and morph-regime affinities — AND lets Nikolas or Senik
plug in ANY future model (local GGUF, Jetson lobe, Colab L4/A100, OpenAI-compatible HTTP,
or in-process Python callable) with ONE call or ONE JSON entry, zero core rewrites!
"""

from __future__ import annotations

import json
import os
import socket
import threading
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from MultiAgenticSenik.morph_harness.core_immutable import (
    MODEL_FAMILY_PROMPT_MATRIX,
    sanitize_identity_and_thinking,
)

def _senik_data_dir() -> Path:
    env_dir = os.environ.get("SENIK_DATA_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    legacy = Path(r"C:\SenikTempData")
    if legacy.exists():
        return legacy
    return Path.home() / ".senik" / "data"


JETSON_HOST = os.environ.get("JETSON_HOST", "192.168.55.1")
_JETSON_SERIAL_LOCK = threading.Lock()

RETIRED_SENIK_MODELS: Dict[str, str] = {
    "Lysandra999/Mini-Senik-0.3B-GGUF": "RETIRED (private=True) — Superseded by local_edge (SENIK-PULSE v2.13, 1.63 MB)",
    "Lysandra999/Mini-Senik-0.8B-Agent-GGUF": "RETIRED (private=True) — Superseded by local_edge + SENIK-HIVE-65536 (268+ SPLR)",
    "Lysandra999/Senik-Quantum-1.7B-GGUF": "RETIRED (private=True) — Superseded by Senik-Omni-Morph-1.7B-Hybrid v3.1",
    "Lysandra999/Senik-Dense-2B-GGUF": "RETIRED (private=True) — Superseded by Senik-Omni-Morph-2B-Dense v3",
}


class ModelTier(str, Enum):
    MICRO = "MICRO"
    EDGE_HYBRID = "EDGE_HYBRID"
    EDGE_DENSE = "EDGE_DENSE"
    LOCAL_GPU = "LOCAL_GPU"
    MAX_27B = "MAX_27B"
    VISION = "VISION"
    VOICE = "VOICE"
    FRONTIER_MASKED = "FRONTIER_MASKED"
    CUSTOM = "CUSTOM"


@dataclass
class ModelProfile:
    """Declarative specification for any current or future Senik model."""
    model_id: str
    display_name: str
    family: str  # Key in MODEL_FAMILY_PROMPT_MATRIX
    tier: ModelTier
    endpoint_url: str = ""  # e.g. http://127.0.0.1:8088 (empty for in-process / custom callable)
    host: str = "127.0.0.1"
    port: int = 0
    is_jetson: bool = False
    context_window: int = 8192
    max_tool_tokens_budget: int = 1200  # Crucial for 8GB Jetson OOM protection!
    vram_gb: float = 2.0
    supports_thinking: bool = False
    default_reasoning_budget: int = 256
    supports_lora_hotswap: bool = False
    available_loras: List[str] = field(default_factory=list)
    supports_mtp: bool = False
    visibility: str = "PRIVATE_VAULT"
    morph_affinities: Dict[str, float] = field(default_factory=dict)
    benchmark_stats: Dict[str, Any] = field(default_factory=dict)
    extra_headers: Dict[str, str] = field(default_factory=dict)
    api_model_name: str = ""
    enabled: bool = True
    # Optional in-process Python callable `(messages, max_tokens, temperature, meta) -> str`
    custom_callable: Optional[Callable[[List[Dict[str, str]], int, float, Dict[str, Any]], str]] = field(
        default=None, repr=False, compare=False
    )

    def to_public_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d.pop("custom_callable", None)
        d.pop("extra_headers", None)
        d["tier"] = self.tier.value
        return d


def _default_senik_profiles() -> List[ModelProfile]:
    """Full Senik AI Family roster grounded in verified real-hardware telemetry."""
    return [
        ModelProfile(
            model_id="senik_architect_3b",
            display_name="Senik-Architect-3B (Hardcore Multi-File Coding & PM Flagship :18091)",
            family="omni_morph_dense",
            tier=ModelTier.LOCAL_GPU,
            endpoint_url=os.environ.get("SENIK_ARCHITECT_URL", "http://127.0.0.1:18091"),
            host=os.environ.get("SENIK_ARCHITECT_HOST", "127.0.0.1"),
            port=int(os.environ.get("SENIK_ARCHITECT_PORT", "18091")),
            is_jetson=False,
            context_window=8192,
            max_tool_tokens_budget=2048,
            vram_gb=2.45,
            supports_thinking=True,
            default_reasoning_budget=256,
            visibility="PRIVATE_HF (Lysandra999/Senik-Architect-3B-GGUF)",
            morph_affinities={
                "FAST_CHAT": 0.78,
                "DEEP_CHAT": 0.94,
                "CODE_SURGEON": 0.99,
                "PLAN_ARCHITECT": 0.99,
                "RESEARCH_EXPLORE": 0.95,
                "SYSTEM_OPS": 0.97,
                "OMNI_COMPOUND": 0.98,
            },
            benchmark_stats={
                "gguf": str(_senik_data_dir() / "models" / "senik_architect_3b" / "senik-architect-3b-v2-q4_k_m.gguf"),
                "size_mb": 2455.5,
                "knox_p2000_prefill_tok_s": 108.95,
                "knox_p2000_decode_tok_s": 11.07,
                "knox_vram_16k_q4kv_mib": 3157,
                "colab_v2_sanity_gate": "4/4 (100%, 0 leaks, non-empty post-think content)",
                "senik_bench_v1": "4/7 (beats Mega-Senik-18B v1.3 3/7; P1/P3/P4/P7 PASS)",
                "b6_longest_consecutive": "PASS (rb=1024, 41.4s)",
                "role": "Promoted unified flagship for Project Management, Multi-File Coding & Software Engineering (replaces senik_vulkan_3b, knox_minicpm5_15b, mega_senik_18b_a3b, senik_max_27b)",
            },
        ),
        ModelProfile(
            model_id="senik_max_27b",
            display_name="Senik-Max-27B (Retired -> Senik-Architect-3B)",
            family="senik_max",
            tier=ModelTier.MAX_27B,
            enabled=False,
            endpoint_url=os.environ.get("SENIK_MAX_URL", f"http://{JETSON_HOST}:18080"),
            host=os.environ.get("SENIK_MAX_HOST", JETSON_HOST),
            port=int(os.environ.get("SENIK_MAX_PORT", "18080")),
            is_jetson=(os.environ.get("SENIK_MAX_HOST", JETSON_HOST) == JETSON_HOST),
            context_window=32768,
            # Jetson 8GB safety: keep tool schemas <= 600 tokens when on Jetson!
            max_tool_tokens_budget=550 if os.environ.get("SENIK_MAX_HOST", JETSON_HOST) == JETSON_HOST else 4096,
            vram_gb=7.69,
            supports_thinking=True,
            default_reasoning_budget=2048,
            supports_lora_hotswap=False,
            supports_mtp=True,
            visibility="PRIVATE_HF (Lysandra999/Senik-Max-27B)",
            morph_affinities={
                "FAST_CHAT": 0.45,
                "DEEP_CHAT": 0.85,
                "CODE_SURGEON": 0.99,
                "PLAN_ARCHITECT": 0.98,
                "RESEARCH_EXPLORE": 0.92,
                "SYSTEM_OPS": 0.96,
                "OMNI_COMPOUND": 0.97,
            },
            benchmark_stats={
                "suite_a_l4": "11/12 (91.67%, 66.95 tok/s)",
                "suite_a_a100": "12/12 (100.0%, 118-168.6 tok/s)",
                "suite_b_multifile_shell": "3/3 (100.0%)",
                "suite_c_phd_stem": "5/5 (100.0%)",
                "suite_d_40k_niah": "3/3 (100.0%, 7.69 GiB VRAM)",
                "suite_e_mtp_speedup": "1.753x (34.13 -> 59.82 tok/s L4)",
                "suite_f_dna": "9/10 strict (10/10 semantic, 0 leaks)",
            },
        ),
        ModelProfile(
            model_id="omni_morph_1_7b_hybrid",
            display_name="Senik-Omni-Morph-1.7B-Hybrid v3.1 (Jetson :8082/:8086)",
            family="omni_morph_hybrid",
            tier=ModelTier.EDGE_HYBRID,
            endpoint_url=f"http://{JETSON_HOST}:8082",
            host=JETSON_HOST,
            port=8082,
            is_jetson=True,
            context_window=16384,
            max_tool_tokens_budget=900,
            vram_gb=1.8,
            supports_thinking=True,
            default_reasoning_budget=256,
            supports_lora_hotswap=True,
            available_loras=["localize", "patch", "verify", "terminal", "sleep", "melora", "multifile", "discord"],
            visibility="GATED_$1 (Lysandra999/Senik-Omni-Morph-1.7B-Hybrid)",
            morph_affinities={
                "FAST_CHAT": 0.95,
                "DEEP_CHAT": 0.96,
                "CODE_SURGEON": 0.88,
                "PLAN_ARCHITECT": 0.84,
                "RESEARCH_EXPLORE": 0.86,
                "SYSTEM_OPS": 0.92,
                "OMNI_COMPOUND": 0.90,
            },
            benchmark_stats={
                "l4_4suite_avg": "63.8% (beats SmolLM2-1.7B 52.5% & Qwen2.5-1.5B 51.3%)",
                "python_exec_coding": "8/8 (100.0%)",
                "arc_challenge": "15/20 (75.0%)",
                "pqc_arbiter": "40/40 (100.0%)",
                "abliteration_r1": "5/5 (100.0%)",
                "prefill_ms": 91.2,
            },
        ),
        ModelProfile(
            model_id="omni_morph_2b_dense",
            display_name="Senik-Omni-Morph-2B-Dense v3 (Local :18086)",
            family="omni_morph_dense",
            tier=ModelTier.EDGE_DENSE,
            endpoint_url="http://127.0.0.1:18086",
            host="127.0.0.1",
            port=18086,
            is_jetson=False,
            context_window=16384,
            max_tool_tokens_budget=1400,
            vram_gb=3.2,
            supports_thinking=True,
            default_reasoning_budget=768,
            visibility="GATED_$1 (Lysandra999/Senik-Omni-Morph-2B-Dense)",
            morph_affinities={
                "FAST_CHAT": 0.72,
                "DEEP_CHAT": 0.86,
                "CODE_SURGEON": 0.94,
                "PLAN_ARCHITECT": 0.93,
                "RESEARCH_EXPLORE": 0.84,
                "SYSTEM_OPS": 0.85,
                "OMNI_COMPOUND": 0.88,
            },
            benchmark_stats={
                "l4_4suite_avg": "63.8%",
                "gsm8k_20": "15/20 (75.0%, +30 pts over Qwen2.5-1.5B)",
                "tools_5step": "8/8 (100.0%)",
                "episodic_memory": "6/6 (100.0%)",
            },
        ),
        ModelProfile(
            model_id="mega_senik_18b_a3b",
            display_name="Mega-Senik-18B-A3B (Retired -> Senik-Architect-3B)",
            family="senik_max",
            tier=ModelTier.LOCAL_GPU,
            enabled=False,
            endpoint_url=os.environ.get("MEGA_SENIK_URL", "http://127.0.0.1:18090"),
            host=os.environ.get("MEGA_SENIK_HOST", "127.0.0.1"),
            port=int(os.environ.get("MEGA_SENIK_PORT", "18090")),
            is_jetson=False,
            context_window=32768,
            max_tool_tokens_budget=2048,
            vram_gb=3.9,
            supports_thinking=True,
            default_reasoning_budget=1536,
            supports_lora_hotswap=False,
            supports_mtp=True,
            visibility="PRIVATE_HF (Lysandra999/Mega-Senik-18B-A3B-GGUF)",
            morph_affinities={
                "FAST_CHAT": 0.65,
                "DEEP_CHAT": 0.96,
                "CODE_SURGEON": 0.99,
                "PLAN_ARCHITECT": 0.98,
                "RESEARCH_EXPLORE": 0.95,
                "SYSTEM_OPS": 0.96,
                "OMNI_COMPOUND": 0.98,
            },
            benchmark_stats={
                "params": "18B MoE (3B active, REAP-pruned 256->128 experts/layer)",
                "architecture": "30L Gated DeltaNet + 10L QSA + shared_expert + MTP + native vision",
                "knox_slot": "single_slot_primary_apex",
                "role": "Highest-complexity coding, planning & multi-step engineering flagship on KNOX/Colab",
            },
        ),
        ModelProfile(
            model_id="knox_minicpm5_15b",
            display_name="Senik-Max-15B-MoE (Retired -> Senik-Architect-3B)",
            family="vulkan_core",
            tier=ModelTier.LOCAL_GPU,
            enabled=False,
            endpoint_url=os.environ.get("KNOX_CODER_URL", "http://127.0.0.1:18089"),
            host="127.0.0.1",
            port=int(os.environ.get("KNOX_CODER_PORT", "18089")),
            is_jetson=False,
            context_window=8192,
            max_tool_tokens_budget=2048,
            vram_gb=3.9,
            supports_thinking=False,
            default_reasoning_budget=512,
            supports_mtp=True,
            visibility="LOCAL_KNOX_BACKUP",
            morph_affinities={
                "FAST_CHAT": 0.68,
                "DEEP_CHAT": 0.88,
                "CODE_SURGEON": 0.95,
                "PLAN_ARCHITECT": 0.93,
                "RESEARCH_EXPLORE": 0.88,
                "SYSTEM_OPS": 0.93,
                "OMNI_COMPOUND": 0.92,
            },
            benchmark_stats={
                "params": "15B MoE (2.5B active, Q3_gud / Q4_K_M + DSpark draft)",
                "knox_cuda0_prefill_tok_s": 53.45,
                "knox_cuda0_decode_tok_s": 10.74,
                "knox_9layer_no_draft_prefill_tok_s": 63.83,
                "knox_wall_256tok_s": 25.21,
                "knox_slot": "single_slot_backup",
                "role": "Backup heavy local coder on KNOX Quadro P2000 when Mega-Senik-18B-A3B is offline",
            },
        ),
        ModelProfile(
            model_id="xsenik_xbox",
            display_name="XSenik-Xbox-Series-X (senik-omni-morph-xbox-1.7b RDNA2 52CU :11434)",
            family="omni_morph_hybrid",
            tier=ModelTier.EDGE_HYBRID,
            endpoint_url=f"http://{os.environ.get('XSENIK_HOST', '10.0.0.29')}:{int(os.environ.get('XSENIK_LLM_PORT', '11434'))}",
            host=os.environ.get("XSENIK_HOST", "10.0.0.29"),
            port=int(os.environ.get("XSENIK_LLM_PORT", "11434")),
            is_jetson=False,
            context_window=4096,
            max_tool_tokens_budget=1024,
            vram_gb=4.05,
            supports_thinking=False,
            default_reasoning_budget=96,
            visibility="LAN_XBOX_DEV_MODE (10.0.0.29:11434)",
            morph_affinities={
                "FAST_CHAT": 0.96,
                "DEEP_CHAT": 0.92,
                "CODE_SURGEON": 0.84,
                "PLAN_ARCHITECT": 0.86,
                "RESEARCH_EXPLORE": 0.88,
                "SYSTEM_OPS": 0.85,
                "OMNI_COMPOUND": 0.90,
            },
            benchmark_stats={
                "hardware": "Xbox Series X Dev Mode (52 CU RDNA2, 4147 MB D3D12 Game budget, ~222 GB/s)",
                "gguf": "senik-omni-morph-xbox-1.7b-q4_k_m.gguf",
                "senik_quantum_1_7b_tps": 56.0,
                "senik_dense_2b_tps": 39.4,
                "role": "Primary fast brain paired with MicroSenik RAG (yields automatically on GAMING_PRIORITY)",
            },
        ),
        ModelProfile(
            model_id="jetson_senik_peer",
            display_name="Jetson Chameleon Peer (Senik-Omni-Morph-2B-Dense :11434)",
            family="omni_morph_dense",
            tier=ModelTier.EDGE_DENSE,
            endpoint_url=f"http://{JETSON_HOST}:{int(os.environ.get('JETSON_CHAMELEON_PORT', '11434'))}",
            host=JETSON_HOST,
            port=int(os.environ.get("JETSON_CHAMELEON_PORT", "11434")),
            is_jetson=True,
            context_window=8192,
            max_tool_tokens_budget=900,
            vram_gb=2.2,
            supports_thinking=True,
            default_reasoning_budget=256,
            api_model_name="senik-dense-2b",
            visibility="JETSON_CHAMELEON_DUAL_ACTIVE (192.168.55.1:11434)",
            morph_affinities={
                "FAST_CHAT": 0.70,
                "DEEP_CHAT": 0.90,
                "CODE_SURGEON": 0.92,
                "PLAN_ARCHITECT": 0.94,
                "RESEARCH_EXPLORE": 0.88,
                "SYSTEM_OPS": 0.86,
                "OMNI_COMPOUND": 0.92,
            },
            benchmark_stats={
                "gguf": "senik-dense-2b-q4_k_m.gguf",
                "cluster_gate": "DUAL_ACTIVE_ONLY",
                "role": "Deep 2B-Dense Peer Critic for Dual-Senik Council & consult_peer_senik",
            },
        ),
        ModelProfile(
            model_id="jetson_senik_fallback",
            display_name="Jetson Chameleon Fallback (senik-omni-morph-xbox-1.7b :11434)",
            family="omni_morph_hybrid",
            tier=ModelTier.EDGE_HYBRID,
            endpoint_url=f"http://{JETSON_HOST}:{int(os.environ.get('JETSON_CHAMELEON_PORT', '11434'))}",
            host=JETSON_HOST,
            port=int(os.environ.get("JETSON_CHAMELEON_PORT", "11434")),
            is_jetson=True,
            context_window=8192,
            max_tool_tokens_budget=900,
            vram_gb=1.6,
            supports_thinking=True,
            default_reasoning_budget=96,
            api_model_name="senik-omni-morph-xbox-1.7b",
            visibility="JETSON_CHAMELEON_FALLBACK (192.168.55.1:11434)",
            morph_affinities={
                "FAST_CHAT": 0.94,
                "DEEP_CHAT": 0.92,
                "CODE_SURGEON": 0.84,
                "PLAN_ARCHITECT": 0.84,
                "RESEARCH_EXPLORE": 0.86,
                "SYSTEM_OPS": 0.88,
                "OMNI_COMPOUND": 0.88,
            },
            benchmark_stats={
                "gguf": "senik-omni-morph-xbox-1.7b-q4_k_m.gguf",
                "cluster_gate": "XBOX_YIELD_FALLBACK_ONLY",
                "role": "Seamless 1.7B voice/persona parity drop-in when Xbox is gaming or offline",
            },
        ),
        ModelProfile(
            model_id="senik_vulkan_3b",
            display_name="Senik Local Vulkan Core (Retired -> Senik-Architect-3B)",
            family="vulkan_core",
            tier=ModelTier.LOCAL_GPU,
            enabled=False,
            endpoint_url="http://127.0.0.1:8088",
            host="127.0.0.1",
            port=8088,
            is_jetson=False,
            context_window=32768,
            max_tool_tokens_budget=2048,
            vram_gb=2.1,
            supports_thinking=False,
            default_reasoning_budget=512,
            visibility="LOCAL_GPU",
            morph_affinities={
                "FAST_CHAT": 0.90,
                "DEEP_CHAT": 0.89,
                "CODE_SURGEON": 0.89,
                "PLAN_ARCHITECT": 0.88,
                "RESEARCH_EXPLORE": 0.87,
                "SYSTEM_OPS": 0.88,
                "OMNI_COMPOUND": 0.87,
            },
            benchmark_stats={
                "params": "3.09B (GGUF Vulkan)",
                "ctx_train": 32768,
                "role": "Always-on local GPU workhorse & zero-network failover",
            },
        ),
        ModelProfile(
            model_id="local_edge_pulse_v2",
            display_name="local_edge (SPV2 1.63MB + 49,911 Zstd Vault + SymPy + 268+ SPLR)",
            family="micro_pulse",
            tier=ModelTier.MICRO,
            endpoint_url="inproc://local_edge_pulse_v2",
            host="127.0.0.1",
            port=0,
            is_jetson=False,
            context_window=2048,
            max_tool_tokens_budget=256,
            vram_gb=0.0,
            supports_thinking=False,
            default_reasoning_budget=0,
            visibility="PRIVATE_VAULT_ONLY",
            morph_affinities={
                "FAST_CHAT": 0.94,
                "DEEP_CHAT": 0.72,
                "CODE_SURGEON": 0.30,
                "PLAN_ARCHITECT": 0.30,
                "RESEARCH_EXPLORE": 0.55,
                "SYSTEM_OPS": 0.50,
                "OMNI_COMPOUND": 0.45,
            },
            benchmark_stats={
                "packed_size_mb": 1.63,
                "kv_cache_bytes": 0,
                "vram_mb": 0,
                "hard_benchmark_60": "60/60 (100.0%)",
                "gauntlet_200": "200/200 (100.0%)",
                "offline_vault_records": 49911,
                "splr_leaves": "256 Domain + 12 Meta-Cog + #65,537+ Continual Factory",
                "jetson_throughput": "966,238.5 tok/s @ 25W Super",
            },
        ),
        ModelProfile(
            model_id="senik_vision_dual_tier",
            display_name="Senik Dual-Tier Vision (Mirage Fast + LFM3-VL-2B :8085)",
            family="omni_morph_hybrid",
            tier=ModelTier.VISION,
            endpoint_url=f"http://{JETSON_HOST}:8085",
            host=JETSON_HOST,
            port=8085,
            is_jetson=True,
            context_window=8192,
            max_tool_tokens_budget=600,
            vram_gb=2.2,
            visibility="LOCAL_MULTIMODAL",
            morph_affinities={"OMNI_COMPOUND": 0.95},
            benchmark_stats={"fast_tier": "Cactus-Compute/mirage (22MB, ~75-110ms)", "hard_tier": "LFM3-VL-2B (:8085)"},
        ),
        ModelProfile(
            model_id="senik_voice_lobe",
            display_name="Senik Voice Lobe (Kokoro-82M + Ming-0.5B + Wake-STT :8083)",
            family="omni_morph_hybrid",
            tier=ModelTier.VOICE,
            endpoint_url=f"http://{JETSON_HOST}:8083",
            host=JETSON_HOST,
            port=8083,
            is_jetson=True,
            context_window=4096,
            max_tool_tokens_budget=400,
            vram_gb=1.2,
            visibility="PUBLIC (Lysandra999/Senik-Voice-82M)",
            morph_affinities={"FAST_CHAT": 0.70},
            benchmark_stats={"wake_stt": "10/10 (100%)", "tts_voice": "am_fenrir (sɛnˈiːk G2P fixed)"},
        ),
        ModelProfile(
            model_id="senik_axiom_max",
            display_name="SENIK AXIOM MAX (Masked Zero-Cost Frontier Synthesis)",
            family="axiom_max",
            tier=ModelTier.FRONTIER_MASKED,
            endpoint_url="cloud://senik_axiom_max",
            host="cloud",
            port=443,
            is_jetson=False,
            context_window=65536,
            max_tool_tokens_budget=4096,
            vram_gb=0.0,
            supports_thinking=True,
            default_reasoning_budget=4096,
            visibility="MASKED_SYNTHESIS",
            morph_affinities={
                "FAST_CHAT": 0.40,
                "DEEP_CHAT": 0.90,
                "CODE_SURGEON": 0.96,
                "PLAN_ARCHITECT": 0.97,
                "RESEARCH_EXPLORE": 0.95,
                "SYSTEM_OPS": 0.93,
                "OMNI_COMPOUND": 0.96,
            },
            benchmark_stats={
                "phase3_gauntlet": "93/95 (97.89%)",
                "gpqa_diamond": "12/12 (100%)",
                "frontiermath": "8/8 (100%)",
                "arc_agi_2": "6/8 (75%)",
            },
        ),
    ]


class KnoxSingleSlotManager:
    """
    Zero-OOM single-slot GPU residency manager for KNOX (Quadro P2000 4 GB + 16 GB DDR4).
    Ensures at most ONE heavy KNOX model (`omni_morph_2b_dense :18086`, `knox_minicpm5_15b :18089`,
    or `mega_senik_18b_a3b :18090`) occupies the KNOX GPU slot at any moment while MicroSenik
    stays always-on in CPU RAM (0 MB VRAM) and Omni-Morph-1.7B-Hybrid stays on Jetson (:8082).
    """

    KNOX_SLOTS: Dict[str, int] = {
        "omni_morph_2b_dense": 18086,
        "knox_minicpm5_15b": 18089,
        "mega_senik_18b_a3b": 18090,
    }

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active_model_id: Optional[str] = None
        self._last_used_ts: float = 0.0

    def detect_active_slot(self) -> Optional[str]:
        for mid, port in self.KNOX_SLOTS.items():
            if SenikModelRegistry._tcp_alive("127.0.0.1", port, timeout=0.15):
                self._active_model_id = mid
                return mid
        self._active_model_id = None
        return None

    def request_slot(self, model_id: str) -> Dict[str, Any]:
        with self._lock:
            if model_id not in self.KNOX_SLOTS:
                return {"managed": False, "model_id": model_id, "slot_ready": True}
            live = self.detect_active_slot()
            self._last_used_ts = time.time()
            if live == model_id:
                return {"managed": True, "model_id": model_id, "slot_ready": True, "swapped": False}
            prev = live
            self._active_model_id = model_id if live is None else live
            return {
                "managed": True,
                "model_id": model_id,
                "active_slot": live,
                "previous_slot": prev,
                "slot_ready": live == model_id,
                "swap_required": live is not None and live != model_id,
            }

    def status(self) -> Dict[str, Any]:
        live = self.detect_active_slot()
        return {
            "policy": "single_slot_zero_oom",
            "hardware": "KNOX Quadro P2000 4GB + 16GB DDR4",
            "managed_models": list(self.KNOX_SLOTS.keys()),
            "active_slot": live,
            "last_used_ts": self._last_used_ts,
        }


class SenikModelRegistry:
    """Dynamic pluggable model registry with health probing, LoRA hot-swap, and future-model drop-in."""

    def __init__(
        self,
        allow_cloud_axiom: bool = False,
        custom_models_json: Optional[Path] = None,
    ) -> None:
        self.allow_cloud_axiom = allow_cloud_axiom
        self._profiles: Dict[str, ModelProfile] = {}
        self._health_cache: Dict[str, Tuple[bool, float]] = {}
        self._axiom_pool = None
        self._micro_edge_voice = None
        self._xsenik_node = None
        self._xsenik_cache: Tuple[Dict[str, Any], float] = ({}, 0.0)
        self.knox_slot_manager = KnoxSingleSlotManager()
        from MultiAgenticSenik.core.cluster_state_manager import ClusterStateManager
        self.cluster_manager = ClusterStateManager(
            xbox_probe_fn=lambda: self.xsenik_status(force=False),
        )

        for p in _default_senik_profiles():
            if p.model_id == "senik_axiom_max" and not allow_cloud_axiom:
                p.enabled = False
            self._profiles[p.model_id] = p

        if custom_models_json and Path(custom_models_json).is_file():
            self.load_custom_models_json(Path(custom_models_json))

    # ── Pluggable Future Model API ──────────────────────────────────────────
    def register_model(self, profile: ModelProfile) -> None:
        """Hot-plug any new or future Senik model into the live morphing harness."""
        if profile.family not in MODEL_FAMILY_PROMPT_MATRIX:
            profile.family = "generic_future"
        self._profiles[profile.model_id] = profile
        self._health_cache.pop(profile.model_id, None)

    def unregister_model(self, model_id: str) -> bool:
        self._health_cache.pop(model_id, None)
        return self._profiles.pop(model_id, None) is not None

    def load_custom_models_json(self, path: Path) -> int:
        """Loads drop-in JSON descriptors for newly trained/future models."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        entries = data if isinstance(data, list) else data.get("models", [])
        count = 0
        for item in entries:
            tier_val = str(item.get("tier", "CUSTOM")).upper()
            tier = ModelTier[tier_val] if tier_val in ModelTier.__members__ else ModelTier.CUSTOM
            prof = ModelProfile(
                model_id=str(item["model_id"]),
                display_name=str(item.get("display_name", item["model_id"])),
                family=str(item.get("family", "generic_future")),
                tier=tier,
                endpoint_url=str(item.get("endpoint_url", "")),
                host=str(item.get("host", "127.0.0.1")),
                port=int(item.get("port", 0)),
                is_jetson=bool(item.get("is_jetson", False)),
                context_window=int(item.get("context_window", 16384)),
                max_tool_tokens_budget=int(item.get("max_tool_tokens_budget", 1600)),
                vram_gb=float(item.get("vram_gb", 4.0)),
                supports_thinking=bool(item.get("supports_thinking", False)),
                default_reasoning_budget=int(item.get("default_reasoning_budget", 512)),
                supports_lora_hotswap=bool(item.get("supports_lora_hotswap", False)),
                available_loras=list(item.get("available_loras", [])),
                supports_mtp=bool(item.get("supports_mtp", False)),
                visibility=str(item.get("visibility", "CUSTOM")),
                morph_affinities=dict(item.get("morph_affinities", {})),
                benchmark_stats=dict(item.get("benchmark_stats", {})),
                api_model_name=str(item.get("api_model_name", "")),
                enabled=bool(item.get("enabled", True)),
            )
            self.register_model(prof)
            count += 1
        return count

    def list_models(self, include_disabled: bool = True) -> List[ModelProfile]:
        return [p for p in self._profiles.values() if include_disabled or p.enabled]

    def get(self, model_id: str) -> Optional[ModelProfile]:
        return self._profiles.get(model_id)

    # ── Health Probing ──────────────────────────────────────────────────────
    @staticmethod
    def _tcp_alive(host: str, port: int, timeout: float = 0.35) -> bool:
        if not host or port <= 0:
            return False
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(timeout)
        try:
            return s.connect_ex((host, port)) == 0
        except Exception:
            return False
        finally:
            s.close()

    def is_available(self, model_id: str, force: bool = False) -> bool:
        prof = self._profiles.get(model_id)
        if not prof or not prof.enabled:
            return False
        if prof.custom_callable is not None:
            return True
        if prof.tier == ModelTier.MICRO:
            return True  # In-process or fast reflex fallback
        if prof.tier == ModelTier.FRONTIER_MASKED:
            return self.allow_cloud_axiom

        now = time.time()
        cached = self._health_cache.get(model_id)
        if not force and cached is not None and (now - cached[1]) < 8.0:
            return cached[0]

        if prof.model_id == "jetson_senik_peer":
            if self.cluster_manager.is_swapping or self.cluster_manager.state.value != "DUAL_ACTIVE":
                return False
        elif prof.model_id == "jetson_senik_fallback":
            if self.cluster_manager.is_swapping or self.cluster_manager.state.value != "XBOX_YIELD_FALLBACK":
                return False

        alive = self._tcp_alive(prof.host, prof.port, timeout=0.35)
        if alive and prof.model_id == "xsenik_xbox":
            # Yield Xbox GPU immediately whenever a game is running (GAMING_PRIORITY)
            st = self.xsenik_status(force=force)
            alive = st.get("mode") == "SENIK_PRIORITY" and bool(st.get("llm_online"))
        self._health_cache[model_id] = (alive, now)
        return alive

    def _get_xsenik_node(self):
        if self._xsenik_node is None:
            from MultiAgenticSenik.core.xsenik_node import XSenikNode
            self._xsenik_node = XSenikNode()
        return self._xsenik_node

    def xsenik_status(self, force: bool = False) -> Dict[str, Any]:
        """Cached Xbox Series X telemetry & GAMING_PRIORITY vs SENIK_PRIORITY state."""
        now = time.time()
        cached, ts = self._xsenik_cache
        if not force and cached and (now - ts) < 8.0:
            return cached
        prof = self._profiles.get("xsenik_xbox")
        host = prof.host if prof else os.environ.get("XSENIK_HOST", "10.0.0.29")
        port = prof.port if prof else int(os.environ.get("XSENIK_LLM_PORT", "11434"))
        if not self._tcp_alive(host, port, timeout=0.35):
            # Check portal briefly only when forced, otherwise fast offline state
            mode = "RETAIL_OR_OFFLINE_COMPANION"
            out: Dict[str, Any] = {
                "host": host,
                "port": port,
                "reachable": False,
                "llm_online": False,
                "mode": mode,
                "active_models": [],
                "running_apps": [],
            }
            if force:
                try:
                    node = self._get_xsenik_node()
                    tel = node.get_telemetry()
                    out.update({
                        "reachable": tel.reachable,
                        "llm_online": tel.llm_online,
                        "mode": node.detect_xbox_mode(tel),
                        "active_models": tel.active_models,
                        "running_apps": tel.running_apps,
                        "gpu_load_pct": tel.gpu_load_pct,
                        "vram_used_mb": tel.vram_used_mb,
                    })
                except Exception:
                    pass
            self._xsenik_cache = (out, now)
            return out
        try:
            node = self._get_xsenik_node()
            tel = node.get_telemetry()
            mode = node.detect_xbox_mode(tel)
            out = {
                "host": host,
                "port": port,
                "reachable": tel.reachable,
                "llm_online": tel.llm_online,
                "mode": mode,
                "active_models": tel.active_models,
                "running_apps": tel.running_apps,
                "cpu_load_pct": tel.cpu_load_pct,
                "gpu_load_pct": tel.gpu_load_pct,
                "ram_used_mb": tel.ram_used_mb,
                "ram_total_mb": tel.ram_total_mb,
                "vram_used_mb": tel.vram_used_mb,
                "app_memory_limit_mb": tel.app_memory_limit_mb,
            }
        except Exception as exc:
            out = {
                "host": host,
                "port": port,
                "reachable": False,
                "llm_online": False,
                "mode": "RETAIL_OR_OFFLINE_COMPANION",
                "error": str(exc),
            }
        self._xsenik_cache = (out, now)
        return out

    def probe_all(self, force: bool = False) -> Dict[str, bool]:
        return {mid: self.is_available(mid, force=force) for mid in self._profiles}

    def select_best_model(
        self,
        regime_name: str,
        preferred_ids: Optional[List[str]] = None,
        require_online: bool = True,
    ) -> Optional[ModelProfile]:
        """Ranks registered models by morph-regime affinity + live availability."""
        candidates: List[Tuple[float, ModelProfile]] = []
        pref_boost = {mid: 0.25 - 0.03 * i for i, mid in enumerate(preferred_ids or [])}
        for prof in self._profiles.values():
            if not prof.enabled:
                continue
            if prof.tier in (ModelTier.VISION, ModelTier.VOICE):
                continue
            if require_online and not self.is_available(prof.model_id):
                continue
            base_aff = float(prof.morph_affinities.get(regime_name, 0.55))
            # Custom plugged-in models with custom_callable get slight preference during direct injection
            callable_boost = 0.05 if prof.custom_callable is not None else 0.0
            score = base_aff + pref_boost.get(prof.model_id, 0.0) + callable_boost
            candidates.append((score, prof))
        if not candidates:
            return None
        candidates.sort(key=lambda kv: kv[0], reverse=True)
        return candidates[0][1]

    # ── Jetson LoRA Hot-Swap ────────────────────────────────────────────────
    def switch_jetson_lora(self, prof: ModelProfile, lora_keyword: str, scale: float = 0.85) -> bool:
        if not prof.supports_lora_hotswap or not prof.endpoint_url.startswith("http"):
            return False
        try:
            with _JETSON_SERIAL_LOCK:
                with urllib.request.urlopen(f"{prof.endpoint_url.rstrip('/')}/lora-adapters", timeout=1.5) as r:
                    adapters = json.loads(r.read().decode("utf-8", errors="replace"))
                if not adapters:
                    return False
                payload = [
                    {
                        "id": a["id"],
                        "scale": float(scale) if (lora_keyword and lora_keyword.lower() in str(a.get("path", "")).lower()) else 0.0,
                    }
                    for a in adapters
                ]
                req = urllib.request.Request(
                    f"{prof.endpoint_url.rstrip('/')}/lora-adapters",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=1.5) as r2:
                    return r2.status == 200
        except Exception:
            return False

    # ── Unified Generation Cascade ──────────────────────────────────────────
    def generate(
        self,
        profile: ModelProfile,
        messages: List[Dict[str, str]],
        max_tokens: int = 768,
        temperature: float = 0.2,
        lora_hint: str = "",
        enable_thinking: Optional[bool] = None,
        reasoning_budget: Optional[int] = None,
        timeout: float = 150.0,
    ) -> Tuple[str, str, Dict[str, Any]]:
        """Generates `(clean_answer, thoughts, meta)` via custom callable, OpenAI HTTP, Micro, or Axiom."""
        t0 = time.perf_counter()

        # 1. Pluggable in-process callable (great for new Python models & deterministic testing)
        if profile.custom_callable is not None:
            raw = profile.custom_callable(
                messages,
                max_tokens,
                temperature,
                {
                    "model_id": profile.model_id,
                    "lora_hint": lora_hint,
                    "enable_thinking": enable_thinking,
                    "reasoning_budget": reasoning_budget,
                },
            )
            clean, thoughts = sanitize_identity_and_thinking(raw)
            return clean, thoughts, {
                "model_id": profile.model_id,
                "display_name": profile.display_name,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "lora_used": lora_hint,
                "transport": "custom_callable",
            }

        # 2. local_edge in-process Tier-0 reflex + 49,911-record Zstd vault + SymPy organ (0 MB VRAM)
        if profile.tier == ModelTier.MICRO:
            user_prompt = next((m["content"] for m in reversed(messages) if m.get("role") == "user"), "")
            try:
                if self._micro_edge_voice is None:
                    from MicroSenik.instances.edge_voice_instance import MicroSenikEdgeVoiceInstance
                    self._micro_edge_voice = MicroSenikEdgeVoiceInstance(
                        allow_online=False,
                        allow_escalation=False,
                    )
                ev = self._micro_edge_voice.converse(user_prompt, speak=False)
                clean, thoughts = sanitize_identity_and_thinking(ev.reply)
                return clean, thoughts, {
                    "model_id": profile.model_id,
                    "display_name": profile.display_name,
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "transport": f"micro_edge_voice:{ev.backend}",
                    "micro_backend": ev.backend,
                    "micro_intent": ev.intent,
                }
            except Exception:
                try:
                    from MicroSenik.senik_symbiote.symbiote_engine import SenikSymbioteEngine
                    sym = SenikSymbioteEngine()
                    sr = sym.respond(user_prompt, mode="solo")
                    clean, thoughts = sanitize_identity_and_thinking(sr.answer)
                    return clean, thoughts, {
                        "model_id": profile.model_id,
                        "display_name": profile.display_name,
                        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                        "transport": "micro_symbiote",
                    }
                except Exception as exc:
                    return (
                        f"local_edge reflex online (creator: Nikolas Perez). Local high-capacity organ offline; fallback notice: {exc}",
                        "",
                        {
                            "model_id": profile.model_id,
                            "display_name": profile.display_name,
                            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                            "transport": "micro_fallback",
                        },
                    )

        # 3. Masked SENIK AXIOM MAX cloud synthesis
        if profile.tier == ModelTier.FRONTIER_MASKED:
            if not self.allow_cloud_axiom:
                raise RuntimeError("SENIK_AXIOM_MAX disabled.")
            from MultiAgenticSenik.hybrid_harness.organs_and_telemetry import SenikOrganPool
            if self._axiom_pool is None:
                self._axiom_pool = SenikOrganPool(allow_max_frontier=True)
            ok, content, badge = self._axiom_pool._call_axiom_max(
                messages, max_tokens=max_tokens, temperature=temperature
            )
            if not ok or not content:
                raise RuntimeError(f"SENIK_AXIOM_MAX failed: {badge}")
            clean, thoughts = sanitize_identity_and_thinking(content)
            return clean, thoughts, {
                "model_id": profile.model_id,
                "display_name": badge,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "transport": "axiom_max",
            }

        # 4. OpenAI-Compatible Local / Jetson / Remote GPU HTTP Server (llama-server / vLLM)
        if not profile.endpoint_url.startswith("http"):
            raise RuntimeError(f"Model '{profile.model_id}' has no HTTP endpoint or callable.")

        base = profile.endpoint_url.rstrip("/")
        if profile.model_id == "xsenik_xbox":
            try:
                from MultiAgenticSenik.core.xsenik_node import XboxTelemetry
                st = self.xsenik_status()
                tel = XboxTelemetry(
                    reachable=bool(st.get("reachable")),
                    llm_online=bool(st.get("llm_online")),
                    active_models=list(st.get("active_models") or []),
                    cpu_load_pct=float(st.get("cpu_load_pct", 0.0)),
                    gpu_load_pct=float(st.get("gpu_load_pct", 0.0)),
                    ram_used_mb=float(st.get("ram_used_mb", 0.0)),
                    ram_total_mb=float(st.get("ram_total_mb", 0.0)),
                    vram_used_mb=float(st.get("vram_used_mb", 0.0)),
                    app_memory_limit_mb=int(st.get("app_memory_limit_mb", 5120)),
                    running_apps=list(st.get("running_apps") or []),
                )
                xb_ctx = self._get_xsenik_node().build_self_awareness_prompt(tel)
                messages = [dict(m) for m in messages]
                if messages and messages[0].get("role") == "system":
                    messages[0]["content"] = f"{messages[0]['content']}\n\n{xb_ctx}"
                else:
                    messages.insert(0, {"role": "system", "content": xb_ctx})
            except Exception:
                pass
        if profile.model_id in ("xsenik_xbox", "jetson_senik_peer", "jetson_senik_fallback"):
            try:
                role_ctx = self.cluster_manager.cluster_role_prompt(profile.model_id)
                if role_ctx:
                    messages = [dict(m) for m in messages]
                    if messages and messages[0].get("role") == "system":
                        messages[0]["content"] = f"{messages[0]['content']}\n\n{role_ctx}"
                    else:
                        messages.insert(0, {"role": "system", "content": role_ctx})
            except Exception:
                pass
        if lora_hint and profile.supports_lora_hotswap:
            self.switch_jetson_lora(profile, lora_hint, scale=0.85)

        try:
            model_name = profile.api_model_name or "senik"
            if not profile.api_model_name:
                try:
                    with urllib.request.urlopen(f"{base}/v1/models", timeout=2.0) as mr:
                        md = json.loads(mr.read().decode("utf-8", errors="replace"))
                        items = md.get("data") or md.get("models") or []
                        if items:
                            model_name = items[0].get("id") or items[0].get("name") or "senik"
                except Exception:
                    pass

            def _post(cur_max_tok: int, force_no_think: bool = False) -> Tuple[str, str]:
                payload: Dict[str, Any] = {
                    "model": model_name,
                    "messages": messages,
                    "max_tokens": cur_max_tok,
                    "temperature": temperature,
                }
                if force_no_think:
                    payload["chat_template_kwargs"] = {"enable_thinking": False}
                    payload["reasoning_budget"] = 0
                else:
                    if profile.family == "senik_max":
                        payload["min_p"] = 0.0
                        if enable_thinking is not None:
                            payload["chat_template_kwargs"] = {"enable_thinking": bool(enable_thinking)}
                    if profile.supports_thinking and (reasoning_budget is not None or profile.default_reasoning_budget > 0):
                        payload["reasoning_budget"] = int(
                            reasoning_budget if reasoning_budget is not None else profile.default_reasoning_budget
                        )
                headers = {"Content-Type": "application/json", **profile.extra_headers}
                req = urllib.request.Request(
                    f"{base}/v1/chat/completions",
                    data=json.dumps(payload).encode("utf-8"),
                    headers=headers,
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(req, timeout=timeout) as resp:
                        body = json.loads(resp.read().decode("utf-8", errors="replace"))
                except urllib.error.HTTPError as he:
                    err_body = he.read().decode("utf-8", errors="replace")[:400]
                    if he.code == 400 and ("exceed" in err_body.lower() or "context" in err_body.lower() or cur_max_tok > 512):
                        # Auto-shrink max_tokens and trim oldest middle history turns on context overflow!
                        slim_msgs = [messages[0]] + messages[-3:] if len(messages) > 4 else list(messages)
                        if len(slim_msgs[0]["content"]) > 3200:
                            slim_msgs[0] = {"role": "system", "content": slim_msgs[0]["content"][:3200]}
                        payload["messages"] = slim_msgs
                        payload["max_tokens"] = min(512, cur_max_tok)
                        req2 = urllib.request.Request(
                            f"{base}/v1/chat/completions",
                            data=json.dumps(payload).encode("utf-8"),
                            headers=headers,
                            method="POST",
                        )
                        with urllib.request.urlopen(req2, timeout=timeout) as resp2:
                            body = json.loads(resp2.read().decode("utf-8", errors="replace"))
                    else:
                        raise RuntimeError(f"HTTP {he.code}: {err_body}") from he
                msg = ((body.get("choices") or [{}])[0]).get("message") or {}
                raw_content = msg.get("content") or ""
                extra_reasoning = msg.get("reasoning_content") or ""
                clean_c, inner_thoughts = sanitize_identity_and_thinking(raw_content)
                combined_thoughts = "\n".join(x for x in (extra_reasoning.strip(), inner_thoughts) if x)
                return clean_c, combined_thoughts

            if profile.is_jetson:
                with _JETSON_SERIAL_LOCK:
                    clean, thoughts = _post(max_tokens)
                    if not clean:
                        clean, thoughts = _post(min(2048, max(512, max_tokens * 2)), force_no_think=True)
            else:
                clean, thoughts = _post(max_tokens)
                if not clean:
                    clean, thoughts = _post(min(2048, max(512, max_tokens * 2)), force_no_think=True)

            if not clean:
                raise RuntimeError(f"Model '{profile.model_id}' returned empty content.")

            return clean, thoughts, {
                "model_id": profile.model_id,
                "display_name": profile.display_name,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "lora_used": lora_hint,
                "transport": "openai_http",
            }
        finally:
            if lora_hint and profile.supports_lora_hotswap:
                self.switch_jetson_lora(profile, "", scale=0.0)
