"""Unit tests for OrthogonalLoRARouter, blend suppression, and GET /lora-blend."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi.testclient import TestClient

_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from MultiAgenticSenik.morph_harness.jetson_max_local_lease import (
    MaxLocalConfig,
    build_launch_command,
)
from MultiAgenticSenik.morph_harness.lora_router import (
    OrthogonalLoRARouter,
    build_lora_adapters_payload,
)
from MultiAgenticSenik.morph_harness.senik_gateway import create_senik_gateway_app


def test_deterministic_harness_overrides() -> None:
    router = OrthogonalLoRARouter(embed_fn=lambda _: None, max_total_scale=2.0)
    router.route("patch", harness_mode="senik_patch")
    assert router.route("anything", harness_mode="agent_tools") == {"soul": 0.0, "coder": 0.3, "tools": 0.8}
    assert router.route("anything", harness_mode="senik_patch") == {"soul": 0.1, "coder": 0.75, "tools": 0.35}
    assert router.route("anything", harness_mode="discord_chat") == {"soul": 0.85, "coder": 0.0, "tools": 0.1}
    assert router.last_blend["lane"] == "discord_chat"


def test_default_norm_budget_cap_normalizes_proportionally() -> None:
    router = OrthogonalLoRARouter(embed_fn=lambda _: None)  # default max_total_scale=0.65
    assert router.max_total_scale == 0.65
    capped = router.route("anything", harness_mode="senik_patch")  # raw sum = 1.20
    assert sum(capped.values()) <= 0.6501
    # Proportions preserved: coder > tools > soul
    assert capped["coder"] > capped["tools"] > capped["soul"] > 0.0


def test_embedding_similarity_routing_and_offline_fallback() -> None:
    def fake_embed(text: str) -> Optional[List[float]]:
        low = text.lower()
        if any(k in low for k in ("pytest", "refactor", "python", "algorithm")):
            return [0.0, 1.0, 0.0]
        if any(k in low for k in ("json", "schema", "tool", "telemetry")):
            return [0.0, 0.0, 1.0]
        return [1.0, 0.0, 0.0]

    r_emb = OrthogonalLoRARouter(embed_fn=fake_embed)
    scales_code = r_emb.route("refactor this python module")
    assert scales_code["coder"] > scales_code["soul"]
    assert r_emb.last_blend["source"] == "embedding"

    r_off = OrthogonalLoRARouter(embed_url="http://127.0.0.1:19998/v1/embeddings", embed_timeout_s=0.05)
    scales_fb = r_off.route("hey friend feeling tired after chatting")
    assert scales_fb["soul"] > scales_fb["coder"]
    assert r_off.last_blend["source"] == "heuristic"


def test_redundant_post_suppression_delta_below_005() -> None:
    calls: List[List[Dict[str, Any]]] = []
    router = OrthogonalLoRARouter(embed_fn=lambda _: None)
    id_map = {"soul": 0, "coder": 1, "tools": 2}

    p1 = build_lora_adapters_payload({"soul": 0.5, "coder": 0.2, "tools": 0.3}, id_map)
    r1 = router.apply_lora_blend("http://127.0.0.1:18082", p1, post_fn=lambda u, p, t: calls.append(p))
    assert r1["skipped"] is False and len(calls) == 1

    # Delta 0.02 < 0.05 -> suppressed
    p2 = build_lora_adapters_payload({"soul": 0.52, "coder": 0.2, "tools": 0.3}, id_map)
    r2 = router.apply_lora_blend("http://127.0.0.1:18082", p2, post_fn=lambda u, p, t: calls.append(p))
    assert r2["skipped"] is True and len(calls) == 1

    # Delta 0.20 >= 0.05 -> sent
    p3 = build_lora_adapters_payload({"soul": 0.72, "coder": 0.2, "tools": 0.3}, id_map)
    r3 = router.apply_lora_blend("http://127.0.0.1:18082", p3, post_fn=lambda u, p, t: calls.append(p))
    assert r3["skipped"] is False and len(calls) == 2


def test_multi_lora_preload_and_gateway_lora_blend_endpoint() -> None:
    cfg = MaxLocalConfig(extra_loras=("/mnt/data_vault/coder.gguf", "/mnt/data_vault/tools.gguf"))
    cmd = " ".join(build_launch_command(cfg))
    assert cmd.count("--lora ") == 3
    assert "--lora-init-without-apply" in cmd

    app = create_senik_gateway_app()
    router = OrthogonalLoRARouter(embed_fn=lambda _: None, max_total_scale=2.0)
    router.route("patch", harness_mode="senik_patch")
    app.state.lora_router = router
    client = TestClient(app)
    r = client.get("/lora-blend")
    assert r.status_code == 200
    body = r.json()
    assert body["lane"] == "senik_patch"
    assert body["scales"] == {"soul": 0.1, "coder": 0.75, "tools": 0.35}
