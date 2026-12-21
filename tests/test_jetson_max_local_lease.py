"""Unit tests for promoted Jetson Senik Maximum Local swapped-lease configuration."""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from MultiAgenticSenik.morph_harness.jetson_max_local_lease import (
    MAX_LOCAL_CONFIG,
    PAUSED_SERVICES,
    build_default_sampling,
    build_launch_command,
)


def test_promoted_max_local_config_locked() -> None:
    assert MAX_LOCAL_CONFIG.ctx == 12288
    assert MAX_LOCAL_CONFIG.kv_k == "q8_0"
    assert MAX_LOCAL_CONFIG.kv_v == "q4_0"
    assert MAX_LOCAL_CONFIG.cache_reuse == 256
    assert MAX_LOCAL_CONFIG.lora_scale == 0.5
    assert MAX_LOCAL_CONFIG.temperature == 0.2
    assert MAX_LOCAL_CONFIG.repeat_penalty == 1.1
    assert MAX_LOCAL_CONFIG.mem_floor_mib == 256
    assert PAUSED_SERVICES == ("senik-general-chat.service",)


def test_build_launch_command_and_sampling() -> None:
    cmd = build_launch_command()
    joined = " ".join(cmd)
    assert "-c 12288" in joined
    assert "-ctk q8_0" in joined
    assert "-ctv q4_0" in joined
    assert "-np 1" in joined
    assert "-fa auto" in joined
    assert "--cache-reuse 256" in joined
    assert "--lora-init-without-apply" in joined
    assert "granite-4.2-8b-IQ4_XS.gguf" in joined
    assert "granite-4.2-8b-senik-max-v1-lora-f16.gguf" in joined

    sampling = build_default_sampling()
    assert sampling["temperature"] == 0.2
    assert sampling["repeat_penalty"] == 1.1
    assert sampling["chat_template_kwargs"] == {"enable_thinking": False}


def test_max_local_lease_lifecycle_releases_on_exception(tmp_path: Path) -> None:
    import pytest
    from MultiAgenticSenik.morph_harness.inner_state import InnerStateBus
    from MultiAgenticSenik.morph_harness.senik_maximum.workflow_runner import run_with_jetson_max_local_lease

    events: list[str] = []

    class _FakeLease:
        def acquire(self):
            events.append("acquire")
            return {"ok": True}

        def release(self):
            events.append("release")
            return {"released": True}

    bus = InnerStateBus(state_path=tmp_path / "inner_state.json")
    seen_during_run: dict = {}

    def _boom_workflow(prompt: str, **kwargs):
        snap = bus.snapshot()
        seen_during_run["task"] = snap["current_task"]
        seen_during_run["load"] = snap["cognitive_load"]
        events.append("run")
        raise RuntimeError("simulated workflow failure")

    with pytest.raises(RuntimeError, match="simulated workflow failure"):
        run_with_jetson_max_local_lease(
            "Fix module",
            lease=_FakeLease(),
            inner_state_bus=bus,
            workflow_fn=_boom_workflow,
        )

    assert events == ["acquire", "run", "release"]
    assert seen_during_run == {"task": "maximum_local_lease", "load": 0.85}
    after = bus.snapshot()
    assert after["current_task"] == "idle"
    assert after["cognitive_load"] == 0.2
