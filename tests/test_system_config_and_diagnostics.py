"""Offline unit tests for SystemConfigStore, hardware diagnostics, and live config gates."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest

MULTI_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = MULTI_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from MultiAgenticSenik.morph_harness.system_config import SystemConfigStore
from MultiAgenticSenik.morph_harness.system_diagnostics import run_system_diagnostic
from MultiAgenticSenik.morph_harness.tool_registry import ToolRegistry


def _get_version(store: SystemConfigStore) -> int:
    data = store.get() if hasattr(store, "get") else store.snapshot()
    return int(data.get("version", getattr(store, "version", 0)))


def _get_section(store: SystemConfigStore, section: str) -> Dict[str, Any]:
    data = store.get() if hasattr(store, "get") else store.snapshot()
    cfg = data.get("config") if isinstance(data.get("config"), dict) else data
    return dict(cfg.get(section) or {})


def test_system_config_defaults_patch_persist_and_version(tmp_path: Path) -> None:
    cfg_path = tmp_path / "system_config.json"
    store = SystemConfigStore(cfg_path)

    initial_ver = _get_version(store)
    events: List[Dict[str, Any]] = []
    unsub = store.subscribe(lambda snapshot: events.append(dict(snapshot)))

    try:
        patched = store.patch({"engine": {"sovereign_local": True}})
        assert patched is not None
        assert _get_version(store) == initial_ver + 1
        assert _get_section(store, "engine").get("sovereign_local") is True
        assert len(events) >= 1

        # Deep-merge must preserve sibling keys inside the same section
        before_safety = _get_section(store, "safety")
        store.patch({"engine": {"web_search_enabled": False}})
        engine_after = _get_section(store, "engine")
        assert engine_after.get("sovereign_local") is True
        assert engine_after.get("web_search_enabled") is False
        assert _get_section(store, "safety") == before_safety
        assert _get_version(store) == initial_ver + 2

        # Persistence across reload (persisted config values survive; version tracks in-memory mutations)
        reloaded = SystemConfigStore(cfg_path)
        assert reloaded.version == 0
        assert _get_section(reloaded, "engine").get("sovereign_local") is True
        assert _get_section(reloaded, "engine").get("web_search_enabled") is False
    finally:
        if callable(unsub):
            unsub()


def test_system_config_invalid_section_and_range_rejected(tmp_path: Path) -> None:
    store = SystemConfigStore(tmp_path / "system_config.json")

    with pytest.raises(ValueError):
        store.patch({"nonexistent_section": {"foo": True}})

    with pytest.raises(ValueError):
        store.patch({"engine": {"max_steps": 999}})

    with pytest.raises(ValueError):
        store.patch({"safety": {"blast_radius_threshold": 2.5}})


def test_system_config_all_four_presets_and_reset(tmp_path: Path) -> None:
    store = SystemConfigStore(tmp_path / "system_config.json")
    presets = (
        "sovereign_local_ide",
        "companion_vision",
        "max_safety_lockdown",
        "full_autonomous",
    )
    prev_ver = _get_version(store)
    for name in presets:
        store.apply_preset(name)
        cur_ver = _get_version(store)
        assert cur_ver > prev_ver
        prev_ver = cur_ver

    # sovereign_local_ide must enforce sovereign_local=True
    store.apply_preset("sovereign_local_ide")
    assert _get_section(store, "engine").get("sovereign_local") is True

    # max_safety_lockdown must harden safety flags
    store.apply_preset("max_safety_lockdown")
    safety = _get_section(store, "safety")
    assert safety.get("strict_identity_isolation") is True

    # reset() restores defaults and increments version
    before_reset_ver = _get_version(store)
    store.reset()
    assert _get_version(store) >= before_reset_ver + 1


def test_system_diagnostic_refuses_without_consent(tmp_path: Path) -> None:
    profile_path = tmp_path / "hardware_profile.json"
    res = run_system_diagnostic(consent=False, profile_path=profile_path)
    assert isinstance(res, dict)
    assert res.get("ok") is False
    assert res.get("error") == "consent_required"
    assert not profile_path.exists()


@pytest.mark.parametrize(
    "probe_override,expected_hint",
    [
        (
            {
                "os": "linux",
                "arch": "x86_64",
                "ram_gb": 8.0,
                "gpu_name": "",
                "vram_gb": 0.0,
                "cpu_cores": 4,
            },
            "cpu_minimal",
        ),
        (
            {
                "os": "windows",
                "arch": "x86_64",
                "ram_gb": 16.0,
                "gpu": {"vendor": "nvidia", "name": "NVIDIA Quadro P2000", "vram_mb": 4096},
                "cpu_cores": 12,
            },
            "gpu_4gb_compact",
        ),
        (
            {
                "os": "linux",
                "arch": "x86_64",
                "ram_gb": 64.0,
                "gpu": {"vendor": "nvidia", "name": "NVIDIA GeForce RTX 4090", "vram_mb": 24576},
                "cpu_cores": 16,
            },
            "gpu_16gb_plus_max",
        ),
        (
            {
                "os": "darwin",
                "arch": "arm64",
                "ram_gb": 24.0,
                "gpu_name": "Apple M4",
                "vram_gb": 24.0,
                "unified_memory": True,
                "cpu_cores": 10,
            },
            "apple_silicon_unified",
        ),
    ],
)
def test_system_diagnostic_profiles_classify_and_patch(
    tmp_path: Path,
    probe_override: Dict[str, Any],
    expected_hint: str,
) -> None:
    from MultiAgenticSenik.morph_harness.system_diagnostics import apply_tailored_profile

    store = SystemConfigStore(tmp_path / f"cfg_{expected_hint}.json")
    profile_path = tmp_path / f"profile_{expected_hint}.json"
    ver_before = _get_version(store)
    res = run_system_diagnostic(
        consent=True,
        probe_override=probe_override,
        profile_path=profile_path,
    )
    assert isinstance(res, dict)
    assert res.get("ok") is True
    assert profile_path.is_file()
    profile = str(res.get("tier") or "")
    assert expected_hint in profile.lower()
    patch = res.get("config_patch")
    assert isinstance(patch, dict) and len(patch) > 0

    applied = apply_tailored_profile(store, res)
    assert applied.get("ok") is True
    assert _get_version(store) > ver_before
    assert _get_section(store, "hardware").get("active_profile_tier") == profile


def test_live_toggle_blocks_web_and_fetch_url(tmp_path: Path) -> None:
    store = SystemConfigStore(tmp_path / "system_config.json")
    store.patch({"engine": {"sovereign_local": True}})
    reg = ToolRegistry(workspace_root=tmp_path, config_store=store)

    r_search = reg.execute("web_search", {"query": "python docs"}, workspace_root=tmp_path)
    assert r_search.get("ok") is False
    assert r_search.get("blocked_by_config") is True or "blocked_by_config" in json.dumps(r_search)

    r_fetch = reg.execute("fetch_url", {"url": "https://example.com"}, workspace_root=tmp_path)
    assert r_fetch.get("ok") is False
    assert r_fetch.get("blocked_by_config") is True or "blocked_by_config" in json.dumps(r_fetch)

    # Disabling sovereign_local while keeping web_search_enabled=False still blocks web_search
    store.patch({"engine": {"sovereign_local": False, "web_search_enabled": False}})
    r_search_off = reg.execute("web_search", {"query": "python docs"}, workspace_root=tmp_path)
    assert r_search_off.get("ok") is False
    assert r_search_off.get("blocked_by_config") is True or "blocked_by_config" in json.dumps(r_search_off)


def test_live_toggle_safety_flags(tmp_path: Path) -> None:
    from unittest.mock import MagicMock

    from MultiAgenticSenik.morph_harness.autonomous_engine import SenikAutonomousEngine

    store = SystemConfigStore(tmp_path / "system_config.json")
    store.patch({"safety": {"agent_tx_enabled": False, "strict_identity_isolation": False}})
    safety = _get_section(store, "safety")
    assert safety.get("agent_tx_enabled") is False
    assert safety.get("strict_identity_isolation") is False

    ig = MagicMock()
    ig.render_identity_header.return_value = "IDENTITY_HEADER_MARKER"
    eng = SenikAutonomousEngine(config_store=store, identity_graph=ig)
    assert eng.config_store is store

    prompt_relaxed = eng._build_system_prompt(
        tier="tier2_agentic",
        speaker_id="u_guest",
        channel_scope="group_chat",
        strict_identity_isolation=False,
    )
    assert "IDENTITY_HEADER_MARKER" not in prompt_relaxed
    ig.render_identity_header.assert_not_called()

    prompt_strict = eng._build_system_prompt(
        tier="tier2_agentic",
        speaker_id="u_guest",
        channel_scope="group_chat",
        strict_identity_isolation=True,
    )
    assert "IDENTITY_HEADER_MARKER" in prompt_strict
    ig.render_identity_header.assert_called_once_with("u_guest", "group_chat")

    # Verify agent_tx_enabled=False skips creating an AgentTransaction on tier2_agentic
    from unittest.mock import patch as mock_patch

    eng._call_backend = lambda *a, **kw: (
        True,
        {"choices": [{"message": {"role": "assistant", "content": "done"}}]},
        "",
    )  # type: ignore[method-assign]
    with mock_patch("MultiAgenticSenik.morph_harness.autonomous_engine.AgentTransaction") as tx_cls:
        out = eng.run("Fix bug in app.py", workspace_root=tmp_path)
    tx_cls.assert_not_called()
    assert out.tx_state == "NONE"
