#!/usr/bin/env python3
"""Regression unit tests for the 6 Adversarial Bug-Hunt fixes (v1.0.3)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

MULTI = Path(__file__).resolve().parents[1]
ROOT = MULTI.parent
for p in (str(MULTI), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from MultiAgenticSenik.morph_harness.autonomous_engine import SenikAutonomousEngine
from MultiAgenticSenik.morph_harness.repo_map import expand_at_file_mentions
from MultiAgenticSenik.morph_harness.system_config import SystemConfigStore
from MultiAgenticSenik.morph_harness.tool_registry import ToolRegistry
from MultiAgenticSenik.senik_discord.bot import chunk_discord_text


def test_patch_rejects_all_three_engine_tiers_off(tmp_path: Path) -> None:
    store = SystemConfigStore(config_path=tmp_path / "cfg.json")
    with pytest.raises(ValueError, match="At least one engine tier"):
        store.patch({"engine": {"tier0_enabled": False, "tier1_enabled": False, "tier2_enabled": False}})


def test_missing_at_file_fast_fails_without_llm_call(tmp_path: Path) -> None:
    _, refs, blocked, missing = expand_at_file_mentions(
        "Explain @does_not_exist_xyz_99.py", tmp_path, return_missing=True
    )
    assert refs == [] and blocked == [] and missing == ["does_not_exist_xyz_99.py"]

    called = {"n": 0}

    def fail_if_called(*args, **kwargs):
        called["n"] += 1
        raise AssertionError("LLM should not be called on missing @file")

    engine = SenikAutonomousEngine(
        registry=ToolRegistry(workspace_root=tmp_path),
        llm_caller=fail_if_called,
        tx_journal_dir=tmp_path / "tx",
    )
    res = engine.run("Explain @does_not_exist_xyz_99.py", workspace_root=tmp_path)
    assert res.ok is False
    assert called["n"] == 0
    assert "File not found in workspace" in res.answer
    assert "does_not_exist_xyz_99.py" in res.answer


def test_non_creator_group_chat_forbids_hardware_boilerplate(tmp_path: Path) -> None:
    captured = {}

    def fake_llm(url, payload, timeout):
        captured["sys"] = payload["messages"][0]["content"]
        return {"choices": [{"message": {"role": "assistant", "content": "Hey Key! Doing great, what's up?"}}]}

    engine = SenikAutonomousEngine(
        registry=ToolRegistry(workspace_root=tmp_path),
        llm_caller=fake_llm,
        tx_journal_dir=tmp_path / "tx",
    )
    res = engine.run(
        "Hey Senik, it's Key! How are you doing?",
        surface="discord",
        speaker_id="999999",
        speaker_name="Lowered ELITE35",
        is_creator=False,
        channel_scope="group_chat",
        workspace_root=tmp_path,
    )
    assert res.ok is True
    sys_msg = captured["sys"]
    assert "never mention KNOX, Jetson, RAM, VRAM, sealed, locked down, domains, or ports" in sys_msg


def test_chunk_discord_text_balances_code_fences() -> None:
    body = "\n".join(f"def func_{i}(x):\n    return x + {i}" for i in range(95))
    long_msg = f"Here is the code:\n```python\n{body}\n```\nDone!"
    assert len(long_msg) > 2500
    chunks = chunk_discord_text(long_msg, limit=1900)
    assert len(chunks) >= 2
    for ch in chunks:
        assert len(ch) <= 1950
        fence_lines = [ln for ln in ch.splitlines() if ln.lstrip().startswith("```")]
        assert len(fence_lines) % 2 == 0, f"Unbalanced fence in chunk: {ch[:120]!r}"


def test_cli_repl_rejects_unknown_slash_command_locally(capsys) -> None:
    from MultiAgenticSenik.morph_harness import cli_repl
    import io

    old_stdin = sys.stdin
    try:
        sys.stdin = io.StringIO("/unknowncmd\n/exit\n")
        rc = cli_repl.run_repl(
            gateway="http://127.0.0.1:18080",
            active_workspace=None,
            active_session=None,
            speaker=None,
            scope="repo_work",
            max_steps=4,
            auto_approve=False,
            auto_deny=False,
            escalate_on_stall=False,
        )
    finally:
        sys.stdin = old_stdin
    assert rc == 0
    out = capsys.readouterr().out
    assert "Unknown command '/unknowncmd'" in out


def test_expand_at_file_mentions_ignores_prior_context(tmp_path: Path) -> None:
    prompt = "[Prior context: U: Explain @missing_file_123.py -> A: File not found]\n\nDelete temp_dummy.txt"
    _, refs, blocked, missing = expand_at_file_mentions(prompt, tmp_path, return_missing=True)
    assert refs == []
    assert blocked == []
    assert missing == []

