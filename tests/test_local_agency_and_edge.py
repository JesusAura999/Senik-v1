"""Offline unit tests for LocalAgencyDaemon, edit recovery, edge telemetry, watchdog, lease, and Discord controls."""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import AsyncMock, MagicMock

MULTI_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = MULTI_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from MultiAgenticSenik.morph_harness.agency_daemon import LocalAgencyDaemon
from MultiAgenticSenik.morph_harness.edge_optimizer import collect_edge_telemetry
from MultiAgenticSenik.morph_harness.jetson_max_local_lease import (
    JetsonMaxLocalLease,
    MaxLocalConfig,
    PAUSED_SERVICES,
)
from MultiAgenticSenik.morph_harness.tool_registry import ToolRegistry
from MultiAgenticSenik.morph_harness.watchdog import ClusterWatchdog
from MultiAgenticSenik.senik_discord.bot import SenikDiscordBot
from MultiAgenticSenik.senik_discord.config import DiscordBotConfig, FamilyMember
from MultiAgenticSenik.senik_discord.harness_bridge import SenikHarnessBridge


def _make_bot_cfg(tmp_path: Path) -> DiscordBotConfig:
    creator = FamilyMember(
        discord_id="1234567890",
        canonical_name="Creator",
        canonical_id="u_creator",
        role="creator",
        context="",
        is_creator=True,
    )
    return DiscordBotConfig(
        token="offline-test-token",
        client_id="0",
        vip_user_id="1234567890",
        gateway_url="http://127.0.0.1:18080",
        family_by_id={creator.discord_id: creator},
        family_by_alias={"creator": creator},
        debounce_seconds=0.05,
        lock_path=tmp_path / "discord.lock",
        mode_state_path=tmp_path / "mode.json",
    )


def test_local_agency_catches_failing_test_and_distillation_ready(tmp_path: Path) -> None:
    from MultiAgenticSenik.morph_harness.system_config import SystemConfigStore

    repo = tmp_path / "sample_repo"
    repo.mkdir()
    (repo / "test_fail.py").write_text("def test_boom():\n    assert 1 == 2\n", encoding="utf-8")

    queue = tmp_path / "distillation_queue.jsonl"
    row = {
        "prompt": "Explain Python generators",
        "chosen_maximum": "Generators yield values lazily using the yield keyword.",
        "rejected_local": "idk",
        "resolved": True,
    }
    queue.write_text(json.dumps(row) + "\n", encoding="utf-8")

    store = SystemConfigStore(tmp_path / "system_config.json")
    store.patch({
        "agency": {
            "enabled": True,
            "watched_workspaces": [str(repo)],
            "watchers": {
                "repo_tests": True,
                "cluster_health": False,
                "distillation_ready": True,
            },
        }
    })

    daemon = LocalAgencyDaemon(
        config_store=store,
        distillation_queue_path=queue,
    )
    res = daemon.run_tick(force=True)
    assert isinstance(res, dict)
    assert res.get("skipped") is False
    alerts = list(res.get("new_alerts") or daemon.get_status().get("alerts") or [])
    kinds = {str(a.get("kind") or "") for a in alerts if isinstance(a, dict)}
    assert "repo_test_failure" in kinds
    assert "distillation_ready" in kinds


def test_local_agency_disabled_skips_and_ring_buffer_caps_at_50(tmp_path: Path) -> None:
    from MultiAgenticSenik.morph_harness.system_config import SystemConfigStore

    store = SystemConfigStore(tmp_path / "system_config.json")
    store.patch({"agency": {"enabled": False, "watchers": {"repo_tests": False, "cluster_health": False, "distillation_ready": False}}})
    daemon = LocalAgencyDaemon(config_store=store)
    skipped = daemon.run_tick(force=False)
    assert isinstance(skipped, dict)
    assert skipped.get("skipped") is True
    assert skipped.get("reason") == "agency_disabled"

    # Alert ring buffer must cap at 50 entries
    for idx in range(75):
        daemon._alerts.append({"kind": "synthetic_alert", "detail": f"event {idx}"})
    status = daemon.get_status()
    alerts = list(status.get("alerts") or [])
    assert len(alerts) == 50


def test_tool_edit_file_whitespace_recovery_and_miss_hint(tmp_path: Path) -> None:
    target = tmp_path / "sample.py"
    target.write_text(
        "def alpha():\n"
        "    value = 1\n"
        "    return value + 1\n",
        encoding="utf-8",
    )
    reg = ToolRegistry(workspace_root=tmp_path)

    # Unique whitespace-normalized recovery (trailing spaces / slight indent drift)
    ok_res = reg._tool_edit_file(
        {
            "path": "sample.py",
            "old_text": "def alpha():  \n  value = 1\n  return value + 1",
            "new_text": "def alpha():\n    value = 2\n    return value + 1",
        },
        root=tmp_path,
        tx=None,
    )
    assert ok_res.get("ok") is True
    assert "value = 2" in target.read_text(encoding="utf-8")

    # Miss returns helpful surrounding-line hint
    miss_res = reg._tool_edit_file(
        {
            "path": "sample.py",
            "old_text": "def alpha():\n    value = 999\n    return value + 1",
            "new_text": "def alpha():\n    return 0",
        },
        root=tmp_path,
        tx=None,
    )
    assert miss_res.get("ok") is False
    err_txt = str(miss_res.get("error") or "") + " " + json.dumps(miss_res.get("hint") or "")
    assert "alpha" in err_txt or "value" in err_txt or "line" in err_txt.lower()


def test_edge_telemetry_schema_clean() -> None:
    tel = collect_edge_telemetry()
    assert isinstance(tel, dict)
    raw = json.dumps(tel).lower()
    forbidden_port = ":" + "18091"
    forbidden_tok_a = "ma" + "cro_senik"
    forbidden_tok_b = "ma" + "cro-senik"
    assert forbidden_port not in raw
    assert forbidden_tok_a not in raw
    assert forbidden_tok_b not in raw


def test_jetson_max_local_lease_default_paused_services(tmp_path: Path) -> None:
    from MultiAgenticSenik.morph_harness.system_config import SystemConfigStore

    assert PAUSED_SERVICES == ("senik-general-chat.service",)
    cfg_default = MaxLocalConfig()
    assert cfg_default.paused_services == ("senik-general-chat.service",)

    store = SystemConfigStore(tmp_path / "system_config.json")
    store.patch({"hardware": {"extra_pause_services": ["cfg-extra.service"]}})
    lease = JetsonMaxLocalLease(
        cfg_default,
        extra_pause_services=("arg-extra.service",),
        config_store=store,
    )
    eff = lease._effective_paused_services()
    assert eff == ("senik-general-chat.service", "arg-extra.service", "cfg-extra.service")


def test_cluster_watchdog_probes_only_primary_nodes(monkeypatch: Any) -> None:
    probed: List[str] = []

    def fake_probe(self: ClusterWatchdog, base_url: str) -> bool:
        probed.append(base_url)
        return True

    monkeypatch.setattr(ClusterWatchdog, "_probe_health", fake_probe)
    wd = ClusterWatchdog()
    status = wd.check_status()

    legacy_key = "jetson_" + "18091"
    legacy_port = ":" + "18091"
    assert "knox_18091" in status
    assert "jetson_8082" in status
    assert legacy_key not in status
    assert all(legacy_port not in u for u in probed)
    assert len(probed) == 2


def test_harness_bridge_config_edge_agency_helpers(tmp_path: Path) -> None:
    bridge = SenikHarnessBridge(_make_bot_cfg(tmp_path))
    calls: List[Tuple[str, str, Optional[Dict[str, Any]]]] = []

    def fake_http(
        method: str,
        path: str,
        payload: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        calls.append((method, path, payload))
        if method == "GET" and path == "/config":
            return {"ok": True, "version": 3, "preset": "sovereign_local_ide", "config": {"engine": {"sovereign_local": True}}}
        if method == "PATCH" and path == "/config":
            return {"ok": True, "version": 4, "config": payload}
        if method == "POST" and path == "/config/preset":
            return {"ok": True, "version": 5, "preset": (payload or {}).get("preset")}
        if method == "GET" and path == "/edge/telemetry":
            return {"ok": True, "ram_available_mib": 2048.0, "profile": "compact"}
        if method == "GET" and path == "/agency/status":
            return {"ok": True, "enabled": True, "running": True, "tick_count": 7, "alerts": [{"kind": "repo_test_failure", "message": "1 failed"}]}
        if method == "POST" and path == "/agency/tick":
            return {"ok": True, "alerts": [{"kind": "distillation_ready", "message": "2 ready"}]}
        raise AssertionError(f"Unexpected call: {method} {path}")

    bridge._http_json = fake_http  # type: ignore[method-assign]

    txt_cfg, res_cfg = asyncio.run(bridge.get_config())
    assert res_cfg["ok"] is True and "sovereign_local_ide" in txt_cfg

    txt_pat, res_pat = asyncio.run(bridge.patch_config({"engine": {"sovereign_local": False}}))
    assert res_pat["ok"] is True and "v4" in txt_pat

    txt_pre, res_pre = asyncio.run(bridge.apply_preset("companion_vision"))
    assert res_pre["ok"] is True and "companion_vision" in txt_pre

    txt_edge, res_edge = asyncio.run(bridge.get_edge_telemetry())
    assert res_edge["ok"] is True and "Edge Telemetry" in txt_edge

    txt_ag, res_ag = asyncio.run(bridge.get_agency_status())
    assert res_ag["ok"] is True and "repo_test_failure" in txt_ag

    txt_tk, res_tk = asyncio.run(bridge.trigger_agency_tick())
    assert res_tk["ok"] is True and "distillation_ready" in txt_tk

    assert ("GET", "/config", None) in calls
    assert ("PATCH", "/config", {"engine": {"sovereign_local": False}}) in calls
    assert ("POST", "/config/preset", {"preset": "companion_vision"}) in calls
    assert ("GET", "/edge/telemetry", None) in calls
    assert ("GET", "/agency/status", None) in calls
    assert ("POST", "/agency/tick", {}) in calls


def test_discord_bot_control_commands_creator_only(tmp_path: Path) -> None:
    bridge = MagicMock()
    bridge.get_config = AsyncMock(return_value=("**System Config** (v1)", {"ok": True}))
    bridge.patch_config = AsyncMock(return_value=("Updated config (v2)", {"ok": True}))
    bridge.apply_preset = AsyncMock(return_value=("Applied preset `companion_vision`.", {"ok": True}))
    bridge.get_edge_telemetry = AsyncMock(return_value=("**Edge Telemetry**", {"ok": True}))
    bridge.get_agency_status = AsyncMock(return_value=("**Local Agency**", {"ok": True}))
    bridge.trigger_agency_tick = AsyncMock(return_value=("Agency tick completed.", {"ok": True}))

    bot = SenikDiscordBot(_make_bot_cfg(tmp_path), bridge=bridge)
    bot._should_respond = lambda msg: True  # type: ignore[method-assign]
    bot._is_duplicate_message = lambda msg: False  # type: ignore[method-assign]

    def _mk_msg(author_id: int, content: str, mid: int) -> MagicMock:
        m = MagicMock()
        m.id = mid
        m.author.id = author_id
        m.channel.id = 77
        m.content = content
        m.attachments = []
        m.reply = AsyncMock()
        return m

    # Non-creator denied on every new command
    denied_cmds = [
        "!config",
        "!toggle engine.sovereign_local on",
        "!preset companion_vision",
        "!local on",
        "!edge",
        "!agency",
        "!agency tick",
    ]
    for idx, cmd in enumerate(denied_cmds, start=1):
        m = _mk_msg(999999, cmd, mid=idx)
        asyncio.run(bot.on_message(m))
        assert "Only the creator" in m.reply.call_args.args[0]
    bridge.get_config.assert_not_awaited()
    bridge.patch_config.assert_not_awaited()
    bridge.apply_preset.assert_not_awaited()
    bridge.get_edge_telemetry.assert_not_awaited()
    bridge.get_agency_status.assert_not_awaited()
    bridge.trigger_agency_tick.assert_not_awaited()

    # Creator allowed
    creator_id = 1234567890
    asyncio.run(bot.on_message(_mk_msg(creator_id, "!config", 101)))
    bridge.get_config.assert_awaited_once()

    asyncio.run(bot.on_message(_mk_msg(creator_id, "!toggle engine.web_search_enabled off", 102)))
    bridge.patch_config.assert_awaited_with({"engine": {"web_search_enabled": False}})

    asyncio.run(bot.on_message(_mk_msg(creator_id, "!preset companion_vision", 103)))
    bridge.apply_preset.assert_awaited_once_with("companion_vision")

    asyncio.run(bot.on_message(_mk_msg(creator_id, "!local on", 104)))
    bridge.patch_config.assert_awaited_with({"engine": {"sovereign_local": True}})

    asyncio.run(bot.on_message(_mk_msg(creator_id, "!edge", 105)))
    bridge.get_edge_telemetry.assert_awaited_once()

    asyncio.run(bot.on_message(_mk_msg(creator_id, "!agency", 106)))
    bridge.get_agency_status.assert_awaited_once()

    asyncio.run(bot.on_message(_mk_msg(creator_id, "!agency tick", 107)))
    bridge.trigger_agency_tick.assert_awaited_once()
