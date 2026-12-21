"""Offline unit tests for SessionStore, symbol_search, web_search ranking, 3B->8B escalation, Gateway contracts, and Discord sessions."""
from __future__ import annotations

import asyncio
import json
import sys
import types
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from MultiAgenticSenik.morph_harness.autonomous_engine import SenikAutonomousEngine
from MultiAgenticSenik.morph_harness.session_store import SessionStore
from MultiAgenticSenik.morph_harness.tool_registry import ToolRegistry
from MultiAgenticSenik.senik_discord.config import DiscordBotConfig, FamilyMember
from MultiAgenticSenik.senik_discord.harness_bridge import SenikHarnessBridge


def test_session_store_cross_surface_and_revert(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    edited = ws / "app.py"
    orig_bytes = b"VALUE = 1\r\n"
    edited.write_bytes(orig_bytes)

    backup_dir = tmp_path / "tx_backups"
    backup_dir.mkdir()
    bkp_file = backup_dir / "app.py.orig"
    bkp_file.write_bytes(orig_bytes)

    created = ws / "created.txt"
    store = SessionStore(db_path=tmp_path / "sessions.db", snapshots_dir=tmp_path / "snaps")

    sess = store.create_session(ws, title="Cross Surface", surface="alacritty")
    sid = sess["session_id"]
    assert sid.startswith("ses_")

    listed = store.list_sessions()
    assert any(row["session_id"] == sid for row in listed)

    # Turn 1 (alacritty): edit existing file
    edited.write_bytes(b"VALUE = 2\r\n")
    store.record_turn(
        sid,
        run_id="run_t1",
        surface="alacritty",
        prompt="Update VALUE to 2",
        answer="Updated app.py",
        files_modified=["app.py"],
        diff_preview="-VALUE = 1\n+VALUE = 2",
        tx_state="COMMITTED",
        pre_snapshots={
            "app.py": {"path": str(edited), "existed": True, "backup": str(bkp_file)},
        },
    )

    # Turn 2 (webui): non-mutating check
    store.record_turn(
        sid,
        run_id="run_t2",
        surface="webui",
        prompt="Explain VALUE change",
        answer="VALUE moved from 1 to 2.",
        files_modified=[],
        diff_preview="",
        tx_state="NONE",
    )

    # Turn 3 (discord): create a brand new file
    created.write_text("hello from discord\n", encoding="utf-8")
    store.record_turn(
        sid,
        run_id="run_t3",
        surface="discord",
        prompt="Create created.txt",
        answer="Created created.txt",
        files_modified=["created.txt"],
        diff_preview="+hello from discord",
        tx_state="COMMITTED",
        pre_snapshots={
            "created.txt": {"path": str(created), "existed": False, "backup": None},
        },
    )

    ctx = store.render_session_context(sid)
    assert "[alacritty]" in ctx
    assert "[webui]" in ctx
    assert "[discord]" in ctx
    assert "Update VALUE to 2" in ctx
    assert "Explain VALUE change" in ctx
    assert "Create created.txt" in ctx

    # First revert removes newly created file from turn 3
    rev1 = store.revert_turn(sid)
    assert rev1["ok"] is True
    assert rev1["reverted_run_id"] == "run_t3"
    assert not created.exists()
    assert edited.read_bytes() == b"VALUE = 2\r\n"

    # Second revert skips already-reverted turn 3 and non-snapshot turn 2, restoring exact bytes of turn 1
    rev2 = store.revert_turn(sid)
    assert rev2["ok"] is True
    assert rev2["reverted_run_id"] == "run_t1"
    assert edited.read_bytes() == orig_bytes

    # Explicit double-revert of an already reverted turn fails cleanly
    with pytest.raises(ValueError, match="already reverted"):
        store.revert_turn(sid, run_id="run_t1")

    # Reverting again with no remaining revertible turns fails cleanly
    with pytest.raises(ValueError, match="No revertible turn"):
        store.revert_turn(sid)


def test_symbol_search_python_js_and_blocks_sensitive(tmp_path: Path) -> None:
    (tmp_path / "svc.py").write_text(
        "class WidgetEngine:\n"
        "    pass\n\n"
        "def compute_score(x):\n"
        "    return x * 2\n\n"
        "async def fetch_widget(wid):\n"
        "    return wid\n",
        encoding="utf-8",
    )
    (tmp_path / "ui.js").write_text(
        "function renderWidget(el) { return el; }\n"
        "export function exportWidget(id) { return id; }\n",
        encoding="utf-8",
    )
    # Sensitive files must never be indexed/returned
    (tmp_path / ".env").write_text("def secret_token(): pass\n", encoding="utf-8")
    (tmp_path / "key.pem").write_text("function secretKey() {}\n", encoding="utf-8")

    reg = ToolRegistry(workspace_root=tmp_path)

    r_cls = reg.execute("symbol_search", {"symbol": "WidgetEngine"})
    assert r_cls["ok"] is True
    assert any(m["file"] == "svc.py" and m["kind"] == "class" and m["name"] == "WidgetEngine" for m in r_cls["matches"])

    r_def = reg.execute("symbol_search", {"symbol": "compute_score"})
    assert r_def["ok"] is True
    assert any(m["file"] == "svc.py" and m["name"] == "compute_score" for m in r_def["matches"])

    r_async = reg.execute("symbol_search", {"symbol": "fetch_widget"})
    assert r_async["ok"] is True
    assert any(m["file"] == "svc.py" and m["name"] == "fetch_widget" for m in r_async["matches"])

    r_js_fn = reg.execute("symbol_search", {"symbol": "renderWidget"})
    assert r_js_fn["ok"] is True
    assert any(m["file"] == "ui.js" and m["name"] == "renderWidget" for m in r_js_fn["matches"])

    r_js_exp = reg.execute("symbol_search", {"symbol": "exportWidget"})
    assert r_js_exp["ok"] is True
    assert any(m["file"] == "ui.js" and m["name"] == "exportWidget" for m in r_js_exp["matches"])

    r_env = reg.execute("symbol_search", {"symbol": "secret_token"})
    assert r_env["ok"] is True
    assert r_env["matches"] == []

    r_pem = reg.execute("symbol_search", {"symbol": "secretKey"})
    assert r_pem["ok"] is True
    assert r_pem["matches"] == []


def test_web_search_version_disambiguation_ranking(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_rows = [
        {
            "title": "Python 3.12 Release Notes",
            "href": "https://docs.python.org/3.12/whatsnew/3.12.html",
            "body": "Python 3.12 was released on Oct 2023 with new typing syntax.",
        },
        {
            "title": "Python 3.13.0 Release",
            "href": "https://www.python.org/downloads/release/python-3130/",
            "body": "Python 3.13 was released on Oct 2024 with free-threaded mode and experimental JIT.",
        },
    ]

    class _FakeDDGS:
        def __init__(self, timeout: float = 12.0) -> None:
            self.timeout = timeout

        def __enter__(self) -> "_FakeDDGS":
            return self

        def __exit__(self, exc_type, exc, tb) -> bool:
            return False

        def text(self, query: str, max_results: int = 5) -> List[Dict[str, str]]:
            return list(fake_rows)[:max_results]

    fake_mod = types.ModuleType("ddgs")
    fake_mod.DDGS = _FakeDDGS  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ddgs", fake_mod)

    reg = ToolRegistry(workspace_root=tmp_path)
    out = reg.execute("web_search", {"query": "Python 3.13 release date", "max_results": 2})
    assert out["ok"] is True
    assert len(out["results"]) == 2
    assert "3.13" in out["results"][0]["title"] or "3.13" in out["results"][0]["snippet"]
    assert "3.13" in str(out.get("formatted_bullets") or "")


def test_stall_escalation_3b_to_8b_with_guaranteed_lease_exit(tmp_path: Path) -> None:
    calc = tmp_path / "calc.py"
    calc.write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    test_file = tmp_path / "test_calc.py"
    test_file.write_text(
        "from calc import add\n\n"
        "def test_add():\n"
        "    assert add(2, 3) == 5\n",
        encoding="utf-8",
    )

    lease_events: List[str] = []

    class _FakeLease:
        endpoint = "http://fake-jetson-8b.local:18082"

        def __enter__(self) -> "_FakeLease":
            lease_events.append("enter")
            return self

        def __exit__(self, exc_type, exc, tb) -> bool:
            lease_events.append("exit")
            return False

    pytest_cmd = f'"{sys.executable}" -m pytest -p no:xonsh -q test_calc.py'
    knox_calls = {"i": 0}
    esc_calls = {"i": 0}

    def fake_llm(url: str, payload: Dict[str, Any], timeout: float) -> Dict[str, Any]:
        if "fake-jetson-8b.local" in url:
            esc_calls["i"] += 1
            if esc_calls["i"] == 1:
                return {
                    "choices": [{
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [{
                                "id": "esc_e1",
                                "type": "function",
                                "function": {
                                    "name": "edit_file",
                                    "arguments": json.dumps({
                                        "path": "calc.py",
                                        "old_text": "return a - b",
                                        "new_text": "return a + b",
                                    }),
                                },
                            }],
                        }
                    }]
                }
            if esc_calls["i"] == 2:
                return {
                    "choices": [{
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [{
                                "id": "esc_t1",
                                "type": "function",
                                "function": {
                                    "name": "run_command",
                                    "arguments": json.dumps({"command": pytest_cmd}),
                                },
                            }],
                        }
                    }]
                }
            return {"choices": [{"message": {"role": "assistant", "content": "Fixed add() and pytest passed."}}]}

        # KNOX 3B stalls by failing run_command twice in a row
        knox_calls["i"] += 1
        return {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": f"k_{knox_calls['i']}",
                        "type": "function",
                        "function": {
                            "name": "run_command",
                            "arguments": json.dumps({"command": pytest_cmd}),
                        },
                    }],
                }
            }]
        }

    engine = SenikAutonomousEngine(
        registry=ToolRegistry(workspace_root=tmp_path),
        llm_caller=fake_llm,
        tx_journal_dir=tmp_path / "tx",
        max_local_lease_factory=_FakeLease,
    )
    res = engine.run(
        "Fix the bug in calc.py and run pytest.",
        workspace_root=tmp_path,
        max_steps=6,
        escalate_on_stall=True,
    )
    assert res.ok is True
    assert res.tx_state == "COMMITTED"
    assert res.escalated_to == "jetson_max_local_8b"
    assert lease_events == ["enter", "exit"]
    assert "return a + b" in calc.read_text(encoding="utf-8")


def test_gateway_sessions_and_file_browser_contracts(tmp_path: Path) -> None:
    from MultiAgenticSenik.morph_harness.senik_gateway import create_senik_gateway_app

    ws = tmp_path / "proj"
    ws.mkdir()
    src = ws / "src"
    src.mkdir()
    sample = src / "main.py"
    sample.write_text("print('hi')\n", encoding="utf-8")

    app = create_senik_gateway_app()
    orig_store = getattr(app.state, "session_store", None)
    orig_engine = getattr(app.state, "autonomous_engine", None)
    orig_engine_store = getattr(orig_engine, "session_store", None) if orig_engine is not None else None
    isolated_store = SessionStore(
        db_path=tmp_path / "test_sessions.db",
        snapshots_dir=tmp_path / "test_snaps",
    )
    app.state.session_store = isolated_store
    if orig_engine is not None:
        orig_engine.session_store = isolated_store
    try:
        client = TestClient(app)

        r_create = client.post(
            "/sessions",
            json={"workspace_root": str(ws), "title": "Contract Test", "surface": "webui"},
        )
        assert r_create.status_code == 200
        body = r_create.json()
        assert body["ok"] is True
        sid = body["session_id"]
        assert body["workspace_root"] == str(ws.resolve())
        assert body["title"] == "Contract Test"
        assert body["created_at"]

        r_list = client.get("/sessions")
        assert r_list.status_code == 200
        lj = r_list.json()
        assert lj["ok"] is True
        assert any(s["session_id"] == sid for s in lj["sessions"])

        r_get = client.get(f"/sessions/{sid}")
        assert r_get.status_code == 200
        gj = r_get.json()
        assert gj["ok"] is True
        assert gj["session_id"] == sid
        assert isinstance(gj["turns"], list)
        assert "context_preview" in gj

        # Revert with no revertible turn returns a clean 4xx error
        r_rev = client.post(f"/sessions/{sid}/revert", json={})
        assert r_rev.status_code in (400, 404, 409)

        # File tree endpoint
        r_tree = client.get("/ui/api/tree", params={"workspace": str(ws), "depth": 3})
        assert r_tree.status_code == 200
        assert "main.py" in r_tree.text

        # File read endpoint
        r_file = client.get("/ui/api/file", params={"workspace": str(ws), "path": "src/main.py"})
        assert r_file.status_code == 200
        assert "print('hi')" in r_file.text

        # Path traversal must be rejected with 400 or 403
        r_trav = client.get("/ui/api/file", params={"workspace": str(ws), "path": "../../etc/passwd"})
        assert r_trav.status_code in (400, 403)
    finally:
        if orig_store is None:
            if hasattr(app.state, "session_store"):
                delattr(app.state, "session_store")
        else:
            app.state.session_store = orig_store
        if orig_engine is not None:
            orig_engine.session_store = orig_engine_store


def _make_bot_cfg(tmp_path: Path) -> DiscordBotConfig:
    creator = FamilyMember(
        discord_id="539431523057926165",
        canonical_name="Nikolas",
        canonical_id="u_nik",
        role="creator",
        context="Creator",
        is_creator=True,
    )
    return DiscordBotConfig(
        token="dummy",
        client_id="dummy",
        vip_user_id="539431523057926165",
        gateway_url="http://127.0.0.1:18080",
        family_by_id={"539431523057926165": creator},
        family_by_alias={"nik": creator},
        mode_state_path=tmp_path / "mode.json",
    )


def test_harness_bridge_session_methods_and_escalation_tag(tmp_path: Path) -> None:
    bridge = SenikHarnessBridge(_make_bot_cfg(tmp_path))
    calls: List[Tuple[str, str, Optional[Dict[str, Any]]]] = []

    def fake_http(method: str, path: str, payload: Optional[Dict[str, Any]] = None, **kwargs: Any) -> Dict[str, Any]:
        calls.append((method, path, payload))
        if method == "POST" and path == "/sessions":
            return {"ok": True, "session_id": "ses_abc", "workspace_root": "/repo", "title": "demo", "created_at": "now"}
        if method == "GET" and path == "/sessions":
            return {"ok": True, "sessions": [{"session_id": "ses_abc", "title": "demo", "workspace_root": "/repo", "turn_count": 2}]}
        if method == "POST" and path == "/sessions/ses_abc/run":
            return {"ok": True, "run_id": "run_s1", "session_id": "ses_abc", "status": "queued", "tier": "tier2_agentic"}
        if method == "GET" and path == "/run/run_s1/status":
            return {
                "status": "completed",
                "tx_state": "COMMITTED",
                "result": {
                    "ok": True,
                    "answer": "All tests pass.",
                    "files_modified": ["calc.py"],
                    "tx_state": "COMMITTED",
                    "escalated_to": "jetson_max_local_8b",
                },
            }
        if method == "POST" and path == "/sessions/ses_abc/revert":
            return {"ok": True, "session_id": "ses_abc", "reverted_run_id": "run_s1", "files_restored": ["calc.py"]}
        raise AssertionError(f"Unexpected call: {method} {path}")

    bridge._http_json = fake_http  # type: ignore[method-assign]

    msg_c, res_c = asyncio.run(bridge.create_session("/repo", title="demo"))
    assert res_c["ok"] is True and "ses_abc" in msg_c

    msg_l, res_l = asyncio.run(bridge.list_sessions())
    assert res_l["ok"] is True and "ses_abc" in msg_l

    msg_r, res_r = asyncio.run(bridge.run_autonomous_turn("Fix calc.py", speaker_id="u_nik", session_id="ses_abc", run_id="run_s1"))
    assert res_r["session_id"] == "ses_abc"
    assert res_r["escalated_to"] == "jetson_max_local_8b"
    assert "jetson_max_local_8b" in msg_r
    assert any(m == "POST" and p == "/sessions/ses_abc/run" for m, p, _ in calls)

    msg_v, res_v = asyncio.run(bridge.revert_session_turn("ses_abc"))
    assert res_v["ok"] is True and "calc.py" in msg_v


def test_discord_bot_session_commands_creator_only(tmp_path: Path) -> None:
    from MultiAgenticSenik.senik_discord.bot import SenikDiscordBot

    bridge = MagicMock()
    bridge.create_session = AsyncMock(return_value=("Created session `ses_99`", {"ok": True, "session_id": "ses_99"}))
    bridge.list_sessions = AsyncMock(return_value=("**Autonomous Sessions**\n- `ses_99`", {"ok": True, "sessions": []}))
    bridge.revert_session_turn = AsyncMock(return_value=("Reverted `run_1`. Restored: `a.py`", {"ok": True, "files_restored": ["a.py"]}))

    bot = SenikDiscordBot(_make_bot_cfg(tmp_path), bridge=bridge)
    bot._should_respond = lambda msg: True  # type: ignore[method-assign]
    bot._is_duplicate_message = lambda msg: False  # type: ignore[method-assign]

    def _mk_msg(author_id: int, content: str, channel_id: int = 42, mid: int = 1) -> MagicMock:
        m = MagicMock()
        m.id = mid
        m.author.id = author_id
        m.channel.id = channel_id
        m.content = content
        m.attachments = []
        m.reply = AsyncMock()
        return m

    # Non-creator blocked
    m_deny = _mk_msg(999999, "!session new C:/repo", mid=1)
    asyncio.run(bot.on_message(m_deny))
    bridge.create_session.assert_not_awaited()
    assert "Only the creator" in m_deny.reply.call_args.args[0]

    # Creator creates, lists, binds, and reverts
    m_new = _mk_msg(539431523057926165, "!session new C:/repo", mid=2)
    asyncio.run(bot.on_message(m_new))
    assert bot._channel_sessions[42] == "ses_99"
    assert "ses_99" in m_new.reply.call_args.args[0]

    m_list = _mk_msg(539431523057926165, "!session list", mid=3)
    asyncio.run(bot.on_message(m_list))
    bridge.list_sessions.assert_awaited_once()

    m_use = _mk_msg(539431523057926165, "!session use ses_other", mid=4)
    asyncio.run(bot.on_message(m_use))
    assert bot._channel_sessions[42] == "ses_other"

    m_rev = _mk_msg(539431523057926165, "!revert", mid=5)
    asyncio.run(bot.on_message(m_rev))
    bridge.revert_session_turn.assert_awaited_once_with("ses_other")
