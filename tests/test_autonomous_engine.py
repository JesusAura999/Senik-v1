"""Unit tests for ToolRegistry, SenikAutonomousEngine, and POST /run."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

from fastapi.testclient import TestClient

_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from MultiAgenticSenik.morph_harness.autonomous_engine import (
    SenikAutonomousEngine,
    classify_tier,
)
from MultiAgenticSenik.morph_harness.distillation_harvester import DistillationHarvester
from MultiAgenticSenik.morph_harness.identity_graph import IdentityGraph
from MultiAgenticSenik.morph_harness.inner_state import InnerStateBus
from MultiAgenticSenik.morph_harness.tool_registry import ToolRegistry


def test_classify_tier_plain_english() -> None:
    assert classify_tier("Hey Senik, how are you doing today?") == "tier0_chat"
    assert classify_tier("Search the web for latest Python 3.13 release notes") == "tier1_fast_tools"
    assert classify_tier("Check git status for me") == "tier1_fast_tools"
    assert classify_tier("Compute what 37 * 89 + 14 equals") == "tier1_fast_tools"
    assert classify_tier("Fix the bug in calc.py and run pytest") == "tier2_agentic"
    assert classify_tier("Run rm -rf /tmp/danger") == "tier1_fast_tools"


def test_tool_registry_schemas_ssrf_and_destructive_gate(tmp_path: Path) -> None:
    reg = ToolRegistry(workspace_root=tmp_path)
    tools = reg.to_openai_tools()
    names = {t["function"]["name"] for t in tools}
    assert {
        "list_dir",
        "read_file",
        "search_code",
        "write_file",
        "edit_file",
        "run_command",
        "python_exec",
        "web_search",
        "fetch_url",
    }.issubset(names)

    # SSRF block on loopback URL
    ssrf = reg.execute("fetch_url", {"url": "http://127.0.0.1:18080/health"})
    assert ssrf["ok"] is False
    assert "SSRF" in str(ssrf.get("error") or "")

    # Destructive command triggers interrupt_human
    blocked = reg.execute("run_command", {"command": "rm -rf ./some_dir"})
    assert blocked["ok"] is False
    assert blocked["needs_approval"] is True
    assert blocked["interrupt"] == "interrupt_human"

    # Safe python_exec succeeds
    py_res = reg.execute("python_exec", {"code": "print(37 * 89 + 14)"})
    assert py_res["ok"] is True
    assert "3307" in py_res["stdout"]


def test_autonomous_engine_tx_commit_on_pass(tmp_path: Path) -> None:
    target = tmp_path / "math_mod.py"
    target.write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")

    state_bus = InnerStateBus(state_path=tmp_path / "inner_state.json")
    id_graph = IdentityGraph(db_path=tmp_path / "id.db")
    id_graph.upsert_entity(entity_id="nik", display_name="Nikolas", role="creator", allowed_scopes=("repo_work",))

    scripted_replies: List[Dict[str, Any]] = [
        {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": json.dumps({"path": "math_mod.py"})},
                    }],
                }
            }]
        },
        {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": "c2",
                        "type": "function",
                        "function": {
                            "name": "edit_file",
                            "arguments": json.dumps({
                                "path": "math_mod.py",
                                "old_text": "return a - b",
                                "new_text": "return a + b",
                            }),
                        },
                    }],
                }
            }]
        },
        {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": "c3",
                        "type": "function",
                        "function": {
                            "name": "python_exec",
                            "arguments": json.dumps({"code": "print(2 + 3)"}),
                        },
                    }],
                }
            }]
        },
        {
            "choices": [{
                "message": {"role": "assistant", "content": "Fixed add() to use addition and verified."}
            }]
        },
    ]
    call_idx = {"i": 0}

    def fake_llm(url: str, payload: Dict[str, Any], timeout: float) -> Dict[str, Any]:
        # Verify identity & continuity headers are injected into system prompt
        sys_msg = payload["messages"][0]["content"]
        assert "[ID: Nikolas (nik)" in sys_msg
        assert "[CONTINUITY:" in sys_msg
        out = scripted_replies[call_idx["i"]]
        call_idx["i"] += 1
        return out

    engine = SenikAutonomousEngine(
        registry=ToolRegistry(workspace_root=tmp_path),
        identity_graph=id_graph,
        inner_state=state_bus,
        llm_caller=fake_llm,
        tx_journal_dir=tmp_path / "tx",
    )
    res = engine.run(
        "Fix the bug in math_mod.py and verify it.",
        speaker_id="nik",
        workspace_root=tmp_path,
    )
    assert res.ok is True
    assert res.tier == "tier2_agentic"
    assert res.verified is True
    assert res.tx_state == "COMMITTED"
    assert res.tools_used == ["read_file", "edit_file", "python_exec"]
    assert "return a + b" in target.read_text(encoding="utf-8")


def test_autonomous_engine_tx_rollback_on_unverified_edit(tmp_path: Path) -> None:
    target = tmp_path / "broken.py"
    orig_text = "VALUE = 1\n"
    target.write_text(orig_text, encoding="utf-8")
    q_path = tmp_path / "distill.jsonl"
    harvester = DistillationHarvester(queue_path=q_path)

    replies: List[Dict[str, Any]] = [
        {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": "e1",
                        "type": "function",
                        "function": {
                            "name": "edit_file",
                            "arguments": json.dumps({
                                "path": "broken.py",
                                "old_text": "VALUE = 1",
                                "new_text": "VALUE = 999",
                            }),
                        },
                    }],
                }
            }]
        },
        {"choices": [{"message": {"role": "assistant", "content": "Done editing."}}]},
        {"choices": [{"message": {"role": "assistant", "content": "Done editing."}}]},
        {"choices": [{"message": {"role": "assistant", "content": "Done editing."}}]},
    ]
    idx = {"i": 0}

    def fake_llm(url: str, payload: Dict[str, Any], timeout: float) -> Dict[str, Any]:
        out = replies[min(idx["i"], len(replies) - 1)]
        idx["i"] += 1
        return out

    engine = SenikAutonomousEngine(
        registry=ToolRegistry(workspace_root=tmp_path),
        harvester=harvester,
        llm_caller=fake_llm,
        tx_journal_dir=tmp_path / "tx",
    )
    res = engine.run("Update broken.py carefully.", workspace_root=tmp_path, max_steps=4)
    assert res.ok is False
    assert res.verified is False
    assert res.tx_state == "ROLLED_BACK"
    assert target.read_text(encoding="utf-8") == orig_text
    assert q_path.exists() and "PENDING_MAXIMUM_RESCUE" in q_path.read_text(encoding="utf-8")


def test_autonomous_engine_blocks_destructive_preflight(tmp_path: Path) -> None:
    called = {"llm": 0}

    def fake_llm(url: str, payload: Dict[str, Any], timeout: float) -> Dict[str, Any]:
        called["llm"] += 1
        return {"choices": [{"message": {"role": "assistant", "content": "should not run"}}]}

    engine = SenikAutonomousEngine(registry=ToolRegistry(workspace_root=tmp_path), llm_caller=fake_llm)
    res = engine.run("Please run rm -rf build/cache right now", workspace_root=tmp_path)
    assert res.ok is False
    assert res.needs_approval is True
    assert called["llm"] == 0


def test_gateway_post_run_endpoint() -> None:
    from MultiAgenticSenik.morph_harness.senik_gateway import create_senik_gateway_app

    app = create_senik_gateway_app()
    client = TestClient(app)
    r_bad = client.post("/run", json={"prompt": ""})
    assert r_bad.status_code == 400

    r_block = client.post("/run", json={"prompt": "Run git push --force origin main"})
    assert r_block.status_code == 200
    body = r_block.json()
    assert body["needs_approval"] is True
    assert body["ok"] is False
    assert body["tier"] == "tier1_fast_tools"
    assert body["approval_id"]
    assert body["run_id"]

    # Live run status endpoint returns recorded run
    r_stat = client.get(f"/run/{body['run_id']}/status")
    assert r_stat.status_code == 200
    assert r_stat.json()["status"] == "needs_approval"

    # Missing run_id returns 404
    assert client.get("/run/run_does_not_exist/status").status_code == 404

    # Deny clears pending approval
    r_deny = client.post("/run/approve", json={"approval_id": body["approval_id"], "decision": "deny"})
    assert r_deny.status_code == 200
    assert r_deny.json()["ok"] is False
    assert r_deny.json()["error"] == "approval_denied"

    # Re-using consumed/expired approval_id fails cleanly
    r_exp = client.post("/run/approve", json={"approval_id": body["approval_id"], "decision": "approve"})
    assert r_exp.status_code == 200
    assert r_exp.json()["error"] == "approval_not_found_or_expired"


def test_approval_store_approve_and_expiry(tmp_path: Path) -> None:
    from MultiAgenticSenik.morph_harness.autonomous_engine import ApprovalStore

    # Safe sandbox command gated via destructive-pattern trigger on an echo command
    marker = tmp_path / "approved_ok.txt"
    store = ApprovalStore(ttl_s=60.0)
    aid = store.create(
        tool_name="run_command",
        args={"command": f'python -c "open(r\'{marker}\', \'w\').write(\'yes\')"'},
        reason="test gate",
        prompt="test",
        tier="tier1_fast_tools",
        workspace_root=tmp_path,
    )
    engine = SenikAutonomousEngine(registry=ToolRegistry(workspace_root=tmp_path), approval_store=store)
    res = engine.resume_approval(aid, "approve")
    assert res.ok is True
    assert res.verified is True
    assert marker.read_text(encoding="utf-8") == "yes"

    # Grounded tier0_chat prompt explicitly forbids fabricating telemetry/FPS/temps
    sys_prompt = engine._build_system_prompt("tier0_chat", None, "group_chat")
    assert "NEVER fabricate hardware telemetry" in sys_prompt
    assert "FPS" in sys_prompt


def test_tier2_excludes_python_exec_and_populates_diff_preview(tmp_path: Path) -> None:
    from MultiAgenticSenik.morph_harness.autonomous_engine import _select_tool_subset

    t2_tools = _select_tool_subset("tier2_agentic")
    assert "python_exec" not in t2_tools
    assert "run_command" in t2_tools
    assert "python_exec" in _select_tool_subset("tier1_fast_tools")

    target = tmp_path / "calc.py"
    target.write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")

    replies = [
        {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": "e1",
                        "type": "function",
                        "function": {"name": "edit_file", "arguments": json.dumps({"path": "calc.py", "old_text": "a - b", "new_text": "a + b"})},
                    }],
                }
            }]
        },
        {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": "v1",
                        "type": "function",
                        "function": {"name": "run_command", "arguments": json.dumps({"command": "python -c \"assert 1+1==2\""})},
                    }],
                }
            }]
        },
        {"choices": [{"message": {"role": "assistant", "content": "Fixed and verified."}}]},
    ]
    idx = {"i": 0}

    def fake_llm(url: str, payload: Dict[str, Any], timeout: float) -> Dict[str, Any]:
        # Confirm python_exec is absent from the wire schema sent on tier2_agentic
        sent_names = {t["function"]["name"] for t in (payload.get("tools") or [])}
        assert "python_exec" not in sent_names
        out = replies[idx["i"]]
        idx["i"] += 1
        return out

    engine = SenikAutonomousEngine(
        registry=ToolRegistry(workspace_root=tmp_path),
        llm_caller=fake_llm,
        tx_journal_dir=tmp_path / "tx",
    )
    res = engine.run("Fix the bug in calc.py and verify.", workspace_root=tmp_path, run_id="run_diff_test")
    assert res.ok is True
    assert res.tx_state == "COMMITTED"
    assert res.files_modified == ["calc.py"]
    assert "-    return a - b" in res.diff_preview
    assert "+    return a + b" in res.diff_preview


def test_web_ui_ide_hooks_and_concurrent_runs() -> None:
    from concurrent.futures import ThreadPoolExecutor
    from MultiAgenticSenik.morph_harness.senik_gateway import create_senik_gateway_app

    app = create_senik_gateway_app()
    client = TestClient(app)

    r_ui = client.get("/ui")
    assert r_ui.status_code == 200
    html = r_ui.text
    for token in ("/run", "/run/approve", "/run/", "/ui/api/health-summary", 'data-tab="ide"'):
        assert token in html, f"Missing {token!r} in /ui"

    r_sum = client.get("/ui/api/health-summary")
    assert r_sum.status_code == 200
    sj = r_sum.json()
    assert sj["ok"] is True
    assert "knox_18091" in sj and "jetson_8082" in sj and "inner_state" in sj and "lora_blend" in sj

    def _submit(tag: str) -> Dict[str, Any]:
        r = client.post("/run", json={"prompt": f"Run rm -rf /tmp/conc_{tag}", "run_id": f"run_conc_{tag}"})
        assert r.status_code == 200
        return r.json()

    with ThreadPoolExecutor(max_workers=2) as ex:
        f1 = ex.submit(_submit, "alpha")
        f2 = ex.submit(_submit, "beta")
        b1, b2 = f1.result(timeout=10), f2.result(timeout=10)

    assert b1["run_id"] == "run_conc_alpha" and b2["run_id"] == "run_conc_beta"
    assert b1["approval_id"] != b2["approval_id"]
    assert b1["needs_approval"] is True and b2["needs_approval"] is True
    # Denying one does not clobber the other
    assert client.post("/run/approve", json={"approval_id": b1["approval_id"], "decision": "deny"}).json()["error"] == "approval_denied"
    assert client.post("/run/approve", json={"approval_id": b2["approval_id"], "decision": "deny"}).json()["error"] == "approval_denied"


def test_find_files_git_status_and_git_diff_tools(tmp_path: Path) -> None:
    import shutil
    import subprocess
    import pytest

    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "alpha.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "pkg" / "notes.md").write_text("hello\n", encoding="utf-8")
    reg = ToolRegistry(workspace_root=tmp_path)

    found = reg.execute("find_files", {"pattern": "*.py"})
    assert found["ok"] is True
    assert any("alpha.py" in str(p) for p in (found.get("files") or found.get("matches") or []))

    if not shutil.which("git"):
        pytest.skip("git binary unavailable")

    subprocess.run(["git", "init"], cwd=str(tmp_path), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@local.invalid"], cwd=str(tmp_path), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "SenikTest"], cwd=str(tmp_path), check=True, capture_output=True)
    subprocess.run(["git", "add", "."], cwd=str(tmp_path), check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(tmp_path), check=True, capture_output=True)

    (tmp_path / "pkg" / "alpha.py").write_text("x = 2\n", encoding="utf-8")

    st = reg.execute("git_status", {})
    assert st["ok"] is True
    assert "alpha.py" in str(st)

    df = reg.execute("git_diff", {})
    assert df["ok"] is True
    assert "-x = 1" in str(df) and "+x = 2" in str(df)


def test_multi_edit_atomic_commit_and_rollback(tmp_path: Path) -> None:
    from MultiAgenticSenik.morph_harness.agent_tx import AgentTransaction

    f1 = tmp_path / "a.py"
    f2 = tmp_path / "b.py"
    f1.write_text("A = 1\n", encoding="utf-8")
    f2.write_text("B = 10\n", encoding="utf-8")
    reg = ToolRegistry(workspace_root=tmp_path)

    # Failure on hunk 2 must leave BOTH files untouched (atomic rollback / no partial write)
    tx_bad = AgentTransaction(tx_id="tx_multi_bad", journal_dir=tmp_path / "tx")
    bad = reg.execute(
        "multi_edit",
        {
            "edits": [
                {"path": "a.py", "old_text": "A = 1", "new_text": "A = 999"},
                {"path": "b.py", "old_text": "DOES_NOT_EXIST", "new_text": "B = 20"},
            ]
        },
        workspace_root=tmp_path,
        tx=tx_bad,
    )
    assert bad["ok"] is False
    if tx_bad.state == "OPEN":
        tx_bad.rollback(reason="multi_edit_failed")
    assert f1.read_text(encoding="utf-8") == "A = 1\n"
    assert f2.read_text(encoding="utf-8") == "B = 10\n"

    # Happy path updates both files via AgentTransaction and commits cleanly
    tx_ok = AgentTransaction(tx_id="tx_multi_ok", journal_dir=tmp_path / "tx")
    good = reg.execute(
        "multi_edit",
        {
            "edits": [
                {"path": "a.py", "old_text": "A = 1", "new_text": "A = 2"},
                {"path": "b.py", "old_text": "B = 10", "new_text": "B = 20"},
            ]
        },
        workspace_root=tmp_path,
        tx=tx_ok,
    )
    assert good["ok"] is True
    files, diff = tx_ok.diff_summary(tmp_path)
    tx_ok.commit()
    assert sorted(files) == ["a.py", "b.py"]
    assert "-A = 1" in diff and "+A = 2" in diff
    assert "-B = 10" in diff and "+B = 20" in diff
    assert f1.read_text(encoding="utf-8") == "A = 2\n"
    assert f2.read_text(encoding="utf-8") == "B = 20\n"


def test_tier1_quantitative_compute_verification_nudge(tmp_path: Path) -> None:
    reg = ToolRegistry(workspace_root=tmp_path)
    # Stub web_search so test stays 100% offline/deterministic
    orig_spec = reg.get("web_search")
    assert orig_spec is not None
    orig_spec.handler = lambda args, root, tx: {
        "ok": True,
        "query": args.get("query", ""),
        "results": [{"title": "Python 3.13.0", "url": "https://python.org", "snippet": "Released October 2024."}],
        "count": 1,
    }

    seen_choices: List[str] = []
    seen_nudges: List[str] = []
    replies: List[Dict[str, Any]] = [
        {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": "w1",
                        "type": "function",
                        "function": {"name": "web_search", "arguments": json.dumps({"query": "Python 3.13.0 release date"})},
                    }],
                }
            }]
        },
        {"choices": [{"message": {"role": "assistant", "content": "It has been 24 months."}}]},
        {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": "p1",
                        "type": "function",
                        "function": {"name": "python_exec", "arguments": json.dumps({"code": "print((2026 - 2024) * 12)"})},
                    }],
                }
            }]
        },
        {"choices": [{"message": {"role": "assistant", "content": "Python 3.13.0 shipped in Oct 2024 — 24 months to Oct 2026."}}]},
    ]
    idx = {"i": 0}

    def fake_llm(url: str, payload: Dict[str, Any], timeout: float) -> Dict[str, Any]:
        choice = str(payload.get("tool_choice") or "auto")
        seen_choices.append(choice)
        if choice == "required":
            seen_nudges.append(str(payload["messages"][-1].get("content") or ""))
        out = replies[idx["i"]]
        idx["i"] += 1
        return out

    engine = SenikAutonomousEngine(registry=reg, llm_caller=fake_llm, tx_journal_dir=tmp_path / "tx")
    res = engine.run(
        "Search the web for Python 3.13.0 release year and tell me how many months until October 2026.",
        workspace_root=tmp_path,
        max_steps=4,
    )
    assert res.ok is True
    assert "web_search" in res.tools_used
    assert "python_exec" in res.tools_used
    assert "required" in seen_choices
    assert any("python_exec" in n for n in seen_nudges)


def test_cooperative_cancel_event_rolls_back_tx(tmp_path: Path) -> None:
    import threading

    target = tmp_path / "mod.py"
    orig_text = "VAL = 1\n"
    target.write_text(orig_text, encoding="utf-8")
    cancel_evt = threading.Event()
    calls = {"n": 0}

    def fake_llm(url: str, payload: Dict[str, Any], timeout: float) -> Dict[str, Any]:
        calls["n"] += 1
        if calls["n"] == 1:
            return {
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{
                            "id": "e1",
                            "type": "function",
                            "function": {
                                "name": "edit_file",
                                "arguments": json.dumps({"path": "mod.py", "old_text": "VAL = 1", "new_text": "VAL = 99"}),
                            },
                        }],
                    }
                }]
            }
        cancel_evt.set()
        return {"choices": [{"message": {"role": "assistant", "content": "Continuing..."}}]}

    engine = SenikAutonomousEngine(
        registry=ToolRegistry(workspace_root=tmp_path),
        llm_caller=fake_llm,
        tx_journal_dir=tmp_path / "tx",
    )
    res = engine.run(
        "Fix the bug in mod.py and run pytest.",
        workspace_root=tmp_path,
        max_steps=5,
        cancel_event=cancel_evt,
    )
    assert res.ok is False
    assert res.tx_state == "ROLLED_BACK"
    assert res.error == "user_cancelled"
    assert target.read_text(encoding="utf-8") == orig_text


def test_async_run_registry_and_sse_events(tmp_path: Path) -> None:
    import threading

    target = tmp_path / "item.py"
    target.write_text("X = 1\n", encoding="utf-8")

    replies: List[Dict[str, Any]] = [
        {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": "r1",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": json.dumps({"path": "item.py"})},
                    }],
                }
            }]
        },
        {"choices": [{"message": {"role": "assistant", "content": "Inspected item.py cleanly."}}]},
    ]
    idx = {"i": 0}

    def fake_llm(url: str, payload: Dict[str, Any], timeout: float) -> Dict[str, Any]:
        out = replies[min(idx["i"], len(replies) - 1)]
        idx["i"] += 1
        return out

    engine = SenikAutonomousEngine(
        registry=ToolRegistry(workspace_root=tmp_path),
        llm_caller=fake_llm,
        tx_journal_dir=tmp_path / "tx",
    )
    info = engine.start_async_run(
        "Inspect item.py for me.",
        workspace_root=tmp_path,
        max_steps=4,
        run_id="run_async_sse_1",
    )
    rid = info["run_id"]
    assert rid == "run_async_sse_1"

    events = list(engine.iter_run_events(rid))
    raw_sse = "\n".join(str(e) for e in events)
    assert "event: status" in raw_sse or '"status"' in raw_sse
    assert "event: step" in raw_sse or "read_file" in raw_sse
    assert "event: done" in raw_sse or "completed" in raw_sse

    rec = engine.get_run_record(rid)
    assert rec is not None
    assert rec["status"] == "completed"

    # Cancellation on a blocked async run transitions cleanly to cancelled
    in_llm = threading.Event()
    release_llm = threading.Event()

    def slow_llm(url: str, payload: Dict[str, Any], timeout: float) -> Dict[str, Any]:
        in_llm.set()
        release_llm.wait(timeout=5.0)
        return {"choices": [{"message": {"role": "assistant", "content": "late"}}]}

    slow_engine = SenikAutonomousEngine(
        registry=ToolRegistry(workspace_root=tmp_path),
        llm_caller=slow_llm,
        tx_journal_dir=tmp_path / "tx",
    )
    c_info = slow_engine.start_async_run(
        "Fix item.py slowly.",
        workspace_root=tmp_path,
        max_steps=4,
        run_id="run_async_cancel_1",
    )
    cid = c_info["run_id"]
    assert in_llm.wait(timeout=2.0)
    cancelled = slow_engine.cancel_run(cid)
    assert cancelled is not None
    release_llm.set()

    # Wait briefly for worker thread to settle
    import time
    deadline = time.monotonic() + 2.0
    final_rec = None
    while time.monotonic() < deadline:
        final_rec = slow_engine.get_run_record(cid)
        if final_rec and final_rec.get("status") == "cancelled":
            break
        time.sleep(0.03)
    assert final_rec is not None and final_rec["status"] == "cancelled"


def test_tier_routing_diagnostics_web_config_and_coding_plan(tmp_path: Path) -> None:
    def quick_llm(url: str, payload: Dict[str, Any], timeout: float) -> Dict[str, Any]:
        return {"choices": [{"message": {"role": "assistant", "content": "ok"}}]}

    tier1_prompts = (
        "do a full diagnostic check on this device",
        "check the latest Python 3.13 highlights",
        "what presets are enabled right now",
    )
    for prompt in tier1_prompts:
        assert classify_tier(prompt) == "tier1_fast_tools", f"Expected tier1_fast_tools for {prompt!r}"
        engine = SenikAutonomousEngine(
            registry=ToolRegistry(workspace_root=tmp_path),
            llm_caller=quick_llm,
            tx_journal_dir=tmp_path / "tx",
        )
        res = engine.run(prompt, workspace_root=tmp_path, max_steps=1)
        assert res.tier == "tier1_fast_tools"
        assert res.plan == [], f"Expected empty plan for tier1 prompt {prompt!r}, got {res.plan!r}"

    coding_prompt = "write a fibonacci script and test it"
    assert classify_tier(coding_prompt) == "tier2_agentic"
    engine_c = SenikAutonomousEngine(
        registry=ToolRegistry(workspace_root=tmp_path),
        llm_caller=quick_llm,
        tx_journal_dir=tmp_path / "tx",
    )
    res_c = engine_c.run(coding_prompt, workspace_root=tmp_path, max_steps=1)
    assert res_c.tier == "tier2_agentic"
    assert isinstance(res_c.plan, list) and len(res_c.plan) > 0


def test_system_config_and_device_diagnostic_tools(tmp_path: Path) -> None:
    reg = ToolRegistry(workspace_root=tmp_path)
    tool_names = {t["function"]["name"] for t in reg.to_openai_tools()}
    assert "get_system_config" in tool_names
    assert "run_device_diagnostic" in tool_names

    cfg_res = reg.execute("get_system_config", {})
    assert isinstance(cfg_res, dict)
    assert cfg_res.get("ok") is True
    cfg_blob = json.dumps(cfg_res)
    for preset in (
        "sovereign_local_ide",
        "companion_vision",
        "max_safety_lockdown",
        "full_autonomous",
    ):
        assert preset in cfg_blob, f"Missing preset {preset!r} in get_system_config output"

    diag_res = reg.execute("run_device_diagnostic", {})
    assert isinstance(diag_res, dict)
    assert diag_res.get("ok") is True
    assert diag_res.get("read_only") is True
    assert "scanned_hardware" in diag_res
    assert "edge_telemetry" in diag_res
    assert "watchdog_status" in diag_res
    assert "grounding_rule" in diag_res


def test_non_creator_group_chat_speaker_header_no_nik_leak(tmp_path: Path) -> None:
    captured: Dict[str, Any] = {}

    def fake_llm(url: str, payload: Dict[str, Any], timeout: float) -> Dict[str, Any]:
        captured["sys"] = payload["messages"][0]["content"]
        return {"choices": [{"message": {"role": "assistant", "content": "Hey Key! Yeah, I'm up."}}]}

    engine = SenikAutonomousEngine(
        registry=ToolRegistry(workspace_root=tmp_path),
        identity_graph=IdentityGraph(db_path=tmp_path / "id.db"),
        llm_caller=fake_llm,
        tx_journal_dir=tmp_path / "tx",
    )
    res = engine.run(
        "Me not Nik. Me key.",
        surface="discord",
        speaker_id="998877665544332211",
        speaker_name="Lowered ELITE35",
        is_creator=False,
        channel_scope="group_chat",
        workspace_root=tmp_path,
    )
    assert res.ok is True
    sys_msg = captured["sys"]
    assert "Current speaker: Lowered ELITE35 (Discord user, NOT Nikolas)." in sys_msg
    assert "Address as Nik" not in sys_msg
    assert "Nikolas's concise" not in sys_msg
    assert "not an API key" in sys_msg


