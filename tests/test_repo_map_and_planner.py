"""Offline unit tests for repo_map, git branch/commit tools, search ranking, planner/SSE, and ClusterWatchdog."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import patch

import pytest

_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from MultiAgenticSenik.morph_harness.autonomous_engine import SenikAutonomousEngine
from MultiAgenticSenik.morph_harness.repo_map import build_repo_map, expand_at_file_mentions
from MultiAgenticSenik.morph_harness.tool_registry import ToolRegistry, _rank_search_results
from MultiAgenticSenik.morph_harness.watchdog import ClusterWatchdog


def test_build_repo_map_symbols_agents_and_senikignore(tmp_path: Path) -> None:
    (tmp_path / "AGENTS.md").write_text("# Workspace Rules\nAlways keep functions minimal.\n", encoding="utf-8")
    (tmp_path / ".senikignore").write_text("ignored_dir/\n*.log\nsecret_notes.txt\n", encoding="utf-8")
    (tmp_path / ".env").write_text("API_SECRET=dummy\n", encoding="utf-8")

    (tmp_path / "app.py").write_text(
        "class Engine:\n    pass\n\ndef run_task(x):\n    return x\n\nasync def fetch_item():\n    return 1\n",
        encoding="utf-8",
    )
    js_dir = tmp_path / "web"
    js_dir.mkdir()
    (js_dir / "client.js").write_text(
        "export class Widget {}\nexport function renderView() {}\nfunction helperFn() {}\nconst arrowItem = () => {};\n",
        encoding="utf-8",
    )

    ignored_dir = tmp_path / "ignored_dir"
    ignored_dir.mkdir()
    (ignored_dir / "skip_me.py").write_text("def hidden():\n    pass\n", encoding="utf-8")
    (tmp_path / "debug.log").write_text("noise\n", encoding="utf-8")
    (tmp_path / "secret_notes.txt").write_text("skip\n", encoding="utf-8")

    repo_map = build_repo_map(tmp_path, max_chars=3000, max_files=40)

    assert "### AGENTS.md" in repo_map
    assert "Always keep functions minimal." in repo_map
    assert "app.py" in repo_map
    assert "class Engine" in repo_map
    assert "def run_task" in repo_map
    assert "async def fetch_item" in repo_map
    assert "web/client.js" in repo_map
    assert "class Widget" in repo_map
    assert "function renderView" in repo_map
    assert "function helperFn" in repo_map

    # Ignored and secret files must be omitted
    assert "skip_me.py" not in repo_map
    assert "debug.log" not in repo_map
    assert "secret_notes.txt" not in repo_map
    assert ".env" not in repo_map


def test_expand_at_file_mentions_safe_blocked_and_email(tmp_path: Path) -> None:
    sub = tmp_path / "src"
    sub.mkdir()
    (sub / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    (tmp_path / ".env").write_text("TOKEN=fake\n", encoding="utf-8")
    (tmp_path / "private.key").write_text("KEYDATA\n", encoding="utf-8")

    prompt = (
        "Inspect @src/calc.py, contact user@example.com, "
        "do not read @../outside.txt or @.env or @private.key."
    )
    expanded, referenced, blocked = expand_at_file_mentions(prompt, tmp_path)

    assert referenced == ["src/calc.py"]
    assert "def add(a, b):" in expanded
    assert "#### @src/calc.py" in expanded
    assert "../outside.txt" in blocked
    assert ".env" in blocked
    assert "private.key" in blocked
    assert "example.com" not in blocked
    assert "example.com" not in referenced


def _git(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=True,
    )


def test_git_branch_create_and_commit_staged_with_guards(tmp_path: Path) -> None:
    _git(tmp_path, "init", "-b", "main")
    _git(tmp_path, "config", "user.email", "test@example.local")
    _git(tmp_path, "config", "user.name", "Test Runner")
    hello = tmp_path / "hello.txt"
    hello.write_text("v1\n", encoding="utf-8")
    _git(tmp_path, "add", "hello.txt")
    _git(tmp_path, "commit", "-m", "initial commit")

    reg = ToolRegistry(workspace_root=tmp_path)

    # Guard refuses main/master overwrite or invalid branch names
    assert reg.execute("git_branch_create", {"branch_name": "main"})["ok"] is False
    assert reg.execute("git_branch_create", {"branch_name": "master"})["ok"] is False
    assert reg.execute("git_branch_create", {"branch_name": "../bad"})["ok"] is False
    assert reg.execute("git_branch_create", {"branch_name": "-flag"})["ok"] is False

    # Safe feature branch creation succeeds
    br = reg.execute("git_branch_create", {"branch_name": "feat/unit-check"})
    assert br["ok"] is True
    assert br["branch"] == "feat/unit-check"
    cur = _git(tmp_path, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
    assert cur == "feat/unit-check"

    # Modify and commit locally (never pushes; no remote exists)
    hello.write_text("v2\n", encoding="utf-8")
    bad_msg = reg.execute("git_commit_staged", {"message": ""})
    assert bad_msg["ok"] is False

    cm = reg.execute("git_commit_staged", {"message": "update hello to v2", "paths": ["hello.txt"]})
    assert cm["ok"] is True
    assert cm["stage"] == "commit"
    log_out = _git(tmp_path, "log", "-1", "--pretty=%s").stdout.strip()
    assert log_out == "update hello to v2"
    remotes = _git(tmp_path, "remote").stdout.strip()
    assert remotes == ""


def test_web_search_initial_release_disambiguation(tmp_path: Path) -> None:
    query = "Python 3.13 release date"
    sample_results = [
        {
            "title": "Python 3.13.2 maintenance release",
            "url": "https://example.org/news/python-3-13-2",
            "snippet": "Python 3.13.2 bugfix patch release shipped February 2025 with minor fixes.",
        },
        {
            "title": "Python Release Python 3.13.0",
            "url": "https://www.python.org/downloads/release/python-3130/",
            "snippet": "Release Date: Oct. 7, 2024. This is the stable release of Python 3.13.0.",
        },
    ]

    # Direct ranking helper check
    ranked = _rank_search_results(query, sample_results, max_results=2)
    assert "3.13.0" in ranked[0]["title"]
    assert "Oct. 7, 2024" in ranked[0]["snippet"]

    # End-to-end tool_registry web_search with mocked DDGS
    class _FakeDDGS:
        def __init__(self, timeout: float = 12.0) -> None:
            self.timeout = timeout

        def __enter__(self) -> "_FakeDDGS":
            return self

        def __exit__(self, *args: Any) -> bool:
            return False

        def text(self, q: str, max_results: int = 6) -> List[Dict[str, str]]:
            return [
                {"title": r["title"], "href": r["url"], "body": r["snippet"]}
                for r in sample_results
            ]

    reg = ToolRegistry(workspace_root=tmp_path)
    with patch.dict(sys.modules, {"ddgs": type("FakeMod", (), {"DDGS": _FakeDDGS})}):
        res = reg.execute("web_search", {"query": query, "max_results": 2})

    assert res["ok"] is True
    assert res["count"] == 2
    assert "3.13.0" in res["results"][0]["title"]


def test_autonomous_engine_live_plan_sse_and_mentions(tmp_path: Path) -> None:
    target = tmp_path / "math_mod.py"
    target.write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    (tmp_path / ".env").write_text("SECRET=1\n", encoding="utf-8")

    scripted: List[Dict[str, Any]] = [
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
                        "function": {"name": "python_exec", "arguments": json.dumps({"code": "print(2 + 3)"})},
                    }],
                }
            }]
        },
        {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "Fixed add() in math_mod.py and verified with python_exec.",
                }
            }]
        },
    ]
    call_idx = {"n": 0}

    def fake_llm(url: str, payload: Dict[str, Any], timeout: float) -> Dict[str, Any]:
        idx = min(call_idx["n"], len(scripted) - 1)
        call_idx["n"] += 1
        return scripted[idx]

    reg = ToolRegistry(workspace_root=tmp_path)
    engine = SenikAutonomousEngine(
        registry=reg,
        llm_caller=fake_llm,
        tx_journal_dir=tmp_path / "tx",
    )

    rid = "run_plan_sse_test"
    res = engine.run(
        "Fix the bug in @math_mod.py and run pytest. Also ignore @.env and @../escape.py",
        workspace_root=tmp_path,
        run_id=rid,
        max_steps=6,
    )

    assert res.ok is True
    assert res.referenced_files == ["math_mod.py"]
    assert ".env" in res.blocked_mentions
    assert "../escape.py" in res.blocked_mentions
    assert res.plan
    plan_by_id = {p["id"]: p["status"] for p in res.plan}
    assert plan_by_id["explore"] == "done"
    assert plan_by_id["implement"] == "done"
    assert plan_by_id["finalize"] == "done"

    snap = engine.progress_store.get(rid)
    assert snap is not None
    assert snap["referenced_files"] == ["math_mod.py"]
    assert ".env" in snap["blocked_mentions"]
    assert len(snap["plan"]) >= 3

    events = list(engine.iter_run_events(rid))
    assert any(ev.startswith("event: plan\n") for ev in events)
    assert any(ev.startswith("event: done\n") for ev in events)


class _HealthHandler(BaseHTTPRequestHandler):
    status_code = 200

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            self.send_response(self.status_code)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"ok": true}')
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, format: str, *args: Any) -> None:
        return


def _start_health_server(status_code: int) -> tuple[HTTPServer, str]:
    cls = type(f"_H{status_code}", (_HealthHandler,), {"status_code": status_code})
    srv = HTTPServer(("127.0.0.1", 0), cls)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{port}"


def test_cluster_watchdog_healthy_degraded_and_dpo_counts(tmp_path: Path) -> None:
    s1, u1 = _start_health_server(200)
    s2, u2 = _start_health_server(200)
    s3, u3 = _start_health_server(200)
    s_bad, u_bad = _start_health_server(503)

    queue = tmp_path / "distillation_queue.jsonl"
    rows = [
        {
            "prompt": "How do I sort a list in Python?",
            "chosen_maximum": "Use sorted(items) to return a new sorted list.",
            "rejected_local": "Use list.random().",
        },
        {
            "prompt": "Explain binary search briefly.",
            "chosen_maximum": "[PENDING_MAXIMUM_RESCUE]",
            "rejected_local": "Check every item twice.",
        },
        {
            "prompt": "What is a dict comprehension?",
            "chosen_maximum": "Syntax like {k: v for k, v in pairs}.",
            "rejected_local": "A loop without keys.",
        },
    ]
    queue.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    try:
        wd_ok = ClusterWatchdog(
            knox_url=u1,
            jetson_chat_url=u2,
            distillation_queue_path=queue,
            timeout_s=1.0,
        )
        t_before = time.time()
        st_ok = wd_ok.check_status()
        assert st_ok["ok"] is True
        assert st_ok["gateway_18080"] is True
        assert st_ok["knox_18091"] is True
        assert st_ok["jetson_8082"] is True
        assert ("jetson_" + "18091") not in st_ok
        assert st_ok["degraded_nodes"] == []
        assert st_ok["distillation_queue_ready"] == 2
        assert st_ok["distillation_queue_pending"] == 1
        assert st_ok["checked_at"] >= t_before

        # One 503 node
        wd_deg = ClusterWatchdog(
            knox_url=u1,
            jetson_chat_url=u_bad,
            distillation_queue_path=tmp_path / "missing.jsonl",
            timeout_s=0.4,
        )
        st_deg = wd_deg.check_status()
        assert st_deg["ok"] is True
        assert st_deg["gateway_18080"] is True
        assert st_deg["knox_18091"] is True
        assert st_deg["jetson_8082"] is False
        assert st_deg["degraded_nodes"] == ["jetson_8082"]
        assert st_deg["distillation_queue_ready"] == 0
        assert st_deg["distillation_queue_pending"] == 0
    finally:
        for s in (s1, s2, s3, s_bad):
            s.shutdown()
            s.server_close()
