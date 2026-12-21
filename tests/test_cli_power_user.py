"""Offline unit tests for @file context-poisoning guard and Senik CLI power-user workflows."""

from __future__ import annotations

import inspect
import io
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import patch

import pytest

_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from MultiAgenticSenik.morph_harness import cli_entry, cli_repl
from MultiAgenticSenik.morph_harness.repo_map import expand_at_file_mentions


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _payload_has_kv(obj: Any, target_key: str, target_val: Any) -> bool:
    """Return True if target_key == target_val anywhere inside a nested dict."""
    if isinstance(obj, dict):
        if obj.get(target_key) == target_val:
            return True
        return any(_payload_has_kv(v, target_key, target_val) for v in obj.values())
    return False


def _payload_contains_value(obj: Any, target_val: Any) -> bool:
    if isinstance(obj, dict):
        return any(_payload_contains_value(v, target_val) for v in obj.values())
    if isinstance(obj, list):
        return any(_payload_contains_value(v, target_val) for v in obj)
    return obj == target_val


def _run_repl_script(
    lines: List[str],
    *,
    monkeypatch: pytest.MonkeyPatch,
    workspace: Optional[Path] = None,
    session_id: Optional[str] = None,
    http_handler: Any = None,
    turn_handler: Any = None,
) -> Tuple[int, List[Tuple[str, str, Any]], List[str]]:
    """Run cli_repl.run_repl offline with scripted inputs and mocked Gateway/turn hooks.

    Startup banner probes (before the first input prompt) are excluded from returned http_calls
    so individual command assertions only inspect calls triggered by the commands themselves.
    """
    inputs = iter([*lines, "/exit"])
    http_calls: List[Tuple[str, str, Any]] = []
    turn_calls: List[str] = []
    started = {"ready": False}

    def _fake_input(prompt: str = "") -> str:
        started["ready"] = True
        return next(inputs)

    def _fake_http(
        method: str,
        url: str,
        payload: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = 120.0,
    ) -> Dict[str, Any]:
        if started["ready"]:
            http_calls.append((method.upper(), str(url), payload))
        if http_handler is not None:
            return http_handler(method.upper(), str(url), payload)
        return {"ok": True}

    def _fake_turn(prompt: str, **kwargs: Any) -> Dict[str, Any]:
        turn_calls.append(prompt)
        if turn_handler is not None:
            return turn_handler(prompt, **kwargs)
        return {"ok": True, "answer": "mocked reply"}

    monkeypatch.setattr("builtins.input", _fake_input)
    monkeypatch.setattr(cli_repl, "_http_json", _fake_http)
    monkeypatch.setattr(cli_repl, "_execute_turn", _fake_turn)

    rc = cli_repl.run_repl(
        gateway="http://127.0.0.1:18080",
        active_workspace=str(workspace) if workspace is not None else None,
        active_session=session_id,
        speaker="tester",
        scope="repo_work",
        max_steps=4,
        auto_approve=False,
        auto_deny=True,
        escalate_on_stall=False,
    )
    return rc, http_calls, turn_calls


# ---------------------------------------------------------------------------
# 1. @file Context-Poisoning Guard & Security (morph_harness/repo_map.py)
# ---------------------------------------------------------------------------


def test_expand_at_file_ignores_single_line_prior_context(tmp_path: Path) -> None:
    (tmp_path / "real.py").write_text("VALUE = 42\n", encoding="utf-8")

    prompt = "[Prior context: U: check @missing.py -> A: File not found]\nnow inspect @real.py"
    expanded, referenced, blocked, missing = expand_at_file_mentions(
        prompt, tmp_path, return_missing=True
    )

    assert referenced == ["real.py"]
    assert "VALUE = 42" in expanded
    assert blocked == []
    assert missing == []


def test_expand_at_file_ignores_multiline_and_multiple_prior_context_blocks(tmp_path: Path) -> None:
    (tmp_path / "old_file.py").write_text("OLD = 1\n", encoding="utf-8")

    prompt = (
        "[Prior context:\n"
        "  U: inspect @missing.py and @old_file.py\n"
        "  A: looked at arr[0] and failed [code 1]\n"
        "]\n"
        "Please check @missing_real.py right now.\n"
        "[prior context: U: retry @another_old.py -> A: nope]"
    )
    expanded, referenced, blocked, missing = expand_at_file_mentions(
        prompt, tmp_path, return_missing=True
    )

    assert expanded == ""
    assert referenced == []
    assert blocked == []
    assert missing == ["missing_real.py"]


def test_expand_at_file_ignores_case_insensitive_and_unclosed_prior_context(tmp_path: Path) -> None:
    (tmp_path / "keep.py").write_text("OK = True\n", encoding="utf-8")

    prompt = (
        "[PRIOR CONTEXT: U: read @ghost_a.py -> A: err] "
        "check @keep.py "
        "[  Prior  Context : truncated mention @ghost_b.py"
    )
    expanded, referenced, blocked, missing = expand_at_file_mentions(
        prompt, tmp_path, return_missing=True
    )

    assert referenced == ["keep.py"]
    assert "OK = True" in expanded
    assert blocked == []
    assert missing == []


def test_expand_at_file_blocks_traversal_and_secrets_alongside_prior_context(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("SECRET=dummy\n", encoding="utf-8")
    (tmp_path / "cert.key").write_text("KEYDATA\n", encoding="utf-8")

    prompt = (
        "[Prior context: @ignored_old.py]\n"
        "Try @../../Windows/win.ini and @.env and @cert.key."
    )
    expanded, referenced, blocked, missing = expand_at_file_mentions(
        prompt, tmp_path, return_missing=True
    )

    assert expanded == ""
    assert referenced == []
    assert missing == []
    assert "../../Windows/win.ini" in blocked
    assert ".env" in blocked
    assert "cert.key" in blocked


def test_expand_at_file_handles_adjacent_tokens_around_prior_context(tmp_path: Path) -> None:
    (tmp_path / "target.py").write_text("X = 7\n", encoding="utf-8")

    prompt = "inspect[Prior context: @old_miss.py]@target.py"
    expanded, referenced, blocked, missing = expand_at_file_mentions(
        prompt, tmp_path, return_missing=True
    )

    assert referenced == ["target.py"]
    assert "X = 7" in expanded
    assert blocked == []
    assert missing == []


# ---------------------------------------------------------------------------
# 2. Bare `senik` Dispatch (cli_entry.main([]))
# ---------------------------------------------------------------------------


def test_bare_senik_dispatches_to_repl_with_workspace(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    src = inspect.getsource(cli_entry.main)
    if "cli_repl" not in src and "_cmd_repl" not in src.split("if not raw_args")[1].split("cmd, rest")[0]:
        pytest.skip("waiting for Worker A: bare senik -> REPL dispatch in cli_entry.main")

    monkeypatch.chdir(tmp_path)
    captured: List[List[str]] = []

    def _fake_repl_main(argv: Optional[List[str]] = None) -> int:
        captured.append(list(argv or []))
        return 0

    with patch.object(cli_repl, "main", side_effect=_fake_repl_main):
        rc = cli_entry.main([])

    assert rc == 0
    assert len(captured) == 1
    args = captured[0]
    assert "--repl" in args
    assert "--workspace" in args
    ws_idx = args.index("--workspace")
    assert Path(args[ws_idx + 1]).resolve() == tmp_path.resolve()


# ---------------------------------------------------------------------------
# 3. Piped stdin Attachment (`"..." | senik do "explain" --json`)
# ---------------------------------------------------------------------------


def test_cli_do_attaches_piped_stdin_json_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    captured_prompts: List[str] = []

    class _PipedStdin(io.StringIO):
        def isatty(self) -> bool:
            return False

    def _fake_turn(prompt: str, **kwargs: Any) -> Dict[str, Any]:
        captured_prompts.append(prompt)
        res = {"ok": True, "answer": "2 does not equal 3"}
        if kwargs.get("json_mode"):
            print(json.dumps(res))
        return res

    monkeypatch.setattr(cli_repl, "_execute_turn", _fake_turn)
    if hasattr(cli_repl, "_ensure_gateway_online"):
        monkeypatch.setattr(cli_repl, "_ensure_gateway_online", lambda *a, **kw: True)
    monkeypatch.setattr("sys.stdin", _PipedStdin("AssertionError: 2 != 3\n"))

    src = inspect.getsource(cli_repl.main)
    if "stdin" not in src:
        pytest.skip("waiting for Worker A: piped stdin attachment in cli_repl.main")

    rc = cli_repl.main(["explain", "--json"])
    assert rc == 0
    assert len(captured_prompts) == 1
    assert "explain" in captured_prompts[0]
    assert "AssertionError: 2 != 3" in captured_prompts[0]


# ---------------------------------------------------------------------------
# 4. REPL Local Commands (Offline, Zero Live Side Effects)
# ---------------------------------------------------------------------------


def _require_repl_command(token: str) -> None:
    src = inspect.getsource(cli_repl.run_repl)
    if token not in src:
        pytest.skip(f"waiting for Worker A: REPL command {token}")


def test_repl_unknown_command_and_help_do_not_call_gateway(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    rc, http_calls, turn_calls = _run_repl_script(
        ["/help", "/unknowncmd"],
        monkeypatch=monkeypatch,
        workspace=tmp_path,
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert http_calls == []
    assert turn_calls == []
    assert "unknown" in out.lower()
    assert "/help" in out


def test_repl_tree_lists_workspace_files(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    _require_repl_command("/tree")
    (tmp_path / "alpha.py").write_text("x = 1\n", encoding="utf-8")
    sub = tmp_path / "pkg"
    sub.mkdir()
    (sub / "beta.py").write_text("y = 2\n", encoding="utf-8")

    rc, _, turn_calls = _run_repl_script(
        ["/tree"],
        monkeypatch=monkeypatch,
        workspace=tmp_path,
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert turn_calls == []
    assert "alpha.py" in out
    assert "beta.py" in out


def test_repl_view_slice_and_traversal_refusal(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    _require_repl_command("/view")
    sample = tmp_path / "notes.py"
    sample.write_text("line_one = 1\nline_two = 2\nline_three = 3\n", encoding="utf-8")

    rc, http_calls, turn_calls = _run_repl_script(
        ["/view notes.py 1:2", "/view ../../Windows/win.ini"],
        monkeypatch=monkeypatch,
        workspace=tmp_path,
    )
    captured = capsys.readouterr()
    out = captured.out
    err = captured.err
    assert rc == 0
    assert http_calls == []
    assert turn_calls == []
    assert "line_one" in out
    assert "line_two" in out
    assert "line_three" not in out
    combined = (out + err).lower()
    assert any(word in combined for word in ("blocked", "refused", "outside", "traversal", "invalid", "not allowed", "error"))


def test_repl_cd_valid_and_missing_dir(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    _require_repl_command("/cd")
    sub = tmp_path / "subdir"
    sub.mkdir()
    (sub / "inside.txt").write_text("hi\n", encoding="utf-8")

    rc, http_calls, turn_calls = _run_repl_script(
        [f"/cd {sub}", f"/cd {tmp_path / 'does_not_exist_xyz'}"],
        monkeypatch=monkeypatch,
        workspace=tmp_path,
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert http_calls == []
    assert turn_calls == []
    assert any(word in out.lower() for word in ("not found", "missing", "does not exist", "no such", "invalid", "error"))


def test_repl_bang_shell_runs_locally(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    if 'startswith("!")' not in inspect.getsource(cli_repl.run_repl) and "startswith('!')" not in inspect.getsource(cli_repl.run_repl):
        pytest.skip("waiting for Worker A: !shell escape in cli_repl.run_repl")

    rc, http_calls, turn_calls = _run_repl_script(
        ["!echo hello_cli_test"],
        monkeypatch=monkeypatch,
        workspace=tmp_path,
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert http_calls == []
    assert turn_calls == []
    assert "hello_cli_test" in out


def test_repl_vision_voice_face_mode_diff_commands(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    for tok in ("/vision", "/voice", "/face", "/mode", "/diff"):
        _require_repl_command(tok)

    def _http_handler(method: str, url: str, payload: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        if url.endswith("/diff") or "/diff" in url:
            return {"ok": True, "diff": "--- a/x.py\n+++ b/x.py\n-1\n+2\n"}
        return {"ok": True, "config": payload or {}}

    rc, http_calls, turn_calls = _run_repl_script(
        ["/vision shutter", "/voice on", "/face off", "/mode code", "/diff"],
        monkeypatch=monkeypatch,
        workspace=tmp_path,
        http_handler=_http_handler,
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert turn_calls == []

    patch_config_calls = [
        (m, u, p) for (m, u, p) in http_calls if m == "PATCH" and u.rstrip("/").endswith("/config")
    ]
    assert any(
        _payload_has_kv(p, "privacy_shutter", True) for _, _, p in patch_config_calls
    ), f"Expected PATCH /config with privacy_shutter=True, got: {patch_config_calls}"
    assert any(_payload_contains_value(p, True) for _, _, p in patch_config_calls)
    assert any(_payload_contains_value(p, False) for _, _, p in patch_config_calls)
    assert any("code" in json.dumps(p).lower() for _, _, p in patch_config_calls) or "code" in out.lower()


# ---------------------------------------------------------------------------
# 5. Tab-Completer Helper (get_repl_completions)
# ---------------------------------------------------------------------------


def test_get_repl_completions_commands_files_and_presets(tmp_path: Path) -> None:
    completer = getattr(cli_repl, "get_repl_completions", None)
    if completer is None:
        pytest.skip("waiting for Worker A: get_repl_completions helper in cli_repl.py")

    (tmp_path / "alpha_tool.py").write_text("pass\n", encoding="utf-8")
    (tmp_path / "beta_note.md").write_text("hi\n", encoding="utf-8")

    cmd_matches = completer("/he", workspace=str(tmp_path))
    assert any(str(item).startswith("/help") for item in cmd_matches)

    file_matches = completer("@alpha", workspace=str(tmp_path))
    assert any("alpha_tool.py" in str(item) for item in file_matches)

    preset_matches = completer("/preset ", workspace=str(tmp_path))
    assert len(preset_matches) >= 1


# ---------------------------------------------------------------------------
# 6. Windows cp1252 Rendering Safety
# ---------------------------------------------------------------------------


def test_cp1252_rendering_safety_no_unicode_encode_error(monkeypatch: pytest.MonkeyPatch) -> None:
    out_buf = io.BytesIO()
    err_buf = io.BytesIO()
    strict_out = io.TextIOWrapper(out_buf, encoding="cp1252", errors="strict", write_through=True)
    strict_err = io.TextIOWrapper(err_buf, encoding="cp1252", errors="strict", write_through=True)

    monkeypatch.setattr("sys.stdout", strict_out)
    monkeypatch.setattr("sys.stderr", strict_err)

    assert cli_repl._supports_utf8(strict_out) is False
    assert cli_repl._prompt_arrow() == ">"

    cli_repl._print_banner("http://127.0.0.1:18080", "sess_1", r"C:\work\proj")
    cli_repl._print_help()
    cli_repl._print_step(
        {"step": 1, "backend": "local", "tool": "read_file", "detail": "done \u2713 \u2192 \U0001f680", "ok": True},
        seen_keys=set(),
    )
    cli_repl._print_diff_panel("--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-old \u2014 val\n+new \u2713 val\n")
    cli_repl._print_plan_panel([
        {"id": "1", "title": "Inspect \u2192 patch", "status": "done"},
        {"id": "2", "title": "Verify \u2713", "status": "pending"},
    ])
    cli_repl._render_result(
        {
            "ok": True,
            "answer": "All set \u2014 ready \u2713 \u276f \U0001f525",
            "backend": "local",
            "steps": [{"step": 1, "tool": "read_file", "detail": "ok", "ok": True}],
        },
        json_mode=False,
    )

    strict_out.flush()
    strict_err.flush()
    assert len(out_buf.getvalue()) > 0
