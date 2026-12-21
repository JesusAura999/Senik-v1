"""Closed-Loop Autonomous Coder for MultiAgenticSenik (Sandboxed Read -> Pytest -> Architect-3B -> Maximum -> Verify)."""
from __future__ import annotations

import ast
import json
import os
import py_compile
import re
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

MULTI_DIR = Path(__file__).resolve().parents[1]
_BLOCKED_SEGMENTS = {".env", ".git", "colab", "senik_trio", "__pycache__"}
_BLOCKED_EXTS = {".db", ".sqlite", ".sqlite3", ".key", ".pem", ".env"}


def safe_resolve_code_dir(target_dir: str) -> Path:
    """Strictly jail autonomous code edits inside MultiAgenticSenik (blocking colab, senik_trio, secrets, DBs)."""
    raw = (target_dir or "").strip().strip('"').strip("'")
    if not raw or ".." in Path(raw).parts:
        raise ValueError(f"Unsafe or missing target_dir: {target_dir!r}")
    p = Path(raw)
    if not p.is_absolute():
        p = (MULTI_DIR / p).resolve()
    else:
        p = p.resolve()
    try:
        p.relative_to(MULTI_DIR.resolve())
    except ValueError as exc:
        raise ValueError(f"Target outside MultiAgenticSenik jail: {p}") from exc
    low_parts = {part.lower() for part in p.parts}
    if low_parts & _BLOCKED_SEGMENTS:
        raise ValueError(f"Target touches protected segment ({low_parts & _BLOCKED_SEGMENTS}): {p}")
    if p.is_file():
        if p.suffix.lower() in _BLOCKED_EXTS or p.name.lower().startswith(".env"):
            raise ValueError(f"Blocked file extension: {p}")
        return p.parent
    if not p.is_dir():
        raise ValueError(f"Target directory does not exist: {p}")
    return p


def _run_pytest(target_dir: Path, *, target_file: Optional[Path] = None, timeout: float = 30.0) -> Tuple[bool, str]:
    cmd = [sys.executable, "-m", "pytest", "-p", "no:xonsh", "-q", "--ignore=morph_harness/test_fixtures"]
    run_cwd = target_dir
    if target_file is not None and not list(target_dir.glob("test_*.py")):
        cand = MULTI_DIR / "tests" / f"test_{target_file.stem}.py"
        if cand.is_file():
            cmd.append(str(cand))
            run_cwd = MULTI_DIR
    proc = subprocess.run(
        cmd,
        cwd=str(run_cwd),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    out = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
    return proc.returncode == 0, out[-1800:]


def _extract_python_code(text: str) -> str:
    m = re.search(r"```(?:python|py)?\s*\n([\s\S]*?)```", text or "", re.I)
    return (m.group(1) if m else (text or "")).strip()


def _call_architect_knox(prompt: str, *, knox_url: str = "", timeout: float = 35.0) -> Tuple[bool, str]:
    url = (knox_url or os.environ.get("edge_router_LLM_URL", "http://127.0.0.1:18091")).rstrip("/")
    payload = {
        "model": "senik-architect-3b-v2",
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are Senik-Architect-3B. Fix the bug cleanly with minimal changes. "
                    "Output ONLY a single ```python code block containing the complete fixed target file."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        "max_tokens": 2048,
        "temperature": 0.1,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    try:
        req = urllib.request.Request(
            f"{url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8"))
        txt = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        return bool(txt.strip()), txt.strip()
    except Exception as exc:
        return False, str(exc)


def _apply_validated_file_edit(target_file: Path, new_code: str) -> Tuple[bool, str]:
    """AST + py_compile validated replacement with automatic .bak rollback on syntax failure."""
    if not new_code or len(new_code) < 12:
        return False, "Empty candidate code"
    try:
        ast.parse(new_code)
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc}"
    bak = target_file.with_suffix(target_file.suffix + ".bak")
    shutil.copy2(target_file, bak)
    try:
        target_file.write_text(new_code + "\n", encoding="utf-8")
        py_compile.compile(str(target_file), doraise=True)
        bak.unlink(missing_ok=True)
        return True, "applied"
    except Exception as exc:
        shutil.copy2(bak, target_file)
        bak.unlink(missing_ok=True)
        return False, f"Rollback after compile failure: {exc}"


def extract_sandbox_target_from_prompt(prompt: str) -> Tuple[Optional[Path], Optional[Path]]:
    """Extract an explicit workspace file or directory mentioned in a plain-English coding prompt."""
    matches = re.findall(
        r"([A-Za-z]:\\[^'\"`\r\n]+?\.(?:py|json|yaml|yml|toml|md)|MultiAgenticSenik[/\\][^\s'\"`]+|morph_harness[/\\][^\s'\"`]+)",
        prompt or "",
        re.I,
    )
    first_file: Optional[Path] = None
    first_dir: Optional[Path] = None
    for raw in matches:
        clean = raw.rstrip(".,;:)")
        p = Path(clean)
        if not p.is_absolute():
            p = (MULTI_DIR / clean).resolve() if (MULTI_DIR / clean).exists() else (MULTI_DIR.parent / clean).resolve()
        if p.is_file() and p.suffix.lower() == ".py" and not p.name.startswith("test_"):
            first_file = p
            first_dir = p.parent
            break
        if p.is_dir():
            first_dir = p
    return first_dir, first_file


def run_agentic_code_task(
    prompt: str,
    target_dir: str,
    *,
    target_file_name: Optional[str] = None,
    max_turns: int = 3,
    allow_maximum_escalation: bool = True,
    knox_url: str = "",
) -> Dict[str, Any]:
    """Closed-loop read -> baseline pytest -> Architect-3B -> rollback-safe edit -> re-test -> Maximum escalation."""
    work_dir = safe_resolve_code_dir(target_dir)
    py_files = sorted(p for p in work_dir.glob("*.py") if not p.name.startswith("test_"))
    test_files = sorted(work_dir.glob("test_*.py"))
    if not py_files:
        return {"ok": False, "tool": "run_agentic_code_task", "error": f"No editable .py files in {work_dir}"}

    target_file = (work_dir / target_file_name) if (target_file_name and (work_dir / target_file_name).is_file()) else py_files[0]
    base_ok, base_out = _run_pytest(work_dir, target_file=target_file)
    if base_ok:
        return {
            "ok": True,
            "tool": "run_agentic_code_task",
            "files_edited": [],
            "pytest_passed": True,
            "pytest_summary": base_out,
            "escalated_to_maximum": False,
        }

    context_blob = "\n\n".join(
        f"# FILE: {fp.name}\n```python\n{fp.read_text(encoding='utf-8', errors='ignore')}\n```"
        for fp in (py_files + test_files)[:6]
    )
    arch_fail_draft = ""
    escalated = False
    last_out = base_out

    for turn in range(1, max(1, min(int(max_turns), 3)) + 1):
        fix_prompt = (
            f"User request: {prompt}\n\n"
            f"Target file to fix: `{target_file.name}`\n\n"
            f"{context_blob}\n\n"
            f"Current failing pytest output:\n```\n{last_out}\n```\n\n"
            f"Return ONLY the complete fixed `{target_file.name}` inside a single ```python code block."
        )
        use_max = (turn >= 2 and allow_maximum_escalation)
        if not use_max:
            ok_call, raw_reply = _call_architect_knox(fix_prompt, knox_url=knox_url)
        else:
            escalated = True
            from MultiAgenticSenik.morph_harness.senik_maximum_bridge import SenikMaximumBridge
            m_res = SenikMaximumBridge().run_maximum(fix_prompt, timeout_s=65.0)
            ok_call = bool(getattr(m_res, "ok", False))
            raw_reply = str(
                getattr(m_res, "answer", "")
                or getattr(m_res, "reply", "")
                or getattr(m_res, "error", "")
                or ""
            )

        cand = _extract_python_code(raw_reply) if ok_call else ""
        if not use_max:
            arch_fail_draft = cand or raw_reply[:300]
        applied, note = _apply_validated_file_edit(target_file, cand)
        if not applied:
            last_out = f"{last_out}\n[Edit rejected: {note}]"
            continue

        passed, post_out = _run_pytest(work_dir, target_file=target_file)
        last_out = post_out
        if passed:
            # Harvest verified DPO teacher pair if Maximum rescued Architect-3B
            if escalated and arch_fail_draft:
                try:
                    from MultiAgenticSenik.morph_harness.compaction_harvester import harvest_dpo_pair
                    harvest_dpo_pair(
                        prompt=prompt,
                        chosen=cand,
                        rejected=arch_fail_draft,
                        source="agentic_coder_maximum_rescue",
                    )
                except Exception:
                    pass
            return {
                "ok": True,
                "tool": "run_agentic_code_task",
                "files_edited": [str(target_file)],
                "pytest_passed": True,
                "pytest_summary": post_out,
                "escalated_to_maximum": escalated,
                "turns_used": turn,
            }

    return {
        "ok": False,
        "tool": "run_agentic_code_task",
        "files_edited": [str(target_file)],
        "pytest_passed": False,
        "pytest_summary": last_out,
        "escalated_to_maximum": escalated,
    }


def extract_multi_file_targets(prompt: str, *, workspace_root: Optional[Path] = None) -> List[Path]:
    """Extract all valid, path-jailed file paths mentioned in a prompt (deduped, order-preserved)."""
    root = (workspace_root or MULTI_DIR).resolve()
    raw_hits = re.findall(r"[\w./\\-]+\.(?:py|html|js|json|md|txt)", prompt or "", re.I)
    resolved: List[Path] = []
    seen: set[str] = set()
    for raw in raw_hits:
        clean = raw.strip("`'\"").replace("\\", "/")
        if not clean or ".." in Path(clean).parts:
            continue
        if clean.startswith("MultiAgenticSenik/"):
            clean = clean[len("MultiAgenticSenik/"):]
        p = (root / clean).resolve()
        try:
            rel = p.relative_to(root).as_posix().lower()
        except ValueError:
            continue
        if any(seg in rel for seg in ("training/colab", "senik_trio", ".git")) or p.suffix.lower() in _BLOCKED_EXTS or p.name.lower().startswith(".env"):
            continue
        if p.is_file() and str(p) not in seen:
            seen.add(str(p))
            resolved.append(p)
    return resolved


def _parse_multi_file_bundle(raw_text: str) -> Dict[str, str]:
    """Parse either JSON {'files': {path: content}} or delimited === FILE: <path> === blocks."""
    txt = (raw_text or "").strip()
    if not txt:
        return {}
    m_json = re.search(r"```(?:json)?\s*\n(\{[\s\S]*?\})\s*```", txt, re.I)
    cand_json = m_json.group(1) if m_json else (txt if txt.startswith("{") else "")
    if cand_json:
        try:
            obj = json.loads(cand_json)
            if isinstance(obj, dict) and isinstance(obj.get("files"), dict):
                return {str(k).strip(): str(v) for k, v in obj["files"].items() if isinstance(v, str)}
        except Exception:
            pass
    blocks = re.split(r"(?m)^===\s*FILE:\s*([^\r\n=]+?)\s*===\s*$", txt)
    if len(blocks) >= 3:
        out: Dict[str, str] = {}
        for i in range(1, len(blocks) - 1, 2):
            fpath = blocks[i].strip().strip("`'\"")
            body = blocks[i + 1].strip()
            m_code = re.search(r"^```(?:python|py|html|js|json)?\s*\n([\s\S]*?)\n```\s*$", body, re.I)
            if m_code:
                body = m_code.group(1)
            if fpath and body:
                out[fpath] = body + "\n"
        return out
    return {}


def run_multi_file_agentic_code_task(
    prompt: str,
    target_files: List[Path],
    *,
    workspace_root: Optional[Path] = None,
    max_repair_calls: int = 2,
    force_local: bool = False,
    llm_call_fn: Optional[Any] = None,
) -> Dict[str, Any]:
    """Harness-Driven Multi-File Batch Coder (1-2 LLM calls total, atomic .bak rollback, AST + pytest gate)."""
    root = (workspace_root or MULTI_DIR).resolve()
    jailed_files: List[Path] = []
    for tf in target_files:
        p = Path(tf).resolve()
        try:
            rel = p.relative_to(root).as_posix().lower()
        except ValueError:
            return {"ok": False, "error": f"Path outside workspace jail: {tf}", "files_modified": [], "pytest_passed": False, "llm_calls_used": 0}
        if any(seg in rel for seg in ("training/colab", "senik_trio", ".git")) or p.suffix.lower() in _BLOCKED_EXTS or p.name.lower().startswith(".env"):
            return {"ok": False, "error": f"Protected path blocked: {rel}", "files_modified": [], "pytest_passed": False, "llm_calls_used": 0}
        jailed_files.append(p)

    if not jailed_files:
        return {"ok": False, "error": "No valid target files resolved", "files_modified": [], "pytest_passed": False, "llm_calls_used": 0}

    test_files = [p for p in jailed_files if p.name.startswith("test_") and p.suffix.lower() == ".py"]
    test_target = test_files[0] if test_files else jailed_files[0].parent

    from MultiAgenticSenik.morph_harness.senik_maximum.privacy_gate import sanitize_outbound_packet
    snapshots: Dict[Path, str] = {}
    context_parts: List[str] = []
    for p in jailed_files:
        orig = p.read_text(encoding="utf-8", errors="replace") if p.is_file() else ""
        snapshots[p] = orig
        rel_p = p.relative_to(root).as_posix()
        scrubbed, _, _ = sanitize_outbound_packet(orig)
        context_parts.append(f"=== FILE: {rel_p} ===\n```python\n{scrubbed}\n```")

    def _run_targeted_pytest() -> Tuple[bool, str]:
        cmd = [sys.executable, "-m", "pytest", "-p", "no:xonsh", "-q", "--ignore=morph_harness/test_fixtures", str(test_target)]
        proc = subprocess.run(cmd, cwd=str(root), capture_output=True, text=True, timeout=45)
        return proc.returncode == 0, ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()[-2000:]

    def _restore_all() -> None:
        for p, orig in snapshots.items():
            p.write_text(orig, encoding="utf-8")

    def _call_knox_single_file(file_rel: str, file_src: str, task_text: str) -> Tuple[bool, str]:
        """Local KNOX Architect-3B v2 (:18091) 1-file-per-call generator (max_tokens=1024 to prevent 240s timeouts)."""
        url = os.environ.get("edge_router_LLM_URL", "http://127.0.0.1:18091").rstrip("/")
        single_prompt = (
            f"TASK:\n{task_text}\n\n"
            f"Update ONLY `{file_rel}` below. Output ONLY a single ```python code block with the complete updated file.\n\n"
            f"=== FILE: {file_rel} ===\n```python\n{file_src}\n```"
        )
        payload = {
            "model": "senik-architect-3b-v2",
            "messages": [
                {"role": "system", "content": "You are Senik-Architect-3B. Output ONLY a single ```python code block containing the complete updated file."},
                {"role": "user", "content": single_prompt},
            ],
            "max_tokens": 1024,
            "temperature": 0.1,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        try:
            req = urllib.request.Request(f"{url}/v1/chat/completions", data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=45.0) as r:
                data = json.loads(r.read().decode("utf-8", errors="replace"))
            txt = str(((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
            code = _extract_python_code(txt)
            return bool(code), code
        except Exception as exc:
            return False, str(exc)

    def _default_llm_call(batch_prompt: str) -> Tuple[bool, str, str]:
        if not force_local:
            try:
                from MultiAgenticSenik.morph_harness.senik_maximum.client import SenikMaximumClient
                m_res = SenikMaximumClient().run_maximum(batch_prompt, tools=None, timeout_s=65.0)
                if m_res.ok and m_res.answer:
                    return True, m_res.answer, "senik_maximum"
            except Exception:
                pass
        # Failover (or force_local) to local KNOX Architect-3B v2 (:18091): 1 file per call (max_tokens=1024)
        blocks: List[str] = []
        for p in jailed_files:
            rel_p = p.relative_to(root).as_posix()
            cur_src = p.read_text(encoding="utf-8", errors="replace") if p.is_file() else ""
            ok_1, code_1 = _call_knox_single_file(rel_p, cur_src, prompt)
            if ok_1 and code_1:
                blocks.append(f"=== FILE: {rel_p} ===\n```python\n{code_1}\n```")
        if blocks:
            return True, "\n\n".join(blocks), "senik_local_fallback_knox"
        return False, "KNOX 1-file-per-call fallback produced no valid blocks", "error"

    caller = llm_call_fn or _default_llm_call
    _, base_pytest_out = _run_targeted_pytest()
    rel_list = [p.relative_to(root).as_posix() for p in jailed_files]
    llm_calls_used = 0
    route_used = "senik_maximum"
    last_err = ""

    for attempt in range(1, max(1, int(max_repair_calls)) + 2):
        if attempt == 1:
            b_prompt = (
                f"TASK:\n{prompt}\n\n"
                f"TARGET FILES:\n" + "\n\n".join(context_parts) + "\n\n"
                f"BASELINE PYTEST:\n{base_pytest_out}\n\n"
                "Respond with the complete updated content for EVERY modified file using exact delimiters:\n"
                "=== FILE: <relative_path> ===\n```python\n<full file content>\n```\n"
                f"Allowed relative paths: {', '.join(rel_list)}"
            )
        else:
            b_prompt = (
                f"REPAIR ATTEMPT {attempt - 1}: Previous edits failed verification.\n"
                f"ERROR / PYTEST OUTPUT:\n{last_err}\n\n"
                f"ORIGINAL TASK:\n{prompt}\n\n"
                "Output the corrected complete === FILE: <relative_path> === blocks for all files that need fixes."
            )
        llm_calls_used += 1
        ok_llm, raw_reply, route_used = caller(b_prompt)
        if not ok_llm:
            last_err = f"LLM call failed: {raw_reply}"
            continue

        bundle = _parse_multi_file_bundle(raw_reply)
        if not bundle:
            last_err = "Could not parse any === FILE: <path> === or JSON files bundle from model reply."
            continue

        staged: Dict[Path, str] = {}
        bad_err = ""
        for rel_k, new_code in bundle.items():
            clean_k = rel_k.strip().replace("\\", "/")
            if clean_k.startswith("MultiAgenticSenik/"):
                clean_k = clean_k[len("MultiAgenticSenik/"):]
            if ".." in Path(clean_k).parts:
                bad_err = f"Blocked path traversal in model output: {rel_k}"
                break
            cand_p = (root / clean_k).resolve()
            if cand_p not in snapshots:
                by_name = [p for p in jailed_files if p.name == Path(clean_k).name]
                if len(by_name) == 1:
                    cand_p = by_name[0]
                else:
                    bad_err = f"Blocked unexpected or out-of-scope file: {rel_k}"
                    break
            if cand_p.suffix.lower() == ".py":
                try:
                    ast.parse(new_code)
                except SyntaxError as exc:
                    bad_err = f"SyntaxError in {cand_p.name} line {exc.lineno}: {exc.msg}"
                    break
            staged[cand_p] = new_code

        if bad_err or not staged:
            last_err = bad_err or "No valid files staged"
            continue

        for p, code in staged.items():
            p.write_text(code, encoding="utf-8")
        passed, py_out = _run_targeted_pytest()
        if passed:
            modified_paths = [p.relative_to(root).as_posix() for p in staged.keys()]
            if route_used == "senik_maximum":
                try:
                    from MultiAgenticSenik.morph_harness.senik_cartridge_bus import log_cloud_rescue_harvest
                    log_cloud_rescue_harvest(
                        domain="python_coding",
                        prompt=prompt,
                        verified_solution=raw_reply,
                        pytest_passed=True,
                    )
                except Exception:
                    pass
            return {
                "ok": True,
                "route": route_used,
                "files_modified": modified_paths,
                "pytest_passed": True,
                "pytest_output": py_out,
                "llm_calls_used": llm_calls_used,
                "summary": f"Updated {len(modified_paths)} file(s) ({', '.join(modified_paths)}) in {llm_calls_used} LLM call(s) via {route_used}. Pytest passed:\n{py_out}",
            }
        last_err = py_out

    _restore_all()
    return {
        "ok": False,
        "route": route_used,
        "files_modified": [],
        "pytest_passed": False,
        "pytest_output": last_err,
        "llm_calls_used": llm_calls_used,
        "error": f"Rolled back after {llm_calls_used} LLM call(s): {last_err[:400]}",
    }
