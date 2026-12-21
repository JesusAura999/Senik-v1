"""
Antigravity-Grade Tool Suite for SenikMorphHarness
===================================================
Adds the full 6-pillar Antigravity toolset to `DeferredToolRegistry` while
preserving Jetson <=550-token core manifest safety:

  1. Core Shell & Background Tasks:
     - `BackgroundTaskManager` powering `run_command` (async/daemon/timeout) & `manage_task`
  2. Scheduling & Reactive Wakeup:
     - `schedule` (one-shot `duration_seconds` or 5-field `cron_expression`, wakeup log)
  3. Web & Citations:
     - `search_web` (`tokenade search --json` with `ddgs` fallback)
  4. MCP Servers (`colab-mcp`):
     - `open_colab_browser_connection`
  5. `tokenade` CLI (Token-Efficient Exploration & Compute):
     - `tokenade_explore` (`map` / `skeleton` / `query` / `impact` / `semantic`)
     - `tokenade_read` (PDF/Office/media/image passage extraction)
     - `tokenade_web` (`search` / `web` concurrent multi-engine & page fetch)
     - `tokenade_exec` (sandboxed one-shot python/node/bash/etc. compute)
  6. Harness, UI Controls & Domain Skills:
     - `update_steps`, `update_focus`, `ask_question`
     - `list_skills`, `read_skill` (auto-discovers `.agents/skills`, `~/.gemini/config/skills`, plugins, & morph_harness/skills)
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
import webbrowser
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# 1. Background Task & Schedule Manager (PowerShell + Timers + Cron)
# ---------------------------------------------------------------------------
@dataclass
class ManagedTask:
    task_id: str
    kind: str  # "process" | "timer" | "cron"
    label: str
    command_or_prompt: str
    is_daemon: bool = False
    status: str = "RUNNING"  # RUNNING | DONE | KILLED | ERROR
    created_at: str = ""
    finished_at: str = ""
    exit_code: Optional[int] = None
    log_path: str = ""
    iterations: int = 0
    max_iterations: Optional[int] = None
    _proc: Optional[subprocess.Popen] = field(default=None, repr=False)
    _stop_event: Optional[threading.Event] = field(default=None, repr=False)

    def to_public_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "kind": self.kind,
            "label": self.label,
            "command_or_prompt": self.command_or_prompt[:200],
            "is_daemon": self.is_daemon,
            "status": self.status,
            "created_at": self.created_at,
            "finished_at": self.finished_at,
            "exit_code": self.exit_code,
            "log_path": self.log_path,
            "iterations": self.iterations,
            "max_iterations": self.max_iterations,
        }


def _cron_matches(expr: str, dt: _dt.datetime) -> bool:
    """Minimal 5-field cron matcher (`min hour dom month dow`) supporting *, */n, a,b, a-b."""
    parts = (expr or "").strip().split()
    if len(parts) != 5:
        raise ValueError(f"CronExpression must have 5 fields (min hour dom month dow), got: {expr!r}")
    # Python weekday(): Mon=0..Sun=6 -> cron Sun=0..Sat=6
    cron_dow = (dt.weekday() + 1) % 7
    vals = [dt.minute, dt.hour, dt.day, dt.month, cron_dow]

    def _match_field(spec: str, val: int) -> bool:
        for token in spec.split(","):
            token = token.strip()
            if token == "*":
                return True
            if token.startswith("*/"):
                step = int(token[2:])
                if step > 0 and val % step == 0:
                    return True
            elif "-" in token:
                lo, hi = token.split("-", 1)
                if int(lo) <= val <= int(hi):
                    return True
            else:
                if int(token) == val:
                    return True
        return False

    return all(_match_field(p, v) for p, v in zip(parts, vals))


class BackgroundTaskManager:
    """Thread-safe manager for async PowerShell tasks, one-shot timers, and recurring cron jobs."""

    def __init__(self, state_dir: Path, on_wakeup: Optional[Callable[[Dict[str, Any]], None]] = None) -> None:
        self.state_dir = Path(state_dir)
        self.tasks_dir = self.state_dir / "tasks"
        self.tasks_dir.mkdir(parents=True, exist_ok=True)
        self.wakeups_file = self.state_dir / "wakeups.jsonl"
        self._lock = threading.Lock()
        self._tasks: Dict[str, ManagedTask] = {}
        self._on_wakeup = on_wakeup

    def _emit_wakeup(self, event: Dict[str, Any]) -> None:
        event["timestamp"] = _dt.datetime.now().isoformat(timespec="seconds")
        try:
            with self.wakeups_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps(event, ensure_ascii=False) + "\n")
        except Exception:
            pass
        if self._on_wakeup:
            try:
                self._on_wakeup(event)
            except Exception:
                pass

    def run_shell(
        self,
        command: str,
        cwd: Path,
        wait_ms_before_async: int = 10000,
        is_daemon: bool = False,
        notification_timeout_seconds: Optional[int] = None,
        timeout_s: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Run a Windows PowerShell (or POSIX sh) command with optional background tasking."""
        if sys.platform == "win32":
            argv = ["powershell", "-NoProfile", "-NonInteractive", "-Command", command]
        else:
            argv = ["bash", "-lc", command]

        wait_s = max(0.2, min(120.0, (timeout_s if timeout_s is not None else wait_ms_before_async / 1000.0)))
        if is_daemon:
            wait_s = min(wait_s, 0.5)

        task_id = f"task-{uuid.uuid4().hex[:8]}"
        log_file = self.tasks_dir / f"{task_id}.log"
        log_fp = log_file.open("w+", encoding="utf-8", errors="replace")

        proc = subprocess.Popen(
            argv,
            cwd=str(cwd),
            stdin=subprocess.PIPE,
            stdout=log_fp,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        )

        # Synchronous fast path if it finishes within wait window and is not a daemon
        if not is_daemon:
            try:
                rc = proc.wait(timeout=wait_s)
                log_fp.flush()
                log_fp.seek(0)
                output = log_fp.read()
                log_fp.close()
                try:
                    log_file.unlink(missing_ok=True)
                except Exception:
                    pass
                return {
                    "exit_code": rc,
                    "stdout": output[-4000:],
                    "stderr": "",
                    "backgrounded": False,
                }
            except subprocess.TimeoutExpired:
                pass

        # Backgrounded task
        task = ManagedTask(
            task_id=task_id,
            kind="process",
            label=command[:60],
            command_or_prompt=command,
            is_daemon=bool(is_daemon),
            status="RUNNING",
            created_at=_dt.datetime.now().isoformat(timespec="seconds"),
            log_path=str(log_file),
            _proc=proc,
            _stop_event=threading.Event(),
        )
        with self._lock:
            self._tasks[task_id] = task

        def _watcher() -> None:
            t_start = time.monotonic()
            notified_timeout = False
            while proc.poll() is None:
                if (
                    notification_timeout_seconds
                    and not notified_timeout
                    and (time.monotonic() - t_start) >= notification_timeout_seconds
                ):
                    notified_timeout = True
                    self._emit_wakeup({
                        "type": "task_timeout_notice",
                        "task_id": task_id,
                        "message": f"Task {task_id} still running after {notification_timeout_seconds}s",
                    })
                time.sleep(0.25)
            rc = proc.returncode
            log_fp.flush()
            log_fp.close()
            with self._lock:
                if task.status != "KILLED":
                    task.status = "DONE" if rc == 0 else "ERROR"
                task.exit_code = rc
                task.finished_at = _dt.datetime.now().isoformat(timespec="seconds")
            self._emit_wakeup({
                "type": "task_completed",
                "task_id": task_id,
                "exit_code": rc,
                "log_path": str(log_file),
            })

        threading.Thread(target=_watcher, daemon=True, name=f"senik-watch-{task_id}").start()
        return {
            "backgrounded": True,
            "task_id": task_id,
            "status": "RUNNING",
            "is_daemon": bool(is_daemon),
            "log_path": str(log_file),
            "note": f"Running in background as {task_id}. Use manage_task(action='status'|'kill', task_id='{task_id}').",
        }

    def schedule_job(
        self,
        prompt: str,
        duration_seconds: Optional[int] = None,
        cron_expression: Optional[str] = None,
        max_iterations: Optional[int] = None,
        is_daemon: bool = False,
    ) -> Dict[str, Any]:
        if (duration_seconds is None) == (cron_expression is None):
            raise ValueError("Provide exactly one of duration_seconds or cron_expression.")
        if cron_expression:
            # Validate cron syntax upfront
            _cron_matches(cron_expression, _dt.datetime.now())

        kind = "timer" if duration_seconds is not None else "cron"
        task_id = f"{kind}-{uuid.uuid4().hex[:8]}"
        stop_ev = threading.Event()
        log_file = self.tasks_dir / f"{task_id}.log"
        task = ManagedTask(
            task_id=task_id,
            kind=kind,
            label=f"{kind}: {prompt[:48]}",
            command_or_prompt=prompt,
            is_daemon=bool(is_daemon),
            status="RUNNING",
            created_at=_dt.datetime.now().isoformat(timespec="seconds"),
            log_path=str(log_file),
            max_iterations=max_iterations,
            _stop_event=stop_ev,
        )
        with self._lock:
            self._tasks[task_id] = task

        def _timer_runner() -> None:
            wait = max(1, int(duration_seconds or 1))
            fired = not stop_ev.wait(timeout=wait)
            with self._lock:
                if not fired:
                    task.status = "KILLED"
                else:
                    task.iterations += 1
                    task.status = "DONE"
                task.finished_at = _dt.datetime.now().isoformat(timespec="seconds")
            if fired:
                log_file.write_text(f"[FIRED] {prompt}\n", encoding="utf-8")
                self._emit_wakeup({"type": "timer_fired", "task_id": task_id, "prompt": prompt})

        def _cron_runner() -> None:
            last_min_key = ""
            while not stop_ev.is_set():
                now = _dt.datetime.now()
                mkey = now.strftime("%Y-%m-%d %H:%M")
                if mkey != last_min_key and _cron_matches(cron_expression or "* * * * *", now):
                    last_min_key = mkey
                    with self._lock:
                        task.iterations += 1
                        iters = task.iterations
                    with log_file.open("a", encoding="utf-8") as f:
                        f.write(f"[{mkey}] trigger #{iters}: {prompt}\n")
                    self._emit_wakeup({
                        "type": "cron_triggered",
                        "task_id": task_id,
                        "iteration": iters,
                        "prompt": prompt,
                    })
                    if max_iterations and iters >= max_iterations:
                        break
                stop_ev.wait(timeout=1.0)
            with self._lock:
                if task.status != "KILLED":
                    task.status = "DONE"
                task.finished_at = _dt.datetime.now().isoformat(timespec="seconds")

        target = _timer_runner if kind == "timer" else _cron_runner
        threading.Thread(target=target, daemon=True, name=f"senik-sched-{task_id}").start()
        return {
            "scheduled": True,
            "task_id": task_id,
            "kind": kind,
            "duration_seconds": duration_seconds,
            "cron_expression": cron_expression,
            "prompt": prompt,
            "wakeups_file": str(self.wakeups_file),
        }

    def manage(self, action: str, task_id: str = "", input_text: str = "") -> Dict[str, Any]:
        act = (action or "list").strip().lower()
        if act == "list":
            with self._lock:
                items = [t.to_public_dict() for t in self._tasks.values()]
            return {"count": len(items), "tasks": items}

        with self._lock:
            task = self._tasks.get(task_id)
        if task is None:
            raise KeyError(f"Unknown task_id: {task_id!r}")

        if act == "status":
            tail = ""
            if task.log_path and Path(task.log_path).is_file():
                tail = Path(task.log_path).read_text(encoding="utf-8", errors="replace")[-2500:]
            return {"task": task.to_public_dict(), "recent_log": tail}

        if act == "send_input":
            if task.kind != "process" or task._proc is None or task._proc.poll() is not None:
                raise RuntimeError(f"Task {task_id} is not a running interactive process.")
            assert task._proc.stdin is not None
            task._proc.stdin.write(input_text + ("\n" if not input_text.endswith("\n") else ""))
            task._proc.stdin.flush()
            return {"task_id": task_id, "sent_bytes": len(input_text), "status": task.status}

        if act == "kill":
            with self._lock:
                task.status = "KILLED"
                task.finished_at = _dt.datetime.now().isoformat(timespec="seconds")
            if task._stop_event is not None:
                task._stop_event.set()
            if task._proc is not None and task._proc.poll() is None:
                try:
                    task._proc.terminate()
                    task._proc.wait(timeout=3)
                except Exception:
                    try:
                        task._proc.kill()
                    except Exception:
                        pass
            return {"task_id": task_id, "killed": True}

        raise ValueError(f"Unsupported manage_task action: {action!r}. Use list|status|send_input|kill.")


# ---------------------------------------------------------------------------
# 2. UI Controls (`update_steps`, `update_focus`, `ask_question`)
# ---------------------------------------------------------------------------
class UIControlState:
    """Persists live checklist, focus phrase, and structured questions for CLI/WebUI."""

    def __init__(self, state_dir: Path) -> None:
        self.ui_file = Path(state_dir) / "ui_state.json"
        self.ui_file.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def _load(self) -> Dict[str, Any]:
        if self.ui_file.is_file():
            try:
                return json.loads(self.ui_file.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {"focus": "", "steps": [], "pending_questions": [], "updated_at": ""}

    def _save(self, data: Dict[str, Any]) -> Dict[str, Any]:
        data["updated_at"] = _dt.datetime.now().isoformat(timespec="seconds")
        self.ui_file.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return data

    def update_steps(self, steps: List[Dict[str, str]]) -> Dict[str, Any]:
        valid = {"pending", "in_progress", "done", "skipped", "failed"}
        cleaned = []
        for s in (steps or [])[:12]:
            st = str(s.get("status", "pending")).lower()
            cleaned.append({"title": str(s.get("title", "")).strip(), "status": st if st in valid else "pending"})
        with self._lock:
            data = self._load()
            data["steps"] = cleaned
            self._save(data)
        return {"ok": True, "steps_count": len(cleaned), "steps": cleaned}

    def update_focus(self, focus: str) -> Dict[str, Any]:
        with self._lock:
            data = self._load()
            data["focus"] = str(focus).strip()
            self._save(data)
        return {"ok": True, "focus": data["focus"]}

    def ask_question(self, questions: List[Dict[str, Any]]) -> Dict[str, Any]:
        cleaned = []
        for q in (questions or [])[:6]:
            cleaned.append({
                "question": str(q.get("question", "")).strip(),
                "options": [str(o) for o in (q.get("options") or [])],
                "is_multi_select": bool(q.get("is_multi_select", False)),
            })
        with self._lock:
            data = self._load()
            data["pending_questions"] = cleaned
            self._save(data)
        return {
            "awaiting_user_input": True,
            "questions": cleaned,
            "ui_state_path": str(self.ui_file),
        }

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return self._load()


# ---------------------------------------------------------------------------
# 3. `tokenade` CLI Wrapper (map / skeleton / query / impact / semantic / read / web / exec)
# ---------------------------------------------------------------------------
def _find_tokenade() -> Optional[str]:
    for cand in ("tokenade.cmd", "tokenade.exe", "tokenade"):
        p = shutil.which(cand)
        if p:
            return p
    npm_cmd = Path.home() / "AppData" / "Roaming" / "npm" / "tokenade.cmd"
    if npm_cmd.is_file():
        return str(npm_cmd)
    return None


def _run_tokenade(args: List[str], cwd: Path, timeout_s: int = 60) -> Dict[str, Any]:
    exe = _find_tokenade()
    if not exe:
        return {"ok": False, "error": "tokenade CLI not found on PATH."}
    proc = subprocess.run(
        [exe, *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        errors="replace",
        timeout=timeout_s,
    )
    return {
        "ok": proc.returncode == 0,
        "exit_code": proc.returncode,
        "stdout": (proc.stdout or "")[-6000:],
        "stderr": (proc.stderr or "")[-1500:],
    }


# ---------------------------------------------------------------------------
# 4. Domain SKILL.md Browser (Workspace + Global + Plugins + MorphHarness)
# ---------------------------------------------------------------------------
def discover_all_skills(workspace_dir: Path) -> Dict[str, Dict[str, Any]]:
    repo_root = Path(__file__).resolve().parents[2]
    roots = [
        workspace_dir / "morph_harness" / "skills",
        Path(__file__).resolve().parent / "skills",
        workspace_dir / ".agents" / "skills",
        workspace_dir.parent / ".agents" / "skills",
        repo_root / ".agents" / "skills",
        Path.home() / ".gemini" / "config" / "skills",
        Path.home() / ".gemini" / "config" / "plugins",
    ]
    found: Dict[str, Dict[str, Any]] = {}
    for root in roots:
        if not root.exists():
            continue
        for md in root.rglob("SKILL.md"):
            name = md.parent.name
            if name in found:
                continue
            desc = ""
            try:
                head = md.read_text(encoding="utf-8", errors="replace")[:1200]
                m = re.search(r"(?m)^description:\s*(.+)$", head)
                if m:
                    desc = m.group(1).strip().strip("\"'")
            except Exception:
                pass
            found[name] = {"name": name, "description": desc[:220], "path": str(md)}
    return found


# ---------------------------------------------------------------------------
# 5. Registration Hook into `DeferredToolRegistry`
# ---------------------------------------------------------------------------
def _senik_data_dir() -> Path:
    env_dir = os.environ.get("SENIK_DATA_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    legacy = Path(r"C:\SenikTempData")
    if legacy.exists():
        return legacy
    return Path.home() / ".senik" / "data"


def register_antigravity_tools(registry: Any) -> Tuple[BackgroundTaskManager, UIControlState]:
    """Registers all Antigravity-grade tools onto a `DeferredToolRegistry` instance."""
    from MultiAgenticSenik.morph_harness.tools_and_skills import ToolSpec

    state_dir = registry.workspace_dir / "morph_harness" / "_state"
    task_mgr = BackgroundTaskManager(state_dir)
    ui_state = UIControlState(state_dir)
    registry.task_manager = task_mgr
    registry.ui_state = ui_state

    # 1. manage_task
    registry.register(ToolSpec(
        name="manage_task",
        description="Manage background shell tasks and schedules: list, status, send_input, or kill.",
        parameters={
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["list", "status", "send_input", "kill"]},
                "task_id": {"type": "string"},
                "input_text": {"type": "string"},
            },
            "required": ["action"],
        },
        handler=lambda action, task_id="", input_text="": task_mgr.manage(action, task_id, input_text),
        core=False,
        tags=("task", "background", "process", "kill", "status", "manage", "daemon"),
    ))

    # 2. schedule
    registry.register(ToolSpec(
        name="schedule",
        description="Schedule a one-shot timer (duration_seconds) or recurring 5-field cron job with reactive wakeup.",
        parameters={
            "type": "object",
            "properties": {
                "prompt": {"type": "string"},
                "duration_seconds": {"type": "integer"},
                "cron_expression": {"type": "string"},
                "max_iterations": {"type": "integer"},
                "is_daemon": {"type": "boolean"},
            },
            "required": ["prompt"],
        },
        handler=lambda prompt, duration_seconds=None, cron_expression=None, max_iterations=None, is_daemon=False: task_mgr.schedule_job(
            prompt=prompt,
            duration_seconds=duration_seconds,
            cron_expression=cron_expression,
            max_iterations=max_iterations,
            is_daemon=is_daemon,
        ),
        core=False,
        tags=("schedule", "timer", "cron", "wakeup", "automation", "recurring"),
    ))

    # 3. search_web (tokenade search + ddgs fallback)
    def _search_web(query: str, top_k: int = 5, domain: str = "") -> Dict[str, Any]:
        q = f"site:{domain} {query}".strip() if domain else query
        tok_res = _run_tokenade(["search", "--json", q], cwd=registry.workspace_dir, timeout_s=30)
        if tok_res.get("ok") and tok_res.get("stdout", "").strip():
            try:
                parsed = json.loads(tok_res["stdout"])
                return {"source": "tokenade_search", "query": q, "results": parsed[: int(top_k)] if isinstance(parsed, list) else parsed}
            except Exception:
                return {"source": "tokenade_search_text", "query": q, "output": tok_res["stdout"][:3500]}
        # Fallback to existing web_search tool
        return registry.execute("web_search", {"query": q, "top_k": int(top_k), "level": 1})

    registry.register(ToolSpec(
        name="search_web",
        description="Web search with URL citations (tokenade multi-engine search with ddgs fallback).",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "top_k": {"type": "integer"},
                "domain": {"type": "string"},
            },
            "required": ["query"],
        },
        handler=_search_web,
        core=False,
        tags=("web", "search", "internet", "citations", "url", "research"),
    ))

    # 4. open_colab_browser_connection (colab-mcp bridge)
    def _open_colab(session_name: str = "", open_browser: bool = False) -> Dict[str, Any]:
        url = "https://colab.research.google.com/"
        colab_py = _senik_data_dir() / "colab_py.py"
        if session_name and colab_py.is_file():
            try:
                p = subprocess.run(
                    [registry.python_exe, str(colab_py), "url", "-s", session_name],
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                for line in (p.stdout or "").splitlines():
                    if "https://colab.research.google.com" in line:
                        url = line.strip()
                        break
            except Exception:
                pass
        if open_browser:
            webbrowser.open(url)
        return {"mcp_server": "colab-mcp", "url": url, "browser_opened": bool(open_browser), "session_name": session_name}

    registry.register(ToolSpec(
        name="open_colab_browser_connection",
        description="Open or resolve a Google Colab browser connection (colab-mcp bridge).",
        parameters={
            "type": "object",
            "properties": {
                "session_name": {"type": "string"},
                "open_browser": {"type": "boolean"},
            },
        },
        handler=_open_colab,
        core=False,
        tags=("colab", "mcp", "gpu", "browser", "notebook"),
    ))

    # 5a. tokenade_explore (map / skeleton / query / impact / semantic)
    def _tokenade_explore(mode: str, targets: Optional[List[str]] = None) -> Dict[str, Any]:
        m = (mode or "map").strip().lower()
        if m not in {"map", "skeleton", "query", "impact", "semantic"}:
            raise ValueError(f"Invalid tokenade_explore mode: {mode!r}")
        argv = [m, *(targets or [])]
        return _run_tokenade(argv, cwd=registry.workspace_dir, timeout_s=45)

    registry.register(ToolSpec(
        name="tokenade_explore",
        description="Token-efficient code exploration via tokenade (map, skeleton, query, impact, semantic).",
        parameters={
            "type": "object",
            "properties": {
                "mode": {"type": "string", "enum": ["map", "skeleton", "query", "impact", "semantic"]},
                "targets": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["mode"],
        },
        handler=_tokenade_explore,
        core=False,
        tags=("tokenade", "map", "skeleton", "query", "impact", "semantic", "explore", "code"),
    ))

    # 5b. tokenade_read (PDF, Office, media, image passage extraction)
    def _tokenade_read(path: str, prompt: str = "") -> Dict[str, Any]:
        argv = ["read", path]
        if prompt:
            argv.extend(["--prompt", prompt])
        return _run_tokenade(argv, cwd=registry.workspace_dir, timeout_s=60)

    registry.register(ToolSpec(
        name="tokenade_read",
        description="Extract text or targeted passages from PDFs, Office docs, audio/video, and images via tokenade read.",
        parameters={
            "type": "object",
            "properties": {"path": {"type": "string"}, "prompt": {"type": "string"}},
            "required": ["path"],
        },
        handler=_tokenade_read,
        core=False,
        tags=("tokenade", "read", "pdf", "docx", "media", "image", "ocr"),
    ))

    # 5c. tokenade_web (concurrent search / web fetch)
    def _tokenade_web(mode: str, items: List[str], as_json: bool = False) -> Dict[str, Any]:
        m = (mode or "search").strip().lower()
        if m not in {"search", "web"}:
            raise ValueError("tokenade_web mode must be 'search' or 'web'.")
        argv = [m]
        if m == "search" and as_json:
            argv.append("--json")
        argv.extend(items or [])
        return _run_tokenade(argv, cwd=registry.workspace_dir, timeout_s=45)

    registry.register(ToolSpec(
        name="tokenade_web",
        description="Concurrent multi-engine web search or multi-URL page fetching via tokenade search/web.",
        parameters={
            "type": "object",
            "properties": {
                "mode": {"type": "string", "enum": ["search", "web"]},
                "items": {"type": "array", "items": {"type": "string"}},
                "as_json": {"type": "boolean"},
            },
            "required": ["mode", "items"],
        },
        handler=_tokenade_web,
        core=False,
        tags=("tokenade", "web", "search", "fetch", "url", "concurrent"),
    ))

    # 5d. tokenade_exec (sandboxed one-shot compute)
    def _tokenade_exec(lang: str, script: str) -> Dict[str, Any]:
        return _run_tokenade(["exec", "--lang", lang, "--script", script], cwd=registry.workspace_dir, timeout_s=45)

    registry.register(ToolSpec(
        name="tokenade_exec",
        description="Run a sandboxed one-shot script (python, node, bash, etc.) via tokenade exec without bloating context.",
        parameters={
            "type": "object",
            "properties": {
                "lang": {"type": "string"},
                "script": {"type": "string"},
            },
            "required": ["lang", "script"],
        },
        handler=_tokenade_exec,
        core=False,
        tags=("tokenade", "exec", "compute", "python", "node", "script"),
    ))

    # 6a. update_steps / update_focus / ask_question
    registry.register(ToolSpec(
        name="update_steps",
        description="Update the live ordered step checklist displayed in the Senik UI.",
        parameters={
            "type": "object",
            "properties": {
                "steps": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "title": {"type": "string"},
                            "status": {"type": "string", "enum": ["pending", "in_progress", "done", "skipped", "failed"]},
                        },
                    },
                }
            },
            "required": ["steps"],
        },
        handler=lambda steps: ui_state.update_steps(steps),
        core=False,
        tags=("ui", "steps", "checklist", "progress", "plan"),
    ))

    registry.register(ToolSpec(
        name="update_focus",
        description="Update the live high-level status summary shown in the Senik UI.",
        parameters={
            "type": "object",
            "properties": {"focus": {"type": "string"}},
            "required": ["focus"],
        },
        handler=lambda focus: ui_state.update_focus(focus),
        core=False,
        tags=("ui", "focus", "status", "progress"),
    ))

    registry.register(ToolSpec(
        name="ask_question",
        description="Present structured multiple-choice clarification questions to the user.",
        parameters={
            "type": "object",
            "properties": {
                "questions": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "question": {"type": "string"},
                            "options": {"type": "array", "items": {"type": "string"}},
                            "is_multi_select": {"type": "boolean"},
                        },
                    },
                }
            },
            "required": ["questions"],
        },
        handler=lambda questions: ui_state.ask_question(questions),
        core=False,
        tags=("ui", "question", "clarify", "ask", "interactive"),
    ))

    # 6b. Domain Skills (list_skills / read_skill)
    def _list_skills(query: str = "") -> Dict[str, Any]:
        skills = discover_all_skills(registry.workspace_dir)
        q = (query or "").strip().lower()
        items = [
            v for v in sorted(skills.values(), key=lambda x: x["name"])
            if not q or q in v["name"].lower() or q in v["description"].lower()
        ]
        return {"count": len(items), "skills": items[:40]}

    def _read_skill(name: str, max_chars: int = 6000) -> Dict[str, Any]:
        skills = discover_all_skills(registry.workspace_dir)
        entry = skills.get(name)
        if not entry:
            # Fuzzy fallback
            for k, v in skills.items():
                if name.lower() in k.lower():
                    entry = v
                    break
        if not entry:
            raise FileNotFoundError(f"Skill not found: {name!r}")
        text = Path(entry["path"]).read_text(encoding="utf-8", errors="replace")
        return {"name": entry["name"], "path": entry["path"], "content": text[: int(max_chars)]}

    registry.register(ToolSpec(
        name="list_skills",
        description="List available domain SKILL.md runbooks (MultiAgenticSenik, LocalCore, DiscordSenik, GCP, etc.).",
        parameters={"type": "object", "properties": {"query": {"type": "string"}}},
        handler=_list_skills,
        core=False,
        tags=("skills", "runbook", "skill.md", "docs", "domain"),
    ))

    registry.register(ToolSpec(
        name="read_skill",
        description="Read a domain SKILL.md runbook by name.",
        parameters={
            "type": "object",
            "properties": {"name": {"type": "string"}, "max_chars": {"type": "integer"}},
            "required": ["name"],
        },
        handler=_read_skill,
        core=False,
        tags=("skills", "read", "runbook", "skill.md"),
    ))

    return task_mgr, ui_state
