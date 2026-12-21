"""Thread-safe SQLite WAL session store with persistent file snapshots and turn revert."""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
import tempfile
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

DEFAULT_DB_PATH = Path(__file__).resolve().parent / "state" / "senik_sessions.db"
DEFAULT_SNAPSHOTS_DIR = Path(__file__).resolve().parent / "state" / "session_snapshots"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".senik_rev_", dir=str(target.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _parse_json_list(raw: Any) -> List[str]:
    if not raw:
        return []
    try:
        val = json.loads(str(raw))
        return [str(x) for x in val] if isinstance(val, list) else []
    except Exception:
        return []


def _parse_json_dict(raw: Any) -> Dict[str, Dict[str, Any]]:
    if not raw:
        return {}
    try:
        val = json.loads(str(raw))
        return val if isinstance(val, dict) else {}
    except Exception:
        return {}


def _is_revertible(pre_snapshots: Dict[str, Dict[str, Any]], reverted: bool) -> bool:
    if reverted or not pre_snapshots:
        return False
    for snap in pre_snapshots.values():
        if not isinstance(snap, dict):
            continue
        if snap.get("existed"):
            bkp = snap.get("backup")
            if bkp and Path(str(bkp)).is_file():
                return True
        else:
            return True
    return False


class SessionStore:
    """Thread-safe persistent multi-turn session history and snapshot revert store."""

    def __init__(
        self,
        db_path: Optional[str | Path] = None,
        snapshots_dir: Optional[str | Path] = None,
    ) -> None:
        self.db_path = Path(db_path).resolve() if db_path is not None else DEFAULT_DB_PATH
        self.snapshots_dir = Path(snapshots_dir).resolve() if snapshots_dir is not None else DEFAULT_SNAPSHOTS_DIR
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA foreign_keys=ON")
            conn.execute("PRAGMA busy_timeout=5000")
            yield conn
            conn.commit()
        except Exception:
            try:
                conn.rollback()
            except Exception:
                pass
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._lock:
            with self._connect() as conn:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS sessions (
                        session_id TEXT PRIMARY KEY,
                        workspace_root TEXT NOT NULL,
                        title TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS session_turns (
                        turn_id TEXT PRIMARY KEY,
                        session_id TEXT NOT NULL,
                        run_id TEXT NOT NULL,
                        surface TEXT NOT NULL,
                        prompt TEXT NOT NULL,
                        answer TEXT NOT NULL,
                        files_modified_json TEXT NOT NULL DEFAULT '[]',
                        diff_preview TEXT NOT NULL DEFAULT '',
                        tx_state TEXT NOT NULL DEFAULT 'NONE',
                        pre_snapshots_json TEXT NOT NULL DEFAULT '{}',
                        reverted INTEGER NOT NULL DEFAULT 0,
                        created_at TEXT NOT NULL,
                        FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                    );

                    CREATE INDEX IF NOT EXISTS idx_session_turns_session
                        ON session_turns(session_id, created_at);
                    CREATE INDEX IF NOT EXISTS idx_session_turns_run
                        ON session_turns(session_id, run_id);
                    """
                )

    def create_session(
        self,
        workspace_root: str | Path,
        *,
        title: Optional[str] = None,
        surface: str = "alacritty",
    ) -> Dict[str, Any]:
        ws = str(Path(workspace_root).resolve())
        ws_name = Path(ws).name or ws
        surf = str(surface or "alacritty").strip().lower() or "alacritty"
        clean_title = str(title or "").strip() or f"{ws_name} ({surf})"
        sid = f"ses_{uuid.uuid4().hex[:12]}"
        now = _utc_now()
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO sessions (session_id, workspace_root, title, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (sid, ws, clean_title, now, now),
                )
        return {
            "session_id": sid,
            "workspace_root": ws,
            "title": clean_title,
            "created_at": now,
            "updated_at": now,
        }

    def list_sessions(self, limit: int = 30) -> List[Dict[str, Any]]:
        cap = max(1, min(500, int(limit or 30)))
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(
                    """
                    SELECT
                        s.session_id,
                        s.workspace_root,
                        s.title,
                        s.created_at,
                        s.updated_at,
                        COUNT(t.turn_id) AS turn_count,
                        (
                            SELECT t2.surface FROM session_turns t2
                            WHERE t2.session_id = s.session_id
                            ORDER BY t2.rowid DESC LIMIT 1
                        ) AS last_surface,
                        (
                            SELECT CASE WHEN t3.reverted = 1 THEN 'REVERTED' ELSE t3.tx_state END
                            FROM session_turns t3
                            WHERE t3.session_id = s.session_id
                            ORDER BY t3.rowid DESC LIMIT 1
                        ) AS last_status
                    FROM sessions s
                    LEFT JOIN session_turns t ON t.session_id = s.session_id
                    GROUP BY s.session_id
                    ORDER BY s.updated_at DESC, s.rowid DESC
                    LIMIT ?
                    """,
                    (cap,),
                ).fetchall()
        return [
            {
                "session_id": str(r["session_id"]),
                "workspace_root": str(r["workspace_root"]),
                "title": str(r["title"]),
                "created_at": str(r["created_at"]),
                "updated_at": str(r["updated_at"]),
                "turn_count": int(r["turn_count"] or 0),
                "last_surface": str(r["last_surface"] or ""),
                "last_status": str(r["last_status"] or ""),
            }
            for r in rows
        ]

    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        sid = str(session_id or "").strip()
        if not sid:
            return None
        with self._lock:
            with self._connect() as conn:
                srow = conn.execute(
                    """
                    SELECT session_id, workspace_root, title, created_at, updated_at
                    FROM sessions WHERE session_id = ?
                    """,
                    (sid,),
                ).fetchone()
                if srow is None:
                    return None
                trows = conn.execute(
                    """
                    SELECT turn_id, run_id, surface, prompt, answer,
                           files_modified_json, diff_preview, tx_state,
                           pre_snapshots_json, reverted, created_at
                    FROM session_turns
                    WHERE session_id = ?
                    ORDER BY rowid ASC
                    """,
                    (sid,),
                ).fetchall()
        turns: List[Dict[str, Any]] = []
        for r in trows:
            pre_snaps = _parse_json_dict(r["pre_snapshots_json"])
            reverted = bool(r["reverted"])
            turns.append({
                "turn_id": str(r["turn_id"]),
                "run_id": str(r["run_id"]),
                "surface": str(r["surface"]),
                "prompt": str(r["prompt"]),
                "answer": str(r["answer"]),
                "files_modified": _parse_json_list(r["files_modified_json"]),
                "diff_preview": str(r["diff_preview"] or ""),
                "tx_state": str(r["tx_state"] or "NONE"),
                "reverted": reverted,
                "revertible": _is_revertible(pre_snaps, reverted),
                "created_at": str(r["created_at"]),
            })
        return {
            "session_id": str(srow["session_id"]),
            "workspace_root": str(srow["workspace_root"]),
            "title": str(srow["title"]),
            "created_at": str(srow["created_at"]),
            "updated_at": str(srow["updated_at"]),
            "turns": turns,
            "context_preview": self.render_session_context(sid),
        }

    def record_turn(
        self,
        session_id: str,
        *,
        run_id: str,
        surface: str,
        prompt: str,
        answer: str,
        files_modified: List[str],
        diff_preview: str,
        tx_state: str,
        pre_snapshots: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        sid = str(session_id or "").strip()
        if not sid:
            raise KeyError("session_id is required")
        turn_id = f"trn_{uuid.uuid4().hex[:12]}"
        now = _utc_now()
        surf = str(surface or "alacritty").strip().lower() or "alacritty"
        files_list = [str(f) for f in (files_modified or []) if str(f)]
        persisted_snaps: Dict[str, Dict[str, Any]] = {}

        with self._lock:
            with self._connect() as conn:
                exists = conn.execute(
                    "SELECT 1 FROM sessions WHERE session_id = ?",
                    (sid,),
                ).fetchone()
                if exists is None:
                    raise KeyError(f"Session not found: {sid}")

                if pre_snapshots:
                    turn_dir = self.snapshots_dir / sid / turn_id
                    for idx, (key, snap) in enumerate(pre_snapshots.items()):
                        if not isinstance(snap, dict):
                            continue
                        orig_path = Path(str(snap.get("path") or key))
                        existed = bool(snap.get("existed"))
                        persisted_backup: Optional[str] = None
                        if existed:
                            src_bkp_raw = snap.get("backup")
                            if src_bkp_raw:
                                src_bkp = Path(str(src_bkp_raw))
                                if src_bkp.is_file():
                                    turn_dir.mkdir(parents=True, exist_ok=True)
                                    dst_bkp = turn_dir / f"{idx:04d}_{orig_path.name}.bak"
                                    shutil.copy2(src_bkp, dst_bkp)
                                    persisted_backup = str(dst_bkp.resolve())
                        persisted_snaps[str(key)] = {
                            "path": str(orig_path.resolve()),
                            "existed": existed,
                            "backup": persisted_backup,
                        }

                conn.execute(
                    """
                    INSERT INTO session_turns (
                        turn_id, session_id, run_id, surface, prompt, answer,
                        files_modified_json, diff_preview, tx_state,
                        pre_snapshots_json, reverted, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                    """,
                    (
                        turn_id,
                        sid,
                        str(run_id or ""),
                        surf,
                        str(prompt or ""),
                        str(answer or ""),
                        json.dumps(files_list, ensure_ascii=False),
                        str(diff_preview or ""),
                        str(tx_state or "NONE"),
                        json.dumps(persisted_snaps, ensure_ascii=False),
                        now,
                    ),
                )
                conn.execute(
                    "UPDATE sessions SET updated_at = ? WHERE session_id = ?",
                    (now, sid),
                )

        return {
            "turn_id": turn_id,
            "session_id": sid,
            "run_id": str(run_id or ""),
            "surface": surf,
            "prompt": str(prompt or ""),
            "answer": str(answer or ""),
            "files_modified": files_list,
            "diff_preview": str(diff_preview or ""),
            "tx_state": str(tx_state or "NONE"),
            "reverted": False,
            "revertible": _is_revertible(persisted_snaps, False),
            "created_at": now,
        }

    def revert_turn(
        self,
        session_id: str,
        run_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        sid = str(session_id or "").strip()
        target_rid = str(run_id).strip() if run_id is not None and str(run_id).strip() else None

        with self._lock:
            with self._connect() as conn:
                srow = conn.execute(
                    "SELECT session_id FROM sessions WHERE session_id = ?",
                    (sid,),
                ).fetchone()
                if srow is None:
                    raise KeyError(f"Session not found: {sid}")

                if target_rid is not None:
                    row = conn.execute(
                        """
                        SELECT turn_id, run_id, pre_snapshots_json, reverted
                        FROM session_turns
                        WHERE session_id = ? AND run_id = ?
                        ORDER BY rowid DESC LIMIT 1
                        """,
                        (sid, target_rid),
                    ).fetchone()
                    if row is None:
                        raise ValueError(f"No turn found for run_id={target_rid} in session {sid}")
                    if bool(row["reverted"]):
                        raise ValueError(f"Turn run_id={target_rid} is already reverted")
                    pre_snaps = _parse_json_dict(row["pre_snapshots_json"])
                    if not pre_snaps:
                        raise ValueError(f"Turn run_id={target_rid} has no pre_snapshots to revert")
                else:
                    rows = conn.execute(
                        """
                        SELECT turn_id, run_id, pre_snapshots_json, reverted
                        FROM session_turns
                        WHERE session_id = ? AND reverted = 0
                        ORDER BY rowid DESC
                        """,
                        (sid,),
                    ).fetchall()
                    row = None
                    pre_snaps = {}
                    for cand in rows:
                        snaps = _parse_json_dict(cand["pre_snapshots_json"])
                        if snaps:
                            row = cand
                            pre_snaps = snaps
                            break
                    if row is None:
                        raise ValueError(f"No revertible turn found in session {sid}")

                # Pre-validate that all required backup files still exist before restoring anything.
                items = list(pre_snaps.values())
                for snap in items:
                    if not isinstance(snap, dict):
                        continue
                    if snap.get("existed"):
                        bkp = snap.get("backup")
                        if not bkp or not Path(str(bkp)).is_file():
                            raise ValueError(f"Snapshot backup missing for {snap.get('path')}")

                restored_list: List[str] = []
                for snap in reversed(items):
                    if not isinstance(snap, dict):
                        continue
                    target = Path(str(snap["path"]))
                    if snap.get("existed"):
                        data = Path(str(snap["backup"])).read_bytes()
                        _atomic_write_bytes(target, data)
                        restored_list.append(str(target))
                    else:
                        if target.exists():
                            target.unlink()
                        restored_list.append(str(target))

                now = _utc_now()
                conn.execute(
                    "UPDATE session_turns SET reverted = 1 WHERE turn_id = ?",
                    (str(row["turn_id"]),),
                )
                conn.execute(
                    "UPDATE sessions SET updated_at = ? WHERE session_id = ?",
                    (now, sid),
                )

                return {
                    "ok": True,
                    "session_id": sid,
                    "reverted_run_id": str(row["run_id"]),
                    "files_restored": restored_list,
                }

    def render_session_context(
        self,
        session_id: str,
        *,
        max_turns: int = 6,
        max_chars: int = 4000,
    ) -> str:
        sid = str(session_id or "").strip()
        if not sid:
            return ""
        tcap = max(1, int(max_turns))
        ccap = max(120, int(max_chars))
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(
                    """
                    SELECT surface, prompt, answer, files_modified_json
                    FROM session_turns
                    WHERE session_id = ? AND reverted = 0
                    ORDER BY rowid DESC
                    LIMIT ?
                    """,
                    (sid, tcap),
                ).fetchall()
        if not rows:
            return ""
        lines: List[str] = []
        for r in reversed(rows):
            surf = str(r["surface"] or "alacritty")
            prompt = " ".join(str(r["prompt"] or "").split())[:320]
            answer = " ".join(str(r["answer"] or "").split())[:420]
            files = _parse_json_list(r["files_modified_json"])
            f_note = f" (files: {', '.join(files[:8])})" if files else ""
            lines.append(f"[{surf}] User: {prompt} -> Senik: {answer}{f_note}")
        block = "Prior session context:\n" + "\n".join(lines)
        if len(block) <= ccap:
            return block
        # Drop oldest lines first so the most recent turns stay intact.
        kept = list(lines)
        while kept and len("Prior session context:\n" + "\n".join(kept)) > ccap:
            kept.pop(0)
        if kept:
            return "Prior session context:\n" + "\n".join(kept)
        return block[-ccap:]
