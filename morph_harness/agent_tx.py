"""Lightweight transactional rollback runtime for multi-step agent mutations."""
from __future__ import annotations

import difflib
import json
import os
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

DEFAULT_JOURNAL_DIR = Path(__file__).resolve().parent / "state" / "tx_journals"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".senik_tx_", dir=str(target.parent))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


class AgentTransaction:
    """Context-managed file mutation & staged side-effect transaction with rollback."""

    def __init__(
        self,
        tx_id: Optional[str] = None,
        *,
        journal_dir: Optional[Path] = None,
    ) -> None:
        self.tx_id = (tx_id or f"tx_{uuid.uuid4().hex[:12]}").strip()
        self.journal_dir = Path(journal_dir) if journal_dir is not None else DEFAULT_JOURNAL_DIR
        self.journal_dir.mkdir(parents=True, exist_ok=True)
        self.journal_path = self.journal_dir / f"{self.tx_id}.jsonl"
        self.backup_dir = self.journal_dir / f"{self.tx_id}_backups"

        # Maps resolved path string -> {"path": Path, "existed": bool, "backup": Optional[Path]}
        self._snapshots: Dict[str, Dict[str, Any]] = {}
        self._outbox: List[Dict[str, Any]] = []
        self.state: str = "OPEN"
        self._log("BEGIN", {})

    def _log(self, event: str, data: Dict[str, Any]) -> None:
        rec = {"ts": _utc_now(), "tx_id": self.tx_id, "event": event, **data}
        with self.journal_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def _ensure_open(self) -> None:
        if self.state != "OPEN":
            raise RuntimeError(f"Transaction {self.tx_id} is {self.state}, not OPEN")

    def _snapshot_once(self, target: Path) -> None:
        key = str(target.resolve())
        if key in self._snapshots:
            return
        if target.exists():
            self.backup_dir.mkdir(parents=True, exist_ok=True)
            backup_path = self.backup_dir / f"{len(self._snapshots):04d}_{target.name}.bak"
            raw = target.read_bytes()
            backup_path.write_bytes(raw)
            self._snapshots[key] = {"path": target, "existed": True, "backup": backup_path}
            self._log("SNAPSHOT", {"path": key, "existed": True, "bytes": len(raw)})
        else:
            self._snapshots[key] = {"path": target, "existed": False, "backup": None}
            self._log("SNAPSHOT", {"path": key, "existed": False, "bytes": 0})

    def write_file(self, path: str | Path, content: str | bytes, *, encoding: str = "utf-8") -> Path:
        """Snapshot original bytes (or mark new) then atomically write content."""
        self._ensure_open()
        target = Path(path)
        self._snapshot_once(target)
        data = content if isinstance(content, (bytes, bytearray)) else str(content).encode(encoding)
        _atomic_write_bytes(target, bytes(data))
        self._log("WRITE_FILE", {"path": str(target.resolve()), "bytes": len(data)})
        return target

    def patch_file(
        self,
        path: str | Path,
        old_text: str,
        new_text: str,
        *,
        encoding: str = "utf-8",
    ) -> Path:
        """Snapshot original bytes then replace exact old_text with new_text once."""
        self._ensure_open()
        target = Path(path)
        if not target.exists():
            raise FileNotFoundError(f"Cannot patch missing file: {target}")
        self._snapshot_once(target)
        orig = target.read_text(encoding=encoding)
        if old_text not in orig:
            raise ValueError(f"old_text not found in {target}")
        updated = orig.replace(old_text, new_text, 1)
        _atomic_write_bytes(target, updated.encode(encoding))
        self._log("PATCH_FILE", {"path": str(target.resolve()), "delta": len(updated) - len(orig)})
        return target

    def stage_side_effect(self, kind: str, payload: Dict[str, Any]) -> None:
        """Buffer an irreversible side effect (e.g. discord_post, email_send, webhook)."""
        self._ensure_open()
        entry = {"kind": str(kind).strip(), "payload": dict(payload or {})}
        self._outbox.append(entry)
        self._log("STAGE_SIDE_EFFECT", entry)

    def pending_side_effects(self) -> List[Dict[str, Any]]:
        """Return a shallow copy of buffered outbox side effects."""
        return [dict(e) for e in self._outbox]

    def diff_summary(
        self,
        workspace_root: Optional[Path] = None,
        *,
        max_chars: int = 3000,
    ) -> Tuple[List[str], str]:
        """Compute (files_modified, unified_diff_preview) from transaction snapshots."""
        root = Path(workspace_root).resolve() if workspace_root is not None else None
        files_modified: List[str] = []
        diff_chunks: List[str] = []
        for snap in self._snapshots.values():
            target: Path = snap["path"]
            rel = str(target)
            if root is not None:
                try:
                    rel = str(target.resolve().relative_to(root)).replace("\\", "/")
                except ValueError:
                    rel = str(target)
            files_modified.append(rel)
            old_lines: List[str] = []
            if snap.get("existed") and snap.get("backup") is not None and Path(snap["backup"]).exists():
                old_lines = Path(snap["backup"]).read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
            new_lines: List[str] = []
            if target.exists():
                new_lines = target.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
            ud = "".join(difflib.unified_diff(old_lines, new_lines, fromfile=f"a/{rel}", tofile=f"b/{rel}", n=2))
            if ud:
                diff_chunks.append(ud)
        joined = "\n".join(diff_chunks).strip()
        if len(joined) > max_chars:
            joined = joined[:max_chars] + "\n... [diff truncated]"
        return files_modified, joined

    def rollback(self, reason: str = "") -> Dict[str, Any]:
        """Idempotently restore modified files, delete new files, and clear outbox."""
        if self.state == "ROLLED_BACK":
            return {"tx_id": self.tx_id, "state": self.state, "idempotent": True, "restored": 0, "deleted": 0}
        if self.state == "COMMITTED":
            raise RuntimeError(f"Cannot rollback already COMMITTED transaction {self.tx_id}")

        restored = 0
        deleted = 0
        for snap in reversed(list(self._snapshots.values())):
            target: Path = snap["path"]
            if snap["existed"]:
                backup_path: Optional[Path] = snap["backup"]
                if backup_path is not None and backup_path.exists():
                    _atomic_write_bytes(target, backup_path.read_bytes())
                    restored += 1
            else:
                if target.exists():
                    target.unlink()
                    deleted += 1

        cleared = len(self._outbox)
        self._outbox.clear()
        self.state = "ROLLED_BACK"
        self._log(
            "ROLLED_BACK",
            {"reason": str(reason or ""), "restored": restored, "deleted": deleted, "cleared_outbox": cleared},
        )
        return {
            "tx_id": self.tx_id,
            "state": self.state,
            "idempotent": False,
            "restored": restored,
            "deleted": deleted,
            "cleared_outbox": cleared,
        }

    def commit(
        self,
        dispatcher: Optional[Callable[[str, Dict[str, Any]], Any]] = None,
    ) -> Dict[str, Any]:
        """Mark transaction COMMITTED and flush staged side effects."""
        self._ensure_open()
        self.state = "COMMITTED"
        dispatched = 0
        pending = list(self._outbox)
        self._outbox.clear()
        if dispatcher is not None:
            for item in pending:
                dispatcher(item["kind"], item["payload"])
                dispatched += 1
        self._log("COMMITTED", {"files_touched": len(self._snapshots), "dispatched": dispatched, "staged": len(pending)})
        return {
            "tx_id": self.tx_id,
            "state": self.state,
            "files_touched": len(self._snapshots),
            "dispatched": dispatched,
            "staged": len(pending),
        }

    def __enter__(self) -> "AgentTransaction":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        if exc_type is not None and self.state == "OPEN":
            self.rollback(reason=f"{exc_type.__name__}: {exc}")
        return False
