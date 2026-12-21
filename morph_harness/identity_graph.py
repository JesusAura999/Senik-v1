"""Deterministic Identity Graph preventing cross-person and cross-scope RAG bleed."""
from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional

DEFAULT_DB_PATH = Path(__file__).resolve().parent / "state" / "identity_graph.db"
VALID_ROLES = frozenset({"creator", "trusted", "guest"})
VALID_SCOPES = frozenset({"private_dm", "group_chat", "repo_work"})


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class IdentityGraph:
    """SQLite-backed deterministic entity, fact-supersession, and scope-isolation store."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA foreign_keys=ON")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._conn() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS entities (
                    entity_id TEXT PRIMARY KEY,
                    display_name TEXT NOT NULL,
                    role TEXT NOT NULL,
                    allowed_scopes_json TEXT NOT NULL,
                    discord_id TEXT UNIQUE,
                    voice_id TEXT UNIQUE,
                    handle TEXT UNIQUE,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS entity_facts (
                    fact_id TEXT PRIMARY KEY,
                    entity_id TEXT NOT NULL,
                    fact_key TEXT NOT NULL,
                    fact_value TEXT NOT NULL,
                    scope TEXT NOT NULL,
                    supersedes_id TEXT,
                    active INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(entity_id) REFERENCES entities(entity_id)
                );
                """
            )

    def upsert_entity(
        self,
        *,
        entity_id: str,
        display_name: str,
        role: str = "guest",
        allowed_scopes: Optional[Iterable[str]] = None,
        discord_id: Optional[str] = None,
        voice_id: Optional[str] = None,
        handle: Optional[str] = None,
    ) -> Dict[str, Any]:
        role_norm = str(role).strip().lower()
        if role_norm not in VALID_ROLES:
            raise ValueError(f"Invalid role {role!r}; expected one of {sorted(VALID_ROLES)}")
        scopes = sorted({str(s).strip() for s in (allowed_scopes or ("group_chat",)) if str(s).strip() in VALID_SCOPES})
        if not scopes:
            raise ValueError(f"allowed_scopes must contain at least one of {sorted(VALID_SCOPES)}")
        eid = str(entity_id).strip()
        dname = str(display_name).strip()
        now = _utc_now()
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO entities (entity_id, display_name, role, allowed_scopes_json, discord_id, voice_id, handle, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(entity_id) DO UPDATE SET
                    display_name=excluded.display_name,
                    role=excluded.role,
                    allowed_scopes_json=excluded.allowed_scopes_json,
                    discord_id=COALESCE(excluded.discord_id, entities.discord_id),
                    voice_id=COALESCE(excluded.voice_id, entities.voice_id),
                    handle=COALESCE(excluded.handle, entities.handle),
                    updated_at=excluded.updated_at
                """,
                (
                    eid,
                    dname,
                    role_norm,
                    json.dumps(scopes),
                    str(discord_id).strip() if discord_id else None,
                    str(voice_id).strip() if voice_id else None,
                    str(handle).strip().lower() if handle else None,
                    now,
                ),
            )
        return self.resolve(eid) or {}

    def resolve(self, lookup_key: str) -> Optional[Dict[str, Any]]:
        """Resolve an entity deterministically by entity_id, discord_id, voice_id, or handle."""
        key = str(lookup_key or "").strip()
        if not key:
            return None
        with self._conn() as conn:
            row = conn.execute(
                """
                SELECT * FROM entities
                WHERE entity_id = ? OR discord_id = ? OR voice_id = ? OR handle = ?
                LIMIT 1
                """,
                (key, key, key, key.lower()),
            ).fetchone()
        if row is None:
            return None
        return {
            "entity_id": row["entity_id"],
            "display_name": row["display_name"],
            "role": row["role"],
            "allowed_scopes": json.loads(row["allowed_scopes_json"]),
            "discord_id": row["discord_id"],
            "voice_id": row["voice_id"],
            "handle": row["handle"],
            "updated_at": row["updated_at"],
        }

    def add_fact(
        self,
        *,
        entity_id: str,
        fact_key: str,
        fact_value: str,
        scope: str = "private_dm",
        supersedes_id: Optional[str] = None,
        fact_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Record an explicit fact; if supersedes_id is provided, invalidate the old fact."""
        scope_norm = str(scope).strip()
        if scope_norm not in VALID_SCOPES:
            raise ValueError(f"Invalid scope {scope!r}")
        fid = str(fact_id or f"fact_{uuid.uuid4().hex[:10]}").strip()
        now = _utc_now()
        with self._conn() as conn:
            if supersedes_id:
                conn.execute(
                    "UPDATE entity_facts SET active = 0 WHERE fact_id = ? AND entity_id = ?",
                    (str(supersedes_id).strip(), str(entity_id).strip()),
                )
            conn.execute(
                """
                INSERT INTO entity_facts (fact_id, entity_id, fact_key, fact_value, scope, supersedes_id, active, created_at)
                VALUES (?, ?, ?, ?, ?, ?, 1, ?)
                """,
                (fid, str(entity_id).strip(), str(fact_key).strip(), str(fact_value).strip(), scope_norm, supersedes_id, now),
            )
        return {
            "fact_id": fid,
            "entity_id": str(entity_id).strip(),
            "fact_key": str(fact_key).strip(),
            "fact_value": str(fact_value).strip(),
            "scope": scope_norm,
            "supersedes_id": supersedes_id,
            "active": True,
            "created_at": now,
        }

    def active_facts(self, entity_id: str, *, scope: Optional[str] = None) -> List[Dict[str, Any]]:
        """Return active (non-superseded) facts for an entity, optionally filtered by scope."""
        eid = str(entity_id).strip()
        with self._conn() as conn:
            if scope:
                scope_norm = str(scope).strip()
                if scope_norm == "group_chat":
                    rows = conn.execute(
                        "SELECT * FROM entity_facts WHERE entity_id = ? AND active = 1 AND scope != 'private_dm' ORDER BY created_at ASC",
                        (eid,),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT * FROM entity_facts WHERE entity_id = ? AND active = 1 AND scope = ? ORDER BY created_at ASC",
                        (eid, scope_norm),
                    ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM entity_facts WHERE entity_id = ? AND active = 1 ORDER BY created_at ASC",
                    (eid,),
                ).fetchall()
        return [dict(r) for r in rows]

    def render_identity_header(self, lookup_key: str, scope: str) -> str:
        """Render a compact (<50 token) deterministic identity header for the prompt."""
        scope_norm = str(scope).strip()
        ent = self.resolve(lookup_key)
        if ent is None:
            return f"[ID: unknown | role=guest | scope={scope_norm}]"
        allowed = scope_norm in ent["allowed_scopes"]
        flag = "ok" if allowed else "restricted"
        facts = self.active_facts(ent["entity_id"], scope=scope_norm)[:2]
        fact_str = "; ".join(f"{f['fact_key']}={f['fact_value']}" for f in facts)
        header = f"[ID: {ent['display_name']} ({ent['entity_id']}) | role={ent['role']} | scope={scope_norm}:{flag}"
        if fact_str:
            header += f" | {fact_str[:90]}"
        header += "]"
        return header[:200]

    def filter_memory_scope(
        self,
        memories: Iterable[Dict[str, Any]],
        entity_id: str,
        scope: str,
    ) -> List[Dict[str, Any]]:
        """Hard-block private_dm memories from leaking into group_chat or other entity_ids."""
        eid = str(entity_id).strip()
        scope_norm = str(scope).strip()
        kept: List[Dict[str, Any]] = []
        for mem in memories or ():
            if not isinstance(mem, dict):
                continue
            m_owner = str(mem.get("entity_id") or "").strip()
            m_scope = str(mem.get("scope") or "private_dm").strip()
            # Never leak across distinct entity_ids when an owner is tagged
            if m_owner and m_owner != eid:
                continue
            # Never leak private_dm into group_chat
            if scope_norm == "group_chat" and m_scope == "private_dm":
                continue
            # Non-matching explicit repo_work/private_dm isolation
            if m_scope == "private_dm" and scope_norm != "private_dm":
                continue
            kept.append(dict(mem))
        return kept
