#!/usr/bin/env python3
"""
DiscordPersonMemoryStore — Privacy-Aware Temporal Per-Person Memory
====================================================================
SQLite-persisted memory strictly keyed by `discord_user_id`.
Guarantees:
  - Scope isolation (`"public"` vs `"private"`): DM facts default to `"private"` and
    are NEVER injected when responding in a `"public"` channel or to another user.
  - Temporal lifecycle (`status="active" | "superseded" | "deleted"`, `updated_at`,
    `supersedes_fact_id`): updated facts cleanly supersede prior values without contradiction.
  - Clean `forget_fact()` deletion for any user or Nikolas.
  - Strictly skips interrogative/recall turns so questions NEVER overwrite locked facts.
"""

from __future__ import annotations

import json
import re
import sqlite3
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

_STOPWORDS = frozenset({
    "and", "or", "is", "are", "was", "were", "the", "a", "an", "what", "when",
    "where", "who", "which", "our", "your", "my", "this", "that", "for", "with",
    "you", "me", "it", "not", "yes", "no",
})

_QUESTION_PREFIX_RE = re.compile(
    r"^(what|when|where|who|which|why|how|tell\s+me|remind|recall|confirm|repeat|do\s+you|can\s+you|did\s+i|does)\b",
    re.I,
)


def _third_personize_memory_text(text: str) -> str:
    t = str(text or "")
    t = re.sub(r"\bI'm\b", "the user is", t, flags=re.I)
    t = re.sub(r"\bI've\b", "the user has", t, flags=re.I)
    t = re.sub(r"\bI'd\b", "the user would", t, flags=re.I)
    t = re.sub(r"\bI'll\b", "the user will", t, flags=re.I)
    t = re.sub(r"\bmyself\b", "the user", t, flags=re.I)
    t = re.sub(r"\bmine\b", "the user's", t, flags=re.I)
    t = re.sub(r"\bmy\b", "the user's", t, flags=re.I)
    t = re.sub(r"\bme\b", "the user", t, flags=re.I)
    t = re.sub(r"\bI\b", "the user", t)
    return t


def _is_valid_value(val: str) -> bool:
    v = (val or "").strip()
    if len(v) < 2 or "?" in v:
        return False
    low = v.lower()
    if low in _STOPWORDS:
        return False
    if low.startswith(("and ", "or ", "what ", "which ", "who ")):
        return False
    return True


def _normalize_scope(scope: Optional[str]) -> str:
    s = (scope or "public").strip().lower()
    return "private" if s in ("private", "dm", "direct") else "public"


@dataclass
class PersonMemoryRecord:
    user_id: str
    display_name: str
    aliases: List[str] = field(default_factory=list)
    relationship: str = "friend"
    verbatim_facts: Dict[str, str] = field(default_factory=dict)
    preferences: List[str] = field(default_factory=list)
    last_seen: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class DiscordPersonMemoryStore:
    """SQLite-persisted privacy-aware temporal per-person memory store."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        if db_path is None:
            db_path = Path(__file__).resolve().parent / "state" / "discord_person_memory.db"
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _conn(self, immediate: bool = False):
        conn = sqlite3.connect(str(self.db_path), timeout=10.0, isolation_level=None if immediate else "")
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA busy_timeout=5000")
            if immediate:
                conn.execute("BEGIN IMMEDIATE")
            yield conn
            conn.commit()
        except Exception:
            if immediate:
                try:
                    conn.rollback()
                except Exception:
                    pass
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS discord_persons (
                    user_id TEXT PRIMARY KEY,
                    display_name TEXT NOT NULL,
                    aliases_json TEXT NOT NULL DEFAULT '[]',
                    relationship TEXT NOT NULL DEFAULT 'friend',
                    verbatim_facts_json TEXT NOT NULL DEFAULT '{}',
                    preferences_json TEXT NOT NULL DEFAULT '[]',
                    last_seen TEXT NOT NULL DEFAULT ''
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS discord_person_facts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    fact_key TEXT NOT NULL,
                    fact_value TEXT NOT NULL,
                    scope TEXT NOT NULL DEFAULT 'public',
                    status TEXT NOT NULL DEFAULT 'active',
                    updated_at TEXT NOT NULL,
                    valid_from TEXT NOT NULL DEFAULT '',
                    valid_until TEXT,
                    supersedes_fact_id INTEGER
                )
                """
            )
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(discord_person_facts)").fetchall()}
            if "valid_from" not in cols:
                conn.execute("ALTER TABLE discord_person_facts ADD COLUMN valid_from TEXT NOT NULL DEFAULT ''")
            if "valid_until" not in cols:
                conn.execute("ALTER TABLE discord_person_facts ADD COLUMN valid_until TEXT")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_discord_facts_user_key_status "
                "ON discord_person_facts (user_id, fact_key, status)"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS episodic_memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    speaker_id TEXT NOT NULL,
                    scope TEXT NOT NULL DEFAULT 'public',
                    source_client TEXT NOT NULL DEFAULT 'discord',
                    modality TEXT NOT NULL DEFAULT 'text',
                    summary TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    valid_until TEXT
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_episodic_speaker_scope "
                "ON episodic_memories (speaker_id, scope, valid_until)"
            )

    @staticmethod
    def _parse_pref_entries(raw_json: str) -> List[Dict[str, str]]:
        out: List[Dict[str, str]] = []
        for item in json.loads(raw_json or "[]"):
            if isinstance(item, dict):
                txt = str(item.get("text") or "").strip()
                sc = _normalize_scope(str(item.get("scope") or "public"))
                if txt:
                    out.append({"text": txt, "scope": sc})
            elif isinstance(item, str) and item.strip():
                out.append({"text": item.strip(), "scope": "public"})
        return out

    @classmethod
    def _row_to_record(cls, row: sqlite3.Row) -> PersonMemoryRecord:
        entries = cls._parse_pref_entries(row["preferences_json"] or "[]")
        return PersonMemoryRecord(
            user_id=row["user_id"],
            display_name=row["display_name"],
            aliases=json.loads(row["aliases_json"] or "[]"),
            relationship=row["relationship"] or "friend",
            verbatim_facts=json.loads(row["verbatim_facts_json"] or "{}"),
            preferences=[e["text"] for e in entries],
            last_seen=row["last_seen"] or "",
        )

    def _upsert_temporal_fact(
        self,
        conn: sqlite3.Connection,
        user_id: str,
        fact_key: str,
        fact_value: str,
        scope: str,
        now: str,
    ) -> None:
        prev = conn.execute(
            """
            SELECT id, fact_value, scope FROM discord_person_facts
            WHERE user_id = ? AND fact_key = ? AND status = 'active'
            ORDER BY id DESC LIMIT 1
            """,
            (user_id, fact_key),
        ).fetchone()
        if prev and prev["fact_value"] == fact_value and prev["scope"] == scope:
            conn.execute("UPDATE discord_person_facts SET updated_at = ? WHERE id = ?", (now, prev["id"]))
            return
        supersedes_id = None
        if prev:
            supersedes_id = int(prev["id"])
            conn.execute(
                "UPDATE discord_person_facts SET status = 'superseded', valid_until = ?, updated_at = ? WHERE id = ?",
                (now, now, supersedes_id),
            )
        conn.execute(
            """
            INSERT INTO discord_person_facts
                (user_id, fact_key, fact_value, scope, status, updated_at, valid_from, valid_until, supersedes_fact_id)
            VALUES (?, ?, ?, ?, 'active', ?, ?, NULL, ?)
            """,
            (user_id, fact_key, fact_value, scope, now, now, supersedes_id),
        )

    def _sync_active_facts_json(self, conn: sqlite3.Connection, user_id: str) -> None:
        rows = conn.execute(
            "SELECT fact_key, fact_value FROM discord_person_facts WHERE user_id = ? AND status = 'active' ORDER BY id ASC",
            (user_id,),
        ).fetchall()
        active_map = {r["fact_key"]: r["fact_value"] for r in rows}
        conn.execute(
            "UPDATE discord_persons SET verbatim_facts_json = ? WHERE user_id = ?",
            (json.dumps(active_map, ensure_ascii=False), user_id),
        )

    def upsert_person(
        self,
        user_id: str,
        display_name: str,
        aliases: Optional[Iterable[str]] = None,
        relationship: Optional[str] = None,
        verbatim_facts: Optional[Dict[str, str]] = None,
        preferences: Optional[Iterable[str]] = None,
        scope: str = "public",
    ) -> PersonMemoryRecord:
        uid = str(user_id).strip()
        sc = _normalize_scope(scope)
        existing = self.get_person(uid)
        now = datetime.now(timezone.utc).isoformat()

        merged_aliases = list(existing.aliases) if existing else []
        for a in (aliases or []):
            a_clean = str(a).strip()
            if a_clean and a_clean not in merged_aliases:
                merged_aliases.append(a_clean)

        with self._conn(immediate=True) as conn:
            prev_row = conn.execute(
                "SELECT display_name, aliases_json, relationship, preferences_json FROM discord_persons WHERE user_id = ?",
                (uid,),
            ).fetchone()
            merged_aliases = json.loads(prev_row["aliases_json"] or "[]") if prev_row else []
            for a in (aliases or []):
                a_clean = str(a).strip()
                if a_clean and a_clean not in merged_aliases:
                    merged_aliases.append(a_clean)
            merged_pref_entries = self._parse_pref_entries(prev_row["preferences_json"] if prev_row else "[]")
            seen_pref = {(e["text"], e["scope"]) for e in merged_pref_entries}
            for p in (preferences or []):
                p_c = str(p).strip()
                if p_c and (p_c, sc) not in seen_pref:
                    merged_pref_entries.append({"text": p_c, "scope": sc})
                    seen_pref.add((p_c, sc))

            rel = relationship or (prev_row["relationship"] if prev_row and prev_row["relationship"] else "friend")
            name = display_name.strip() or (prev_row["display_name"] if prev_row and prev_row["display_name"] else uid)

            conn.execute(
                """
                INSERT INTO discord_persons
                    (user_id, display_name, aliases_json, relationship, verbatim_facts_json, preferences_json, last_seen)
                VALUES (?, ?, ?, ?, '{}', ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    display_name=excluded.display_name,
                    aliases_json=excluded.aliases_json,
                    relationship=excluded.relationship,
                    preferences_json=excluded.preferences_json,
                    last_seen=excluded.last_seen
                """,
                (
                    uid,
                    name,
                    json.dumps(merged_aliases, ensure_ascii=False),
                    rel,
                    json.dumps(merged_pref_entries[-20:], ensure_ascii=False),
                    now,
                ),
            )
            for k, v in (verbatim_facts or {}).items():
                k_c, v_c = str(k).strip(), str(v).strip()
                if k_c and _is_valid_value(v_c):
                    self._upsert_temporal_fact(conn, uid, k_c, v_c, sc, now)
            self._sync_active_facts_json(conn, uid)
        return self.get_person(uid)  # type: ignore[return-value]

    def get_scoped_preferences(
        self,
        user_id: str,
        channel_scope: str = "public",
        requester_id: Optional[str] = None,
    ) -> List[str]:
        """Return preferences allowed for (channel_scope, requester_id); fails closed on None requester."""
        uid = str(user_id).strip()
        sc = _normalize_scope(channel_scope)
        allow_private = (sc == "private") and (requester_id is not None) and (str(requester_id).strip() == uid)
        with self._conn() as conn:
            row = conn.execute("SELECT preferences_json FROM discord_persons WHERE user_id = ?", (uid,)).fetchone()
        if not row:
            return []
        entries = self._parse_pref_entries(row["preferences_json"] or "[]")
        return [e["text"] for e in entries if allow_private or e["scope"] == "public"]

    def get_scoped_facts(
        self,
        user_id: str,
        channel_scope: str = "public",
        requester_id: Optional[str] = None,
    ) -> Dict[str, str]:
        """
        Hard privacy rule:
          - `"private"` facts for User A are ONLY returned when `channel_scope == "private"`
            AND `requester_id == user_id`.
          - In `"public"` channels or for any other requester, ONLY `"public"` active facts return.
        """
        uid = str(user_id).strip()
        sc = _normalize_scope(channel_scope)
        allow_private = (sc == "private") and (requester_id is not None) and (str(requester_id).strip() == uid)
        with self._conn() as conn:
            if allow_private:
                rows = conn.execute(
                    "SELECT fact_key, fact_value FROM discord_person_facts WHERE user_id = ? AND status = 'active' ORDER BY id ASC",
                    (uid,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT fact_key, fact_value FROM discord_person_facts WHERE user_id = ? AND status = 'active' AND scope = 'public' ORDER BY id ASC",
                    (uid,),
                ).fetchall()
        return {r["fact_key"]: r["fact_value"] for r in rows}

    def get_fact_history(self, user_id: str, fact_key: Optional[str] = None) -> List[Dict[str, Any]]:
        uid = str(user_id).strip()
        with self._conn() as conn:
            if fact_key:
                rows = conn.execute(
                    "SELECT * FROM discord_person_facts WHERE user_id = ? AND fact_key = ? ORDER BY id ASC",
                    (uid, fact_key.strip()),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM discord_person_facts WHERE user_id = ? ORDER BY id ASC",
                    (uid,),
                ).fetchall()
        return [dict(r) for r in rows]

    def forget_fact(self, user_id: str, fact_key: str) -> Dict[str, Any]:
        """Cleanly mark matching active fact(s) deleted and sync active map."""
        uid = str(user_id).strip()
        fk = str(fact_key).strip().lower()
        fk_esc = fk.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        now = datetime.now(timezone.utc).isoformat()
        with self._conn() as conn:
            cur = conn.execute(
                """
                UPDATE discord_person_facts
                SET status = 'deleted', valid_until = ?, updated_at = ?
                WHERE user_id = ? AND status = 'active'
                  AND (LOWER(fact_key) = ? OR LOWER(fact_value) LIKE ? ESCAPE '\\')
                """,
                (now, now, uid, fk, f"%{fk_esc}%"),
            )
            deleted = cur.rowcount
            self._sync_active_facts_json(conn, uid)
            cur_ep = conn.execute(
                """
                UPDATE episodic_memories
                SET valid_until = ?
                WHERE speaker_id = ? AND valid_until IS NULL
                  AND LOWER(summary) LIKE ? ESCAPE '\\'
                """,
                (now, uid, f"%{fk_esc}%"),
            )
            ep_deleted = cur_ep.rowcount
        harvest_purged = {"sft_removed": 0, "dpo_removed": 0}
        try:
            from MultiAgenticSenik.morph_harness.compaction_harvester import purge_harvest_records
            harvest_purged = purge_harvest_records(speaker_id=uid, query=fact_key)
        except Exception:
            pass
        return {
            "ok": True,
            "user_id": uid,
            "fact_key": fact_key,
            "deleted_count": deleted,
            "episodic_deleted": ep_deleted,
            "harvest_purged": harvest_purged,
        }

    def save_episodic_memory(
        self,
        *,
        speaker_id: str,
        summary: str,
        scope: str = "public",
        source_client: str = "discord",
        modality: str = "text",
    ) -> int:
        uid = str(speaker_id).strip()
        sc = _normalize_scope(scope)
        mod = "vision" if modality == "vision" else "text"
        clean_sum = re.sub(r"\s+", " ", (summary or "").strip())[:360]
        if not uid or not clean_sum:
            return 0
        now = datetime.now(timezone.utc).isoformat()
        with self._conn() as conn:
            cur = conn.execute(
                """
                INSERT INTO episodic_memories (speaker_id, scope, source_client, modality, summary, created_at, valid_until)
                VALUES (?, ?, ?, ?, ?, ?, NULL)
                """,
                (uid, sc, (source_client or "discord").strip(), mod, clean_sum, now),
            )
            return int(cur.lastrowid or 0)

    def recall_episodic_memories(
        self,
        speaker_id: str,
        query: str,
        *,
        channel_scope: str = "public",
        requester_id: Optional[str] = None,
        limit: int = 3,
    ) -> List[Dict[str, Any]]:
        uid = str(speaker_id).strip()
        sc = _normalize_scope(channel_scope)
        allow_private = (sc == "private") and (requester_id is not None) and (str(requester_id).strip() == uid)
        with self._conn() as conn:
            if allow_private:
                rows = conn.execute(
                    "SELECT id, speaker_id, scope, source_client, modality, summary, created_at FROM episodic_memories "
                    "WHERE speaker_id = ? AND valid_until IS NULL ORDER BY id DESC LIMIT 40",
                    (uid,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT id, speaker_id, scope, source_client, modality, summary, created_at FROM episodic_memories "
                    "WHERE speaker_id = ? AND scope = 'public' AND valid_until IS NULL ORDER BY id DESC LIMIT 40",
                    (uid,),
                ).fetchall()
        if not rows:
            return []
        qtoks = set(re.findall(r"[a-z0-9]{2,}", (query or "").lower()))
        scored: List[Tuple[float, Dict[str, Any]]] = []
        for idx, r in enumerate(rows):
            d = dict(r)
            stoks = set(re.findall(r"[a-z0-9]{2,}", d["summary"].lower()))
            ov = len(qtoks & stoks) if qtoks else 1
            if qtoks and ov == 0 and d["modality"] != "vision":
                continue
            rrf_s = (1.0 / (60.0 + idx + 1)) + (ov * 0.05) + (0.02 if d["modality"] == "vision" else 0.0)
            d["rrf_score"] = round(rrf_s, 6)
            scored.append((rrf_s, d))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [d for _, d in scored[:limit]]

    @staticmethod
    def parse_temporal_fact_update(text: str) -> Optional[Tuple[str, str]]:
        """Extract (fact_key, fact_value) from natural updates like 'switched my editor to Neovim' or 'remember that my dog's name is Comet'."""
        raw = (text or "").strip()
        if not raw:
            return None
        m_upd = re.search(
            r"\b(?:switched|changed|updated|moved)\s+(?:my\s+)?([A-Za-z][A-Za-z0-9_ '\-]{1,36}?)\s+(?:to|into)\s+([^\.\!\?\n]{1,120})",
            raw,
            re.I,
        )
        if m_upd:
            k = re.sub(r"[^a-z0-9_]+", "_", m_upd.group(1).strip().lower()).strip("_")
            v = m_upd.group(2).strip().rstrip(".")
            if k and v:
                return k, v
        m_rem = re.search(
            r"(?:remember\s+(?:that\s+)?)?(?:my\s+)([A-Za-z][A-Za-z0-9_ '\-]{1,36}?)(?:'s\s+name)?\s+(?:is|are)\s+([^\.\!\?\n]{1,120})",
            raw,
            re.I,
        )
        if m_rem:
            k = re.sub(r"[^a-z0-9_]+", "_", m_rem.group(1).strip().lower()).strip("_")
            v = m_rem.group(2).strip().rstrip(".")
            if k and v:
                return k, v
        return None

    def ingest_natural_update(
        self,
        *,
        user_id: str,
        display_name: str,
        text: str,
        scope: str = "public",
    ) -> Optional[Tuple[str, str]]:
        parsed = self.parse_temporal_fact_update(text)
        if not parsed:
            return None
        k, v = parsed
        self.upsert_person(
            user_id=user_id,
            display_name=display_name,
            verbatim_facts={k: v},
            scope=scope,
        )
        return k, v

    def recall_scoped_facts(
        self,
        user_id: str,
        query: str,
        *,
        channel_scope: str = "public",
        requester_id: Optional[str] = None,
    ) -> List[Tuple[str, str]]:
        """Return matching active (fact_key, fact_value) pairs respecting DM vs guild scope."""
        facts = self.get_scoped_facts(user_id, channel_scope=channel_scope, requester_id=requester_id)
        qtoks = set(re.findall(r"[a-z0-9]{2,}", (query or "").lower()))
        if not qtoks:
            return list(facts.items())
        scored: List[Tuple[int, str, str]] = []
        for k, v in facts.items():
            ftoks = set(re.findall(r"[a-z0-9]{2,}", f"{k} {v}".lower()))
            ov = len(qtoks & ftoks)
            if ov > 0:
                scored.append((ov, k, v))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [(k, v) for _, k, v in scored]

    def get_person(self, user_id: str) -> Optional[PersonMemoryRecord]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM discord_persons WHERE user_id = ?",
                (str(user_id).strip(),),
            ).fetchone()
        return self._row_to_record(row) if row else None

    def find_by_name_or_alias(self, name: str) -> Optional[PersonMemoryRecord]:
        needle = (name or "").strip().lstrip("@").lower()
        if not needle:
            return None
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM discord_persons").fetchall()
        for row in rows:
            rec = self._row_to_record(row)
            if rec.display_name.lower() == needle or rec.user_id.lower() == needle:
                return rec
            if any(a.lower() == needle for a in rec.aliases):
                return rec
        return None

    def list_all(self) -> List[PersonMemoryRecord]:
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM discord_persons ORDER BY last_seen DESC").fetchall()
        return [self._row_to_record(r) for r in rows]

    def seed_from_family_registry(self, registry_path: Optional[Path] = None) -> int:
        """Seed canonical Senik family & Discord friend profiles from discord_family_registry.json."""
        if registry_path is None:
            registry_path = Path(__file__).resolve().parents[2] / "DiscordSenik" / "discord_family_registry.json"
        rp = Path(registry_path)
        if not rp.is_file():
            return 0
        try:
            data = json.loads(rp.read_text(encoding="utf-8"))
        except Exception:
            return 0
        count = 0
        for bucket in ("members", "offline_members"):
            for raw_id, entry in (data.get(bucket) or {}).items():
                if not isinstance(entry, dict):
                    continue
                raw_name = str(entry.get("name") or raw_id).strip()
                role = str(entry.get("role") or "friend").strip()
                ctx = str(entry.get("context") or "").strip()
                # Extract base display name + parenthetical aliases (e.g. "Key (Keyshawn / Lowered ELITE35)")
                base_name = re.sub(r"\s*\(.*?\)\s*", "", raw_name).strip() or raw_name
                aliases: List[str] = [base_name, raw_name]
                for m in re.finditer(r"\(([^)]+)\)", raw_name):
                    for part in re.split(r"[/,]", m.group(1)):
                        p_c = part.strip()
                        if p_c:
                            aliases.append(p_c)
                if raw_id == "$VIP" or base_name.lower() == "nikolas":
                    uid = "u_nik"
                    aliases.extend(["Nik", "Nikolas", "IRONIC999", "ironic999"])
                    role = "creator/owner"
                else:
                    uid = str(raw_id)
                facts = {"profile": ctx} if ctx else {}
                self.upsert_person(
                    user_id=uid,
                    display_name=base_name,
                    aliases=aliases,
                    relationship=role,
                    verbatim_facts=facts,
                    scope="public",
                )
                count += 1
        return count

    def get_aggregate_counts(self) -> Dict[str, int]:
        """Return aggregate counts ONLY (zero fact text exposed for /status & /dashboard)."""
        with self._conn() as conn:
            u_cnt = conn.execute("SELECT COUNT(*) AS c FROM discord_persons").fetchone()["c"]
            pub_cnt = conn.execute(
                "SELECT COUNT(*) AS c FROM discord_person_facts WHERE status = 'active' AND scope = 'public'"
            ).fetchone()["c"]
            priv_cnt = conn.execute(
                "SELECT COUNT(*) AS c FROM discord_person_facts WHERE status = 'active' AND scope = 'private'"
            ).fetchone()["c"]
        return {
            "total_users": int(u_cnt),
            "active_public_facts": int(pub_cnt),
            "active_private_facts": int(priv_cnt),
        }

    def resolve_mentions(
        self,
        text: str,
        speaker_id: str,
        explicit_mention_ids: Optional[Iterable[str]] = None,
    ) -> List[PersonMemoryRecord]:
        found: Dict[str, PersonMemoryRecord] = {}
        spk = str(speaker_id).strip()

        for mid in (explicit_mention_ids or []):
            mid_s = str(mid).strip()
            if mid_s and mid_s != spk:
                rec = self.get_person(mid_s)
                if rec:
                    found[rec.user_id] = rec

        for m in re.finditer(r"<@!?(\d+)>", text or ""):
            uid = m.group(1)
            if uid != spk:
                rec = self.get_person(uid)
                if rec:
                    found[rec.user_id] = rec

        for m in re.finditer(r"@([A-Za-z0-9_.-]{2,32})", text or ""):
            rec = self.find_by_name_or_alias(m.group(1))
            if rec and rec.user_id != spk:
                found[rec.user_id] = rec

        txt_low = (text or "").lower()
        if txt_low:
            for rec in self.list_all():
                if rec.user_id == spk or rec.user_id in found:
                    continue
                for nm in [rec.display_name] + list(rec.aliases):
                    if len(nm) >= 3 and re.search(rf"\b{re.escape(nm.lower())}\b", txt_low):
                        found[rec.user_id] = rec
                        break

        return list(found.values())

    def extract_and_record(
        self,
        user_id: str,
        display_name: str,
        user_text: str,
        relationship: Optional[str] = None,
        scope: str = "public",
    ) -> Tuple[PersonMemoryRecord, Dict[str, str]]:
        """
        Post-turn verbatim extractor with temporal supersession & scope tagging.
        Strictly skips interrogative/recall turns.
        """
        txt = (user_text or "").strip()
        extracted_facts: Dict[str, str] = {}
        extracted_prefs: List[str] = []

        is_question = bool(txt.endswith("?") or _QUESTION_PREFIX_RE.match(txt))
        if txt and not is_question:
            for m in re.finditer(
                r"\bmy\s+([a-zA-Z0-9_' -]{2,28}?)\s+is\s+([^.!?\n,;]{2,64}?)(?=\s+and\s+(?:my|i)\b|[.!?\n,;]|$)",
                txt,
                re.I,
            ):
                key = re.sub(r"\s+", "_", m.group(1).strip().lower())
                val = m.group(2).strip().rstrip(".,;:!?")
                if _is_valid_value(val) and key not in ("name_is",):
                    extracted_facts[key] = val

            for m in re.finditer(
                r"\b(?:switched|changed|updated)\s+my\s+([a-zA-Z0-9_' -]{2,28}?)\s+to\s+([^.!?\n,;]{2,64}?)(?=\s+and\s+(?:my|i)\b|[.!?\n,;]|$)",
                txt,
                re.I,
            ):
                key = re.sub(r"\s+", "_", m.group(1).strip().lower())
                val = m.group(2).strip().rstrip(".,;:!?")
                if _is_valid_value(val) and key not in ("name_is",):
                    extracted_facts[key] = val

            # Location: "I live in <city>" OR "I moved to <city>"
            m_live = re.search(
                r"\bi\s+(?:live\s+in|moved\s+to|relocated\s+to)\s+([^.!?\n,;]{2,48}?)(?=\s+and\s+(?:my|i)\b|[.!?\n,;]|$)",
                txt,
                re.I,
            )
            if m_live and _is_valid_value(m_live.group(1)):
                extracted_facts["location"] = m_live.group(1).strip()

            m_work = re.search(
                r"\bi\s+(?:work\s+as|am\s+a|switched\s+to\s+being\s+a)\s+([^.!?\n,;]{2,48}?)(?=\s+and\s+(?:my|i)\b|[.!?\n,;]|$)",
                txt,
                re.I,
            )
            if m_work and _is_valid_value(m_work.group(1)):
                extracted_facts["role"] = m_work.group(1).strip()

            m_code = re.search(
                r"(?:codename|code\s*name|project)\s+is\s+['\"`]?([A-Za-z0-9][A-Za-z0-9_ -]{2,36})['\"`]?",
                txt,
                re.I,
            )
            if m_code and _is_valid_value(m_code.group(1)):
                extracted_facts["project_codename"] = m_code.group(1).strip()

            for m in re.finditer(r"\bi\s+(?:prefer|like|love)\s+([^.!?\n;]{2,64})", txt, re.I):
                val = m.group(1).strip().rstrip(".,;:!?")
                if _is_valid_value(val):
                    extracted_prefs.append(val)

            m_rem = re.search(r"\bremember(?:\s+that)?\s+([^.!?\n]{4,120})", txt, re.I)
            if m_rem and _is_valid_value(m_rem.group(1)) and not extracted_facts:
                extracted_facts["note"] = m_rem.group(1).strip()

        rec = self.upsert_person(
            user_id=user_id,
            display_name=display_name,
            relationship=relationship,
            verbatim_facts=extracted_facts,
            preferences=extracted_prefs,
            scope=scope,
        )
        return rec, extracted_facts

    def render_person_context(
        self,
        speaker_id: str,
        text: str = "",
        explicit_mention_ids: Optional[Iterable[str]] = None,
        channel_scope: str = "public",
    ) -> str:
        """Render strictly isolated, privacy-scoped speaker & mentioned-person context cards."""
        sc = _normalize_scope(channel_scope)
        spk = self.get_person(speaker_id)
        is_nik = (
            str(speaker_id or "").strip().lower() in ("u_nik", "nikolas", "nik", "owner")
            or (spk is not None and (spk.display_name or "").strip().lower() in ("nikolas", "nik"))
        )
        subject = "Nikolas (Nik)" if is_nik else ((spk.display_name if spk is not None else "") or "the current speaker")
        lines: List[str] = [
            f"[PER-PERSON MEMORY — Speaker & Circle — SCOPE={sc.upper()}, STRICT ISOLATION, NEVER MIX FACTS OR REVEAL PRIVATE DM FACTS]",
            "YOU ARE SENIK (an AI companion). You are NOT Nikolas. "
            f"The user speaking to you right now IS {subject}. "
            f"Address {subject} as 'you' and refer to their wife/family as 'your wife', 'your family', etc. — never talk about {subject} as a separate third person. "
            "The facts below are strictly about THE USER'S life, NEVER yours. "
            "Never claim the user's partner, family, or life events as your own, and never invent dates or details not stated below.",
        ]
        if is_nik:
            lines.append("Nikolas's wife is Nacariah (Cari), and her favorite color is pink.")
        if spk:
            scoped_facts = self.get_scoped_facts(spk.user_id, channel_scope=sc, requester_id=speaker_id)
            scoped_prefs = self.get_scoped_preferences(spk.user_id, channel_scope=sc, requester_id=speaker_id)
            facts_str = _third_personize_memory_text(", ".join(f"{k}=`{v}`" for k, v in scoped_facts.items())) or "none"
            prefs_str = _third_personize_memory_text("; ".join(scoped_prefs[-5:])) or "none"
            lines.append(
                f"CURRENT SPEAKER: {spk.display_name} (id={spk.user_id}, relationship={spk.relationship}) | "
                f"facts about {spk.display_name}: {facts_str} | preferences of {spk.display_name}: {prefs_str}"
            )
        mentions = self.resolve_mentions(text, speaker_id=speaker_id, explicit_mention_ids=explicit_mention_ids)
        for m in mentions[:4]:
            # Mentioned users NEVER expose private facts/preferences to another requester!
            m_facts = self.get_scoped_facts(m.user_id, channel_scope="public", requester_id=speaker_id)
            m_prefs = self.get_scoped_preferences(m.user_id, channel_scope="public", requester_id=speaker_id)
            facts_str = _third_personize_memory_text(", ".join(f"{k}=`{v}`" for k, v in m_facts.items())) or "none"
            prefs_str = _third_personize_memory_text("; ".join(m_prefs[-4:])) or "none"
            lines.append(
                f"MENTIONED PERSON: {m.display_name} (id={m.user_id}, relationship={m.relationship}) | "
                f"public facts about {m.display_name}: {facts_str} | preferences of {m.display_name}: {prefs_str}"
            )
        return "\n".join(lines)
