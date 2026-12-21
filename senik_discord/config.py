"""Configuration, credential loading, canonical family mapping, and single-instance lock."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple


ROOT_DIR = Path(__file__).resolve().parents[2]  # SenikAntiGravity/
MULTI_DIR = Path(__file__).resolve().parents[1]  # MultiAgenticSenik/
LEGACY_DISCORD_DIR = ROOT_DIR / "DiscordSenik"
DEFAULT_ENV_PATH = LEGACY_DISCORD_DIR / ".env"
DEFAULT_FAMILY_REGISTRY = LEGACY_DISCORD_DIR / "discord_family_registry.json"
DEFAULT_LOCK_PATH = Path(
    os.environ.get("SENIK_DISCORD_LOCK_PATH", str(MULTI_DIR / "morph_harness" / "state" / "senik_discord.lock"))
)


@dataclass(frozen=True)
class FamilyMember:
    discord_id: str
    canonical_name: str
    canonical_id: str
    role: str
    context: str
    is_creator: bool = False


@dataclass
class DiscordBotConfig:
    token: str
    client_id: str
    vip_user_id: str
    gateway_url: str
    family_by_id: Dict[str, FamilyMember]
    family_by_alias: Dict[str, FamilyMember]
    debounce_seconds: float = 1.5
    lock_path: Path = DEFAULT_LOCK_PATH
    mode_state_path: Optional[Path] = None


def _parse_dotenv(path: Path) -> Dict[str, str]:
    vals: Dict[str, str] = {}
    if not path.is_file():
        return vals
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k:
            vals[k] = v
    return vals


def _short_canonical_name(raw_name: str) -> str:
    """Turn 'Nikolas (Nik)' -> 'Nikolas', 'Key (Keyshawn / Lowered ELITE35)' -> 'Key'."""
    base = re.sub(r"\s*\([^)]*\)", "", raw_name or "").strip()
    return base or raw_name.strip()


def _canonical_id_for(short_name: str, discord_id: str, is_creator: bool) -> str:
    if is_creator:
        return "u_nik"
    slug = re.sub(r"[^a-z0-9]+", "_", short_name.lower()).strip("_")
    return f"u_{slug}" if slug else f"discord_{discord_id}"


def load_family_registry(
    vip_user_id: str,
    registry_path: Path = DEFAULT_FAMILY_REGISTRY,
) -> Tuple[Dict[str, FamilyMember], Dict[str, FamilyMember]]:
    by_id: Dict[str, FamilyMember] = {}
    by_alias: Dict[str, FamilyMember] = {}
    if not registry_path.is_file():
        return by_id, by_alias

    data = json.loads(registry_path.read_text(encoding="utf-8"))
    members = data.get("members") or {}
    for raw_key, info in members.items():
        is_creator = raw_key == "$VIP" or (vip_user_id and str(raw_key) == str(vip_user_id))
        did = str(vip_user_id if raw_key == "$VIP" else raw_key)
        if not did or did == "YOUR_DISCORD_ID_HERE":
            continue
        raw_name = str(info.get("name") or "").strip()
        short_name = _short_canonical_name(raw_name)
        cid = _canonical_id_for(short_name, did, is_creator)
        fm = FamilyMember(
            discord_id=did,
            canonical_name=short_name,
            canonical_id=cid,
            role=str(info.get("role") or "friend").strip(),
            context=str(info.get("context") or "").strip(),
            is_creator=is_creator,
        )
        by_id[did] = fm
        # Index aliases from parentheticals & short name
        aliases = {short_name.lower(), raw_name.lower()}
        for paren in re.findall(r"\(([^)]+)\)", raw_name):
            for part in re.split(r"[/,]", paren):
                tok = part.strip().lower()
                if tok:
                    aliases.add(tok)
        if is_creator:
            aliases.update({"ironic999", "nik", "nikolas"})
        if short_name.lower() == "key":
            aliases.update({"loweredelite35", "lowered elite35", "keyshawn"})
        for a in aliases:
            by_alias[a] = fm
    return by_id, by_alias


def load_config(
    env_path: Path = DEFAULT_ENV_PATH,
    registry_path: Path = DEFAULT_FAMILY_REGISTRY,
    *,
    lock_path: Optional[Path] = None,
) -> DiscordBotConfig:
    env_vals = _parse_dotenv(env_path)
    token = os.environ.get("DISCORD_TOKEN") or env_vals.get("DISCORD_TOKEN") or ""
    client_id = os.environ.get("DISCORD_CLIENT_ID") or env_vals.get("DISCORD_CLIENT_ID") or ""
    vip_user_id = os.environ.get("VIP_USER_ID") or env_vals.get("VIP_USER_ID") or ""
    gateway_url = os.environ.get("SENIK_GATEWAY_BASE_URL", "http://127.0.0.1:18080").rstrip("/")
    by_id, by_alias = load_family_registry(vip_user_id, registry_path)
    effective_lock = Path(lock_path) if lock_path is not None else Path(
        os.environ.get("SENIK_DISCORD_LOCK_PATH", str(DEFAULT_LOCK_PATH))
    )
    raw_mode_path = (os.environ.get("SENIK_DISCORD_MODE_STATE_PATH") or "").strip()
    effective_mode_path = Path(raw_mode_path) if raw_mode_path else (MULTI_DIR / "morph_harness" / "state" / "discord_mode_state.json")
    return DiscordBotConfig(
        token=token,
        client_id=client_id,
        vip_user_id=str(vip_user_id),
        gateway_url=gateway_url,
        family_by_id=by_id,
        family_by_alias=by_alias,
        lock_path=effective_lock,
        mode_state_path=effective_mode_path,
    )


def resolve_speaker(
    cfg: DiscordBotConfig,
    discord_user_id: str,
    username: str = "",
    display_name: str = "",
) -> Tuple[str, str, str, bool]:
    """Return (canonical_id, canonical_name, role, is_creator) strictly from immutable Discord snowflake ID.
    NEVER grants creator or registered family identity via mutable nickname/alias fallback.
    """
    did = str(discord_user_id or "").strip()
    is_vip = bool(did and cfg.vip_user_id and did == cfg.vip_user_id)
    if did and did in cfg.family_by_id:
        fm = cfg.family_by_id[did]
        return fm.canonical_id, fm.canonical_name, fm.role, is_vip
    clean_name = (display_name or username or f"User_{did[-4:]}").strip()
    if did:
        return f"discord_{did}", clean_name, "friend", is_vip
    slug = re.sub(r"[^a-z0-9]+", "_", (username or clean_name).lower()).strip("_") or "anon"
    return f"discord_{slug}", clean_name, "friend", is_vip
