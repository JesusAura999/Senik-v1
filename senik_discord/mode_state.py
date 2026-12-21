"""Persistent Discord routing mode state (`normal` vs `maximum`) with creator auth and scope resolution."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional

from .config import DiscordBotConfig, MULTI_DIR

MODE_NORMAL = "normal"
MODE_MAXIMUM = "maximum"
VALID_MODES = (MODE_NORMAL, MODE_MAXIMUM)
CREATOR_USER_ID = "539431523057926165"
DEFAULT_MODE_STATE_PATH = MULTI_DIR / "morph_harness" / "state" / "discord_mode_state.json"


def configured_mode_state_path(path: Optional[Path] = None) -> Path:
    if path is not None:
        return Path(path)
    env_path = (os.environ.get("SENIK_DISCORD_MODE_STATE_PATH") or "").strip()
    return Path(env_path) if env_path else DEFAULT_MODE_STATE_PATH


def normalize_mode(mode: Any) -> str:
    val = str(mode or "").strip().lower()
    return MODE_MAXIMUM if val == MODE_MAXIMUM else MODE_NORMAL


def is_authorized_mode_actor(user_id: Any, cfg: Optional[DiscordBotConfig] = None) -> bool:
    """Only Nikolas / authorized creator IDs may toggle Discord routing mode."""
    raw = str(user_id or "").strip()
    if not raw:
        return False
    clean = raw.strip("<>@!")
    if clean == CREATOR_USER_ID:
        return True
    if cfg is not None:
        vip = str(getattr(cfg, "vip_user_id", "") or "").strip()
        if vip and clean == vip:
            return True
        fm = (getattr(cfg, "family_by_id", {}) or {}).get(clean)
        if fm is not None and bool(getattr(fm, "is_creator", False)):
            return True
    return False


class DiscordModeStore:
    """Small JSON-backed store: per-channel (`channels`) overrides with a `global` default."""

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = configured_mode_state_path(path)

    def _default_state(self) -> Dict[str, Any]:
        return {
            "version": 1,
            "global": MODE_NORMAL,
            "channels": {},
            "updated_at": None,
            "updated_by": None,
        }

    def load(self) -> Dict[str, Any]:
        state = self._default_state()
        if not self.path.is_file():
            return state
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            return state
        if not isinstance(data, dict):
            return state
        state["version"] = 1
        state["global"] = normalize_mode(data.get("global"))
        raw_channels = data.get("channels")
        if isinstance(raw_channels, dict):
            state["channels"] = {
                str(k): normalize_mode(v)
                for k, v in raw_channels.items()
                if str(k).strip()
            }
        state["updated_at"] = data.get("updated_at")
        state["updated_by"] = data.get("updated_by")
        return state

    def save(self, state: Dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.path)

    def get_global(self) -> str:
        return normalize_mode(self.load().get("global"))

    def get_channel(self, channel_id: Any) -> Optional[str]:
        cid = str(channel_id or "").strip()
        if not cid:
            return None
        channels = self.load().get("channels") or {}
        if cid in channels:
            return normalize_mode(channels[cid])
        return None

    def resolve_mode(self, channel_id: Any = None) -> str:
        ch_mode = self.get_channel(channel_id)
        if ch_mode in VALID_MODES:
            return ch_mode
        return self.get_global()

    def set_mode(
        self,
        mode: str,
        *,
        channel_id: Any = None,
        global_scope: bool = False,
        actor_id: str = "",
    ) -> Dict[str, Any]:
        target = normalize_mode(mode)
        state = self.load()
        scopes: Dict[str, Any] = {}
        if global_scope or not str(channel_id or "").strip():
            state["global"] = target
            scopes["global"] = target
        else:
            cid = str(channel_id).strip()
            state.setdefault("channels", {})[cid] = target
            scopes["channel"] = {"id": cid, "mode": target}
        state["version"] = 1
        state["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        state["updated_by"] = str(actor_id or "")
        self.save(state)
        return {
            "ok": True,
            "mode": target,
            "global_scope": bool(global_scope or not str(channel_id or "").strip()),
            "channel_id": None if global_scope else str(channel_id or ""),
            "global": state["global"],
            "scopes": scopes,
            "state_path": str(self.path),
        }

    def reset_channel(self, channel_id: Any) -> bool:
        cid = str(channel_id or "").strip()
        state = self.load()
        channels = state.get("channels") or {}
        if cid in channels:
            channels.pop(cid, None)
            state["channels"] = channels
            state["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            self.save(state)
            return True
        return False

    def snapshot(self) -> Dict[str, Any]:
        return self.load()
