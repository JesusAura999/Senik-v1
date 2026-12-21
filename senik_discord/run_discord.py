"""Entrypoint for the local-first MultiAgenticSenik Discord bot."""

from __future__ import annotations

import atexit
import inspect as _stdlib_inspect  # noqa: F401 — guard against repo-root inspect.py
import logging
import os
import sys
from pathlib import Path
from typing import Any, Optional

# Ensure MultiAgenticSenik is importable whether invoked as script or module
_THIS_DIR = Path(__file__).resolve().parent
_MULTI_DIR = _THIS_DIR.parent
_ROOT_DIR = _MULTI_DIR.parent
for _p in (str(_MULTI_DIR), str(_ROOT_DIR)):
    if _p not in sys.path:
        sys.path.append(_p)

from senik_discord.bot import SenikDiscordBot
from senik_discord.config import load_config

_LOCK_HANDLE: Any = None
_LOCK_PATH_HELD: Optional[Path] = None
_LOCK_BYTE_OFFSET = 64


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            import ctypes
            import ctypes.wintypes as wintypes

            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            STILL_ACTIVE = 259
            handle = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
            if not handle:
                return False
            try:
                code = wintypes.DWORD()
                ok = ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
                return bool(ok and code.value == STILL_ACTIVE)
            finally:
                ctypes.windll.kernel32.CloseHandle(handle)
        except Exception:
            try:
                os.kill(int(pid), 0)
                return True
            except OSError:
                return False
    try:
        os.kill(int(pid), 0)
        return True
    except PermissionError:
        return True
    except OSError:
        return False


def _read_lock_pid(fh: Any) -> int:
    try:
        fh.seek(0)
        raw = str(fh.read() or "").strip().splitlines()
        if raw:
            return int(raw[0].strip())
    except Exception:
        pass
    return 0


def _try_os_lock(fh: Any) -> bool:
    if os.name == "nt":
        try:
            import msvcrt

            fh.seek(_LOCK_BYTE_OFFSET)
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            return True
        except OSError:
            return False
    try:
        import fcntl

        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


def _try_os_unlock(fh: Any) -> None:
    try:
        if os.name == "nt":
            import msvcrt

            fh.seek(_LOCK_BYTE_OFFSET)
            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    except Exception:
        pass


def _release_single_instance_lock() -> None:
    global _LOCK_HANDLE, _LOCK_PATH_HELD
    fh = _LOCK_HANDLE
    _LOCK_HANDLE = None
    _LOCK_PATH_HELD = None
    if fh is None:
        return
    try:
        _try_os_unlock(fh)
    finally:
        try:
            fh.close()
        except Exception:
            pass


def _acquire_single_instance_lock(lock_path: Path) -> Any:
    global _LOCK_HANDLE, _LOCK_PATH_HELD
    log = logging.getLogger("senik_discord")
    lp = Path(lock_path)
    if _LOCK_HANDLE is not None:
        msg = f"[SenikDiscord] Single-instance lock already held by this process (PID {os.getpid()}). Exiting."
        log.error(msg)
        raise SystemExit(msg)
    lp.parent.mkdir(parents=True, exist_ok=True)
    lp.touch(exist_ok=True)
    fh = open(lp, "r+", encoding="utf-8")
    try:
        fh.seek(0)
        if not _try_os_lock(fh):
            old_pid = _read_lock_pid(fh)
            msg = f"[SenikDiscord] Another instance is already running (PID {old_pid or 'unknown'}). Exiting."
            log.error(msg)
            fh.close()
            raise SystemExit(msg)
        old_pid = _read_lock_pid(fh)
        if old_pid > 0 and old_pid != os.getpid() and _pid_alive(old_pid):
            _try_os_unlock(fh)
            fh.close()
            msg = f"[SenikDiscord] Another instance is already running (PID {old_pid}). Exiting."
            log.error(msg)
            raise SystemExit(msg)
        fh.seek(0)
        fh.truncate()
        fh.write(f"{os.getpid()}\n")
        fh.flush()
        try:
            os.fsync(fh.fileno())
        except Exception:
            pass
    except SystemExit:
        raise
    except Exception:
        try:
            _try_os_unlock(fh)
            fh.close()
        except Exception:
            pass
        raise
    _LOCK_HANDLE = fh
    _LOCK_PATH_HELD = lp
    atexit.register(_release_single_instance_lock)
    return fh


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    cfg = load_config()
    if not cfg.token:
        raise SystemExit("[SenikDiscord] DISCORD_TOKEN missing from env and DiscordSenik/.env")
    _acquire_single_instance_lock(cfg.lock_path)
    bot = SenikDiscordBot(cfg)
    bot.run(cfg.token, log_handler=None)


if __name__ == "__main__":
    main()
