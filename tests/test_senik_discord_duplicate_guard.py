#!/usr/bin/env python3
"""Unit tests for senik_discord duplicate-message guard, reply sanitizer, and single-instance lock."""
from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
MULTI = Path(__file__).resolve().parents[1]
for p in (str(MULTI), str(ROOT)):
    if p not in sys.path:
        sys.path.append(p)

from senik_discord.bot import SenikDiscordBot, SEEN_MESSAGE_IDS_MAX, strip_tool_hint_echo
from senik_discord.config import DiscordBotConfig, load_config


class _FakeChannel:
    def __init__(self, cid: int = 9001, name: str = "senik-group-chat") -> None:
        self.id = cid
        self.name = name
        self.replies: List[str] = []
        self.sent: List[str] = []

    def typing(self):
        class _Ctx:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *args: Any) -> bool:
                return False

        return _Ctx()

    def history(self, *args: Any, **kwargs: Any):
        class _Empty:
            def __aiter__(self):
                return self

            async def __anext__(self):
                raise StopAsyncIteration

        return _Empty()

    async def send(self, content: str, **kwargs: Any):
        self.sent.append(content)
        return None


class _FakeAuthor:
    def __init__(self) -> None:
        self.id = 123456789012345678
        self.bot = False
        self.name = "Key"
        self.display_name = "Key"


class _FakeGuild:
    id = 42


class _FakeMessage:
    def __init__(self, mid: int, channel: _FakeChannel, content: str = "Hey dude.") -> None:
        self.id = mid
        self.channel = channel
        self.guild = _FakeGuild()
        self.author = _FakeAuthor()
        self.content = content
        self.mentions = []
        self.reference = None
        self.attachments = []

    async def reply(self, content: str, **kwargs: Any):
        self.channel.replies.append(content)
        return None


def _make_bot() -> SenikDiscordBot:
    cfg = DiscordBotConfig(
        token="test-token",
        client_id="",
        vip_user_id="",
        gateway_url="http://127.0.0.1:18080",
        family_by_id={},
        family_by_alias={},
        debounce_seconds=0.01,
    )
    return SenikDiscordBot(cfg)


def test_duplicate_message_id_ignored_only_one_reply_dispatched() -> None:
    bot = _make_bot()
    channel = _FakeChannel()
    chat_calls: List[str] = []

    async def fake_chat_turn(text: str, **kwargs: Any):
        chat_calls.append(text)
        return "Hey Key! Good to hear from you.", {"route": "local"}

    bot.bridge.chat_turn = fake_chat_turn  # type: ignore[method-assign]
    bot.bridge.run_autonomous_turn = fake_chat_turn  # type: ignore[method-assign]
    msg = _FakeMessage(777000111, channel)

    async def _run() -> None:
        await bot.on_message(msg)
        await bot.on_message(msg)
        await bot.on_message(msg)
        await asyncio.sleep(0.08)

    asyncio.run(_run())
    assert chat_calls == ["Hey dude."]
    assert len(channel.replies) == 1 and "Hey Key!" in channel.replies[0]
    assert list(bot.seen_message_ids.keys()) == [777000111]


def test_seen_message_ids_ring_buffer_is_bounded() -> None:
    bot = _make_bot()
    for idx in range(SEEN_MESSAGE_IDS_MAX + 80):
        msg = _FakeMessage(1_000_000 + idx, _FakeChannel())
        assert bot._is_duplicate_message(msg) is False
    assert len(bot.seen_message_ids) <= SEEN_MESSAGE_IDS_MAX
    assert bot._is_duplicate_message(_FakeMessage(1_000_000 + SEEN_MESSAGE_IDS_MAX + 79, _FakeChannel())) is True


def test_tool_hint_echo_boilerplate_trimmed_from_reply() -> None:
    echo = "Haha nice one, Key — rock crawler builds right there. If you need a quick lookup on another person or a fresh search across recent channel threads, just say the word."
    assert strip_tool_hint_echo(echo) == "Haha nice one, Key — rock crawler builds right there."
    bot = _make_bot()
    channel = _FakeChannel()
    msg = _FakeMessage(888000222, channel, content="Aye senik. I build rock crawler RCs now.")

    async def fake_chat_turn(text: str, **kwargs: Any):
        return echo, {"route": "local"}

    bot.bridge.chat_turn = fake_chat_turn  # type: ignore[method-assign]
    bot.bridge.run_autonomous_turn = fake_chat_turn  # type: ignore[method-assign]

    async def _run() -> None:
        await bot.on_message(msg)
        await asyncio.sleep(0.08)

    asyncio.run(_run())
    assert len(channel.replies) == 1
    assert "If you need a quick lookup on another person" not in channel.replies[0]
    assert "just say the word" not in channel.replies[0].lower()
    assert channel.replies[0].endswith("rock crawler builds right there.")


def test_single_instance_lock_blocks_second_discord_bot_process(tmp_path: Path) -> None:
    cfg = load_config(lock_path=tmp_path / "senik_discord.lock")
    assert cfg.lock_path == tmp_path / "senik_discord.lock"
    lock_file = tmp_path / "senik_discord.lock"
    child_code = (
        "import sys, time; "
        f"sys.path.insert(0, {str(MULTI)!r}); sys.path.insert(0, {str(ROOT)!r}); "
        "from pathlib import Path; "
        "from senik_discord.run_discord import _acquire_single_instance_lock; "
        f"_acquire_single_instance_lock(Path({str(lock_file)!r})); "
        "print('FIRST_LOCKED', flush=True); time.sleep(20)"
    )
    first = subprocess.Popen(
        [sys.executable, "-u", "-c", child_code],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        deadline = time.time() + 10.0
        while time.time() < deadline:
            if first.poll() is not None:
                out = first.stdout.read() if first.stdout else ""
                raise AssertionError(f"first lock child exited early rc={first.returncode}: {out}")
            if lock_file.is_file():
                try:
                    if lock_file.read_text(encoding="utf-8", errors="ignore").strip():
                        break
                except PermissionError:
                    break
            time.sleep(0.05)
        else:
            raise AssertionError("first lock child did not acquire lock in time")
        second_code = (
            "import sys; "
            f"sys.path.insert(0, {str(MULTI)!r}); sys.path.insert(0, {str(ROOT)!r}); "
            "from pathlib import Path; "
            "from senik_discord.run_discord import _acquire_single_instance_lock; "
            f"_acquire_single_instance_lock(Path({str(lock_file)!r})); "
            "print('SECOND_ACQUIRED')"
        )
        second = subprocess.run(
            [sys.executable, "-u", "-c", second_code],
            capture_output=True, text=True, timeout=15,
        )
        combined = (second.stdout or "") + "\n" + (second.stderr or "")
        assert second.returncode != 0
        assert "Another instance is already running" in combined
        assert "SECOND_ACQUIRED" not in combined
    finally:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(first.pid), "/T", "/F"], capture_output=True, text=True)
        else:
            first.kill()
        try:
            first.wait(timeout=5)
        except Exception:
            pass
