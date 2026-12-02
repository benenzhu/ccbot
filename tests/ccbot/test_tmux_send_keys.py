"""Tests for TmuxManager.send_keys timeout, retry, and flag-safety behavior."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

from ccbot.tmux_manager import TmuxManager


def _make_proc(returncode: int = 0, *, hang: bool = False) -> MagicMock:
    proc = MagicMock()
    proc.returncode = None if hang else returncode
    proc.kill = MagicMock()
    proc.wait = AsyncMock(return_value=-9)

    async def _communicate() -> tuple[bytes, bytes]:
        if hang:
            await asyncio.sleep(10)
        return b"", b""

    proc.communicate = AsyncMock(side_effect=_communicate)
    return proc


async def test_send_keys_literal_uses_double_dash_and_devnull() -> None:
    tm = TmuxManager(session_name="ccbot")
    calls: list[tuple[tuple[str, ...], dict[str, object]]] = []

    async def fake_exec(*args: str, **kwargs: object) -> MagicMock:
        calls.append((args, kwargs))
        return _make_proc(0)

    with (
        patch(
            "ccbot.tmux_manager.asyncio.create_subprocess_exec", side_effect=fake_exec
        ),
        patch("ccbot.tmux_manager.asyncio.sleep", AsyncMock()),
    ):
        ok = await tm.send_keys("@33", "- leading dash", enter=True, literal=True)

    assert ok is True
    assert [c[0] for c in calls] == [
        ("tmux", "send-keys", "-t", "@33", "-l", "--", "- leading dash"),
        ("tmux", "send-keys", "-t", "@33", "Enter"),
    ]
    assert all(c[1]["stdin"] == asyncio.subprocess.DEVNULL for c in calls)


async def test_send_keys_kills_hung_process_and_retries() -> None:
    tm = TmuxManager(session_name="ccbot")
    hung = _make_proc(hang=True)
    healthy = _make_proc(0)
    procs = iter([hung, healthy])

    async def fake_exec(*args: str, **kwargs: object) -> MagicMock:
        return next(procs)

    with patch(
        "ccbot.tmux_manager.asyncio.create_subprocess_exec", side_effect=fake_exec
    ):
        ok = await tm._run_send_keys(
            "@33", "-l", "--", "hi", timeout=0.05, max_attempts=2
        )

    assert ok is True
    hung.kill.assert_called_once()
    hung.wait.assert_awaited_once()


async def test_send_keys_returns_false_when_all_attempts_timeout() -> None:
    tm = TmuxManager(session_name="ccbot")
    hung1 = _make_proc(hang=True)
    hung2 = _make_proc(hang=True)
    procs = iter([hung1, hung2])

    async def fake_exec(*args: str, **kwargs: object) -> MagicMock:
        return next(procs)

    with patch(
        "ccbot.tmux_manager.asyncio.create_subprocess_exec", side_effect=fake_exec
    ):
        ok = await tm._run_send_keys("@33", "Enter", timeout=0.05, max_attempts=2)

    assert ok is False
    hung1.kill.assert_called_once()
    hung2.kill.assert_called_once()


async def test_send_keys_special_key_omits_literal_flag() -> None:
    tm = TmuxManager(session_name="ccbot")
    captured: list[tuple[str, ...]] = []

    async def fake_exec(*args: str, **kwargs: object) -> MagicMock:
        captured.append(args)
        return _make_proc(0)

    with patch(
        "ccbot.tmux_manager.asyncio.create_subprocess_exec", side_effect=fake_exec
    ):
        ok = await tm.send_keys("@33", "Escape", enter=False, literal=False)

    assert ok is True
    assert captured == [("tmux", "send-keys", "-t", "@33", "Escape")]
