"""Tests for document_handler — a file sent in a topic reaches Claude as a path."""

import re
from collections.abc import Iterator
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from ccbot import bot
from ccbot.bot import _saved_file_name, document_handler


def _document(name: str | None = "notes.txt", size: int = 1000) -> MagicMock:
    document = MagicMock(file_name=name, file_unique_id="AgAD", file_size=size)
    document.get_file = AsyncMock(
        return_value=SimpleNamespace(download_to_drive=AsyncMock())
    )
    return document


def _update(document: MagicMock, caption: str | None = None) -> MagicMock:
    message = MagicMock(document=document, caption=caption, message_thread_id=42)
    message.chat.type = "private"
    message.chat.send_action = AsyncMock()
    update = MagicMock(message=message)
    update.effective_user.id = 12345  # allowed (conftest)
    return update


@pytest.fixture
def topic(tmp_path) -> Iterator[MagicMock]:
    """Topic 42 is bound to live window @1; yields the session_manager mock."""
    sm = MagicMock()
    sm.get_window_for_thread.return_value = "@1"
    sm.send_to_window = AsyncMock(return_value=(True, ""))
    with (
        patch.object(bot, "session_manager", sm),
        patch.object(bot.tmux_manager, "find_window_by_id", AsyncMock()),
        patch.object(bot, "safe_reply", AsyncMock()) as reply,
        patch.object(bot, "clear_status_msg_info"),
        patch.object(bot, "_FILES_DIR", tmp_path),
    ):
        sm.reply = reply
        yield sm


async def test_a_file_is_saved_and_its_path_sent_with_the_caption(
    topic: MagicMock, tmp_path
):
    document = _document("../../etc/my report (v2).pdf")
    await document_handler(_update(document, caption="look at this"), MagicMock())

    tg_file = document.get_file.return_value
    (saved,) = tg_file.download_to_drive.await_args.args
    assert saved.parent == tmp_path  # never where the sender's name points
    assert re.fullmatch(r"\d+_AgAD_my_report_v2_\.pdf", saved.name)
    topic.send_to_window.assert_awaited_once_with(
        "@1", f"look at this\n\n(file attached: {saved})"
    )
    assert str(saved) in topic.reply.await_args.args[1]  # the user sees where


async def test_a_file_over_the_bot_download_limit_is_refused(topic: MagicMock):
    document = _document(size=25_000_000)
    await document_handler(_update(document), MagicMock())

    document.get_file.assert_not_awaited()
    topic.send_to_window.assert_not_awaited()
    assert "20 MB" in topic.reply.await_args.args[1]


@pytest.mark.parametrize(
    "name, kept",
    [
        pytest.param(None, "file", id="no_name"),
        pytest.param("报告 v2.pdf", "报告_v2.pdf", id="chinese"),
        pytest.param(".bashrc", "bashrc", id="dotfile"),
        pytest.param("a" * 300 + ".tar.gz", "a" * 80 + ".gz", id="long"),
    ],
)
def test_saved_file_names(name: str | None, kept: str):
    assert _saved_file_name(_document(name)).endswith(f"_AgAD_{kept}")
