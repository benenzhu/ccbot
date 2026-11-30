"""Tests for log_update_delay — one log line per incoming update."""

import logging
from datetime import UTC, datetime, timedelta
from unittest.mock import MagicMock

import pytest

from ccbot.bot import log_update_delay


def _context(queued: int = 0) -> MagicMock:
    context = MagicMock()
    context.application.update_queue.qsize.return_value = queued
    return context


async def test_a_message_logs_when_it_was_sent_and_how_late_it_is(
    caplog: pytest.LogCaptureFixture,
):
    update = MagicMock(update_id=7, callback_query=None)
    update.message.message_thread_id = 192513
    update.message.date = datetime.now(UTC) - timedelta(seconds=90)
    with caplog.at_level(logging.INFO, logger="ccbot.bot"):
        await log_update_delay(update, _context(queued=2))

    line = caplog.records[-1].getMessage()
    assert line.startswith("Update 7: message, thread=192513, sent=")
    delay = float(line.split("delay=")[1].split("s")[0])
    assert 89 < delay < 95
    assert line.endswith("queued=2")


async def test_a_button_press_logs_without_a_time(caplog: pytest.LogCaptureFixture):
    update = MagicMock(update_id=8, message=None)
    update.callback_query.message.message_thread_id = 42
    with caplog.at_level(logging.INFO, logger="ccbot.bot"):
        await log_update_delay(update, _context())

    assert caplog.records[-1].getMessage() == (
        "Update 8: callback, thread=42, queued=0"
    )
