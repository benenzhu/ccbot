"""Unit tests for request_log — one log line per Bot API request.

Requests go through TelegramRateLimiter, which logs each one when it finishes.
"""

import json
import logging
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from telegram.error import BadRequest, TimedOut
from telegram.request import HTTPXRequest

from ccbot.rate_limit import TelegramRateLimiter
from ccbot.request_log import PollLogRequest, request_purpose


def _limiter() -> TelegramRateLimiter:
    # Not initialized, so the window starts empty: no waiting in these tests
    return TelegramRateLimiter()


async def test_logs_method_topic_message_and_text(caplog: pytest.LogCaptureFixture):
    async def send(*_args, **_kwargs):
        return {"message_id": 123}

    data = {"chat_id": 777, "message_thread_id": 42, "text": 'say "hi"\nthere'}
    with (
        caplog.at_level(logging.INFO, logger="ccbot.request_log"),
        request_purpose("status"),
    ):
        result = await _limiter().process_request(
            send, (), {}, "sendMessage", data, None
        )

    assert result == {"message_id": 123}
    line = caplog.records[-1].getMessage()
    assert line.startswith("api sendMessage purpose=status chat=777 thread=42 msg=123 ")
    assert "len=14" in line
    assert line.endswith("text=" + json.dumps('say "hi"\nthere'))
    assert "\n" not in line


async def test_logs_failed_request_and_reraises(caplog: pytest.LogCaptureFixture):
    async def edit(*_args, **_kwargs):
        raise BadRequest("Message is not modified")

    data = {"chat_id": 777, "message_id": 9, "text": "same"}
    with (
        caplog.at_level(logging.INFO, logger="ccbot.request_log"),
        pytest.raises(BadRequest),
    ):
        await _limiter().process_request(edit, (), {}, "editMessageText", data, None)

    line = caplog.records[-1].getMessage()
    assert line.startswith("api editMessageText purpose=- chat=777 thread=- msg=9 ")
    assert 'error="Message is not modified"' in line


async def test_logs_lag_since_the_source_was_read(caplog: pytest.LogCaptureFixture):
    async def send(*_args, **_kwargs):
        return {"message_id": 1}

    read = time.time() - 12.5
    with (
        caplog.at_level(logging.INFO, logger="ccbot.request_log"),
        request_purpose("text", read_at=read),
    ):
        await _limiter().process_request(
            send, (), {}, "sendMessage", {"chat_id": 1, "text": "x"}, None
        )
        with request_purpose("status"):  # status carries no source time
            await _limiter().process_request(
                send, (), {}, "sendMessage", {"chat_id": 1, "text": "y"}, None
            )

    text_line, status_line = (r.getMessage() for r in caplog.records[-2:])
    lag = float(text_line.split("lag=")[1].split()[0])
    assert 12.5 <= lag < 14
    assert "lag=" not in status_line


async def test_the_subagent_bots_requests_are_marked(caplog: pytest.LogCaptureFixture):
    async def send(*_args, **_kwargs):
        return {"message_id": 5}

    data = {"chat_id": 777, "message_thread_id": 42, "text": "x"}
    with caplog.at_level(logging.INFO, logger="ccbot.request_log"):
        await TelegramRateLimiter(name="subagent").process_request(
            send, (), {}, "sendMessage", data, None
        )

    line = caplog.records[-1].getMessage()
    assert line.startswith("api sendMessage purpose=- bot=subagent chat=777 ")


async def test_each_poll_logs_the_offset_and_the_updates_it_got(
    caplog: pytest.LogCaptureFixture,
):
    payload = b'{"ok":true,"result":[{"update_id":297},{"update_id":298}]}'
    request = PollLogRequest(connection_pool_size=1)
    asked = MagicMock(parameters={"offset": 297, "timeout": 10})
    with (
        patch.object(
            HTTPXRequest, "do_request", AsyncMock(return_value=(200, payload))
        ),
        caplog.at_level(logging.INFO, logger="ccbot.request_log"),
    ):
        assert await request.do_request("url", "POST", asked) == (200, payload)

    line = caplog.records[-1].getMessage()
    assert line.startswith("poll getUpdates offset=297 timeout=10 got=2 ids=297-298 ")


async def test_a_failed_poll_is_logged_and_reraised(caplog: pytest.LogCaptureFixture):
    request = PollLogRequest(connection_pool_size=1)
    with (
        patch.object(HTTPXRequest, "do_request", AsyncMock(side_effect=TimedOut())),
        caplog.at_level(logging.INFO, logger="ccbot.request_log"),
        pytest.raises(TimedOut),
    ):
        await request.do_request("url", "POST", None)

    line = caplog.records[-1].getMessage()
    assert line.startswith("poll getUpdates offset=- timeout=- took=")
    assert 'error="Timed out"' in line
