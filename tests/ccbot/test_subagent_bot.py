"""Tests for starting the subagent bot — ccbot doesn't start without it."""

from unittest.mock import AsyncMock, MagicMock

import pytest
from telegram.error import BadRequest, InvalidToken

from ccbot.bot import SubagentBotError, _start_subagent_bot


def _app(*, topics: bool | None = True) -> MagicMock:
    app = MagicMock()
    app.initialize = AsyncMock()
    app.start = AsyncMock()
    app.updater.start_polling = AsyncMock()
    app.bot.username = "ccbot_sub_bot"
    app.bot.bot.has_topics_enabled = topics
    app.bot.get_chat = AsyncMock()
    return app


async def test_a_ready_subagent_bot_starts_polling():
    app = _app()
    await _start_subagent_bot(app)
    app.bot.get_chat.assert_awaited_once_with(12345)  # ALLOWED_USERS (conftest)
    app.start.assert_awaited_once()
    app.updater.start_polling.assert_awaited_once_with(allowed_updates=["message"])


@pytest.mark.parametrize(
    "app, reason",
    [
        pytest.param(_app(topics=None), "Threaded Mode", id="threaded_mode_off"),
        pytest.param(_app(), "/start", id="user_never_started_it"),
        pytest.param(_app(), "refused", id="bad_token"),
    ],
)
async def test_a_subagent_bot_that_cant_show_topics_stops_startup(
    app: MagicMock, reason: str
):
    if reason == "/start":
        app.bot.get_chat.side_effect = BadRequest("Chat not found")
    if reason == "refused":
        app.initialize.side_effect = InvalidToken()
    with pytest.raises(SubagentBotError, match=reason):
        await _start_subagent_bot(app)
    app.start.assert_not_awaited()
