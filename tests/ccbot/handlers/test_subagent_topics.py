"""Tests for subagent topics — a read-only topic per subagent."""

import os
from collections.abc import Iterator
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from telegram.error import BadRequest

from ccbot.handlers import subagent_topics, topic_light
from ccbot.session_monitor import NewMessage


@pytest.fixture
def topics(tmp_path) -> Iterator[MagicMock]:
    """Fresh topic state on a temp file; yields the session_manager mock."""
    sm = MagicMock()
    sm.find_users_for_session = AsyncMock(return_value=[(5, "@1", 42)])
    sm.get_display_name.return_value = "ccbot"
    with (
        patch.object(subagent_topics, "SUBAGENT_TOPICS_FILE", tmp_path / "sub.json"),
        patch.object(subagent_topics, "_topics", {}),
        patch.object(subagent_topics, "_failed", set()),
        patch.object(subagent_topics, "session_manager", sm),
        patch.object(subagent_topics, "is_topic_gone", return_value=False),
    ):
        yield sm


def _msg(*, finished: bool = False, agent_file: str = "") -> NewMessage:
    return NewMessage(
        session_id="s",
        text="hi",
        is_complete=True,
        agent_id="a1b2c3d4e5",
        agent_description="Watch job 7",
        agent_file=agent_file,
        agent_finished=finished,
    )


def _bot(thread_id: int = 99, bot_id: int = 7) -> AsyncMock:
    bot = AsyncMock()
    bot.id = bot_id
    bot.create_forum_topic.return_value = SimpleNamespace(message_thread_id=thread_id)
    return bot


async def test_first_message_opens_a_lit_topic_in_the_subagent_bots_chat(
    topics: MagicMock,
):
    bot = _bot()
    targets = await subagent_topics.topics_for_message(bot, _msg())

    # The subagent bot's private chat with user 5, whatever chat the parent is in
    bot.create_forum_topic.assert_awaited_once_with(
        chat_id=5, name="🟢 sub-ccbot-Watch job 7"
    )
    assert targets == [(5, "agent:a1b2c3d4e5", 99)]
    saved = subagent_topics._load()["5:a1b2c3d4e5"]
    assert saved.name == "sub-ccbot-Watch job 7"
    assert (saved.bot_id, saved.light) == (7, "working")  # no rename needed

    # Later messages reuse the topic
    assert await subagent_topics.topics_for_message(bot, _msg()) == targets
    bot.create_forum_topic.assert_awaited_once()


async def test_topic_name_without_a_description_uses_the_agent_id():
    assert (
        subagent_topics.subagent_topic_name("p", "", "a1b2c3d4e5") == "sub-p-a1b2c3d4"
    )
    assert len(subagent_topics.subagent_topic_name("p" * 200, "x", "a")) == 128


async def test_the_topic_is_known_as_a_subagent_topic(topics: MagicMock):
    bot = _bot()
    await subagent_topics.topics_for_message(bot, _msg())
    sub = subagent_topics.subagent_topic(bot, 5, 99)
    assert sub is not None and sub.parent_name == "ccbot"
    assert subagent_topics.subagent_topic(bot, 5, 42) is None
    # The same topic id in another bot's chat is another topic
    assert subagent_topics.subagent_topic(_bot(bot_id=8), 5, 99) is None


async def test_a_topic_in_another_bots_chat_is_replaced(topics: MagicMock):
    old_bot, bot = _bot(thread_id=50, bot_id=0), _bot(thread_id=99)
    await subagent_topics.topics_for_message(old_bot, _msg())  # the main bot's

    targets = await subagent_topics.topics_for_message(bot, _msg())

    bot.create_forum_topic.assert_awaited_once()
    assert targets == [(5, "agent:a1b2c3d4e5", 99)]
    assert subagent_topics._load()["5:a1b2c3d4e5"].bot_id == 7


async def test_a_refused_topic_is_not_asked_for_again(topics: MagicMock):
    bot = _bot()
    bot.create_forum_topic.side_effect = BadRequest("Not enough rights")
    assert await subagent_topics.topics_for_message(bot, _msg()) == []
    assert await subagent_topics.topics_for_message(bot, _msg()) == []
    bot.create_forum_topic.assert_awaited_once()


async def test_a_deleted_topic_gets_nothing(topics: MagicMock):
    bot = _bot()
    await subagent_topics.topics_for_message(bot, _msg())
    with patch.object(subagent_topics, "is_topic_gone", return_value=True):
        assert await subagent_topics.topics_for_message(bot, _msg()) == []
    bot.create_forum_topic.assert_awaited_once()  # not made again


async def test_light_turns_done_once_the_subagent_finished(topics: MagicMock, tmp_path):
    transcript = tmp_path / "agent-a1b2c3d4e5.jsonl"
    transcript.write_text("{}\n")
    bot = _bot()
    await subagent_topics.topics_for_message(bot, _msg(agent_file=str(transcript)))

    await subagent_topics.update_subagent_lights(bot)
    bot.edit_forum_topic.assert_not_awaited()  # still working: 🟢 as created

    await subagent_topics.topics_for_message(bot, _msg(finished=True))
    assert subagent_topics._topics["5:a1b2c3d4e5"].running is False
    await subagent_topics.update_subagent_lights(bot)
    bot.edit_forum_topic.assert_awaited_once_with(
        chat_id=5, message_thread_id=99, name="✅ sub-ccbot-Watch job 7"
    )
    assert subagent_topics._load()["5:a1b2c3d4e5"].light == "done"

    # A day later the light goes out
    topic = subagent_topics._topics["5:a1b2c3d4e5"]
    topic.light_since -= topic_light.DONE_FOR
    await subagent_topics.update_subagent_lights(bot)
    bot.edit_forum_topic.assert_awaited_with(
        chat_id=5, message_thread_id=99, name="sub-ccbot-Watch job 7"
    )
    assert topic.light == "idle"

    # Another bot's poll leaves the topic alone
    await subagent_topics.update_subagent_lights(_bot(bot_id=8))
    assert bot.edit_forum_topic.await_count == 2


async def test_a_quiet_subagent_counts_as_stopped(topics: MagicMock, tmp_path):
    transcript = tmp_path / "agent-a1b2c3d4e5.jsonl"
    transcript.write_text("{}\n")
    await subagent_topics.topics_for_message(_bot(), _msg(agent_file=str(transcript)))
    topic = subagent_topics._topics["5:a1b2c3d4e5"]
    now = os.stat(transcript).st_mtime
    assert not subagent_topics._stale(topic, now + 60)
    assert subagent_topics._stale(
        topic, now + subagent_topics.SUBAGENT_STALE_SECONDS + 1
    )
