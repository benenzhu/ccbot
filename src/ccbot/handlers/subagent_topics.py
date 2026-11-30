"""Subagent topics — each subagent Claude starts is shown in a topic of its own.

The topics live in the subagent bot's private chat with the user
(TELEGRAM_SUBAGENT_BOT_TOKEN), so they don't crowd the main bot's chat and
have a rate limit of their own. The SessionMonitor reads subagent transcripts
and tags their messages with agent_id; topics_for_message routes them to the
subagent's topic, which it creates on the subagent's first message. The topic
is named sub-<parent window>-<task>, the task being the 3-5 words Claude
described the subagent with. Its messages go through the subagent bot's own
queue (tool calls included), under the pseudo window id "agent:<id>".

The topic is read-only: the subagent bot answers anything sent to it with a
pointer to the parent topic (subagent_topic tells the handler). Its light,
kept with the topic: created 🟢, ✅ for a day once the subagent's reply ended
its work (or its transcript has been quiet for SUBAGENT_STALE_SECONDS: it was
stopped), then none. The bot never deletes these topics. They are persisted
(subagent_topics.json), so after a restart a running subagent keeps its
topic; a topic in another bot's chat (an older one, the main bot's) is
replaced by a new one on the subagent's next message.

Key functions:
  - topics_for_message: where a subagent's message goes (creates the topic)
  - subagent_topic: the subagent shown in a topic, if any
  - update_subagent_lights: called by the status poller
"""

import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from telegram import Bot
from telegram.constants import ForumTopicLimit
from telegram.error import BadRequest, TelegramError

from ..config import config
from ..session import session_manager
from ..session_monitor import NewMessage
from ..utils import atomic_write_json
from .message_queue import AGENT_WINDOW_PREFIX
from .message_sender import is_topic_gone
from .topic_light import DONE_FOR, topic_name, window_has_room

logger = logging.getLogger(__name__)

SUBAGENT_TOPICS_FILE = config.config_dir / "subagent_topics.json"

# A running subagent whose transcript is quiet this long was stopped
SUBAGENT_STALE_SECONDS = 3600.0


@dataclass
class SubagentTopic:
    """A topic showing one subagent, in the subagent bot's chat with the user."""

    user_id: int
    thread_id: int
    agent_id: str
    parent_session_id: str
    parent_name: str  # the parent's window name when the topic was made
    name: str  # the topic name, without its light
    file_path: str  # the subagent's transcript
    running: bool = True
    bot_id: int = 0  # the bot whose chat has the topic (0: the main bot's, older)
    light: str = "working"  # the state its name shows: working / done / idle
    light_since: float = 0.0  # since when (epoch seconds)


def _load() -> dict[str, SubagentTopic]:
    try:
        raw = json.loads(SUBAGENT_TOPICS_FILE.read_text())
    except (OSError, ValueError):
        return {}
    topics: dict[str, SubagentTopic] = {}
    for key, entry in raw.items() if isinstance(raw, dict) else ():
        try:
            topics[key] = SubagentTopic(**entry)
        except TypeError:
            continue
    return topics


# "user_id:agent_id" -> topic; and subagents whose topic couldn't be created
# (not retried until a restart, so a refusal doesn't cost a request each time)
_topics: dict[str, SubagentTopic] = _load()
_failed: set[str] = set()


def _save() -> None:
    atomic_write_json(
        SUBAGENT_TOPICS_FILE, {key: asdict(t) for key, t in _topics.items()}
    )


def subagent_topic_name(parent_name: str, description: str, agent_id: str) -> str:
    """sub-<parent>-<task>, cut to fit a topic name."""
    task = description or agent_id[:8]
    return f"sub-{parent_name}-{task}"[: ForumTopicLimit.MAX_NAME_LENGTH]


def subagent_topic(
    bot: Bot, user_id: int, thread_id: int | None
) -> SubagentTopic | None:
    """The subagent this topic of bot's chat shows, if it is a subagent topic."""
    for topic in _topics.values():
        if (topic.bot_id, topic.user_id, topic.thread_id) == (
            bot.id,
            user_id,
            thread_id,
        ):
            return topic
    return None


async def _create_topic(
    bot: Bot, user_id: int, parent_wid: str, msg: NewMessage
) -> SubagentTopic | None:
    agent_id = msg.agent_id or ""
    parent_name = session_manager.get_display_name(parent_wid)
    name = subagent_topic_name(parent_name, msg.agent_description, agent_id)
    lit = topic_name(name, "working")  # it is working: saves a rename
    try:
        # The subagent bot's private chat with the user: its chat_id is user_id
        created = await bot.create_forum_topic(chat_id=user_id, name=lit)
    except TelegramError as e:
        logger.warning(
            "Could not create a topic for subagent %s (has user %d started the "
            "subagent bot, and is its Threaded Mode on?): %s",
            agent_id,
            user_id,
            e,
        )
        return None
    thread_id = created.message_thread_id
    logger.info(
        "Subagent %s of '%s' shown in new topic %d ('%s')",
        agent_id,
        parent_name,
        thread_id,
        name,
    )
    return SubagentTopic(
        user_id=user_id,
        thread_id=thread_id,
        agent_id=agent_id,
        parent_session_id=msg.session_id,
        parent_name=parent_name,
        name=name,
        file_path=msg.agent_file,
        bot_id=bot.id,
        light="working",
        light_since=time.time(),
    )


async def topics_for_message(bot: Bot, msg: NewMessage) -> list[tuple[int, str, int]]:
    """(user_id, window_id, thread_id) of each topic showing msg's subagent.

    bot is the subagent bot. The topic is created on the subagent's first
    message, for each user whose topic shows the parent session. window_id is
    the pseudo "agent:<id>".
    """
    agent_id = msg.agent_id
    if not agent_id:
        return []
    window_id = f"{AGENT_WINDOW_PREFIX}{agent_id}"
    targets: list[tuple[int, str, int]] = []
    changed = False
    for user_id, parent_wid, _ in await session_manager.find_users_for_session(
        msg.session_id
    ):
        key = f"{user_id}:{agent_id}"
        if key in _failed or any(user_id == t[0] for t in targets):
            continue
        topic = _topics.get(key)
        if topic is None or topic.bot_id != bot.id:
            topic = await _create_topic(bot, user_id, parent_wid, msg)
            if topic is None:
                _failed.add(key)
                continue
            _topics[key] = topic
            changed = True
        if topic.running == msg.agent_finished:
            topic.running = not msg.agent_finished
            changed = True
        if not is_topic_gone(bot, user_id, topic.thread_id):
            targets.append((user_id, window_id, topic.thread_id))
    if changed:
        _save()
    return targets


def _stale(topic: SubagentTopic, now: float) -> bool:
    """The subagent's transcript has been quiet too long (or is gone)."""
    if not topic.file_path:
        return False
    try:
        return now - Path(topic.file_path).stat().st_mtime > SUBAGENT_STALE_SECONDS
    except OSError:
        return True


def _wanted_light(topic: SubagentTopic, now: float) -> str:
    """🟢 while the subagent works, ✅ for DONE_FOR after it finished, then none."""
    if topic.running and not _stale(topic, now):
        return "working"
    if topic.light == "working":
        return "done"
    if topic.light == "done" and now - topic.light_since >= DONE_FOR:
        return "idle"
    return topic.light


async def update_subagent_lights(bot: Bot) -> None:
    """Rename the subagent bot's topics whose light changed."""
    now = time.time()
    for topic in list(_topics.values()):
        if topic.bot_id != bot.id or is_topic_gone(bot, topic.user_id, topic.thread_id):
            continue
        light = _wanted_light(topic, now)
        if light == topic.light or not window_has_room(bot):
            continue
        try:
            await bot.edit_forum_topic(
                chat_id=topic.user_id,
                message_thread_id=topic.thread_id,
                name=topic_name(topic.name, light),
            )
        except BadRequest as e:
            if "not_modified" not in str(e).lower().replace(" ", "_"):
                logger.debug("Light not set (thread=%d): %s", topic.thread_id, e)
                continue
        except TelegramError as e:
            logger.debug("Light not set (thread=%d): %s", topic.thread_id, e)
            continue
        topic.light, topic.light_since = light, now
        _save()
