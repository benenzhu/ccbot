"""Telegram bot handlers — the main UI layer of CCBot.

Registers all command/callback/message handlers and manages the bot lifecycle.
Each Telegram topic maps 1:1 to a tmux window (Claude session).

Core responsibilities:
  - Command handlers: /start, /history, /screenshot, /esc, /kill, /unbind,
    plus forwarding unknown /commands to Claude Code via tmux.
  - Callback query handler: directory browser, history pagination,
    interactive UI navigation, screenshot refresh and window size.
  - Topic-based routing: each named topic binds to one tmux window.
    Unbound topics trigger the directory browser to create a new session.
  - Photo and file handling: photos and files (documents) sent by the user
    are downloaded and forwarded to Claude Code as file paths
    (photo_handler, document_handler).
  - Voice handling: voice messages are transcribed via OpenAI API and
    forwarded as text (voice_handler).
  - Automatic cleanup: closing a topic kills the associated window
    (topic_closed_handler). Unsupported content (stickers, etc.)
    is rejected with a warning (unsupported_content_handler).
  - Subagent topics: a subagent's messages go to a topic of its own, in the
    subagent bot's chat (handlers/subagent_topics.py). That bot runs as a
    second Application, started and stopped with the main one; it only
    answers messages with a pointer back (subagent_bot_message_handler).
  - Update log: each incoming update's Telegram time, how late it arrived
    and how many wait behind it (log_update_delay, before every handler).
  - Bot lifecycle management: post_init, post_shutdown, create_bot.

Handler modules (in handlers/):
  - callback_data: Callback data constants
  - message_queue: Per-user message queue management
  - message_sender: Safe message sending helpers
  - history: Message history pagination
  - directory_browser: Directory browser UI
  - interactive_ui: Interactive UI handling
  - status_polling: Terminal status polling
  - response_builder: Response message building
  - subagent_topics: A read-only topic per subagent

Key functions: create_bot(), handle_new_message(), handle_session_renamed().
"""

import asyncio
import io
import logging
import os
import re
import time
from pathlib import Path
from uuid import uuid4

from telegram import (
    Bot,
    BotCommand,
    CallbackQuery,
    Document,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    InputMediaDocument,
    Message,
    Update,
)
from telegram.constants import ChatAction, FileSizeLimit, ForumTopicLimit
from telegram.error import BadRequest, TelegramError
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    TypeHandler,
    filters,
)

from .config import config
from .handlers.callback_data import (
    CB_ASK_DOWN,
    CB_ASK_ENTER,
    CB_ASK_ESC,
    CB_ASK_LEFT,
    CB_ASK_REFRESH,
    CB_ASK_RIGHT,
    CB_ASK_SPACE,
    CB_ASK_TAB,
    CB_ASK_UP,
    CB_DIR_CANCEL,
    CB_DIR_CONFIRM,
    CB_DIR_CONFIRM_AGY,
    CB_DIR_PAGE,
    CB_DIR_SELECT,
    CB_DIR_UP,
    CB_HISTORY_NEXT,
    CB_HISTORY_PREV,
    CB_KEYS_PREFIX,
    CB_SCREENSHOT_REFRESH,
    CB_SCREENSHOT_RESIZE,
    CB_SESSION_CANCEL,
    CB_SESSION_FORK,
    CB_SESSION_NEW,
    CB_SESSION_REPLAY,
    CB_SESSION_SELECT,
    CB_WIN_BIND,
    CB_WIN_CANCEL,
    CB_WIN_NEW,
)
from .handlers.cleanup import clear_topic_state
from .handlers.directory_browser import (
    BROWSE_DIRS_KEY,
    BROWSE_PAGE_KEY,
    BROWSE_PATH_KEY,
    SESSION_CHOICE_KEY,
    SESSIONS_KEY,
    STATE_BROWSING_DIRECTORY,
    STATE_KEY,
    STATE_SELECTING_REPLAY,
    STATE_SELECTING_SESSION,
    STATE_SELECTING_WINDOW,
    UNBOUND_WINDOWS_KEY,
    build_directory_browser,
    build_session_picker,
    build_session_replay_prompt,
    build_window_picker,
    clear_browse_state,
    clear_session_picker_state,
    clear_window_picker_state,
)
from .handlers.history import send_history
from .handlers.interactive_ui import (
    INTERACTIVE_TOOL_NAMES,
    clear_interactive_mode,
    clear_interactive_msg,
    get_interactive_msg_id,
    get_interactive_window,
    handle_interactive_ui,
    set_interactive_mode,
)
from .handlers.message_queue import (
    clear_status_msg_info,
    enqueue_content_message,
    enqueue_status_update,
    enqueue_table_message,
    enqueue_voice_message,
    get_message_queue,
    shutdown_workers,
)
from .handlers.message_sender import (
    NO_LINK_PREVIEW,
    safe_edit,
    safe_reply,
    safe_send,
    send_with_fallback,
)
from .handlers.response_builder import build_response_parts
from .handlers.side_question import run_side_question
from .handlers.status_polling import status_poll_loop
from .handlers.subagent_topics import subagent_topic, topics_for_message
from .handlers.topic_light import (
    forget_topic_light,
    note_topic_name,
    shown_state,
    strip_light,
    topic_name,
)
from .markdown_v2 import (
    ParsedTable,
    convert_markdown,
    extract_markdown_tables,
    split_text_by_tables,
)
from .monitor_state import TrackedSession
from .rate_limit import TelegramRateLimiter
from .request_log import PollLogRequest
from .screenshot import text_to_image
from .session import DeadBinding, session_manager
from .session_monitor import NewMessage, SessionMonitor
from .terminal_parser import extract_bash_output, is_input_ready, is_interactive_ui
from .tmux_manager import tmux_manager
from .transcribe import close_client as close_transcribe_client
from .transcribe import transcribe_voice
from .tts import close_client as close_tts_client
from .utils import ccbot_dir

logger = logging.getLogger(__name__)

# Session monitor instance
session_monitor: SessionMonitor | None = None

# Status polling task
_status_poll_task: asyncio.Task | None = None

# Resumes topics whose windows died with the tmux server (startup only)
_revive_task: asyncio.Task | None = None

# The subagent bot (TELEGRAM_SUBAGENT_BOT_TOKEN): a second Application, whose
# private chat with the user shows the subagent topics. Built by create_bot,
# started and stopped by the main Application's post_init / post_shutdown.
_subagent_app: Application | None = None


class SubagentBotError(RuntimeError):
    """The subagent bot can't be used; ccbot doesn't start without it."""


# Claude Code commands shown in bot menu (forwarded via tmux)
CC_COMMANDS: dict[str, str] = {
    "clear": "↗ Clear conversation history",
    "compact": "↗ Compact conversation context",
    "cost": "↗ Show token/cost usage",
    "help": "↗ Show Claude Code help",
    "memory": "↗ Edit CLAUDE.md",
    "model": "↗ Switch AI model",
    "rename": "↗ Rename session (topic and tmux window follow)",
}


def is_user_allowed(user_id: int | None) -> bool:
    return user_id is not None and config.is_user_allowed(user_id)


def _get_thread_id(update: Update) -> int | None:
    """Extract thread_id from an update, returning None if not in a named topic."""
    msg = update.message or (
        update.callback_query.message if update.callback_query else None
    )
    if msg is None:
        return None
    tid = getattr(msg, "message_thread_id", None)
    if tid is None or tid == 1:
        return None
    return tid


# --- Command handlers ---


# Anything sent to the subagent bot: it only shows what the subagents do
SUBAGENT_BOT_REPLY = (
    "🤖 This bot only shows subagents; it can't take messages. "
    "Write in {where} with @{main_bot} instead."
)


async def subagent_bot_message_handler(
    update: Update, context: ContextTypes.DEFAULT_TYPE
) -> None:
    """The subagent bot's only handler: point the user back to the main bot."""
    user = update.effective_user
    message = update.message
    if not user or not message or not is_user_allowed(user.id):
        return
    sub = subagent_topic(context.bot, user.id, message.message_thread_id)
    where = f"“{sub.parent_name}”" if sub else "the session's topic"
    main_bot: Bot = context.bot_data["main_bot"]
    await safe_reply(
        message, SUBAGENT_BOT_REPLY.format(where=where, main_bot=main_bot.username)
    )


async def log_update_delay(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Log each incoming update: when Telegram got it, and how late it is.

    Runs before every other handler (group -1). A message that reaches ccbot
    late with an early date was delivered late (Telegram, or polling); one
    whose date is late too was sent late by the client. "queued" counts the
    updates still waiting behind it: a handler holding them up.
    """
    query = update.callback_query
    source = update.message or (query.message if query else None)
    kind = "message" if update.message else "callback" if query else "other"
    thread = getattr(source, "message_thread_id", None)
    queued = context.application.update_queue.qsize()
    if update.message is None:
        # A button press carries no time of its own
        logger.info(
            "Update %d: %s, thread=%s, queued=%d",
            update.update_id,
            kind,
            thread,
            queued,
        )
        return
    sent = update.message.date
    logger.info(
        "Update %d: %s, thread=%s, sent=%s, delay=%.1fs, queued=%d",
        update.update_id,
        kind,
        thread,
        sent.strftime("%H:%M:%S"),
        time.time() - sent.timestamp(),
        queued,
    )


async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user = update.effective_user
    if not user or not is_user_allowed(user.id):
        if update.message:
            await safe_reply(update.message, "You are not authorized to use this bot.")
        return

    clear_browse_state(context.user_data)

    if update.message:
        await safe_reply(
            update.message,
            "🤖 *Claude Code Monitor*\n\n"
            "Each topic is a session. Create a new topic to start.",
        )


async def history_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Show message history for the active session or bound thread."""
    user = update.effective_user
    if not user or not is_user_allowed(user.id):
        return
    if not update.message:
        return

    thread_id = _get_thread_id(update)
    wid = session_manager.resolve_window_for_thread(user.id, thread_id)
    if not wid:
        await safe_reply(update.message, "❌ No session bound to this topic.")
        return

    await send_history(update.message, wid)


async def screenshot_command(
    update: Update, context: ContextTypes.DEFAULT_TYPE
) -> None:
    """Capture the current tmux pane and send it as an image."""
    user = update.effective_user
    if not user or not is_user_allowed(user.id):
        return
    if not update.message:
        return

    thread_id = _get_thread_id(update)
    wid = session_manager.resolve_window_for_thread(user.id, thread_id)
    if not wid:
        await safe_reply(update.message, "❌ No session bound to this topic.")
        return

    w = await tmux_manager.find_window_by_id(wid)
    if not w:
        display = session_manager.get_display_name(wid)
        await safe_reply(update.message, f"❌ Window '{display}' no longer exists.")
        return

    text = await tmux_manager.capture_pane(w.window_id, with_ansi=True)
    if not text:
        await safe_reply(update.message, "❌ Failed to capture pane content.")
        return

    png_bytes = await text_to_image(text, with_ansi=True)
    keyboard = _build_screenshot_keyboard(wid)
    await update.message.reply_document(
        document=io.BytesIO(png_bytes),
        filename="screenshot.png",
        reply_markup=keyboard,
    )


async def unbind_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Unbind this topic from its Claude session without killing the window."""
    user = update.effective_user
    if not user or not is_user_allowed(user.id):
        return
    if not update.message:
        return

    thread_id = _get_thread_id(update)
    if thread_id is None:
        await safe_reply(update.message, "❌ This command only works in a topic.")
        return

    wid = session_manager.get_window_for_thread(user.id, thread_id)
    if not wid:
        await safe_reply(update.message, "❌ No session bound to this topic.")
        return

    display = session_manager.get_display_name(wid)
    session_manager.unbind_thread(user.id, thread_id)
    await clear_topic_state(user.id, thread_id, context.bot, context.user_data)

    await safe_reply(
        update.message,
        f"✅ Topic unbound from window '{display}'.\n"
        "The Claude session is still running in tmux.\n"
        "Send a message to bind to a new session.",
    )


async def esc_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Send Escape key to interrupt Claude."""
    user = update.effective_user
    if not user or not is_user_allowed(user.id):
        return
    if not update.message:
        return

    thread_id = _get_thread_id(update)
    wid = session_manager.resolve_window_for_thread(user.id, thread_id)
    if not wid:
        await safe_reply(update.message, "❌ No session bound to this topic.")
        return

    w = await tmux_manager.find_window_by_id(wid)
    if not w:
        display = session_manager.get_display_name(wid)
        await safe_reply(update.message, f"❌ Window '{display}' no longer exists.")
        return

    # Send Escape control character (no enter)
    await tmux_manager.send_keys(w.window_id, "\x1b", enter=False)
    await safe_reply(update.message, "⎋ Sent Escape")


# Side questions (/btw) running in the background so the update dispatcher
# stays free for /screenshot and other topics while polling for an answer
_btw_tasks: set[asyncio.Task[None]] = set()


async def _finish_btw(
    message: Message,
    wid: str,
    display: str,
    question: str,
    provider: str,
) -> None:
    """Run a /btw side question in the background and reply with its answer."""
    try:
        ok, answer = await run_side_question(wid, question, provider=provider)
        if not ok:
            await safe_reply(message, f"❌ [{display}] btw failed: {answer}")
            return
        for part in build_response_parts(answer, True, "text", "assistant"):
            await safe_reply(message, part)
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.exception("Side question task failed for window %s", display)


async def btw_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Ask a /btw side question and relay the answer from the TUI panel."""
    user = update.effective_user
    if not user or not is_user_allowed(user.id):
        return
    if not update.message:
        return

    text = update.message.text or ""
    pieces = text.split(maxsplit=1)
    question = pieces[1].strip() if len(pieces) > 1 else ""
    if not question:
        await safe_reply(update.message, "Usage: /btw <your question>")
        return

    thread_id = _get_thread_id(update)
    wid = session_manager.resolve_window_for_thread(user.id, thread_id)
    if not wid:
        await safe_reply(update.message, "❌ No session bound to this topic.")
        return

    w = await tmux_manager.find_window_by_id(wid)
    if not w:
        display = session_manager.get_display_name(wid)
        await safe_reply(update.message, f"❌ Window '{display}' no longer exists.")
        return

    provider = session_manager.get_window_provider(wid)
    display = session_manager.get_display_name(wid)
    logger.info(
        "Side question for window %s (provider=%s, user=%d)", display, provider, user.id
    )
    await update.message.chat.send_action(ChatAction.TYPING)
    # In the background: updates are handled one at a time, and /btw can poll
    # for up to btw_timeout seconds while the user runs /screenshot or talks to
    # other topics.
    task = asyncio.create_task(
        _finish_btw(update.message, wid, display, question, provider)
    )
    _btw_tasks.add(task)
    task.add_done_callback(_btw_tasks.discard)


async def usage_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Fetch Claude Code usage stats from TUI and send to Telegram."""
    user = update.effective_user
    if not user or not is_user_allowed(user.id):
        return
    if not update.message:
        return

    thread_id = _get_thread_id(update)
    wid = session_manager.resolve_window_for_thread(user.id, thread_id)
    if not wid:
        await safe_reply(update.message, "No session bound to this topic.")
        return

    w = await tmux_manager.find_window_by_id(wid)
    if not w:
        await safe_reply(update.message, f"Window '{wid}' no longer exists.")
        return

    # Send /usage command to Claude Code TUI
    await tmux_manager.send_keys(w.window_id, "/usage")
    # Wait for the modal to render
    await asyncio.sleep(2.0)
    # Capture the pane content
    pane_text = await tmux_manager.capture_pane(w.window_id)
    # Dismiss the modal
    await tmux_manager.send_keys(w.window_id, "Escape", enter=False, literal=False)

    if not pane_text:
        await safe_reply(update.message, "Failed to capture usage info.")
        return

    # Try to parse structured usage info
    from .terminal_parser import parse_usage_output

    usage = parse_usage_output(pane_text)
    if usage and usage.parsed_lines:
        text = "\n".join(usage.parsed_lines)
        await safe_reply(update.message, f"```\n{text}\n```")
    else:
        # Fallback: send raw pane capture trimmed
        trimmed = pane_text.strip()
        if len(trimmed) > 3000:
            trimmed = trimmed[:3000] + "\n... (truncated)"
        await safe_reply(update.message, f"```\n{trimmed}\n```")


# --- Screenshot keyboard with quick control keys ---

# key_id → (tmux_key, enter, literal)
_KEYS_SEND_MAP: dict[str, tuple[str, bool, bool]] = {
    "up": ("Up", False, False),
    "dn": ("Down", False, False),
    "lt": ("Left", False, False),
    "rt": ("Right", False, False),
    "esc": ("Escape", False, False),
    "ent": ("Enter", False, False),
    "spc": ("Space", False, False),
    "bg": ("C-b", False, False),
    "cc": ("C-c", False, False),
}

# key_id → how often the key is sent. Claude Code in tmux backgrounds a running
# tool call on Ctrl+B pressed twice (its hint: "ctrl+b ctrl+b (twice)").
_KEY_REPEATS: dict[str, int] = {"bg": 2}

# key_id → display label (shown in callback answer toast)
_KEY_LABELS: dict[str, str] = {
    "up": "↑",
    "dn": "↓",
    "lt": "←",
    "rt": "→",
    "esc": "⎋ Esc",
    "ent": "⏎ Enter",
    "spc": "␣ Space",
    "bg": "^B ^B: to background",
    "cc": "^C",
}


# ➖ / ➕ on the screenshot scale the tmux window by this factor, within limits
WINDOW_SCALE = 1.2
WINDOW_MIN_SIZE = (40, 10)
WINDOW_MAX_SIZE = (400, 120)


def _scaled_size(size: tuple[int, int], grow: bool) -> tuple[int, int]:
    """A window size one step larger or smaller, kept within the limits."""
    factor = WINDOW_SCALE if grow else 1 / WINDOW_SCALE
    width, height = (
        min(max(round(n * factor), low), high)
        for n, low, high in zip(size, WINDOW_MIN_SIZE, WINDOW_MAX_SIZE)
    )
    return width, height


def _build_screenshot_keyboard(window_id: str) -> InlineKeyboardMarkup:
    """Build inline keyboard for screenshot: control keys, size, refresh."""

    def btn(label: str, key_id: str) -> InlineKeyboardButton:
        return InlineKeyboardButton(
            label,
            callback_data=f"{CB_KEYS_PREFIX}{key_id}:{window_id}"[:64],
        )

    def resize_btn(label: str, direction: str) -> InlineKeyboardButton:
        return InlineKeyboardButton(
            label,
            callback_data=f"{CB_SCREENSHOT_RESIZE}{direction}:{window_id}"[:64],
        )

    return InlineKeyboardMarkup(
        [
            [btn("␣ Space", "spc"), btn("↑", "up"), btn("^B ^B", "bg")],
            [btn("←", "lt"), btn("↓", "dn"), btn("→", "rt")],
            [btn("⎋ Esc", "esc"), btn("^C", "cc"), btn("⏎ Enter", "ent")],
            [
                resize_btn("➖ Smaller", "-"),
                InlineKeyboardButton(
                    "🔄 Refresh",
                    callback_data=f"{CB_SCREENSHOT_REFRESH}{window_id}"[:64],
                ),
                resize_btn("➕ Larger", "+"),
            ],
        ]
    )


async def _redraw_screenshot(query: CallbackQuery, window_id: str) -> None:
    """Capture the window again into the screenshot message, once it redrew."""
    await asyncio.sleep(0.5)
    text = await tmux_manager.capture_pane(window_id, with_ansi=True)
    if not text:
        return
    png_bytes = await text_to_image(text, with_ansi=True)
    try:
        await query.edit_message_media(
            media=InputMediaDocument(
                media=io.BytesIO(png_bytes),
                filename="screenshot.png",
            ),
            reply_markup=_build_screenshot_keyboard(window_id),
        )
    except Exception:
        pass  # Screenshot unchanged or message too old


async def topic_closed_handler(
    update: Update, context: ContextTypes.DEFAULT_TYPE
) -> None:
    """Handle topic closure — kill the associated tmux window and clean up state."""
    user = update.effective_user
    if not user or not is_user_allowed(user.id):
        return

    thread_id = _get_thread_id(update)
    if thread_id is None:
        return

    wid = session_manager.get_window_for_thread(user.id, thread_id)
    if wid:
        display = session_manager.get_display_name(wid)
        w = await tmux_manager.find_window_by_id(wid)
        if w:
            await tmux_manager.kill_window(w.window_id)
            logger.info(
                "Topic closed: killed window %s (user=%d, thread=%d)",
                display,
                user.id,
                thread_id,
            )
        else:
            logger.info(
                "Topic closed: window %s already gone (user=%d, thread=%d)",
                display,
                user.id,
                thread_id,
            )
        session_manager.unbind_thread(user.id, thread_id)
        # Clean up all memory state for this topic
        await clear_topic_state(user.id, thread_id, context.bot, context.user_data)
    else:
        logger.debug(
            "Topic closed: no binding (user=%d, thread=%d)", user.id, thread_id
        )


async def topic_edited_handler(
    update: Update, context: ContextTypes.DEFAULT_TYPE
) -> None:
    """Handle topic rename — sync new name to tmux window and internal state."""
    user = update.effective_user
    if not user or not is_user_allowed(user.id):
        return

    msg = update.message
    if not msg or not msg.forum_topic_edited:
        return

    new_name = msg.forum_topic_edited.name
    if new_name is None:
        # Icon-only change, no rename needed
        return

    thread_id = _get_thread_id(update)
    if thread_id is None:
        return

    # The status light is the bot's, not part of the window name
    clean_name = strip_light(new_name)
    if clean_name == new_name:
        forget_topic_light(user.id, thread_id)
    new_name = clean_name

    wid = session_manager.get_window_for_thread(user.id, thread_id)
    if not wid:
        logger.debug(
            "Topic edited: no binding (user=%d, thread=%d)", user.id, thread_id
        )
        return

    old_name = session_manager.get_display_name(wid)
    await tmux_manager.rename_window(wid, new_name)
    session_manager.update_display_name(wid, new_name)
    logger.info(
        "Topic renamed: '%s' -> '%s' (window=%s, user=%d, thread=%d)",
        old_name,
        new_name,
        wid,
        user.id,
        thread_id,
    )


async def _rename_window_and_topics(wid: str, title: str, bot: Bot) -> None:
    """Rename a tmux window and all Telegram topics bound to it."""
    name = title[: ForumTopicLimit.MAX_NAME_LENGTH]
    if not name:
        return
    old_name = session_manager.get_display_name(wid)
    if old_name != name:
        await tmux_manager.rename_window(wid, name)
        session_manager.update_display_name(wid, name)
        logger.info("Session renamed: '%s' -> '%s' (window=%s)", old_name, name, wid)
    for user_id, thread_id, bound_wid in session_manager.iter_thread_bindings():
        if bound_wid != wid:
            continue
        topic = topic_name(name, shown_state(user_id, thread_id))
        try:
            await bot.edit_forum_topic(
                chat_id=session_manager.resolve_chat_id(user_id, thread_id),
                message_thread_id=thread_id,
                name=topic,
            )
            note_topic_name(user_id, thread_id, topic)
        except Exception as e:
            logger.debug(f"Failed to rename topic {thread_id}: {e}")


async def handle_session_renamed(session_id: str, title: str, bot: Bot) -> None:
    """Carry Claude's session name (/rename) to its tmux windows and topics.

    Claude's name is the one users set (/rename in the topic is forwarded to
    Claude, or typed in the terminal); window and topic names follow it.
    """
    name = title[: ForumTopicLimit.MAX_NAME_LENGTH]
    renamed: set[str] = set()
    for user_id, wid, thread_id in await session_manager.find_users_for_session(
        session_id
    ):
        if wid not in renamed:
            old_name = session_manager.get_display_name(wid)
            if old_name == name:
                continue  # Claude re-writes its title; nothing changed
            await tmux_manager.rename_window(wid, name)
            session_manager.update_display_name(wid, name)
            renamed.add(wid)
            logger.info(
                "Session renamed: '%s' -> '%s' (window=%s)", old_name, name, wid
            )
        topic = topic_name(name, shown_state(user_id, thread_id))
        try:
            await bot.edit_forum_topic(
                chat_id=session_manager.resolve_chat_id(user_id, thread_id),
                message_thread_id=thread_id,
                name=topic,
            )
            note_topic_name(user_id, thread_id, topic)
        except Exception as e:
            logger.debug(f"Failed to rename topic {thread_id}: {e}")


# /fork: the task is prefixed so the fork leaves the original work alone
FORK_TASK_PROMPT = (
    "你是从原会话 fork 出来的新窗口。原来的任务由原窗口继续，你不要接着做。"
    "现在请处理下面这件事：\n\n{task}"
)
# Pause between /rename and the task typed after it, so /rename has run
FORK_RENAME_SETTLE_SECONDS = 1.0
# How long a fork's Claude may take to show its input box: resuming a long
# session took 31s
CLAUDE_READY_TIMEOUT = 120.0
# Forks still waiting for their Claude to name them and hand over the task
_fork_tasks: set[asyncio.Task[None]] = set()


async def _wait_for_input(
    window_id: str, timeout: float = CLAUDE_READY_TIMEOUT
) -> bool:
    """Wait until Claude Code in the window shows its input box."""
    deadline = time.monotonic() + timeout
    while True:
        pane = await tmux_manager.capture_pane(window_id)
        if pane and is_input_ready(pane):
            return True
        if time.monotonic() >= deadline:
            return False
        await asyncio.sleep(1.0)


async def _finish_fork(
    bot: Bot,
    chat_id: int,
    thread_id: int,
    window_id: str,
    session_id: str | None,
    name: str,
    task: str,
) -> None:
    """Name the fork and hand it its task, once its Claude takes keys."""
    await _await_session_start(window_id, session_id, resumed=True)
    if not await _wait_for_input(window_id):
        logger.warning(
            "Fork %s: no input box after %.0fs", window_id, CLAUDE_READY_TIMEOUT
        )
        unsent = f"/rename {name}" + (" and the task" if task else "")
        await safe_send(
            bot,
            chat_id,
            f"❌ Claude did not get ready within {CLAUDE_READY_TIMEOUT:.0f}s: "
            f"{unsent} not sent. Send it here once Claude is up.",
            message_thread_id=thread_id,
        )
        return
    # Claude's name is the one window and topic follow (handle_session_renamed)
    await session_manager.send_to_window(window_id, f"/rename {name}")
    if task:
        await asyncio.sleep(FORK_RENAME_SETTLE_SECONDS)
        await session_manager.send_to_window(
            window_id, FORK_TASK_PROMPT.format(task=task)
        )


def _parse_fork_command(text: str) -> tuple[str, str]:
    """'/fork <name>' + task on the following lines → (name, task)."""
    first, _, rest = text.partition("\n")
    parts = first.split(maxsplit=1)  # ["/fork" or "/fork@bot", name]
    name = " ".join(parts[1].split()) if len(parts) > 1 else ""
    return name, rest.strip()


async def fork_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Fork this topic's session into a new topic: /fork <name>, task below.

    The fork runs in its own tmux window (claude --resume --fork-session: the
    whole conversation so far, as a new session) bound to a new topic. Topic,
    window and Claude session are all named <name>. A task on the following
    lines is sent prefixed with FORK_TASK_PROMPT; the original window carries
    on with its own work. /rename and the task wait for Claude's input box
    (_finish_fork, in the background).
    """
    user = update.effective_user
    if not user or not is_user_allowed(user.id) or not update.message:
        return

    thread_id = _get_thread_id(update)
    # Capture group chat_id for supergroup forum topic routing (see session.py)
    chat = update.effective_chat
    in_group = bool(chat and chat.type in ("group", "supergroup"))
    if chat and in_group:
        session_manager.set_group_chat_id(user.id, thread_id, chat.id)

    name, task = _parse_fork_command(update.message.text or "")
    if not name:
        await safe_reply(
            update.message, "Usage: /fork <name>\n<task for the fork (optional)>"
        )
        return
    name = name[: ForumTopicLimit.MAX_NAME_LENGTH]

    wid = session_manager.resolve_window_for_thread(user.id, thread_id)
    state = session_manager.get_window_state(wid) if wid else None
    if state and state.provider == "agy":
        await safe_reply(update.message, "❌ /fork is not supported for agy sessions.")
        return
    session_file = session_manager.session_file_for_window(wid) if wid else None
    if not wid or not state or not state.session_id or not session_file:
        await safe_reply(update.message, "❌ No Claude session in this topic to fork.")
        return

    chat_id = session_manager.resolve_chat_id(user.id, thread_id)
    try:
        topic = await context.bot.create_forum_topic(chat_id=chat_id, name=name)
    except Exception as e:
        await safe_reply(update.message, f"❌ Could not create a topic: {e}")
        return
    new_thread = topic.message_thread_id
    if chat and in_group:
        session_manager.set_group_chat_id(user.id, new_thread, chat.id)

    try:
        ok, message, _, new_wid, fork_sid = await _launch_session_window(
            state.cwd,
            resume_session_id=state.session_id,
            resume_file_path=str(session_file),
            fork_session=True,
        )
    except _SourceUnreadableError:
        ok, message, new_wid, fork_sid = False, "source session unreadable", "", None
    if not ok:
        try:  # don't leave an empty topic behind
            await context.bot.delete_forum_topic(
                chat_id=chat_id, message_thread_id=new_thread
            )
        except Exception as e:
            logger.debug(f"Failed to delete topic {new_thread}: {e}")
        await safe_reply(update.message, f"❌ Fork failed: {message}")
        return

    source = session_manager.get_display_name(wid)
    session_manager.bind_thread(user.id, new_thread, new_wid, window_name=name)
    await tmux_manager.rename_window(new_wid, name)
    logger.info(
        "Forked '%s' (%s) into '%s' (window=%s, session=%s, user=%d, thread=%d)",
        source,
        state.session_id,
        name,
        new_wid,
        fork_sid,
        user.id,
        new_thread,
    )
    await safe_reply(update.message, f"⑂ Forked into new topic “{name}”.")
    await safe_send(
        context.bot,
        chat_id,
        f"⑂ Forked from “{source}”." + (f"\n\nTask: {task}" if task else ""),
        message_thread_id=new_thread,
    )

    # In the background: updates are handled one at a time, and Claude can
    # take a minute to start
    fork_task = asyncio.create_task(
        _finish_fork(context.bot, chat_id, new_thread, new_wid, fork_sid, name, task)
    )
    _fork_tasks.add(fork_task)
    fork_task.add_done_callback(_fork_tasks.discard)


async def forward_command_handler(
    update: Update, context: ContextTypes.DEFAULT_TYPE
) -> None:
    """Forward any non-bot command as a slash command to the active Claude Code session."""
    user = update.effective_user
    if not user or not is_user_allowed(user.id):
        return
    if not update.message:
        return

    thread_id = _get_thread_id(update)

    # Capture group chat_id for supergroup forum topic routing.
    # Required: Telegram Bot API needs group chat_id (not user_id) to send
    # messages with message_thread_id. Do NOT remove — see session.py docs.
    chat = update.effective_chat
    if chat and chat.type in ("group", "supergroup"):
        session_manager.set_group_chat_id(user.id, thread_id, chat.id)

    cmd_text = update.message.text or ""
    # The full text is already a slash command like "/clear" or "/compact foo"
    cc_slash = cmd_text.split("@")[0]  # strip bot mention
    wid = session_manager.resolve_window_for_thread(user.id, thread_id)
    if not wid:
        await safe_reply(update.message, "❌ No session bound to this topic.")
        return

    w = await tmux_manager.find_window_by_id(wid)
    if not w:
        display = session_manager.get_display_name(wid)
        await safe_reply(update.message, f"❌ Window '{display}' no longer exists.")
        return

    display = session_manager.get_display_name(wid)
    logger.info(
        "Forwarding command %s to window %s (user=%d)", cc_slash, display, user.id
    )
    await update.message.chat.send_action(ChatAction.TYPING)
    success, message = await session_manager.send_to_window(wid, cc_slash)
    if success:
        await safe_reply(update.message, f"⚡ [{display}] Sent: {cc_slash}")
        # If /clear command was sent, clear the session association
        # so we can detect the new session after first message
        stripped_cmd = cc_slash.strip()
        if stripped_cmd.lower() == "/clear":
            logger.info("Clearing session for window %s after /clear", display)
            session_manager.clear_window_session(wid)

        # agy does not emit a custom-title JSONL entry on /rename, and may not
        # have a session_id yet before the first message: sync window + topic
        # immediately when /rename <name> is forwarded to an agy window.
        rename_parts = stripped_cmd.split(None, 1)
        if (
            len(rename_parts) == 2
            and rename_parts[0].lower() == "/rename"
            and session_manager.get_window_provider(wid) == "agy"
        ):
            new_title = rename_parts[1].strip()
            if new_title:
                await _rename_window_and_topics(wid, new_title, context.bot)

        # Interactive commands (e.g. /model) render a terminal-based UI
        # with no JSONL tool_use entry.  The status poller already detects
        # interactive UIs every 1s (status_polling.py), so no
        # proactive detection needed here — the poller handles it.
    else:
        await safe_reply(update.message, f"❌ {message}")


async def unsupported_content_handler(
    update: Update,
    _context: ContextTypes.DEFAULT_TYPE,
) -> None:
    """Reply to non-text messages (stickers, video, etc.)."""
    if not update.message:
        return
    user = update.effective_user
    if not user or not is_user_allowed(user.id):
        return
    logger.debug("Unsupported content from user %d", user.id)
    await safe_reply(
        update.message,
        "⚠ Only text, photos, files and voice messages are supported. Stickers, video, and other media cannot be forwarded to Claude Code.",
    )


async def _media_window(update: Update, user_id: int) -> tuple[str, int] | None:
    """(window_id, thread_id) a photo, file or voice message goes to.

    None, after telling the user why, when the topic has no live window.
    """
    message = update.message
    assert message is not None
    thread_id = _get_thread_id(update)
    if message.chat.type in ("group", "supergroup") and thread_id is not None:
        session_manager.set_group_chat_id(user_id, thread_id, message.chat.id)

    # Must be in a named topic
    if thread_id is None:
        await safe_reply(
            message,
            "❌ Please use a named topic. Create a new topic to start a session.",
        )
        return None

    wid = session_manager.get_window_for_thread(user_id, thread_id)
    if wid is None:
        await safe_reply(
            message,
            "❌ No session bound to this topic. Send a text message first to create one.",
        )
        return None

    if not await tmux_manager.find_window_by_id(wid):
        display = session_manager.get_display_name(wid)
        session_manager.unbind_thread(user_id, thread_id)
        await safe_reply(
            message,
            f"❌ Window '{display}' no longer exists. Binding removed.\n"
            "Send a message to start a new session.",
        )
        return None
    return wid, thread_id


async def _forward_media(
    message: Message,
    user_id: int,
    target: tuple[str, int],
    text: str,
    confirmation: str,
) -> None:
    """Type what a media message became into its window, then confirm it."""
    wid, thread_id = target
    await message.chat.send_action(ChatAction.TYPING)
    clear_status_msg_info(user_id, thread_id)

    success, error = await session_manager.send_to_window(wid, text)
    if not success:
        await safe_reply(message, f"❌ {error}")
        return
    await safe_reply(message, confirmation)


def _with_caption(caption: str | None, attached: str) -> str:
    """What Claude gets for an attachment: the caption, then where it is."""
    return f"{caption}\n\n{attached}" if caption else attached


# --- Image directory for incoming photos ---
_IMAGES_DIR = ccbot_dir() / "images"
_IMAGES_DIR.mkdir(parents=True, exist_ok=True)

# --- Directory for incoming files (documents), kept like the images ---
_FILES_DIR = ccbot_dir() / "files"
_FILES_DIR.mkdir(parents=True, exist_ok=True)

# Characters kept of a file's own name (stem and extension), so the saved
# name stays well under the filesystem's 255 bytes
_FILE_STEM_CHARS = 80
_FILE_SUFFIX_CHARS = 16


def _saved_file_name(document: Document) -> str:
    """<timestamp>_<file_unique_id>_<name>: unique, and keeps the name.

    The name is the sender's, so only its last component is used, with
    anything but letters, digits, '.', '-' and '_' replaced.
    """
    name = Path(document.file_name or "").name
    name = re.sub(r"[^\w.\-]+", "_", name).strip("._") or "file"
    stem, suffix = os.path.splitext(name)
    name = stem[:_FILE_STEM_CHARS] + suffix[:_FILE_SUFFIX_CHARS]
    return f"{int(time.time())}_{document.file_unique_id}_{name}"


async def photo_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle photos sent by the user: download and forward path to Claude Code."""
    user = update.effective_user
    if not user or not is_user_allowed(user.id):
        if update.message:
            await safe_reply(update.message, "You are not authorized to use this bot.")
        return

    if not update.message or not update.message.photo:
        return

    target = await _media_window(update, user.id)
    if target is None:
        return

    # Download the highest-resolution photo
    photo = update.message.photo[-1]
    tg_file = await photo.get_file()

    # Save to ~/.ccbot/images/<timestamp>_<file_unique_id>.jpg
    filename = f"{int(time.time())}_{photo.file_unique_id}.jpg"
    file_path = _IMAGES_DIR / filename
    await tg_file.download_to_drive(file_path)

    await _forward_media(
        update.message,
        user.id,
        target,
        _with_caption(update.message.caption, f"(image attached: {file_path})"),
        "📷 Image sent to Claude Code.",
    )


async def document_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle files sent by the user: save under ~/.ccbot/files, forward the path.

    Claude Code reads the file itself (its Read tool handles text, PDFs and
    images). A bot can download files up to 20 MB only.
    """
    user = update.effective_user
    if not user or not is_user_allowed(user.id):
        if update.message:
            await safe_reply(update.message, "You are not authorized to use this bot.")
        return

    message = update.message
    if not message or not message.document:
        return
    document = message.document

    target = await _media_window(update, user.id)
    if target is None:
        return

    limit = FileSizeLimit.FILESIZE_DOWNLOAD
    size = document.file_size or 0
    if size > limit:
        await safe_reply(
            message,
            f"❌ The file is {size / 1e6:.1f} MB; a bot can only download "
            f"files up to {limit / 1e6:.0f} MB.",
        )
        return

    file_path = _FILES_DIR / _saved_file_name(document)
    try:
        tg_file = await document.get_file()
        await tg_file.download_to_drive(file_path)
    except TelegramError as e:
        logger.warning("File download failed (%s): %s", document.file_name, e)
        await safe_reply(message, f"❌ Could not download the file: {e}")
        return

    await _forward_media(
        message,
        user.id,
        target,
        _with_caption(message.caption, f"(file attached: {file_path})"),
        f"📎 File sent to Claude Code: `{file_path}`",
    )


async def voice_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle voice messages: transcribe via OpenAI and forward text to Claude Code."""
    user = update.effective_user
    if not user or not is_user_allowed(user.id):
        if update.message:
            await safe_reply(update.message, "You are not authorized to use this bot.")
        return

    if not update.message or not update.message.voice:
        return

    if not config.openai_api_key:
        await safe_reply(
            update.message,
            "⚠ Voice transcription requires an OpenAI API key.\n"
            "Set `OPENAI_API_KEY` in your `.env` file and restart the bot.",
        )
        return

    target = await _media_window(update, user.id)
    if target is None:
        return

    # Download voice as in-memory bytes
    voice_file = await update.message.voice.get_file()
    ogg_data = bytes(await voice_file.download_as_bytearray())

    # Transcribe
    try:
        text = await transcribe_voice(ogg_data)
    except ValueError as e:
        await safe_reply(update.message, f"⚠ {e}")
        return
    except Exception as e:
        logger.error("Voice transcription failed: %s", e)
        await safe_reply(update.message, f"⚠ Transcription failed: {e}")
        return

    await _forward_media(update.message, user.id, target, text, f'🎤 "{text}"')


# Active bash capture tasks: (user_id, thread_id) → asyncio.Task
_bash_capture_tasks: dict[tuple[int, int], asyncio.Task[None]] = {}


def _cancel_bash_capture(user_id: int, thread_id: int) -> None:
    """Cancel any running bash capture for this topic."""
    key = (user_id, thread_id)
    task = _bash_capture_tasks.pop(key, None)
    if task and not task.done():
        task.cancel()


async def _capture_bash_output(
    bot: Bot,
    user_id: int,
    thread_id: int,
    window_id: str,
    command: str,
) -> None:
    """Background task: capture ``!`` bash command output from tmux pane.

    Sends the first captured output as a new message, then edits it
    in-place as more output appears.  Stops after 30 s or when cancelled
    (e.g. user sends a new message, which pushes content down).
    """
    try:
        # Wait for the command to start producing output
        await asyncio.sleep(2.0)

        chat_id = session_manager.resolve_chat_id(user_id, thread_id)
        msg_id: int | None = None
        last_output: str = ""

        for _ in range(30):
            raw = await tmux_manager.capture_pane(window_id)
            if raw is None:
                return

            output = extract_bash_output(raw, command)
            if not output:
                await asyncio.sleep(1.0)
                continue

            # Skip edit if nothing changed
            if output == last_output:
                await asyncio.sleep(1.0)
                continue

            last_output = output

            # Truncate to fit Telegram's 4096-char limit
            if len(output) > 3800:
                output = "… " + output[-3800:]

            if msg_id is None:
                # First capture — send a new message
                sent = await send_with_fallback(
                    bot,
                    chat_id,
                    output,
                    message_thread_id=thread_id,
                )
                if sent:
                    msg_id = sent.message_id
            else:
                # Subsequent captures — edit in place
                try:
                    await bot.edit_message_text(
                        chat_id=chat_id,
                        message_id=msg_id,
                        text=convert_markdown(output),
                        parse_mode="MarkdownV2",
                        link_preview_options=NO_LINK_PREVIEW,
                    )
                except Exception:
                    try:
                        await bot.edit_message_text(
                            chat_id=chat_id,
                            message_id=msg_id,
                            text=output,
                            link_preview_options=NO_LINK_PREVIEW,
                        )
                    except Exception:
                        pass

            await asyncio.sleep(1.0)
    except asyncio.CancelledError:
        return
    finally:
        _bash_capture_tasks.pop((user_id, thread_id), None)


async def text_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user = update.effective_user
    if not user or not is_user_allowed(user.id):
        if update.message:
            await safe_reply(update.message, "You are not authorized to use this bot.")
        return

    if not update.message or not update.message.text:
        return

    thread_id = _get_thread_id(update)

    # Capture group chat_id for supergroup forum topic routing.
    # Required: Telegram Bot API needs group chat_id (not user_id) to send
    # messages with message_thread_id. Do NOT remove — see session.py docs.
    chat = update.effective_chat
    if chat and chat.type in ("group", "supergroup"):
        session_manager.set_group_chat_id(user.id, thread_id, chat.id)

    text = update.message.text

    # Ignore text in window picker mode (only for the same thread)
    if context.user_data and context.user_data.get(STATE_KEY) == STATE_SELECTING_WINDOW:
        pending_tid = context.user_data.get("_pending_thread_id")
        if pending_tid == thread_id:
            await safe_reply(
                update.message,
                "Please use the window picker above, or tap Cancel.",
            )
            return
        # Stale picker state from a different thread — clear it
        clear_window_picker_state(context.user_data)
        context.user_data.pop("_pending_thread_id", None)
        context.user_data.pop("_pending_thread_text", None)

    # Ignore text in directory browsing mode (only for the same thread)
    if (
        context.user_data
        and context.user_data.get(STATE_KEY) == STATE_BROWSING_DIRECTORY
    ):
        pending_tid = context.user_data.get("_pending_thread_id")
        if pending_tid == thread_id:
            await safe_reply(
                update.message,
                "Please use the directory browser above, or tap Cancel.",
            )
            return
        # Stale browsing state from a different thread — clear it
        clear_browse_state(context.user_data)
        context.user_data.pop("_pending_thread_id", None)
        context.user_data.pop("_pending_thread_text", None)

    # Wait for the session or transcript choice (only for the same thread).
    if context.user_data and context.user_data.get(STATE_KEY) in (
        STATE_SELECTING_SESSION,
        STATE_SELECTING_REPLAY,
    ):
        pending_tid = context.user_data.get("_pending_thread_id")
        if pending_tid == thread_id:
            prompt = (
                "Please choose Send transcript or Only new messages above, or tap Cancel."
                if context.user_data.get(STATE_KEY) == STATE_SELECTING_REPLAY
                else "Please use the session picker above, or tap Cancel."
            )
            await safe_reply(update.message, prompt)
            return
        # Stale picker state from a different thread — clear it
        clear_session_picker_state(context.user_data)
        context.user_data.pop("_pending_thread_id", None)
        context.user_data.pop("_pending_thread_text", None)
        context.user_data.pop("_selected_path", None)

    # Must be in a named topic
    if thread_id is None:
        await safe_reply(
            update.message,
            "❌ Please use a named topic. Create a new topic to start a session.",
        )
        return

    wid = session_manager.get_window_for_thread(user.id, thread_id)
    if wid is None:
        # Unbound topic — check for unbound windows first
        all_windows = await tmux_manager.list_windows()
        bound_ids = {wid for _, _, wid in session_manager.iter_thread_bindings()}
        unbound = [
            (w.window_id, w.window_name, w.cwd)
            for w in all_windows
            if w.window_id not in bound_ids
        ]
        logger.debug(
            "Window picker check: all=%s, bound=%s, unbound=%s",
            [w.window_name for w in all_windows],
            bound_ids,
            [name for _, name, _ in unbound],
        )

        if unbound:
            # Show window picker
            logger.info(
                "Unbound topic: showing window picker (%d unbound windows, user=%d, thread=%d)",
                len(unbound),
                user.id,
                thread_id,
            )
            msg_text, keyboard, win_ids = build_window_picker(unbound)
            if context.user_data is not None:
                context.user_data[STATE_KEY] = STATE_SELECTING_WINDOW
                context.user_data[UNBOUND_WINDOWS_KEY] = win_ids
                context.user_data["_pending_thread_id"] = thread_id
                context.user_data["_pending_thread_text"] = text
            await safe_reply(update.message, msg_text, reply_markup=keyboard)
            return

        # No unbound windows — show directory browser to create a new session
        logger.info(
            "Unbound topic: showing directory browser (user=%d, thread=%d)",
            user.id,
            thread_id,
        )
        start_path = str(Path.cwd())
        msg_text, keyboard, subdirs = build_directory_browser(start_path)
        if context.user_data is not None:
            context.user_data[STATE_KEY] = STATE_BROWSING_DIRECTORY
            context.user_data[BROWSE_PATH_KEY] = start_path
            context.user_data[BROWSE_PAGE_KEY] = 0
            context.user_data[BROWSE_DIRS_KEY] = subdirs
            context.user_data["_pending_thread_id"] = thread_id
            context.user_data["_pending_thread_text"] = text
        await safe_reply(update.message, msg_text, reply_markup=keyboard)
        return

    # Bound topic — forward to bound window
    w = await tmux_manager.find_window_by_id(wid)
    if not w:
        display = session_manager.get_display_name(wid)
        logger.info(
            "Stale binding: window %s gone, unbinding (user=%d, thread=%d)",
            display,
            user.id,
            thread_id,
        )
        session_manager.unbind_thread(user.id, thread_id)
        await safe_reply(
            update.message,
            f"❌ Window '{display}' no longer exists. Binding removed.\n"
            "Send a message to start a new session.",
        )
        return

    await update.message.chat.send_action(ChatAction.TYPING)
    await enqueue_status_update(context.bot, user.id, wid, None, thread_id=thread_id)

    # Cancel any running bash capture — new message pushes pane content down
    _cancel_bash_capture(user.id, thread_id)

    # Check for pending interactive UI before sending text (Claude TUI only).
    # This catches UIs (permission prompts, etc.) that status polling might have missed.
    if session_manager.get_window_provider(wid) != "agy":
        pane_text = await tmux_manager.capture_pane(w.window_id)
        if pane_text and is_interactive_ui(pane_text):
            # UI detected — show it to user, then send text (acts as Enter)
            logger.info(
                "Detected pending interactive UI before sending text (user=%d, thread=%s)",
                user.id,
                thread_id,
            )
            await handle_interactive_ui(context.bot, user.id, wid, thread_id)
            # Small delay to let UI render in Telegram before text arrives
            await asyncio.sleep(0.3)

    success, message = await session_manager.send_to_window(wid, text)
    if not success:
        await safe_reply(update.message, f"❌ {message}")
        return

    # Start background capture for ! bash command output
    if text.startswith("!") and len(text) > 1:
        bash_cmd = text[1:]  # strip leading "!"
        task = asyncio.create_task(
            _capture_bash_output(context.bot, user.id, thread_id, wid, bash_cmd)
        )
        _bash_capture_tasks[(user.id, thread_id)] = task

    # If in interactive mode, refresh the UI after sending text
    interactive_window = get_interactive_window(user.id, thread_id)
    if interactive_window and interactive_window == wid:
        await asyncio.sleep(0.2)
        await handle_interactive_ui(context.bot, user.id, wid, thread_id)


# --- Window creation helper ---


class _SourceUnreadableError(Exception):
    """The session to fork from could not be read."""


async def _launch_session_window(
    selected_path: str,
    resume_session_id: str | None = None,
    resume_file_path: str | None = None,
    replay_history: bool = False,
    fork_session: bool = False,
    provider: str = "claude",
) -> tuple[bool, str, str, str, str | None]:
    """Start Claude Code or agy in a new tmux window and route the window to its session.

    Returns (success, message, window_name, window_id, target_session_id);
    target_session_id is the session the window is routed to (a fork's new
    id), None for a fresh session. Raises _SourceUnreadableError when the
    session to fork from can't be read.

    Forks get a new UUID before launch so monitoring and routing never touch
    the source session. Inherited messages are skipped by UUID without replay.
    """
    fork_session_id = str(uuid4()) if fork_session and resume_session_id else None
    target_session_id = fork_session_id or resume_session_id
    target_file_path = resume_file_path
    if fork_session_id and resume_file_path:
        target_file_path = str(
            Path(resume_file_path).with_name(f"{fork_session_id}.jsonl")
        )
        if not replay_history and session_monitor is not None:
            try:
                await session_monitor.skip_fork_history(
                    fork_session_id, resume_file_path
                )
            except OSError as e:
                raise _SourceUnreadableError from e

    # Pre-seed monitor offset BEFORE the window starts. Done before window
    # creation to avoid a race with the 2s poll loop.
    #   replay: offset=0 so the very first poll cycle reads the JSONL from
    #           byte 0 and replays history into Telegram.
    #   no replay: offset=EOF so a stale tracked offset from an earlier bind
    #              can't leak old messages; only new output is forwarded.
    if target_session_id and target_file_path and session_monitor is not None:
        if replay_history or fork_session_id:
            seed_offset = 0
        else:
            try:
                seed_offset = Path(target_file_path).stat().st_size
            except OSError:
                seed_offset = 0
        session_monitor.state.update_session(
            TrackedSession(
                session_id=target_session_id,
                file_path=target_file_path,
                last_byte_offset=seed_offset,
                provider=provider,
            )
        )
        session_monitor.state.save()
        session_monitor._file_mtimes.pop(target_session_id, None)
        if replay_history:
            # Replayed history is text-only — no TTS, it would burn quota on
            # messages the user already has.
            session_monitor.mark_replay(target_session_id)
        logger.info(
            "Pre-seeded monitor offset=%d for resumed session %s (provider=%s, replay=%s, path=%s)",
            seed_offset,
            target_session_id,
            provider,
            replay_history,
            target_file_path,
        )

    success, message, created_wname, created_wid = await tmux_manager.create_window(
        selected_path,
        resume_session_id=resume_session_id,
        fork_session_id=fork_session_id,
        provider=provider,
    )
    if not success:
        if fork_session_id and session_monitor is not None:
            session_monitor.state.remove_session(fork_session_id)
            session_monitor.state.save()
            session_monitor.forget_fork_history(fork_session_id)
        return False, message, "", "", None

    # Persist provider (and resume routing) immediately. For resumed agy
    # sessions, agy --conversation does not re-fire SessionStart, so register
    # directly in session_map.json as well.
    if target_session_id and provider == "agy":
        session_manager.register_window_session(
            created_wid,
            target_session_id,
            str(selected_path),
            created_wname,
            provider="agy",
            transcript_path=target_file_path or "",
        )
    elif target_session_id:
        ws = session_manager.get_window_state(created_wid)
        ws.session_id = target_session_id
        ws.cwd = str(selected_path)
        ws.window_name = created_wname
        ws.provider = provider
        session_manager._save_state()
    elif provider != "claude":
        ws = session_manager.get_window_state(created_wid)
        ws.cwd = str(selected_path)
        ws.window_name = created_wname
        ws.provider = provider
        session_manager._save_state()
    return True, message, created_wname, created_wid, target_session_id


def _is_agy_input_ready(pane_text: str) -> bool:
    """True when agy's input box (``>`` between ``─`` separators) is on screen."""
    lines = pane_text.rstrip().split("\n")[-12:]
    sep = "─" * 20
    for i, line in enumerate(lines[:-1]):
        if line.strip().startswith(sep) and lines[i + 1].lstrip().startswith(">"):
            return any(s.strip().startswith(sep) for s in lines[i + 2 :])
    return False


async def _await_session_start(
    created_wid: str,
    target_session_id: str | None,
    resumed: bool,
    *,
    provider: str = "claude",
) -> None:
    """Wait for the SessionStart hook, keeping the window on its target session."""
    if provider == "agy":
        # agy fires SessionStart on the first user message (not on launch) and
        # does not re-fire on --conversation resume. Wait until its input box
        # is visible (up to 15s on resume, 10s fresh) before typing pending text.
        timeout = 15.0 if resumed else 10.0
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            pane = await tmux_manager.capture_pane(created_wid)
            if pane and _is_agy_input_ready(pane):
                await asyncio.sleep(0.5)
                return
            await asyncio.sleep(0.5)
        return

    # Wait for Claude Code's SessionStart hook to register in session_map.
    # Resume sessions take longer to start (loading session state), so use
    # a longer timeout to avoid silently dropping messages.
    hook_timeout = 15.0 if resumed else 5.0
    hook_ok = await session_manager.wait_for_session_map_entry(
        created_wid, timeout=hook_timeout
    )

    # If the hook reported a session_id that differs from target_session_id
    # (e.g. on older Claude versions), the session_map sync may have
    # overwritten ws.session_id. Restore it so the monitor routes to the
    # expected JSONL (the new UUID for a fork, never the source).
    if target_session_id:
        ws = session_manager.get_window_state(created_wid)
        if not hook_ok:
            logger.warning(
                "Hook timed out for resume window %s; routing already wired "
                "with session_id=%s",
                created_wid,
                target_session_id,
            )
        elif ws.session_id != target_session_id:
            logger.info(
                "Resume override after hook: window %s session_id %s -> %s",
                created_wid,
                ws.session_id,
                target_session_id,
            )
            ws.session_id = target_session_id
            session_manager._save_state()


async def _create_and_bind_window(
    query: object,
    context: ContextTypes.DEFAULT_TYPE,
    user: object,
    selected_path: str,
    pending_thread_id: int | None,
    resume_session_id: str | None = None,
    resume_file_path: str | None = None,
    replay_history: bool = False,
    fork_session: bool = False,
    provider: str = "claude",
) -> None:
    """Create a tmux window, bind it to a topic, and forward pending text.

    Shared by directory confirmation, new session, resume, and fork actions.

    On resume with replay_history=True, pre-seeds the monitor's byte offset to
    0 so the next poll cycle replays the entire JSONL history to Telegram, and
    discards any pending text so the user can review history first.

    On resume with replay_history=False, pre-seeds the offset to the current
    file size so only output produced after the resume is forwarded, and the
    pending text is sent like a fresh session.

    Window launch and fork setup live in _launch_session_window.
    """
    from telegram import User

    assert isinstance(query, CallbackQuery)
    assert isinstance(user, User)

    # Acknowledge the tap right away. Callback query IDs expire after a few
    # seconds, and this function waits up to 15s for the SessionStart hook;
    # answering at the end raised "Query is too old".
    try:
        await query.answer("Creating window…")
    except BadRequest as e:
        logger.debug("Callback answer failed (already expired?): %s", e)

    try:
        (
            success,
            message,
            created_wname,
            created_wid,
            target_session_id,
        ) = await _launch_session_window(
            selected_path,
            resume_session_id=resume_session_id,
            resume_file_path=resume_file_path,
            replay_history=replay_history,
            fork_session=fork_session,
            provider=provider,
        )
    except _SourceUnreadableError:
        await safe_edit(query, "❌ Source session could not be read. Please retry.")
        return
    fork_session_id = target_session_id if fork_session and resume_session_id else None
    if success:
        logger.info(
            "Window created: %s (id=%s, provider=%s) at %s (user=%d, thread=%s, resume=%s, fork=%s)",
            created_wname,
            created_wid,
            provider,
            selected_path,
            user.id,
            pending_thread_id,
            resume_session_id,
            fork_session_id,
        )

        resolved_chat: int = 0
        if pending_thread_id is not None:
            session_manager.bind_thread(
                user.id, pending_thread_id, created_wid, window_name=created_wname
            )

            resolved_chat = session_manager.resolve_chat_id(user.id, pending_thread_id)
            try:
                await context.bot.edit_forum_topic(
                    chat_id=resolved_chat,
                    message_thread_id=pending_thread_id,
                    name=created_wname,
                )
                forget_topic_light(user.id, pending_thread_id)
            except Exception as e:
                logger.debug(f"Failed to rename topic: {e}")

        await _await_session_start(
            created_wid,
            target_session_id,
            resumed=bool(resume_session_id),
            provider=provider,
        )

        if pending_thread_id is not None:
            action = "Forked into a new session" if fork_session_id else "Resumed"
            if resume_session_id and replay_history:
                # Resume with replay: discard any pending text so the user can
                # review the replayed history first and then decide what to send.
                discarded = (
                    context.user_data.pop("_pending_thread_text", None)
                    if context.user_data
                    else None
                )
                if context.user_data is not None:
                    context.user_data.pop("_pending_thread_id", None)
                if discarded:
                    logger.debug(
                        "Discarded pending text on resume (len=%d)", len(discarded)
                    )
                note = (
                    " Replaying history; your trigger message was not sent."
                    if discarded
                    else " Replaying history."
                )
                await safe_edit(
                    query,
                    f"✅ {message}\n\n{action}.{note}",
                )
            else:
                done_note = (
                    f"{action} without history replay. Send messages here."
                    if resume_session_id
                    else "Created. Send messages here."
                )
                await safe_edit(query, f"✅ {message}\n\n{done_note}")
                # Send pending text if any
                pending_text = (
                    context.user_data.get("_pending_thread_text")
                    if context.user_data
                    else None
                )
                if pending_text:
                    logger.debug(
                        "Forwarding pending text to window %s (len=%d)",
                        created_wname,
                        len(pending_text),
                    )
                    if context.user_data is not None:
                        context.user_data.pop("_pending_thread_text", None)
                        context.user_data.pop("_pending_thread_id", None)
                    send_ok, send_msg = await session_manager.send_to_window(
                        created_wid,
                        pending_text,
                    )
                    if not send_ok:
                        logger.warning("Failed to forward pending text: %s", send_msg)
                        await safe_send(
                            context.bot,
                            resolved_chat,
                            f"❌ Failed to send pending message: {send_msg}",
                            message_thread_id=pending_thread_id,
                        )
                elif context.user_data is not None:
                    context.user_data.pop("_pending_thread_id", None)
        else:
            # Should not happen in topic-only mode, but handle gracefully
            await safe_edit(query, f"✅ {message}")
    else:
        await safe_edit(query, f"❌ {message}")
        if pending_thread_id is not None and context.user_data is not None:
            context.user_data.pop("_pending_thread_id", None)
            context.user_data.pop("_pending_thread_text", None)


# --- Callback query handler ---


async def callback_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    if not query or not query.data:
        return

    user = update.effective_user
    if not user or not is_user_allowed(user.id):
        await query.answer("Not authorized")
        return

    data = query.data

    # Capture group chat_id for supergroup forum topic routing.
    # Required: Telegram Bot API needs group chat_id (not user_id) to send
    # messages with message_thread_id. Do NOT remove — see session.py docs.
    cb_thread_id = _get_thread_id(update)
    chat = update.effective_chat
    if chat and chat.type in ("group", "supergroup"):
        session_manager.set_group_chat_id(user.id, cb_thread_id, chat.id)

    # History: older/newer pagination
    # Format: hp:<page>:<window_id>:<start>:<end> or hn:<page>:<window_id>:<start>:<end>
    if data.startswith((CB_HISTORY_PREV, CB_HISTORY_NEXT)):
        prefix_len = len(CB_HISTORY_PREV)  # same length for both
        rest = data[prefix_len:]
        try:
            parts = rest.split(":")
            if len(parts) < 4:
                # Old format without byte range: page:window_id
                offset_str, window_id = rest.split(":", 1)
                start_byte, end_byte = 0, 0
            else:
                # New format: page:window_id:start:end (window_id may contain colons)
                offset_str = parts[0]
                start_byte = int(parts[-2])
                end_byte = int(parts[-1])
                window_id = ":".join(parts[1:-2])
            offset = int(offset_str)
        except (ValueError, IndexError):
            await query.answer("Invalid data")
            return

        w = await tmux_manager.find_window_by_id(window_id)
        if w:
            await send_history(
                query,
                window_id,
                offset=offset,
                edit=True,
                start_byte=start_byte,
                end_byte=end_byte,
                # Don't pass user_id for pagination - offset update only on initial view
                # This prevents offset from going backwards if new messages arrive while paging
            )
        else:
            await safe_edit(query, "Window no longer exists.")
        await query.answer("Page updated")

    # Directory browser handlers
    elif data.startswith(CB_DIR_SELECT):
        # Validate: callback must come from the same topic that started browsing
        pending_tid = (
            context.user_data.get("_pending_thread_id") if context.user_data else None
        )
        if pending_tid is not None and _get_thread_id(update) != pending_tid:
            await query.answer("Stale browser (topic mismatch)", show_alert=True)
            return
        # callback_data contains index, not dir name (to avoid 64-byte limit)
        try:
            idx = int(data[len(CB_DIR_SELECT) :])
        except ValueError:
            await query.answer("Invalid data")
            return

        # Look up dir name from cached subdirs
        cached_dirs: list[str] = (
            context.user_data.get(BROWSE_DIRS_KEY, []) if context.user_data else []
        )
        if idx < 0 or idx >= len(cached_dirs):
            await query.answer(
                "Directory list changed, please refresh", show_alert=True
            )
            return
        subdir_name = cached_dirs[idx]

        default_path = str(Path.cwd())
        current_path = (
            context.user_data.get(BROWSE_PATH_KEY, default_path)
            if context.user_data
            else default_path
        )
        new_path = (Path(current_path) / subdir_name).resolve()

        if not new_path.exists() or not new_path.is_dir():
            await query.answer("Directory not found", show_alert=True)
            return

        new_path_str = str(new_path)
        if context.user_data is not None:
            context.user_data[BROWSE_PATH_KEY] = new_path_str
            context.user_data[BROWSE_PAGE_KEY] = 0

        msg_text, keyboard, subdirs = build_directory_browser(new_path_str)
        if context.user_data is not None:
            context.user_data[BROWSE_DIRS_KEY] = subdirs
        await safe_edit(query, msg_text, reply_markup=keyboard)
        await query.answer()

    elif data == CB_DIR_UP:
        pending_tid = (
            context.user_data.get("_pending_thread_id") if context.user_data else None
        )
        if pending_tid is not None and _get_thread_id(update) != pending_tid:
            await query.answer("Stale browser (topic mismatch)", show_alert=True)
            return
        default_path = str(Path.cwd())
        current_path = (
            context.user_data.get(BROWSE_PATH_KEY, default_path)
            if context.user_data
            else default_path
        )
        current = Path(current_path).resolve()
        parent = current.parent
        # No restriction - allow navigating anywhere

        parent_path = str(parent)
        if context.user_data is not None:
            context.user_data[BROWSE_PATH_KEY] = parent_path
            context.user_data[BROWSE_PAGE_KEY] = 0

        msg_text, keyboard, subdirs = build_directory_browser(parent_path)
        if context.user_data is not None:
            context.user_data[BROWSE_DIRS_KEY] = subdirs
        await safe_edit(query, msg_text, reply_markup=keyboard)
        await query.answer()

    elif data.startswith(CB_DIR_PAGE):
        pending_tid = (
            context.user_data.get("_pending_thread_id") if context.user_data else None
        )
        if pending_tid is not None and _get_thread_id(update) != pending_tid:
            await query.answer("Stale browser (topic mismatch)", show_alert=True)
            return
        try:
            pg = int(data[len(CB_DIR_PAGE) :])
        except ValueError:
            await query.answer("Invalid data")
            return
        default_path = str(Path.cwd())
        current_path = (
            context.user_data.get(BROWSE_PATH_KEY, default_path)
            if context.user_data
            else default_path
        )
        if context.user_data is not None:
            context.user_data[BROWSE_PAGE_KEY] = pg

        msg_text, keyboard, subdirs = build_directory_browser(current_path, pg)
        if context.user_data is not None:
            context.user_data[BROWSE_DIRS_KEY] = subdirs
        await safe_edit(query, msg_text, reply_markup=keyboard)
        await query.answer()

    elif data in (CB_DIR_CONFIRM, CB_DIR_CONFIRM_AGY):
        provider = "agy" if data == CB_DIR_CONFIRM_AGY else "claude"
        default_path = str(Path.cwd())
        selected_path = (
            context.user_data.get(BROWSE_PATH_KEY, default_path)
            if context.user_data
            else default_path
        )
        # Check if this was initiated from a thread bind flow
        pending_thread_id: int | None = (
            context.user_data.get("_pending_thread_id") if context.user_data else None
        )

        # Validate: confirm button must come from the same topic that started browsing
        confirm_thread_id = _get_thread_id(update)
        if pending_thread_id is not None and confirm_thread_id != pending_thread_id:
            clear_browse_state(context.user_data)
            if context.user_data is not None:
                context.user_data.pop("_pending_thread_id", None)
                context.user_data.pop("_pending_thread_text", None)
                context.user_data.pop("_selected_provider", None)
            await query.answer("Stale browser (topic mismatch)", show_alert=True)
            return

        clear_browse_state(context.user_data)

        # Check for existing sessions in this directory for the chosen provider
        sessions = await session_manager.list_sessions_for_directory(
            selected_path, provider=provider
        )
        if sessions:
            # Show session picker — store state for later
            if context.user_data is not None:
                context.user_data[STATE_KEY] = STATE_SELECTING_SESSION
                context.user_data[SESSIONS_KEY] = sessions
                context.user_data["_selected_path"] = selected_path
                context.user_data["_selected_provider"] = provider
                context.user_data.pop(SESSION_CHOICE_KEY, None)
            text, keyboard = build_session_picker(sessions, provider=provider)
            await safe_edit(query, text, reply_markup=keyboard)
            await query.answer()
            return

        # No existing sessions — create new window directly
        await _create_and_bind_window(
            query,
            context,
            user,
            selected_path,
            pending_thread_id,
            provider=provider,
        )

    elif data == CB_DIR_CANCEL:
        pending_tid = (
            context.user_data.get("_pending_thread_id") if context.user_data else None
        )
        if pending_tid is not None and _get_thread_id(update) != pending_tid:
            await query.answer("Stale browser (topic mismatch)", show_alert=True)
            return
        clear_browse_state(context.user_data)
        if context.user_data is not None:
            context.user_data.pop("_pending_thread_id", None)
            context.user_data.pop("_pending_thread_text", None)
        await safe_edit(query, "Cancelled")
        await query.answer("Cancelled")

    # Session picker: resume or fork an existing session
    elif data.startswith((CB_SESSION_SELECT, CB_SESSION_FORK)):
        if (
            context.user_data is None
            or context.user_data.get(STATE_KEY) != STATE_SELECTING_SESSION
        ):
            await query.answer(
                "Picker expired, please use the latest prompt", show_alert=True
            )
            return
        fork_session = data.startswith(CB_SESSION_FORK)
        prefix = CB_SESSION_FORK if fork_session else CB_SESSION_SELECT
        pending_tid = (
            context.user_data.get("_pending_thread_id") if context.user_data else None
        )
        # Fallback: if _pending_thread_id was cleared (e.g. by a message in
        # another topic), recover it from the callback query's message context
        if pending_tid is None:
            pending_tid = _get_thread_id(update)
        if pending_tid is not None and _get_thread_id(update) != pending_tid:
            await query.answer("Stale picker (topic mismatch)", show_alert=True)
            return
        if pending_tid is None:
            await query.answer("Please use a named topic", show_alert=True)
            return
        try:
            idx = int(data[len(prefix) :])
        except ValueError:
            await query.answer("Invalid data")
            return

        cached_sessions = (
            context.user_data.get(SESSIONS_KEY, []) if context.user_data else []
        )
        if idx < 0 or idx >= len(cached_sessions):
            await query.answer("Session not found")
            return

        session = cached_sessions[idx]
        token = uuid4().hex[:12]
        context.user_data[SESSION_CHOICE_KEY] = {
            "session": session,
            "fork_session": fork_session,
            "token": token,
        }
        context.user_data[STATE_KEY] = STATE_SELECTING_REPLAY
        context.user_data["_pending_thread_id"] = pending_tid
        await query.answer()
        await safe_edit(
            query,
            "Session selected. Choose transcript delivery below.",
            reply_markup=None,
        )
        text, keyboard = build_session_replay_prompt(session, fork_session, token)
        prompt = await send_with_fallback(
            context.bot,
            chat.id if chat else session_manager.resolve_chat_id(user.id, pending_tid),
            text,
            message_thread_id=pending_tid,
            reply_markup=keyboard,
        )
        if prompt is None:
            # Restore the picker if Telegram could not deliver the next step.
            context.user_data.pop(SESSION_CHOICE_KEY, None)
            context.user_data[STATE_KEY] = STATE_SELECTING_SESSION
            selected_provider = context.user_data.get("_selected_provider", "claude")
            text, keyboard = build_session_picker(
                cached_sessions, provider=selected_provider
            )
            await safe_edit(query, text, reply_markup=keyboard)

    # Second step: explicitly choose transcript delivery for the selected session.
    elif data == CB_SESSION_REPLAY or data.startswith(f"{CB_SESSION_REPLAY}:"):
        choice = (
            context.user_data.get(SESSION_CHOICE_KEY) if context.user_data else None
        )
        parts = data[len(CB_SESSION_REPLAY) + 1 :].split(":")
        if (
            context.user_data is None
            or context.user_data.get(STATE_KEY) != STATE_SELECTING_REPLAY
            or not choice
            or len(parts) != 2
            or parts[0] != choice["token"]
            or parts[1] not in ("yes", "no", "back", "cancel")
        ):
            await query.answer(
                "Choice expired, please use the latest prompt", show_alert=True
            )
            return
        pending_tid = context.user_data.get("_pending_thread_id")
        if pending_tid is None or _get_thread_id(update) != pending_tid:
            await query.answer("Stale picker (topic mismatch)", show_alert=True)
            return

        action = parts[1]
        if action == "back":
            context.user_data.pop(SESSION_CHOICE_KEY, None)
            context.user_data[STATE_KEY] = STATE_SELECTING_SESSION
            selected_provider = context.user_data.get("_selected_provider", "claude")
            text, keyboard = build_session_picker(
                context.user_data[SESSIONS_KEY], provider=selected_provider
            )
            await safe_edit(query, text, reply_markup=keyboard)
            await query.answer()
            return

        session = choice["session"]
        selected_path = context.user_data.get("_selected_path", str(Path.cwd()))
        selected_provider = getattr(session, "provider", None) or context.user_data.get(
            "_selected_provider", "claude"
        )
        clear_session_picker_state(context.user_data)
        context.user_data.pop("_selected_path", None)
        context.user_data.pop("_selected_provider", None)
        if action == "cancel":
            context.user_data.pop("_pending_thread_id", None)
            context.user_data.pop("_pending_thread_text", None)
            await safe_edit(query, "Cancelled", reply_markup=None)
            await query.answer("Cancelled")
            return

        await _create_and_bind_window(
            query,
            context,
            user,
            selected_path,
            pending_tid,
            resume_session_id=session.session_id,
            resume_file_path=session.file_path,
            replay_history=action == "yes",
            fork_session=choice["fork_session"],
            provider=selected_provider,
        )

    elif data == CB_SESSION_NEW:
        pending_tid = (
            context.user_data.get("_pending_thread_id") if context.user_data else None
        )
        if pending_tid is None:
            pending_tid = _get_thread_id(update)
        if pending_tid is not None and _get_thread_id(update) != pending_tid:
            await query.answer("Stale picker (topic mismatch)", show_alert=True)
            return
        selected_path = (
            context.user_data.get("_selected_path", str(Path.cwd()))
            if context.user_data
            else str(Path.cwd())
        )
        selected_provider = (
            context.user_data.get("_selected_provider", "claude")
            if context.user_data
            else "claude"
        )
        clear_session_picker_state(context.user_data)
        if context.user_data is not None:
            context.user_data.pop("_selected_path", None)
            context.user_data.pop("_selected_provider", None)

        await _create_and_bind_window(
            query,
            context,
            user,
            selected_path,
            pending_tid,
            provider=selected_provider,
        )

    elif data == CB_SESSION_CANCEL:
        pending_tid = (
            context.user_data.get("_pending_thread_id") if context.user_data else None
        )
        if pending_tid is not None and _get_thread_id(update) != pending_tid:
            await query.answer("Stale picker (topic mismatch)", show_alert=True)
            return
        clear_session_picker_state(context.user_data)
        if context.user_data is not None:
            context.user_data.pop("_pending_thread_id", None)
            context.user_data.pop("_pending_thread_text", None)
            context.user_data.pop("_selected_path", None)
            context.user_data.pop("_selected_provider", None)
        await safe_edit(query, "Cancelled")
        await query.answer("Cancelled")

    # Window picker: bind existing window
    elif data.startswith(CB_WIN_BIND):
        pending_tid = (
            context.user_data.get("_pending_thread_id") if context.user_data else None
        )
        if pending_tid is not None and _get_thread_id(update) != pending_tid:
            await query.answer("Stale picker (topic mismatch)", show_alert=True)
            return
        try:
            idx = int(data[len(CB_WIN_BIND) :])
        except ValueError:
            await query.answer("Invalid data")
            return

        cached_windows: list[str] = (
            context.user_data.get(UNBOUND_WINDOWS_KEY, []) if context.user_data else []
        )
        if idx < 0 or idx >= len(cached_windows):
            await query.answer("Window list changed, please retry", show_alert=True)
            return
        selected_wid = cached_windows[idx]

        # Verify window still exists
        w = await tmux_manager.find_window_by_id(selected_wid)
        if not w:
            display = session_manager.get_display_name(selected_wid)
            await query.answer(f"Window '{display}' no longer exists", show_alert=True)
            return

        thread_id = _get_thread_id(update)
        if thread_id is None:
            await query.answer("Not in a topic", show_alert=True)
            return

        display = w.window_name
        clear_window_picker_state(context.user_data)
        session_manager.bind_thread(
            user.id, thread_id, selected_wid, window_name=display
        )

        # Rename the topic to match the window name
        resolved_chat = session_manager.resolve_chat_id(user.id, thread_id)
        try:
            await context.bot.edit_forum_topic(
                chat_id=resolved_chat,
                message_thread_id=thread_id,
                name=display,
            )
        except Exception as e:
            logger.debug(f"Failed to rename topic: {e}")

        await safe_edit(
            query,
            f"✅ Bound to window `{display}`",
        )

        # Forward pending text if any
        pending_text = (
            context.user_data.get("_pending_thread_text") if context.user_data else None
        )
        if context.user_data is not None:
            context.user_data.pop("_pending_thread_text", None)
            context.user_data.pop("_pending_thread_id", None)
        if pending_text:
            send_ok, send_msg = await session_manager.send_to_window(
                selected_wid, pending_text
            )
            if not send_ok:
                logger.warning("Failed to forward pending text: %s", send_msg)
                await safe_send(
                    context.bot,
                    resolved_chat,
                    f"❌ Failed to send pending message: {send_msg}",
                    message_thread_id=thread_id,
                )
        await query.answer("Bound")

    # Window picker: new session → transition to directory browser
    elif data == CB_WIN_NEW:
        pending_tid = (
            context.user_data.get("_pending_thread_id") if context.user_data else None
        )
        if pending_tid is not None and _get_thread_id(update) != pending_tid:
            await query.answer("Stale picker (topic mismatch)", show_alert=True)
            return
        # Preserve pending thread info, clear only picker state
        clear_window_picker_state(context.user_data)
        start_path = str(Path.cwd())
        msg_text, keyboard, subdirs = build_directory_browser(start_path)
        if context.user_data is not None:
            context.user_data[STATE_KEY] = STATE_BROWSING_DIRECTORY
            context.user_data[BROWSE_PATH_KEY] = start_path
            context.user_data[BROWSE_PAGE_KEY] = 0
            context.user_data[BROWSE_DIRS_KEY] = subdirs
        await safe_edit(query, msg_text, reply_markup=keyboard)
        await query.answer()

    # Window picker: cancel
    elif data == CB_WIN_CANCEL:
        pending_tid = (
            context.user_data.get("_pending_thread_id") if context.user_data else None
        )
        if pending_tid is not None and _get_thread_id(update) != pending_tid:
            await query.answer("Stale picker (topic mismatch)", show_alert=True)
            return
        clear_window_picker_state(context.user_data)
        if context.user_data is not None:
            context.user_data.pop("_pending_thread_id", None)
            context.user_data.pop("_pending_thread_text", None)
        await safe_edit(query, "Cancelled")
        await query.answer("Cancelled")

    # Screenshot: Refresh
    elif data.startswith(CB_SCREENSHOT_REFRESH):
        window_id = data[len(CB_SCREENSHOT_REFRESH) :]
        w = await tmux_manager.find_window_by_id(window_id)
        if not w:
            await query.answer("Window no longer exists", show_alert=True)
            return

        text = await tmux_manager.capture_pane(w.window_id, with_ansi=True)
        if not text:
            await query.answer("Failed to capture pane", show_alert=True)
            return

        png_bytes = await text_to_image(text, with_ansi=True)
        keyboard = _build_screenshot_keyboard(window_id)
        try:
            await query.edit_message_media(
                media=InputMediaDocument(
                    media=io.BytesIO(png_bytes), filename="screenshot.png"
                ),
                reply_markup=keyboard,
            )
            await query.answer("Refreshed")
        except Exception as e:
            logger.error(f"Failed to refresh screenshot: {e}")
            await query.answer("Failed to refresh", show_alert=True)

    elif data == "noop":
        await query.answer()

    # Interactive UI: Up arrow
    elif data.startswith(CB_ASK_UP):
        window_id = data[len(CB_ASK_UP) :]
        thread_id = _get_thread_id(update)
        w = await tmux_manager.find_window_by_id(window_id)
        if w:
            await tmux_manager.send_keys(w.window_id, "Up", enter=False, literal=False)
            await asyncio.sleep(0.5)
            await handle_interactive_ui(context.bot, user.id, window_id, thread_id)
        await query.answer()

    # Interactive UI: Down arrow
    elif data.startswith(CB_ASK_DOWN):
        window_id = data[len(CB_ASK_DOWN) :]
        thread_id = _get_thread_id(update)
        w = await tmux_manager.find_window_by_id(window_id)
        if w:
            await tmux_manager.send_keys(
                w.window_id, "Down", enter=False, literal=False
            )
            await asyncio.sleep(0.5)
            await handle_interactive_ui(context.bot, user.id, window_id, thread_id)
        await query.answer()

    # Interactive UI: Left arrow
    elif data.startswith(CB_ASK_LEFT):
        window_id = data[len(CB_ASK_LEFT) :]
        thread_id = _get_thread_id(update)
        w = await tmux_manager.find_window_by_id(window_id)
        if w:
            await tmux_manager.send_keys(
                w.window_id, "Left", enter=False, literal=False
            )
            await asyncio.sleep(0.5)
            await handle_interactive_ui(context.bot, user.id, window_id, thread_id)
        await query.answer()

    # Interactive UI: Right arrow
    elif data.startswith(CB_ASK_RIGHT):
        window_id = data[len(CB_ASK_RIGHT) :]
        thread_id = _get_thread_id(update)
        w = await tmux_manager.find_window_by_id(window_id)
        if w:
            await tmux_manager.send_keys(
                w.window_id, "Right", enter=False, literal=False
            )
            await asyncio.sleep(0.5)
            await handle_interactive_ui(context.bot, user.id, window_id, thread_id)
        await query.answer()

    # Interactive UI: Escape
    elif data.startswith(CB_ASK_ESC):
        window_id = data[len(CB_ASK_ESC) :]
        thread_id = _get_thread_id(update)
        w = await tmux_manager.find_window_by_id(window_id)
        if w:
            await tmux_manager.send_keys(
                w.window_id, "Escape", enter=False, literal=False
            )
            await clear_interactive_msg(user.id, context.bot, thread_id)
        await query.answer("⎋ Esc")

    # Interactive UI: Enter
    elif data.startswith(CB_ASK_ENTER):
        window_id = data[len(CB_ASK_ENTER) :]
        thread_id = _get_thread_id(update)
        w = await tmux_manager.find_window_by_id(window_id)
        if w:
            await tmux_manager.send_keys(
                w.window_id, "Enter", enter=False, literal=False
            )
            await asyncio.sleep(0.5)
            await handle_interactive_ui(context.bot, user.id, window_id, thread_id)
        await query.answer("⏎ Enter")

    # Interactive UI: Space
    elif data.startswith(CB_ASK_SPACE):
        window_id = data[len(CB_ASK_SPACE) :]
        thread_id = _get_thread_id(update)
        w = await tmux_manager.find_window_by_id(window_id)
        if w:
            await tmux_manager.send_keys(
                w.window_id, "Space", enter=False, literal=False
            )
            await asyncio.sleep(0.5)
            await handle_interactive_ui(context.bot, user.id, window_id, thread_id)
        await query.answer("␣ Space")

    # Interactive UI: Tab
    elif data.startswith(CB_ASK_TAB):
        window_id = data[len(CB_ASK_TAB) :]
        thread_id = _get_thread_id(update)
        w = await tmux_manager.find_window_by_id(window_id)
        if w:
            await tmux_manager.send_keys(w.window_id, "Tab", enter=False, literal=False)
            await asyncio.sleep(0.5)
            await handle_interactive_ui(context.bot, user.id, window_id, thread_id)
        await query.answer("⇥ Tab")

    # Interactive UI: refresh display
    elif data.startswith(CB_ASK_REFRESH):
        window_id = data[len(CB_ASK_REFRESH) :]
        thread_id = _get_thread_id(update)
        await handle_interactive_ui(context.bot, user.id, window_id, thread_id)
        await query.answer("🔄")

    # Screenshot quick keys: send key to tmux window
    elif data.startswith(CB_KEYS_PREFIX):
        rest = data[len(CB_KEYS_PREFIX) :]
        colon_idx = rest.find(":")
        if colon_idx < 0:
            await query.answer("Invalid data")
            return
        key_id = rest[:colon_idx]
        window_id = rest[colon_idx + 1 :]

        key_info = _KEYS_SEND_MAP.get(key_id)
        if not key_info:
            await query.answer("Unknown key")
            return

        tmux_key, enter, literal = key_info
        w = await tmux_manager.find_window_by_id(window_id)
        if not w:
            await query.answer("Window not found", show_alert=True)
            return

        for _ in range(_KEY_REPEATS.get(key_id, 1)):
            await tmux_manager.send_keys(
                w.window_id, tmux_key, enter=enter, literal=literal
            )
        await query.answer(_KEY_LABELS.get(key_id, key_id))
        await _redraw_screenshot(query, window_id)

    # Screenshot ➖ / ➕: scale the tmux window, then show it at the new size
    elif data.startswith(CB_SCREENSHOT_RESIZE):
        direction, _, window_id = data[len(CB_SCREENSHOT_RESIZE) :].partition(":")
        size = await tmux_manager.window_size(window_id)
        if size is None:
            await query.answer("Window not found", show_alert=True)
            return
        new_size = _scaled_size(size, grow=direction == "+")
        if new_size == size:
            limit = "largest" if direction == "+" else "smallest"
            await query.answer(f"{size[0]}x{size[1]} is already the {limit} size")
            return
        if not await tmux_manager.resize_window(window_id, *new_size):
            await query.answer("Resize failed", show_alert=True)
            return
        await query.answer(f"{size[0]}x{size[1]} → {new_size[0]}x{new_size[1]}")
        await _redraw_screenshot(query, window_id)


# --- Streaming response / notifications ---


async def handle_new_message(msg: NewMessage, bot: Bot, subagent_bot: Bot) -> None:
    """Handle a new assistant message — enqueue for sequential processing.

    Messages are queued per-user to ensure status messages always appear last.
    Routes via thread_bindings to deliver to the correct topic. A subagent's
    message goes to its topic in subagent_bot's chat, sent by that bot.
    """
    status = "complete" if msg.is_complete else "streaming"
    logger.info(
        f"handle_new_message [{status}]: session={msg.session_id}, "
        f"text_len={len(msg.text)}"
    )

    # Find users whose thread-bound window matches this session; a
    # subagent's message goes to the subagent's own topic instead
    if msg.agent_id:
        bot = subagent_bot
        active_users = await topics_for_message(bot, msg)
    else:
        active_users = await session_manager.find_users_for_session(msg.session_id)

    if not active_users:
        logger.info(f"No active users for session {msg.session_id}")
        return

    # Assistant prose is read aloud; thinking and tool traffic are not.
    # The voice task is enqueued right after the text so the same per-user
    # FIFO queue delivers the bubble immediately below its message.
    # The bot's delay on each send is logged from here (request log lag);
    # replayed history isn't timed
    read_at = None if msg.is_replay else msg.read_at
    speak = (
        config.tts_enabled
        and not msg.is_replay
        and not msg.agent_id
        and msg.role == "assistant"
        and msg.content_type == "text"
        and bool(msg.text)
    )

    for user_id, wid, thread_id in active_users:
        # Handle interactive tools specially - capture terminal and send UI
        if (
            msg.tool_name in INTERACTIVE_TOOL_NAMES
            and msg.content_type == "tool_use"
            and not msg.agent_id
        ):
            # Mark interactive mode BEFORE sleeping so polling skips this window
            set_interactive_mode(user_id, wid, thread_id)
            # Flush pending messages (e.g. plan content) before sending interactive UI
            queue = get_message_queue(bot, user_id)
            if queue:
                await queue.join()
            # Wait briefly for Claude Code to render the question UI
            await asyncio.sleep(0.3)
            handled = await handle_interactive_ui(bot, user_id, wid, thread_id)
            if handled:
                # Update user's read offset
                session_file = session_manager.session_file_for_window(wid)
                if session_file:
                    try:
                        file_size = session_file.stat().st_size
                        session_manager.update_user_window_offset(
                            user_id, wid, file_size
                        )
                    except OSError:
                        pass
                continue  # Don't send the normal tool_use message
            else:
                # UI not rendered — clear the early-set mode
                clear_interactive_mode(user_id, thread_id)

        # Any non-interactive message means the interaction is complete — delete
        # the UI message (the main bot's: a subagent's topic is another chat)
        if not msg.agent_id and get_interactive_msg_id(user_id, thread_id):
            await clear_interactive_msg(user_id, bot, thread_id)

        # Skip tool call notifications when CCBOT_SHOW_TOOL_CALLS=false
        if not config.show_tool_calls and msg.content_type in (
            "tool_use",
            "tool_result",
        ):
            continue

        # Markdown tables become native Telegram tables (Bot API 10.1, PNG
        # fallback). Assistant prose is split at each table so the table stays
        # where it was written: prose → table → prose, each its own message.
        # Other content keeps tables trailing after the text. Tool calls and
        # thinking keep theirs inline, in the collapsed quote — a message per
        # table isn't worth its request there. Only complete messages get this
        # treatment — partial streams may have unfinished syntax.
        text_for_parts = msg.text
        tables: list[ParsedTable] = []
        segments: list[str | ParsedTable] = []
        if msg.is_complete and msg.content_type not in (
            "notification",
            "thinking",
            "tool_use",
            "tool_result",
        ):
            if msg.content_type == "text" and msg.role == "assistant":
                segments = split_text_by_tables(msg.text)
                if not any(isinstance(seg, tuple) for seg in segments):
                    segments = []
            else:
                stripped, tables = extract_markdown_tables(msg.text)
                if tables:
                    text_for_parts = stripped

        if msg.is_complete and segments:
            for seg in segments:
                if isinstance(seg, tuple):
                    await enqueue_table_message(
                        bot,
                        user_id,
                        wid,
                        seg,
                        thread_id,
                        ticket=msg.ticket,
                        read_at=read_at,
                    )
                    continue
                await enqueue_content_message(
                    bot=bot,
                    user_id=user_id,
                    window_id=wid,
                    parts=build_response_parts(
                        seg, msg.is_complete, msg.content_type, msg.role
                    ),
                    tool_use_id=msg.tool_use_id,
                    content_type=msg.content_type,
                    text=seg,
                    thread_id=thread_id,
                    ticket=msg.ticket,
                    read_at=read_at,
                )
        elif msg.is_complete:
            parts = build_response_parts(
                text_for_parts,
                msg.is_complete,
                msg.content_type,
                msg.role,
            )
            await enqueue_content_message(
                bot=bot,
                user_id=user_id,
                window_id=wid,
                parts=parts,
                tool_use_id=msg.tool_use_id,
                content_type=msg.content_type,
                text=msg.text,
                thread_id=thread_id,
                image_data=list(msg.image_data) if msg.image_data else None,
                tables=tables or None,
                ticket=msg.ticket,
                read_at=read_at,
            )

        if msg.is_complete:
            if speak:
                await enqueue_voice_message(
                    bot, user_id, wid, msg.text, thread_id, read_at=read_at
                )

            # Update user's read offset to current file position
            # This marks these messages as "read" for this user
            session_file = (
                None if msg.agent_id else session_manager.session_file_for_window(wid)
            )
            if session_file:
                try:
                    file_size = session_file.stat().st_size
                    session_manager.update_user_window_offset(user_id, wid, file_size)
                except OSError:
                    pass


# --- App lifecycle ---


async def _revive_topics(dead: list[DeadBinding]) -> None:
    """Resume each dead topic's session in a new window and bind it there.

    The tmux server died (reboot, logout) and took every window along, but
    the transcripts survive: `claude --resume` in the same cwd picks the
    conversation up, without replaying it to Telegram. All windows are created
    and bound first, so the topics work right away; the SessionStart hooks
    are then awaited together.
    """
    started: list[tuple[str, str | None, str]] = []
    for d in dead:
        file_path = session_manager._locate_session_file(
            d.session_id, d.cwd, provider=d.provider
        )
        if file_path is None:
            logger.warning(
                "Not resuming topic %d: transcript of %s not found",
                d.thread_id,
                d.session_id,
            )
            continue
        success, message, _, wid, target_sid = await _launch_session_window(
            d.cwd,
            resume_session_id=d.session_id,
            resume_file_path=str(file_path),
            provider=d.provider,
        )
        if not success:
            logger.warning("Not resuming topic %d: %s", d.thread_id, message)
            continue
        await tmux_manager.rename_window(wid, d.window_name)
        session_manager.get_window_state(wid).window_name = d.window_name
        session_manager.bind_thread(
            d.user_id, d.thread_id, wid, window_name=d.window_name
        )
        logger.info(
            "Resumed topic %d (%s, provider=%s) in %s: session %s",
            d.thread_id,
            d.window_name,
            d.provider,
            wid,
            d.session_id,
        )
        started.append((wid, target_sid, d.provider))
    await asyncio.gather(
        *(
            _await_session_start(wid, sid, resumed=True, provider=prov)
            for wid, sid, prov in started
        )
    )


async def _start_subagent_bot(app: Application) -> None:
    """Start the subagent bot, after checking it can show the subagent topics.

    Raises SubagentBotError when it can't: a refused token, Threaded Mode off,
    or a user who never started it (a bot can't open a chat itself).
    """
    try:
        await app.initialize()
    except TelegramError as e:
        raise SubagentBotError(
            f"TELEGRAM_SUBAGENT_BOT_TOKEN was refused by Telegram: {e}"
        ) from e
    username = app.bot.username
    if not app.bot.bot.has_topics_enabled:
        raise SubagentBotError(
            f"Turn on Threaded Mode for the subagent bot @{username} "
            "(@BotFather > Open App > the bot > Settings > Bot Settings)"
        )
    for user_id in sorted(config.allowed_users):
        try:
            await app.bot.get_chat(user_id)
        except TelegramError as e:
            raise SubagentBotError(
                f"User {user_id} has to send /start to the subagent bot "
                f"@{username} first ({e})"
            ) from e
    await app.start()
    if app.updater:
        await app.updater.start_polling(allowed_updates=["message"])
    logger.info("Subagent bot @%s started", username)


async def _stop_subagent_bot(app: Application) -> None:
    if app.updater and app.updater.running:
        await app.updater.stop()
    if app.running:
        await app.stop()
    await app.shutdown()


async def post_init(application: Application) -> None:
    global session_monitor, _status_poll_task, _revive_task

    assert _subagent_app is not None, "create_bot builds the subagent bot"
    await _start_subagent_bot(_subagent_app)
    subagent_bot = _subagent_app.bot

    await application.bot.delete_my_commands()

    bot_commands = [
        BotCommand("start", "Show welcome message"),
        BotCommand("history", "Message history for this topic"),
        BotCommand("screenshot", "Terminal screenshot with control keys"),
        BotCommand("esc", "Send Escape to interrupt Claude"),
        BotCommand("btw", "Side question, answered from the session"),
        BotCommand("kill", "Kill session and delete topic"),
        BotCommand("unbind", "Unbind topic from session (keeps window running)"),
        BotCommand("usage", "Show Claude Code usage remaining"),
        BotCommand("fork", "Fork session into a new topic: /fork <name>, task below"),
    ]
    # Add Claude Code slash commands
    for cmd_name, desc in CC_COMMANDS.items():
        bot_commands.append(BotCommand(cmd_name, desc))

    await application.bot.set_my_commands(bot_commands)

    # Re-resolve stale window IDs from persisted state against live tmux windows
    dead_bindings = await session_manager.resolve_stale_ids()

    monitor = SessionMonitor()

    async def message_callback(msg: NewMessage) -> None:
        await handle_new_message(msg, application.bot, subagent_bot)

    monitor.set_message_callback(message_callback)

    async def rename_callback(session_id: str, title: str) -> None:
        await handle_session_renamed(session_id, title, application.bot)

    monitor.set_rename_callback(rename_callback)
    monitor.start()
    session_monitor = monitor
    logger.info("Session monitor started")

    # Topics whose window died with the tmux server get their session back
    if dead_bindings:
        _revive_task = asyncio.create_task(_revive_topics(dead_bindings))

    # Start status polling task
    _status_poll_task = asyncio.create_task(
        status_poll_loop(application.bot, subagent_bot)
    )
    logger.info("Status polling task started")


async def post_shutdown(application: Application) -> None:
    global _status_poll_task

    # Stop status polling
    if _status_poll_task:
        _status_poll_task.cancel()
        try:
            await _status_poll_task
        except asyncio.CancelledError:
            pass
        _status_poll_task = None

    for task in list(_btw_tasks):
        task.cancel()
    if _btw_tasks:
        await asyncio.gather(*_btw_tasks, return_exceptions=True)
        _btw_tasks.clear()
        logger.info("Status polling stopped")

    # Stop all queue workers
    await shutdown_workers()

    if session_monitor:
        session_monitor.stop()
        logger.info("Session monitor stopped")

    await close_transcribe_client()
    await close_tts_client()

    # Last: the queue workers and the poller above send with it
    if _subagent_app is not None:
        await _stop_subagent_bot(_subagent_app)
        logger.info("Subagent bot stopped")


def flood_message(application: Application) -> str | None:
    """Why Telegram's flood control stopped ccbot, if it did (either bot)."""
    for app in (application, _subagent_app):
        limiter = app.bot.rate_limiter if app is not None else None
        message = getattr(limiter, "flood_message", None)
        if message:
            return message
    return None


def create_bot() -> Application:
    global _subagent_app

    # At most 15 requests in any 30s and 20 in any 60s across the whole bot
    # (every topic lives in one private chat); a 429 stops ccbot instead of
    # being retried.
    rate_limiter = TelegramRateLimiter()
    application = (
        Application.builder()
        .token(config.telegram_bot_token)
        .rate_limiter(rate_limiter)
        # Each poll is logged; PTB's default for getUpdates is one connection
        .get_updates_request(PollLogRequest(connection_pool_size=1))
        .post_init(post_init)
        .post_shutdown(post_shutdown)
        .build()
    )
    rate_limiter.on_flood = application.stop_running

    # The subagent bot has limits of its own (Telegram counts per bot); a 429
    # there stops ccbot just the same
    subagent_limiter = TelegramRateLimiter(name="subagent")
    _subagent_app = (
        Application.builder()
        .token(config.subagent_bot_token)
        .rate_limiter(subagent_limiter)
        .build()
    )
    subagent_limiter.on_flood = application.stop_running
    _subagent_app.bot_data["main_bot"] = application.bot
    _subagent_app.add_handler(
        MessageHandler(~filters.StatusUpdate.ALL, subagent_bot_message_handler)
    )

    # Before every other handler: when each update was sent, how late it is
    application.add_handler(TypeHandler(Update, log_update_delay), group=-1)
    application.add_handler(CommandHandler("start", start_command))
    application.add_handler(CommandHandler("history", history_command))
    application.add_handler(CommandHandler("screenshot", screenshot_command))
    application.add_handler(CommandHandler("esc", esc_command))
    application.add_handler(CommandHandler("btw", btw_command))
    application.add_handler(CommandHandler("unbind", unbind_command))
    application.add_handler(CommandHandler("usage", usage_command))
    application.add_handler(CommandHandler("fork", fork_command))
    application.add_handler(CallbackQueryHandler(callback_handler))
    # Topic closed event — auto-kill associated window
    application.add_handler(
        MessageHandler(
            filters.StatusUpdate.FORUM_TOPIC_CLOSED,
            topic_closed_handler,
        )
    )
    # Topic edited event — sync renamed topic to tmux window
    application.add_handler(
        MessageHandler(
            filters.StatusUpdate.FORUM_TOPIC_EDITED,
            topic_edited_handler,
        )
    )
    # Forward any other /command to Claude Code
    application.add_handler(MessageHandler(filters.COMMAND, forward_command_handler))
    application.add_handler(
        MessageHandler(filters.TEXT & ~filters.COMMAND, text_handler)
    )
    # Photos and files: download and forward file path to Claude Code
    application.add_handler(MessageHandler(filters.PHOTO, photo_handler))
    application.add_handler(MessageHandler(filters.Document.ALL, document_handler))
    # Voice: transcribe via OpenAI and forward text to Claude Code
    application.add_handler(MessageHandler(filters.VOICE, voice_handler))
    # Catch-all: non-text content (stickers, video, etc.)
    application.add_handler(
        MessageHandler(
            ~filters.COMMAND & ~filters.TEXT & ~filters.StatusUpdate.ALL,
            unsupported_content_handler,
        )
    )

    return application
