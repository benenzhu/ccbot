"""Safe message sending helpers with MarkdownV2 fallback.

Provides utility functions for sending Telegram messages with automatic
format conversion and fallback to plain text on failure.

Uses telegramify-markdown for MarkdownV2 formatting.

Functions:
  - send_with_fallback: Send with formatting → plain text fallback
  - send_photo: Photo sending (single or media group)
  - send_rich_markdown: Bot API 10.1 sendRichMessage (native tables etc.)
  - safe_reply: Reply with formatting, fallback to plain text
  - safe_edit: Edit message with formatting, fallback to plain text
  - safe_send: Send message with formatting, fallback to plain text
  - is_topic_gone: Topics a send found deleted (Telegram sends no update)

Rate limiting is handled globally by TelegramRateLimiter on the Application.
Transient failures (RetryAfter, timeouts, network errors — see
is_transient_error) are re-raised from the queue-facing paths
(send_with_fallback(raise_transient=True), send_photo, send_rich_markdown) so
the queue worker can retry instead of losing the message. Only permanent
failures (bad request, forbidden, ...) fall back to plain text or give up.
"""

import io
import logging
from typing import Any

from telegram import Bot, InputMediaPhoto, LinkPreviewOptions, Message
from telegram.error import BadRequest, NetworkError, RetryAfter

from ..markdown_v2 import convert_markdown
from ..transcript_parser import TranscriptParser

logger = logging.getLogger(__name__)


def strip_sentinels(text: str) -> str:
    """Strip expandable quote sentinel markers for plain text fallback."""
    for s in (
        TranscriptParser.EXPANDABLE_QUOTE_START,
        TranscriptParser.EXPANDABLE_QUOTE_END,
    ):
        text = text.replace(s, "")
    return text


def _ensure_formatted(text: str) -> str:
    """Convert markdown to MarkdownV2."""
    return convert_markdown(text)


PARSE_MODE = "MarkdownV2"


def is_transient_error(error: BaseException) -> bool:
    """True for failures worth retrying: rate limits and network trouble.

    BadRequest subclasses NetworkError in python-telegram-bot but means the
    request itself is wrong, so retrying it unchanged can never succeed.
    """
    if isinstance(error, RetryAfter):
        return True
    if isinstance(error, BadRequest):
        return False
    return isinstance(error, NetworkError)  # includes TimedOut


# Telegram sends no update when a topic is deleted; the first message sent to
# it fails with one of these instead. Topics seen failing this way are kept
# here (bot_id, chat_id, thread_id) until the status poller cleans up their
# binding. The bot is part of the key: both bots' chats with a user have the
# user's id as chat_id, and their topic ids may coincide.
_TOPIC_GONE_MARKERS = ("message thread not found", "topic_id_invalid", "topic_deleted")
_gone_topics: set[tuple[int, int, int]] = set()


def is_topic_gone_error(error: BaseException) -> bool:
    """True when a send failed because its forum topic no longer exists."""
    text = str(error).lower()
    return isinstance(error, BadRequest) and any(
        marker in text for marker in _TOPIC_GONE_MARKERS
    )


def is_topic_gone(bot: Bot, chat_id: int, thread_id: int | None) -> bool:
    """True once a send by bot to this topic has failed with a topic-gone error."""
    return thread_id is not None and (bot.id, chat_id, thread_id) in _gone_topics


def _mark_topic_gone(
    bot: Bot, chat_id: int, thread_id: int | None, error: Exception
) -> None:
    if thread_id is None or (bot.id, chat_id, thread_id) in _gone_topics:
        return
    _gone_topics.add((bot.id, chat_id, thread_id))
    logger.warning("Topic %d in chat %d is gone: %s", thread_id, chat_id, error)


# Disable link previews in all messages to reduce visual noise
NO_LINK_PREVIEW = LinkPreviewOptions(is_disabled=True)


async def send_with_fallback(
    bot: Bot,
    chat_id: int,
    text: str,
    *,
    raise_transient: bool = False,
    **kwargs: Any,
) -> Message | None:
    """Send message with MarkdownV2, falling back to plain text on failure.

    Returns the sent Message on success, None on failure.
    RetryAfter is always re-raised for caller handling. With
    raise_transient=True (queue worker) so is every transient error, so a
    network blip leads to a retry instead of a lost message.
    """

    def must_raise(error: Exception) -> bool:
        if isinstance(error, RetryAfter):
            return True
        return raise_transient and is_transient_error(error)

    kwargs.setdefault("link_preview_options", NO_LINK_PREVIEW)
    try:
        return await bot.send_message(
            chat_id=chat_id,
            text=_ensure_formatted(text),
            parse_mode=PARSE_MODE,
            **kwargs,
        )
    except Exception as e:
        if must_raise(e):
            raise
        if is_topic_gone_error(e):
            # Plain text can't reach a deleted topic either
            _mark_topic_gone(bot, chat_id, kwargs.get("message_thread_id"), e)
            return None
        try:
            return await bot.send_message(
                chat_id=chat_id, text=strip_sentinels(text), **kwargs
            )
        except Exception as e:
            if must_raise(e):
                raise
            if is_topic_gone_error(e):
                _mark_topic_gone(bot, chat_id, kwargs.get("message_thread_id"), e)
                return None
            logger.error(f"Failed to send message to {chat_id}: {e}")
            return None


async def send_photo(
    bot: Bot,
    chat_id: int,
    image_data: list[tuple[str, bytes]],
    **kwargs: Any,
) -> None:
    """Send photo(s) to chat. Sends as media group if multiple images.

    Rate limiting is handled globally by TelegramRateLimiter on the Application.

    Args:
        bot: Telegram Bot instance
        chat_id: Target chat ID
        image_data: List of (media_type, raw_bytes) tuples
        **kwargs: Extra kwargs passed to send_photo/send_media_group
    """
    if not image_data:
        return
    try:
        if len(image_data) == 1:
            _media_type, raw_bytes = image_data[0]
            await bot.send_photo(
                chat_id=chat_id,
                photo=io.BytesIO(raw_bytes),
                **kwargs,
            )
        else:
            media = [
                InputMediaPhoto(media=io.BytesIO(raw_bytes))
                for _media_type, raw_bytes in image_data
            ]
            await bot.send_media_group(
                chat_id=chat_id,
                media=media,
                **kwargs,
            )
    except Exception as e:
        if is_transient_error(e):
            raise
        logger.error("Failed to send photo to %d: %s", chat_id, e)


async def send_rich_markdown(
    bot: Bot,
    chat_id: int,
    markdown: str,
    **kwargs: Any,
) -> bool:
    """Send a rich message (Bot API 10.1) from rich-Markdown source.

    python-telegram-bot has no wrapper for sendRichMessage yet, so this goes
    through Bot.do_api_request, which still passes ExtBot's rate limiter.
    Rich Markdown is GitHub-flavored: pipe tables render as native tables.

    Returns True on success, False on permanent failure (caller falls back
    to PNG). Transient errors are re-raised so the caller can retry.
    """
    api_kwargs: dict[str, Any] = {
        "chat_id": chat_id,
        "rich_message": {"markdown": markdown},
        **kwargs,
    }
    try:
        await bot.do_api_request("sendRichMessage", api_kwargs=api_kwargs)
        return True
    except Exception as e:
        if is_transient_error(e):
            raise
        logger.warning("Failed to send rich message to %d: %s", chat_id, e)
        return False


async def safe_reply(message: Message, text: str, **kwargs: Any) -> Message:
    """Reply with formatting, falling back to plain text on failure."""
    kwargs.setdefault("link_preview_options", NO_LINK_PREVIEW)
    try:
        return await message.reply_text(
            _ensure_formatted(text),
            parse_mode=PARSE_MODE,
            **kwargs,
        )
    except RetryAfter:
        raise
    except Exception:
        try:
            return await message.reply_text(strip_sentinels(text), **kwargs)
        except RetryAfter:
            raise
        except Exception as e:
            logger.error(f"Failed to reply: {e}")
            raise


async def safe_edit(target: Any, text: str, **kwargs: Any) -> None:
    """Edit message with formatting, falling back to plain text on failure."""
    kwargs.setdefault("link_preview_options", NO_LINK_PREVIEW)
    try:
        await target.edit_message_text(
            _ensure_formatted(text),
            parse_mode=PARSE_MODE,
            **kwargs,
        )
    except RetryAfter:
        raise
    except Exception:
        try:
            await target.edit_message_text(strip_sentinels(text), **kwargs)
        except RetryAfter:
            raise
        except Exception as e:
            logger.error("Failed to edit message: %s", e)


async def safe_send(
    bot: Bot,
    chat_id: int,
    text: str,
    message_thread_id: int | None = None,
    **kwargs: Any,
) -> None:
    """Send message with formatting, falling back to plain text on failure."""
    kwargs.setdefault("link_preview_options", NO_LINK_PREVIEW)
    if message_thread_id is not None:
        kwargs.setdefault("message_thread_id", message_thread_id)
    try:
        await bot.send_message(
            chat_id=chat_id,
            text=_ensure_formatted(text),
            parse_mode=PARSE_MODE,
            **kwargs,
        )
    except RetryAfter:
        raise
    except Exception:
        try:
            await bot.send_message(
                chat_id=chat_id, text=strip_sentinels(text), **kwargs
            )
        except RetryAfter:
            raise
        except Exception as e:
            logger.error(f"Failed to send message to {chat_id}: {e}")
