"""Per-request Telegram API log — one line for every Bot API call that goes out.

Content, status edits, deletes and command replies all share the bot-wide
rate limit (rate_limit.py); this log shows where the quota goes.

Key components:
  - log_request: called by the rate limiter once a request finishes; logs the
    method, the bot (bot=subagent; absent for the main bot), chat, topic,
    message id, the time spent waiting for a rate-limit
    slot, the time Telegram took, and a preview of the text. Requests
    carrying Claude output also log lag: seconds from the bot reading the
    entry from the JSONL to Telegram accepting the request — the bot's own
    delay (queue, rate limit, sending), not Claude's: Claude Code can write
    an entry well after its timestamp (a thinking block waits for the tool
    call after it).
  - PollLogRequest: getUpdates bypasses the rate limiter, so its own HTTP
    request logs each poll ("poll getUpdates ...": the offset asked for, how
    long Telegram held the long poll, the update ids it returned). With the
    update log in bot.py this tells a late delivery by Telegram from ccbot
    not polling. The "poll" prefix keeps these out of api_log.py's report.
  - request_purpose: context manager labelling the requests made inside it
    (e.g. "status", "tool_use") and when the bot read their source; the
    queue worker sets it per task.

scripts/api_log.py turns these lines into a readable timeline.
"""

import json
import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from telegram.request import BaseRequest, HTTPXRequest, RequestData

logger = logging.getLogger(__name__)

# Characters of message text kept in each log line
TEXT_PREVIEW_CHARS = 200

_purpose: ContextVar[str] = ContextVar("ccbot_request_purpose", default="-")
_read_at: ContextVar[float | None] = ContextVar("ccbot_request_read_at", default=None)


@contextmanager
def request_purpose(label: str, read_at: float | None = None) -> Iterator[None]:
    """Label every Bot API request made inside this block (per asyncio task).

    read_at is when the bot read the message these requests deliver from the
    JSONL (epoch seconds); requests made inside get logged with their lag.
    """
    purpose_token = _purpose.set(label)
    read_token = _read_at.set(read_at)
    try:
        yield
    finally:
        _read_at.reset(read_token)
        _purpose.reset(purpose_token)


def _text_of(data: dict[str, Any]) -> str | None:
    """The human-readable payload of a request, if it has one."""
    for key in ("text", "caption", "action"):
        value = data.get(key)
        if isinstance(value, str):
            return value
    rich = data.get("rich_message")
    if isinstance(rich, dict) and isinstance(rich.get("markdown"), str):
        return rich["markdown"]
    return None


def _format_line(
    endpoint: str,
    data: dict[str, Any],
    result: Any,
    wait: float,
    took: float,
    error: BaseException | None,
    bot: str = "",
) -> str:
    fields = [f"api {endpoint}", f"purpose={_purpose.get()}"]
    if bot:
        fields.append(f"bot={bot}")
    fields.append(f"chat={data.get('chat_id', '-')}")
    fields.append(f"thread={data.get('message_thread_id', '-')}")
    msg_id = data.get("message_id")
    if msg_id is None and isinstance(result, dict):
        msg_id = result.get("message_id")
    fields.append(f"msg={msg_id if msg_id is not None else '-'}")
    fields.append(f"wait={wait:.2f}")
    fields.append(f"took={took:.2f}")
    read_at = _read_at.get()
    if read_at is not None:
        fields.append(f"lag={time.time() - read_at:.2f}")
    text = _text_of(data)
    if text is not None:
        fields.append(f"len={len(text)}")
    if error is not None:
        fields.append(f"error={json.dumps(str(error), ensure_ascii=False)}")
    if text is not None:
        preview = json.dumps(text[:TEXT_PREVIEW_CHARS], ensure_ascii=False)
        fields.append(f"text={preview}")
    return " ".join(fields)


def log_request(
    endpoint: str,
    data: dict[str, Any],
    result: Any,
    wait: float,
    took: float,
    error: BaseException | None,
    bot: str = "",
) -> None:
    """Log one finished request (wait: for a rate-limit slot; took: Telegram).

    bot names the bot that sent it; "" for the main bot.
    """
    logger.info(_format_line(endpoint, data, result, wait, took, error, bot))


def _format_poll(
    params: dict[str, Any],
    took: float,
    payload: bytes | None = None,
    error: BaseException | None = None,
) -> str:
    fields = [
        "poll getUpdates",
        f"offset={params.get('offset', '-')}",
        f"timeout={params.get('timeout', '-')}",
    ]
    if payload is not None:
        try:
            ids = [update["update_id"] for update in json.loads(payload)["result"]]
        except (ValueError, KeyError, TypeError):
            fields.append("got=?")
        else:
            fields.append(f"got={len(ids)}")
            if ids:
                fields.append(f"ids={ids[0]}-{ids[-1]}")
    fields.append(f"took={took:.2f}")
    if error is not None:
        fields.append(f"error={json.dumps(str(error) or type(error).__name__)}")
    return " ".join(fields)


class PollLogRequest(HTTPXRequest):
    """The getUpdates HTTP request, logging each poll when it returns."""

    async def do_request(
        self,
        url: str,
        method: str,
        request_data: RequestData | None = None,
        read_timeout: Any = BaseRequest.DEFAULT_NONE,
        write_timeout: Any = BaseRequest.DEFAULT_NONE,
        connect_timeout: Any = BaseRequest.DEFAULT_NONE,
        pool_timeout: Any = BaseRequest.DEFAULT_NONE,
    ) -> tuple[int, bytes]:
        params = request_data.parameters if request_data else {}
        started = time.monotonic()
        try:
            code, payload = await super().do_request(
                url,
                method,
                request_data,
                read_timeout,
                write_timeout,
                connect_timeout,
                pool_timeout,
            )
        except BaseException as e:
            logger.info(_format_poll(params, time.monotonic() - started, error=e))
            raise
        logger.info(_format_poll(params, time.monotonic() - started, payload))
        return code, payload
