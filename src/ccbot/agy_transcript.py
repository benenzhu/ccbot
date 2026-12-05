"""JSONL transcript parser and session discovery for Antigravity CLI (agy).

Parses Antigravity CLI's ``transcript_full.jsonl`` (and ``transcript.jsonl``
fallback) into the same ``ParsedEntry`` objects produced by ``TranscriptParser``
so ``SessionMonitor`` and ``SessionManager`` can share downstream routing,
message merging, tool-call folding, and history pagination.

Transcript layout:
  - ``<AGY_DATA_DIR>/brain/<conversation-id>/.system_generated/logs/transcript_full.jsonl``
  - ``<AGY_DATA_DIR>/cache/conversation_metadata.json`` (titles, workspaces, step counts)
  - ``<AGY_DATA_DIR>/cache/last_conversations.json`` (cwd -> last conversation ID)

Key components:
  - AgyTranscriptParser: parse_entries() with FIFO tool_use <-> GENERIC pairing
  - agy_transcript_path(): locate a conversation's transcript file
  - list_agy_sessions_for_directory(): list resumable agy sessions for a workspace
  - get_agy_session(): build session metadata for a specific conversation ID
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from .config import config
from .transcript_parser import ParsedEntry, PendingToolInfo, TranscriptParser

logger = logging.getLogger(__name__)

_RE_USER_REQUEST = re.compile(r"<USER_REQUEST>\s*(.*?)\s*</USER_REQUEST>", re.DOTALL)
_RE_SUBAGENT_MSG = re.compile(
    r"\[Message\][^\n]*?\bsender=[^\s]+[^\n]*?\bcontent=(.*)",
    re.DOTALL,
)
_RE_STRIP_BLOCKS = re.compile(
    r"<(?:ADDITIONAL_METADATA|USER_SETTINGS_CHANGE|SYSTEM_MESSAGE)>.*?</(?:ADDITIONAL_METADATA|USER_SETTINGS_CHANGE|SYSTEM_MESSAGE)>",
    re.DOTALL,
)
_RE_TIMESTAMP_HEADER = re.compile(r"^(?:Created At|Completed At):[^\n]*\n+")


@dataclass
class AgySessionMeta:
    """Lightweight metadata for one Antigravity CLI conversation."""

    session_id: str
    summary: str
    message_count: int
    file_path: str
    custom_title: str = ""
    mtime: float = 0.0


@dataclass
class AgySubagentInfo:
    """Metadata for one Antigravity CLI subagent conversation."""

    conversation_id: str
    parent_conversation_id: str
    agent_name: str = ""
    title: str = ""


def _decode_workspace_uri(raw: str) -> str | None:
    """Decode a workspace path or ``file://`` URI to a normalized absolute path."""
    candidate = raw.strip()
    if candidate.startswith("file://"):
        parsed = urlparse(candidate)
        if parsed.scheme != "file" or parsed.netloc not in ("", "localhost"):
            return None
        candidate = unquote(parsed.path)
    if not candidate.startswith("/"):
        return None
    try:
        return str(Path(candidate).expanduser().resolve())
    except (OSError, ValueError):
        return candidate.rstrip("/") or "/"


def agy_transcript_path(
    session_id: str,
    brain_path: Path | None = None,
) -> Path | None:
    """Return the preferred transcript path for an agy conversation, if it exists.

    Prefers ``transcript_full.jsonl`` (untruncated) over ``transcript.jsonl``.
    """
    if not session_id:
        return None
    root = brain_path if brain_path is not None else config.agy_brain_path
    logs_dir = root / session_id / ".system_generated" / "logs"
    full = logs_dir / "transcript_full.jsonl"
    if full.is_file():
        return full
    compact = logs_dir / "transcript.jsonl"
    if compact.is_file():
        return compact
    return None


def agy_summaries_db_mtime(data_dir: Path | None = None) -> tuple[float, float]:
    """Return ``(db_mtime, wal_mtime)`` for agy's ``conversation_summaries.db``.

    SQLite in WAL mode appends updates to ``-wal`` before checkpointing to the
    main DB file, so checking both mtimes detects `/rename` writes reliably.
    """
    root = data_dir if data_dir is not None else config.agy_data_dir
    db_path = root / "conversation_summaries.db"
    wal_path = root / "conversation_summaries.db-wal"
    try:
        db_mtime = db_path.stat().st_mtime
    except OSError:
        db_mtime = 0.0
    try:
        wal_mtime = wal_path.stat().st_mtime
    except OSError:
        wal_mtime = 0.0
    return db_mtime, wal_mtime


def read_agy_titles(data_dir: Path | None = None) -> dict[str, str]:
    """Read ``{conversation_id: title}`` from agy's ``conversation_summaries.db``.

    agy writes `/rename` updates to SQLite immediately while ``cache/conversation_metadata.json``
    can lag behind. Opens the DB read-only and returns ``{}`` on any I/O or SQL error.
    """
    root = data_dir if data_dir is not None else config.agy_data_dir
    db_path = root / "conversation_summaries.db"
    if not db_path.is_file():
        return {}
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=1.0)
        try:
            rows = conn.execute(
                "SELECT conversation_id, title FROM conversation_summaries WHERE title != ''"
            ).fetchall()
        finally:
            conn.close()
    except (sqlite3.Error, OSError):
        return {}
    return {
        str(cid): str(title).strip()
        for cid, title in rows
        if isinstance(cid, str) and isinstance(title, str) and title.strip()
    }


def read_agy_subagents(
    data_dir: Path | None = None,
) -> dict[str, list[AgySubagentInfo]]:
    """Read ``{parent_conversation_id: [AgySubagentInfo, ...]}`` from SQLite.

    Reads ``conversation_summaries.db`` read-only, returning all subagent
    conversations that have a non-empty ``parent_conversation_id``.
    """
    root = data_dir if data_dir is not None else config.agy_data_dir
    db_path = root / "conversation_summaries.db"
    if not db_path.is_file():
        return {}
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=1.0)
        try:
            rows = conn.execute(
                "SELECT conversation_id, parent_conversation_id, agent_name, title "
                "FROM conversation_summaries "
                "WHERE parent_conversation_id != '' "
                "ORDER BY last_modified_time ASC"
            ).fetchall()
        finally:
            conn.close()
    except (sqlite3.Error, OSError):
        return {}
    grouped: dict[str, list[AgySubagentInfo]] = {}
    for cid, parent_id, agent_name, title in rows:
        if not isinstance(cid, str) or not isinstance(parent_id, str):
            continue
        cid_s = cid.strip()
        parent_s = parent_id.strip()
        if not cid_s or not parent_s:
            continue
        grouped.setdefault(parent_s, []).append(
            AgySubagentInfo(
                conversation_id=cid_s,
                parent_conversation_id=parent_s,
                agent_name=str(agent_name or "").strip(),
                title=str(title or "").strip(),
            )
        )
    return grouped


def read_agy_parent_map(data_dir: Path | None = None) -> dict[str, str]:
    """Return ``{subagent_conversation_id: parent_conversation_id}`` from SQLite."""
    by_parent = read_agy_subagents(data_dir=data_dir)
    return {
        sub.conversation_id: parent_id
        for parent_id, subs in by_parent.items()
        for sub in subs
    }


def _read_metadata_conversations(data_dir: Path) -> dict[str, dict[str, Any]]:
    meta_file = data_dir / "cache" / "conversation_metadata.json"
    try:
        payload = json.loads(meta_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError):
        return {}
    if not isinstance(payload, dict):
        return {}
    convs = payload.get("conversations")
    return convs if isinstance(convs, dict) else {}


def _read_last_conversations(data_dir: Path) -> dict[str, str]:
    cache_file = data_dir / "cache" / "last_conversations.json"
    try:
        payload = json.loads(cache_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError):
        return {}
    if not isinstance(payload, dict):
        return {}
    result: dict[str, str] = {}
    for raw_cwd, sid in payload.items():
        if not isinstance(raw_cwd, str) or not isinstance(sid, str):
            continue
        norm = _decode_workspace_uri(raw_cwd)
        if norm:
            result[norm] = sid
    return result


def get_agy_session(
    session_id: str,
    cwd: str = "",
    *,
    data_dir: Path | None = None,
) -> AgySessionMeta | None:
    """Look up metadata and transcript path for one agy conversation."""
    _ = cwd
    root = data_dir if data_dir is not None else config.agy_data_dir
    transcript = agy_transcript_path(session_id, brain_path=root / "brain")
    if transcript is None:
        return None
    try:
        mtime = transcript.stat().st_mtime
    except OSError:
        mtime = 0.0

    convs = _read_metadata_conversations(root)
    entry = convs.get(session_id)
    summary_obj = entry.get("summary", {}) if isinstance(entry, dict) else {}
    if not isinstance(summary_obj, dict):
        summary_obj = {}

    db_title = read_agy_titles(root).get(session_id, "")
    title = db_title or str(summary_obj.get("Title") or "").strip()
    preview = str(summary_obj.get("Preview") or "").strip()
    num_steps = summary_obj.get("NumSteps")
    if not isinstance(num_steps, int) or num_steps <= 0:
        try:
            num_steps = sum(1 for _ in transcript.open("rb"))
        except OSError:
            num_steps = 0

    summary = preview[:50] if preview else (title or session_id[:12])
    return AgySessionMeta(
        session_id=session_id,
        summary=summary,
        message_count=num_steps,
        file_path=str(transcript),
        custom_title=title,
        mtime=mtime,
    )


def list_agy_sessions_for_directory(
    cwd: str,
    *,
    data_dir: Path | None = None,
    limit: int = 10,
) -> list[AgySessionMeta]:
    """List resumable agy conversations whose workspace matches ``cwd``.

    Reads ``conversation_metadata.json`` (skipping internal/subagent sessions)
    and supplements with ``last_conversations.json`` for newly created sessions
    not yet indexed. Sorted by transcript mtime descending.
    """
    root = data_dir if data_dir is not None else config.agy_data_dir
    target_cwd = _decode_workspace_uri(cwd)
    if target_cwd is None:
        return []

    sessions: list[AgySessionMeta] = []
    seen: set[str] = set()

    convs = _read_metadata_conversations(root)
    for sid, entry in convs.items():
        if not isinstance(sid, str) or not isinstance(entry, dict):
            continue
        if entry.get("is_internal"):
            continue
        summary_obj = entry.get("summary")
        if not isinstance(summary_obj, dict) or summary_obj.get("Internal"):
            continue
        uris = summary_obj.get("WorkspaceURIs")
        if not isinstance(uris, list):
            continue
        matched = any(
            isinstance(u, str) and _decode_workspace_uri(u) == target_cwd for u in uris
        )
        if not matched:
            continue
        meta = get_agy_session(sid, cwd, data_dir=root)
        if meta and meta.message_count > 0:
            sessions.append(meta)
            seen.add(sid)

    # Supplement from last_conversations.json if not yet in metadata cache
    last_sid = _read_last_conversations(root).get(target_cwd)
    if last_sid and last_sid not in seen:
        meta = get_agy_session(last_sid, cwd, data_dir=root)
        if meta and meta.message_count > 0:
            sessions.append(meta)

    sessions.sort(key=lambda s: s.mtime, reverse=True)
    return sessions[:limit]


def _maybe_unquote_arg(value: Any) -> Any:
    """Decode double-quoted JSON strings found in compact transcript.jsonl args."""
    if (
        isinstance(value, str)
        and len(value) >= 2
        and value[0] == '"'
        and value[-1] == '"'
    ):
        try:
            decoded = json.loads(value)
            if isinstance(decoded, str):
                return decoded
        except json.JSONDecodeError:
            pass
    return value


def _normalize_args(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {}
    return {str(k): _maybe_unquote_arg(v) for k, v in raw.items()}


def _clean_user_input(content: str) -> str:
    """Extract clean user prompt text from an agy USER_INPUT content string."""
    match = _RE_USER_REQUEST.search(content)
    if match:
        return match.group(1).strip()
    cleaned = _RE_STRIP_BLOCKS.sub("", content)
    return cleaned.strip()


def _strip_result_headers(text: str) -> str:
    """Strip repeated 'Created At:' / 'Completed At:' headers from GENERIC results."""
    return _RE_TIMESTAMP_HEADER.sub("", text).strip()


# Map agy tool names to display names and primary summary arg keys
_AGY_TOOL_DISPLAY: dict[str, tuple[str, tuple[str, ...]]] = {
    "read_file": ("Read", ("Path", "AbsolutePath", "file_path")),
    "edit_file": ("Edit", ("Path", "TargetFile", "file_path")),
    "write_file": ("Write", ("Path", "TargetFile", "file_path")),
    "run_command": ("Bash", ("CommandLine", "toolSummary", "command")),
    "search_web": ("WebSearch", ("query",)),
    "find_by_name": ("Glob", ("Pattern", "SearchDirectory")),
    "grep_search": ("Grep", ("Query", "SearchPath")),
    "list_dir": ("ListDir", ("DirectoryPath",)),
    "invoke_subagent": ("Subagent", ("Role", "TypeName")),
    "manage_task": ("Task", ("Action", "TaskId")),
    "update_steps": ("Steps", ()),
}


def _extract_subagent_system_message(raw: str) -> str:
    """Extract the task/follow-up text from an agy subagent's SYSTEM_MESSAGE."""
    m = _RE_SUBAGENT_MSG.search(raw)
    if not m:
        return ""
    body = m.group(1)
    end_tag = body.rfind("</SYSTEM_MESSAGE>")
    if end_tag != -1:
        body = body[:end_tag]
    return body.strip()


def _extract_media_images(raw_media: Any) -> list[tuple[str, bytes]]:
    """Load local image files referenced in an agy step's ``media`` array."""
    if not isinstance(raw_media, list):
        return []
    images: list[tuple[str, bytes]] = []
    for item in raw_media:
        if not isinstance(item, dict):
            continue
        mime_type = str(item.get("mime_type") or "").strip().lower()
        if not mime_type.startswith("image/"):
            continue
        uri = item.get("uri")
        if not isinstance(uri, str) or not uri.strip():
            continue
        decoded = _decode_workspace_uri(uri)
        if not decoded:
            continue
        try:
            raw_bytes = Path(decoded).read_bytes()
        except OSError:
            continue
        if raw_bytes:
            images.append((mime_type, raw_bytes))
    return images


def _format_token_count(tokens: int) -> str:
    """Format a token count compactly (e.g. 501703 -> '501.7k')."""
    if tokens >= 1000:
        return f"{tokens / 1000:.1f}k"
    return str(tokens)


def _format_checkpoint(data: dict[str, Any]) -> str:
    """Format an agy CHECKPOINT (context compaction) entry as full Markdown."""
    content = data.get("content")
    body = content.strip() if isinstance(content, str) else ""
    if not body:
        return ""
    in_tok = data.get("input_tokens")
    cache_tok = data.get("cache_read_tokens")
    out_tok = data.get("output_tokens")
    before = (in_tok if isinstance(in_tok, int) else 0) + (
        cache_tok if isinstance(cache_tok, int) else 0
    )
    summary_tok = out_tok if isinstance(out_tok, int) else 0
    if before > 0 and summary_tok > 0:
        header = (
            f"🗜️ **Context compacted** "
            f"({_format_token_count(before)} → {_format_token_count(summary_tok)} summary)"
        )
    elif before > 0:
        header = f"🗜️ **Context compacted** ({_format_token_count(before)})"
    else:
        header = "🗜️ **Context compacted**"
    return f"{header}\n\n{body}"


class AgyTranscriptParser:
    """Parser for Antigravity CLI (agy) JSONL transcripts."""

    @staticmethod
    def _display_tool(name: str, args: dict[str, Any]) -> tuple[str, str]:
        """Return (display_name, summary_value) for an agy tool call."""
        spec = _AGY_TOOL_DISPLAY.get(name)
        if spec is not None:
            display_name, keys = spec
            if name == "update_steps":
                steps = args.get("steps")
                if isinstance(steps, list):
                    return display_name, f"{len(steps)} step(s)"
                return display_name, ""
            for k in keys:
                val = args.get(k)
                if isinstance(val, str) and val.strip():
                    return display_name, val
            return display_name, ""

        for val in args.values():
            if isinstance(val, str) and val.strip():
                return name, val
        return name, ""

    @classmethod
    def _format_tool_summary(cls, name: str, args: dict[str, Any]) -> tuple[str, str]:
        """Return (summary_line, full_input) matching TranscriptParser style."""
        display_name, value = cls._display_tool(name, args)
        if not value:
            return f"**{display_name}**", ""
        one_line = " ".join(value.split())
        if len(one_line) > TranscriptParser._MAX_SUMMARY_LENGTH:
            short = one_line[: TranscriptParser._MAX_SUMMARY_LENGTH] + "…"
            full = (
                value[: TranscriptParser._MAX_FULL_INPUT_LENGTH] + "…"
                if len(value) > TranscriptParser._MAX_FULL_INPUT_LENGTH
                else value
            )
            return f"**{display_name}**({short})", full
        return f"**{display_name}**({one_line})", ""

    @classmethod
    def parse_entries(
        cls,
        entries: list[dict[str, Any]],
        pending_tools: dict[str, PendingToolInfo] | None = None,
        *,
        include_subagent_messages: bool = False,
    ) -> tuple[list[ParsedEntry], dict[str, PendingToolInfo]]:
        """Parse a sequence of agy JSONL entries into ``ParsedEntry`` objects.

        Tool pairing uses FIFO matching between ``PLANNER_RESPONSE.tool_calls``
        and subsequent ``GENERIC`` tool result entries because agy transcripts
        do not include per-call IDs on ``GENERIC`` records.
        """
        result: list[ParsedEntry] = []
        _carry_over = pending_tools is not None
        pending: dict[str, PendingToolInfo] = (
            dict(pending_tools) if pending_tools else {}
        )

        for entry_idx, data in enumerate(entries):
            if not isinstance(data, dict):
                continue

            entry_type = str(data.get("type") or "").upper()
            source = str(data.get("source") or "").upper()
            ts = data.get("created_at") or data.get("timestamp")
            entry_ts = ts if isinstance(ts, str) else None
            step_index = data.get("step_index", entry_idx)

            if entry_type == "USER_INPUT":
                if source and source != "USER_EXPLICIT":
                    continue
                raw = data.get("content")
                if not isinstance(raw, str):
                    continue
                clean = _clean_user_input(raw)
                if clean:
                    result.append(
                        ParsedEntry(
                            role="user",
                            text=clean,
                            content_type="text",
                            timestamp=entry_ts,
                            source_index=entry_idx,
                        )
                    )

            elif entry_type == "SYSTEM_MESSAGE" and include_subagent_messages:
                raw = data.get("content")
                if isinstance(raw, str):
                    clean = _extract_subagent_system_message(raw)
                    if clean:
                        result.append(
                            ParsedEntry(
                                role="user",
                                text=clean,
                                content_type="text",
                                timestamp=entry_ts,
                                source_index=entry_idx,
                            )
                        )

            elif entry_type == "PLANNER_RESPONSE":
                thinking = data.get("thinking")
                if isinstance(thinking, str) and thinking.strip():
                    result.append(
                        ParsedEntry(
                            role="assistant",
                            text=TranscriptParser._format_expandable_quote(
                                thinking.strip()
                            ),
                            content_type="thinking",
                            timestamp=entry_ts,
                            source_index=entry_idx,
                        )
                    )

                content = data.get("content")
                if isinstance(content, str) and content.strip():
                    result.append(
                        ParsedEntry(
                            role="assistant",
                            text=content.strip(),
                            content_type="text",
                            timestamp=entry_ts,
                            source_index=entry_idx,
                        )
                    )

                tool_calls = data.get("tool_calls")
                if isinstance(tool_calls, list):
                    for call_idx, call in enumerate(tool_calls):
                        if not isinstance(call, dict):
                            continue
                        raw_name = str(call.get("name") or "unknown")
                        args = _normalize_args(
                            call.get("args")
                            if "args" in call
                            else call.get("input", {})
                        )
                        tool_id = str(call.get("id") or f"agy:{step_index}:{call_idx}")
                        summary, full_input = cls._format_tool_summary(raw_name, args)
                        display_name, _ = cls._display_tool(raw_name, args)
                        input_data = args if raw_name == "edit_file" else None

                        pending[tool_id] = PendingToolInfo(
                            summary=summary,
                            tool_name=display_name,
                            input_data=input_data,
                            full_input=full_input,
                        )
                        result.append(
                            ParsedEntry(
                                role="assistant",
                                text=TranscriptParser._fold_tool_message(
                                    TranscriptParser._with_full_input(
                                        summary, full_input
                                    )
                                ),
                                content_type="tool_use",
                                tool_use_id=tool_id,
                                timestamp=entry_ts,
                                tool_name=display_name,
                                source_index=entry_idx,
                            )
                        )

            elif entry_type == "GENERIC":
                # Tool execution result corresponding to the oldest pending tool call
                tool_id = next(iter(pending), None)
                tool_info = pending.pop(tool_id, None) if tool_id is not None else None

                raw_content = data.get("content")
                result_text = (
                    _strip_result_headers(raw_content)
                    if isinstance(raw_content, str)
                    else ""
                )
                result_images = _extract_media_images(data.get("media"))
                error_str = data.get("error")
                is_error = str(data.get("status") or "").upper() == "ERROR" or (
                    isinstance(error_str, str) and bool(error_str.strip())
                )

                tool_summary = tool_info.summary if tool_info else None
                tool_name = tool_info.tool_name if tool_info else None
                tool_input_data = tool_info.input_data if tool_info else None
                full_input = tool_info.full_input if tool_info else ""

                if is_error:
                    err_text = (
                        error_str.strip()
                        if isinstance(error_str, str) and error_str.strip()
                        else result_text
                    )
                    entry_text = tool_summary or "**Error**"
                    if err_text:
                        first_line = err_text.split("\n")[0]
                        if len(first_line) > 100:
                            first_line = first_line[:100] + "…"
                        entry_text += f"\n  ⎿  Error: {first_line}"
                        if "\n" in err_text:
                            entry_text += (
                                "\n"
                                + TranscriptParser._format_expandable_quote(err_text)
                            )
                    else:
                        entry_text += "\n  ⎿  Error"
                    entry_text = TranscriptParser._fold_tool_message(
                        TranscriptParser._with_full_input(
                            TranscriptParser._inline_stats(entry_text), full_input
                        )
                    )
                    result.append(
                        ParsedEntry(
                            role="assistant",
                            text=entry_text,
                            content_type="tool_result",
                            tool_use_id=tool_id,
                            timestamp=entry_ts,
                            image_data=result_images or None,
                            source_index=entry_idx,
                        )
                    )
                elif tool_summary:
                    entry_text = tool_summary
                    if (
                        tool_name == "Edit"
                        and isinstance(tool_input_data, dict)
                        and tool_input_data.get("Target")
                        and tool_input_data.get("Replacement") is not None
                    ):
                        diff_text = TranscriptParser._format_edit_diff(
                            str(tool_input_data["Target"]),
                            str(tool_input_data["Replacement"]),
                        )
                        if diff_text:
                            added = sum(
                                1
                                for line in diff_text.split("\n")
                                if line.startswith("+") and not line.startswith("+++")
                            )
                            removed = sum(
                                1
                                for line in diff_text.split("\n")
                                if line.startswith("-") and not line.startswith("---")
                            )
                            stats = f"  ⎿  Added {added} lines, removed {removed} lines"
                            entry_text += (
                                "\n"
                                + stats
                                + "\n"
                                + TranscriptParser._format_expandable_quote(diff_text)
                            )
                    elif result_text:
                        entry_text += "\n" + TranscriptParser._format_tool_result_text(
                            result_text, tool_name
                        )
                    entry_text = TranscriptParser._fold_tool_message(
                        TranscriptParser._with_full_input(
                            TranscriptParser._inline_stats(entry_text), full_input
                        )
                    )
                    result.append(
                        ParsedEntry(
                            role="assistant",
                            text=entry_text,
                            content_type="tool_result",
                            tool_use_id=tool_id,
                            timestamp=entry_ts,
                            image_data=result_images or None,
                            source_index=entry_idx,
                        )
                    )
                elif result_text or result_images:
                    result.append(
                        ParsedEntry(
                            role="assistant",
                            text=TranscriptParser._format_tool_result_text(
                                result_text, None
                            )
                            if result_text
                            else "",
                            content_type="tool_result",
                            tool_use_id=tool_id,
                            timestamp=entry_ts,
                            image_data=result_images or None,
                            source_index=entry_idx,
                        )
                    )

            elif entry_type == "CHECKPOINT":
                text = _format_checkpoint(data)
                if text:
                    result.append(
                        ParsedEntry(
                            role="assistant",
                            text=text,
                            content_type="notification",
                            timestamp=entry_ts,
                            source_index=entry_idx,
                        )
                    )

            elif entry_type == "ERROR_MESSAGE":
                err = data.get("error") or data.get("content")
                if isinstance(err, str) and err.strip():
                    result.append(
                        ParsedEntry(
                            role="assistant",
                            text=f"⚠️ {err.strip()}",
                            content_type="text",
                            timestamp=entry_ts,
                            source_index=entry_idx,
                        )
                    )

        remaining_pending = dict(pending)
        if not _carry_over:
            for tool_id, tool_info in pending.items():
                result.append(
                    ParsedEntry(
                        role="assistant",
                        text=tool_info.summary,
                        content_type="tool_use",
                        tool_use_id=tool_id,
                    )
                )

        for entry in result:
            entry.text = entry.text.strip()

        return result, remaining_pending
