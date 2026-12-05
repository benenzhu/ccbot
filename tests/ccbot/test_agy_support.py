"""Tests for Antigravity CLI (agy) coexistence support."""

import io
import json
import shlex
import sys
import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from ccbot import bot, hook
from ccbot.agy_transcript import (
    AgyTranscriptParser,
    agy_transcript_path,
    get_agy_session,
    list_agy_sessions_for_directory,
)
from ccbot.config import config
from ccbot.handlers.callback_data import CB_DIR_CONFIRM, CB_DIR_CONFIRM_AGY
from ccbot.handlers.directory_browser import (
    build_directory_browser,
    build_session_picker,
)
from ccbot.handlers.status_polling import update_status_message
from ccbot.session import ClaudeSession, SessionManager
from ccbot.session_monitor import SessionMonitor
from ccbot.tmux_manager import TmuxManager
from ccbot.transcript_parser import TranscriptParser


def _write_jsonl(path: Path, entries: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for entry in entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")


class TestAgyTranscriptParser:
    def test_cleans_user_input_and_parses_planner_response(self) -> None:
        entries = [
            {
                "step_index": 0,
                "source": "USER_EXPLICIT",
                "type": "USER_INPUT",
                "status": "DONE",
                "created_at": "2026-12-01T02:00:00Z",
                "content": (
                    "<USER_REQUEST>\nFix the bug\n</USER_REQUEST>\n"
                    "<ADDITIONAL_METADATA>\ntime\n</ADDITIONAL_METADATA>\n"
                    "<USER_SETTINGS_CHANGE>\nmodel\n</USER_SETTINGS_CHANGE>"
                ),
            },
            {
                "step_index": 1,
                "source": "MODEL",
                "type": "PLANNER_RESPONSE",
                "status": "DONE",
                "created_at": "2026-12-01T02:00:01Z",
                "thinking": "Let me inspect main.py.",
                "content": "Looking into it now.",
                "tool_calls": [
                    {"name": "read_file", "args": {"Path": "/repo/main.py"}},
                    {
                        "name": "edit_file",
                        "args": {
                            "Path": "/repo/main.py",
                            "Target": "x = 1",
                            "Replacement": "x = 2",
                        },
                    },
                ],
            },
            {
                "step_index": 2,
                "source": "MODEL",
                "type": "GENERIC",
                "status": "DONE",
                "created_at": "2026-12-01T02:00:02Z",
                "content": (
                    "Created At: 2026-12-01T10:00:02+08:00\n"
                    "Completed At: 2026-12-01T10:00:02+08:00\n"
                    "1: x = 1"
                ),
            },
            {
                "step_index": 3,
                "source": "MODEL",
                "type": "GENERIC",
                "status": "DONE",
                "created_at": "2026-12-01T02:00:03Z",
                "content": "Made 1 replacement",
            },
        ]

        parsed, remaining = AgyTranscriptParser.parse_entries(entries)
        assert remaining == {}
        assert [p.content_type for p in parsed] == [
            "text",
            "thinking",
            "text",
            "tool_use",
            "tool_use",
            "tool_result",
            "tool_result",
        ]
        assert parsed[0].role == "user"
        assert parsed[0].text == "Fix the bug"
        assert "Let me inspect main.py." in parsed[1].text
        assert parsed[2].text == "Looking into it now."
        # Tool IDs match FIFO
        assert parsed[3].tool_use_id == "agy:1:0"
        assert parsed[4].tool_use_id == "agy:1:1"
        assert parsed[5].tool_use_id == "agy:1:0"
        assert parsed[6].tool_use_id == "agy:1:1"
        assert "Read(/repo/main.py)" in parsed[5].text
        assert "Created At:" not in parsed[5].text
        # Edit tool result includes unified diff stats
        assert "Added 1 lines, removed 1 lines" in parsed[6].text

    def test_cross_poll_pending_tool_carry_and_error_result(self) -> None:
        batch1 = [
            {
                "step_index": 1,
                "source": "MODEL",
                "type": "PLANNER_RESPONSE",
                "tool_calls": [
                    {"name": "run_command", "args": {"CommandLine": "false"}}
                ],
            }
        ]
        parsed1, pending = AgyTranscriptParser.parse_entries(batch1, pending_tools={})
        assert len(parsed1) == 1
        assert parsed1[0].content_type == "tool_use"
        assert "agy:1:0" in pending

        batch2 = [
            {
                "step_index": 2,
                "source": "MODEL",
                "type": "GENERIC",
                "status": "ERROR",
                "error": "exit status 1",
                "content": "command failed",
            },
            {
                "step_index": 3,
                "source": "SYSTEM",
                "type": "SYSTEM_MESSAGE",
                "content": "internal notice",
            },
            {
                "step_index": 4,
                "source": "SYSTEM",
                "type": "ERROR_MESSAGE",
                "error": "rate limit exceeded",
            },
        ]
        parsed2, remaining = AgyTranscriptParser.parse_entries(
            batch2, pending_tools=pending
        )
        assert remaining == {}
        assert [p.content_type for p in parsed2] == ["tool_result", "text"]
        assert parsed2[0].tool_use_id == "agy:1:0"
        assert "Error: exit status 1" in parsed2[0].text
        assert parsed2[1].text == "⚠️ rate limit exceeded"

    def test_unquotes_compact_transcript_args(self) -> None:
        entries = [
            {
                "step_index": 1,
                "type": "PLANNER_RESPONSE",
                "tool_calls": [
                    {"name": "read_file", "args": {"Path": '"/tmp/foo.py"'}}
                ],
            }
        ]
        parsed, _ = AgyTranscriptParser.parse_entries(entries, pending_tools={})
        assert "Read(/tmp/foo.py)" in parsed[0].text
        assert TranscriptParser.EXPANDABLE_QUOTE_START in parsed[0].text

    def test_parses_checkpoint_compaction_in_full(self) -> None:
        long_body = "# Resuming from a compaction\n\n" + ("details line\n" * 400)
        entries = [
            {
                "step_index": 369,
                "source": "SYSTEM",
                "type": "CHECKPOINT",
                "status": "DONE",
                "created_at": "2026-12-02T06:37:35Z",
                "input_tokens": 7240,
                "cache_read_tokens": 494463,
                "output_tokens": 7596,
                "content": long_body,
            },
            {
                "step_index": 370,
                "source": "SYSTEM",
                "type": "CHECKPOINT",
                "content": "   ",
            },
        ]
        parsed, _ = AgyTranscriptParser.parse_entries(entries, pending_tools={})
        assert len(parsed) == 1
        assert parsed[0].role == "assistant"
        assert parsed[0].content_type == "notification"
        assert parsed[0].text.startswith(
            "🗜️ **Context compacted** (501.7k → 7.6k summary)\n\n# Resuming from a compaction"
        )
        # No truncation at parse layer
        assert long_body.strip() in parsed[0].text

    def test_extracts_media_images_from_generic_tool_result(
        self, tmp_path: Path
    ) -> None:
        img_file = tmp_path / "chart.jpg"
        img_bytes = b"\xff\xd8\xff\xe0fake-jpeg-data"
        img_file.write_bytes(img_bytes)
        pdf_file = tmp_path / "doc.pdf"
        pdf_file.write_bytes(b"%PDF-1.4")

        entries = [
            {
                "step_index": 10,
                "source": "MODEL",
                "type": "PLANNER_RESPONSE",
                "tool_calls": [{"name": "read_file", "args": {"Path": str(img_file)}}],
            },
            {
                "step_index": 11,
                "source": "MODEL",
                "type": "GENERIC",
                "status": "DONE",
                "content": "Showing binary file of type image/png",
                "media": [
                    {"mime_type": "image/jpeg", "uri": img_file.as_uri()},
                    {"mime_type": "application/pdf", "uri": pdf_file.as_uri()},
                    {
                        "mime_type": "image/png",
                        "uri": (tmp_path / "missing.png").as_uri(),
                    },
                ],
            },
        ]
        parsed, _ = AgyTranscriptParser.parse_entries(entries, pending_tools={})
        assert [p.content_type for p in parsed] == ["tool_use", "tool_result"]
        assert parsed[1].image_data == [("image/jpeg", img_bytes)]


class TestAgySessionDiscovery:
    def test_lists_workspace_sessions_and_skips_internal(self, tmp_path: Path) -> None:
        ws = (tmp_path / "proj").resolve()
        ws.mkdir()
        data_dir = tmp_path / "agy-data"
        sid_main = "11111111-1111-1111-1111-111111111111"
        sid_internal = "22222222-2222-2222-2222-222222222222"
        sid_other = "33333333-3333-3333-3333-333333333333"

        for sid in (sid_main, sid_internal, sid_other):
            _write_jsonl(
                data_dir
                / "brain"
                / sid
                / ".system_generated"
                / "logs"
                / "transcript_full.jsonl",
                [{"step_index": 0, "type": "USER_INPUT", "content": "hi"}],
            )

        meta_file = data_dir / "cache" / "conversation_metadata.json"
        meta_file.parent.mkdir(parents=True, exist_ok=True)
        meta_file.write_text(
            json.dumps(
                {
                    "conversations": {
                        sid_main: {
                            "is_internal": False,
                            "summary": {
                                "ID": sid_main,
                                "Title": "Main Task",
                                "Preview": "hello",
                                "NumSteps": 12,
                                "WorkspaceURIs": [f"file://{ws}"],
                                "Internal": False,
                            },
                        },
                        sid_internal: {
                            "is_internal": True,
                            "summary": {
                                "ID": sid_internal,
                                "Title": "Subagent",
                                "NumSteps": 5,
                                "WorkspaceURIs": [f"file://{ws}"],
                                "Internal": True,
                            },
                        },
                        sid_other: {
                            "is_internal": False,
                            "summary": {
                                "ID": sid_other,
                                "Title": "Other Workspace",
                                "NumSteps": 4,
                                "WorkspaceURIs": ["file:///other/path"],
                                "Internal": False,
                            },
                        },
                    }
                }
            )
        )

        sessions = list_agy_sessions_for_directory(str(ws), data_dir=data_dir)
        assert len(sessions) == 1
        assert sessions[0].session_id == sid_main
        assert sessions[0].custom_title == "Main Task"
        assert sessions[0].message_count == 12
        assert sessions[0].file_path.endswith("transcript_full.jsonl")

        single = get_agy_session(sid_main, str(ws), data_dir=data_dir)
        assert single is not None
        assert single.custom_title == "Main Task"
        assert agy_transcript_path(sid_main, brain_path=data_dir / "brain") == Path(
            single.file_path
        )


class TestAgyHook:
    def test_agy_payload_writes_provider_and_outputs_json(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys
    ) -> None:
        monkeypatch.setenv("CCBOT_DIR", str(tmp_path))
        monkeypatch.setenv("TMUX_PANE", "%9")
        monkeypatch.setattr(sys, "argv", ["ccbot", "hook"])
        sid = "550e8400-e29b-41d4-a716-446655440000"
        tpath = str(tmp_path / "transcript_full.jsonl")
        payload = {
            "conversationId": sid,
            "cwd": str(tmp_path),
            "hookEventName": "SessionStart",
            "transcriptPath": tpath,
        }
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(payload)))
        monkeypatch.setattr(hook, "_runs_under_another_claude", lambda: False)
        fake_res = MagicMock(stdout="ccbot:@5:myproj\n")
        monkeypatch.setattr(hook.subprocess, "run", lambda *a, **kw: fake_res)

        hook.hook_main()

        out = capsys.readouterr().out.strip()
        assert json.loads(out) == {}
        smap = json.loads((tmp_path / "session_map.json").read_text())
        assert smap["ccbot:@5"]["session_id"] == sid
        assert smap["ccbot:@5"]["provider"] == "agy"
        assert smap["ccbot:@5"]["transcript_path"] == tpath
        assert isinstance(smap["ccbot:@5"]["started_at"], float)

    def test_agy_payload_still_outputs_json_when_ignored(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys
    ) -> None:
        monkeypatch.setenv("CCBOT_DIR", str(tmp_path))
        monkeypatch.delenv("TMUX_PANE", raising=False)
        monkeypatch.setattr(sys, "argv", ["ccbot", "hook"])
        payload = {
            "conversationId": "550e8400-e29b-41d4-a716-446655440000",
            "cwd": str(tmp_path),
            "hookEventName": "SessionStart",
        }
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(payload)))
        hook.hook_main()
        assert json.loads(capsys.readouterr().out.strip()) == {}
        assert not (tmp_path / "session_map.json").exists()

    def test_install_agy_hook_creates_and_repairs(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        hooks_file = tmp_path / "hooks.json"
        monkeypatch.setattr(hook, "_AGY_HOOKS_FILE", hooks_file)
        assert hook._install_agy_hook("/usr/local/bin/ccbot hook") == 0
        data = json.loads(hooks_file.read_text())
        assert (
            data["ccbot"]["SessionStart"][0]["command"] == "/usr/local/bin/ccbot hook"
        )
        assert hook._is_agy_hook_installed(data, "SessionStart") is True

        # Idempotent second install
        assert hook._install_agy_hook("/usr/local/bin/ccbot hook") == 0

        # Repair stale path
        data["ccbot"]["SessionStart"][0]["command"] = "/nonexistent/venv/ccbot hook"
        hooks_file.write_text(json.dumps(data))
        assert hook._install_agy_hook("/new/bin/ccbot hook") == 0
        repaired = json.loads(hooks_file.read_text())
        assert repaired["ccbot"]["SessionStart"][0]["command"] == "/new/bin/ccbot hook"


class TestAgyLaunchAndMonitor:
    async def test_tmux_create_window_agy_fresh_and_resume(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mgr = TmuxManager()
        tmux_session = MagicMock()
        window = tmux_session.new_window.return_value
        window.window_id = "@9"
        monkeypatch.setattr(mgr, "find_window_by_name", AsyncMock(return_value=None))
        monkeypatch.setattr(mgr, "get_or_create_session", lambda: tmux_session)
        monkeypatch.setattr(config, "agy_command", "agy --dangerously-skip-permissions")

        ok, _, _, _ = await mgr.create_window(str(tmp_path), provider="agy")
        assert ok
        cmd = window.active_pane.send_keys.call_args.args[0]
        assert shlex.split(cmd) == ["agy", "--dangerously-skip-permissions"]

        ok, _, _, _ = await mgr.create_window(
            str(tmp_path),
            resume_session_id="abc-123",
            provider="agy",
        )
        assert ok
        cmd = window.active_pane.send_keys.call_args.args[0]
        assert shlex.split(cmd) == [
            "agy",
            "--dangerously-skip-permissions",
            "--conversation",
            "abc-123",
        ]

        ok, msg, _, _ = await mgr.create_window(
            str(tmp_path),
            resume_session_id="abc-123",
            fork_session_id="def-456",
            provider="agy",
        )
        assert not ok
        assert "not supported" in msg.lower()

    async def test_monitor_reads_fresh_agy_session_from_byte_zero(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sid = "550e8400-e29b-41d4-a716-446655440000"
        transcript = tmp_path / "transcript_full.jsonl"
        _write_jsonl(
            transcript,
            [
                {
                    "step_index": 0,
                    "source": "USER_EXPLICIT",
                    "type": "USER_INPUT",
                    "content": "<USER_REQUEST>\nhello agy\n</USER_REQUEST>",
                },
                {
                    "step_index": 1,
                    "source": "MODEL",
                    "type": "PLANNER_RESPONSE",
                    "content": "hi from agy",
                },
            ],
        )

        smap_file = tmp_path / "session_map.json"
        monkeypatch.setattr(config, "session_map_file", smap_file)
        monkeypatch.setattr(config, "tmux_session_name", "ccbot")

        monitor = SessionMonitor(
            projects_path=tmp_path / "empty_claude",
            state_file=tmp_path / "monitor_state.json",
        )
        # Hook fires after monitor started
        smap_file.write_text(
            json.dumps(
                {
                    "ccbot:@5": {
                        "session_id": sid,
                        "cwd": str(tmp_path),
                        "window_name": "proj",
                        "provider": "agy",
                        "transcript_path": str(transcript),
                        "started_at": time.time() + 1.0,
                    }
                }
            )
        )
        monkeypatch.setattr(monitor, "scan_projects", AsyncMock(return_value=[]))

        current_map = await monitor._load_current_session_map()
        msgs = await monitor.check_for_updates(set(current_map.values()))
        assert [(m.role, m.text) for m in msgs] == [
            ("user", "hello agy"),
            ("assistant", "hi from agy"),
        ]

    async def test_session_manager_preserves_pending_agy_window_state(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        smap_file = tmp_path / "session_map.json"
        smap_file.write_text("{}")
        monkeypatch.setattr(config, "session_map_file", smap_file)
        monkeypatch.setattr(SessionManager, "_load_state", lambda self: None)
        monkeypatch.setattr(SessionManager, "_save_state", lambda self: None)

        sm = SessionManager()
        ws = sm.get_window_state("@8")
        ws.provider = "agy"
        ws.cwd = str(tmp_path)
        sm.bind_thread(100, 42, "@8", window_name="proj")

        await sm.load_session_map()
        assert "@8" in sm.window_states
        assert sm.get_window_provider("@8") == "agy"


class TestAgyUIAndGuards:
    def test_directory_browser_offers_claude_and_agy(self, tmp_path: Path) -> None:
        _, keyboard, _ = build_directory_browser(str(tmp_path))
        callbacks = [
            btn.callback_data for row in keyboard.inline_keyboard for btn in row
        ]
        assert CB_DIR_CONFIRM in callbacks
        assert CB_DIR_CONFIRM_AGY in callbacks

    def test_session_picker_for_agy_hides_fork_buttons(self) -> None:
        s = ClaudeSession("sid-1", "Summary", 5, "/tmp/t.jsonl", provider="agy")
        text, keyboard = build_session_picker([s], provider="agy")
        assert "agy" in text
        callbacks = [
            btn.callback_data for row in keyboard.inline_keyboard for btn in row
        ]
        assert not any(c and c.startswith("rs:fork:") for c in callbacks)

    async def test_status_polling_skips_agy_window(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sm = MagicMock()
        sm.get_window_provider.return_value = "agy"
        tm = MagicMock()
        tm.find_window_by_id = AsyncMock(return_value=MagicMock(window_id="@9"))
        tm.capture_pane = AsyncMock()
        with (
            patch("ccbot.handlers.status_polling.session_manager", sm),
            patch("ccbot.handlers.status_polling.tmux_manager", tm),
        ):
            await update_status_message(MagicMock(), 100, "@9", thread_id=42)
        tm.capture_pane.assert_not_awaited()

    async def test_fork_rejects_and_btw_relays_in_background_for_agy_sessions(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import asyncio

        sm = MagicMock()
        sm.resolve_window_for_thread.return_value = "@9"
        sm.get_window_provider.return_value = "agy"
        sm.get_display_name.return_value = "proj"
        sm.get_window_state.return_value = MagicMock(
            provider="agy", session_id="sid", cwd="/tmp"
        )
        tm = MagicMock()
        tm.find_window_by_id = AsyncMock(return_value=MagicMock(window_id="@9"))
        reply = AsyncMock()
        gate = asyncio.Event()

        async def slow_btw(*args: object, **kwargs: object) -> tuple[bool, str]:
            await gate.wait()
            return True, "agy side answer"

        run_btw = AsyncMock(side_effect=slow_btw)

        update = MagicMock()
        update.effective_user.id = 12345
        update.effective_chat = None
        update.message.text = "/fork newname"
        update.message.chat.send_action = AsyncMock()
        context = MagicMock()

        with (
            patch.object(bot, "is_user_allowed", return_value=True),
            patch.object(bot, "_get_thread_id", return_value=42),
            patch.object(bot, "session_manager", sm),
            patch.object(bot, "tmux_manager", tm),
            patch.object(bot, "safe_reply", reply),
            patch.object(bot, "run_side_question", run_btw),
        ):
            await bot.fork_command(update, context)
            assert "not supported for agy" in reply.call_args.args[1]

            reply.reset_mock()
            update.message.text = "/btw quick question"
            # btw_command must return immediately without blocking on slow_btw
            await bot.btw_command(update, context)
            assert len(bot._btw_tasks) == 1
            reply.assert_not_awaited()

            gate.set()
            await asyncio.gather(*list(bot._btw_tasks))
            assert not bot._btw_tasks
            run_btw.assert_awaited_once_with("@9", "quick question", provider="agy")
            assert "agy side answer" in reply.call_args.args[1]


class TestAgyRenameSync:
    def test_read_agy_titles_and_get_session_prefers_db(self, tmp_path: Path) -> None:
        import sqlite3

        from ccbot.agy_transcript import get_agy_session, read_agy_titles

        sid = "11111111-2222-3333-4444-555555555555"
        logs_dir = tmp_path / "brain" / sid / ".system_generated" / "logs"
        logs_dir.mkdir(parents=True)
        (logs_dir / "transcript_full.jsonl").write_text('{"type":"USER_INPUT"}\n')

        cache_dir = tmp_path / "cache"
        cache_dir.mkdir()
        (cache_dir / "conversation_metadata.json").write_text(
            json.dumps(
                {"conversations": {sid: {"summary": {"Title": "General Greeting"}}}}
            )
        )

        db_path = tmp_path / "conversation_summaries.db"
        conn = sqlite3.connect(db_path)
        conn.execute(
            "CREATE TABLE conversation_summaries (conversation_id text, title text)"
        )
        conn.execute(
            "INSERT INTO conversation_summaries VALUES (?, ?)", (sid, "ccbot2")
        )
        conn.commit()
        conn.close()

        assert read_agy_titles(tmp_path) == {sid: "ccbot2"}
        meta = get_agy_session(sid, data_dir=tmp_path)
        assert meta is not None
        assert meta.custom_title == "ccbot2"

    def test_monitor_detects_agy_db_rename_after_baseline(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import os
        import sqlite3

        sid = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
        db_path = tmp_path / "conversation_summaries.db"
        conn = sqlite3.connect(db_path)
        conn.execute(
            "CREATE TABLE conversation_summaries (conversation_id text, title text)"
        )
        conn.execute(
            "INSERT INTO conversation_summaries VALUES (?, ?)",
            (sid, "General Greeting"),
        )
        conn.commit()
        conn.close()

        monkeypatch.setattr(config, "agy_data_dir", tmp_path)
        mon = SessionMonitor(
            projects_path=tmp_path / "projects",
            state_file=tmp_path / "monitor_state.json",
        )

        # First sight of auto-generated title sets baseline without firing rename
        mon._check_agy_renames([sid])
        assert mon.take_renames() == []

        # Subsequent /rename updates SQLite title -> fires rename once
        conn = sqlite3.connect(db_path)
        conn.execute(
            "UPDATE conversation_summaries SET title = ? WHERE conversation_id = ?",
            ("ccbot2", sid),
        )
        conn.commit()
        conn.close()
        st = db_path.stat()
        os.utime(db_path, (st.st_atime + 2, st.st_mtime + 2))

        mon._check_agy_renames([sid])
        assert mon.take_renames() == [(sid, "ccbot2")]

        # Polling again with same title does not re-fire
        mon._check_agy_renames([sid])
        assert mon.take_renames() == []

    async def test_forward_rename_syncs_agy_window_and_topic(self) -> None:
        sm = MagicMock()
        sm.resolve_window_for_thread.return_value = "@29"
        sm.get_display_name.return_value = "ccbot"
        sm.get_window_provider.return_value = "agy"
        sm.send_to_window = AsyncMock(return_value=(True, "ok"))
        sm.iter_thread_bindings.return_value = [(12345, 244270, "@29")]
        sm.resolve_chat_id.return_value = 12345

        tm = MagicMock()
        tm.find_window_by_id = AsyncMock(return_value=MagicMock(window_id="@29"))
        tm.rename_window = AsyncMock(return_value=True)

        update = MagicMock()
        update.effective_user.id = 12345
        update.effective_chat = None
        update.message.text = "/rename ccbot2"
        update.message.chat.send_action = AsyncMock()
        context = MagicMock()
        context.bot.edit_forum_topic = AsyncMock()
        reply = AsyncMock()

        with (
            patch.object(bot, "is_user_allowed", return_value=True),
            patch.object(bot, "_get_thread_id", return_value=244270),
            patch.object(bot, "session_manager", sm),
            patch.object(bot, "tmux_manager", tm),
            patch.object(bot, "safe_reply", reply),
            patch.object(bot, "shown_state", return_value=None),
            patch.object(bot, "note_topic_name"),
        ):
            await bot.forward_command_handler(update, context)

        tm.rename_window.assert_awaited_once_with("@29", "ccbot2")
        sm.update_display_name.assert_called_once_with("@29", "ccbot2")
        context.bot.edit_forum_topic.assert_awaited_once_with(
            chat_id=12345,
            message_thread_id=244270,
            name="ccbot2",
        )


class TestAgySubagents:
    def test_hook_ignores_agy_subagent_via_db_and_transcript_fallback(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        import sqlite3

        parent_sid = "11111111-1111-1111-1111-111111111111"
        sub_db_sid = "22222222-2222-2222-2222-222222222222"
        sub_file_sid = "33333333-3333-3333-3333-333333333333"

        ccbot_dir = tmp_path / "ccbot"
        ccbot_dir.mkdir()
        map_file = ccbot_dir / "session_map.json"
        map_file.write_text(
            json.dumps(
                {
                    "ccbot:@33": {
                        "session_id": parent_sid,
                        "cwd": str(tmp_path),
                        "window_name": "agy proj",
                        "provider": "agy",
                    }
                }
            )
        )

        agy_dir = tmp_path / "agy"
        agy_dir.mkdir()
        db_path = agy_dir / "conversation_summaries.db"
        conn = sqlite3.connect(db_path)
        conn.execute(
            "CREATE TABLE conversation_summaries "
            "(conversation_id text, parent_conversation_id text, nesting_depth integer)"
        )
        conn.execute(
            "INSERT INTO conversation_summaries VALUES (?, ?, ?)",
            (sub_db_sid, parent_sid, 1),
        )
        conn.commit()
        conn.close()

        # Subagent not yet in DB, detected via step-0 SYSTEM_MESSAGE sender=
        sub_log_dir = agy_dir / "brain" / sub_file_sid / ".system_generated" / "logs"
        sub_log_dir.mkdir(parents=True)
        sub_transcript = sub_log_dir / "transcript_full.jsonl"
        sub_transcript.write_text(
            json.dumps(
                {
                    "step_index": 0,
                    "type": "SYSTEM_MESSAGE",
                    "content": f"<SYSTEM_MESSAGE>\n[Message] sender={parent_sid} content=Do research\n</SYSTEM_MESSAGE>",
                }
            )
            + "\n"
        )

        monkeypatch.setenv("CCBOT_DIR", str(ccbot_dir))
        monkeypatch.setenv("AGY_DATA_DIR", str(agy_dir))
        monkeypatch.setenv("TMUX_PANE", "%33")
        monkeypatch.setattr(hook, "_runs_under_another_claude", lambda: False)
        monkeypatch.setattr(
            hook.subprocess,
            "run",
            MagicMock(return_value=MagicMock(stdout="ccbot:@33:agy proj\n")),
        )

        for sid, tpath in [(sub_db_sid, ""), (sub_file_sid, str(sub_transcript))]:
            payload = {
                "conversationId": sid,
                "cwd": str(tmp_path),
                "hookEventName": "SessionStart",
                "transcriptPath": tpath,
            }
            monkeypatch.setattr("sys.argv", ["ccbot", "hook"])
            monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(payload)))
            hook.hook_main()
            assert capsys.readouterr().out.strip() == "{}"

        # Parent window binding must remain untouched
        saved = json.loads(map_file.read_text())
        assert saved["ccbot:@33"]["session_id"] == parent_sid

        # Even if neither DB nor transcript exists yet, an empty lastUserInput
        # SessionStart on an already-active agy window is ignored as a subagent.
        race_sub_sid = "44444444-4444-4444-4444-444444444444"
        payload = {
            "conversationId": race_sub_sid,
            "cwd": str(tmp_path),
            "hookEventName": "SessionStart",
            "lastUserInput": "",
        }
        monkeypatch.setattr("sys.argv", ["ccbot", "hook"])
        monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(payload)))
        hook.hook_main()
        assert capsys.readouterr().out.strip() == "{}"
        saved = json.loads(map_file.read_text())
        assert saved["ccbot:@33"]["session_id"] == parent_sid

        # A real new conversation (e.g. after /clear) has non-empty lastUserInput -> updates
        new_main_sid = "55555555-5555-5555-5555-555555555555"
        payload = {
            "conversationId": new_main_sid,
            "cwd": str(tmp_path),
            "hookEventName": "SessionStart",
            "lastUserInput": "hello new session",
        }
        monkeypatch.setattr("sys.argv", ["ccbot", "hook"])
        monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(payload)))
        hook.hook_main()
        assert capsys.readouterr().out.strip() == "{}"
        saved = json.loads(map_file.read_text())
        assert saved["ccbot:@33"]["session_id"] == new_main_sid

    async def test_monitor_tracks_agy_subagents_and_recovers_hijacked_map(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import sqlite3

        parent_sid = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
        sub_sid = "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"

        agy_dir = tmp_path / "agy"
        for sid, lines in [
            (
                parent_sid,
                [
                    {
                        "step_index": 0,
                        "source": "USER_EXPLICIT",
                        "type": "USER_INPUT",
                        "created_at": "2026-12-02T09:00:00Z",
                        "content": "<USER_REQUEST>\nstart\n</USER_REQUEST>",
                    }
                ],
            ),
            (
                sub_sid,
                [
                    {
                        "step_index": 0,
                        "source": "SYSTEM",
                        "type": "SYSTEM_MESSAGE",
                        "created_at": "2026-12-02T09:01:00Z",
                        "content": f"<SYSTEM_MESSAGE>\n[Message] timestamp=2026-12-02T09:01:00Z sender={parent_sid} priority=HIGH content=Inspect module layout\n</SYSTEM_MESSAGE>",
                    },
                    {
                        "step_index": 1,
                        "source": "MODEL",
                        "type": "PLANNER_RESPONSE",
                        "created_at": "2026-12-02T09:02:00Z",
                        "content": "Layout looks clean.",
                    },
                ],
            ),
        ]:
            logs_dir = agy_dir / "brain" / sid / ".system_generated" / "logs"
            logs_dir.mkdir(parents=True)
            (logs_dir / "transcript_full.jsonl").write_text(
                "\n".join(json.dumps(l) for l in lines) + "\n"
            )

        db_path = agy_dir / "conversation_summaries.db"
        conn = sqlite3.connect(db_path)
        conn.execute(
            "CREATE TABLE conversation_summaries "
            "(conversation_id text, parent_conversation_id text, agent_name text, title text, last_modified_time text)"
        )
        conn.execute(
            "INSERT INTO conversation_summaries VALUES (?, ?, ?, ?, ?)",
            (sub_sid, parent_sid, "research", "", "2026-12-02 09:02:00+00:00"),
        )
        conn.commit()
        conn.close()

        # Simulate a hijacked session_map.json pointing to sub_sid
        smap_file = tmp_path / "session_map.json"
        smap_file.write_text(
            json.dumps(
                {
                    "ccbot:@33": {
                        "session_id": sub_sid,
                        "cwd": str(tmp_path),
                        "window_name": "agy proj",
                        "provider": "agy",
                        "started_at": 1.0,
                    }
                }
            )
        )

        monkeypatch.setattr(config, "agy_data_dir", agy_dir)
        monkeypatch.setattr(config, "agy_brain_path", agy_dir / "brain")
        monkeypatch.setattr(config, "session_map_file", smap_file)
        monkeypatch.setattr(config, "tmux_session_name", "ccbot")
        monkeypatch.setattr(config, "subagent_topics", True)

        mon = SessionMonitor(
            projects_path=tmp_path / "projects",
            state_file=tmp_path / "monitor_state.json",
        )
        # Defense in depth resolves sub_sid back to parent_sid in both monitor and SessionManager
        loaded = await mon._load_current_session_map()
        assert loaded == {"@33": parent_sid}

        monkeypatch.setattr(SessionManager, "_load_state", lambda self: None)
        monkeypatch.setattr(SessionManager, "_save_state", lambda self: None)
        sm = SessionManager()
        await sm.load_session_map()
        assert sm.get_window_state("@33").session_id == parent_sid

        # Pre-register parent with subagents_since=0 so subagent is read from byte 0
        from ccbot.monitor_state import TrackedSession

        parent_tracked = TrackedSession(
            session_id=parent_sid,
            file_path=str(
                agy_dir
                / "brain"
                / parent_sid
                / ".system_generated"
                / "logs"
                / "transcript_full.jsonl"
            ),
            provider="agy",
            subagents_since=0.0,
        )
        mon.state.update_session(parent_tracked)

        msgs = await mon._check_agy_subagents(parent_tracked)
        assert len(msgs) == 2
        assert msgs[0].session_id == parent_sid
        assert msgs[0].agent_id == sub_sid
        assert msgs[0].agent_description == "research"
        assert "Inspect module layout" in msgs[0].text
        assert msgs[0].content_type == "notification"
        assert msgs[1].text == "Layout looks clean."
        assert msgs[1].agent_finished is True
