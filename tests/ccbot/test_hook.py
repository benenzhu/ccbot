"""Tests for Claude Code session tracking hook."""

import io
import json
import sys
from pathlib import Path

import pytest

from ccbot import hook
from ccbot.hook import (
    _UUID_RE,
    _is_hook_installed,
    _runs_under_another_claude,
    hook_main,
)


class TestUuidRegex:
    @pytest.mark.parametrize(
        "value",
        [
            "550e8400-e29b-41d4-a716-446655440000",
            "00000000-0000-0000-0000-000000000000",
            "abcdef01-2345-6789-abcd-ef0123456789",
        ],
        ids=["standard", "all-zeros", "all-hex"],
    )
    def test_valid_uuid_matches(self, value: str) -> None:
        assert _UUID_RE.match(value) is not None

    @pytest.mark.parametrize(
        "value",
        [
            "not-a-uuid",
            "550e8400-e29b-41d4-a716",
            "550e8400-e29b-41d4-a716-44665544000g",
            "",
        ],
        ids=["gibberish", "truncated", "invalid-hex-char", "empty"],
    )
    def test_invalid_uuid_no_match(self, value: str) -> None:
        assert _UUID_RE.match(value) is None


class TestIsHookInstalled:
    def test_hook_present(self) -> None:
        settings = {
            "hooks": {
                "SessionStart": [
                    {
                        "hooks": [
                            {"type": "command", "command": "ccbot hook", "timeout": 5}
                        ]
                    }
                ]
            }
        }
        assert _is_hook_installed(settings, "SessionStart") is True

    def test_no_hooks_key(self) -> None:
        assert _is_hook_installed({}, "SessionStart") is False

    def test_event_not_installed(self) -> None:
        settings = {
            "hooks": {
                "SessionStart": [
                    {
                        "hooks": [
                            {"type": "command", "command": "ccbot hook", "timeout": 5}
                        ]
                    }
                ]
            }
        }
        assert _is_hook_installed(settings, "Stop") is False

    def test_different_hook_command(self) -> None:
        settings = {
            "hooks": {
                "SessionStart": [
                    {"hooks": [{"type": "command", "command": "other-tool hook"}]}
                ]
            }
        }
        assert _is_hook_installed(settings, "SessionStart") is False

    def test_full_path_matches(self) -> None:
        settings = {
            "hooks": {
                "SessionStart": [
                    {
                        "hooks": [
                            {
                                "type": "command",
                                "command": "/usr/bin/ccbot hook",
                                "timeout": 5,
                            }
                        ]
                    }
                ]
            }
        }
        assert _is_hook_installed(settings, "SessionStart") is True


class TestHookMainValidation:
    def _run_hook_main(
        self, monkeypatch: pytest.MonkeyPatch, payload: dict, *, tmux_pane: str = ""
    ) -> None:
        monkeypatch.setattr(sys, "argv", ["ccbot", "hook"])
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(payload)))
        if tmux_pane:
            monkeypatch.setenv("TMUX_PANE", tmux_pane)
        else:
            monkeypatch.delenv("TMUX_PANE", raising=False)
        hook_main()

    def test_missing_session_id(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path
    ) -> None:
        monkeypatch.setenv("CCBOT_DIR", str(tmp_path))
        self._run_hook_main(
            monkeypatch,
            {"cwd": "/tmp", "hook_event_name": "SessionStart"},
        )
        assert not (tmp_path / "session_map.json").exists()

    def test_invalid_uuid_format(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path
    ) -> None:
        monkeypatch.setenv("CCBOT_DIR", str(tmp_path))
        self._run_hook_main(
            monkeypatch,
            {
                "session_id": "not-a-uuid",
                "cwd": "/tmp",
                "hook_event_name": "SessionStart",
            },
        )
        assert not (tmp_path / "session_map.json").exists()

    def test_relative_cwd(self, monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
        monkeypatch.setenv("CCBOT_DIR", str(tmp_path))
        self._run_hook_main(
            monkeypatch,
            {
                "session_id": "550e8400-e29b-41d4-a716-446655440000",
                "cwd": "relative/path",
                "hook_event_name": "SessionStart",
            },
        )
        assert not (tmp_path / "session_map.json").exists()

    def test_non_session_start_event(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path
    ) -> None:
        monkeypatch.setenv("CCBOT_DIR", str(tmp_path))
        self._run_hook_main(
            monkeypatch,
            {
                "session_id": "550e8400-e29b-41d4-a716-446655440000",
                "cwd": "/tmp",
                "hook_event_name": "Stop",
            },
        )
        assert not (tmp_path / "session_map.json").exists()

    def test_a_claude_started_by_another_claude_keeps_off_the_window(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path
    ) -> None:
        monkeypatch.setenv("CCBOT_DIR", str(tmp_path))
        monkeypatch.setattr(hook, "_runs_under_another_claude", lambda: True)
        monkeypatch.setattr(hook.subprocess, "run", None)  # tmux isn't asked
        self._run_hook_main(
            monkeypatch,
            {
                "session_id": "550e8400-e29b-41d4-a716-446655440000",
                "cwd": "/tmp/scratchpad/probe",
                "hook_event_name": "SessionStart",
            },
            tmux_pane="%7",
        )
        assert not (tmp_path / "session_map.json").exists()


def _proc(root: Path, *tree: tuple[int, int, str, str]) -> Path:
    """A fake /proc: (pid, ppid, comm, command line) per process."""
    for pid, ppid, comm, cmdline in tree:
        d = root / str(pid)
        d.mkdir()
        (d / "comm").write_text(f"{comm}\n")
        (d / "stat").write_text(f"{pid} ({comm}) S {ppid} {pid} {pid} 0 -1\n")
        argv = [a.encode() for a in cmdline.split()]
        (d / "cmdline").write_bytes(b"\0".join(argv) + b"\0")
    return root


# The hook's parent (sh -c "ccbot hook") and the claude that ran it
_HOOK_SHELL = (100, 90, "sh", "sh -c ccbot hook")
_PANE = ((50, 40, "fish", "fish"), (40, 1, "sh", "sh"))


class TestRunsUnderAnotherClaude:
    def test_the_windows_own_claude(self, tmp_path) -> None:
        proc = _proc(
            tmp_path,
            _HOOK_SHELL,
            (90, 50, "claude", "claude --dangerously-skip-permissions"),
            *_PANE,
        )
        assert not _runs_under_another_claude(100, proc)

    def test_a_claude_its_bash_tool_started(self, tmp_path) -> None:
        proc = _proc(
            tmp_path,
            _HOOK_SHELL,
            (90, 85, "claude", "claude -p probe"),
            # "claude" further down a shell's command line is no claude
            (85, 60, "zsh", "/bin/zsh -c cd /tmp/claude-1/x && claude -p probe"),
            (60, 50, "claude", "claude --dangerously-skip-permissions"),
            *_PANE,
        )
        assert _runs_under_another_claude(100, proc)
        assert not _runs_under_another_claude(85, proc)  # from the zsh up: one

    def test_claude_run_by_node_counts_too(self, tmp_path) -> None:
        proc = _proc(
            tmp_path,
            _HOOK_SHELL,
            (
                90,
                60,
                "node",
                "node /usr/lib/node_modules/@anthropic-ai/claude-code/cli.js",
            ),
            (60, 50, "node", "node /usr/local/bin/claude"),
            *_PANE,
        )
        assert _runs_under_another_claude(100, proc)

    def test_odd_process_names_and_a_missing_proc(self, tmp_path) -> None:
        proc = _proc(
            tmp_path,
            _HOOK_SHELL,
            (90, 30, "claude", "claude"),
            (30, 1, "tmux: server (1)", "tmux"),
        )
        assert not _runs_under_another_claude(100, proc)
        assert not _runs_under_another_claude(100, tmp_path / "none")
