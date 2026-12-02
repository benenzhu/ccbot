"""Hook subcommand for Claude Code and Antigravity CLI (agy) session tracking.

Called by Claude Code's or Antigravity CLI's SessionStart hook to maintain a
window↔session mapping in <CCBOT_DIR>/session_map.json. Also provides
`--install` to auto-configure the hook in ~/.claude/settings.json and
~/.gemini/config/hooks.json.

A nested agent that the window's agent started itself (a `claude -p` or
`agy -p` helper, a probe in its scratchpad) inherits the pane's TMUX_PANE;
its SessionStart is ignored (_runs_under_another_claude), or it would take
the window over and ccbot would follow the helper's transcript instead.

This module must NOT import config.py (which requires TELEGRAM_BOT_TOKEN),
since hooks run inside tmux panes where bot env vars are not set.
Config directory resolution uses utils.ccbot_dir() (shared with config.py).

Key functions: hook_main() (CLI entry), _install_hook().
"""

import argparse
import fcntl
import json
import logging
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Validate session_id looks like a UUID
_UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")

_CLAUDE_SETTINGS_FILE = Path.home() / ".claude" / "settings.json"
_AGY_HOOKS_FILE = Path.home() / ".gemini" / "config" / "hooks.json"
_AGY_HOOK_NAME = "ccbot"

# The hook command suffix for detection
_HOOK_COMMAND_SUFFIX = "ccbot hook"

# Hook events we handle; --install registers all of them
_HOOK_EVENTS = ["SessionStart"]

_PROC = Path("/proc")


def _is_claude(proc_dir: Path) -> bool:
    """The process is Claude Code or agy: native binary, or node running Claude."""
    try:
        comm = (proc_dir / "comm").read_text().strip()
        if comm in ("claude", "agy", "antigravity"):
            return True
        argv = (proc_dir / "cmdline").read_bytes().split(b"\0")
    except OSError:
        return False
    # node /usr/bin/claude, node .../@anthropic-ai/claude-code/cli.js, or agy
    return any(
        Path(arg.decode(errors="replace")).name in ("claude", "agy", "antigravity")
        or b"claude-code/" in arg
        for arg in argv[:2]
    )


def _parent_pid(proc_dir: Path) -> int | None:
    try:
        stat = (proc_dir / "stat").read_text()
    except OSError:
        return None
    # "pid (comm) state ppid ...": comm may hold spaces and parentheses
    return int(stat.rsplit(")", 1)[1].split()[1])


def _runs_under_another_claude(pid: int | None = None, proc: Path = _PROC) -> bool:
    """True when the claude that ran this hook was itself started by a claude.

    Walks up the process tree from pid (default: the hook's parent): the
    first claude found ran the hook, a second one above it means nested. The
    tmux server daemonizes, so a window's own claude has no claude above it.
    Without /proc (not Linux) nothing counts as nested.
    """
    pid = os.getppid() if pid is None else pid
    claudes = 0
    seen: set[int] = set()
    while pid is not None and pid > 1 and pid not in seen:
        seen.add(pid)
        proc_dir = proc / str(pid)
        if _is_claude(proc_dir):
            claudes += 1
            if claudes > 1:
                return True
        pid = _parent_pid(proc_dir)
    return False


def _find_ccbot_path() -> str:
    """Find the full path to the ccbot executable.

    Priority:
    1. shutil.which("ccbot") - if ccbot is in PATH
    2. Same directory as the Python interpreter (for venv installs)
    """
    # Try PATH first
    ccbot_path = shutil.which("ccbot")
    if ccbot_path:
        return ccbot_path

    # Fall back to the directory containing the Python interpreter
    # This handles the case where ccbot is installed in a venv
    python_dir = Path(sys.executable).parent
    ccbot_in_venv = python_dir / "ccbot"
    if ccbot_in_venv.exists():
        return str(ccbot_in_venv)

    # Last resort: assume it will be in PATH
    return "ccbot"


def _is_hook_installed(settings: dict, event: str) -> bool:
    """Check if ccbot hook is already installed for the given event.

    Detects both 'ccbot hook' and full paths like '/path/to/ccbot hook'.
    """
    hooks = settings.get("hooks", {})
    entries = hooks.get(event, [])

    for entry in entries:
        if not isinstance(entry, dict):
            continue
        inner_hooks = entry.get("hooks", [])
        for h in inner_hooks:
            if not isinstance(h, dict):
                continue
            cmd = h.get("command", "")
            # Match 'ccbot hook' or paths ending with 'ccbot hook'
            if cmd == _HOOK_COMMAND_SUFFIX or cmd.endswith("/" + _HOOK_COMMAND_SUFFIX):
                return True
    return False


def _repair_stale_hooks(settings: dict, hook_command: str) -> list[str]:
    """Rewrite ccbot hook entries whose executable no longer exists.

    A hook installed as '/old/path/ccbot hook' silently stops writing
    session_map.json once that binary moves (pip reinstall, new venv), and
    the bot then never sees any session. Returns the stale commands replaced.
    """
    repaired: list[str] = []
    for event in _HOOK_EVENTS:
        for entry in settings.get("hooks", {}).get(event, []):
            if not isinstance(entry, dict):
                continue
            for h in entry.get("hooks", []):
                if not isinstance(h, dict):
                    continue
                cmd = h.get("command", "")
                if not cmd.endswith("/" + _HOOK_COMMAND_SUFFIX):
                    continue
                exe = cmd[: -len(" hook")]
                if Path(exe).exists() or cmd == hook_command:
                    continue
                h["command"] = hook_command
                repaired.append(cmd)
    return repaired


def _is_agy_hook_installed(hooks_data: dict[str, Any], event: str) -> bool:
    """Check if ccbot hook is already installed in agy's hooks.json."""
    for entry in hooks_data.values():
        if not isinstance(entry, dict):
            continue
        if entry.get("enabled") is False:
            continue
        handlers = entry.get(event, [])
        if not isinstance(handlers, list):
            continue
        for h in handlers:
            if not isinstance(h, dict):
                continue
            cmd = h.get("command", "")
            if cmd == _HOOK_COMMAND_SUFFIX or cmd.endswith("/" + _HOOK_COMMAND_SUFFIX):
                return True
    return False


def _repair_stale_agy_hooks(hooks_data: dict[str, Any], hook_command: str) -> list[str]:
    """Rewrite agy hook entries whose ccbot executable path no longer exists."""
    repaired: list[str] = []
    for entry in hooks_data.values():
        if not isinstance(entry, dict):
            continue
        for event in _HOOK_EVENTS:
            handlers = entry.get(event, [])
            if not isinstance(handlers, list):
                continue
            for h in handlers:
                if not isinstance(h, dict):
                    continue
                cmd = h.get("command", "")
                if not cmd.endswith("/" + _HOOK_COMMAND_SUFFIX):
                    continue
                exe = cmd[: -len(" hook")]
                if Path(exe).exists() or cmd == hook_command:
                    continue
                h["command"] = hook_command
                repaired.append(cmd)
    return repaired


def _install_agy_hook(hook_command: str) -> int:
    """Install the ccbot hook into Antigravity CLI's ~/.gemini/config/hooks.json."""
    hooks_file = _AGY_HOOKS_FILE
    hooks_file.parent.mkdir(parents=True, exist_ok=True)

    hooks_data: dict[str, Any] = {}
    if hooks_file.exists():
        try:
            loaded = json.loads(hooks_file.read_text())
            if isinstance(loaded, dict):
                hooks_data = loaded
        except (json.JSONDecodeError, OSError) as e:
            logger.error("Error reading %s: %s", hooks_file, e)
            print(f"Error reading {hooks_file}: {e}", file=sys.stderr)
            return 1

    repaired = _repair_stale_agy_hooks(hooks_data, hook_command)
    for old_cmd in repaired:
        logger.info("Repaired stale agy hook command: %s -> %s", old_cmd, hook_command)
        print(f"Repaired stale agy hook: {old_cmd} -> {hook_command}")

    missing_events = [
        e for e in _HOOK_EVENTS if not _is_agy_hook_installed(hooks_data, e)
    ]
    if not missing_events and not repaired:
        logger.info("agy hook already installed in %s", hooks_file)
        print(f"agy hook already installed in {hooks_file}")
        return 0

    hook_config = {"type": "command", "command": hook_command, "timeout": 5}
    ccbot_entry = hooks_data.get(_AGY_HOOK_NAME)
    if not isinstance(ccbot_entry, dict):
        ccbot_entry = {}
        hooks_data[_AGY_HOOK_NAME] = ccbot_entry
    for event in missing_events:
        handlers = ccbot_entry.get(event)
        if not isinstance(handlers, list):
            handlers = []
            ccbot_entry[event] = handlers
        handlers.append(dict(hook_config))

    try:
        hooks_file.write_text(
            json.dumps(hooks_data, indent=2, ensure_ascii=False) + "\n"
        )
    except OSError as e:
        logger.error("Error writing %s: %s", hooks_file, e)
        print(f"Error writing {hooks_file}: {e}", file=sys.stderr)
        return 1

    logger.info("agy hook installed successfully in %s", hooks_file)
    print(f"agy hook installed successfully in {hooks_file}")
    return 0


def _install_hook() -> int:
    """Install the ccbot hook into Claude's settings.json and agy's hooks.json.

    Also repairs existing entries whose ccbot executable path is gone.
    Returns 0 on success, 1 on error.
    """
    settings_file = _CLAUDE_SETTINGS_FILE
    settings_file.parent.mkdir(parents=True, exist_ok=True)

    # Read existing settings
    settings: dict = {}
    if settings_file.exists():
        try:
            settings = json.loads(settings_file.read_text())
        except (json.JSONDecodeError, OSError) as e:
            logger.error("Error reading %s: %s", settings_file, e)
            print(f"Error reading {settings_file}: {e}", file=sys.stderr)
            return 1

    # Find the full path to ccbot
    ccbot_path = _find_ccbot_path()
    hook_command = f"{ccbot_path} hook"

    # Repair entries pointing at a ccbot binary that no longer exists
    repaired = _repair_stale_hooks(settings, hook_command)
    for old_cmd in repaired:
        logger.info("Repaired stale hook command: %s -> %s", old_cmd, hook_command)
        print(f"Repaired stale hook: {old_cmd} -> {hook_command}")

    # Install for each event not yet configured
    missing_events = [e for e in _HOOK_EVENTS if not _is_hook_installed(settings, e)]
    if not missing_events and not repaired:
        logger.info("Hook already installed in %s", settings_file)
        print(f"Hook already installed in {settings_file}")
    else:
        hook_config = {"type": "command", "command": hook_command, "timeout": 5}
        if missing_events:
            logger.info(
                "Installing hook command: %s (events: %s)", hook_command, missing_events
            )

        if "hooks" not in settings:
            settings["hooks"] = {}
        for event in missing_events:
            if event not in settings["hooks"]:
                settings["hooks"][event] = []
            settings["hooks"][event].append({"hooks": [dict(hook_config)]})

        # Write back
        try:
            settings_file.write_text(
                json.dumps(settings, indent=2, ensure_ascii=False) + "\n"
            )
        except OSError as e:
            logger.error("Error writing %s: %s", settings_file, e)
            print(f"Error writing {settings_file}: {e}", file=sys.stderr)
            return 1

        logger.info("Hook installed successfully in %s", settings_file)
        print(f"Hook installed successfully in {settings_file}")

    return _install_agy_hook(hook_command)


def _agy_data_dir() -> Path:
    """Resolve Antigravity CLI data directory without importing config.py."""
    raw = os.environ.get("AGY_DATA_DIR")
    return Path(raw) if raw else Path.home() / ".gemini" / "antigravity-cli"


def _is_agy_subagent(
    session_id: str, payload: dict[str, Any], transcript_path: str = ""
) -> bool:
    """True if an agy SessionStart belongs to an in-process subagent.

    agy runs subagents inside the same CLI process, so `_runs_under_another_claude`
    cannot distinguish them via `/proc`. Allowing a subagent's SessionStart to
    write session_map.json would hijack the parent window's topic.
    """
    if (
        payload.get("parentConversationId")
        or payload.get("parent_conversation_id")
        or payload.get("isSubagent")
        or (
            isinstance(payload.get("nestingDepth"), int) and payload["nestingDepth"] > 0
        )
    ):
        return True

    db_path = _agy_data_dir() / "conversation_summaries.db"
    if db_path.is_file():
        try:
            conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=1.0)
            try:
                row = conn.execute(
                    "SELECT parent_conversation_id, nesting_depth "
                    "FROM conversation_summaries WHERE conversation_id = ?",
                    (session_id,),
                ).fetchone()
            finally:
                conn.close()
            if row is not None:
                parent_id, depth = row
                if (isinstance(parent_id, str) and parent_id.strip()) or (
                    isinstance(depth, int) and depth > 0
                ):
                    return True
        except (sqlite3.Error, OSError):
            pass

    # Fallback if SQLite hasn't flushed yet: subagent transcripts begin with a
    # SYSTEM_MESSAGE carrying `[Message] ... sender=<parent_uuid>` instead of
    # a USER_INPUT step.
    if transcript_path:
        path = Path(transcript_path)
        full = path.with_name("transcript_full.jsonl")
        target = full if full.is_file() else path
        if target.is_file():
            try:
                with target.open("r", encoding="utf-8") as f:
                    first_line = f.readline()
                if first_line:
                    first = json.loads(first_line)
                    if (
                        isinstance(first, dict)
                        and first.get("type") == "SYSTEM_MESSAGE"
                        and "sender=" in str(first.get("content") or "")
                    ):
                        return True
            except (OSError, json.JSONDecodeError):
                pass

    return False


def _process_hook_payload(payload: dict[str, Any], *, is_agy: bool) -> None:
    """Validate and record a SessionStart hook payload in session_map.json."""
    if is_agy:
        session_id = str(payload.get("conversationId", "") or "")
        cwd = str(payload.get("cwd", "") or "")
        if not cwd:
            ws_paths = payload.get("workspacePaths")
            if isinstance(ws_paths, list) and ws_paths and isinstance(ws_paths[0], str):
                cwd = ws_paths[0]
        event = str(payload.get("hookEventName", "") or "")
        transcript_path = str(payload.get("transcriptPath", "") or "")
        provider = "agy"
    else:
        session_id = str(payload.get("session_id", "") or "")
        cwd = str(payload.get("cwd", "") or "")
        event = str(payload.get("hook_event_name", "") or "")
        transcript_path = ""
        provider = "claude"

    if not session_id or not event:
        logger.debug("Empty session_id or event, ignoring")
        return

    # Validate session_id format
    if not _UUID_RE.match(session_id):
        logger.warning("Invalid session_id format: %s", session_id)
        return

    # Validate cwd is an absolute path (if provided)
    if cwd and not os.path.isabs(cwd):
        logger.warning("cwd is not absolute: %s", cwd)
        return

    if event != "SessionStart":
        logger.debug("Ignoring non-SessionStart event: %s", event)
        return

    if _runs_under_another_claude():
        logger.info(
            "Ignoring SessionStart of an agent started by another one "
            "(provider=%s, session_id=%s, cwd=%s): the window keeps its session",
            provider,
            session_id,
            cwd,
        )
        return

    if is_agy and _is_agy_subagent(session_id, payload, transcript_path):
        logger.info(
            "Ignoring SessionStart of agy subagent "
            "(session_id=%s, cwd=%s): the window keeps its parent session",
            session_id,
            cwd,
        )
        return

    # Get tmux session:window key for the pane running this hook.
    # TMUX_PANE is set by tmux for every process inside a pane.
    pane_id = os.environ.get("TMUX_PANE", "")
    if not pane_id:
        logger.warning("TMUX_PANE not set, cannot determine window")
        return

    result = subprocess.run(
        [
            "tmux",
            "display-message",
            "-t",
            pane_id,
            "-p",
            "#{session_name}:#{window_id}:#{window_name}",
        ],
        capture_output=True,
        text=True,
        check=False,  # a failure shows up as empty output, handled below
    )
    raw_output = result.stdout.strip()
    # Expected format: "session_name:@id:window_name"
    parts = raw_output.split(":", 2)
    if len(parts) < 3:
        logger.warning(
            "Failed to parse session:window_id:window_name from tmux (pane=%s, output=%s)",
            pane_id,
            raw_output,
        )
        return
    tmux_session_name, window_id, window_name = parts
    # Key uses window_id for uniqueness
    session_window_key = f"{tmux_session_name}:{window_id}"

    logger.debug(
        "tmux key=%s, provider=%s, window_name=%s, session_id=%s, cwd=%s",
        session_window_key,
        provider,
        window_name,
        session_id,
        cwd,
    )

    # Read-modify-write with file locking to prevent concurrent hook races
    from .utils import ccbot_dir

    map_file = ccbot_dir() / "session_map.json"
    map_file.parent.mkdir(parents=True, exist_ok=True)

    lock_path = map_file.with_suffix(".lock")
    try:
        with open(lock_path, "w") as lock_f:
            fcntl.flock(lock_f, fcntl.LOCK_EX)
            logger.debug("Acquired lock on %s", lock_path)
            try:
                session_map: dict[str, dict[str, Any]] = {}
                if map_file.exists():
                    try:
                        session_map = json.loads(map_file.read_text())
                    except (json.JSONDecodeError, OSError):
                        logger.warning(
                            "Failed to read existing session_map, starting fresh"
                        )

                # agy fires SessionStart for in-process subagents before SQLite
                # or transcript_full.jsonl has flushed. Subagents have an empty
                # lastUserInput while the parent agy session is already active
                # on this window; refuse to overwrite it.
                existing = session_map.get(session_window_key)
                if (
                    is_agy
                    and not str(payload.get("lastUserInput") or "").strip()
                    and isinstance(existing, dict)
                    and existing.get("provider") == "agy"
                    and existing.get("session_id")
                    and existing.get("session_id") != session_id
                ):
                    logger.info(
                        "Ignoring agy SessionStart without lastUserInput "
                        "(session_id=%s): window %s keeps existing session %s",
                        session_id,
                        session_window_key,
                        existing.get("session_id"),
                    )
                    return

                entry: dict[str, Any] = {
                    "session_id": session_id,
                    "cwd": cwd,
                    "window_name": window_name,
                    "provider": provider,
                    "started_at": time.time(),
                }
                if transcript_path:
                    entry["transcript_path"] = transcript_path
                session_map[session_window_key] = entry

                # Clean up old-format key ("session:window_name") if it exists.
                # Previous versions keyed by window_name instead of window_id.
                old_key = f"{tmux_session_name}:{window_name}"
                if old_key != session_window_key and old_key in session_map:
                    del session_map[old_key]
                    logger.info("Removed old-format session_map key: %s", old_key)

                from .utils import atomic_write_json

                atomic_write_json(map_file, session_map)
                logger.info(
                    "Updated session_map: %s -> provider=%s, session_id=%s, cwd=%s",
                    session_window_key,
                    provider,
                    session_id,
                    cwd,
                )
            finally:
                fcntl.flock(lock_f, fcntl.LOCK_UN)
    except OSError as e:
        logger.error("Failed to write session_map: %s", e)


def hook_main() -> None:
    """Process a Claude Code or agy hook event from stdin, or install hooks."""
    # Configure logging for the hook subprocess (main.py logging doesn't apply here)
    logging.basicConfig(
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        level=logging.DEBUG,
        stream=sys.stderr,
    )

    parser = argparse.ArgumentParser(
        prog="ccbot hook",
        description="Claude Code and Antigravity CLI (agy) session tracking hook",
    )
    parser.add_argument(
        "--install",
        action="store_true",
        help="Install hooks into ~/.claude/settings.json and ~/.gemini/config/hooks.json",
    )
    # Parse only known args to avoid conflicts with stdin JSON
    args, _ = parser.parse_known_args(sys.argv[2:])

    if args.install:
        logger.info("Hook install requested")
        sys.exit(_install_hook())

    # Normal hook processing: read JSON from stdin
    logger.debug("Processing hook event from stdin")
    try:
        payload = json.load(sys.stdin)
    except (json.JSONDecodeError, ValueError) as e:
        logger.warning("Failed to parse stdin JSON: %s", e)
        return

    if not isinstance(payload, dict):
        return

    is_agy = "conversationId" in payload or "hookEventName" in payload
    try:
        _process_hook_payload(payload, is_agy=is_agy)
    finally:
        # Antigravity CLI requires a JSON object on stdout for every hook call
        if is_agy:
            print("{}")
