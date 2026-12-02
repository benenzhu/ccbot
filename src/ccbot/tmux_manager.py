"""Tmux session/window management via libtmux.

Wraps libtmux to provide async-friendly operations on a single tmux session:
  - list_windows / find_window_by_name: discover Claude Code windows.
  - capture_pane: read terminal content (plain or with ANSI colors).
  - send_keys: forward user input or control keys to a window.
  - window_size / resize_window: read and pin a window's size.
  - create_window / kill_window: lifecycle management.

All blocking libtmux calls are wrapped in asyncio.to_thread().

Key class: TmuxManager (singleton instantiated as `tmux_manager`).
"""

from __future__ import annotations

import asyncio
import logging
import shlex
from dataclasses import dataclass
from pathlib import Path

import libtmux

from .config import SENSITIVE_ENV_VARS, config

logger = logging.getLogger(__name__)

# Guard against tmux 3.4 `send-keys` occasionally hanging in poll() and
# freezing PTB's sequential update dispatcher indefinitely.
SEND_KEYS_TIMEOUT = 60.0
SEND_KEYS_MAX_ATTEMPTS = 2


@dataclass
class TmuxWindow:
    """Information about a tmux window."""

    window_id: str
    window_name: str
    cwd: str  # Current working directory
    pane_current_command: str = ""  # Process running in active pane


class TmuxManager:
    """Manages tmux windows for Claude Code sessions."""

    def __init__(self, session_name: str | None = None):
        """Initialize tmux manager.

        Args:
            session_name: Name of the tmux session to use (default from config)
        """
        self.session_name = session_name or config.tmux_session_name
        self._server: libtmux.Server | None = None

    @property
    def server(self) -> libtmux.Server:
        """Get or create tmux server connection."""
        if self._server is None:
            self._server = libtmux.Server()
        return self._server

    def get_session(self) -> libtmux.Session | None:
        """Get the tmux session if it exists."""
        try:
            return self.server.sessions.get(session_name=self.session_name)
        except Exception:
            return None

    def get_or_create_session(self) -> libtmux.Session:
        """Get existing session or create a new one."""
        session = self.get_session()
        if session:
            self._scrub_session_env(session)
            return session

        # Create new session with main window named specifically
        session = self.server.new_session(
            session_name=self.session_name,
            start_directory=str(Path.home()),
        )
        # Rename the default window to the main window name
        if session.windows:
            session.windows[0].rename_window(config.tmux_main_window_name)
        self._scrub_session_env(session)
        return session

    @staticmethod
    def _scrub_session_env(session: libtmux.Session) -> None:
        """Remove sensitive env vars from the tmux session environment.

        Prevents new windows (and their child processes like Claude Code)
        from inheriting secrets such as TELEGRAM_BOT_TOKEN.
        """
        for var in SENSITIVE_ENV_VARS:
            try:
                session.unset_environment(var)
            except Exception:
                pass  # var not set in session env — nothing to remove

    async def list_windows(self) -> list[TmuxWindow]:
        """List all windows in the session with their working directories.

        Returns:
            List of TmuxWindow with window info and cwd
        """

        def _sync_list_windows() -> list[TmuxWindow]:
            windows = []
            session = self.get_session()

            if not session:
                return windows

            for window in session.windows:
                name = window.window_name or ""
                # Skip the main window (placeholder window)
                if name == config.tmux_main_window_name:
                    continue

                try:
                    # Get the active pane's current path and command
                    pane = window.active_pane
                    if pane:
                        cwd = pane.pane_current_path or ""
                        pane_cmd = pane.pane_current_command or ""
                    else:
                        cwd = ""
                        pane_cmd = ""

                    windows.append(
                        TmuxWindow(
                            window_id=window.window_id or "",
                            window_name=name,
                            cwd=cwd,
                            pane_current_command=pane_cmd,
                        )
                    )
                except Exception as e:
                    logger.debug(f"Error getting window info: {e}")

            return windows

        return await asyncio.to_thread(_sync_list_windows)

    async def find_window_by_name(self, window_name: str) -> TmuxWindow | None:
        """Find a window by its name.

        Args:
            window_name: The window name to match

        Returns:
            TmuxWindow if found, None otherwise
        """
        windows = await self.list_windows()
        for window in windows:
            if window.window_name == window_name:
                return window
        logger.debug("Window not found by name: %s", window_name)
        return None

    async def find_window_by_id(self, window_id: str) -> TmuxWindow | None:
        """Find a window by its tmux window ID (e.g. '@0', '@12').

        Args:
            window_id: The tmux window ID to match

        Returns:
            TmuxWindow if found, None otherwise
        """
        windows = await self.list_windows()
        for window in windows:
            if window.window_id == window_id:
                return window
        logger.debug("Window not found by id: %s", window_id)
        return None

    async def capture_pane(self, window_id: str, with_ansi: bool = False) -> str | None:
        """Capture the visible text content of a window's active pane.

        Args:
            window_id: The window ID to capture
            with_ansi: If True, capture with ANSI color codes

        Returns:
            The captured text, or None on failure.
        """
        if with_ansi:
            # Use async subprocess to call tmux capture-pane -e for ANSI colors
            try:
                proc = await asyncio.create_subprocess_exec(
                    "tmux",
                    "capture-pane",
                    "-e",
                    "-p",
                    "-t",
                    window_id,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                stdout, stderr = await proc.communicate()
                if proc.returncode == 0:
                    return stdout.decode("utf-8")
                logger.error(
                    f"Failed to capture pane {window_id}: {stderr.decode('utf-8')}"
                )
                return None
            except Exception as e:
                logger.error(f"Unexpected error capturing pane {window_id}: {e}")
                return None

        # Original implementation for plain text - wrap in thread
        def _sync_capture() -> str | None:
            session = self.get_session()
            if not session:
                return None
            try:
                window = session.windows.get(window_id=window_id)
                if not window:
                    return None
                pane = window.active_pane
                if not pane:
                    return None
                lines = pane.capture_pane()
                return "\n".join(lines) if isinstance(lines, list) else str(lines)
            except Exception as e:
                logger.error(f"Failed to capture pane {window_id}: {e}")
                return None

        return await asyncio.to_thread(_sync_capture)

    def _tmux_base_cmd(self) -> list[str]:
        """Base tmux CLI invocation honoring any custom server socket."""
        cmd = ["tmux"]
        if self._server is not None:
            socket_name = getattr(self._server, "socket_name", None)
            socket_path = getattr(self._server, "socket_path", None)
            if socket_name:
                cmd.extend(["-L", str(socket_name)])
            elif socket_path:
                cmd.extend(["-S", str(socket_path)])
        return cmd

    async def _run_send_keys(
        self,
        window_id: str,
        *args: str,
        timeout: float = SEND_KEYS_TIMEOUT,
        max_attempts: int = SEND_KEYS_MAX_ATTEMPTS,
    ) -> bool:
        """Run ``tmux send-keys`` with ``DEVNULL`` stdin, a timeout, and retry.

        If a ``tmux send-keys`` subprocess hangs, it is killed after ``timeout``
        seconds and retried once rather than blocking the bot forever.
        """
        cmd = [*self._tmux_base_cmd(), "send-keys", "-t", window_id, *args]
        for attempt in range(1, max_attempts + 1):
            proc: asyncio.subprocess.Process | None = None
            try:
                proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                _, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
            except TimeoutError:
                if proc is not None and proc.returncode is None:
                    proc.kill()
                    await proc.wait()
                logger.warning(
                    "tmux send-keys timed out after %.1fs for window %s (attempt %d/%d)",
                    timeout,
                    window_id,
                    attempt,
                    max_attempts,
                )
                continue
            except OSError as e:
                logger.error("Failed to launch tmux send-keys for %s: %s", window_id, e)
                return False

            if proc.returncode == 0:
                return True
            err_msg = stderr.decode("utf-8", errors="replace").strip()
            logger.error(
                "tmux send-keys failed for window %s (rc=%d): %s",
                window_id,
                proc.returncode,
                err_msg,
            )
            return False

        logger.error(
            "tmux send-keys timed out for window %s after %d attempts",
            window_id,
            max_attempts,
        )
        return False

    async def send_keys(
        self, window_id: str, text: str, enter: bool = True, literal: bool = True
    ) -> bool:
        """Send keys to a specific window.

        Args:
            window_id: The window ID to send to
            text: Text to send
            enter: Whether to press enter after the text
            literal: If True, send text literally. If False, interpret special keys
                     like "Up", "Down", "Left", "Right", "Escape", "Enter".

        Returns:
            True if successful, False otherwise
        """
        if literal and enter:
            # Split into text + delay + Enter.
            # Claude Code's TUI sometimes interprets a rapid-fire Enter
            # (arriving in the same input batch as the text) as a newline
            # rather than submit.  A 500ms gap lets the TUI process the
            # text before receiving Enter.
            # Claude Code's ! command mode: send "!" first so the TUI
            # switches to bash mode, wait 1s, then send the rest.
            if text.startswith("!"):
                if not await self._run_send_keys(window_id, "-l", "--", "!"):
                    return False
                rest = text[1:]
                if rest:
                    await asyncio.sleep(1.0)
                    if not await self._run_send_keys(window_id, "-l", "--", rest):
                        return False
            elif text:
                if not await self._run_send_keys(window_id, "-l", "--", text):
                    return False
            await asyncio.sleep(0.5)
            return await self._run_send_keys(window_id, "Enter")

        # Other cases: special keys (literal=False) or no-enter
        if literal:
            if not text:
                return True
            return await self._run_send_keys(window_id, "-l", "--", text)

        args: list[str] = []
        if text:
            args.append(text)
        if enter:
            args.append("Enter")
        if not args:
            return True
        return await self._run_send_keys(window_id, *args)

    async def rename_window(self, window_id: str, new_name: str) -> bool:
        """Rename a tmux window by its ID."""

        def _sync_rename() -> bool:
            session = self.get_session()
            if not session:
                return False
            try:
                window = session.windows.get(window_id=window_id)
                if not window:
                    return False
                window.rename_window(new_name)
                logger.info("Renamed window %s to '%s'", window_id, new_name)
                return True
            except Exception as e:
                logger.error(f"Failed to rename window {window_id}: {e}")
                return False

        return await asyncio.to_thread(_sync_rename)

    async def window_size(self, window_id: str) -> tuple[int, int] | None:
        """A window's (width, height) in cells; None if it is gone."""

        def _sync_size() -> tuple[int, int] | None:
            result = self.server.cmd(
                "display-message",
                "-p",
                "-t",
                window_id,
                "#{window_width} #{window_height}",
            )
            try:
                width, height = (int(n) for n in result.stdout[0].split())
            except (IndexError, ValueError):
                return None
            return width, height

        return await asyncio.to_thread(_sync_size)

    async def resize_window(self, window_id: str, width: int, height: int) -> bool:
        """Resize a window; it keeps the size (window-size manual) until resized."""

        def _sync_resize() -> bool:
            result = self.server.cmd(
                "resize-window", "-t", window_id, "-x", str(width), "-y", str(height)
            )
            if result.stderr:
                logger.error(f"Failed to resize window {window_id}: {result.stderr}")
                return False
            logger.info("Resized window %s to %dx%d", window_id, width, height)
            return True

        return await asyncio.to_thread(_sync_resize)

    async def kill_window(self, window_id: str) -> bool:
        """Kill a tmux window by its ID."""

        def _sync_kill() -> bool:
            session = self.get_session()
            if not session:
                return False
            try:
                window = session.windows.get(window_id=window_id)
                if not window:
                    return False
                window.kill()
                logger.info("Killed window %s", window_id)
                return True
            except Exception as e:
                logger.error(f"Failed to kill window {window_id}: {e}")
                return False

        return await asyncio.to_thread(_sync_kill)

    async def create_window(
        self,
        work_dir: str,
        window_name: str | None = None,
        start_claude: bool = True,
        resume_session_id: str | None = None,
        fork_session_id: str | None = None,
        provider: str = "claude",
    ) -> tuple[bool, str, str, str]:
        """Create a new tmux window and optionally start Claude Code or agy.

        Args:
            work_dir: Working directory for the new window
            window_name: Optional window name (defaults to directory name)
            start_claude: Whether to start the agent CLI command
            resume_session_id: If set, resume this session ID
            fork_session_id: Fork the resumed session into this new UUID (Claude only)
            provider: Agent CLI backend ("claude" or "agy")

        Returns:
            Tuple of (success, message, window_name, window_id)
        """
        if fork_session_id and not resume_session_id:
            return False, "Fork requires a session to resume", "", ""
        if fork_session_id and provider == "agy":
            return False, "Fork is not supported for agy sessions", "", ""

        # Validate directory first
        path = Path(work_dir).expanduser().resolve()
        if not path.exists():
            return False, f"Directory does not exist: {work_dir}", "", ""
        if not path.is_dir():
            return False, f"Not a directory: {work_dir}", "", ""

        # Create window name, adding suffix if name already exists
        final_window_name = window_name if window_name else path.name

        # Check for existing window name
        base_name = final_window_name
        counter = 2
        while await self.find_window_by_name(final_window_name):
            final_window_name = f"{base_name}-{counter}"
            counter += 1

        # Create window in thread
        def _create_and_start() -> tuple[bool, str, str, str]:
            session = self.get_or_create_session()
            try:
                # Create new window
                window = session.new_window(
                    window_name=final_window_name,
                    start_directory=str(path),
                )

                wid = window.window_id or ""

                # Prevent the agent CLI from overriding window name
                window.set_window_option("allow-rename", "off")

                # Start agent CLI if requested
                if start_claude:
                    pane = window.active_pane
                    if pane:
                        if provider == "agy":
                            cmd = config.agy_command
                            if resume_session_id:
                                cmd = (
                                    f"{cmd} --conversation "
                                    f"{shlex.quote(resume_session_id)}"
                                )
                        else:
                            cmd = config.claude_command
                            if resume_session_id:
                                cmd = f"{cmd} --resume {shlex.quote(resume_session_id)}"
                            if fork_session_id:
                                cmd = (
                                    f"{cmd} --fork-session"
                                    f" --session-id {shlex.quote(fork_session_id)}"
                                )
                        pane.send_keys(cmd, enter=True)

                logger.info(
                    "Created window '%s' (id=%s, provider=%s) at %s",
                    final_window_name,
                    wid,
                    provider,
                    path,
                )
                return (
                    True,
                    f"Created window '{final_window_name}' at {path}",
                    final_window_name,
                    wid,
                )

            except Exception as e:
                logger.error(f"Failed to create window: {e}")
                return False, f"Failed to create window: {e}", "", ""

        return await asyncio.to_thread(_create_and_start)


# Global instance with default session name
tmux_manager = TmuxManager()
