"""Application configuration — reads env vars and exposes a singleton.

Loads TELEGRAM_BOT_TOKEN, TELEGRAM_SUBAGENT_BOT_TOKEN, ALLOWED_USERS, tmux/Claude
paths, and monitoring intervals from environment variables (with .env support).
.env loading priority: local .env (cwd) > $CCBOT_DIR/.env (default ~/.ccbot).
The module-level `config` instance is imported by nearly every other module.

Key class: Config (singleton instantiated as `config`).
"""

import logging
import os
from pathlib import Path

from dotenv import load_dotenv

from .utils import ccbot_dir

logger = logging.getLogger(__name__)

# Env vars that must not leak to child processes (e.g. Claude Code via tmux)
SENSITIVE_ENV_VARS = {
    "TELEGRAM_BOT_TOKEN",
    "TELEGRAM_SUBAGENT_BOT_TOKEN",
    "ALLOWED_USERS",
    "OPENAI_API_KEY",
    "AZURE_SPEECH_KEY",
    "VOLCANO_TTS_ACCESS_KEY",
    "VOLCANO_TTS_API_KEY",
    "CCBOT_ALERT_WEBHOOK",
}


class Config:
    """Application configuration loaded from environment variables."""

    def __init__(self) -> None:
        self.config_dir = ccbot_dir()
        self.config_dir.mkdir(parents=True, exist_ok=True)

        # Load .env: local (cwd) takes priority over config_dir
        # load_dotenv default override=False means first-loaded wins
        local_env = Path(".env")
        global_env = self.config_dir / ".env"
        if local_env.is_file():
            load_dotenv(local_env)
            logger.debug("Loaded env from %s", local_env.resolve())
        if global_env.is_file():
            load_dotenv(global_env)
            logger.debug("Loaded env from %s", global_env)

        self.telegram_bot_token: str = os.getenv("TELEGRAM_BOT_TOKEN") or ""
        if not self.telegram_bot_token:
            raise ValueError("TELEGRAM_BOT_TOKEN environment variable is required")

        # A second bot whose private chat shows the subagent topics, so they
        # don't crowd the main chat (and have a rate limit of their own)
        self.subagent_bot_token: str = os.getenv("TELEGRAM_SUBAGENT_BOT_TOKEN") or ""
        if not self.subagent_bot_token:
            raise ValueError(
                "TELEGRAM_SUBAGENT_BOT_TOKEN environment variable is required"
            )
        if self.subagent_bot_token == self.telegram_bot_token:
            raise ValueError(
                "TELEGRAM_SUBAGENT_BOT_TOKEN must be another bot's token than "
                "TELEGRAM_BOT_TOKEN"
            )

        allowed_users_str = os.getenv("ALLOWED_USERS", "")
        if not allowed_users_str:
            raise ValueError("ALLOWED_USERS environment variable is required")
        try:
            self.allowed_users: set[int] = {
                int(uid.strip()) for uid in allowed_users_str.split(",") if uid.strip()
            }
        except ValueError as e:
            raise ValueError(
                f"ALLOWED_USERS contains non-numeric value: {e}. "
                "Expected comma-separated Telegram user IDs."
            ) from e

        # Tmux session name and window naming
        self.tmux_session_name = os.getenv("TMUX_SESSION_NAME", "ccbot")
        self.tmux_main_window_name = "__main__"

        # Claude command to run in new windows
        self.claude_command = os.getenv("CLAUDE_COMMAND", "claude")

        # Antigravity CLI (agy) command and data directory
        self.agy_command = os.getenv(
            "AGY_COMMAND", "agy --dangerously-skip-permissions"
        )
        agy_data_dir = os.getenv("AGY_DATA_DIR")
        if agy_data_dir:
            self.agy_data_dir = Path(agy_data_dir)
        else:
            self.agy_data_dir = Path.home() / ".gemini" / "antigravity-cli"
        self.agy_brain_path = self.agy_data_dir / "brain"
        self.agy_cache_path = self.agy_data_dir / "cache"

        # All state files live under config_dir
        self.state_file = self.config_dir / "state.json"
        self.session_map_file = self.config_dir / "session_map.json"
        self.monitor_state_file = self.config_dir / "monitor_state.json"

        # Claude Code session monitoring configuration
        # Support custom projects path for Claude variants (e.g., cc-mirror, zai)
        # Priority: CCBOT_CLAUDE_PROJECTS_PATH > CLAUDE_CONFIG_DIR/projects > default
        custom_projects_path = os.getenv("CCBOT_CLAUDE_PROJECTS_PATH")
        claude_config_dir = os.getenv("CLAUDE_CONFIG_DIR")

        if custom_projects_path:
            self.claude_projects_path = Path(custom_projects_path)
        elif claude_config_dir:
            self.claude_projects_path = Path(claude_config_dir) / "projects"
        else:
            self.claude_projects_path = Path.home() / ".claude" / "projects"

        self.monitor_poll_interval = float(os.getenv("MONITOR_POLL_INTERVAL", "2.0"))

        # Display user messages in history and real-time notifications
        # When True, user messages are shown with a 👤 prefix
        self.show_user_messages = (
            os.getenv("CCBOT_SHOW_USER_MESSAGES", "true").lower() != "false"
        )

        # Show tool call notifications (tool_use/tool_result) in Telegram
        # When False, only text responses, thinking, and interactive prompts are sent
        self.show_tool_calls = (
            os.getenv("CCBOT_SHOW_TOOL_CALLS", "true").lower() != "false"
        )

        # Send Claude's thinking blocks ("∴ Thinking…") to Telegram. Off by
        # default: the replies and tool calls say enough. Narration (progress
        # updates that arrive as thinking blocks) is always sent.
        self.show_thinking = os.getenv("CCBOT_SHOW_THINKING", "").lower() == "true"

        # Send a status message ("Zesting…") when Claude starts working. Off by
        # default: the 👤 echo of the user's message shows the turn started.
        self.show_status = os.getenv("CCBOT_SHOW_STATUS", "").lower() == "true"

        # Send each subagent Claude starts to a read-only topic of its own
        # (sub-<parent>-<task>), tool calls included
        self.subagent_topics = (
            os.getenv("CCBOT_SUBAGENT_TOPICS", "true").lower() != "false"
        )

        # Compact history replay (resume with replay): drop thinking and tool
        # call messages, leaving one divider line per run of dropped blocks.
        # When False, the replay sends the full transcript.
        self.replay_compact = (
            os.getenv("CCBOT_REPLAY_COMPACT", "true").lower() != "false"
        )

        # Show hidden (dot) directories in directory browser
        self.show_hidden_dirs = (
            os.getenv("CCBOT_SHOW_HIDDEN_DIRS", "").lower() == "true"
        )

        # Send markdown tables as native Telegram tables (Bot API 10.1
        # sendRichMessage). When False, or when the API call fails, tables
        # are rendered to PNG images instead.
        self.native_tables = os.getenv("CCBOT_NATIVE_TABLES", "true").lower() != "false"

        # How long /btw waits for Claude Code's side-question panel to settle.
        self.btw_timeout = float(os.getenv("CCBOT_BTW_TIMEOUT", "120"))

        # WeCom group-bot webhook URL; told when flood control stops ccbot
        self.alert_webhook_url: str = os.getenv("CCBOT_ALERT_WEBHOOK", "")

        # OpenAI API for voice message transcription (optional)
        self.openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
        self.openai_base_url: str = os.getenv(
            "OPENAI_BASE_URL", "https://api.openai.com/v1"
        )

        # Text-to-speech: read each assistant reply aloud as a voice message
        # (optional, off by default).
        self.tts_enabled = os.getenv("CCBOT_TTS", "").lower() == "true"
        # Provider: "openai" (uses OPENAI_API_KEY/OPENAI_BASE_URL),
        # "azure" (uses AZURE_SPEECH_KEY/AZURE_SPEECH_REGION, free F0 tier),
        # or "volcano" (火山引擎豆包语音, uses VOLCANO_TTS_* vars)
        self.tts_provider = os.getenv("CCBOT_TTS_PROVIDER", "openai")
        self.tts_model = os.getenv("CCBOT_TTS_MODEL", "gpt-4o-mini-tts")
        # Empty means provider default (openai: alloy, azure: zh-CN-XiaoxiaoNeural,
        # volcano: zh_female_vv_uranus_bigtts / Vivi 2.0)
        self.tts_voice = os.getenv("CCBOT_TTS_VOICE", "")
        # Azure F0 caps a single request at 3000 chars; OpenAI at 4096
        self.tts_max_chars = int(os.getenv("CCBOT_TTS_MAX_CHARS", "3000"))
        # Long replies are split at sentence boundaries into segments of at
        # most this many chars, synthesized in parallel and sent in order,
        # so the first voice bubble arrives quickly. 0 disables splitting.
        self.tts_segment_chars = int(os.getenv("CCBOT_TTS_SEGMENT_CHARS", "180"))
        # Playback speed ratio, 1.0 = normal (volcano supports 0.5-2.0)
        self.tts_speed = float(os.getenv("CCBOT_TTS_SPEED", "1.0"))
        self.azure_speech_key: str = os.getenv("AZURE_SPEECH_KEY", "")
        self.azure_speech_region: str = os.getenv("AZURE_SPEECH_REGION", "eastasia")
        # Volcano Engine (豆包语音) v3 API. Auth is either app_id + access_key
        # (classic console) or api_key alone (new console).
        self.volcano_tts_app_id: str = os.getenv("VOLCANO_TTS_APP_ID", "")
        self.volcano_tts_access_key: str = os.getenv("VOLCANO_TTS_ACCESS_KEY", "")
        self.volcano_tts_api_key: str = os.getenv("VOLCANO_TTS_API_KEY", "")
        # seed-tts-2.0 (3元/万字符) | seed-tts-1.0 | seed-icl-2.0 (声音复刻)
        self.volcano_tts_resource_id: str = os.getenv(
            "VOLCANO_TTS_RESOURCE_ID", "seed-tts-2.0"
        )

        # Scrub sensitive vars from os.environ so child processes never inherit them.
        # Values are already captured in Config attributes above.
        for var in SENSITIVE_ENV_VARS:
            os.environ.pop(var, None)

        logger.debug(
            "Config initialized: dir=%s, token=%s..., allowed_users=%d, "
            "tmux_session=%s, claude_projects_path=%s",
            self.config_dir,
            self.telegram_bot_token[:8],
            len(self.allowed_users),
            self.tmux_session_name,
            self.claude_projects_path,
        )

    def is_user_allowed(self, user_id: int) -> bool:
        """Check if a user is in the allowed list."""
        return user_id in self.allowed_users


config = Config()
