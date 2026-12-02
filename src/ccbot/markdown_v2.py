"""Markdown → Telegram MarkdownV2 conversion layer.

Wraps `telegramify_markdown` and adds special handling for expandable
blockquotes (delimited by sentinel tokens from TranscriptParser).
Expandable quotes are escaped and formatted as Telegram >…|| syntax
separately, so the library doesn't mangle them.

Key function: convert_markdown(text) → MarkdownV2 string.
"""

import re
from collections.abc import Iterable

import mistletoe
from mistletoe import block_token
from mistletoe.block_token import BlockCode, remove_token
from telegramify_markdown import _update_block, escape_latex
from telegramify_markdown import markdown as tg_markdown
from telegramify_markdown.render import TelegramMarkdownRenderer

from .transcript_parser import TranscriptParser

_TABLE_SEP_RE = re.compile(r"^[\s|:\-]+$")


def _split_table_row(line: str) -> list[str]:
    """Split a table row by pipes, respecting escaped pipes (\\|)."""
    content = line.strip().strip("|")
    cells = re.split(r"(?<!\\)\|", content)
    return [cell.strip().replace("\\|", "|") for cell in cells]


ParsedTable = tuple[list[str], list[list[str]]]
"""(headers, rows) — each row is a list of cell strings aligned to headers."""


def _scan_tables(text: str) -> list[tuple[int, int, ParsedTable]]:
    """Locate markdown tables in text.

    Returns a list of (start_line_idx, end_line_idx_exclusive, (headers, rows))
    tuples. Skips tables inside fenced code blocks.
    """
    lines = text.split("\n")
    found: list[tuple[int, int, ParsedTable]] = []
    i = 0
    in_code_block = False

    while i < len(lines):
        stripped = lines[i].strip()

        if stripped.startswith("```"):
            in_code_block = not in_code_block
            i += 1
            continue

        if in_code_block:
            i += 1
            continue

        # Header row candidate
        if (
            stripped.startswith("|")
            and stripped.endswith("|")
            and "|" in stripped[1:-1]
            and i + 1 < len(lines)
        ):
            sep_line = lines[i + 1].strip()
            if sep_line.startswith("|") and _TABLE_SEP_RE.match(sep_line):
                headers = _split_table_row(stripped)
                start = i
                i += 2
                rows: list[list[str]] = []
                while i < len(lines):
                    data_line = lines[i].strip()
                    if data_line.startswith("|") and data_line.endswith("|"):
                        rows.append(_split_table_row(data_line))
                        i += 1
                    else:
                        break
                found.append((start, i, (headers, rows)))
                continue

        i += 1

    return found


def extract_markdown_tables(text: str) -> tuple[str, list[ParsedTable]]:
    """Strip markdown tables from text and return them separately.

    Returns (text_without_tables, [(headers, rows), ...]). Each removed table
    leaves a single blank line at its position so surrounding content stays
    visually separated. Use this when you want to render tables as images
    (or some other non-text form) instead of inlining them.

    Tables inside fenced code blocks are preserved.
    """
    matches = _scan_tables(text)
    if not matches:
        return text, []

    lines = text.split("\n")
    tables: list[ParsedTable] = []
    out: list[str] = []
    cursor = 0
    for start, end, table in matches:
        out.extend(lines[cursor:start])
        out.append("")  # placeholder so adjacent text doesn't collapse
        tables.append(table)
        cursor = end
    out.extend(lines[cursor:])
    return "\n".join(out), tables


def split_text_by_tables(text: str) -> list[str | ParsedTable]:
    """Split text into an ordered list of prose strings and parsed tables.

    Keeps each table at its original position so the caller can send
    prose → table → prose as separate messages in reading order. Prose
    segments that are empty after stripping are dropped. Tables inside
    fenced code blocks are left in the prose untouched.
    """
    matches = _scan_tables(text)
    if not matches:
        return [text]

    lines = text.split("\n")
    segments: list[str | ParsedTable] = []
    cursor = 0
    for start, end, table in matches:
        prose = "\n".join(lines[cursor:start])
        if prose.strip():
            segments.append(prose)
        segments.append(table)
        cursor = end
    tail = "\n".join(lines[cursor:])
    if tail.strip():
        segments.append(tail)
    return segments


def table_to_markdown(table: ParsedTable) -> str:
    """Serialize a parsed table back to GitHub-flavored pipe syntax.

    Used to send tables through Telegram's rich message API, whose Markdown
    mode renders pipe tables natively. Pipes inside cells are escaped and
    ragged rows are padded so every row has the header's column count.
    """
    headers, rows = table
    width = max([len(headers)] + [len(r) for r in rows]) if headers else 0

    def cell(s: str) -> str:
        return s.replace("|", "\\|").replace("\n", " ").strip()

    def row(cells: list[str]) -> str:
        padded = list(cells) + [""] * (width - len(cells))
        return "| " + " | ".join(cell(c) for c in padded) + " |"

    lines = [row(headers), "|" + "---|" * width]
    lines.extend(row(r) for r in rows)
    return "\n".join(lines)


def convert_markdown_tables(text: str) -> str:
    """Convert markdown tables to card-style key-value format.

    Telegram has no table rendering. This converts each row into a card
    with **Header**: value pairs, separated by horizontal lines — similar
    to how Claude Code renders tables in narrow terminals. Used as a text
    fallback when image rendering isn't applied.

    Skips tables inside code blocks.
    """
    matches = _scan_tables(text)
    if not matches:
        return text

    lines = text.split("\n")
    out: list[str] = []
    cursor = 0
    separator = "────────────"
    for start, end, (headers, rows) in matches:
        out.extend(lines[cursor:start])
        cards: list[str] = []
        for row in rows:
            card_lines: list[str] = []
            for j, header in enumerate(headers):
                value = row[j] if j < len(row) else ""
                if value:
                    card_lines.append(f"**{header}**: {value}")
                else:
                    card_lines.append(f"**{header}**: —")
            cards.append("\n".join(card_lines))
        out.append(f"\n{separator}\n".join(cards))
        cursor = end
    out.extend(lines[cursor:])
    return "\n".join(out)


_EXPQUOTE_RE = re.compile(
    re.escape(TranscriptParser.EXPANDABLE_QUOTE_START)
    + r"([\s\S]*?)"
    + re.escape(TranscriptParser.EXPANDABLE_QUOTE_END)
)

# Characters that must be escaped in Telegram MarkdownV2 plain text
_MDV2_ESCAPE_RE = re.compile(r"([_*\[\]()~`>#+\-=|{}.!\\])")


def _escape_mdv2(text: str) -> str:
    """Escape special characters for Telegram MarkdownV2."""
    return _MDV2_ESCAPE_RE.sub(r"\\\1", text)


# Max rendered chars for a single expandable quote block.
# Leaves room for surrounding text within Telegram's 4096 char message limit.
_EXPQUOTE_MAX_RENDERED = 3800


def _render_expandable_quote(m: re.Match[str]) -> str:
    """Render an expandable blockquote block in raw MarkdownV2.

    Truncates the rendered output to _EXPQUOTE_MAX_RENDERED chars
    to ensure the final message fits within Telegram's 4096 limit.
    """
    inner = m.group(1)
    escaped = _escape_mdv2(inner)
    lines = escaped.split("\n")
    # Build quoted lines, truncating if needed to stay within budget
    built: list[str] = []
    total_len = 0
    suffix = "\n>… \\(truncated\\)||"
    budget = _EXPQUOTE_MAX_RENDERED - len(suffix)
    truncated = False
    for line in lines:
        # +1 for ">" prefix, +1 for "\n" separator
        line_cost = 1 + len(line) + 1
        if total_len + line_cost > budget:
            # Try to fit a partial line
            remaining = budget - total_len - 2  # -2 for ">" and "\n"
            if remaining > 20:
                built.append(f">{line[:remaining]}")
            truncated = True
            break
        built.append(f">{line}")
        total_len += line_cost
    if truncated:
        return "\n".join(built) + suffix
    return "\n".join(built) + "||"


class _PlainHeadingRenderer(TelegramMarkdownRenderer):
    """TelegramMarkdownRenderer with ccbot's Telegram MarkdownV2 fixes.

    - Headings render as plain bold text instead of emoji-prefixed lines.
    - Blockquotes inside list items stay at column 0 (Telegram rejects
      indented ``>`` / ``**>`` as an unescaped reserved character).
    - Nested blockquotes flatten into ``>\\>`` lines (Telegram forbids
      nested ``>>`` / ``>**>`` and duplicate ``||`` closers).
    """

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)  # type: ignore[arg-type]
        self._quote_depth = 0

    def render_heading(
        self, token: block_token.Heading, max_line_length: int
    ) -> Iterable[str]:
        line = next(
            iter(
                self.span_to_lines(
                    token.children,  # type: ignore[arg-type]
                    max_line_length=max_line_length,
                )
            ),
            "",
        )
        if token.closing_sequence:
            line += " " + token.closing_sequence
        if not line:
            return []
        return [tg_markdown.bold(line)]

    def render_quote(
        self, token: block_token.Quote, max_line_length: int
    ) -> Iterable[str]:
        if self._quote_depth > 0:
            max_child_len = max_line_length - 2 if max_line_length else None
            self._quote_depth += 1
            try:
                lines = list(
                    self.blocks_to_lines(
                        token.children,  # type: ignore[arg-type]
                        max_line_length=max_child_len,  # type: ignore[arg-type]
                    )
                )
            finally:
                self._quote_depth -= 1
            yield from self.prefix_lines(
                lines or [""],
                first_line_prefix="\\> ",
                following_line_prefix="\\> ",
            )
            return

        self._quote_depth += 1
        try:
            yield from super().render_quote(token, max_line_length)
        finally:
            self._quote_depth -= 1

    def render_list_item(
        self, token: block_token.ListItem, max_line_length: int
    ) -> Iterable[str]:
        token_origin = str(token.leader).strip()
        if token_origin.endswith("."):
            if not token.leader.endswith(" "):
                token.leader += " "
            token.leader = tg_markdown.escape(token.leader)
        else:
            token.leader = tg_markdown.escape("⦁")

        if self.normalize_whitespace:
            prepend = len(token.leader) + 1
            indentation = 0
        else:
            prepend = token.prepend
            indentation = token.indentation
        max_child_len = max_line_length - prepend if max_line_length else None
        lines = list(
            self.blocks_to_lines(
                token.children,  # type: ignore[arg-type]
                max_line_length=max_child_len,  # type: ignore[arg-type]
            )
        )
        first_prefix = (
            " " * indentation
            + token.leader
            + " " * (prepend - len(token.leader) - indentation)
        )
        following_prefix = " " * prepend

        is_first = True
        for line in lines or [""]:
            if line.startswith((">", "**>")):
                # Telegram requires blockquote markers at column 0.
                if is_first:
                    bullet = first_prefix.rstrip()
                    if bullet:
                        yield bullet
                    is_first = False
                yield line
                continue
            prefix = first_prefix if is_first else following_prefix
            is_first = False
            prefixed = prefix + line
            yield prefixed if not prefixed.isspace() else ""


def _markdownify(text: str) -> str:
    """Custom markdownify with our rendering rules.

    Wraps TelegramMarkdownRenderer directly (instead of calling
    telegramify_markdown.markdownify) so we can tweak token rules
    inside the context manager — reset_tokens() in __exit__ would
    otherwise undo any module-level changes.

    Custom rules:
      - Disable indented code blocks (only fenced ``` blocks are code).
      - Headings render as plain bold, no emoji prefix.
    """
    with _PlainHeadingRenderer(normalize_whitespace=False) as renderer:
        remove_token(BlockCode)
        content = escape_latex(text)
        document = mistletoe.Document(content)
        _update_block(document)
        return renderer.render(document)


def convert_markdown(text: str) -> str:
    """Convert standard Markdown to Telegram MarkdownV2 format.

    Expandable blockquote sections (marked by sentinel tokens from
    TranscriptParser) are extracted, escaped, and formatted separately
    so that telegramify_markdown doesn't mangle the >...|| syntax.
    Markdown tables outside them become cards; inside (tool output,
    thinking) they stay as written — the quote shows its text verbatim.
    """
    # Extract expandable quote blocks before telegramify
    segments: list[tuple[bool, str]] = []  # (is_quote, content)
    last_end = 0
    for m in _EXPQUOTE_RE.finditer(text):
        if m.start() > last_end:
            segments.append((False, text[last_end : m.start()]))
        segments.append((True, m.group(0)))
        last_end = m.end()
    if last_end < len(text):
        segments.append((False, text[last_end:]))

    if not segments:
        return _markdownify(convert_markdown_tables(text))

    parts: list[str] = []
    for is_quote, segment in segments:
        if is_quote:
            parts.append(_EXPQUOTE_RE.sub(_render_expandable_quote, segment))
        else:
            parts.append(_markdownify(convert_markdown_tables(segment)))
    return "".join(parts)
