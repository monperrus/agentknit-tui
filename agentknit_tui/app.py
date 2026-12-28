"""The Textual application that hosts an agentknit session.

Design
------

The agent loop (`agentknit.run_turn`) is synchronous and blocking, and emits
typed events through a session's `on_event` callback. We:

1. Build the agentknit session up front with an `on_event` that forwards
   every event onto a thread-safe `queue.Queue`.
2. Run each turn inside a Textual worker thread (`thread=True`), so the UI
   keeps animating (spinner, keystrokes) while the model thinks.
3. Drain the event queue on a short timer in the UI thread, decoding each
   event's pre-rendered ANSI string into a Rich renderable and appending it
   to the conversation log.

This keeps the engine untouched: the TUI is a pure subscriber to the same
event stream the REPL prints.

Multi-line input uses `TextArea` so users can paste and edit freely; Enter
submits, Shift/Ctrl/Alt+Enter or Ctrl+J inserts a newline. A CancelToken is wired to a
Ctrl+C / Escape / stop binding so a turn can be interrupted cooperatively.
"""

from __future__ import annotations

import contextlib
import errno
import inspect
import io
import json
import os
import queue
import shlex
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import agentknit
from agentknit import (
    CancelToken,
    create_client,
    init_session,
    load_specification,
)
from agentknit import _core as _ak_core
from agentknit._core import _TA_WARNING_RE, _build_resume_cmd, fmt_call
from agentknit.exceptions import RateLimitError
from agentknit.slash_commands import REGISTRY as _slash_registry
from rich import box
from rich.ansi import AnsiDecoder
from rich.console import Console, Group, RenderResult
from rich.markdown import (
    BlockQuote,
    CodeBlock,
    Heading,
    ListItem,
    Markdown,
    Paragraph,
    TableElement,
)
from rich.rule import Rule
from rich.segment import Segment
from rich.style import Style
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Span, Text
from textual import events, on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.geometry import Offset
from textual.message import Message
from textual.reactive import reactive
from textual.selection import Selection
from textual.strip import Strip
from textual.widgets import Header, Label, RichLog, TextArea

from ._history import PromptHistory
from ._mail import linkify_bare_emails

if TYPE_CHECKING:
    from textual.events import Key

# Side questions while a turn runs need agentknit's side_query; with an older
# agentknit, input stays ignored while busy, as before.
_side_query: Callable[..., str] | None = getattr(agentknit, "side_query", None)

# Who a non-operator turn is from (agent-inbox) goes to run_turn(sender=); an
# agentknit without it runs the turn without the sender rather than failing.
_RUN_TURN_TAKES_SENDER = "sender" in inspect.signature(agentknit.run_turn).parameters

# Drains the control socket's inbox; None when the engine has no such feature
# (an older agentknit).  poll_control_message keeps the message's id (for
# result requests) and sender; an engine without it is read through
# poll_control_inbox, which drops both.
_poll_control_message: Callable[..., Any] | None = getattr(
    agentknit, "poll_control_message", None)
_poll_control_inbox: Callable[..., str | None] | None = getattr(
    agentknit, "poll_control_inbox", None)
_report_control_result: Callable[..., None] | None = getattr(
    agentknit, "report_control_result", None)


def _is_unbindable_control_socket(exc: BaseException) -> bool:
    """True when *exc* is the control socket's bind being refused by the OS.

    ``init_session(control_socket=True)`` binds a unix socket, and a sandbox
    may deny that (nono grants no such path: EACCES, or EPERM under
    Landlock). Only that case is retried without a socket; any other
    failure of ``init_session`` is a real one and is raised again.
    """
    return isinstance(exc, OSError) and exc.errno in (errno.EACCES, errno.EPERM)

# ── event envelope ────────────────────────────────────────────────────────────


class _ControlTurn(NamedTuple):
    """A message taken from the control socket's inbox, about to run as a turn.

    `sender` is None for a message the operator is understood to have written.
    """

    message: str
    sender: dict[str, str] | None


@dataclass
class _QueuedEvent:
    """One agentknit event, marshalled from the worker thread to the UI thread."""

    event_type: str
    data: dict


# Events whose `data["fmt"]` we print verbatim. Others are interpreted by the
# UI directly (see `_apply_event`).
_PASSTHROUGH_EVENTS = {
    "tool_call",
    "tool_result",
    "reasoning_delta",
    "content_stream_end",
    "reasoning_stream_end",
    "provider_pinned",
    "cache_cold",
    "session_resumed",
    "token_limit",
}

# Resume replay rebuilds the log from the resumed session's *messages*, not
# from journal `event` records: tool_start/tool_end are checkpoint records
# about side-effect state, not the transcript (some providers inject text
# blocks into tool content), so assistant tool_calls + tool messages are the
# faithful pairing.
_REPLAY_CAP = 4000
_REPLAY_TAIL_MSG = "… earlier history in session log"

# The context window the TUI assumes when the model spec names none: the
# budget the model is told about, and the denominator of the status bar's
# context fill.  agentknit applies the same default (its
# DEFAULT_CONTEXT_WINDOW); the TUI sets it itself so the schema it hands over
# is complete whatever agentknit version is installed.  A spec's
# `context_window` or `token_awareness_budget_tokens` wins over this.
_DEFAULT_CONTEXT_WINDOW = 400_000

# Where compaction starts when the spec names no `compaction_trigger_tokens`:
# this share of the context window.  agentknit applies the same rule (its
# DEFAULT_COMPACTION_TRIGGER_SHARE); the TUI sets it itself for the same
# reason as the window above.  A spec's explicit `compaction_trigger_tokens`
# wins.
_DEFAULT_COMPACTION_TRIGGER_SHARE = 0.80

# Executable names that take the model as a positional argument, so the
# resume command must repeat it. Anything else (a wrapper script embedding
# the model) resumes with just `--session <id>`.
_TUI_CLI_NAMES = frozenset({"agentknit-tui"})

# Fallback width for the status bar's task line before the first layout pass.
_STATUS_FALLBACK_WIDTH = 80
# Braille spinner for the "working…" line above the prompt (as Claude Code).
_SPINNER_FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
_SPINNER_INTERVAL = 0.1


def _elapsed_text(elapsed: float) -> str:
    secs = int(elapsed)
    return f"{secs // 60}m{secs % 60:02d}s" if secs >= 60 else f"{secs}s"


def _activity_text(frame: int, elapsed: float, llm_elapsed: float,
                   tool_elapsed: float) -> Text:
    """The busy line: whole turn, current LLM call, and current tool call."""
    spin = _SPINNER_FRAMES[frame % len(_SPINNER_FRAMES)]
    return Text.assemble(
        (f"{spin} ", "bold yellow"),
        ("working…", "yellow"),
        (f" (turn {_elapsed_text(elapsed)} · llm {_elapsed_text(llm_elapsed)}"
         f" · tool {_elapsed_text(tool_elapsed)})", "dim"),
    )


class _TimingSink:
    """Forward durable records and surface only those that bracket work."""

    _RECORD_TYPES = frozenset({
        "model_request", "model_response", "tool_start", "tool_end",
    })

    def __init__(self, delegate: Any, on_record: Callable[[dict], None]) -> None:
        self._delegate = delegate
        self._on_record = on_record

    def append(self, record: dict) -> None:
        if self._delegate is not None:
            self._delegate.append(record)
        if record.get("type") in self._RECORD_TYPES:
            self._on_record(record)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._delegate, name)


# ── copy-safe markdown ────────────────────────────────────────────────────────


class _FlushMarkdown(Markdown):
    """Markdown whose rendered lines carry no copy-hostile padding.

    Rich's stock elements pad every line to the console width (paragraph
    ``justify="left"``, code blocks with ``padding=1``, headings centered),
    so a copied selection is trailed by a run of spaces on every line.
    These subclasses render flush-left/right-trimmed instead:

    * paragraphs and headings justify ``default`` (no padding),
    * code blocks render as bare syntax with zero padding,
    * block quotes keep their content but drop the ``▌`` gutter.

    Line structure (blank lines, wrapping) is identical to stock Markdown;
    only the horizontal filler differs.
    """

    class _Paragraph(Paragraph):
        def __rich_console__(self, console: Console, options: Any) -> RenderResult:
            self.text.justify = "default"
            # Rich carries a link's URL as Style(link=…) with no visual
            # styling, so a link looks exactly like its surroundings and
            # the operator cannot tell it is clickable (terminals only
            # decorate links on hover). Underline link text so it reads
            # as a link at a glance. Rich Spans are frozen dataclasses, so
            # rebuild the span list rather than mutate in place.
            self.text.spans = [
                Span(span.start, span.end,
                     span.style + Style(underline=True)
                     if isinstance(span.style, Style) and span.style.link
                     else span.style)
                for span in self.text.spans
            ]
            yield self.text

    class _Heading(Heading):
        LEVEL_ALIGN = {f"h{i}": "default" for i in range(1, 7)}

    class _CodeBlock(CodeBlock):
        def __rich_console__(self, console: Console, options: Any) -> RenderResult:
            code = str(self.text).rstrip()
            yield Syntax(code, self.lexer_name, theme=self.theme,
                         word_wrap=True, padding=0)

    class _BlockQuote(BlockQuote):
        def __rich_console__(self, console: Console, options: Any) -> RenderResult:
            # Render children directly (no render_lines) so nothing is padded
            # to the console width.
            yield from console.render(self.elements, options)

    class _ListItem(ListItem):
        def render_bullet(self, console: Console, options: Any) -> RenderResult:
            # Render children without render_lines (no width padding); a
            # leading "• " marks the item, wrapped rows align under it.
            new_line = Segment("\n")
            for first, line in enumerate(
                self._child_lines(console, options, indent=2)
            ):
                yield (Segment("• ") if first == 0 else Segment("  "))
                yield from line
                yield new_line

        def render_number(self, console: Console, options: Any, number: int,
                          last_number: int) -> RenderResult:
            number_width = len(str(last_number)) + 1
            new_line = Segment("\n")
            for first, line in enumerate(
                self._child_lines(console, options, indent=number_width)
            ):
                if first == 0:
                    yield Segment(f"{number}.".rjust(number_width) + " ")
                else:
                    yield Segment(" " * (number_width + 1))
                yield from line
                yield new_line

        def _child_lines(self, console: Console, options: Any,
                         *, indent: int) -> list[list[Segment]]:
            width = max(options.max_width - indent, 1)
            out: list[list[Segment]] = []
            for child in self.elements._renderables:  # noqa: SLF001
                segments = console.render(child, options.update(width=width))
                # Segment.split_lines consumes every line terminator, so the
                # lines of two children concatenate directly: an item whose
                # paragraph is followed by a nested list renders "text" then
                # the nested bullets, never a swallowed trailing segment.
                out.extend(list(line) for line in Segment.split_lines(segments))
            return out

    class _TableElement(TableElement):
        def __rich_console__(self, console: Console, options: Any) -> RenderResult:
            # show_edge=False drops the blank padding rows top/bottom.
            table = Table(
                box=box.SIMPLE,
                pad_edge=False,
                style="markdown.table.border",
                show_edge=False,
                collapse_padding=True,
            )
            if self.header is not None and self.header.row is not None:
                for column in self.header.row.cells:
                    heading = column.content.copy()
                    heading.stylize("markdown.table.header")
                    table.add_column(heading)
            if self.body is not None:
                for row in self.body.rows:
                    table.add_row(*[element.content for element in row.cells])
            yield table

    elements = {**Markdown.elements,
                "paragraph_open": _Paragraph,
                "heading_open": _Heading,
                "fence": _CodeBlock,
                "code_block": _CodeBlock,
                "blockquote_open": _BlockQuote,
                "list_item_open": _ListItem,
                "table_open": _TableElement}


def _fit_line(text: str, width: int) -> str:
    """Truncate *text* to exactly *width* cells, ellipsized when it does not fit."""
    if width <= 0:
        return ""
    if len(text) <= width:
        return text
    return text[:width - 1].rstrip() + "…"


# ── selectable conversation log ───────────────────────────────────────────────

# Characters that count as part of a word on double click, besides
# alphanumerics: paths, URLs, flags and dotted identifiers come out whole.
_WORD_CHARS = frozenset("_-./:@~+#%")


def _word_bounds(text: str, x: int) -> tuple[int, int]:
    """The ``[start, end)`` span of the word — or whitespace run — at cell *x*."""
    if not text:
        return 0, 0
    index = min(max(x, 0), len(text) - 1)

    def same_kind(pos: int) -> bool:
        char = text[pos]
        return char.isspace() if text[index].isspace() else (
            char.isalnum() or char in _WORD_CHARS)

    start = index
    while start > 0 and same_kind(start - 1):
        start -= 1
    end = index + 1
    while end < len(text) and same_kind(end):
        end += 1
    return start, end


class SelectableRichLog(RichLog):
    """A ``RichLog`` that supports character-accurate mouse drag selection.

    Stock ``RichLog`` renders strips without the per-cell ``offset`` style
    metadata Textual's compositor uses to map a mouse position to a
    character offset (``Log`` has it via ``Strip.apply_offsets``;
    ``RichLog`` does not). The result: any drag over the log degenerates to
    SELECT_ALL and no highlight is drawn, because the selection machinery
    cannot resolve where the selection starts or ends.

    Two overrides fix that:

    * ``render_line`` tags every strip with its (x, y) offset, so a drag
      produces a ``Selection`` with real character offsets and Textual
      highlights the selected span as you drag.
    * ``get_selection`` extracts the text from the stored strips, since the
      base ``Widget.get_selection`` inspects ``_render()``, which for a
      multi-line log is not the text either.

    Clicking behaves like a terminal rather than like a Textual widget:
    double click selects the word under the pointer, triple click the line,
    and neither steals keyboard focus from the prompt (see ``_on_click``
    and ``can_focus``).

    Scrolling is bottom-pinned by position instead of the stock
    ``auto_scroll`` (which jumps to the end on *every* write, ripping the
    view away from whatever you scrolled up to read while the agent keeps
    streaming). :meth:`write` checks whether the viewport sits at the
    bottom *before* appending; only then does it scroll after the write.
    Scrolling up detaches (new messages append silently), scrolling back
    to the bottom re-attaches. Textual's own ``anchor()`` is not used:
    its release/restore is unreliable across wheel and key scrolls.
    """

    # Clicking the log must not steal keyboard focus from the prompt. After
    # selecting text the operator pastes into the prompt; with the log
    # focusable (stock ``RichLog`` is) every copy → paste detoured through a
    # second click on the input, or pasted nothing at all. Keyboard scrolling
    # is unaffected: PageUp/PageDown are priority app bindings.
    can_focus = False

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # Pinning is driven by write() below; the stock per-write
        # scroll-to-end must stay off or it would fight the reader.
        self.auto_scroll = False

    def _pinned_to_end(self) -> bool:
        """Is the user sitting at (or scrolling toward) the bottom?"""
        if not self.size:
            return True
        # scroll_target_y, not scroll_offset: during an animated scroll the
        # target already says where the user is headed.
        return round(self.scroll_target_y) >= self.max_scroll_y

    def write(  # type: ignore[override]
        self,
        content: Any,
        width: int | None = None,
        expand: bool = False,
        shrink: bool = True,
        scroll_end: bool | None = None,
        animate: bool = False,
    ) -> Any:
        """Append content, following the end only if the reader is there.

        ``scroll_end=None`` (the default) applies the pin rule — follow when
        the viewport is at the bottom, hold position when it was scrolled
        up. An explicit ``True``/``False`` forces the behavior for that
        write.
        """
        follow = self._pinned_to_end() if scroll_end is None else scroll_end
        result = super().write(content, width=width, expand=expand, shrink=shrink,
                               scroll_end=False, animate=animate)
        if follow:
            # immediate=False: scroll after the refresh, when max_scroll_y
            # already accounts for the lines just appended.
            self.scroll_end(animate=animate, immediate=False, x_axis=False)
        return result

    def render_line(self, y: int) -> Strip:
        scroll_x, scroll_y = self.scroll_offset
        base = super().render_line(y).apply_offsets(scroll_x, scroll_y + y)
        selection = self.text_selection
        if selection is None:
            return base
        # While a selection is active, stylize the selected span directly
        # (offset metadata alone does not repaint with the selection style).
        span = selection.get_span(scroll_y + y)
        if span is None:
            return base
        start, end = span
        if end == -1:
            end = base.cell_length
        # Crop, do not divide: ``Strip.divide`` returns one strip per cut and
        # drops whatever follows the last one, so the tail of the line was
        # never painted and the cells to the right of the selection kept the
        # stale background.
        start = min(max(start, 0), base.cell_length)
        end = min(max(end, start), base.cell_length)
        head = base.crop(0, start)
        sel = base.crop(start, end)
        tail = base.crop(end, base.cell_length)
        # Rich style addition lets the right-hand operand win, so plain
        # apply_style(sel_style) leaves the segment's own background in
        # place (style + segment_style). Compose the other way round to
        # make the selection background visible on already-styled text —
        # but drop the selection style's *foreground*, which the theme
        # leaves as an alpha-0 color that renders as the background
        # itself (fg == bg ⇒ invisible text under selection).
        sel_style = self.screen.get_component_rich_style("screen--selection")
        bg_only = Style(bgcolor=sel_style.bgcolor, reverse=False)
        sel = Strip(
            [Segment(seg.text, seg.style + bg_only if seg.style else bg_only)
             for seg in sel._segments],
            sel.cell_length,
        )
        return Strip.join([head, sel, tail])

    def _cell_at(self, screen_x: int, screen_y: int) -> tuple[int, int] | None:
        """Content ``(row, col)`` under a screen position, clamped to the text.

        Textual's own mapping (``get_widget_and_offset_at``) is not used:
        on a *scrolled* log it reports columns far to the right of the
        pointer, so every drag selected an empty slice and nothing could be
        copied. Deriving the cell from the content region and the scroll
        offset is exact and needs no strip metadata.
        """
        region = self.content_region
        lines = self.lines
        if not lines:
            return None
        row = min(max(screen_y - region.y + int(self.scroll_y), 0), len(lines) - 1)
        text = lines[row].text
        col = screen_x - region.x + int(self.scroll_x)
        return row, min(max(col, 0), max(len(text) - 1, 0))

    def _drag_bounds(self, anchor: tuple[int, int],
                     cell: tuple[int, int]) -> tuple[Offset, Offset] | None:
        """Selection spanning *anchor* to *cell*, both ends included."""
        if anchor[0] != cell[0]:
            anchor, cell = sorted((anchor, cell))
        (start_row, start_col), (end_row, end_col) = anchor, cell
        lines = self.lines
        if not 0 <= start_row < len(lines) or not 0 <= end_row < len(lines):
            return None
        if (start_row, start_col) > (end_row, end_col):
            (start_row, start_col), (end_row, end_col) = (end_row, end_col), \
                (start_row, start_col)
        start = Offset(start_col, start_row)
        end = Offset(end_col + 1, end_row)  # the cell under the pointer counts
        return start, end

    def _click_bounds(
        self, event: events.Click, *, word: bool
    ) -> tuple[Offset, Offset] | None:
        """Span selected by a double (word) or triple (line) click.

        ``event`` arrives in widget space (border and padding included), so
        the content cell comes from subtracting ``gutter`` and adding the
        scroll offset. The x coordinate is clamped to the line's length: a
        click in the empty area right of the text would otherwise yield a
        start offset past the end of the line.
        """
        gutter = self.gutter
        scroll_x, scroll_y = self.scroll_offset
        y = event.y - gutter.top + int(scroll_y)
        lines = self.lines
        if not 0 <= y < len(lines):
            return None
        text = lines[y].text
        if not word:
            return Offset(0, y), Offset(len(text), y)
        x = min(max(event.x - gutter.left + int(scroll_x), 0), len(text))
        start, end = _word_bounds(text, x)
        return Offset(start, y), Offset(end, y)

    async def _on_click(self, event: events.Click) -> None:
        """Word on double click, line on triple click, like a terminal.

        This overrides the base ``Widget._on_click``, which maps a double
        click to *select the whole widget* and a triple click to *select
        every widget on screen*. On a conversation log that turns one
        habitual double click into "select the entire transcript", which is
        the opposite of what the operator wants.
        """
        if event.widget is self and event.chain > 1:
            # prevent_default is what actually keeps the base handler out:
            # Textual dispatches to the handler of *every* class in the MRO,
            # so without it Widget._on_click would still run its select-all
            # afterwards and overwrite the span.
            event.prevent_default()
            bounds = self._click_bounds(event, word=event.chain == 2)
            if bounds is not None:
                self.screen.selections = {self: Selection(*bounds)}
        await self.broker_event("click", event)

    def _forward_event(self, event: events.Event) -> None:
        """Keep the drag highlight in step with the pointer.

        The highlight is drawn from ``screen.selections``, which Textual fills
        from the ``offset`` metadata in our rendered strips. On a bottom-pinned
        log those strips are cached per scroll position, so the offsets are
        stale: dragging right made the span *shrink* (a pointer further right
        mapped to an earlier column) and the selection appeared to vanish.
        Copying already recomputed the span from the live pointer; the
        highlight needs the same treatment.

        Moves must be caught here rather than in a ``MouseMove`` handler: the
        screen consumes them and never dispatches them to widgets. The screen
        folds the move into its select state right after this returns, so the
        repair is deferred to the end of the frame to see the new pointer.
        """
        super()._forward_event(event)
        if not isinstance(event, events.MouseMove):
            return
        if not getattr(self.screen, "_selecting", False):
            return
        self.call_after_refresh(self._sync_live_selection)

    async def _on_mouse_up(self, event: events.MouseUp) -> None:
        await super()._on_mouse_up(event)
        self._sync_live_selection()

    def _sync_live_selection(self) -> None:
        """Replace the highlighted span with the one the pointer implies.

        A plain click cleared the selection on the way through, so an empty
        selection here means "nothing to repair", not "repair to empty".
        """
        if self not in self.screen.selections:
            return
        live = self._live_selection()
        if live is not None and self.screen.selections[self] != live:
            self.screen.selections = {self: live}

    def _live_selection(self) -> Selection | None:
        """The drag in progress, recomputed from the pointer in screen space.

        Textual derives a drag's offsets from the ``offset`` metadata our
        ``render_line`` writes into each strip, but the compositor caches
        those strips per scroll position: as soon as the log scrolls (it
        scrolls on every write, being bottom-pinned) the cached offsets are
        stale and a drag is mapped to a column nowhere near the pointer. The
        span then came out empty and nothing could be copied — the usual
        one-line selection included. ``SelectState`` still carries the live
        pointer positions, so the cells are computed from them instead.
        """
        state = getattr(self.screen, "_select_state", None)
        if state is None or state.start.content_widget is not self:
            return None
        anchor = self._cell_at(*state.start.pointer_start_offset)
        pointer = self._cell_at(*state.screen_offset)
        if anchor is None or pointer is None:
            return None
        bounds = self._drag_bounds(anchor, pointer)
        return Selection(*bounds) if bounds is not None else None

    def get_selection(self, selection: Selection) -> tuple[str, str] | None:
        live = self._live_selection()
        if live is not None:
            selection = live
        lines = self.lines
        start, end = selection
        if start is None and end is None:
            return "\n".join(strip.text for strip in lines), "\n"
        if start is None:
            start = Offset(0, 0)
        if end is None:
            end = Offset(len(lines), 1 << 30)
        if (start.y, start.x) > (end.y, end.x):
            start, end = end, start
        out: list[str] = []
        for y in range(start.y, min(end.y, len(lines) - 1) + 1):
            text = lines[y].text
            if y == start.y and y == end.y:
                text = text[start.x:end.x]
            elif y == start.y:
                text = text[start.x:]
            elif y == end.y:
                text = text[:end.x]
            out.append(text)
        return _clean_selection_lines(out), "\n"


def _cache_warmth_text(ttl: int, expires_in: float) -> str:
    """Status-bar fragment for prefix-cache warmth, or "" when unknown.

    ``expires_in`` is NaN until the first cache read/write is observed;
    positive values count down the TTL, negative ones mean the cache is
    surely expired (next turn re-writes the prompt prefix at full price).
    """
    import math
    if expires_in is None or math.isnan(expires_in) or ttl <= 0:
        return ""
    if expires_in > 0:
        m, s = divmod(int(expires_in), 60)
        return f"cache {m}m{s:02d}s" if m else f"cache {s}s"
    return "cache expired"


# ── the app ───────────────────────────────────────────────────────────────────


class AgentTUI(App):
    """A Textual TUI for an agentknit coding agent."""

    CSS = """
    Screen {
        layout: vertical;
    }

    #conversation {
        border: round $accent 60%;
        height: 1fr;
        padding: 0 1;
        background: $surface;
    }
    #conversation:focus {
        border: round $accent;
    }

    #activity {
        width: 1fr;
        height: 1;
        padding: 0 1;
        display: none;
    }
    #activity.-busy {
        display: block;
    }

    #prompt-row {
        height: auto;
        padding: 0 1 0 0;
    }
    #prompt-label {
        color: $accent;
        text-style: bold;
        padding: 1 0 0 0;
    }
    PromptInput {
        border: round $accent 60%;
        height: auto;
        /* Viewport-relative, not `%`: the parent #prompt-row is height:auto,
           so a percentage max-height would resolve against an unsized parent
           and clamp the input to zero rows (typing appears to do nothing). */
        max-height: 40vh;
        min-height: 3;
    }
    PromptInput:focus {
        border: round $accent;
    }

    #status {
        width: 1fr;      /* full terminal width, so the task line wraps to it */
        height: auto;
        /* No max-height + no extra padding: a taller box with bottom padding
           or a capped max-height leaves the second content row outside the
           content region, so the running-task row would render blank. */
        background: $boost;
        color: $text-muted;
        padding: 0 1;
    }
    """

    BINDINGS = [
        Binding("ctrl+c", "cancel_or_quit", "Cancel / Quit",
                priority=True, show=False),
        Binding("ctrl+d", "quit", "Quit", priority=True, show=False),
        Binding("ctrl+shift+c", "copy_selection", "Copy selection",
                priority=True, show=False),
        Binding("f6", "copy_selection", "Copy selection",
                priority=True, show=False),
        Binding("ctrl+g", "copy_selection", "Copy selection",
                priority=True, show=False),
        Binding("escape", "maybe_cancel", "Cancel turn",
                priority=True, show=False),
        Binding("ctrl+l", "clear_log", "Clear log", show=False),
        # PageUp/PageDown always page the conversation, even while the
        # prompt holds focus — reading back during a running turn is the
        # common case, and TextArea's own page keys only move its cursor.
        Binding("pageup", "scroll_conversation('up')", "Scroll up", show=False,
                priority=True),
        Binding("pagedown", "scroll_conversation('down')", "Scroll down",
                show=False, priority=True),
    ]

    title = "agentknit"
    sub_title = "agent"

    # Reactive state mirrors of the session, for the status bar.
    model: reactive[str] = reactive("…", layout=False)
    session_id: reactive[str] = reactive("…", layout=False)
    busy: reactive[bool] = reactive(False, layout=False)
    prompt_tokens: reactive[int] = reactive(0, layout=False)
    completion_tokens: reactive[int] = reactive(0, layout=False)
    cached_tokens: reactive[int] = reactive(0, layout=False)
    reasoning_tokens: reactive[int] = reactive(0, layout=False)
    compactions: reactive[int] = reactive(0, layout=False)
    # Context fill: `context_tokens` is the prompt size of the last LLM call
    # (the conversation as the model last saw it, cached or not); 0 while
    # unknown (before the first call, after a compaction until the next
    # call).  `context_max` is the window it is measured against, the
    # session's token-awareness budget (0 when the engine reports none).
    context_tokens: reactive[int] = reactive(0, layout=False)
    context_max: reactive[int] = reactive(0, layout=False)
    # Prefix-cache warmth mirror: TTL (s) and seconds left until the cache
    # entry is expected to expire (negative → already expired).  `_warm`
    # stays None until the first cache proof; the 30 s ticker keeps the
    # countdown honest while the user idles.
    cache_ttl: reactive[int] = reactive(0, layout=False)
    cache_expires_in: reactive[float] = reactive(float("nan"), layout=False)

    def __init__(
        self,
        schema: dict,
        *,
        non_interactive: bool = False,
        session_id: str | None = None,
        system_prompt_supplement: str = "",
        max_output_tokens: int | None = None,
        strict_cache_proof: bool = True,
        min_cacheable_tokens: int | None = None,
        prefill: str = "",
        session_dir: str | Path | None = None,
    ) -> None:
        super().__init__()
        self._schema = schema
        self._non_interactive = non_interactive
        self._session_id_in = session_id
        self._session_dir = session_dir
        self._supplement = system_prompt_supplement
        self._max_output_tokens = max_output_tokens
        self._strict_cache_proof = strict_cache_proof
        self._prefill = prefill
        # One-shot mode: `--non-interactive` together with a CLI task means
        # no human is at the keyboard (pipes, ssh, cron) — submit the task
        # on mount and quit when the turn ends, mirroring the REPL's
        # one_shot_task semantics.
        self._oneshot = bool(non_interactive and prefill and prefill.strip())
        # The id of the control-socket message the running turn is executing,
        # whose outcome is reported to the socket when the turn ends.
        self._control_turn_id: int | None = None
        # Final answer of a one-shot turn, echoed to stdout after exit: the
        # alt screen is torn down, so pipe/cron callers must get it plainly.
        self._last_answer = ""
        # Textual's App.run() delegates to run_async(), so both finally
        # blocks run in one process — print the answer once, like the hint.
        self._one_shot_answer_printed = False

        # Event plumbing — must exist *before* init_session: resuming a
        # session (--session <id>) emits `session_resumed` synchronously from
        # inside init_session, and _on_event enqueues onto _event_q.
        self._event_q: queue.Queue[_QueuedEvent | None] = queue.Queue()
        self._decoder = AnsiDecoder()
        self._cancel_token: CancelToken | None = None
        # Current activity, rather than a turn-wide sum. An empty label means
        # no LLM/tool is running (startup, inter-call hooks, or turn teardown).
        self._activity_kind = ""
        self._activity_since: float | None = None
        self._llm_elapsed = 0.0
        self._tool_elapsed = 0.0
        # Parallel tool dispatch sends several starts before their ends. Only
        # the last remaining call is displayed, so a single fast end cannot
        # incorrectly clear the clock while another tool is still running.
        self._pending_tool_calls: list[str] = []
        self._tool_serial = 0
        self._timing_lock = threading.Lock()

        # The prompt of the turn currently running, shown in the status bar
        # so the line under the input reminds what the agent is working on.
        self._current_task: str = ""

        # Streaming buffers: deltas arrive one chunk at a time without newlines,
        # so we accumulate until the matching *_stream_end event flushes a line.
        self._content_buf: list[str] = []
        self._reasoning_buf: list[str] = []
        # Tracks whether content_delta was seen for the *current* turn, so
        # final_answer can skip re-printing text that was already streamed.
        self._streamed_content: bool = False

        self._client = create_client(schema)
        self._history = PromptHistory()
        self._resume_hint_printed = False
        self._ran_interactive = False
        # The control socket lets another process inject a message into this
        # session (wake, autonomy-launch) without tmux keystrokes. A sandbox
        # that refuses the bind (nono grants no such path) must not stop the
        # TUI: the session then runs without one, as before the feature.
        session_opts: dict[str, Any] = dict(
            non_interactive=non_interactive,
            resumed_from=session_id,
            system_prompt_supplement=system_prompt_supplement,
            max_output_tokens=max_output_tokens,
            strict_cache_proof=strict_cache_proof,
            min_cacheable_tokens=min_cacheable_tokens,
            on_event=self._on_event,
            session_dir=session_dir,
        )
        try:
            self._session = init_session(schema, control_socket=True, **session_opts)
        except OSError as exc:
            if not _is_unbindable_control_socket(exc):
                raise
            self._session = init_session(schema, **session_opts)
        self._model_name = self._session.get("model") or schema.get("model", "agent")
        # The window the status bar measures the context against: the
        # session's token-awareness budget (explicit → context_window →
        # compaction trigger).  A `token_budget` event may correct it later.
        # Set on mount: the reactive's watcher refreshes the status bar,
        # which does not exist yet.
        self._context_max = int(
            self._session.get("token_awareness_budget_tokens")
            or self._session.get("compaction_trigger_tokens") or 0)
        timing_sink = _TimingSink(
            self._session.get("durable_sink"), self._on_timing_record)
        # Raw model records bypass _journal in the default (non-durable-
        # capture) configuration; durable_sink is the public observation
        # point that sees them in either configuration.
        self._session["durable_sink"] = timing_sink

    # ── lifecycle ─────────────────────────────────────────────────────────────

    def compose(self) -> ComposeResult:
        yield Header(show_clock=False)
        with Vertical():
            yield SelectableRichLog(id="conversation", highlight=False, markup=False,
                                    wrap=True,
                                    classes="conversation-log")
            yield Label(id="activity")
            with Vertical(id="prompt-row"):
                yield self.PromptInput(
                    "", id="prompt", classes="PromptInput", soft_wrap=True,
                    placeholder="task… (Enter submit · "
                                "Shift/Ctrl/Alt+Enter or Ctrl+J newline)",
                )
            yield self.StatusBar(id="status")
        # 50 ms timer to drain queued events from the worker thread.
        self.set_interval(0.05, self._drain_events)
        # 30 s ticker: the cache-warmth countdown advances even while idle.
        self.set_interval(30, self._tick_cache_warmth)
        # 0.5 s poll: a message queued over the control socket while the
        # TUI is idle starts a turn (the REPL drains the inbox before each
        # prompt; the TUI has no prompt loop to hang that on).
        self.set_interval(0.5, self._poll_control_inbox)
        # Spinner timer, paused while idle (resumed by watch_busy).
        self._spinner_frame = 0
        self._busy_since = time.monotonic()
        self._spinner_timer = self.set_interval(
            _SPINNER_INTERVAL, self._tick_spinner, pause=True)

    def on_mount(self) -> None:
        display_name = self._schema.get("display_name") or f"agentknit {self._model_name}"
        self.title = display_name
        self.sub_title = self._model_name
        self.model = self._model_name
        self.session_id = self._session.get("session_id", "…")
        self.context_max = self._context_max

        log = self.query_one("#conversation", SelectableRichLog)
        log.write(self._header_block())

        tool_names = [
            ((t.get("function") or t).get("name", "?"))
            for t in (self._session.get("tools") or self._schema.get("inferred_tool_schema") or [])
        ]
        if tool_names:
            log.write(Text(f"{len(tool_names)} tools: {', '.join(tool_names)}",
                           style="dim"))
        log.write(Text(
            f"session {self.session_id} · log {_session_log_path(self._session)}",
            style="dim"))
        log.write(Text(""))

        self.query_one("#prompt", AgentTUI.PromptInput).attach_history(self._history)
        prompt = self.query_one("#prompt", TextArea)
        if self._prefill:
            # One-shot task passed on the CLI: land it in the prompt for the
            # user to review, not straight into the model.
            prompt.load_text(self._prefill)
            prompt.cursor_location = (0, len(self._prefill))
        prompt.focus()

        if self._oneshot:
            # No human at the keyboard: submit the prefilled task right away
            # instead of waiting for an Enter that may never come (piped ssh,
            # cron, supervisor). The turn ends via the queue sentinel, which
            # exits the app in _end_turn_ui.
            self.call_after_refresh(self._handle_prompt_submitted, self._prefill)

    # ── agentknit event subscription (runs on the worker thread) ──────────────

    def _on_timing_record(self, record: dict) -> None:
        """Switch the current clock on the worker thread, then notify the UI.

        The durable sink is called on tool worker threads too, so the state
        transition and timestamp snapshot must be atomic. Publishing the
        elapsed value before the queue event avoids a second, delayed clock
        transition when the UI drains that event.
        """
        record_type = record.get("type")
        with self._timing_lock:
            now = time.monotonic()
            self._finish_activity(now)
            if record_type == "model_request":
                self._llm_elapsed = 0.0
                self._activity_kind = "llm"
                self._activity_since = now
            elif record_type == "tool_start":
                self._tool_elapsed = 0.0
                self._tool_serial += 1
                self._pending_tool_calls.append(str(
                    record.get("call_id") or f"call-{self._tool_serial}"))
                self._activity_kind = "tool"
                self._activity_since = now
            elif record_type == "tool_end" and self._pending_tool_calls:
                call_id = str(record.get("call_id") or "")
                for index in range(len(self._pending_tool_calls) - 1, -1, -1):
                    if self._pending_tool_calls[index] == call_id:
                        del self._pending_tool_calls[index]
                        break
                else:
                    self._pending_tool_calls.pop()
                if self._pending_tool_calls:
                    self._activity_kind = "tool"
                    self._activity_since = now
            llm_elapsed, tool_elapsed = self._activity_elapsed(now)
        self._event_q.put(_QueuedEvent("timing", {
            "llm": llm_elapsed, "tool": tool_elapsed}))

    def _finish_activity(self, now: float) -> None:
        """Close the previous activity. Caller must hold ``_timing_lock``."""
        if self._activity_since is not None:
            elapsed = max(0.0, now - self._activity_since)
            if self._activity_kind == "llm":
                self._llm_elapsed = elapsed
            elif self._activity_kind == "tool":
                self._tool_elapsed = elapsed
        self._activity_kind = ""
        self._activity_since = None

    def _activity_elapsed(self, now: float) -> tuple[float, float]:
        """Current LLM/tool readings. Caller must hold ``_timing_lock``."""
        llm_elapsed = self._llm_elapsed
        tool_elapsed = self._tool_elapsed
        if self._activity_kind == "llm" and self._activity_since is not None:
            llm_elapsed += now - self._activity_since
        elif self._activity_kind == "tool" and self._activity_since is not None:
            tool_elapsed += now - self._activity_since
        return llm_elapsed, tool_elapsed

    def _stop_llm_clock(self) -> None:
        """Compatibility fallback for error/final events after failed calls."""
        with self._timing_lock:
            if self._activity_kind == "llm":
                self._finish_activity(time.monotonic())

    def _on_event(self, event_type: str, data: dict) -> None:
        """Thread-safe sink: enqueue every event for the UI thread to drain."""
        self._event_q.put(_QueuedEvent(event_type, data))

    @work(thread=True, exclusive=True, group="turn")
    def _run_turn(self, task: str | None,
                  sender: dict[str, str] | None = None) -> None:
        """Run one agentknit turn on a background thread.

        `sender` is who wrote `task` when it is not the operator (an inbox
        post, a supervisor); agentknit records it and heads the message.
        """
        self._cancel_token = CancelToken()
        extra: dict[str, Any] = (
            {"sender": sender} if sender and _RUN_TURN_TAKES_SENDER else {})
        control_id = self._control_turn_id
        self._control_turn_id = None
        try:
            try:
                result = agentknit.run_turn(
                    self._client, self._model_name, self._session, task,
                    cancel=self._cancel_token, **extra,
                )
            except KeyboardInterrupt:
                # Cancellation or a real interrupt — surface a notice.
                self._event_q.put(_QueuedEvent("interrupted", {}))
                self._report_control_outcome(control_id, "failed", "interrupted")
            except RateLimitError as exc:
                # No retry-after info was given — the engine already stopped
                # the loop instead of guessing a delay. Surface it plainly.
                # HTTP 403 carries its own wording ("Quota exhausted …"),
                # which providers like Kimi use for an exhausted window.
                label = "Quota" if getattr(exc, "status_code", 429) == 403 else "Rate limited"
                text = f"{label}: {exc}"
                self._event_q.put(_QueuedEvent(
                    "error", {"text": text, "fmt": f"\033[31m{text}\033[0m"}))
                self._report_control_outcome(control_id, "failed", text)
            except Exception as exc:  # noqa: BLE001 — engine surfaces its own errors too
                self._event_q.put(_QueuedEvent(
                    "error", {"text": str(exc),
                              "fmt": f"\033[31mError: {exc}\033[0m"}))
                self._report_control_outcome(control_id, "failed", str(exc))
            else:
                # The engine handles most errors itself and returns a result
                # that carries the error text: that turn failed, it did not
                # succeed.  getattr: an older agentknit has no such field.
                error = getattr(result, "error", None)
                if error:
                    self._report_control_outcome(control_id, "failed", error)
                else:
                    self._report_control_outcome(control_id, "done")
            finally:
                with contextlib.suppress(Exception):
                    _ak_core._save_messages_snapshot(self._session)
        finally:
            # Keep the token until _end_turn_ui clears busy. Clearing it here
            # creates a window where Ctrl+C sees busy=True but cannot cancel.
            self._event_q.put(None)  # sentinel: turn finished

    def _report_control_outcome(self, control_id: int | None, state: str,
                                error: str | None = None) -> None:
        """Tell the control socket how the turn that ran message *control_id* ended."""
        if control_id is not None and _report_control_result is not None:
            _report_control_result(self._session, control_id, state, error)

    @work(thread=True, group="side")
    def _run_side_query(self, question: str) -> None:
        """Answer a side question on its own thread, next to the running turn.

        ``agentknit.side_query`` reads a snapshot of the session and never
        writes to it, so the turn thread is unaffected.  The answer is
        written straight to the log (not via the event queue, whose sentinel
        belongs to the turn).
        """
        assert _side_query is not None
        log = self.query_one("#conversation", SelectableRichLog)
        try:
            answer = _side_query(self._client, self._model_name, self._session,
                                 question)
            rendered: Any = self._render_assistant(answer or "(empty answer)",
                                                   side=True)
        except Exception as exc:  # noqa: BLE001 — shown, the turn goes on
            rendered = Text(f"Side question failed: {exc}", style="red")
        self.call_from_thread(log.write, rendered)

    # ── UI-thread drain loop ──────────────────────────────────────────────────

    def _drain_events(self) -> None:
        """Render queued events until the turn sentinel is seen."""
        if self._event_q.empty():
            return
        log = self.query_one("#conversation", SelectableRichLog)
        saw_sentinel = False
        while True:
            try:
                item = self._event_q.get_nowait()
            except queue.Empty:
                break
            if item is None:
                saw_sentinel = True
                continue
            self._apply_event(item, log)

        if saw_sentinel:
            self._end_turn_ui()

    def _apply_event(self, ev: _QueuedEvent, log: RichLog) -> None:
        et, data = ev.event_type, ev.data
        fmt = data.get("fmt")

        if et == "timing":
            self._llm_elapsed = float(data.get("llm", 0.0))
            self._tool_elapsed = float(data.get("tool", 0.0))
            return
        if et in ("usage", "session_usage", "tool_call", "final_answer", "error"):
            self._stop_llm_clock()

        if et == "session_resumed" and self._session_id_in:
            # Rebuild the conversation the session was resumed with, so the
            # operator sees the previous turns, not a bare "resumed" line.
            self._replay_resumed_history(log)

        # Mirror usage totals into the status bar, then suppress the
        # per-message `[tokens]` line — usage lives in the status bar only.
        if et in ("usage", "session_usage"):
            for k, attr in (("prompt", "prompt_tokens"),
                            ("completion", "completion_tokens"),
                            ("cached", "cached_tokens"),
                            ("reasoning", "reasoning_tokens")):
                if k in data:
                    setattr(self, attr, int(data[k] or 0))
            # Only a per-call `usage` event measures the context: its
            # `prompt` is the size of one request.  `session_usage` sums
            # every call of the session and says nothing about the window.
            if et == "usage" and "prompt" in data:
                self.context_tokens = int(data["prompt"] or 0)
            if data.get("cache_ttl") is not None:
                self.cache_ttl = int(data["cache_ttl"])
            if data.get("cache_expires_in") is not None:
                self.cache_expires_in = float(data["cache_expires_in"])
            return

        # Each compaction restarts the context from a summary; count them so
        # the status bar can show how many times the window was recycled.
        if et == "compaction":
            self.compactions += 1
            # The history shrank to a summary; its new size is unknown
            # until the next LLM call reports it.
            self.context_tokens = 0
            if fmt:
                log.write(self._ansi(fmt))
            else:
                log.write(Text(
                    f"[compaction] {data.get('compacted_turns', 0)} turns "
                    "summarized", style="magenta"))
            return

        # The remaining token budget is for the model, not the human: never
        # echo it.  Its denominator is the context window, which the status
        # bar measures the context against.
        if et == "token_budget":
            if data.get("budget"):
                self.context_max = int(data["budget"])
            return

        # The startup awareness checklist ("👤 user awareness: ✅ …") frames
        # the session for the console REPL; the TUI carries that state in
        # its own chrome, and on resume it just repeats flags the operator
        # already saw when the session started — so it never renders.
        if et == "awareness_checklist":
            return

        if et == "content_delta":
            self._streamed_content = True
            self._content_buf.append(data.get("text", ""))
            return
        if et == "content_stream_end":
            text = "".join(self._content_buf).strip()
            self._content_buf = []
            if text:
                log.write(self._render_assistant(text))
            return

        if et == "reasoning_delta":
            self._reasoning_buf.append(data.get("text", ""))
            return
        if et == "reasoning_stream_end":
            text = "".join(self._reasoning_buf).rstrip()
            self._reasoning_buf = []
            if text:
                log.write(Text(text, style="dim italic"))
            return

        if et == "final_answer":
            text = (data.get("text") or "").strip()
            self._last_answer = text
            # Streaming sessions already flushed the answer via content_delta;
            # avoid printing it twice.
            if text and not self._content_was_streamed_this_turn():
                log.write(self._render_assistant(text))
            return

        if et == "interrupted":
            log.write(Text("[interrupted]", style="yellow"))
            return

        if et == "rate_limit_wait":
            # agentknit emits this before sleeping after a retryable HTTP 429.
            # It is a state transition, not an error: keep the running turn
            # active, but make the otherwise silent wait visible in the log.
            if fmt:
                log.write(self._ansi(fmt))
            else:
                delay = data.get("delay")
                resume_at = data.get("resume_at")
                message = "Rate limited — waiting for the provider limit to reset"
                if delay is not None:
                    message += f" ({float(delay):.1f}s)"
                if resume_at:
                    message += f"; resuming at {resume_at}"
                log.write(Text(message, style="yellow"))
            return

        if et == "error":
            if fmt:
                log.write(self._ansi(fmt))
            else:
                log.write(Text(data.get("text", "error"), style="red"))
            return

        if et in _PASSTHROUGH_EVENTS and fmt:
            # The engine's `fmt` replaces streamed output with the placeholder
            # "(output streamed above)" — the live lines went to stdout, which
            # the TUI never shows. Render the full result from the event data
            # instead so tool output is visible in the conversation log.
            if et == "tool_result" and data.get("streamed"):
                log.write(self._render_tool_result(data))
                return
            if et == "tool_call":
                log.write(self._render_tool_call(data))
                return
            log.write(self._ansi(fmt))
            return

        # Anything else with a fmt string: render it. Events without fmt are
        # pure-data notifications the UI consumes structurally elsewhere.
        if fmt:
            log.write(self._ansi(fmt))

    def _content_was_streamed_this_turn(self) -> bool:
        return self._streamed_content

    def _end_turn_ui(self) -> None:
        with self._timing_lock:
            self._finish_activity(time.monotonic())
            self._pending_tool_calls.clear()
        self.busy = False
        self._cancel_token = None
        self._current_task = ""
        self._streamed_content = False
        self._watch_current_task()
        self.query_one("#prompt", TextArea).focus()
        self.refresh()
        # A message queued over the control socket mid-turn runs now, instead
        # of waiting for the next poll tick.
        self._poll_control_inbox()
        if self._oneshot:
            # The one-shot task has run to completion (or failure) — no
            # further input is coming from the keyboard, so leave the TUI —
            # but a message that arrived over the control socket while the
            # turn ran must not be dropped: _poll_control_inbox skips the
            # inbox in one-shot mode, so drain it here and run what it holds
            # as further turns; the last one exits instead.
            if self._drain_control_inbox_once():
                return
            self.exit()

    def _drain_control_inbox_once(self) -> bool:
        """Pop one control-socket message and start it as a turn; True when one was run.

        One-shot mode never polls the inbox (``_poll_control_inbox`` returns
        at once), so a message sent while the one-shot turn ran would be
        acknowledged and then dropped. This drains it at the end of the turn.
        """
        if _poll_control_message is None and _poll_control_inbox is None:
            return False
        taken = self._take_control_message()
        if taken is None:
            return False
        log = self.query_one("#conversation", SelectableRichLog)
        log.write(self._render_user(taken.message, control=True))
        self._begin_turn(taken.message, taken.sender)
        return True

    def _take_control_message(self) -> _ControlTurn | None:
        """The next queued control-socket message, or None when none waits.

        A message a `cancel` request removed while it waited is skipped by
        the engine.  The outcome of the turn that runs the message is
        reported to the socket's `result` requests when the engine can.
        """
        if _poll_control_message is not None:
            message = _poll_control_message(self._session)
            if message is None:
                return None
            message_id = getattr(message, "id", None)
            if _report_control_result is not None and message_id is not None:
                _report_control_result(self._session, message_id, "running")
                self._control_turn_id = message_id
            return _ControlTurn(message.message, getattr(message, "sender", None))
        pending = _poll_control_inbox(self._session) if _poll_control_inbox else None
        return None if pending is None else _ControlTurn(pending, None)

    # ── input handling ────────────────────────────────────────────────────────

    class PromptSubmitted(Message):
        """Posted by the prompt widget when the user submits input."""

        def __init__(self, text: str) -> None:
            super().__init__()
            self.text = text

    class PromptInput(TextArea):
        """A TextArea tuned for prompt entry.

        ``Enter`` submits (posts :class:`AgentTUI.PromptSubmitted`) rather than
        inserting a newline; newline insertion is moved to the Mod+Enter
        chords (``Shift``/``Ctrl``/``Alt``+``Enter``) and to ``Ctrl+J``
        (Claude Code / Codex convention — terminals send LF for Ctrl+J,
        distinct from Enter's CR, so Textual reports it as ``ctrl+j``).
        Without this override ``TextArea._on_key`` would consume bare
        ``Enter`` to insert a ``\\n`` before our app-level handler runs.

        History recall borrows readline's ergonomics: ``up`` on the first
        line walks back through previously submitted prompts (one per press,
        even if an entry wraps across several display rows), ``down`` walks
        forward again, and any other key returns to live editing while
        keeping the recalled text in place.
        """

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self._hist: PromptHistory | None = None
            self._hist_index: int | None = None  # None: not browsing
            self._hist_draft: str = ""  # in-progress text saved on first ↑

        def attach_history(self, history: PromptHistory) -> None:
            self._hist = history

        async def _on_key(self, event: Key) -> None:  # type: ignore[override]
            key = event.key
            if key in ("shift+enter", "ctrl+enter", "alt+enter", "ctrl+j"):
                event.prevent_default()
                event.stop()
                self.insert("\n")
                return
            if key == "enter":
                event.prevent_default()
                event.stop()
                self.reset_history_browsing()
                self.post_message(AgentTUI.PromptSubmitted(self.text))
                return
            if key == "up":
                first_row = self.selection.start[0] == 0
                if first_row and self._history_prev():
                    event.prevent_default()
                    event.stop()
                    return
            elif key == "down":
                last_row = self.selection.start[0] == self.document.line_count - 1
                if last_row and self._history_next():
                    event.prevent_default()
                    event.stop()
                    return
            # Any edit leaves history browsing but keeps the recalled text in
            # place — pressing ↑ again re-enters browsing from the top.
            if self._hist_index is not None and key not in ("up", "down"):
                self._hist_index = None
            # Defer everything else (printable chars, arrows, backspace, …)
            # to TextArea's default key handling.
            await super()._on_key(event)

        def action_copy(self) -> None:
            """Leave plain Ctrl+C to the app's cancel/quit binding.

            TextArea binds ``ctrl+c`` to copy by default. The app uses only
            Ctrl+Shift+C for copying, including from the prompt.
            """
            return

        # ── history navigation ────────────────────────────────────────────────

        def _history_prev(self) -> bool:
            """Step one entry back in history; False if already oldest."""
            if not self._hist:
                return False
            newest = len(self._hist) - 1
            if self._hist_index is None:
                if newest < 0:
                    return False
                self._hist_draft = self.text  # entering browsing: park the draft
                self._hist_index = newest
            elif self._hist_index > 0:
                self._hist_index -= 1
            else:
                return False
            self._load_history_entry(self._hist[self._hist_index])
            return True

        def _history_next(self) -> bool:
            """Step one entry forward; False when back to live editing."""
            if not self._hist or self._hist_index is None:
                return False
            if self._hist_index >= len(self._hist) - 1:
                # Past the oldest-known entry: back to the parked draft.
                self._hist_index = None
                self._load_history_entry(self._hist_draft)
                return True
            self._hist_index += 1
            self._load_history_entry(self._hist[self._hist_index])
            return True

        def reset_history_browsing(self) -> None:
            """Drop back to live editing (called after a submit)."""
            self._hist_index = None
            self._hist_draft = ""

        def _load_history_entry(self, text: str) -> None:
            """Replace the prompt contents with *text*, cursor to the end."""
            self.load_text(text)
            self.move_cursor(self.document.end, center=True)

    @on(TextArea.Changed)
    def _maybe_clear_idle_hint(self, event: TextArea.Changed) -> None:
        if event.text_area.id != "prompt":
            return
        # no-op: reserved for future input-length mirroring in the status bar.
        return

    def _handle_prompt_submitted(self, text: str) -> None:
        text = text.strip()
        if not text:
            return
        # While a turn runs (e.g. blocked in a long tool call), plain text is
        # a side question answered from the conversation so far; slash
        # commands still wait for the turn to end.
        side = self.busy
        if side and (text.startswith("/") or _side_query is None):
            return

        # Reset the prompt for the next turn.
        prompt = self.query_one("#prompt", AgentTUI.PromptInput)
        prompt.reset_history_browsing()
        prompt.load_text("")

        log = self.query_one("#conversation", SelectableRichLog)
        log.write(self._render_user(text, side=side))

        if side:
            self._history.record(text)
            self._run_side_query(text)
            return

        # Persist for arrow-up recall in this folder (shared with the REPL).
        self._history.record(text)

        lowered = text.lower()
        if lowered in ("/exit", "/quit", "exit", "quit"):
            self.exit()
            return
        if lowered == "/clear":
            # The TUI intercepts /clear: wipe the displayed log only. The
            # agent's message history (LLM context) is untouched, but the
            # status bar counters go with the visible log — users read them
            # as "tokens of what's on screen".
            self._reset_usage_status()
            log.clear()
            # The pin rule cannot see "bottom" on an empty log the same way
            # a fresh boot does; force the jump so the banner is in view.
            log.write(self._header_block(), scroll_end=True)
            return
        if lowered == "/reset-context":
            # Route to the registry's real /clear handler, which resets the
            # session message history (keeping the system prompt) and the
            # usage/compaction counters — then refresh the log too.  The
            # context is empty again, so its measured size is too.
            self.context_tokens = 0
            text = "/clear"

        # Slash command? agentknit's registry prints to stdout; capture it.
        if text.startswith("/"):
            retried = False

            def _on_continue() -> None:
                nonlocal retried
                retried = True

            out = _capture_slash(
                _slash_registry, text, self._session, self._client, self._model_name,
                on_continue=_on_continue,
            )
            if out:
                log.write(self._ansi(out) if "\033[" in out else Text(out, style="cyan"))
            if not retried:
                return
            # `/c` prints nothing — it just asks for the interrupted turn to
            # be retried with no new user message appended.
            self._begin_turn(None)
            return

        # Real turn.
        self._begin_turn(text)

    def _begin_turn(self, task: str | None,
                    sender: dict[str, str] | None = None) -> None:
        """Set busy state and kick off `task` (or a `/c` retry) as a turn.

        `sender` ({"kind", "name"}) says who the turn is from when it is not
        the operator (e.g. an inbox message); it goes to agentknit's
        ``run_turn(sender=)`` when the engine takes it.

        `_current_task` first: watch_busy refreshes the status bar
        synchronously and must already see the running task.
        """
        self._current_task = task or "(retrying interrupted turn)"
        with self._timing_lock:
            self._activity_kind = ""
            self._activity_since = None
            self._llm_elapsed = 0.0
            self._tool_elapsed = 0.0
            self._pending_tool_calls.clear()
        self.busy = True
        self._content_buf = []
        self._reasoning_buf = []
        self._streamed_content = False
        if sender:
            self._run_turn(task, sender)
        else:
            self._run_turn(task)

    @on(PromptSubmitted)
    def _on_prompt_submitted(self, message: PromptSubmitted) -> None:
        self._handle_prompt_submitted(message.text)

    # ── actions (bindings) ────────────────────────────────────────────────────

    def _copy_selection(self, text: str) -> None:
        """Copy ``text`` to the system clipboard.

        ``App.copy_to_clipboard`` already emits an OSC 52 escape and sets the
        in-app clipboard. VTE-based terminals (Terminator, older
        gnome-terminal) silently ignore OSC 52, so fall back to the platform
        clipboard tool when one is available (xclip/xsel, wl-copy, pbcopy,
        clip.exe); if none is, keep the OSC 52 route.
        """
        self.copy_to_clipboard(text)
        for tool, args in (
            ("xclip", ("xclip", "-selection", "clipboard", "-in")),
            ("xsel", ("xsel", "--clipboard", "--input")),
            ("wl-copy", ("wl-copy",)),
            ("pbcopy", ("pbcopy",)),
            ("clip.exe", ("clip.exe",)),
        ):
            if shutil.which(tool):
                try:
                    subprocess.run(args, input=text.encode("utf-8"),
                                   check=True, timeout=2,
                                   stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL)
                except (OSError, subprocess.SubprocessError):
                    continue  # try the next tool / keep OSC 52 only
                return

    def action_copy_selection(self) -> None:
        """Copy the prompt or conversation selection on Ctrl+Shift+C."""
        # A TextArea tracks its selection in its own `selection` reactive and
        # never registers it in screen.selections (it clears screen selections
        # on every cursor move), so `_selected_text` cannot see the prompt.
        focused = self.focused
        if isinstance(focused, TextArea) and focused.selected_text:
            self._copy_selection(focused.selected_text)
            self.screen.clear_selection()
            return
        selected = self._selected_text()
        if selected:
            self._copy_selection(selected)
            self.screen.clear_selection()

    def action_cancel_or_quit(self) -> None:
        if not self.busy:
            self.exit()
            return
        # Cancellation is cooperative and cannot interrupt a socket read. If
        # that read never returns, a second Ctrl+C is the forced escape hatch.
        if self._cancel_token is None or self._cancel_token.cancelled:
            self.exit()
        else:
            self.action_maybe_cancel()

    def on_unmount(self) -> None:
        """Teardown mirrored from the REPL's `_repl_teardown`.

        Saves the resume snapshot and logs ``session_end``; the resume hint
        itself is printed later, after Textual restored the plain console.
        """
        with contextlib.suppress(Exception):
            _ak_core._save_messages_snapshot(self._session)
        with contextlib.suppress(Exception):
            _ak_core._log(self._session, {"type": "session_end",
                                          "session_id": self._session.get("session_id"),
                                          "reason": "tui_exit"})
        # A dead session must not leave a stale socket a client could connect
        # to (and hang on: nothing would ever accept).
        with contextlib.suppress(Exception):
            _ak_core._close_control_server(self._session)

    def _poll_control_inbox(self) -> None:
        """Run the next control-socket message as a turn, if the TUI is idle.

        One message per call: a turn that ends at once lets the next poll
        tick (or the end-of-turn call) start the next one, so a long queue
        never blocks the UI thread. A message that arrives mid-turn waits in
        the session's inbox until the turn ends.
        """
        if self.busy or self._oneshot or (_poll_control_message is None
                                          and _poll_control_inbox is None):
            return
        taken = self._take_control_message()
        if taken is None:
            return
        log = self.query_one("#conversation", SelectableRichLog)
        log.write(self._render_user(taken.message, control=True))
        self._begin_turn(taken.message, taken.sender)

    def _resume_command(self) -> str:
        """The command that resumes this session, like the REPL's hint.

        Reuses agentknit's ``_build_resume_cmd`` with the program that was
        launched. The model argument is included only when we were launched
        as the ``agentknit-tui`` entry point (which takes one); wrapper
        scripts embed the model already.
        """
        program = sys.argv[0] if sys.argv else ""
        if not program or program in ("-", ""):
            program = "agentknit-tui"  # e.g. run via `python -c` / embedders
        include_model = Path(program).name in _TUI_CLI_NAMES
        session_id = self._session.get("session_id") or ""
        return _build_resume_cmd(self._model_name, session_id,
                                 default_program=program,
                                 include_model=include_model)

    def _print_resume_hint(self) -> None:
        """Echo the resume command on the plain console, like the REPL.

        Called after :meth:`run`/:meth:`run_async` return — Textual has
        already torn its driver down, so the line lands in the shell, right
        below where the TUI was. Only printed once per process.
        """
        if self._resume_hint_printed:
            return
        self._resume_hint_printed = True
        from agentknit._core import DIM, RESET

        print(f"\n{DIM}Resume: {self._resume_command()}{RESET}", flush=True)

    def run(self, *args: Any, **kwargs: Any) -> Any:  # type: ignore[override]
        try:
            return super().run(*args, **kwargs)
        finally:
            self._print_one_shot_answer()
            self._print_resume_hint()

    async def run_async(self, *args: Any, **kwargs: Any) -> Any:  # type: ignore[override]
        try:
            return await super().run_async(*args, **kwargs)
        finally:
            self._print_one_shot_answer()
            self._print_resume_hint()

    def _print_one_shot_answer(self) -> None:
        """Echo the one-shot answer on the plain console after the TUI exits.

        The answer lived on the alt screen, which is gone by the time run()
        returns; piped/cron callers must still get the text on stdout.
        """
        if not self._oneshot or not self._last_answer:
            return
        if self._one_shot_answer_printed:
            # run() delegates to run_async(): the finally hooks fire twice —
            # print once, like _print_resume_hint's guard.
            return
        self._one_shot_answer_printed = True
        print(self._last_answer, flush=True)

    def action_maybe_cancel(self) -> None:
        if self._cancel_token is not None and not self._cancel_token.cancelled:
            self._cancel_token.cancel()
            self.query_one("#conversation", SelectableRichLog).write(
                Text("[cancelling…]", style="yellow"))

    def action_clear_log(self) -> None:
        self._reset_usage_status()
        log = self.query_one("#conversation", SelectableRichLog)
        log.clear()
        log.write(self._header_block(), scroll_end=True)

    def action_scroll_conversation(self, direction: str) -> None:
        """Page the conversation log without leaving the prompt.

        Works mid-turn: paging up detaches from the end so streaming
        output no longer drags the view back down; paging down re-attaches
        once it reaches the bottom.
        """
        log = self._conversation_log()
        page = log.scrollable_content_region.height
        if direction == "up":
            log.scroll_page_up(animate=False)
        else:
            # Page down from the current target; if less than a full page
            # remains, snap to the bottom so the pin rule re-attaches (a
            # plain page would stop short — content keeps growing while the
            # reader is detached).
            y = round(log.scroll_target_y) + page
            if log.max_scroll_y - y < page:
                y = log.max_scroll_y
            log.scroll_to(y=y, animate=False)

    def _reset_usage_status(self) -> None:
        """Zero the token counters shown in the status bar.

        Called when the visible log is wiped (``/clear``, ``Ctrl+L``): the
        counters are read as tokens of the conversation on screen. The
        session's own ``usage_totals`` (what ``/usage`` and the trajectory
        journal report) are untouched; the next ``usage`` event re-syncs the
        status bar from the session.
        """
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.cached_tokens = 0
        self.reasoning_tokens = 0
        self.compactions = 0
        self.context_tokens = 0

    # ── status bar / watchers ─────────────────────────────────────────────────

    def watch_busy(self, busy: bool) -> None:  # noqa: D401
        self.sub_title = (f"{self._model_name} · working…"
                          if busy else self._model_name)
        self._refresh_status()
        self._update_activity(busy)
        self.refresh()

    def _update_activity(self, busy: bool) -> None:
        """Show/animate the spinner line above the prompt while a turn runs."""
        try:
            activity = self.query_one("#activity", Label)
        except Exception:
            return
        activity.set_class(busy, "-busy")
        timer = getattr(self, "_spinner_timer", None)
        if busy:
            self._busy_since = time.monotonic()
            self._spinner_frame = 0
            activity.update(_activity_text(0, 0, 0.0, 0.0))
            if timer is not None:
                timer.resume()
        elif timer is not None:
            timer.pause()

    def _tick_spinner(self) -> None:
        if not self.busy:
            return
        self._spinner_frame += 1
        now = time.monotonic()
        with self._timing_lock:
            llm_elapsed, tool_elapsed = self._activity_elapsed(now)
        self.query_one("#activity", Label).update(_activity_text(
            self._spinner_frame, now - self._busy_since, llm_elapsed, tool_elapsed))

    def _watch_current_task(self) -> None:
        """`_current_task` is plain state (not reactive); refresh when set."""
        self._refresh_status()

    # ── status bar ────────────────────────────────────────────────────────────

    class StatusBar(Label):
        """The status bar under the prompt: model, working directory, tokens, task.

        Two lines when a turn is running: the summary row, then the running
        task wrapped across the full terminal width. One line when idle.

        Subscribed to the app's reactives via :meth:`AgentTUI._refresh_status`;
        token usage is fed here from the ``usage`` / ``session_usage`` events
        instead of being printed into the conversation log.
        """

    def _conversation_log(self) -> RichLog:
        return self.query_one("#conversation", SelectableRichLog)

    def _selected_text(self) -> str | None:
        """Text currently selected in the conversation log, if any.

        Delegates to the log's own ``get_selection`` (see
        :class:`SelectableRichLog`), which extracts the span from the stored
        strips. Any widget in the screen may hold a selection (e.g. the
        prompt's own TextArea), so consult all of them, but only copy from
        selectable-text widgets — the prompt's TextArea selection is handled
        separately by :meth:`action_copy_selection`.
        """
        screen = self.screen
        if not screen.selections:
            return None
        chunks: list[str] = []
        for widget, selection in screen.selections.items():
            if not widget.is_attached:
                continue
            text = widget.get_selection(selection)
            if text is None:
                continue
            extracted, _sep = text
            if extracted.strip():
                chunks.append(extracted.rstrip("\n"))
        return "\n".join(chunks) or None

    def _status_text(self) -> Text:
        parts = [Text(self.model, style="bold")]
        parts.append(Text(" - ", style="dim"))
        parts.append(Text(os.path.basename(os.getcwd()) or os.getcwd(), style="dim"))
        total = self.prompt_tokens + self.completion_tokens
        parts.append(Text(" - ", style="dim"))
        parts.append(Text(f"{total:,} tokens", style="cyan"))
        if self.cached_tokens:
            parts.append(Text(f" ({self.cached_tokens:,} cached)", style="cyan"))
        if self.context_tokens and self.context_max:
            pct = min(self.context_tokens / self.context_max * 100, 100.0)
            parts.append(Text(f" · {pct:.0f}% of context", style="cyan"))
        if self.reasoning_tokens:
            parts.append(Text(f" ({self.reasoning_tokens:,} reasoning)", style="cyan"))
        if self.compactions:
            parts.append(Text(f" {self.compactions} comp.", style="cyan"))
        warmth = _cache_warmth_text(self.cache_ttl, self.cache_expires_in)
        if warmth:
            style = "cyan" if self.cache_expires_in > 0 else "dim"
            parts.append(Text(f" · {warmth}", style=style))
        status = Text.assemble(*parts)
        if self.busy and self._current_task:
            status.append("\n")
            status.append(Text(self._task_lines().plain, style="italic"))
        return status

    # ── status bar task line ──────────────────────────────────────────────────

    def _status_width(self) -> int:
        """Cells available to the status bar's task line, minus its padding."""
        try:
            bar = self.query_one("#status", Label)
        except Exception:
            return _STATUS_FALLBACK_WIDTH
        # `content_region` excludes the horizontal padding (0 1), so this is
        # the real per-line width of the terminal.
        return bar.content_region.width or _STATUS_FALLBACK_WIDTH

    def _task_lines(self) -> Text:
        """The running task, word-wrapped over at most two terminal lines."""
        width = self._status_width()
        if width <= 0:
            return Text("")

        # Collapse newlines: the status bar shows a prompt as running prose.
        task = " ".join(self._current_task.split())
        if not task:
            return Text("")

        from rich.console import Console

        lines = list(Text(task).wrap(Console(), width, overflow="fold"))
        if len(lines) > 2:
            # Keep two lines and mark the cut with an ellipsis at the line
            # end: append when there is room, replace the last cell when the
            # wrap already filled the line.
            second = lines[1].plain.rstrip() + " …"
            lines = lines[:2]
            lines[1] = Text(second if len(second) <= width
                            else second[:width - 1] + "…")
        return Text("\n".join(line.plain for line in lines))

    def on_resize(self) -> None:
        # The task line wraps to the terminal width; re-wrap on resizes.
        if self.busy and self._current_task:
            self._refresh_status()

    def _refresh_status(self) -> None:
        self.query_one("#status", Label).update(self._status_text())

    def watch_model(self, value: str) -> None:
        self._refresh_status()

    def watch_session_id(self, value: str) -> None:
        self._refresh_status()

    def watch_prompt_tokens(self, value: int) -> None:
        self._refresh_status()

    def watch_completion_tokens(self, value: int) -> None:
        self._refresh_status()

    def watch_cached_tokens(self, value: int) -> None:
        self._refresh_status()

    def watch_reasoning_tokens(self, value: int) -> None:
        self._refresh_status()

    def watch_compactions(self, value: int) -> None:
        self._refresh_status()

    def watch_context_tokens(self, value: int) -> None:
        self._refresh_status()

    def watch_context_max(self, value: int) -> None:
        self._refresh_status()

    def watch_cache_expires_in(self, value: float) -> None:
        self._refresh_status()

    def _tick_cache_warmth(self) -> None:
        """Advance the cache countdown while the user idles."""
        import math
        if not math.isnan(self.cache_expires_in):
            self.cache_expires_in = self.cache_expires_in - 30

    # ── rendering helpers ─────────────────────────────────────────────────────

    def _ansi(self, s: str) -> Any:
        """Decode an ANSI-escaped string into a Rich renderable.

        agentknit's `fmt` strings are raw `\033[…` escapes (no Rich markup),
        so AnsiDecoder is the faithful path.
        """
        segments = list(self._decoder.decode(s))
        if len(segments) == 1:
            return segments[0]
        return Group(*segments)

    def _render_tool_call(self, data: dict) -> Any:
        """Render one ``tool_call`` event (live or replayed from history).

        File-editing tools get the readable diff view; everything else falls
        back to the engine's pre-rendered one-liner.
        """
        name = data.get("name")
        if name == "str_replace":
            # `repr()` of old_str/new_str is unreadable; show a real diff.
            return self._render_str_replace_call(data)
        if name == "write_file":
            # `repr()` of the content arg is unreadable; show the file
            # written, as an all-additions diff with a clickable path.
            return self._render_write_file_call(data)
        return self._ansi(data.get("fmt", ""))

    def _render_str_replace_call(self, data: dict) -> Any:
        """Render a ``str_replace`` tool call as a colorized unified diff.

        The engine's generic formatter prints `str_replace(path=…,
        old_str='…', new_str='…')` with repr()-quoted bodies, which is
        unreadable for any real edit. The structured args let us rebuild
        the diff: red deletions, green additions, and word-level
        highlighting so the exact changed words pop out.
        """
        args = data.get("args") or {}
        path = str(args.get("path") or "?")
        old = args.get("old_str")
        new = args.get("new_str")
        if not isinstance(old, str) or not isinstance(new, str):
            return self._ansi(data.get("fmt", ""))

        from ._diff import locate_line, render_str_replace, with_file_context

        cwd = os.getcwd()
        anchored = with_file_context(path, old, new, cwd=cwd)
        if anchored is not None:
            old, new, line_offset = anchored
        else:
            line_offset = locate_line(path, old, new=new, cwd=cwd) or 1
        body = render_str_replace(path, old, new, line_offset=line_offset, cwd=cwd)
        title = self._linked_title("str_replace", path, cwd)
        stamp = self._tool_time(data)
        if stamp:
            return Group(Text(stamp, style="dim"), title, body)
        return Group(title, body)

    def _render_write_file_call(self, data: dict) -> Any:
        """Render a ``write_file`` tool call as an all-additions diff.

        The engine's generic formatter prints `write_file(path=…,
        content='…')` with a repr()-quoted body, unreadable for anything
        past a few characters. Reuse the ``str_replace`` diff renderer with
        an empty ``old`` side, so the file's new content shows up the way
        an insertion-only edit would: green lines, capped, with a clickable
        path.
        """
        args = data.get("args") or {}
        path = str(args.get("path") or "?")
        content = args.get("content")
        if not isinstance(content, str):
            return self._ansi(data.get("fmt", ""))

        from ._diff import render_str_replace

        cwd = os.getcwd()
        body = render_str_replace(path, "", content, cwd=cwd)
        title = self._linked_title("write_file", path, cwd)
        stamp = self._tool_time(data)
        if stamp:
            return Group(Text(stamp, style="dim"), title, body)
        return Group(title, body)

    @staticmethod
    def _linked_title(tool: str, path: str, cwd: str) -> Text:
        """``⟨tool path⟩`` with *path* carrying an OSC 8 link to the file."""
        from ._diff import file_link_uri

        title = Text(f"⟨{tool} ", style="bold magenta")
        title.append(path, style=Style(color="magenta", bold=True,
                                        link=file_link_uri(path, cwd=cwd)))
        title.append("⟩", style="bold magenta")
        return title

    @staticmethod
    def _tool_time(data: dict) -> str:
        """``HH:MM`` prefix for a tool event, empty when no timestamp."""
        ts = data.get("ts") or data.get("started_at")
        if not ts:
            return ""
        try:
            return datetime.fromisoformat(str(ts)).strftime("%H:%M")
        except ValueError:
            return ""

    def _render_tool_result(self, data: dict) -> Any:
        """Render the full body of a streamed tool result.

        For streamed results the engine's ``fmt`` is just the placeholder
        ``(output streamed above)`` because the real lines went straight to
        stdout in the REPL. The TUI never shows stdout, so re-render from the
        event's structured ``result`` payload (JSON for shell tools, plain
        text otherwise), capped like the engine's own formatter.

        Green when the command exited 0, red otherwise.
        """
        name = data.get("name", "tool")
        raw = data.get("result") or ""
        if not isinstance(raw, str):
            # Tool/adapter bugs can surface non-str results (booleans,
            # dicts); render them instead of crashing on splitlines().
            raw = str(raw)

        body = raw
        returncode = 0
        # Shell tool results are JSON envelopes; unwrap for readability.
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                chunks: list[str] = []
                if parsed.get("stdout"):
                    chunks.append(parsed["stdout"].rstrip())
                if parsed.get("stderr"):
                    chunks.append(parsed["stderr"].rstrip())
                if isinstance(parsed.get("matches"), list):
                    chunks.extend(m.get("text", "") for m in parsed["matches"])
                if chunks:
                    body = "\n".join(chunks)
                rc = parsed.get("returncode")
                if isinstance(rc, int):
                    returncode = rc
        except (ValueError, TypeError):
            pass

        lines = body.splitlines()
        if len(lines) > 40:
            body = "\n".join(lines[:40]) + f"\n… ({len(lines) - 40} more lines)"

        ok = returncode == 0
        colour = "green" if ok else "red"
        stamp = self._tool_time(data)
        prefix = f"{stamp} " if stamp else ""
        title = f"{prefix}⟨{name} output⟩" if body else f"{prefix}⟨{name}: no output⟩"
        if not ok:
            # Escape the bracket: "[exit 2]" would parse as Rich markup.
            title += f" \\[exit {returncode}]"

        return Text.assemble(
            (title + "\n", f"bold {colour}"),
            (body, f"dim {colour}"),
        )

    def _header_block(self) -> Text:
        return Text(self.title + "\n", style="bold blue")

    def _render_user(self, text: str, *, side: bool = False,
                     stamp: str | None = None, control: bool = False) -> Any:
        """The operator's prompt: dated label, framed by a rule above and below.

        *stamp* overrides the label's ``HH:MM`` (resume replay shows the
        message's original time, not the replay's). *control* labels a
        message that arrived over the control socket, not from the keyboard.
        """
        stamp = stamp if stamp is not None else datetime.now().strftime("%H:%M")
        prefix = f"{stamp} " if stamp else ""
        role = ("you (side question)" if side
                else "control socket" if control else "you")
        label = f"{prefix}{role}\n"
        return Group(
            Rule(style="dim green"),
            Text.assemble((label, "bold green"), (text, "")),
            Rule(style="dim green"),
        )

    def _render_assistant(self, text: str, *, side: bool = False) -> Any:
        # Render assistant prose as Markdown, flush-trimmed so copies carry
        # no padding (see _FlushMarkdown). Falls back to plain Text if the
        # MD parse fails.
        try:
            # code_theme=ansi_*: transparent background — the syntax renderer
            # pads lines to full width otherwise (copy-hostile padding), and
            # ANSI colors keep the TUI's own palette. Bare email addresses
            # become mailto: links so terminals render them clickable (OSC 8).
            body: Any = _FlushMarkdown(linkify_bare_emails(text),
                                       code_theme="ansi_dark")
        except Exception:  # noqa: BLE001
            body = Text(text)
        label = f"{self._model_name} (side answer)" if side else self._model_name
        return Group(Text(label, style="bold cyan"), body)

    # ── resume replay ─────────────────────────────────────────────────────────

    def _replay_resumed_history(self, log: RichLog) -> None:
        """Write the resumed session's previous messages into the log.

        Runs once, off the ``session_resumed`` event, after init_session has
        installed the recovered history (snapshot, possibly upgraded by the
        journal replay) into ``session["messages"]``. The live event stream
        is transient (streamed deltas, "(output streamed above)"), so the
        replay rebuilds from the messages themselves — the same source the
        model will see.

        The session's first message is the system prompt; everything before
        the first non-system message is setup, not conversation.
        """
        messages = self._session.get("messages") or []
        convo = [m for m in messages if m.get("role") != "system"]
        if not convo:
            return
        # A tool message names only its call_id; the tool's name lives on the
        # assistant message that issued the call.
        call_names = {
            str(call.get("id")): (call.get("function") or {}).get("name", "tool")
            for m in convo if m.get("role") == "assistant"
            for call in (m.get("tool_calls") or [])
        }
        if len(convo) > _REPLAY_CAP:
            skipped = len(convo) - _REPLAY_CAP
            convo = convo[-_REPLAY_CAP:]
            log.write(Text(
                f"… {skipped} earlier messages omitted "
                f"(full history in the session log)", style="dim italic"))
        for msg in convo:
            rendered = self._render_replayed_message(msg, call_names)
            if rendered is not None:
                log.write(rendered)

    def _render_replayed_message(self, msg: dict, call_names: dict) -> Any | None:
        """One recovered history message as it would have rendered live."""
        role = msg.get("role")
        ts = str(msg.get("ts") or "")
        if role == "user":
            content = msg.get("content")
            if not isinstance(content, str) or not content.strip():
                return None
            # Engine-appended recovery notes (pending-tool warnings, crash
            # digests) are for the model, not something the operator typed.
            if content.startswith("SYSTEM RECOVERY NOTE:"):
                return None
            return self._render_user(_human_side_of_user_message(content),
                                     stamp=_hhmm_of(ts))
        if role == "assistant":
            content = msg.get("content")
            parts: list[Any] = []
            if isinstance(content, str) and content.strip():
                parts.append(self._render_assistant(content.strip()))
            for call in msg.get("tool_calls") or []:
                fn = (call or {}).get("function") or {}
                name = fn.get("name")
                if not name:
                    continue
                args = _tool_call_args(fn.get("arguments"))
                parts.append(self._render_tool_call({
                    "name": name, "args": args, "ts": ts,
                    "fmt": fmt_call(name, args, ts),
                }))
            if not parts:
                return None
            return parts[0] if len(parts) == 1 else Group(*parts)
        if role == "tool":
            content = msg.get("content")
            text = content if isinstance(content, str) else str(content or "")
            return self._render_tool_result({
                "name": call_names.get(str(msg.get("tool_call_id")), "tool"),
                "result": text, "ts": ts,
            })
        return None


def _hhmm_of(iso_ts: str) -> str:
    """``HH:MM`` from an ISO timestamp, empty string when unparseable."""
    if not iso_ts:
        return ""
    try:
        return datetime.fromisoformat(iso_ts).strftime("%H:%M")
    except ValueError:
        return ""


def _human_side_of_user_message(content: str) -> str:
    """Strip the engine's model-facing envelope from a stored user message.

    The journaled user message carries what the model saw: the operator's
    text plus a sender header (non-operator turns), a ``<session_time>``
    timing line and stale ``<system_warning>`` token counters. The operator
    typed none of that, so the replay shows the prompt as it was submitted.
    """
    text = content
    # Trailing model-facing preambles are appended after the human text.
    cut = len(text)
    for marker in ("\n<session_time>", "\n<ground_moved>", "\n[supervisor ",
                   "\n[launcher ", "\n[peer ", "\n[agent session "):
        idx = text.find(marker)
        if idx != -1:
            cut = min(cut, idx)
    text = text[:cut]
    # A non-operator sender header is prepended as a bracketed first line.
    if text.startswith("[") and "\n" in text:
        first, rest = text.split("\n", 1)
        if first.rstrip().endswith("not typed by the operator]"):
            text = rest
    return _TA_WARNING_RE.sub("", text).strip()


def _tool_call_args(raw: Any) -> dict:
    """Parse a tool_call's ``arguments`` (JSON string) into a dict."""
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except ValueError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


# ── helpers ───────────────────────────────────────────────────────────────────


def _session_log_path(session: dict) -> str:
    try:
        return str(session.get("log_path") or "—")
    except Exception:  # noqa: BLE001
        return "—"


# Vertical border characters of Rich's box-drawing variants, plus the
# single-cell left/right corner glyphs — any of these glued to the payload
# means "panel chrome leaked into the copy".
_PANEL_VBORDERS = "│┃║"


def _clean_selection_lines(lines: list[str]) -> str:
    """Make copied selection lines paste-safe.

    Rich pads every rendered line of a wrapped block to the block's width,
    and Textual's ``RichLog.write`` pads each stored strip again to the
    render width — so a raw copy trails every line with spaces (garbage on
    paste, especially into editors that highlight trailing whitespace).
    Legacy panels (now retired) could additionally leak their ``│`` gutter;
    both are stripped here so the clipboard gets the payload only:

    * every line is right-trimmed of padding,
    * a leading panel gutter (``│`` + one padding space) is dropped,
    * full border rows (``╭─…─╮`` with any title) are removed entirely.
    """
    out: list[str] = []
    for ln in lines:
        stripped = ln.rstrip()
        if stripped.lstrip()[:1] in "╭╰┌└╶╰":
            continue  # border row (top/bottom edge, with any title)
        if stripped and not stripped.strip("─"):
            continue  # horizontal rule framing a prompt
        if stripped[:1] in _PANEL_VBORDERS:
            stripped = stripped[1:]
            if stripped[:1] == " ":
                stripped = stripped[1:]
        stripped = stripped.rstrip(" │┃║╮╯┐┘").rstrip()
        out.append(stripped)
    return "\n".join(out).rstrip("\n")


def _capture_slash(registry: Any, line: str, session: dict, client: Any,
                   model: str, *,
                   on_continue: Callable[[], None] | None = None) -> str | None:
    """Run a slash command, capturing its printed output.

    agentknit's slash handlers `print(...)` their result, so we redirect
    stdout around the dispatch and return the captured text. Returns None if
    the line wasn't a slash command. *on_continue* is forwarded to the
    registry — see :meth:`SlashCommandRegistry.dispatch`.
    """
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        handled = registry.dispatch(line, session, client, model, on_continue=on_continue)
    if not handled:
        return None
    return buf.getvalue().rstrip()


# ── convenience CLI plumbing exported for the entry point ─────────────────────


def build_schema_from_argv(argv: list[str]) -> tuple[dict, dict]:
    """Parse the subset of flags shared with agent-glm style wrappers.

    Returns (schema, kwargs) where kwargs holds the agentknit `run_task` /
    `init_session` knobs the TUI honours. Unknown flags are ignored so this
    stays compatible with arbitrary wrapper scripts.
    """
    flags_with_value = {"--session", "--max-tokens", "--system-prompt-supplement",
                        "--cache-key", "--inference-db", "--model"}
    non_interactive = "--non-interactive" in argv
    strict = "--no-strict-cache-proof" not in argv
    session_id: str | None = None
    max_tokens: int | None = None
    supplement = ""
    cache_key: str | None = None
    inference_db: str | None = None
    model = "glm-5.2"
    explicit_model = False
    positional: list[str] = []
    skip = False
    for arg in argv:
        if skip:
            skip = False
            continue
        if arg == "--session":
            session_id = _next(argv, arg)
            skip = True
            continue
        if arg == "--max-tokens":
            max_tokens = _to_int(_next(argv, arg))
            skip = True
            continue
        if arg == "--system-prompt-supplement":
            supplement = _next(argv, arg) or ""
            skip = True
            continue
        if arg == "--cache-key":
            cache_key = _next(argv, arg)
            skip = True
            continue
        if arg == "--inference-db":
            inference_db = _next(argv, arg)
            skip = True
            continue
        if arg == "--model":
            model = _next(argv, arg)
            explicit_model = True
            skip = True
            continue
        if arg.startswith("--"):
            if arg in flags_with_value:
                skip = True
            continue
        positional.append(arg)
    _ = flags_with_value  # documented for readers

    # Default: try to load a glm-5.2 spec so `agentknit-tui` works with no args,
    # matching the agent-glm-5.2.py wrapper that motivated this TUI.
    endpoint = "https://api.z.ai/api/coding/paas/v4"
    prefill = ""
    if explicit_model:
        prefill = " ".join(positional)
    elif inference_db and positional:
        model = positional[0]
        prefill = " ".join(positional[1:])
    elif positional:
        model, endpoint_arg = _split_model_endpoint(positional[0])
        if endpoint_arg:
            endpoint = endpoint_arg
        elif len(positional) >= 2 and _looks_like_endpoint(positional[1]):
            # Two-arg form: `agentknit-tui <model> <endpoint>`
            endpoint = positional[1]
        else:
            # Not a "model endpoint" pair: the positionals are the task to
            # prefill (agent-glm wrapper semantics), model stays the default.
            model = "glm-5.2"
            prefill = " ".join(positional)
    schema = (load_specification(model, endpoint, inference_db=inference_db)
               if inference_db else load_specification(model, endpoint))

    # Inject keyring config for z.ai when using the default spec, mirroring
    # agent-glm-5.2.py. Harmless for other providers.
    if not inference_db and endpoint.startswith("https://api.z.ai"):
        schema.setdefault("keyring_service", "z.ai")
        schema.setdefault("keyring_username", "api_key")
    # A spec that names no context window gets the TUI's default one, and a
    # spec that names no compaction trigger compacts at 80% of its window.
    schema.setdefault("context_window", _DEFAULT_CONTEXT_WINDOW)
    schema.setdefault("compaction_trigger_tokens",
                      int(schema["context_window"] * _DEFAULT_COMPACTION_TRIGGER_SHARE))

    _home = os.path.expanduser("~")
    _cwd = os.getcwd()
    supplement = (supplement + "\n\n" if supplement else "") + (
        f"Environment paths (do NOT assume or guess these — use the values below):\n"
        f"- HOME: {_home}\n"
        f"- Current working directory: {_cwd}\n"
        f"Never assume the home directory is /home/user; it is {_home}."
    )

    kwargs = dict(
        non_interactive=non_interactive,
        session_id=session_id,
        system_prompt_supplement=supplement,
        max_output_tokens=max_tokens,
        strict_cache_proof=strict,
        cache_key=cache_key,
        prefill=prefill,
    )
    return schema, kwargs


def _next(argv: list[str], flag: str) -> str:
    try:
        return argv[argv.index(flag) + 1]
    except (IndexError, ValueError):
        return ""


def _to_int(s: str) -> int | None:
    try:
        return int(s)
    except (TypeError, ValueError):
        return None


def _split_model_endpoint(arg: str) -> tuple[str, str]:
    parts = shlex.split(arg)
    if len(parts) >= 2:
        return parts[0], parts[1]
    return arg, ""


def _looks_like_endpoint(arg: str) -> bool:
    """True when *arg* is clearly an URL, not a task word."""
    return arg.startswith(("http://", "https://", "run://"))
