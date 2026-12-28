"""Offline tests for the agentknit-tui event rendering and prompt handling.

These exercise the TUI without any network or API key by stubbing
`create_client` and `_run_turn`, then driving the app via Textual's
`run_test` test harness.
"""

from __future__ import annotations

import time
import types
from typing import Any

import pytest

from agentknit_tui.app import SelectableRichLog

# pytest-asyncio (declared in [project.optional-dependencies].test) drives the
# async TUI tests; `asyncio_mode = "auto"` in pyproject marks every async
# test function automatically.


def _make_schema() -> dict:
    return {
        "model": "fake-1",
        "endpoint": "https://example.test/v1",
        "inferred_tool_schema": [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "read",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"],
                    },
                },
            }
        ],
    }


def _patch_no_network(monkeypatch: pytest.MonkeyPatch, final_text: str = "ok") -> None:
    """Replace create_client and the turn worker so tests never hit the network."""
    import agentknit_tui.app as appmod

    monkeypatch.setattr(
        appmod, "create_client",
        lambda schema: types.SimpleNamespace(
            chat=types.SimpleNamespace(
                completions=types.SimpleNamespace(create=lambda **k: None)
            )
        ),
    )

    def fake_turn(self: Any, task: str) -> None:
        from agentknit_tui.app import _QueuedEvent
        self._event_q.put(_QueuedEvent("final_answer", {"text": final_text}))
        self._event_q.put(None)

    monkeypatch.setattr(appmod.AgentTUI, "_run_turn", fake_turn)


def _log_text(app: Any) -> str:
    log = app.query_one("#conversation")
    return "\n".join("".join(seg.text for seg in line) for line in log.lines)


def _log_colors(app: Any) -> set[str]:
    """Collect colour names used across the conversation log's segments."""
    colors: set[str] = set()
    log = app.query_one("#conversation")
    for line in log.lines:
        for seg in line:
            color = getattr(seg.style, "color", None)
            if color is not None and color.name:
                colors.add(color.name)
    return colors


def _log_links(app: Any) -> dict[str, str]:
    """Map of visible text → OSC 8 link URI for the conversation log."""
    links: dict[str, str] = {}
    log = app.query_one("#conversation")
    for line in log.lines:
        for seg in line:
            link = getattr(seg.style, "link", None)
            if link:
                links[seg.text.strip()] = link
    return links


def _screen_link_styles(app: Any) -> list[tuple[str, Any]]:
    """(link URI, style) of every on-screen cell that carries a link —
    the *composited* style the operator actually sees."""
    out: list[tuple[str, Any]] = []
    for y in range(app.screen.size.height):
        for x in range(app.screen.size.width):
            style = app.screen.get_style_at(x, y)
            if style and style.link:
                out.append((style.link, style))
    return out


async def _wait_for_log(
    app: Any, predicate: Any, *, timeout: float = 5.0, interval: float = 0.05
) -> None:
    """Poll the conversation log until *predicate* passes.

    Event rendering is driven by a 50 ms drain timer, so a fixed number of
    `pilot.pause()` calls races it on slow machines. Poll instead.
    """
    import asyncio

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate(_log_text(app)):
            return
        await asyncio.sleep(interval)
    raise AssertionError(f"not seen within {timeout}s; the log shows:\n{_log_text(app)}")


@pytest.mark.asyncio
async def test_boot_renders_header_and_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    from agentknit_tui.app import AgentTUI

    _patch_no_network(monkeypatch)
    app = AgentTUI(_make_schema(), non_interactive=True)

    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        text = _log_text(app)
        assert "1 tools: read_file" in text
        assert "session" in text
        app.exit()


@pytest.mark.asyncio
async def test_boot_lists_activated_tools_from_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The startup banner lists the tools actually activated in the session
    (like the plain agentknit REPL), not just the schema's declared specs."""

    import agentknit_tui.app as appmod
    from agentknit_tui.app import AgentTUI

    _patch_no_network(monkeypatch)

    def fake_init_session(schema: dict, **_: Any) -> dict:
        return {"session_id": "abc123", "model": schema["model"],
                "messages": [], "log_path": "/tmp/x.jsonl",
                "tools": [
                    {"function": {"name": "read_file"}},
                    {"function": {"name": "write_file"}},
                ]}

    monkeypatch.setattr(appmod, "init_session", fake_init_session)
    app = AgentTUI(_make_schema(), non_interactive=True)

    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        text = _log_text(app)
        assert "2 tools: read_file, write_file" in text
        app.exit()


@pytest.mark.asyncio
async def test_resume_session_survives_sync_event_from_init_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression: `--session <id>` must not crash at construction time.

    Resuming emits `session_resumed` *synchronously* from inside
    `init_session`, i.e. while `AgentTUI.__init__` is still running. The
    event queue must therefore exist before `init_session` is called.
    """

    import agentknit_tui.app as appmod
    from agentknit_tui.app import AgentTUI

    _patch_no_network(monkeypatch)

    def fake_init_session(schema: dict, *, on_event: Any = None,
                          resumed_from: str | None = None, **_: Any) -> dict:
        assert resumed_from == "4e55afe7c1ce"
        on_event("session_resumed", {
            "session_id": resumed_from,
            "messages_loaded": 3,
            "fmt": "\033[2mResumed session 4e55afe7c1ce "
                   "(3 messages in context)\033[0m",
        })
        return {"session_id": resumed_from, "model": schema["model"],
                "messages": [{"role": "system", "content": "you are…"},
                             {"role": "user", "content": "hi",
                              "ts": "2026-10-28T09:12:00+02:00"},
                             {"role": "assistant", "content": "hello there",
                              "ts": "2026-10-28T09:12:05+02:00"}],
                "log_path": "/tmp/does-not-matter.jsonl"}

    monkeypatch.setattr(appmod, "init_session", fake_init_session)
    app = AgentTUI(_make_schema(), non_interactive=True, session_id="4e55afe7c1ce")

    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        await _wait_for_log(app, lambda t: "Resumed session 4e55afe7c1ce" in t)
        text = _log_text(app)
        assert "3 messages in context" in text
        assert app.session_id == "4e55afe7c1ce"
        app.exit()


@pytest.mark.asyncio
async def test_resume_replays_previous_messages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`--session <id>` shows the recovered conversation above the fold.

    The replay rebuilds from ``session["messages"]`` (the source the model
    will see): system prompt excluded, user prompts stripped of their
    model-facing envelope, assistant tool calls rendered with their tool
    results, and the original message times on the labels.
    """

    import agentknit_tui.app as appmod
    from agentknit_tui.app import AgentTUI

    _patch_no_network(monkeypatch)

    history = [
        {"role": "system", "content": "You are a terse agent."},
        {"role": "user",
         "content": "fix the flaky test\n\n<session_time>session elapsed: "
                    "5s · last tool: n/a · wall since your previous message: "
                    "n/a</session_time>",
         "ts": "2026-10-28T09:00:00+02:00"},
        {"role": "assistant", "content": "Looking at it now.",
         "ts": "2026-10-28T09:00:10+02:00"},
        {"role": "assistant",
         "tool_calls": [{"id": "call_1", "type": "function",
                         "function": {"name": "exec_shell",
                                      "arguments": '{"command":"pytest -q"}'}}],
         "ts": "2026-10-28T09:00:12+02:00"},
        {"role": "tool", "tool_call_id": "call_1",
         "content": '{"stdout":"1 passed","stderr":"","returncode":0}',
         "ts": "2026-10-28T09:00:15+02:00"},
        {"role": "assistant", "content": "All green — done.",
         "ts": "2026-10-28T09:00:20+02:00"},
    ]

    def fake_init_session(schema: dict, *, on_event: Any = None,
                          resumed_from: str | None = None, **_: Any) -> dict:
        on_event("session_resumed", {
            "session_id": resumed_from,
            "messages_loaded": len(history),
            "fmt": "\033[2mResumed session\033[0m",
        })
        return {"session_id": resumed_from, "model": schema["model"],
                "messages": list(history),
                "log_path": "/tmp/does-not-matter.jsonl"}

    monkeypatch.setattr(appmod, "init_session", fake_init_session)
    app = AgentTUI(_make_schema(), non_interactive=True, session_id="4e55afe7c1ce")

    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        await _wait_for_log(app, lambda t: "All green" in t)
        text = _log_text(app)
        # Conversation replayed…
        assert "fix the flaky test" in text
        assert "Looking at it now." in text
        assert "exec_shell" in text and "1 passed" in text
        assert "All green — done." in text
        # …with the original message times, not the replay's.
        assert "09:00 you" in text
        # …and without the model-facing envelope or the system prompt.
        assert "session_time" not in text
        assert "terse agent" not in text
        app.exit()


@pytest.mark.asyncio
async def test_enter_submits_and_renders_turn(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio  # noqa: F401

    from agentknit_tui.app import AgentTUI

    _patch_no_network(monkeypatch, final_text="echo: hi")
    app = AgentTUI(_make_schema(), non_interactive=True)

    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        ta = app.query_one("#prompt", AgentTUI.PromptInput)
        ta.focus()
        await pilot.pause()
        ta.load_text("hi")
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        await pilot.pause()
        await pilot.pause()
        text = _log_text(app)
        assert "hi" in text          # user turn
        assert "echo: hi" in text    # assistant echo
        assert ta.text == ""         # prompt cleared after submit
        app.exit()


@pytest.mark.asyncio
async def test_mod_enter_inserts_newline(monkeypatch: pytest.MonkeyPatch) -> None:
    from agentknit_tui.app import AgentTUI

    _patch_no_network(monkeypatch)
    app = AgentTUI(_make_schema(), non_interactive=True)

    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        ta = app.query_one("#prompt", AgentTUI.PromptInput)
        ta.focus()
        await pilot.pause()
        # Type characters so the cursor sits at the end before the chord.
        await pilot.press("a")
        await pilot.press("ctrl+enter")
        await pilot.pause()
        assert ta.text == "a\n"
        await pilot.press("b")
        await pilot.press("shift+enter")
        await pilot.pause()
        assert ta.text == "a\nb\n"
        # Ctrl+J: terminals send LF (not CR like Enter), so Textual reports
        # "ctrl+j" — the Claude Code / Codex newline chord.
        await pilot.press("c")
        await pilot.press("ctrl+j")
        await pilot.pause()
        assert ta.text == "a\nb\nc\n"
        app.exit()


@pytest.mark.asyncio
async def test_streaming_then_final_answer_no_duplicate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agentknit_tui.app import AgentTUI, _QueuedEvent

    _patch_no_network(monkeypatch)
    app = AgentTUI(_make_schema(), non_interactive=True)

    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        app._event_q.put(_QueuedEvent("content_delta", {"text": "Hello "}))
        app._event_q.put(_QueuedEvent("content_delta", {"text": "world"}))
        app._event_q.put(_QueuedEvent("content_stream_end", {}))
        app._event_q.put(_QueuedEvent("final_answer", {"text": "Hello world"}))
        app._event_q.put(None)
        await _wait_for_log(app, lambda t: t.count("Hello world") == 1)
        text = _log_text(app)
        # Streamed content renders exactly once; final_answer does not double it.
        assert text.count("Hello world") == 1
        app.exit()


@pytest.mark.asyncio
async def test_usage_goes_to_status_bar_not_log(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Token usage must update the status bar and never print into the log."""
    from agentknit_tui.app import AgentTUI, _QueuedEvent

    _patch_no_network(monkeypatch, final_text="done")
    app = AgentTUI(_make_schema(), non_interactive=True)

    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        app._event_q.put(_QueuedEvent("usage", {
            "prompt": 1200, "completion": 300, "total": 1500,
            "cached": 800, "reasoning": 42,
            "fmt": "\033[35m[tokens] prompt 1,200\033[0m",
        }))
        app._event_q.put(_QueuedEvent("session_usage", {
            "prompt": 1200, "completion": 300, "cached": 800, "reasoning": 84,
            "fmt": "\033[35m[session tokens] prompt 1,200\033[0m",
        }))
        app._event_q.put(None)
        status_bar = app.query_one("#status", AgentTUI.StatusBar)
        await _wait_for_log(
            app, lambda t: "1,500" in str(getattr(status_bar.content, "plain", status_bar.content)))
        log_text = _log_text(app)
        # No token line leaks into the conversation log.
        assert "[tokens]" not in log_text
        assert "[session tokens]" not in log_text
        # The status bar reflects the totals.
        status = app.query_one("#status", AgentTUI.StatusBar)
        content = status.content
        status_plain = content.plain if hasattr(content, "plain") else str(content)
        assert "1,500" in status_plain
        assert "800" in status_plain
        assert "cached" in status_plain
        assert "84 reasoning" in status_plain
        app.exit()


def _status_plain(app: object) -> str:
    status = app.query_one("#status", type(app).StatusBar)
    content = status.content
    return content.plain if hasattr(content, "plain") else str(content)


@pytest.mark.asyncio
async def test_status_bar_context_percentage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The percentage is the context fill: last call's prompt over the window.

    Known positive: 1,500 prompt tokens of a 100,000 window read ``2%``.
    Known negative: the session's cumulative ``session_usage`` (three calls
    of 1,500) must not move it.  Boundary: before any call there is no
    percentage at all.
    """
    from agentknit_tui.app import AgentTUI, _QueuedEvent

    _patch_no_network(monkeypatch, final_text="done")
    app = AgentTUI({**_make_schema(), "context_window": 100_000}, non_interactive=True)

    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        assert app.context_max == 100_000
        assert "% of context" not in _status_plain(app)
        app._event_q.put(_QueuedEvent("usage", {
            "prompt": 1500, "completion": 300, "total": 1800, "cached": 0,
        }))
        app._event_q.put(_QueuedEvent("session_usage", {
            "prompt": 4500, "completion": 900, "cached": 2400,
        }))
        app._event_q.put(None)
        await _wait_for_log(
            app, lambda t: "% of context" in _status_plain(app))
        status = _status_plain(app)
        assert "2% of context" in status
        assert "5,400 tokens" in status  # the cumulative total stays
        assert "2,400 cached" in status
        assert "%" not in status.replace("2% of context", "")
        app.exit()


@pytest.mark.asyncio
async def test_status_bar_context_percentage_without_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without a known window the status bar shows no percentage."""
    from agentknit_tui.app import AgentTUI, _QueuedEvent

    _patch_no_network(monkeypatch, final_text="done")
    app = AgentTUI(_make_schema(), non_interactive=True)

    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        app.context_max = 0
        app._event_q.put(_QueuedEvent("usage", {"prompt": 1500, "completion": 300}))
        app._event_q.put(None)
        await _wait_for_log(app, lambda t: "1,800 tokens" in _status_plain(app))
        assert "% of context" not in _status_plain(app)
        app.exit()


@pytest.mark.asyncio
async def test_status_bar_context_percentage_after_compaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A compaction shrinks the context to an unknown size: no stale fill."""
    from agentknit_tui.app import AgentTUI, _QueuedEvent

    _patch_no_network(monkeypatch, final_text="done")
    app = AgentTUI({**_make_schema(), "context_window": 100_000}, non_interactive=True)

    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        app._event_q.put(_QueuedEvent("usage", {"prompt": 90_000, "completion": 10}))
        app._event_q.put(None)
        await _wait_for_log(app, lambda t: "90% of context" in _status_plain(app))
        app._event_q.put(_QueuedEvent("compaction", {}))
        app._event_q.put(None)
        await _wait_for_log(app, lambda t: "% of context" not in _status_plain(app))
        app._event_q.put(_QueuedEvent("usage", {"prompt": 20_000, "completion": 10}))
        app._event_q.put(None)
        await _wait_for_log(app, lambda t: "20% of context" in _status_plain(app))
        app.exit()


@pytest.mark.asyncio
async def test_status_bar_context_percentage_token_budget_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A ``token_budget`` event supplies the window when the session has none."""
    from agentknit_tui.app import AgentTUI, _QueuedEvent

    _patch_no_network(monkeypatch, final_text="done")
    app = AgentTUI(_make_schema(), non_interactive=True)

    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        app.context_max = 0
        app._event_q.put(_QueuedEvent("usage", {"prompt": 1500, "completion": 300}))
        app._event_q.put(_QueuedEvent("token_budget", {
            "used": 1800, "budget": 50_000, "remaining": 48_200,
        }))
        app._event_q.put(None)
        await _wait_for_log(app, lambda t: "3% of context" in _status_plain(app))
        assert "tokens remaining" not in _log_text(app)
        app.exit()


@pytest.mark.asyncio
async def test_compaction_count_in_status_bar(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compaction events bump a counter shown in the status bar, not the log."""
    from agentknit_tui.app import AgentTUI, _QueuedEvent

    _patch_no_network(monkeypatch, final_text="done")
    app = AgentTUI(_make_schema(), non_interactive=True)

    def status_plain() -> str:
        content = app.query_one("#status", AgentTUI.StatusBar).content
        return content.plain if hasattr(content, "plain") else str(content)

    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        # No compactions yet: the counter stays hidden.
        assert "comp." not in status_plain()
        app._event_q.put(_QueuedEvent("compaction", {
            "compacted_turns": 42, "summary": "…",
            "fmt": "\033[35m[compaction] 42 turns summarized\033[0m",
        }))
        app._event_q.put(None)
        await _wait_for_log(app, lambda t: "42 turns summarized" in t)
        assert "1 comp." in status_plain()
        # A second compaction increments, it does not reset.
        app._event_q.put(_QueuedEvent("compaction", {
            "compacted_turns": 3, "summary": "…",
            "fmt": "\033[35m[compaction] 3 turns summarized\033[0m",
        }))
        app._event_q.put(None)
        await _wait_for_log(app, lambda t: "3 turns summarized" in t)
        assert "2 comp." in status_plain()
        assert "1 comp." not in status_plain()
        app.exit()


@pytest.mark.asyncio
async def test_budget_line_never_shown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The remaining token budget is for the model, not the human."""
    from agentknit_tui.app import AgentTUI, _QueuedEvent

    _patch_no_network(monkeypatch, final_text="done")
    app = AgentTUI(_make_schema(), non_interactive=True)

    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        for used in (5_000, 12_000, 95_000):
            remaining = 100_000 - used
            app._event_q.put(_QueuedEvent("token_budget", {
                "used": used, "budget": 100_000, "remaining": remaining,
                "fmt": f"[budget] {remaining:,}/100,000 tokens remaining",
            }))
        app._event_q.put(_QueuedEvent("final_answer", {"text": "all done"}))
        app._event_q.put(None)
        await _wait_for_log(app, lambda t: "all done" in t)
        await pilot.pause()
        text = _log_text(app)
        assert "tokens remaining" not in text
        assert "[budget]" not in text
        app.exit()


@pytest.mark.asyncio
async def test_mailto_links_end_to_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OSC 8 mailto: links survive the full event → render → log pipeline.

    End to end: a turn's streamed answer is linkified (bare addresses
    become mailto: links) and rendered as Markdown, and the segments in
    the conversation log carry the link style Textual turns into an
    OSC 8 hyperlink sequence for the terminal.
    """
    from agentknit_tui.app import AgentTUI, _QueuedEvent

    _patch_no_network(monkeypatch, final_text="unused")
    app = AgentTUI(_make_schema(), non_interactive=True)

    answer = (
        "Inline: ping [Martin](mailto:martin@example.org).\n"
        "Bare: contact ops@example.net today.\n"
        "Code: `git config user.email dev@example.com` stays plain.\n"
    )

    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        app._event_q.put(_QueuedEvent("content_delta", {"text": answer}))
        app._event_q.put(_QueuedEvent("content_stream_end", {}))
        app._event_q.put(_QueuedEvent("final_answer", {"text": answer}))
        app._event_q.put(None)
        await _wait_for_log(app, lambda t: "ops@example.net" in t)
        await pilot.pause()

        links = _log_links(app)
        # Inline and bare addresses are clickable, pointing at mailto:.
        assert links.get("Martin") == "mailto:martin@example.org"
        assert links.get("ops@example.net") == "mailto:ops@example.net"
        # Addresses in code spans are data, not links.
        assert "dev@example.com" not in links
        # Links are visibly styled (underlined) so the operator can tell
        # they are clickable — a terminal only decorates links on hover.
        on_screen = _screen_link_styles(app)
        assert on_screen, "no link cells on screen"
        assert all(style.underline for _, style in on_screen)
        # The answer printed exactly once (streamed, not re-printed).
        assert _log_text(app).count("ops@example.net") == 1
        app.exit()


@pytest.mark.asyncio
async def test_mailto_headers_survive_end_to_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """mailto: links with ?subject=/&body=/&from= parameters keep the full
    URI through linkify → markdown render → the log's OSC 8 link styles."""
    from agentknit_tui.app import AgentTUI, _QueuedEvent

    _patch_no_network(monkeypatch, final_text="unused")
    app = AgentTUI(_make_schema(), non_interactive=True)

    uri = ("mailto:martin@example.org?from=me@mine.io"
           "&subject=Bug%20report&body=Hello%20there")
    answer = f"Report it: [mail the maintainer]({uri})."

    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        app._event_q.put(_QueuedEvent("content_delta", {"text": answer}))
        app._event_q.put(_QueuedEvent("content_stream_end", {}))
        app._event_q.put(_QueuedEvent("final_answer", {"text": answer}))
        app._event_q.put(None)
        await _wait_for_log(app, lambda t: "mail the maintainer" in t)
        await pilot.pause()

        assert _log_links(app).get("mail the maintainer") == uri
        app.exit()


@pytest.mark.asyncio
async def test_awareness_checklist_never_shown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The startup situational-awareness checklist is console-REPL chrome —
    the TUI never prints it, on a fresh session or on resume."""
    from agentknit_tui.app import AgentTUI, _QueuedEvent

    _patch_no_network(monkeypatch, final_text="done")
    app = AgentTUI(_make_schema(), non_interactive=True)

    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        app._event_q.put(_QueuedEvent("awareness_checklist", {
            "status": {"user": True, "system": True, "git": True,
                       "time": True, "token": True, "change": False},
            "fmt": ("👤 user awareness: ✅\n"
                    "🖥️ system awareness: ✅\n"
                    "🔀 git awareness: ✅\n"
                    "⏱️ time awareness: ✅\n"
                    "🪙 token awareness: ✅\n"
                    "👀 change awareness: ❌"),
        }))
        app._event_q.put(_QueuedEvent("final_answer", {"text": "all done"}))
        app._event_q.put(None)
        await _wait_for_log(app, lambda t: "all done" in t)
        await pilot.pause()
        text = _log_text(app)
        assert "awareness" not in text
        app.exit()


@pytest.mark.asyncio
async def test_resume_session_checklist_suppressed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Resuming (--session <id>) replays the conversation without the
    awareness checklist that init_session emits for the REPL."""

    import agentknit_tui.app as appmod
    from agentknit_tui.app import AgentTUI

    _patch_no_network(monkeypatch)

    def fake_init_session(schema: dict, *, on_event: Any = None,
                          resumed_from: str | None = None, **_: Any) -> dict:
        on_event("session_resumed", {
            "session_id": resumed_from, "messages_loaded": 2,
            "fmt": "\033[2mResumed session\033[0m",
        })
        on_event("awareness_checklist", {
            "status": {"user": True},
            "fmt": "👤 user awareness: ✅",
        })
        return {"session_id": resumed_from, "model": schema["model"],
                "messages": [{"role": "system", "content": "you are…"},
                             {"role": "user", "content": "hi",
                              "ts": "2026-10-28T09:12:00+02:00"}],
                "log_path": "/tmp/does-not-matter.jsonl"}

    monkeypatch.setattr(appmod, "init_session", fake_init_session)
    app = AgentTUI(_make_schema(), non_interactive=True,
                   session_id="4e55afe7c1ce")

    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        await _wait_for_log(app, lambda t: "hi" in t)
        await pilot.pause()
        text = _log_text(app)
        assert "hi" in text
        assert "awareness" not in text
        app.exit()


@pytest.mark.asyncio
async def test_rate_limit_wait_is_shown_in_conversation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A retryable 429 must remain visible while agentknit sleeps."""
    from agentknit_tui.app import AgentTUI, _QueuedEvent

    _patch_no_network(monkeypatch)
    app = AgentTUI(_make_schema(), non_interactive=True)

    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        app._event_q.put(_QueuedEvent("rate_limit_wait", {
            "delay": 90,
            "resume_at": "2026-08-18T15:30:00+02:00",
            "fmt": ("  [rate-limited] waiting 90.0s "
                    "(resuming at 15:30:00 CEST) …"),
        }))
        await _wait_for_log(app, lambda t: "[rate-limited] waiting 90.0s" in t)
        text = _log_text(app)
        assert "[rate-limited] waiting 90.0s" in text
        assert "resuming at" in text
        assert "15:30:00 CEST" in text
        app.exit()


@pytest.mark.asyncio
async def test_ctrl_shift_c_copies_selection_instead_of_quitting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ctrl+Shift+C with an active text selection must copy, not exit."""
    from textual.selection import Selection

    from agentknit_tui.app import AgentTUI

    _patch_no_network(monkeypatch)
    app = AgentTUI(_make_schema(), non_interactive=True)

    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        conv = app.query_one("#conversation", SelectableRichLog)
        conv.write("Hello world copy me")
        await pilot.pause()
        # Find the rendered row and select "Hello world" within it.
        from textual.geometry import Offset

        for y, strip in enumerate(conv.lines):
            row = strip.text
            if "Hello world" in row:
                col = row.index("Hello")
                app.screen.selections = {
                    conv: Selection(Offset(col, y),
                                    Offset(col + len("Hello world"), y))
                }
                break
        else:
            pytest.fail("expected row not found in conversation log")
        await pilot.pause()
        await pilot.press("ctrl+shift+c")
        await pilot.pause()
        assert app.clipboard == "Hello world"
        # App must still be running — the key copied instead of quitting.
        assert app.is_running
        app.exit()


@pytest.mark.asyncio
async def test_drag_select_yields_character_range_and_copies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A plain drag over the conversation log selects exact characters.

    The log subclass tags strips with offset metadata, so the compositor can
    map the drag to character offsets: the selection must be a real range
    (not SELECT_ALL), must highlight while dragging, and Ctrl+Shift+C must
    copy exactly the dragged span.
    """
    from textual import events
    from textual.selection import Selection

    from agentknit_tui.app import AgentTUI

    _patch_no_network(monkeypatch)
    app = AgentTUI(_make_schema(), non_interactive=True)

    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        conv = app.query_one("#conversation", SelectableRichLog)
        conv.write("Hello world copy me")
        await pilot.pause()
        # Locate the rendered row and drag across "Hello world" in it.
        # Drag coordinates are screen-space: the log's content starts at
        # content_region (border + padding shift it), and strip index wy is
        # relative to the scroll position.
        for wy, strip in enumerate(conv.lines):
            if "Hello world" in strip.text:
                col = strip.text.index("Hello")
                break
        else:
            pytest.fail("expected row not found in conversation log")
        cr = conv.content_region
        sy = cr.y + wy - conv.scroll_offset.y
        sx = cr.x + col - conv.scroll_offset.x
        assert app._driver is not None
        await pilot.mouse_down(None, offset=(sx, sy))
        for x in range(sx + 1, sx + len("Hello world")):
            app._driver.process_message(
                events.MouseMove(widget=app.screen, x=x, y=sy,
                                 delta_x=1, delta_y=0, button=0,
                                 shift=False, meta=False, ctrl=False))
        await pilot.pause()
        await pilot.mouse_up(None, offset=(sx + len("Hello world") - 1, sy))
        await pilot.pause()
        selection = app.screen.selections.get(conv)
        assert selection is not None
        assert selection.start is not None and selection.end is not None
        assert selection != Selection(None, None)  # character range, not all
        # The dragged span must be highlighted but keep its own foreground
        # (fg == selection bg would render the text invisible).
        sel_style = next(
            s.style for s in conv.render_line(wy)._segments if s.text.strip())
        assert sel_style is not None
        assert sel_style.bgcolor is not None
        assert sel_style.color is not None
        assert sel_style.color != sel_style.bgcolor
        # Ctrl+Shift+C is the copy chord (terminals reserve plain Ctrl+C's
        # keycode differently; Shift+C is what reaches the app outside tmux).
        await pilot.press("ctrl+shift+c")
        await pilot.pause()
        assert "Hello world" in app.clipboard  # the dragged span, not the log
        assert app.is_running
        app.exit()


@pytest.mark.asyncio
async def test_ctrl_shift_c_copies_selection_from_the_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ctrl+Shift+C with text selected in the prompt copies it, not quit/cancel.

    A TextArea keeps its selection in its own reactive and never registers
    it in screen.selections (its cursor watcher even clears screen
    selections), so the copy chord must consult the focused widget.
    """
    from agentknit_tui.app import AgentTUI

    _patch_no_network(monkeypatch)
    app = AgentTUI(_make_schema(), non_interactive=True)

    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        prompt = app.query_one("#prompt")
        prompt.load_text("select me please")
        prompt.cursor_location = (0, 0)
        await pilot.pause()
        # Grow a selection from the cursor: 12 chars of "select me pl".
        for _ in range(12):
            await pilot.press("shift+right")
        await pilot.pause()
        assert prompt.selected_text == "select me pl"
        assert not app.screen.selections  # TextArea selections aren't there
        await pilot.press("ctrl+shift+c")
        await pilot.pause()
        assert app.clipboard == "select me pl"
        assert app.is_running  # copied, not quit
        app.exit()


@pytest.mark.asyncio
async def test_ctrl_c_with_prompt_selection_quits_instead_of_copying(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Plain Ctrl+C must not invoke TextArea's built-in copy binding."""
    from agentknit_tui.app import AgentTUI

    _patch_no_network(monkeypatch)
    app = AgentTUI(_make_schema(), non_interactive=True)

    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        prompt = app.query_one("#prompt")
        prompt.load_text("select me please")
        prompt.cursor_location = (0, 0)
        await pilot.pause()
        for _ in range(12):
            await pilot.press("shift+right")
        await pilot.pause()
        assert prompt.selected_text == "select me pl"
        copied: list[str] = []
        app._copy_selection = copied.append  # type: ignore[method-assign]
        await pilot.press("ctrl+c")
        await pilot.pause()
        assert copied == []
        assert app.return_code == 0


@pytest.mark.asyncio
async def test_ctrl_shift_c_emits_osc52(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ctrl+Shift+C with a selection writes an OSC 52 escape to the driver.

    The copy chord is routed through the app's ``action_copy_selection``
    binding, so it must always emit OSC 52 via
    ``App.copy_to_clipboard`` — this is the only clipboard channel that
    works on terminals without xclip/xsel/wl-copy.
    """
    from textual.selection import Selection

    from agentknit_tui.app import AgentTUI

    _patch_no_network(monkeypatch)
    app = AgentTUI(_make_schema(), non_interactive=True)

    writes: list[str] = []

    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        conv = app.query_one("#conversation", SelectableRichLog)
        conv.write("osc52 test")
        await pilot.pause()
        from textual.geometry import Offset

        for y, strip in enumerate(conv.lines):
            row = strip.text
            if "osc52 test" in row:
                col = row.index("osc52")
                app.screen.selections = {
                    conv: Selection(Offset(col, y),
                                    Offset(col + len("osc52"), y))
                }
                break
        else:
            pytest.fail("expected row not found in conversation log")
        await pilot.pause()
        # Capture driver writes so we can verify the OSC 52 escape.
        assert app._driver is not None
        original_write = app._driver.write
        app._driver.write = lambda data: (writes.append(data), original_write(data))[1]
        await pilot.press("ctrl+shift+c")
        await pilot.pause()
        assert app.clipboard == "osc52"
        # The driver must have received the OSC 52 escape (base64 payload).
        assert any("\x1b]52;c;" in w for w in writes)
        app.exit()


@pytest.mark.asyncio
async def test_ctrl_shift_c_in_prompt_emits_osc52(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ctrl+Shift+C in the prompt TextArea also emits OSC 52.

    TextArea's own bindings do not handle this chord; the app's copy action
    must consult the focused prompt so the OSC 52 escape is emitted even when
    the prompt holds the selection.
    """
    from agentknit_tui.app import AgentTUI

    _patch_no_network(monkeypatch)
    app = AgentTUI(_make_schema(), non_interactive=True)

    writes: list[str] = []

    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        prompt = app.query_one("#prompt")
        prompt.load_text("prompt osc52")
        prompt.cursor_location = (0, 0)
        await pilot.pause()
        for _ in range(12):
            await pilot.press("shift+right")
        await pilot.pause()
        assert prompt.selected_text == "prompt osc52"
        assert app._driver is not None
        original_write = app._driver.write
        app._driver.write = lambda data: (writes.append(data), original_write(data))[1]
        await pilot.press("ctrl+shift+c")
        await pilot.pause()
        assert app.clipboard == "prompt osc52"
        assert any("\x1b]52;c;" in w for w in writes)
        app.exit()


@pytest.mark.asyncio
async def test_ctrl_c_without_selection_cancels_or_quits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No selection: Ctrl+C must fall through to quit (idle) as before."""
    from agentknit_tui.app import AgentTUI

    _patch_no_network(monkeypatch)
    app = AgentTUI(_make_schema(), non_interactive=True)

    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        assert not app.screen.selections
        await pilot.press("ctrl+c")
        await pilot.pause()
        assert app.return_code == 0


@pytest.mark.asyncio
async def test_second_ctrl_c_force_quits_a_stuck_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stuck socket cannot observe the token; the second Ctrl+C exits."""
    from agentknit import CancelToken

    from agentknit_tui.app import AgentTUI

    _patch_no_network(monkeypatch)
    app = AgentTUI(_make_schema(), non_interactive=True)

    async with app.run_test(size=(100, 30)) as pilot:
        app.busy = True
        app._cancel_token = CancelToken()
        await pilot.press("ctrl+c")
        await pilot.pause()
        assert app._cancel_token.cancelled
        assert app.is_running
        await pilot.press("ctrl+c")
        await pilot.pause()
        assert app.return_code == 0


@pytest.mark.asyncio
async def test_ctrl_d_quits_even_while_busy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ctrl+D is an unconditional escape hatch, not TextArea delete-right."""
    from agentknit import CancelToken

    from agentknit_tui.app import AgentTUI

    _patch_no_network(monkeypatch)
    app = AgentTUI(_make_schema(), non_interactive=True)

    async with app.run_test(size=(100, 30)) as pilot:
        app.busy = True
        app._cancel_token = CancelToken()
        prompt = app.query_one("#prompt")
        prompt.load_text("keep this text")
        # No turn sentinel arrives: Ctrl+D must not wait for a stuck request,
        # unlike Ctrl+C's cooperative cancellation.
        await pilot.press("ctrl+d")
        await pilot.pause()
        assert app.return_code == 0
        assert prompt.text == "keep this text"
        assert app._cancel_token is not None
        assert not app._cancel_token.cancelled


@pytest.mark.asyncio
async def test_paste_into_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Terminal paste events land in the prompt TextArea."""
    from textual import events

    from agentknit_tui.app import AgentTUI

    _patch_no_network(monkeypatch)
    app = AgentTUI(_make_schema(), non_interactive=True)

    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        ta = app.query_one("#prompt", AgentTUI.PromptInput)
        ta.focus()
        await pilot.pause()
        app.post_message(events.Paste(text="pasted text"))
        await pilot.pause()
        await pilot.pause()
        assert "pasted text" in ta.text
        app.exit()


@pytest.mark.asyncio
async def test_streamed_tool_result_renders_full_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Streamed tool results must show real output, not the placeholder.

    In the REPL, streamed tool output goes straight to stdout and the
    tool_result fmt is "(output streamed above)". The TUI never shows
    stdout, so it must re-render from the structured result payload.
    """
    import json

    from agentknit_tui.app import AgentTUI, _QueuedEvent

    _patch_no_network(monkeypatch)
    app = AgentTUI(_make_schema(), non_interactive=True)

    payload = json.dumps(
        {"stdout": "file1.py\nfile2.py\n", "stderr": "", "returncode": 0},
        separators=(",", ":"),
    )

    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        app._event_q.put(_QueuedEvent("tool_call", {
            "name": "shell", "args": {"command": "ls"},
            "ts": "2026-01-01T10:30:00",
            "fmt": "\033[36m▶ shell(command='ls')\033[0m",
        }))
        app._event_q.put(_QueuedEvent("tool_result", {
            "name": "shell", "result": payload, "streamed": True,
            "ts": "2026-01-01T10:30:00",
            "fmt": "\033[2m  (output streamed above)\033[0m",
        }))
        app._event_q.put(None)
        await _wait_for_log(app, lambda t: "file1.py" in t and "file2.py" in t)
        text = _log_text(app)
        assert "(output streamed above)" not in text
        assert "file1.py" in text
        assert "file2.py" in text
        # Tool lines carry their HH:MM timestamp
        assert "10:30" in text
        # exit 0 renders green
        assert "green" in _log_colors(app)
        app.exit()


@pytest.mark.asyncio
async def test_streamed_tool_result_failure_renders_red(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-zero exit codes render red with the exit code in the title."""
    import json

    from agentknit_tui.app import AgentTUI, _QueuedEvent

    _patch_no_network(monkeypatch)
    app = AgentTUI(_make_schema(), non_interactive=True)

    payload = json.dumps(
        {"stdout": "", "stderr": "boom\n", "returncode": 2},
        separators=(",", ":"),
    )

    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        app._event_q.put(_QueuedEvent("tool_result", {
            "name": "shell", "result": payload, "streamed": True,
            "fmt": "\033[2m  (output streamed above)\033[0m",
        }))
        app._event_q.put(None)
        await _wait_for_log(app, lambda t: "boom" in t)
        text = _log_text(app)
        assert "boom" in text
        assert "exit 2" in text
        colours = _log_colors(app)
        assert "red" in colours
        assert "green" not in colours
        app.exit()


def test_build_schema_from_argv_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    import agentknit_tui.app as appmod

    captured: dict = {}

    def fake_load(model: str, endpoint: str) -> dict:
        captured["model"] = model
        captured["endpoint"] = endpoint
        return {"model": model, "endpoint": endpoint,
                "inferred_tool_schema": []}

    monkeypatch.setattr(appmod, "load_specification", fake_load)
    schema, kwargs = appmod.build_schema_from_argv([])
    assert captured["model"] == "glm-5.2"
    assert captured["endpoint"].startswith("https://api.z.ai")
    assert schema["keyring_service"] == "z.ai"
    assert schema["keyring_username"] == "api_key"
    assert "HOME:" in kwargs["system_prompt_supplement"]
    assert kwargs["strict_cache_proof"] is True
    # A spec that names no context window gets the TUI's default, and
    # compacts at 80% of it.
    assert schema["context_window"] == 400_000
    assert schema["compaction_trigger_tokens"] == 320_000


def test_build_schema_from_argv_keeps_the_spec_context_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A spec's own context window is never overridden by the default."""
    import agentknit_tui.app as appmod

    def fake_load(model: str, endpoint: str) -> dict:
        return {"model": model, "endpoint": endpoint, "context_window": 128_000}

    monkeypatch.setattr(appmod, "load_specification", fake_load)
    schema, _ = appmod.build_schema_from_argv([])
    assert schema["context_window"] == 128_000
    # The trigger follows the spec's own window: 80% of 128,000.
    assert schema["compaction_trigger_tokens"] == 102_400


def test_build_schema_from_argv_keeps_the_spec_compaction_trigger(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A spec's explicit compaction trigger is never overridden by the default."""
    import agentknit_tui.app as appmod

    def fake_load(model: str, endpoint: str) -> dict:
        return {"model": model, "endpoint": endpoint,
                "compaction_trigger_tokens": 50_000}

    monkeypatch.setattr(appmod, "load_specification", fake_load)
    schema, _ = appmod.build_schema_from_argv([])
    assert schema["context_window"] == 400_000
    assert schema["compaction_trigger_tokens"] == 50_000


def test_build_schema_from_argv_uses_inference_db(monkeypatch: pytest.MonkeyPatch) -> None:
    import agentknit_tui.app as appmod

    captured: dict = {}

    def fake_load(model: str, endpoint: str, inference_db: str | None = None) -> dict:
        captured.update(model=model, endpoint=endpoint, inference_db=inference_db)
        return {"model": model, "endpoint": "https://api.mistral.ai/v1",
                "inference_db": inference_db, "inferred_tool_schema": []}

    monkeypatch.setattr(appmod, "load_specification", fake_load)
    schema, kwargs = appmod.build_schema_from_argv(
        ["--inference-db", "mistral", "zai-glm-5.4", "fix the bug"]
    )
    assert captured == {"model": "zai-glm-5.4", "endpoint": "https://api.z.ai/api/coding/paas/v4",
                        "inference_db": "mistral"}
    assert schema["inference_db"] == "mistral"
    assert "keyring_service" not in schema
    assert kwargs["prefill"] == "fix the bug"


def test_build_schema_from_argv_explicit_model_overrides_the_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import agentknit_tui.app as appmod

    captured: dict = {}

    def fake_load(model: str, endpoint: str) -> dict:
        captured.update(model=model, endpoint=endpoint)
        return {"model": model, "endpoint": endpoint, "inferred_tool_schema": []}

    monkeypatch.setattr(appmod, "load_specification", fake_load)
    schema, kwargs = appmod.build_schema_from_argv(["--model", "qwen3-8b", "fix the bug"])
    assert captured["model"] == "qwen3-8b"
    assert schema["model"] == "qwen3-8b"
    assert kwargs["prefill"] == "fix the bug"


@pytest.mark.asyncio
async def test_arrow_up_recalls_prompts_from_this_folder(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """↑ walks back through past instructions recorded for this folder."""
    from agentknit_tui.app import AgentTUI

    _patch_no_network(monkeypatch)
    monkeypatch.setenv("HOME", str(tmp_path))

    app = AgentTUI(_make_schema(), non_interactive=True)

    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        ta = app.query_one("#prompt", AgentTUI.PromptInput)
        ta.focus()
        await pilot.pause()

        # Submit two prompts, then reload the history the prompt widget uses
        # (the app loaded it once at construction, before any submissions).
        for text in ("first task", "second task"):
            ta.load_text(text)
            await pilot.press("enter")
            await pilot.pause()
        ta.attach_history(app._history)

        await pilot.press("up")
        await pilot.pause()
        assert ta.text == "second task"

        await pilot.press("up")
        await pilot.pause()
        assert ta.text == "first task"

        # ↓ walks forward again, ending back at the empty prompt.
        await pilot.press("down")
        await pilot.pause()
        assert ta.text == "second task"
        await pilot.press("down")
        await pilot.pause()
        assert ta.text == ""
        app.exit()


@pytest.mark.asyncio
async def test_history_recalls_prompts_typed_in_the_repl(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """Entries the line REPL wrote to its readline file are recallable in the TUI."""
    from agentknit_tui._history import history_file_for
    from agentknit_tui.app import AgentTUI

    _patch_no_network(monkeypatch)
    monkeypatch.setenv("HOME", str(tmp_path))
    hist_file = history_file_for()
    hist_file.parent.mkdir(parents=True, exist_ok=True)
    hist_file.write_text("repl instruction\nanother one\n", encoding="utf-8")

    app = AgentTUI(_make_schema(), non_interactive=True)

    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        ta = app.query_one("#prompt", AgentTUI.PromptInput)
        ta.focus()
        await pilot.pause()
        await pilot.press("up")
        await pilot.pause()
        assert ta.text == "another one"
        await pilot.press("up")
        await pilot.pause()
        assert ta.text == "repl instruction"
        app.exit()


@pytest.mark.asyncio
async def test_history_parks_draft_and_survives_edit(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """↑ parks the in-progress draft; ↓ at the end restores it."""
    from agentknit_tui.app import AgentTUI

    _patch_no_network(monkeypatch)
    monkeypatch.setenv("HOME", str(tmp_path))

    app = AgentTUI(_make_schema(), non_interactive=True)

    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        ta = app.query_one("#prompt", AgentTUI.PromptInput)
        ta.focus()
        await pilot.pause()
        ta.attach_history(app._history)

        ta.load_text("draft in progress")
        await pilot.press("up")  # no history yet: ↑ must do nothing
        await pilot.pause()
        assert ta.text == "draft in progress"

        ta.load_text("first task")
        await pilot.press("enter")
        await pilot.pause()
        ta.load_text("draft in progress")
        await pilot.press("up")  # recall "first task", parking the draft
        await pilot.pause()
        assert ta.text == "first task"
        await pilot.press("down")  # forward past the oldest → draft restored
        await pilot.pause()
        assert ta.text == "draft in progress"

        # Editing a recalled entry keeps the text; ↑ starts a fresh browse.
        await pilot.press("up")
        await pilot.pause()
        assert ta.text == "first task"
        await pilot.press("space")
        await pilot.press("x")
        await pilot.pause()
        assert ta.text == "first task x"
        await pilot.press("up")
        await pilot.pause()
        assert ta.text == "first task"
        app.exit()


@pytest.mark.asyncio
async def test_arrow_up_inside_multiline_prompt_moves_cursor(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """↑ on a later line of a multiline draft must move the cursor, not recall."""
    from agentknit_tui.app import AgentTUI

    _patch_no_network(monkeypatch)
    monkeypatch.setenv("HOME", str(tmp_path))

    app = AgentTUI(_make_schema(), non_interactive=True)

    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        ta = app.query_one("#prompt", AgentTUI.PromptInput)
        ta.focus()
        await pilot.pause()
        ta.attach_history(app._history)

        ta.load_text("first task")
        await pilot.press("enter")
        await pilot.pause()
        ta.load_text("line one\nline two")
        ta.move_cursor((1, 4))  # cursor on the second line
        await pilot.press("up")
        await pilot.pause()
        assert ta.text == "line one\nline two"  # unchanged
        assert ta.cursor_location[0] == 0  # cursor moved up a row

        # ↑ again from the first line now recalls history.
        await pilot.press("up")
        await pilot.pause()
        assert ta.text == "first task"
        app.exit()


def test_capture_slash_returns_output(monkeypatch: pytest.MonkeyPatch) -> None:
    import io

    from agentknit.slash_commands import REGISTRY

    from agentknit_tui.app import _capture_slash

    session = {"messages": [], "model": "x", "session_id": "abc",
               "usage_totals": {"prompt": 0, "completion": 0, "total": 0,
                                "cached": 0, "cache_write": 0}}
    out = _capture_slash(REGISTRY, "/usage", session, None, "x")
    assert out is not None
    assert "Session token usage" in out
    assert "trajectory: abc" in out

    # Non-slash line is not handled.
    assert _capture_slash(REGISTRY, "hello", session, None, "x") is None
    _ = io  # silence linter about unused import intent


@pytest.mark.asyncio
async def test_status_bar_shows_running_task(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """While a turn runs, the line under the prompt names what it is doing."""
    import agentknit_tui.app as appmod
    from agentknit_tui.app import AgentTUI

    seen: list[str] = []

    def fake_turn(self: Any, task: str) -> None:
        from agentknit_tui.app import _QueuedEvent
        seen.append(task)
        self._event_q.put(_QueuedEvent("final_answer", {"text": "done"}))
        self._event_q.put(None)

    _patch_no_network(monkeypatch)
    monkeypatch.setattr(appmod.AgentTUI, "_run_turn", fake_turn)

    app = AgentTUI(_make_schema(), non_interactive=True)

    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        ta = app.query_one("#prompt", AgentTUI.PromptInput)
        ta.focus()
        await pilot.pause()
        ta.load_text("fix the failing login test")
        await pilot.press("enter")
        await pilot.pause()

        def status_plain() -> str:
            content = app.query_one("#status", AgentTUI.StatusBar).content
            return content.plain if hasattr(content, "plain") else str(content)

        # Submitting recorded the task for the status line while busy…
        assert seen == ["fix the failing login test"]
        app.busy = True
        app._current_task = "fix the failing login test"
        app._watch_current_task()
        await pilot.pause()
        # "working…" lives on the animated line above the prompt, not the bar.
        activity = app.query_one("#activity")
        assert activity.display
        assert activity.region.y < app.query_one("#prompt").region.y
        assert "working" in activity.content.plain
        assert "working" not in status_plain()
        frame0 = activity.content.plain[0]
        app._tick_spinner()
        assert activity.content.plain[0] != frame0  # the spinner moves
        assert "fix the failing login test" in status_plain()

        # The task sits on its own second line, no truncation at 120 cols.
        assert status_plain().count("\n") == 1
        assert "fix the failing login test" in status_plain().splitlines()[1]

        # A long task wraps over the full terminal width onto a second line
        # and is ellipsized at the end of it — never cut mid-way at 40 chars.
        width = app._status_width()
        assert width >= 100  # the full terminal width, not a fixed 40
        long_task = " ".join(["word"] * 100)
        app._current_task = long_task
        app._watch_current_task()
        await pilot.pause()
        width = app._status_width()  # re-read: the bar grew to two rows
        shown = status_plain()
        assert long_task not in shown
        lines = shown.splitlines()
        assert len(lines) == 3  # summary + two full-width task lines
        assert lines[1].startswith("word word")
        assert len(lines[1]) <= width
        assert len(lines[2]) <= width
        assert lines[2].endswith("…")

        # An unbreakable task fills both lines and ellipsizes at line end.
        app._current_task = "x" * 400
        app._watch_current_task()
        await pilot.pause()
        lines = status_plain().splitlines()
        assert len(lines) == 3
        assert lines[1] == "x" * width
        assert lines[2] == "x" * (width - 1) + "…"

        # Regression: the busy task row must be painted on screen, not just
        # present in the label's content. A `max-height` + bottom-padding
        # combo once left row 1 outside the content region, so it rendered
        # blank while `content` still held the task text.
        bar = app.query_one("#status", AgentTUI.StatusBar)
        app.busy = True
        app._current_task = "fix the failing login test"
        app._watch_current_task()
        await pilot.pause()
        painted = [bar.render_line(y).text.rstrip()
                   for y in range(bar.region.height)]
        assert any("fix the failing login test" in row for row in painted[1:])

        # A multiline task is shown as collapsed prose.
        app._current_task = "first line\nsecond line"
        app._watch_current_task()
        shown = status_plain()
        assert "first line" in shown
        assert "second line" in shown
        assert "\n" in shown

        # After the turn ends, the status line drops the task again.
        await _wait_for_log(app, lambda t: "done" in t)
        app.busy = False
        assert "first line" not in status_plain()
        assert "working" not in status_plain()
        await pilot.pause()
        assert not app.query_one("#activity").display
        app.exit()


def test_fit_line_truncates_at_line_end() -> None:
    from agentknit_tui.app import _fit_line

    assert _fit_line("short", 20) == "short"
    assert _fit_line("exact-10!", 10) == "exact-10!"
    assert _fit_line("0123456789A", 10) == "012345678…"
    assert _fit_line("anything", 0) == ""


def _wheel(log: Any, up: bool, times: int = 1) -> None:
    """Fire mouse-wheel events at the log like a real scroll would."""
    from textual import events

    ev_cls = events.MouseScrollUp if up else events.MouseScrollDown
    handler = log._on_mouse_scroll_up if up else log._on_mouse_scroll_down
    for _ in range(times):
        handler(ev_cls(widget=log, x=1, y=1, delta_x=0,
                       delta_y=-1 if up else 1, button=0,
                       shift=False, meta=False, ctrl=False))


@pytest.mark.asyncio
async def test_scrolled_up_view_survives_incoming_writes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scrolling up must detach from the end: new writes append without
    yanking the viewport back down, and the reader keeps their position
    while the agent keeps working."""
    from agentknit_tui.app import AgentTUI

    _patch_no_network(monkeypatch)
    app = AgentTUI(_make_schema(), non_interactive=True)

    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        conv = app.query_one("#conversation", SelectableRichLog)
        for i in range(200):
            conv.write(f"line {i}")
        await pilot.pause(0.2)
        assert conv.scroll_y == conv.max_scroll_y  # pinned at boot

        _wheel(conv, up=True, times=5)
        await pilot.pause(0.2)
        top = conv.scroll_y
        assert top < conv.max_scroll_y  # detached

        for i in range(50):
            conv.write(f"fresh {i}")
        await pilot.pause(0.2)
        assert conv.scroll_y == top  # view held — this is the bug fix
        assert conv.max_scroll_y > top

        # Scrolling back down to the bottom re-attaches: the next write follows.
        conv.scroll_to(y=conv.max_scroll_y, animate=False, duration=0, immediate=True)
        await pilot.pause(0.2)
        bottom = conv.max_scroll_y
        conv.write("tail line")
        await pilot.pause(0.2)
        assert conv.scroll_y == conv.max_scroll_y
        assert conv.scroll_y > bottom
        app.exit()


@pytest.mark.asyncio
async def test_pinned_view_follows_streaming_writes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """At the bottom (default), writes keep the newest content in view."""
    from agentknit_tui.app import AgentTUI

    _patch_no_network(monkeypatch)
    app = AgentTUI(_make_schema(), non_interactive=True)

    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        conv = app.query_one("#conversation", SelectableRichLog)
        for i in range(200):
            conv.write(f"line {i}")
        await pilot.pause(0.2)
        assert conv.scroll_y == conv.max_scroll_y  # never detached: follows
        app.exit()


@pytest.mark.asyncio
async def test_pageup_pages_conversation_while_prompt_focused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PageUp/PageDown reach the conversation even with the prompt focused,
    and a page-up detaches the view so writes stop pulling it down."""
    from agentknit_tui.app import AgentTUI

    _patch_no_network(monkeypatch)
    app = AgentTUI(_make_schema(), non_interactive=True)

    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        conv = app.query_one("#conversation", SelectableRichLog)
        for i in range(120):
            conv.write(f"line {i}")
        await pilot.pause(0.2)
        assert conv.scroll_y == conv.max_scroll_y

        assert app.focused is not None and app.focused.id == "prompt"
        await pilot.press("pageup")
        await pilot.pause(0.2)
        assert conv.scroll_y < conv.max_scroll_y
        top = conv.scroll_y

        conv.write("streaming line while reading")
        await pilot.pause(0.2)
        assert conv.scroll_y == top  # not yanked back down

        await pilot.press("pagedown")
        await pilot.pause(0.2)
        assert conv.scroll_y == conv.max_scroll_y  # re-attached
        app.exit()
