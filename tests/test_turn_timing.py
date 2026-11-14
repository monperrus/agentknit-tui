"""Turn and inference timers in the busy indicator."""

from __future__ import annotations

import time
import types
from typing import Any

import pytest
from test_tui import _make_schema, _patch_no_network


def test_activity_shows_turn_and_llm_times() -> None:
    from agentknit_tui.app import _activity_text

    assert _activity_text(0, 0, 0).plain.endswith(
        "working… (turn 0s · llm 0s)")
    assert _activity_text(0, 57, 42).plain.endswith(
        "working… (turn 57s · llm 42s)")
    assert _activity_text(0, 65.9, 60.1).plain.endswith(
        "working… (turn 1m05s · llm 1m00s)")


@pytest.mark.asyncio
async def test_llm_timer_accumulates_calls_and_pauses_for_tools(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The engine's request journal brackets inference, including calls without usage."""
    import agentknit_tui.app as appmod
    from agentknit_tui.app import AgentTUI, _QueuedEvent

    class MemoryJournal:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.records: list[dict] = []

        def append(self, record: dict) -> None:
            self.records.append(dict(record))

        def close(self) -> None:
            pass

    _patch_no_network(monkeypatch)
    monkeypatch.setattr(appmod._ak_core, "SessionJournal", MemoryJournal)
    app = AgentTUI(_make_schema(), non_interactive=True)

    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        app.busy = True
        journal = app._session["_journal"]
        assert journal is not None

        # A request starts the LLM clock even before a streaming delta arrives.
        journal.append({"type": "model_request", "request": {}})
        app._drain_events()
        assert app._llm_since is not None
        assert app._llm_elapsed == 0

        # Normal responses end at usage; tool execution must not accrue LLM time.
        app._event_q.put(_QueuedEvent("usage", {"prompt": 1, "completion": 1}))
        app._drain_events()
        assert app._llm_since is None
        first_call = app._llm_elapsed
        assert first_call >= 0
        journal.append({"type": "tool_start", "name": "exec_shell"})
        app._drain_events()
        assert app._llm_elapsed == first_call

        # A response with no usage still ends at its tool call.
        journal.append({"type": "model_request", "request": {}})
        app._drain_events()
        assert app._llm_since is not None
        app._event_q.put(_QueuedEvent("tool_call", {
            "name": "read_file", "args": {"path": "x"}, "fmt": "read_file(x)"}))
        app._drain_events()
        assert app._llm_since is None
        assert app._llm_elapsed >= first_call

        # Errors and final answers cannot leave an active clock into the next turn.
        journal.append({"type": "model_request", "request": {}})
        app._drain_events()
        app._event_q.put(_QueuedEvent("error", {"text": "boom"}))
        app._drain_events()
        assert app._llm_since is None
        app.exit()


@pytest.mark.asyncio
async def test_activity_renders_both_live_clocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agentknit_tui.app import AgentTUI

    _patch_no_network(monkeypatch)
    app = AgentTUI(_make_schema(), non_interactive=True)
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        app.busy = True
        app._busy_since = time.monotonic() - 57
        app._llm_elapsed = 40
        app._llm_since = time.monotonic() - 2
        app._tick_spinner()
        activity = app.query_one("#activity")
        assert "turn 57s" in activity.content.plain
        assert "llm 42s" in activity.content.plain
        app.exit()


def test_timing_observer_preserves_journal_and_ignores_unrelated_records() -> None:
    from agentknit_tui.app import _TimingJournal

    delegate = types.SimpleNamespace(records=[], marker="preserved")

    def append(record: dict) -> None:
        delegate.records.append(record)

    delegate.append = append
    events: list[str] = []
    journal = _TimingJournal(delegate, lambda: events.append("llm_start"))
    journal.append({"type": "turn_start"})
    journal.append({"type": "model_request"})
    journal.append({"type": "tool_start"})
    assert delegate.records == [
        {"type": "turn_start"}, {"type": "model_request"}, {"type": "tool_start"}]
    assert events == ["llm_start"]
    assert journal.marker == "preserved"
