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


def test_default_session_routes_model_records_to_timing_sink() -> None:
    """Instrument the actual API contract: raw model records skip the default WAL."""
    import agentknit_tui.app as appmod

    writes: list[tuple[str, str]] = []

    class Sink:
        def append(self, record: dict) -> None:
            writes.append(("sink", record["type"]))

    journal = types.SimpleNamespace(
        append=lambda record: writes.append(("journal", record["type"])))
    session = {"_journal": journal, "_durable_capture": False,
               "durable_sink": Sink()}
    appmod._ak_core._persist_record(session, {"type": "model_request"})
    appmod._ak_core._write_journal_record(session, {"type": "turn_start"})
    assert writes == [("sink", "model_request"), ("journal", "turn_start"),
                      ("sink", "turn_start")]


def test_engine_model_records_drive_timer_with_default_persistence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A normal session must time inference even when its WAL skips raw frames."""
    import agentknit_tui.app as appmod
    from agentknit_tui.app import AgentTUI

    class MemoryJournal:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.records: list[dict] = []

        def append(self, record: dict) -> None:
            self.records.append(dict(record))

    _patch_no_network(monkeypatch)
    monkeypatch.setattr(appmod._ak_core, "SessionJournal", MemoryJournal)
    app = AgentTUI(_make_schema(), non_interactive=True)
    assert not app._session["_durable_capture"]

    timer_started_during_request: list[bool] = []
    response = types.SimpleNamespace(
        choices=[types.SimpleNamespace(message=types.SimpleNamespace(
            content="ok", tool_calls=[]))],
        reasoning=None,
    )

    def complete(**kwargs: Any) -> Any:
        timer_started_during_request.append(app._llm_since is not None)
        return response

    app._client.base_url = types.SimpleNamespace(host="example.test")
    app._client.chat.completions.create = complete
    appmod._ak_core._complete(
        app._client, app._session, model="fake-1", messages=[], temperature=0)

    assert timer_started_during_request == [True]
    assert app._llm_since is None
    assert app._llm_elapsed > 0


@pytest.mark.asyncio
async def test_llm_timer_accumulates_calls_and_pauses_for_tools(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The engine's durable records bracket inference, including calls without usage."""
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
        journal = app._session["durable_sink"]
        assert journal is not None

        # A request starts the LLM clock even before a streaming delta arrives.
        journal.append({"type": "model_request", "request": {}})
        app._drain_events()
        assert app._llm_since is not None
        assert app._llm_elapsed == 0

        # Normal responses end the request before tool execution begins.
        journal.append({"type": "model_response", "response": {}})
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


def test_timing_observer_preserves_sink_and_brackets_model_calls() -> None:
    from agentknit_tui.app import _TimingJournal

    delegate = types.SimpleNamespace(records=[], marker="preserved")

    def append(record: dict) -> None:
        delegate.records.append(record)

    delegate.append = append
    events: list[str] = []
    journal = _TimingJournal(
        delegate, lambda: events.append("llm_start"), lambda: events.append("llm_stop"))
    journal.append({"type": "turn_start"})
    journal.append({"type": "model_request"})
    journal.append({"type": "model_response_frame", "frame": {}})
    journal.append({"type": "model_response"})
    journal.append({"type": "tool_start"})
    assert delegate.records == [
        {"type": "turn_start"}, {"type": "model_request"},
        {"type": "model_response_frame", "frame": {}}, {"type": "model_response"},
        {"type": "tool_start"}]
    assert events == ["llm_start", "llm_stop"]
    assert journal.marker == "preserved"
