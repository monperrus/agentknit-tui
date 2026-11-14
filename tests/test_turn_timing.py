"""Current-turn, current-LLM-call, and current-tool-call timers."""

from __future__ import annotations

import time
import types
from typing import Any

import pytest
from test_tui import _make_schema, _patch_no_network


def _make_app(monkeypatch: pytest.MonkeyPatch) -> Any:
    import agentknit_tui.app as appmod
    from agentknit_tui.app import AgentTUI

    class MemoryJournal:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.records: list[dict] = []

        def append(self, record: dict) -> None:
            self.records.append(dict(record))

        def close(self) -> None:
            pass

    _patch_no_network(monkeypatch)
    monkeypatch.setattr(appmod._ak_core, "SessionJournal", MemoryJournal)
    return AgentTUI(_make_schema(), non_interactive=True)


def test_activity_shows_turn_and_current_call_times() -> None:
    from agentknit_tui.app import _activity_text

    assert _activity_text(0, 0, 0, 0).plain.endswith(
        "working… (turn 0s · llm 0s · tool 0s)")
    assert _activity_text(0, 57, 42, 3).plain.endswith(
        "working… (turn 57s · llm 42s · tool 3s)")
    assert _activity_text(0, 65.9, 60.1, 125.9).plain.endswith(
        "working… (turn 1m05s · llm 1m00s · tool 2m05s)")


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
    appmod._ak_core._write_journal_record(session, {"type": "tool_start"})
    assert writes == [("sink", "model_request"), ("journal", "tool_start"),
                      ("sink", "tool_start")]


def test_engine_model_records_drive_timer_with_default_persistence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A normal session times inference even when its WAL skips raw frames."""
    import agentknit_tui.app as appmod

    app = _make_app(monkeypatch)
    assert not app._session["_durable_capture"]
    timer_started_during_request: list[bool] = []
    response = types.SimpleNamespace(
        choices=[types.SimpleNamespace(message=types.SimpleNamespace(
            content="ok", tool_calls=[]))],
        reasoning=None,
    )

    def complete(**kwargs: Any) -> Any:
        timer_started_during_request.append(app._activity_kind == "llm")
        return response

    app._client.base_url = types.SimpleNamespace(host="example.test")
    app._client.chat.completions.create = complete
    appmod._ak_core._complete(
        app._client, app._session, model="fake-1", messages=[], temperature=0)

    assert timer_started_during_request == [True]
    assert app._activity_kind == ""
    assert app._llm_elapsed > 0
    assert app._tool_elapsed == 0


@pytest.mark.asyncio
async def test_llm_resets_each_call_and_tool_has_an_independent_clock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """New calls restart their own clock instead of accumulating turn totals."""
    from unittest.mock import patch

    app = _make_app(monkeypatch)
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        app.busy = True
        sink = app._session["durable_sink"]

        with patch("agentknit_tui.app.time.monotonic", return_value=100.0):
            sink.append({"type": "model_request"})
        app._drain_events()
        assert app._activity_kind == "llm"
        assert app._llm_elapsed == 0
        assert app._tool_elapsed == 0

        with patch("agentknit_tui.app.time.monotonic", return_value=108.0):
            sink.append({"type": "model_response"})
        app._drain_events()
        assert app._llm_elapsed == 8

        with patch("agentknit_tui.app.time.monotonic", return_value=110.0):
            sink.append({"type": "tool_start", "call_id": "first"})
        app._drain_events()
        assert app._activity_kind == "tool"
        assert app._llm_elapsed == 8
        assert app._tool_elapsed == 0

        # Waiting for tool execution now has its own visible live value.
        with patch("agentknit_tui.app.time.monotonic", return_value=115.0):
            app._tick_spinner()
        activity = app.query_one("#activity").content.plain
        assert "llm 8s" in activity
        assert "tool 5s" in activity

        with patch("agentknit_tui.app.time.monotonic", return_value=120.0):
            sink.append({"type": "tool_end", "call_id": "first"})
        app._drain_events()
        assert app._tool_elapsed == 10

        # The second request starts from zero, not the first request's 8s.
        with patch("agentknit_tui.app.time.monotonic", return_value=130.0):
            sink.append({"type": "model_request"})
        app._drain_events()
        assert app._llm_elapsed == 0
        assert app._tool_elapsed == 10
        with patch("agentknit_tui.app.time.monotonic", return_value=133.0):
            app._tick_spinner()
        activity = app.query_one("#activity").content.plain
        assert "llm 3s" in activity
        assert "tool 10s" in activity
        app.exit()


@pytest.mark.asyncio
async def test_parallel_tool_clock_stays_until_last_call_finishes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _make_app(monkeypatch)
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        app.busy = True
        from unittest.mock import patch

        sink = app._session["durable_sink"]
        with patch("agentknit_tui.app.time.monotonic", return_value=100.0):
            sink.append({"type": "tool_start", "call_id": "a"})
            sink.append({"type": "tool_start", "call_id": "b"})
            sink.append({"type": "tool_end", "call_id": "a"})
        app._drain_events()
        assert app._activity_kind == "tool"
        assert app._tool_elapsed == 0
        with patch("agentknit_tui.app.time.monotonic", return_value=103.0):
            sink.append({"type": "tool_end", "call_id": "b"})
        app._drain_events()
        assert app._activity_kind == ""
        app.exit()


@pytest.mark.asyncio
async def test_activity_renders_all_live_clocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _make_app(monkeypatch)
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        app.busy = True
        app._busy_since = time.monotonic() - 57
        app._llm_elapsed = 40
        app._tool_elapsed = 6
        app._activity_kind = "llm"
        app._activity_since = time.monotonic() - 2
        app._tick_spinner()
        activity = app.query_one("#activity").content.plain
        assert "turn 57s" in activity
        assert "llm 42s" in activity
        assert "tool 6s" in activity
        app.exit()


def test_timing_sink_preserves_delegate_and_forwards_only_boundaries() -> None:
    from agentknit_tui.app import _TimingSink

    delegate = types.SimpleNamespace(records=[], marker="preserved")

    def append(record: dict) -> None:
        delegate.records.append(record)

    delegate.append = append
    observed: list[str] = []
    sink = _TimingSink(delegate, lambda record: observed.append(record["type"]))
    records = [
        {"type": "turn_start"}, {"type": "model_request"},
        {"type": "model_response_frame", "frame": {}}, {"type": "model_response"},
        {"type": "tool_start"}, {"type": "tool_end"},
    ]
    for record in records:
        sink.append(record)
    assert delegate.records == records
    assert observed == ["model_request", "model_response", "tool_start", "tool_end"]
    assert sink.marker == "preserved"


def test_timing_sink_allows_default_none_delegate() -> None:
    from agentknit_tui.app import _TimingSink

    seen: list[str] = []
    sink = _TimingSink(None, lambda record: seen.append(record["type"]))
    sink.append({"type": "tool_start", "call_id": "one"})
    assert seen == ["tool_start"]
