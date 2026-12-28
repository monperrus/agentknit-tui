"""The operator sees a detected loop and the restart that follows it."""

from __future__ import annotations

import pytest
from test_tui import _log_text, _make_schema, _patch_no_network, _wait_for_log


@pytest.mark.asyncio
async def test_loop_error_and_restart_are_shown(monkeypatch: pytest.MonkeyPatch) -> None:
    from agentknit_tui.app import AgentTUI, _QueuedEvent

    _patch_no_network(monkeypatch)
    app = AgentTUI(_make_schema(), non_interactive=True)
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        for kind, text in (("loop_detected", "⛔ Loop detected: 3 consecutive"),
                           ("loop_handoff_started", "[loop handoff] asking"),
                           ("loop_handoff", "[loop handoff] context cleared")):
            app._event_q.put(_QueuedEvent(kind, {"fmt": f"\033[1m{text}\033[0m"}))
        await _wait_for_log(app, lambda t: "context cleared" in t)
        shown = _log_text(app)
        order = [shown.index(t) for t in ("⛔ Loop detected", "asking", "context cleared")]
        assert order == sorted(order)
        app.exit()
