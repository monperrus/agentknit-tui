"""The session's control socket: bound at startup, drained while idle, closed on exit.

``init_session(control_socket=True)`` lets another process inject a message
into a running session (``wake``, ``autonomy-launch``) without tmux
keystrokes. The REPL drains that inbox before each prompt; the TUI has no
prompt loop, so it polls while idle.
"""

from __future__ import annotations

import asyncio
import json
import socket
import types
from pathlib import Path
from typing import Any

import pytest
from test_tui import _log_text, _make_schema


def _patch_client(monkeypatch: pytest.MonkeyPatch) -> None:
    import agentknit_tui.app as appmod

    monkeypatch.setattr(
        appmod, "create_client",
        lambda schema: types.SimpleNamespace(
            chat=types.SimpleNamespace(
                completions=types.SimpleNamespace(create=lambda **k: None)
            )
        ),
    )


def _request(path: Path, payload: dict[str, Any]) -> dict[str, Any]:
    """One control-protocol request over a raw unix socket (the wire ``wake`` speaks)."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.settimeout(3)
        conn.connect(str(path))
        conn.sendall((json.dumps(payload) + "\n").encode())
        buf = b""
        while not buf.endswith(b"\n"):
            chunk = conn.recv(65536)
            if not chunk:
                break
            buf += chunk
    reply: dict[str, Any] = json.loads(buf.decode())
    return reply


def _require_protocol_v1() -> None:
    """Skip when the installed agentknit predates ids, cancel, result and the version field."""
    import agentknit._control as control

    if getattr(control, "PROTOCOL_VERSION", None) is None:
        pytest.skip("this agentknit predates control protocol version 1")


def _socket_path(app: Any) -> Path:
    assert app._session.get("control_socket_enabled") is True
    return Path(app._session["control_socket_path"])


def _fake_turn(monkeypatch: pytest.MonkeyPatch, *, hang: bool = False) -> None:
    """Record each turn's task; end it at once unless *hang* (blocked in a long tool call)."""
    import agentknit_tui.app as appmod
    from agentknit_tui.app import _QueuedEvent

    def fake_turn(self: Any, task: str | None, *args: Any, **kwargs: Any) -> None:
        self._test_turns = getattr(self, "_test_turns", []) + [task]
        if not hang:
            self._event_q.put(_QueuedEvent("final_answer", {"text": f"done: {task}"}))
            self._event_q.put(None)

    monkeypatch.setattr(appmod.AgentTUI, "_run_turn", fake_turn)


async def _turns(app: Any, n: int, *, timeout: float = 5.0) -> list[str | None]:
    """Wait until *n* turns were started by the patched ``_run_turn``."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        if len(getattr(app, "_test_turns", [])) >= n:
            break
        await asyncio.sleep(0.05)
    return getattr(app, "_test_turns", [])


async def test_init_session_is_asked_for_a_control_socket(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """The TUI asks agentknit for a control socket, on a fresh session and on a resume."""
    import agentknit_tui.app as appmod
    from agentknit_tui.app import AgentTUI

    _patch_client(monkeypatch)
    seen: list[dict[str, Any]] = []

    def fake_init_session(schema: dict, **kwargs: Any) -> dict:
        seen.append(kwargs)
        return {"session_id": "abc123", "model": schema["model"], "messages": [],
                "log_path": "/tmp/x.jsonl", "tools": []}

    monkeypatch.setattr(appmod, "init_session", fake_init_session)
    AgentTUI(_make_schema(), non_interactive=True)
    AgentTUI(_make_schema(), non_interactive=True, session_id="4e55afe7c1ce")
    assert [k.get("control_socket") for k in seen] == [True, True]
    assert [k.get("session_dir") for k in seen] == [None, None]
    # An explicit session_dir is where the socket goes, next to the journal.
    AgentTUI(_make_schema(), non_interactive=True, session_dir="/tmp/elsewhere")
    assert seen[-1]["session_dir"] == "/tmp/elsewhere"


def _bindable_dir(tmp_path: Path) -> Path:
    """A directory this process may bind a unix socket in (none under a sandbox: skip)."""
    probe = tmp_path / "probe.sock"
    try:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.bind(str(probe))
        s.close()
        probe.unlink()
    except OSError:
        pytest.skip("this sandbox refuses unix-socket binds (nono: no granted bind path)")
    return tmp_path


async def test_socket_answers_status_and_is_removed_on_exit(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A real ``init_session`` binds the socket ``wake`` globs for; it answers ``status``."""
    from agentknit_tui.app import AgentTUI

    _patch_client(monkeypatch)
    _bindable_dir(tmp_path)
    app = AgentTUI(_make_schema(), non_interactive=True, session_dir=tmp_path)
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        path = _socket_path(app)
        # An explicit session_dir names the socket control.sock; the default
        # (no session_dir) names it {session_id}_control.sock, which `wake`
        # globs under the journal directory.
        assert path.name == "control.sock"
        reply = _request(path, {"cmd": "status"})
        assert reply["ok"] is True
        assert reply["busy"] is False
        assert reply["pending"] == 0
        assert reply["session_id"] == app._session["session_id"]
        app.exit()
    await asyncio.sleep(0.05)
    assert not path.exists(), "a dead session must not leave its socket file behind"


async def test_control_message_runs_as_a_turn_while_idle(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A message sent over the socket while the TUI is idle starts a turn, like the REPL."""
    from agentknit_tui.app import AgentTUI

    _bindable_dir(tmp_path)
    _patch_client(monkeypatch)
    _fake_turn(monkeypatch)
    app = AgentTUI(_make_schema(), non_interactive=True, session_dir=tmp_path)
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        sent = _request(_socket_path(app), {"cmd": "send", "message": "it is time"})
        assert sent["ok"] is True
        assert await _turns(app, 1) == ["it is time"]
        assert "it is time" in _log_text(app)
        app.exit()


async def test_control_messages_run_in_order(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Messages sent back to back run FIFO, one turn each."""
    from agentknit_tui.app import AgentTUI

    _bindable_dir(tmp_path)
    _patch_client(monkeypatch)
    _fake_turn(monkeypatch)
    app = AgentTUI(_make_schema(), non_interactive=True, session_dir=tmp_path)
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        path = _socket_path(app)
        _request(path, {"cmd": "send", "message": "one"})
        _request(path, {"cmd": "send", "message": "two"})
        assert await _turns(app, 2) == ["one", "two"]
        app.exit()


async def test_control_message_waits_for_the_running_turn(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A message that arrives mid-turn is not lost: it runs once the turn ends."""
    from agentknit_tui.app import AgentTUI, _QueuedEvent

    _bindable_dir(tmp_path)
    _patch_client(monkeypatch)
    _fake_turn(monkeypatch, hang=True)
    app = AgentTUI(_make_schema(), non_interactive=True, session_dir=tmp_path)
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        app._begin_turn("first")
        assert app.busy
        assert _request(_socket_path(app), {"cmd": "send", "message": "then this"})["ok"] is True
        await asyncio.sleep(0.3)
        assert app._test_turns == ["first"], "no second turn may start while one runs"
        # The turn ends: the queued message becomes the next turn.
        app._event_q.put(_QueuedEvent("final_answer", {"text": "first done"}))
        app._event_q.put(None)
        assert await _turns(app, 2) == ["first", "then this"]
        app.exit()


async def test_unbindable_socket_does_not_stop_the_tui(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """A sandbox that refuses the bind (nono grants no such path) must not crash startup.

    The session then runs without a control socket, as before the feature.
    """
    import agentknit._control as control

    from agentknit_tui.app import AgentTUI

    _patch_client(monkeypatch)

    def refused(self: Any, *args: Any, **kwargs: Any) -> None:
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(control.ControlServer, "__init__", refused)
    app = AgentTUI(_make_schema(), non_interactive=True)
    assert app._session.get("control_socket_enabled") is not True
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        assert "1 tools" in _log_text(app) or "session" in _log_text(app)
        app.exit()


async def test_one_shot_drains_the_control_inbox_before_it_exits(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A message sent over the socket while the one-shot turn ran is not dropped.

    One-shot mode never polls the inbox; the turn's end drains it and runs
    what it holds as a further turn, and only then leaves.
    """
    from agentknit_tui.app import AgentTUI

    _bindable_dir(tmp_path)
    _patch_client(monkeypatch)
    _fake_turn(monkeypatch)
    exits: list[bool] = []
    monkeypatch.setattr(AgentTUI, "exit", lambda self, *a, **k: exits.append(True))
    app = AgentTUI(_make_schema(), non_interactive=True, prefill="one-shot task",
                   session_dir=tmp_path)
    async with app.run_test(size=(100, 30)) as pilot:
        for _ in range(100):
            if not app.busy:
                break
            await pilot.pause(0.05)
        # the one-shot turn ran; a control message arrives now, before the
        # end-of-turn drain sees it
        reply = _request(_socket_path(app), {"cmd": "send", "message": "sent mid-turn"})
        assert reply["ok"] is True
        await pilot.pause()
        await pilot.pause(0.2)
        assert await _turns(app, 2) == ["one-shot task", "sent mid-turn"]
        assert "sent mid-turn" in _log_text(app)
        assert exits == [True], "the one-shot session still leaves, after the message ran"


async def test_status_reports_the_protocol_version(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A client learns which requests the server knows from `status`."""
    from agentknit_tui.app import AgentTUI

    _bindable_dir(tmp_path)
    _require_protocol_v1()
    _patch_client(monkeypatch)
    app = AgentTUI(_make_schema(), non_interactive=True, session_dir=tmp_path)
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        assert _request(_socket_path(app), {"cmd": "status"})["protocol"] == 1
        app.exit()


async def test_control_message_sender_reaches_the_turn(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A `sender` on the wire is passed to run_turn as the turn's sender."""
    import agentknit_tui.app as appmod
    from agentknit_tui.app import AgentTUI

    _require_protocol_v1()
    _bindable_dir(tmp_path)
    _patch_client(monkeypatch)
    seen: list[dict[str, Any]] = []
    monkeypatch.setattr(appmod.agentknit, "run_turn", lambda *a, **kw: seen.append(kw))
    monkeypatch.setattr(appmod, "_RUN_TURN_TAKES_SENDER", True)
    app = AgentTUI(_make_schema(), non_interactive=True, session_dir=tmp_path)
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        reply = _request(_socket_path(app), {
            "cmd": "send", "message": "from a peer",
            "sender": {"type": "peer", "name": "a1"}})
        assert reply["ok"] is True
        for _ in range(100):
            if seen:
                break
            await asyncio.sleep(0.02)
        assert [kw.get("sender") for kw in seen] == [{"kind": "peer", "name": "a1"}]
        app.exit()


async def test_control_message_outcome_is_reported(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """`result` follows the turn: pending, running, then done or failed."""
    import agentknit_tui.app as appmod
    from agentknit_tui.app import AgentTUI, _QueuedEvent

    _require_protocol_v1()
    _bindable_dir(tmp_path)
    _patch_client(monkeypatch)
    # The real reporter is kept: the outcome must reach the socket, which
    # the test reads back through `result`.

    # The engine is faked below _run_turn, so the real _run_turn does the
    # reporting.  The turn's end is observed through the real result request.
    def fake_run_turn(client: Any, model: str, session: dict, task: str | None,
                      **kwargs: Any) -> None:
        if task == "fails":
            raise RuntimeError("boom")
        # The engine's own end-of-turn events, drained by the UI thread.
        app._event_q.put(_QueuedEvent("final_answer", {"text": f"done: {task}"}))

    monkeypatch.setattr(appmod.agentknit, "run_turn", fake_run_turn)
    monkeypatch.setattr(appmod, "_RUN_TURN_TAKES_SENDER", True)
    app = AgentTUI(_make_schema(), non_interactive=True, session_dir=tmp_path)
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        path = _socket_path(app)

        async def _await_state(message_id: int, state: str) -> dict[str, Any]:
            """Poll `result` until the message reports *state*."""
            loop = asyncio.get_running_loop()
            deadline = loop.time() + 5.0
            reply: dict[str, Any] = {}
            while loop.time() < deadline:
                reply = _request(path, {"cmd": "result", "id": message_id})
                if reply["state"] == state:
                    break
                await asyncio.sleep(0.02)
            return reply

        done_id = _request(path, {"cmd": "send", "message": "works"})["id"]
        assert (await _await_state(done_id, "done")) == {
            "ok": True, "id": done_id, "state": "done", "error": None}
        failed_id = _request(path, {"cmd": "send", "message": "fails"})["id"]
        assert (await _await_state(failed_id, "failed")) == {
            "ok": True, "id": failed_id, "state": "failed", "error": "boom"}
        app.exit()


async def test_cancelled_control_message_never_runs(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A message cancelled while a turn runs is skipped when the turn ends."""
    from agentknit_tui.app import AgentTUI, _QueuedEvent

    _require_protocol_v1()
    _bindable_dir(tmp_path)
    _patch_client(monkeypatch)
    _fake_turn(monkeypatch, hang=True)
    app = AgentTUI(_make_schema(), non_interactive=True, session_dir=tmp_path)
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        app._begin_turn("first")
        path = _socket_path(app)
        dropped = _request(path, {"cmd": "send", "message": "never mind"})["id"]
        _request(path, {"cmd": "send", "message": "still wanted"})
        assert _request(path, {"cmd": "cancel", "id": dropped})["cancelled"] is True
        assert _request(path, {"cmd": "status"})["pending"] == 1
        app._event_q.put(_QueuedEvent("final_answer", {"text": "first done"}))
        app._event_q.put(None)
        assert await _turns(app, 2) == ["first", "still wanted"]
        assert _request(path, {"cmd": "result", "id": dropped})["state"] == "cancelled"
        app.exit()


async def test_control_message_reports_an_engine_handled_error_as_failed(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A turn the engine ends on an error it handled itself is `failed`, not `done`.

    The engine logs most API errors and returns a result carrying the error
    instead of raising; the TUI must read it, or `result` says `done` for a
    turn that produced no reply.
    """
    import agentknit_tui.app as appmod
    from agentknit_tui.app import AgentTUI, _QueuedEvent

    _require_protocol_v1()
    _bindable_dir(tmp_path)
    _patch_client(monkeypatch)

    def fake_run_turn(client: Any, model: str, session: dict, task: str | None,
                      **kwargs: Any) -> Any:
        # What agentknit.run_turn returns after an API error: no exception.
        return types.SimpleNamespace(error="API error: upstream is down")

    monkeypatch.setattr(appmod.agentknit, "run_turn", fake_run_turn)
    monkeypatch.setattr(appmod, "_RUN_TURN_TAKES_SENDER", True)
    app = AgentTUI(_make_schema(), non_interactive=True, session_dir=tmp_path)
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        path = _socket_path(app)

        async def _await_state(message_id: int, state: str) -> dict[str, Any]:
            loop = asyncio.get_running_loop()
            deadline = loop.time() + 5.0
            reply: dict[str, Any] = {}
            while loop.time() < deadline:
                reply = _request(path, {"cmd": "result", "id": message_id})
                if reply["state"] == state:
                    break
                await asyncio.sleep(0.02)
            return reply

        failed_id = _request(path, {"cmd": "send", "message": "say hello"})["id"]
        assert (await _await_state(failed_id, "failed")) == {
            "ok": True, "id": failed_id, "state": "failed",
            "error": "API error: upstream is down"}
        app.exit()
