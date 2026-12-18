"""Unit tests for restarting the WebRTC pipeline after an error.

An ERROR on the sender pipeline stops it (video and audio together) while
WebRTC clients can still connect, so the media server rebuilds it like
`stop()` / `start()` do, within a restart budget. GLib timers and the
pipeline itself are stubbed.
"""

from __future__ import annotations

import logging
from threading import Event, RLock, Thread
from typing import Any, Dict, List, cast
from unittest.mock import MagicMock

import pytest

from reachy_mini.media import media_server as ms
from reachy_mini.media.media_server import (
    CAMERA_FIRST_FRAME_TIMEOUT_S,
    PIPELINE_RESTART_DELAY_S,
    PIPELINE_RESTART_LIMIT,
    PIPELINE_RESTART_WINDOW_S,
    GstMediaServer,
)


def _make_server(running: bool = True) -> GstMediaServer:
    """Build a minimal ``GstMediaServer`` instance without booting GStreamer."""
    server = cast(GstMediaServer, object.__new__(GstMediaServer))
    server._logger = logging.getLogger("test_restart")
    server._mic_reopen_source_id = None
    server._pipeline_running = running
    server._pipeline_restart_source_id = None
    server._pipeline_lock = RLock()
    server._pipeline_restart_times = []
    server._pipeline_sender = MagicMock()
    server._cam_path = ""
    server._camera_watchdog_source_id = None
    server._camera_probe_armed = False
    # Stubs for `__del__` -> `close()`.
    server._loop = MagicMock()
    server._bus_sender = MagicMock()
    return server


@pytest.fixture
def timers(monkeypatch: pytest.MonkeyPatch) -> Dict[str, List[Any]]:
    """Replace ``GLib.timeout_add_seconds`` / ``source_remove`` with stubs."""
    journal: Dict[str, List[Any]] = {"added": [], "removed": []}
    next_id = [200]

    def fake_add(secs: int, fn: Any, *args: Any) -> int:
        next_id[0] += 1
        journal["added"].append((next_id[0], secs, fn, args))
        return next_id[0]

    monkeypatch.setattr(ms.GLib, "timeout_add_seconds", fake_add)
    monkeypatch.setattr(
        ms.GLib, "source_remove", lambda sid: journal["removed"].append(sid)
    )
    return journal


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> List[float]:
    now = [1000.0]
    monkeypatch.setattr(ms.time, "monotonic", lambda: now[0])
    return now


def _error(server: GstMediaServer, pipeline: Any = None) -> bool:
    msg = MagicMock(type=ms.Gst.MessageType.ERROR)
    msg.parse_error.return_value = (MagicMock(message="boom"), "")
    target = server._pipeline_sender if pipeline is None else pipeline
    return server._on_bus_message(MagicMock(), msg, target)


def test_error_on_a_running_pipeline_schedules_one_restart(
    timers: Dict[str, List[Any]], clock: List[float]
) -> None:
    server = _make_server()

    assert _error(server) is False  # the dead pipeline's watch goes away
    _error(server)  # already pending

    assert len(timers["added"]) == 1
    _, delay_s, fn, _ = timers["added"][0]
    assert delay_s == PIPELINE_RESTART_DELAY_S
    assert fn == server._restart_pipeline


def test_no_restart_when_stopped_or_for_a_stale_pipeline(
    timers: Dict[str, List[Any]], clock: List[float]
) -> None:
    _error(_make_server(running=False))
    _error(_make_server(), pipeline=MagicMock())

    assert timers["added"] == []


def test_restart_stops_then_starts(
    monkeypatch: pytest.MonkeyPatch, timers: Dict[str, List[Any]], clock: List[float]
) -> None:
    server = _make_server()
    calls: List[str] = []
    monkeypatch.setattr(server, "stop", lambda: calls.append("stop"))
    monkeypatch.setattr(server, "start", lambda: calls.append("start") or True)

    _error(server)
    assert server._restart_pipeline() is False

    assert calls == ["stop", "start"]
    assert server._pipeline_restart_source_id is None


def test_restarts_are_capped_per_window(
    monkeypatch: pytest.MonkeyPatch, timers: Dict[str, List[Any]], clock: List[float]
) -> None:
    server = _make_server()
    monkeypatch.setattr(server, "stop", lambda: None)
    monkeypatch.setattr(server, "start", lambda: True)

    for _ in range(PIPELINE_RESTART_LIMIT + 2):
        _error(server)
        if server._pipeline_restart_source_id is not None:
            server._restart_pipeline()
        clock[0] += 1.0
    assert len(timers["added"]) == PIPELINE_RESTART_LIMIT

    clock[0] += PIPELINE_RESTART_WINDOW_S
    _error(server)
    assert len(timers["added"]) == PIPELINE_RESTART_LIMIT + 1


def test_stop_cancels_a_pending_restart(
    timers: Dict[str, List[Any]], clock: List[float]
) -> None:
    server = _make_server()
    _error(server)
    pending = server._pipeline_restart_source_id

    server.stop()

    assert timers["removed"] == [pending]
    assert server._pipeline_restart_source_id is None
    assert server._pipeline_running is False


def test_restart_yields_to_a_stop_running_on_another_thread(
    monkeypatch: pytest.MonkeyPatch, timers: Dict[str, List[Any]], clock: List[float]
) -> None:
    """A `release_media()` racing the restart must not be undone by it."""
    server = _make_server()
    calls: List[str] = []
    monkeypatch.setattr(server, "stop", lambda: calls.append("stop"))
    monkeypatch.setattr(server, "start", lambda: calls.append("start"))
    _error(server)

    # The daemon's `stop()` holds the lock on its own thread.
    held, done = Event(), Event()

    def hold_lock() -> None:
        with server._pipeline_lock:
            held.set()
            done.wait(5)

    holder = Thread(target=hold_lock)
    holder.start()
    held.wait(5)
    try:
        assert server._restart_pipeline() is False
    finally:
        done.set()
        holder.join()

    assert calls == []


def test_restart_skipped_when_released_before_it_runs(
    monkeypatch: pytest.MonkeyPatch, timers: Dict[str, List[Any]], clock: List[float]
) -> None:
    server = _make_server()
    calls: List[str] = []
    monkeypatch.setattr(server, "stop", lambda: calls.append("stop"))
    monkeypatch.setattr(server, "start", lambda: calls.append("start"))
    _error(server)

    server._pipeline_running = False  # media released in the meantime
    assert server._restart_pipeline() is False

    assert calls == []


def test_failed_restart_is_logged_and_leaves_media_stopped(
    monkeypatch: pytest.MonkeyPatch,
    timers: Dict[str, List[Any]],
    clock: List[float],
    caplog: pytest.LogCaptureFixture,
) -> None:
    server = _make_server()

    def failing_start() -> None:
        raise RuntimeError("camera gone")

    monkeypatch.setattr(server, "start", failing_start)
    _error(server)

    with caplog.at_level(logging.ERROR, logger="test_restart"):
        assert server._restart_pipeline() is False

    assert "restart failed" in caplog.text
    assert server._pipeline_running is False
    # The lock was released: a later stop() doesn't deadlock.
    assert server._pipeline_lock.acquire(blocking=False)
    server._pipeline_lock.release()


def test_restart_retries_a_pipeline_that_refuses_to_play(
    monkeypatch: pytest.MonkeyPatch, timers: Dict[str, List[Any]], clock: List[float]
) -> None:
    """A failed start() leaves media not running, so the restart retries itself."""
    server = _make_server()

    def stop() -> None:
        server._pipeline_running = False

    monkeypatch.setattr(server, "stop", stop)
    monkeypatch.setattr(server, "start", lambda: False)
    _error(server)

    while server._pipeline_restart_source_id is not None:
        server._restart_pipeline()
        clock[0] += 1.0

    assert len(timers["added"]) == PIPELINE_RESTART_LIMIT
    # Given up: left stopped, so the daemon's acquire can start it again.
    assert server.is_running is False


def test_giving_up_stops_the_pipeline(
    monkeypatch: pytest.MonkeyPatch, timers: Dict[str, List[Any]], clock: List[float]
) -> None:
    """Once the budget is spent, a failing pipeline is stopped, not left half-dead."""
    server = _make_server()
    server._pipeline_restart_times = [clock[0]] * PIPELINE_RESTART_LIMIT
    stops: List[None] = []
    monkeypatch.setattr(server, "stop", lambda: stops.append(None))
    gave_up = MagicMock()
    server.set_gave_up_handler(gave_up)

    _error(server)

    assert timers["added"] == []
    assert len(stops) == 1
    gave_up.assert_called_once()


def test_start_reports_a_pipeline_that_refuses_to_play() -> None:
    """A FAILURE on PLAYING is reported and the pipeline left stopped."""
    server = _make_server(running=False)
    server._pipeline_needs_rebuild = False
    server._pipeline_sender.set_state.return_value = ms.Gst.StateChangeReturn.FAILURE

    assert server.start() is False
    assert server._pipeline_running is False
    assert server._pipeline_needs_rebuild is True
    server._pipeline_sender.set_state.assert_called_with(ms.Gst.State.NULL)


def test_start_waits_for_an_async_start_to_fail() -> None:
    """A busy camera on mfvideosrc only fails once the async change completes."""
    server = _make_server(running=False)
    server._pipeline_needs_rebuild = False
    sender = server._pipeline_sender
    sender.set_state.return_value = ms.Gst.StateChangeReturn.ASYNC
    sender.get_state.return_value = (ms.Gst.StateChangeReturn.FAILURE, None, None)

    assert server.start() is False
    assert server.is_running is False
    sender.set_state.assert_called_with(ms.Gst.State.NULL)


def test_start_succeeds_once_an_async_start_completes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An async start that completes is a successful start."""
    monkeypatch.setattr(ms.GLib, "timeout_add_seconds", lambda *a: 1)
    server = _make_server(running=False)
    server._pipeline_needs_rebuild = False
    sender = server._pipeline_sender
    sender.set_state.return_value = ms.Gst.StateChangeReturn.ASYNC
    sender.get_state.return_value = (ms.Gst.StateChangeReturn.SUCCESS, None, None)

    assert server.start() is True
    assert server.is_running is True


def _with_camera(server: GstMediaServer) -> GstMediaServer:
    server._cam_path = "imx708"
    server._camera_frame_seen = False
    server._camera_probe_armed = True
    server.camera_failed = False
    server._pipeline_needs_rebuild = False
    server._pipeline_sender.set_state.return_value = ms.Gst.StateChangeReturn.SUCCESS
    return server


def _watchdogs(timers: Dict[str, List[Any]], server: GstMediaServer) -> List[Any]:
    return [
        entry
        for entry in timers["added"]
        if getattr(entry[2], "__func__", None)
        is GstMediaServer._check_camera_first_frame
    ]


def test_start_arms_the_first_frame_watchdog_only_with_a_camera(
    timers: Dict[str, List[Any]],
) -> None:
    server = _with_camera(_make_server(running=False))
    assert server.start() is True
    (watchdog,) = _watchdogs(timers, server)
    assert watchdog[1] == CAMERA_FIRST_FRAME_TIMEOUT_S

    audio_only = _make_server(running=False)
    audio_only._pipeline_needs_rebuild = False
    audio_only._pipeline_sender.set_state.return_value = (
        ms.Gst.StateChangeReturn.SUCCESS
    )
    timers["added"].clear()
    assert audio_only.start() is True
    assert _watchdogs(timers, audio_only) == []


def test_a_camera_that_sent_a_frame_is_kept(
    monkeypatch: pytest.MonkeyPatch, timers: Dict[str, List[Any]]
) -> None:
    server = _with_camera(_make_server())
    monkeypatch.setattr(server, "stop", lambda: pytest.fail("stopped"))
    server._camera_frame_seen = True

    assert server._check_camera_first_frame() is False
    assert server._cam_path == "imx708"
    assert server.camera_failed is False


def test_a_silent_camera_is_dropped_and_media_restarts_audio_only(
    monkeypatch: pytest.MonkeyPatch, timers: Dict[str, List[Any]]
) -> None:
    """A camera that never sends a frame must not block WebRTC sessions."""
    server = _with_camera(_make_server())
    calls: List[str] = []
    monkeypatch.setattr(server, "stop", lambda: calls.append("stop"))
    monkeypatch.setattr(
        server, "start", lambda: calls.append(f"start:{server._cam_path!r}") or True
    )

    assert server._check_camera_first_frame() is False

    assert calls == ["stop", "start:''"]
    assert server.camera_failed is True


def test_first_frame_check_yields_to_a_stop_running_elsewhere(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = _with_camera(_make_server())
    monkeypatch.setattr(server, "stop", lambda: pytest.fail("stopped"))
    holding, release = Event(), Event()

    def hold() -> None:
        with server._pipeline_lock:
            holding.set()
            release.wait(5)

    t = Thread(target=hold)
    t.start()
    holding.wait(5)
    try:
        assert server._check_camera_first_frame() is True  # retried later
    finally:
        release.set()
        t.join()


def test_stop_cancels_the_first_frame_watchdog(
    timers: Dict[str, List[Any]],
) -> None:
    server = _with_camera(_make_server(running=False))
    server.start()
    pending = server._camera_watchdog_source_id

    server.stop()

    assert pending in timers["removed"]
    assert server._camera_watchdog_source_id is None


def test_start_does_not_arm_the_watchdog_for_a_simulated_camera(
    timers: Dict[str, List[Any]],
) -> None:
    server = _with_camera(_make_server(running=False))
    server._cam_path = "use_sim"
    assert server.start() is True
    assert _watchdogs(timers, server) == []


def test_start_does_not_arm_the_watchdog_when_no_probe_was_placed(
    timers: Dict[str, List[Any]],
) -> None:
    server = _with_camera(_make_server(running=False))
    server._camera_probe_armed = False
    assert server.start() is True
    assert _watchdogs(timers, server) == []
