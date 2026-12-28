"""Tests for the local IPC camera's startup frame using a synthetic source."""

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from logging import Logger
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from reachy_mini.media import camera_gstreamer
from reachy_mini.media.camera_constants import ReachyMiniLiteCamSpecs
from reachy_mini.media.camera_gstreamer import GLib, Gst, GstApp, GStreamerCamera


@pytest.fixture
def camera(monkeypatch: pytest.MonkeyPatch) -> Iterator[GStreamerCamera]:
    """Load the real camera appsink without opening a device or IPC endpoint."""

    def build_source(camera: GStreamerCamera) -> None:
        width, height = camera.resolution
        source = Gst.ElementFactory.make("appsrc", "synthetic")
        source.set_property("is-live", True)
        source.set_property("format", Gst.Format.TIME)
        source.set_property(
            "caps",
            Gst.Caps.from_string(
                f"video/x-raw,format=BGR,width={width},height={height},framerate=10/1"
            ),
        )
        camera._appsink_video.set_property("sync", False)
        camera.pipeline.add(source)
        assert source.link(camera._appsink_video)

    monkeypatch.setattr(GStreamerCamera, "_build_ipc_source", build_source)
    monkeypatch.setattr(camera_gstreamer, "Thread", Mock())
    monkeypatch.setattr(GLib, "timeout_add_seconds", Mock())
    camera = GStreamerCamera(camera_specs=ReachyMiniLiteCamSpecs())
    try:
        yield camera
    finally:
        camera.close()


def push_frame(camera: GStreamerCamera, value: int) -> None:
    """Queue a distinguishable uniform BGR frame."""
    width, height = camera.resolution
    buffer = Gst.Buffer.new_wrapped(bytes([value]) * (width * height * 3))
    buffer.pts = 0
    source = camera.pipeline.get_by_name("synthetic")
    assert source.emit("push-buffer", buffer) == Gst.FlowReturn.OK


def test_first_read_returns_startup_frame_once(camera: GStreamerCamera) -> None:
    """The startup wait must leave its only frame available to the caller."""
    push_frame(camera, 11)
    camera.open()

    frame = camera.read()
    assert frame is not None
    assert (frame == 11).all()
    assert camera.read() is None


def test_newer_frame_supersedes_startup_frame(camera: GStreamerCamera) -> None:
    """Prefer an already queued newer frame and discard the startup fallback."""
    push_frame(camera, 11)
    camera.open()
    queued = Event()

    def on_sample(_sink: Gst.Element) -> Gst.FlowReturn:
        queued.set()
        return Gst.FlowReturn.OK

    camera._appsink_video.connect("new-sample", on_sample)
    camera._appsink_video.set_property("emit-signals", True)
    push_frame(camera, 22)
    assert queued.wait(timeout=2)

    frame = camera.read()
    assert frame is not None
    assert (frame == 22).all()
    assert camera.read() is None


@pytest.mark.parametrize("reopen", [False, True], ids=["closed", "empty-reopen"])
def test_close_clears_startup_frame(
    camera: GStreamerCamera, monkeypatch: pytest.MonkeyPatch, reopen: bool
) -> None:
    """Neither a closed reader nor a reopen without frames returns old data."""
    push_frame(camera, 11)
    camera.open()
    camera.close()

    if reopen:
        clock = Mock(side_effect=[0, 0, 2])
        monkeypatch.setattr(camera_gstreamer, "time", SimpleNamespace(monotonic=clock))
        camera.open()
    assert camera.read() is None


@pytest.mark.parametrize("reopen", [False, True], ids=["closed", "reopened"])
def test_pending_open_cannot_restore_old_startup_frame(
    camera: GStreamerCamera, monkeypatch: pytest.MonkeyPatch, reopen: bool
) -> None:
    """A sample pulled before close cannot replace the current startup cache."""
    sample_pulled = Event()
    finish_open = Event()
    get_sample = camera_gstreamer.get_sample
    queue_after_reopen = reopen

    def pause_after_first_sample(
        sink: GstApp.AppSink, logger: Logger, timeout_ns: int = 20_000_000
    ) -> bytes | None:
        nonlocal queue_after_reopen
        if sample_pulled.is_set() and queue_after_reopen:
            # The reopened pipeline is now ready to accept a synthetic frame.
            push_frame(camera, 22)
            queue_after_reopen = False
        frame = get_sample(sink, logger, timeout_ns)
        if frame is not None and not sample_pulled.is_set():
            sample_pulled.set()
            finish_open.wait(timeout=5)
        return frame

    monkeypatch.setattr(camera_gstreamer, "get_sample", pause_after_first_sample)
    push_frame(camera, 11)
    with ThreadPoolExecutor(max_workers=1) as executor:
        pending_open = executor.submit(camera.open)
        try:
            assert sample_pulled.wait(timeout=5)
            camera.close()
            assert camera.pipeline.get_state(0).state == Gst.State.NULL
            if reopen:
                camera.open()
            assert not pending_open.done()
        finally:
            finish_open.set()
        pending_open.result(timeout=5)

    frame = camera.read()
    if reopen:
        assert frame is not None
        assert (frame == 22).all()
        assert camera.read() is None
    else:
        assert frame is None
