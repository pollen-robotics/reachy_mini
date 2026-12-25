"""Unit tests for the webcam source of the mockup simulation.

A test pattern limited to one format stands in for the webcam, so no camera is
needed.
"""

from typing import Any, cast
from unittest.mock import MagicMock

import pytest

from reachy_mini.media import media_server as ms
from reachy_mini.media.media_server import GstMediaServer

Gst = ms.Gst

WIDTH, HEIGHT = 1280, 720


def _webcam(caps: str, encoder: str = "") -> str:
    return (
        "videotestsrc pattern=white num-buffers=5 ! capsfilter caps=video/x-raw,"
        f"{caps},framerate=30/1{encoder}"
    )


@pytest.mark.parametrize("system", ["Linux", "Darwin"])
@pytest.mark.parametrize(
    ("webcam", "has_borders"),
    [
        (_webcam("width=1280,height=720"), False),
        (_webcam("width=640,height=360"), False),
        # 4:3: borders on the sides, not a stretched image.
        (_webcam("width=640,height=480"), True),
        (_webcam("width=1280,height=720", " ! jpegenc"), False),
    ],
    ids=["raw-720p", "raw-360p", "raw-4:3", "mjpeg-720p"],
)
def test_webcam_reaches_the_requested_size(
    monkeypatch: pytest.MonkeyPatch, system: str, webcam: str, has_borders: bool
) -> None:
    """Any webcam format reaches the pipeline at the requested size, undistorted."""
    if system == "Darwin" and "jpegenc" in webcam:
        pytest.skip("autovideosrc only outputs raw video")
    Gst.init([])
    make = Gst.ElementFactory.make

    def fake_make(name: str, *args: Any) -> Any:
        if name != "autovideosrc":
            return make(name, *args)
        assert system != "Linux", "Linux must not use autovideosrc"
        return Gst.parse_bin_from_description(webcam, True)

    monkeypatch.setattr(ms.Gst.ElementFactory, "make", fake_make)
    monkeypatch.setattr(ms, "LINUX_WEBCAM_SOURCE", webcam)
    monkeypatch.setattr(ms.platform, "system", lambda: system)
    monkeypatch.setattr(GstMediaServer, "resolution", (WIDTH, HEIGHT))
    monkeypatch.setattr(GstMediaServer, "framerate", 30)
    monkeypatch.setattr(GstMediaServer, "__del__", lambda self: None)
    server = cast(GstMediaServer, object.__new__(GstMediaServer))
    server._logger = MagicMock()

    pipeline = Gst.Pipeline.new("mockup_camera")
    gray = make("capsfilter")
    gray.set_property("caps", Gst.Caps.from_string("video/x-raw,format=I420"))
    sink = make("appsink")
    sink.set_property("sync", False)
    elements = [*server._build_autovideo_source(), gray, sink]
    for element in elements:
        pipeline.add(element)
    for upstream, downstream in zip(elements, elements[1:]):
        assert upstream.link(downstream)

    pipeline.set_state(Gst.State.PLAYING)
    try:
        sample = sink.emit("try-pull-sample", 5 * Gst.SECOND)
        assert sample is not None, "the webcam source produced no frame"
        caps = sample.get_caps().get_structure(0)
        assert (caps.get_value("width"), caps.get_value("height")) == (WIDTH, HEIGHT)
        data = sample.get_buffer().extract_dup(0, WIDTH * HEIGHT)
        middle_row = data[HEIGHT // 2 * WIDTH :]
        # Decoders don't all give the same white: only tell light from dark.
        assert (middle_row[2] < 128) == has_borders
        assert middle_row[WIDTH // 2] > 128
    finally:
        pipeline.set_state(Gst.State.NULL)
