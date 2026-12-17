"""Unit tests for the shared appsrc gap-aware buffer push helper."""

import threading
import time
from collections.abc import Callable, Iterator
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import gi
import numpy as np
import pytest

gi.require_version("Gst", "1.0")
from gi.repository import Gst  # noqa: E402

from reachy_mini.media.audio_base import AudioBase  # noqa: E402

if TYPE_CHECKING:
    from reachy_mini.media.audio_gstreamer import GStreamerAudio

Gst.init([])


class _FakeAppsrc:
    """Stand-in for ``Gst.AppSrc`` capturing the pushed buffer."""

    def __init__(self, running_time_ns: int) -> None:
        self._running_time = running_time_ns
        self.pushed: Gst.Buffer | None = None

    def get_current_running_time(self) -> int:
        return self._running_time

    def push_buffer(self, buf: Gst.Buffer) -> Gst.FlowReturn:
        self.pushed = buf
        return Gst.FlowReturn.OK


def _fake_self(running_time_ns: int, prev_pts_ns: int) -> AudioBase:
    """Return a stand-in carrying just the attrs the helper touches."""
    return cast(
        AudioBase,
        SimpleNamespace(
            SAMPLE_RATE=AudioBase.SAMPLE_RATE,
            GAP_RESET_NS=AudioBase.GAP_RESET_NS,
            _appsrc=_FakeAppsrc(running_time_ns),
            _appsrc_pts=prev_pts_ns,
        ),
    )


def test_push_first_buffer_anchors_to_running_time() -> None:
    """First buffer after start/flush is stamped with running-time + DISCONT."""
    fake = _fake_self(running_time_ns=2_000_000_000, prev_pts_ns=-1)
    data = np.zeros(1600, dtype=np.float32)

    ret = AudioBase._push_appsrc_buffer(fake, data)

    assert ret == Gst.FlowReturn.OK
    buf = fake._appsrc.pushed
    assert buf is not None
    assert buf.has_flags(Gst.BufferFlags.DISCONT)
    assert buf.pts == 2_000_000_000
    assert buf.dts == 2_000_000_000
    assert fake._appsrc_pts == 2_100_000_000


def test_push_continues_without_gap() -> None:
    """Follow-up buffers within GAP_RESET_NS are placed contiguously, untimestamped."""
    fake = _fake_self(running_time_ns=1_050_000_000, prev_pts_ns=1_100_000_000)
    data = np.zeros(800, dtype=np.float32)

    AudioBase._push_appsrc_buffer(fake, data)

    buf = fake._appsrc.pushed
    assert buf is not None
    assert not buf.has_flags(Gst.BufferFlags.DISCONT)
    assert buf.pts == Gst.CLOCK_TIME_NONE
    assert buf.dts == Gst.CLOCK_TIME_NONE
    assert fake._appsrc_pts == 1_150_000_000


def test_push_resets_after_large_gap() -> None:
    """A gap larger than GAP_RESET_NS re-anchors to running-time + DISCONT."""
    fake = _fake_self(running_time_ns=1_400_000_000, prev_pts_ns=1_100_000_000)
    data = np.zeros(800, dtype=np.float32)

    AudioBase._push_appsrc_buffer(fake, data)

    buf = fake._appsrc.pushed
    assert buf is not None
    assert buf.has_flags(Gst.BufferFlags.DISCONT)
    assert buf.pts == 1_400_000_000
    assert fake._appsrc_pts == 1_450_000_000


def test_push_without_appsrc_returns_none() -> None:
    """Helper is a no-op when ``_appsrc`` is not initialized."""
    fake = cast(
        AudioBase,
        SimpleNamespace(
            SAMPLE_RATE=AudioBase.SAMPLE_RATE,
            GAP_RESET_NS=AudioBase.GAP_RESET_NS,
            _appsrc_pts=-1,
        ),
    )

    ret = AudioBase._push_appsrc_buffer(fake, np.zeros(100, dtype=np.float32))

    assert ret is None


def test_clear_player_flushes_past_the_mixer() -> None:
    """clear_player() flushes up to the sink, which keeps a segment and plays on."""
    from reachy_mini.media.audio_gstreamer import GStreamerAudio

    caps = "audio/x-raw,format=F32LE,channels=2,rate=16000,layout=interleaved"
    pipeline = Gst.parse_launch(
        f"appsrc name=src is-live=true format=time caps={caps} ! queue ! audiomixer name=mix"
        f" audiotestsrc is-live=true wave=silence ! {caps} ! queue ! mix."
        " mix. ! queue ! fakesink name=sink sync=true"
    )
    seen: list[str] = []

    def probe(pad: Gst.Pad, info: Gst.PadProbeInfo) -> Gst.PadProbeReturn:
        if info.type & Gst.PadProbeType.BUFFER:
            seen.append("buffer")
        elif info.get_event().type == Gst.EventType.FLUSH_STOP:
            seen.append("flush")
        return Gst.PadProbeReturn.OK

    sink_pad = pipeline.get_by_name("sink").get_static_pad("sink")
    sink_pad.add_probe(Gst.PadProbeType.BUFFER | Gst.PadProbeType.EVENT_FLUSH, probe)
    fake = SimpleNamespace(
        _appsrc=pipeline.get_by_name("src"),
        _mixer=pipeline.get_by_name("mix"),
        _pipeline_playback=pipeline,
        _head_wobbler=None,
        _appsrc_pts=-1,
        logger=SimpleNamespace(info=lambda *a: None, warning=lambda *a: None),
    )

    def within_2s(condition: Callable[[], bool]) -> bool:
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if condition():
                return True
            time.sleep(0.01)
        return False

    def buffer_after_last_flush() -> bool:
        return within_2s(lambda: bool(seen) and seen[-1] == "buffer")

    pipeline.set_state(Gst.State.PLAYING)
    try:
        assert buffer_after_last_flush()

        GStreamerAudio.clear_player(fake)  # type: ignore[arg-type]

        assert "flush" in seen
        # The resent segment crosses the queue on its own thread.
        assert within_2s(
            lambda: sink_pad.get_sticky_event(Gst.EventType.SEGMENT, 0) is not None
        )
        # The mixer's output task survived the flush.
        assert buffer_after_last_flush()
    finally:
        pipeline.set_state(Gst.State.NULL)


@pytest.fixture(params=["two_pipelines", "software_aec"])
def local_audio(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> Iterator["GStreamerAudio"]:
    """Yield the LOCAL backend on test elements, with and without software AEC."""
    from reachy_mini.media import audio_gstreamer

    aec = request.param == "software_aec"
    make = Gst.ElementFactory.make
    if aec and not all(
        Gst.ElementFactory.find(name) for name in ("webrtcdsp", "webrtcechoprobe")
    ):
        pytest.skip("webrtcdsp not available")

    def fake_make(factory: str, name: str | None = None) -> Gst.Element | None:
        if factory == "autoaudiosrc":
            source = make("audiotestsrc")
            source.set_property("is-live", True)
            return source
        if factory == "autoaudiosink":
            sink = make("fakesink", "speaker")
            sink.set_property("sync", True)
            return sink
        if factory in ("webrtcdsp", "webrtcechoprobe") and not aec:
            return None
        return make(factory, name)

    monkeypatch.setattr(Gst.ElementFactory, "make", staticmethod(fake_make))
    monkeypatch.setattr(audio_gstreamer, "get_audio_device", lambda kind: None)
    monkeypatch.setattr(audio_gstreamer, "has_reachymini_asoundrc", lambda: False)
    audio = audio_gstreamer.GStreamerAudio()
    assert audio._shared_pipeline is aec
    yield audio
    audio.stop_playing()
    audio.stop_recording()


def _mic_delivers(audio: "GStreamerAudio") -> bool:
    """Return whether fresh mic audio arrives, ignoring what was queued before."""
    while audio.get_audio_sample() is not None:
        pass
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        if audio.get_audio_sample() is not None:
            return True
    return False


def _speaker_runs(audio: "GStreamerAudio") -> bool:
    """Return whether buffers reach the speaker."""
    reached = threading.Event()

    def on_buffer(pad: Gst.Pad, info: Gst.PadProbeInfo) -> Gst.PadProbeReturn:
        reached.set()
        return Gst.PadProbeReturn.REMOVE

    speaker = audio._pipeline_playback.get_by_name("speaker")
    speaker.get_static_pad("sink").add_probe(Gst.PadProbeType.BUFFER, on_buffer)
    return reached.wait(2.0)


def test_stop_playing_keeps_the_mic(local_audio: "GStreamerAudio") -> None:
    """stop_playing(), which cancel_move() calls, must not silence the mic."""
    local_audio.start_recording()
    local_audio.start_playing()
    assert _mic_delivers(local_audio)

    local_audio.stop_playing()

    assert _mic_delivers(local_audio)


def test_stop_recording_keeps_the_speaker(local_audio: "GStreamerAudio") -> None:
    """stop_recording() ends capture only."""
    local_audio.start_recording()
    local_audio.start_playing()
    assert _speaker_runs(local_audio)

    local_audio.stop_recording()

    assert _speaker_runs(local_audio)
    assert not _mic_delivers(local_audio)


def test_clear_player_leaves_the_mic_pipeline_alone(
    local_audio: "GStreamerAudio", monkeypatch: pytest.MonkeyPatch
) -> None:
    """A barge-in flush must not pause capture (#1666)."""
    if local_audio._shared_pipeline:
        pytest.skip("the software AEC needs one pipeline")
    local_audio.start_recording()
    local_audio.start_playing()
    assert _mic_delivers(local_audio)
    states: list[Gst.State] = []
    monkeypatch.setattr(local_audio._pipeline_record, "set_state", states.append)

    local_audio.clear_player()

    assert states == []
    assert _mic_delivers(local_audio)
    monkeypatch.undo()
