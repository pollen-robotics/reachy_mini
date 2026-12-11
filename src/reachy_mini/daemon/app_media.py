"""Camera, microphone and speaker for robot modules (the robot side of JS apps).

A Python app on the robot reads camera frames from the daemon's IPC endpoint
and opens the audio devices itself (``MediaManager`` with the ``LOCAL``
backend). A robot module runs sandboxed, with no device or file access, so the
daemon does it on its behalf: the very same ``GStreamerCamera`` and
``GStreamerAudio``, driven from here and streamed over the module's media link
(see :mod:`reachy_mini.daemon.app_link`). A module therefore gets what a Python
app gets: frames, the (echo-cancelled) microphone, a speaker it streams to,
barge-in and head wobbling while it speaks. (The direction of arrival is in
the robot state, ``ctx.reachy`` reads it like any client.)

Everything is opened on first use and released when the module's media link
closes.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Optional, Protocol

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from reachy_mini.media.audio_gstreamer import GStreamerAudio
    from reachy_mini.media.camera_constants import CameraResolution, CameraSpecs
    from reachy_mini.media.camera_gstreamer import GStreamerCamera

FRAME_FORMATS = ("jpeg", "rgb")
# How long a frame request waits for the camera (its first frame included).
FRAME_TIMEOUT_S = 3.0
# How far ahead of the speaker a module may queue audio. Playback is real
# time, so more than this is a module pushing faster than it plays.
SPEAKER_MAX_QUEUED_S = 60.0

SpeechOffsets = tuple[float, float, float, float, float, float]


class MediaUnavailable(RuntimeError):
    """The robot can't provide this media (no camera, no audio card, ...)."""


@dataclass(frozen=True)
class Frame:
    """One camera frame, encoded as the module asked."""

    data: bytes
    width: int
    height: int
    format: str


class MediaSource(Protocol):
    """What a module's media link needs from the robot (faked in tests)."""

    mic_rate: int
    mic_channels: int
    speaker_rate: int
    speaker_channels: int

    def frame(self, width: Optional[int], fmt: str, quality: int) -> Frame:
        """Return the latest camera frame (blocking; call from a thread)."""
        ...

    def start_mic(self, on_chunk: Callable[[bytes], None]) -> None:
        """Stream interleaved float32 mic samples to ``on_chunk`` (any thread)."""
        ...

    def stop_mic(self) -> None:
        """Stop calling the mic callback."""
        ...

    def play(self, pcm: bytes) -> None:
        """Queue interleaved float32 samples on the speaker."""
        ...

    def clear_speaker(self) -> None:
        """Drop the queued speaker audio (barge-in)."""
        ...

    def set_wobbling(self, enabled: bool) -> None:
        """Move the head with what the module plays, or stop doing so."""
        ...

    def close(self) -> None:
        """Release every device opened for the module."""
        ...


JpegEncoder = Callable[[npt.NDArray[np.uint8], int], Optional[bytes]]


def encode_frame(
    bgr: npt.NDArray[np.uint8],
    width: Optional[int],
    fmt: str,
    quality: int,
    jpeg: JpegEncoder,
) -> Frame:
    """Scale a BGR frame down to ``width`` (keeping its aspect) and encode it.

    Scaling picks the nearest pixel (numpy only: the robot's daemon has no
    OpenCV); ``jpeg`` encodes, e.g. the camera's ``encode_jpeg``.
    """
    if fmt not in FRAME_FORMATS:
        raise ValueError(f"format must be one of {', '.join(FRAME_FORMATS)}")
    image = bgr
    height, full_width = image.shape[:2]
    if width is not None and 0 < width < full_width:
        h = max(1, round(height * width / full_width))
        rows = np.arange(h) * height // h
        cols = np.arange(width) * full_width // width
        image = image[rows[:, None], cols]
    h, w = image.shape[:2]
    if fmt == "rgb":
        return Frame(image[:, :, ::-1].tobytes(), w, h, fmt)
    data = jpeg(image, quality)
    if data is None:
        raise MediaUnavailable("JPEG encoding timed out")
    return Frame(data, w, h, fmt)


class LocalMedia:
    """The robot's camera and audio, opened like a Python app opens them."""

    def __init__(
        self,
        camera_specs: Optional["CameraSpecs"],
        camera_resolution: Optional["CameraResolution"],
        on_speech_offsets: Callable[[SpeechOffsets], None],
        logger: Optional[logging.Logger] = None,
    ) -> None:
        """Prepare (nothing is opened until used).

        Args:
            camera_specs: the camera the daemon serves, None if it has none.
            camera_resolution: the resolution its IPC endpoint serves.
            on_speech_offsets: where head-wobble offsets go (the backend).
            logger: optional logger.

        """
        from reachy_mini.media.audio_base import AudioBase

        self._camera_specs = camera_specs
        self._camera_resolution = camera_resolution
        self._on_speech_offsets = on_speech_offsets
        self.logger = logger or logging.getLogger("reachy_mini.app_media")
        self._lock = threading.Lock()  # audio
        self._camera_lock = threading.Lock()
        self._camera: Optional["GStreamerCamera"] = None
        self._audio: Optional["GStreamerAudio"] = None
        self._mic_cb: Optional[Callable[[bytes], None]] = None
        self._pump: Optional[threading.Thread] = None
        self._playing = False
        # When what is queued on the speaker will have played (monotonic).
        self._speaker_until = 0.0
        self._closed = threading.Event()
        # The SDK's local audio: 16 kHz stereo float32 both ways.
        self.mic_rate = self.speaker_rate = AudioBase.SAMPLE_RATE
        self.mic_channels = self.speaker_channels = AudioBase.CHANNELS

    # -- camera ------------------------------------------------------------

    def frame(self, width: Optional[int], fmt: str, quality: int) -> Frame:
        """Return the latest frame, scaled and encoded."""
        # Held while reading, so close() never closes the camera under a read
        # (it sets _closed first, which ends the read loop within ~20 ms).
        with self._camera_lock:
            camera = self._open_camera()
            bgr = None
            # The first frames after opening take a moment to arrive.
            for _ in range(int(FRAME_TIMEOUT_S / 0.02)):
                bgr = camera.read()
                if bgr is not None or self._closed.is_set():
                    break
            if bgr is None:
                raise MediaUnavailable("no camera frame (is the camera streaming?)")
            # Under the lock: the encoder is the camera's, closed with it.
            return encode_frame(bgr, width, fmt, quality, camera.encode_jpeg)

    def _open_camera(self) -> "GStreamerCamera":
        # Caller holds the camera lock.
        if self._closed.is_set():
            raise MediaUnavailable("the app is stopping")
        if self._camera is None:
            if self._camera_specs is None:
                raise MediaUnavailable("this robot has no camera")
            from reachy_mini.media.camera_gstreamer import GStreamerCamera

            camera = GStreamerCamera(camera_specs=self._camera_specs)
            if self._camera_resolution is not None:
                camera.set_resolution(self._camera_resolution)
            camera.open()
            self._camera = camera
        return self._camera

    # -- audio -------------------------------------------------------------

    def _open_audio(self) -> "GStreamerAudio":
        # Caller holds the lock.
        if self._audio is None:
            from reachy_mini.media.audio_gstreamer import GStreamerAudio

            self._audio = GStreamerAudio()
            # One pipeline records and plays (the echo canceller needs both
            # on one clock): once running, it runs until the module leaves,
            # and the pump drains the mic whether or not someone listens.
            self._audio.start_recording()
            self._pump = threading.Thread(
                target=self._pump_mic, name="app-media-mic", daemon=True
            )
            self._pump.start()
        return self._audio

    def _pump_mic(self) -> None:
        while not self._closed.is_set():
            audio = self._audio
            if audio is None:
                return
            samples = audio.get_audio_sample()  # waits up to 20 ms
            if samples is None:
                # Returns at once when the pipeline isn't running: don't spin.
                self._closed.wait(0.01)
                continue
            cb = self._mic_cb
            if cb is not None:
                cb(samples.tobytes())

    def start_mic(self, on_chunk: Callable[[bytes], None]) -> None:
        """Stream the mic to ``on_chunk``."""
        with self._lock:
            self._open_audio()
            self._mic_cb = on_chunk

    def stop_mic(self) -> None:
        """Stop streaming the mic."""
        self._mic_cb = None

    def play(self, pcm: bytes) -> None:
        """Queue samples on the speaker."""
        samples = np.frombuffer(pcm, dtype=np.float32)
        if samples.size % self.speaker_channels:
            raise ValueError(
                f"speaker audio is {self.speaker_channels}-channel interleaved float32"
            )
        frames = samples.reshape(-1, self.speaker_channels)
        with self._lock:
            now = time.monotonic()
            until = max(self._speaker_until, now) + len(frames) / self.speaker_rate
            if until - now > SPEAKER_MAX_QUEUED_S:
                raise ValueError(
                    f"more than {SPEAKER_MAX_QUEUED_S:.0f} s queued on the speaker: "
                    "send audio as it plays"
                )
            audio = self._open_audio()
            if not self._playing:
                audio.start_playing()
                self._playing = True
            audio.push_audio_sample(frames)
            self._speaker_until = until

    def clear_speaker(self) -> None:
        """Drop what is queued on the speaker."""
        with self._lock:
            if self._audio is not None and self._playing:
                self._audio.clear_player()
            self._speaker_until = 0.0

    def set_wobbling(self, enabled: bool) -> None:
        """Move the head with the speaker audio, like ``enable_wobbling``."""
        with self._lock:
            audio = self._open_audio()
            if enabled:
                audio.enable_wobbling(self._on_speech_offsets)
            else:
                audio.disable_wobbling()
                self._on_speech_offsets((0.0, 0.0, 0.0, 0.0, 0.0, 0.0))

    def close(self) -> None:
        """Release the camera and the audio pipeline."""
        self._closed.set()
        self._mic_cb = None
        with self._camera_lock:
            camera, self._camera = self._camera, None
        with self._lock:
            audio, self._audio = self._audio, None
        if self._pump is not None:
            self._pump.join(timeout=1.0)
        if camera is not None:
            camera.close()
        if audio is not None:
            audio.disable_wobbling()
            audio.stop_playing()
            audio.close()
            self._on_speech_offsets((0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
