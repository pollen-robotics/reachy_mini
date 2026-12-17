"""Tests for camera and video handling."""

import platform
import time
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import pytest

from reachy_mini.media.camera_base import CameraBase
from reachy_mini.media.camera_constants import (
    CameraResolution,
    CameraSpecs,
    ReachyMiniLiteCamSpecs,
)
from reachy_mini.media.media_manager import MediaBackend, MediaManager
from reachy_mini.utils.daemon import is_local_camera_available

if TYPE_CHECKING:
    from gi.repository import Gst

SIGNALING_HOST = "reachy-mini.local"

# Video-capable backends to test
VIDEO_BACKENDS = [
    pytest.param(MediaBackend.LOCAL),
    pytest.param(MediaBackend.WEBRTC, marks=pytest.mark.wireless),
]


@pytest.mark.video
def test_is_local_camera_available(ipc_video_source: CameraSpecs) -> None:
    """Test that is_local_camera_available() detects the IPC endpoint.

    The ipc_video_source fixture creates a videotestsrc → IPC sink pipeline
    (unixfdsink on Linux/macOS, win32ipcvideosink on Windows).
    While it's running, ``is_local_camera_available()`` must return True.
    """
    assert is_local_camera_available(), (
        "is_local_camera_available() returned False while the IPC fixture is running"
    )


@pytest.mark.video
def test_get_frame_exists(ipc_video_source: CameraSpecs) -> None:
    """Test that a frame can be retrieved from the LOCAL IPC camera."""
    media = MediaManager(
        backend=MediaBackend.LOCAL,
        camera_specs=ipc_video_source,
    )
    time.sleep(1)
    frame = media.get_frame()
    assert frame is not None, "No frame was retrieved from the camera."
    assert isinstance(frame, np.ndarray), "Frame is not a numpy array."
    assert frame.size > 0, "Frame is empty."
    assert (
        frame.shape[0] == media.camera.resolution[1]
        and frame.shape[1] == media.camera.resolution[0]
    ), f"Frame has incorrect dimensions: {frame.shape} != {media.camera.resolution}"

    media.close()


@pytest.mark.video
@pytest.mark.wireless
def test_get_frame_exists_webrtc() -> None:
    """Test that a frame can be retrieved from the WebRTC camera."""
    media = MediaManager(
        backend=MediaBackend.WEBRTC,
        signalling_host=SIGNALING_HOST,
    )
    time.sleep(2)
    frame = media.get_frame()
    if frame is None:
        print("Waiting extra time for WebRTC backend to get the first frame...")
        time.sleep(4)
        frame = media.get_frame()
    assert frame is not None, "No frame was retrieved from the camera."
    assert isinstance(frame, np.ndarray), "Frame is not a numpy array."
    assert frame.size > 0, "Frame is empty."
    assert (
        frame.shape[0] == media.camera.resolution[1]
        and frame.shape[1] == media.camera.resolution[0]
    ), f"Frame has incorrect dimensions: {frame.shape} != {media.camera.resolution}"

    media.close()


@pytest.mark.video
def test_get_frame_exists_all_resolutions(ipc_video_source: CameraSpecs) -> None:
    """Test that a frame can be retrieved at the default resolution.

    Note: changing resolution on the IPC reader does not change the
    daemon-side output resolution, so we only test that the default
    resolution works end-to-end.  Resolution validation logic is covered
    by ``test_change_resolution_errors``.
    """
    media = MediaManager(
        backend=MediaBackend.LOCAL,
        camera_specs=ipc_video_source,
    )
    time.sleep(1)
    frame = media.get_frame()
    resolution = ipc_video_source.default_resolution
    assert frame is not None, (
        f"No frame was retrieved from the camera at resolution {resolution}."
    )
    assert isinstance(frame, np.ndarray), (
        f"Frame is not a numpy array at resolution {resolution}."
    )
    assert frame.size > 0, f"Frame is empty at resolution {resolution}."
    assert (
        frame.shape[0] == resolution.value[1] and frame.shape[1] == resolution.value[0]
    ), f"Frame has incorrect dimensions at resolution {resolution}: {frame.shape}"

    media.close()


@pytest.mark.video
@pytest.mark.parametrize("backend", VIDEO_BACKENDS)
def test_change_resolution_errors(backend: MediaBackend) -> None:
    """Test that changing resolution raises errors for invalid specs/resolutions."""
    media = MediaManager(
        backend=backend,
        signalling_host=SIGNALING_HOST
        if backend == MediaBackend.WEBRTC
        else "localhost",
    )
    media.camera.camera_specs = None
    with pytest.raises(RuntimeError):
        media.camera.set_resolution(CameraResolution.R1280x720at30fps)

    # TODO: uncomment this when we actually support resolution change for Mujoco cameras. 
    # We currently only log a warning to avoid raising an error when the camera is initialized in `init_camera()`
    # media.camera.camera_specs = MujocoCameraSpecs()
    # with pytest.raises(RuntimeError):
    #     media.camera.set_resolution(CameraResolution.R1280x720at30fps)

    media.camera.camera_specs = ReachyMiniLiteCamSpecs()
    with pytest.raises(ValueError):
        media.camera.set_resolution(CameraResolution.R1280x720at30fps)

    media.close()


@pytest.mark.video
def test_read_jpeg_encodes_bgr_frame() -> None:
    """CameraBase.read_jpeg encodes a BGR frame into a JPEG that decodes back to it."""
    cv2 = pytest.importorskip("cv2")

    class _StubCamera(CameraBase):
        def open(self) -> None: ...

        def read(self) -> npt.NDArray[np.uint8]:
            frame = np.zeros((32, 32, 3), dtype=np.uint8)
            frame[:, :, 2] = 255  # BGR red
            return frame

        def close(self) -> None:
            self._release_jpeg_encoder()

        def _apply_resolution(self, resolution: CameraResolution) -> None: ...

    camera = _StubCamera()
    try:
        jpeg = camera.read_jpeg()
    finally:
        camera.close()

    assert jpeg is not None
    assert jpeg[:2] == b"\xff\xd8"

    # Browsers expect YCbCr JPEG components even though libjpeg can also decode
    # RGB-component JPEGs. The latter render with incorrect colors in browsers.
    sof0 = jpeg.find(b"\xff\xc0")
    assert sof0 >= 0, "expected a baseline JPEG frame header"
    component_count = jpeg[sof0 + 9]
    component_ids = tuple(
        jpeg[sof0 + 10 + 3 * index] for index in range(component_count)
    )
    assert component_ids == (1, 2, 3)

    decoded = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    blue, green, red = (int(c) for c in decoded[16, 16])
    assert red > 200 and green < 40 and blue < 40


def _start_ipc_feed() -> "Gst.Pipeline":
    """Serve a test pattern on the daemon's camera socket, as the media server does."""
    import os

    from gi.repository import Gst

    from reachy_mini.utils.daemon import CAMERA_SOCKET_PATH

    if os.path.exists(CAMERA_SOCKET_PATH):
        os.remove(CAMERA_SOCKET_PATH)
    pipeline = Gst.parse_launch(
        "videotestsrc is-live=true ! "
        "video/x-raw,format=BGR,width=640,height=360,framerate=30/1 ! "
        f"unixfdsink socket-path={CAMERA_SOCKET_PATH}"
    )
    pipeline.set_state(Gst.State.PLAYING)
    for _ in range(40):
        if is_local_camera_available():
            return pipeline
        time.sleep(0.1)
    pipeline.set_state(Gst.State.NULL)
    pytest.fail("IPC endpoint was not created in time")


@pytest.mark.video
@pytest.mark.skipif(
    platform.system() == "Windows", reason="restarts the Unix camera socket"
)
def test_face_tracker_reconnects_after_the_camera_feed_restarts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Detection resumes when the daemon stops then restarts its camera feed.

    This is what a ``/api/media/release`` then ``/api/media/acquire`` does.
    """
    import gi

    gi.require_version("Gst", "1.0")
    from gi.repository import Gst

    from reachy_mini.vision import face_tracking

    Gst.init([])
    if Gst.ElementFactory.find("unixfdsink") is None:
        pytest.skip("unixfdsink not available")

    frames = 0

    class CountingDetector:
        def detect(self, frame: npt.NDArray[np.uint8]) -> list[object]:
            nonlocal frames
            frames += 1
            return []

    def frames_within(seconds: float) -> int:
        start = frames
        deadline = time.monotonic() + seconds
        while frames == start and time.monotonic() < deadline:
            time.sleep(0.05)
        return frames - start

    monkeypatch.setattr(face_tracking, "FaceDetector", CountingDetector)
    feed = _start_ipc_feed()
    tracker = face_tracking.FaceTracker()
    tracker.start(ReachyMiniLiteCamSpecs())
    tracker.set_active(True)
    try:
        assert frames_within(5.0) > 0

        feed.set_state(Gst.State.NULL)
        time.sleep(0.5)
        feed = _start_ipc_feed()

        assert frames_within(5.0) > 0, "the tracker did not reconnect"
    finally:
        tracker.stop()
        feed.set_state(Gst.State.NULL)


@pytest.mark.video
@pytest.mark.skipif(
    platform.system() == "Windows", reason="stops the Unix camera socket"
)
def test_face_tracker_drops_the_last_face_when_the_feed_stops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stopped feed reports a miss instead of the last face seen."""
    from types import SimpleNamespace

    import gi

    gi.require_version("Gst", "1.0")
    from gi.repository import Gst

    from reachy_mini.vision import face_tracking

    Gst.init([])
    if Gst.ElementFactory.find("unixfdsink") is None:
        pytest.skip("unixfdsink not available")

    class CentredFaceDetector:
        def detect(self, frame: npt.NDArray[np.uint8]) -> list[object]:
            return [
                SimpleNamespace(
                    bbox=(140.0, 60.0, 40.0, 48.0),
                    right_eye=(152.0, 78.0),
                    left_eye=(168.0, 78.0),
                    nose=(160.0, 88.0),
                )
            ]

    def detected_within(seconds: float, expected: bool) -> bool:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            # The daemon shares its head pose on every control tick.
            tracker.publish_head_pose(np.eye(3))
            target = tracker.latest()
            if target is not None and target.detected is expected:
                return True
            time.sleep(0.05)
        return False

    monkeypatch.setattr(face_tracking, "FaceDetector", CentredFaceDetector)
    feed = _start_ipc_feed()
    tracker = face_tracking.FaceTracker()
    tracker.start(ReachyMiniLiteCamSpecs())
    tracker.set_active(True)
    try:
        assert detected_within(5.0, True)

        feed.set_state(Gst.State.NULL)

        assert detected_within(3.0, False), "the last face is still reported"
    finally:
        tracker.stop()
        feed.set_state(Gst.State.NULL)
