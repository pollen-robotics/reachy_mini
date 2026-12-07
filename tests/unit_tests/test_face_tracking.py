"""Tests for face-tracking selection, target publication, and thread lifecycle."""

import threading
import time
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest

from reachy_mini.media.camera_constants import ReachyMiniLiteCamSpecs
from reachy_mini.vision import face_tracking
from reachy_mini.vision.face_tracking import (
    FaceTracker,
    Tracker,
    TrackingTarget,
    _DetectionWorker,
)

if TYPE_CHECKING:
    from reachy_mini.media.camera_constants import CameraSpecs


def _face(
    bbox: tuple[float, float, float, float],
    right_eye: tuple[float, float],
    left_eye: tuple[float, float],
    nose: tuple[float, float],
) -> SimpleNamespace:
    return SimpleNamespace(bbox=bbox, right_eye=right_eye, left_eye=left_eye, nose=nose)


def _make_worker() -> tuple[_DetectionWorker, FaceTracker]:
    tracker = FaceTracker()
    worker = _DetectionWorker(
        ReachyMiniLiteCamSpecs(),
        tracker,
        threading.Event(),
        threading.Event(),
    )
    return worker, tracker


def _read_target(tracker: FaceTracker) -> TrackingTarget:
    target = tracker.latest()
    assert target is not None
    return target


# Principal point at (50, 50): a nose there looks straight along the camera axis.
_K = np.array([[100.0, 0.0, 50.0], [0.0, 100.0, 50.0], [0.0, 0.0, 1.0]])
_D = np.zeros(5)
_CENTERED_FACE = _face(
    (45.0, 45.0, 10.0, 10.0), (48.0, 48.0), (52.0, 48.0), (50.0, 50.0)
)


def test_worker_publishes_the_absolute_look_at_orientation() -> None:
    """A centered face with an identity head pose yields the identity target.

    The camera axis coincides with the head's forward axis for an identity
    pose, so looking at a face on that axis means keeping the identity
    orientation. The gaze trim is the daemon's business, not the detector's.
    """
    worker, tracker = _make_worker()
    tracker.publish_head_pose(np.eye(3))

    worker._process_detections([_CENTERED_FACE], 101, 101, _K, _D)

    target = _read_target(tracker)
    assert target.seq == 1
    assert target.detected is True
    np.testing.assert_allclose(target.rotation, np.eye(3), atol=1e-6)
    assert target.x == pytest.approx(0.0, abs=1e-9)
    assert target.y == pytest.approx(0.0, abs=1e-9)


def test_worker_target_is_absolute_in_the_world_frame() -> None:
    """The same centered face seen from a yawed head yields that yawed orientation."""
    worker, tracker = _make_worker()
    yawed = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    tracker.publish_head_pose(yawed)

    worker._process_detections([_CENTERED_FACE], 101, 101, _K, _D)

    np.testing.assert_allclose(_read_target(tracker).rotation, yawed, atol=1e-6)


def test_worker_without_head_pose_reports_a_miss() -> None:
    """Before the daemon publishes its head pose, a face cannot become a target."""
    worker, tracker = _make_worker()

    worker._process_detections([_CENTERED_FACE], 101, 101, _K, _D)

    target = _read_target(tracker)
    assert target.seq == 1  # the publication still happened
    assert target.detected is False  # but as a miss


def test_worker_publishes_miss_and_increments_seq_without_faces() -> None:
    """Every processed frame publishes, so the daemon can distinguish fresh misses."""
    worker, tracker = _make_worker()
    tracker.publish_head_pose(np.eye(3))

    worker._process_detections([_CENTERED_FACE], 101, 101, _K, _D)
    worker._process_detections([], 101, 101, _K, _D)

    target = _read_target(tracker)
    assert target.seq == 2
    assert target.detected is False
    assert target.x is None


def test_tracker_acquires_largest_above_min_size() -> None:
    """A fresh track picks the largest face once it clears the size gate."""
    tracker = Tracker(min_area_frac=0.0)
    big = _face((0.0, 0.0, 100.0, 100.0), (10.0, 10.0), (90.0, 10.0), (50.0, 40.0))
    small = _face((0.0, 0.0, 10.0, 10.0), (1.0, 1.0), (9.0, 1.0), (5.0, 4.0))
    assert tracker.select([big, small], 200, 200) is big


def test_tracker_rejects_specks_on_acquisition() -> None:
    """A too-small detection is ignored so the head won't lock onto distant noise."""
    tracker = Tracker(min_area_frac=0.5)
    speck = _face((0.0, 0.0, 10.0, 10.0), (1.0, 1.0), (9.0, 1.0), (5.0, 4.0))
    assert tracker.select([speck], 200, 200) is None


def test_tracker_sticks_to_track_and_rejects_far_jump() -> None:
    """Once tracking, the nearest face wins and a stray far detection is dropped."""
    tracker = Tracker(min_area_frac=0.0, max_jump=0.3)
    here = _face((90.0, 90.0, 20.0, 20.0), (95.0, 95.0), (105.0, 95.0), (100.0, 100.0))
    far = _face((0.0, 0.0, 20.0, 20.0), (5.0, 5.0), (15.0, 5.0), (10.0, 10.0))
    assert tracker.select([here], 200, 200) is here
    assert tracker.select([here, far], 200, 200) is here
    assert tracker.select([far], 200, 200) is None


def test_tracker_drops_track_after_misses_then_reacquires() -> None:
    """A sustained run of misses drops the track so a new face can be acquired."""
    tracker = Tracker(min_area_frac=0.0, max_jump=0.1, max_misses=1)
    here = _face((90.0, 90.0, 20.0, 20.0), (95.0, 95.0), (105.0, 95.0), (100.0, 100.0))
    far = _face((0.0, 0.0, 20.0, 20.0), (5.0, 5.0), (15.0, 5.0), (10.0, 10.0))
    assert tracker.select([here], 200, 200) is here
    assert tracker.select([far], 200, 200) is None  # miss 1, track held
    assert tracker.select([far], 200, 200) is None  # miss 2, track dropped
    assert tracker.select([far], 200, 200) is far  # re-acquired


def _run_worker_pipeline(
    monkeypatch: pytest.MonkeyPatch,
    fake_find: "object | None" = None,
) -> dict[str, object]:
    """Build the worker pipeline with a fake detector; return created elements."""
    pipeline_ready = threading.Event()
    created: dict[str, object] = {}
    element_factory = face_tracking.Gst.ElementFactory
    original_make = element_factory.make

    def fake_make(factory_name: str, name: str | None = None) -> object:
        if factory_name == "v4l2convert" and fake_find is not None:
            raise RuntimeError("No such element: v4l2convert")
        element = original_make(factory_name, name)
        created.setdefault(factory_name, element)
        return element

    class FakeFaceDetector:
        """Signal that the worker pipeline was built successfully."""

        def __init__(self) -> None:
            pipeline_ready.set()

    if fake_find is not None:
        monkeypatch.setattr(element_factory, "find", staticmethod(fake_find))
    monkeypatch.setattr(element_factory, "make", staticmethod(fake_make))
    monkeypatch.setattr(face_tracking, "FaceDetector", FakeFaceDetector)

    worker, _ = _make_worker()
    stop = threading.Event()
    worker._stop = stop
    thread = threading.Thread(target=worker.run, daemon=True)
    thread.start()
    try:
        assert pipeline_ready.wait(5.0)
    finally:
        stop.set()
        thread.join(5.0)
    assert not thread.is_alive()
    return created


def test_worker_falls_back_when_v4l2convert_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missing Linux converter falls back to the portable software chain."""
    element_factory = face_tracking.Gst.ElementFactory
    original_find = element_factory.find

    def fake_find(factory_name: str) -> object | None:
        if factory_name == "v4l2convert":
            return None
        return original_find(factory_name)

    created = _run_worker_pipeline(monkeypatch, fake_find=fake_find)
    assert "v4l2convert" not in created
    assert "videoscale" in created
    assert "videoconvert" in created


def test_rate_gate_caps_a_fast_feed_and_passes_a_slow_one() -> None:
    """The gate settles a 30 Hz feed at the cap and passes a slower feed through."""
    gate = face_tracking._RateGate(10.0)
    accepted = [t for t in np.arange(0.0, 2.0, 1 / 30) if gate.ready(float(t))]
    rate = (len(accepted) - 1) / (accepted[-1] - accepted[0])
    assert rate == pytest.approx(10.0, rel=0.05)

    gate = face_tracking._RateGate(10.0)
    slow = [t for t in np.arange(0.0, 2.0, 1 / 5) if gate.ready(float(t))]
    assert len(slow) == 10  # every 5 Hz frame passes


def test_rate_gate_tolerates_jitter_at_the_cap_rate() -> None:
    """Feed jitter at exactly the cap rate must not drop every other frame."""
    gate = face_tracking._RateGate(10.0)
    rng = np.random.default_rng(0)
    times = np.cumsum(0.1 + rng.uniform(-0.005, 0.005, 100))
    accepted = [t for t in times if gate.ready(float(t))]
    assert len(accepted) >= 97


def _sleepy_worker(
    camera_specs: "CameraSpecs",
    tracker: FaceTracker,
    active: threading.Event,
    stop: threading.Event,
) -> None:
    """Stub detector worker: hold until asked to stop."""
    stop.wait(30.0)


def _target(seq: int = 1) -> TrackingTarget:
    return TrackingTarget(
        seq=seq,
        detected=True,
        rotation=np.arange(1.0, 10.0).reshape(3, 3),
        x=0.25,
        y=-0.5,
        face_roll=0.05,
    )


def _emit_one_worker(
    camera_specs: "CameraSpecs",
    tracker: FaceTracker,
    active: threading.Event,
    stop: threading.Event,
) -> None:
    """Stub detector worker: publish one target, then hold."""
    tracker._target = _target()
    stop.wait(30.0)


def test_start_is_idempotent_and_stop_reaps_the_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """start() on a live tracker is a no-op and stop() reliably joins the thread."""
    monkeypatch.setattr(face_tracking, "_worker_entry", _sleepy_worker)
    specs = cast("CameraSpecs", None)
    tracker = FaceTracker()
    tracker.start(specs)
    first = tracker._thread
    assert first is not None and first.is_alive()
    tracker.start(specs)
    assert tracker._thread is first  # no second detector

    tracker.stop()
    assert tracker._thread is None
    assert not first.is_alive()

    tracker.start(specs)  # a stopped tracker can be restarted
    assert tracker._thread is not None and tracker._thread.is_alive()
    tracker.stop()


def test_latest_returns_target_from_detector_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A target published by the worker thread reaches latest() intact."""
    monkeypatch.setattr(face_tracking, "_worker_entry", _emit_one_worker)
    tracker = FaceTracker()
    tracker.start(cast("CameraSpecs", None))
    try:
        deadline = time.monotonic() + 15.0
        target: TrackingTarget | None = None
        while target is None and time.monotonic() < deadline:
            target = tracker.latest()
            time.sleep(0.05)
        assert target is not None
        assert target.detected is True
        np.testing.assert_array_equal(
            target.rotation, np.arange(1.0, 10.0).reshape(3, 3)
        )
        assert (target.x, target.y, target.face_roll) == (0.25, -0.5, 0.05)
    finally:
        tracker.stop()


def test_publish_head_pose_hands_the_worker_a_copy() -> None:
    """The worker sees the published rotation, unaffected by later caller edits."""
    worker, tracker = _make_worker()
    rotation = np.arange(1.0, 10.0).reshape(3, 3)
    tracker.publish_head_pose(rotation)
    rotation[:] = 0.0

    pose = worker._current_head_pose()
    assert pose is not None
    np.testing.assert_array_equal(pose[:3, :3], np.arange(1.0, 10.0).reshape(3, 3))


def test_start_hides_stale_target_from_a_previous_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """start() drops a previous run's target so it is not replayed."""
    monkeypatch.setattr(face_tracking, "_worker_entry", _sleepy_worker)
    tracker = FaceTracker()
    tracker._target = _target(seq=7)
    assert tracker.latest() is not None

    tracker.start(cast("CameraSpecs", None))
    try:
        assert tracker.latest() is None
    finally:
        tracker.stop()


def test_resume_hides_target_published_before_or_during_pause() -> None:
    """A pause then resume must not replay the pre-pause target.

    The clear happens on resume: a detection still running when the pause
    arrives publishes after it, and must be dropped too.
    """
    tracker = FaceTracker()
    tracker.set_active(True)
    tracker._target = _target(seq=3)
    tracker.set_active(False)
    tracker._target = _target(seq=4)  # in-flight detection lands after the pause
    tracker.set_active(True)
    assert tracker.latest() is None


def test_stuck_stop_never_double_spawns(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stop() that times out keeps the thread handle so restarts stay single."""
    release = threading.Event()
    runs: list[threading.Thread] = []

    def fake_worker(
        camera_specs: "CameraSpecs",
        tracker: FaceTracker,
        active: threading.Event,
        stop: threading.Event,
    ) -> None:
        runs.append(threading.current_thread())
        release.wait(10.0)

    monkeypatch.setattr(face_tracking, "_worker_entry", fake_worker)
    # The stub never stops, so stop() always waits out the whole timeout.
    monkeypatch.setattr(FaceTracker, "STOP_JOIN_TIMEOUT_S", 0.1)
    specs = cast("CameraSpecs", None)
    tracker = FaceTracker()
    tracker.start(specs)
    tracker.start(specs)
    assert len(runs) == 1  # start on a running tracker is a no-op

    tracker.stop()  # the stub ignores the stop event, so the join times out
    tracker.start(specs)
    assert len(runs) == 1  # the live thread is kept; no second detector

    release.set()
    runs[0].join(timeout=5.0)
    assert not runs[0].is_alive()
    tracker.start(specs)
    assert len(runs) == 2  # once the thread has exited, restart works
    tracker.stop()
