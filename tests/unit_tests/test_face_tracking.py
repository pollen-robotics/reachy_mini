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
    FaceObservation,
    FaceTracker,
    Tracker,
    TrackingTarget,
    _DetectionWorker,
    _PoseHistory,
)

if TYPE_CHECKING:
    from reachy_mini.media.camera_constants import CameraSpecs


def _face(
    bbox: tuple[float, float, float, float],
    right_eye: tuple[float, float],
    left_eye: tuple[float, float],
    nose: tuple[float, float],
    score: float = 0.9,
) -> SimpleNamespace:
    return SimpleNamespace(
        bbox=bbox, right_eye=right_eye, left_eye=left_eye, nose=nose, score=score
    )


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


def _seen(face: SimpleNamespace, yaw_deg: float) -> FaceObservation:
    """Return a face observed ``yaw_deg`` to the left in the room."""
    yaw = np.radians(yaw_deg)
    direction = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    return FaceObservation(cast("face_tracking.Face", face), direction)


_BIG = _face((0.0, 0.0, 100.0, 100.0), (10.0, 10.0), (90.0, 10.0), (50.0, 40.0))
_SMALL = _face((0.0, 0.0, 10.0, 10.0), (1.0, 1.0), (9.0, 1.0), (5.0, 4.0))


def test_tracker_acquires_largest_above_min_size() -> None:
    """A fresh track picks the largest face once it clears the size gate."""
    tracker = Tracker(min_area_frac=0.0)
    big, small = _seen(_BIG, 0.0), _seen(_SMALL, 30.0)
    assert tracker.select([big, small], 200, 200) is big


def test_tracker_rejects_specks_on_acquisition() -> None:
    """A too-small detection is ignored so the head won't lock onto distant noise."""
    tracker = Tracker(min_area_frac=0.5)
    assert tracker.select([_seen(_SMALL, 0.0)], 200, 200) is None


def test_tracker_sticks_to_track_and_rejects_far_jump() -> None:
    """Once tracking, the nearest direction wins and a far one is dropped."""
    tracker = Tracker(min_area_frac=0.0, max_jump_deg=20.0)
    here, far = _seen(_SMALL, 0.0), _seen(_BIG, 40.0)
    assert tracker.select([here], 200, 200) is here
    assert tracker.select([here, far], 200, 200) is here
    assert tracker.select([far], 200, 200) is None


def test_tracker_drops_track_after_misses_then_reacquires() -> None:
    """A sustained run of misses drops the track so a new face can be acquired."""
    tracker = Tracker(min_area_frac=0.0, max_jump_deg=10.0, max_misses=1)
    here, far = _seen(_SMALL, 0.0), _seen(_BIG, 40.0)
    assert tracker.select([here], 200, 200) is here
    assert tracker.select([far], 200, 200) is None  # miss 1, track held
    assert tracker.select([far], 200, 200) is None  # miss 2, track dropped
    assert tracker.select([far], 200, 200) is far  # re-acquired


def _yaw_pose(yaw_deg: float) -> np.ndarray:
    yaw = np.radians(yaw_deg)
    pose = np.eye(4)
    pose[:2, :2] = [[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]
    return pose


def _face_at_pixel(u: float, size: float = 10.0) -> SimpleNamespace:
    half = size / 2
    return _face(
        (u - half, 50.0 - half, size, size), (u - 2.0, 48.0), (u + 2.0, 48.0), (u, 50.0)
    )


def _pixel_for(yaw_deg: float) -> float:
    """Pixel column of a face ``yaw_deg`` left of a straight head, with ``_K``."""
    return 50.0 - 100.0 * float(np.tan(np.radians(yaw_deg)))


def test_same_person_is_kept_when_the_head_turns() -> None:
    """A still person seen after a 30 degree head turn is the same face.

    In the picture the face jumps across the frame; in the room it has not
    moved. Matching by picture position used to drop it (issue #1624).
    """
    worker, tracker = _make_worker()
    worker._process_detections(
        [_face_at_pixel(_pixel_for(30.0))], 101, 101, _K, _D, np.eye(4)
    )
    assert _read_target(tracker).detected
    # Head turned 30 degrees left: the same person is now at the centre.
    worker._process_detections(
        [_face_at_pixel(50.0)], 101, 101, _K, _D, _yaw_pose(30.0)
    )
    target = _read_target(tracker)
    assert target.detected
    ray = np.array([np.cos(np.radians(30.0)), np.sin(np.radians(30.0)), 0.0])
    np.testing.assert_allclose(target.rotation[:, 0], ray, atol=1e-6)


def test_another_person_far_away_in_the_room_is_not_taken() -> None:
    """With the head still, a face 40 degrees away is not the followed person."""
    worker, tracker = _make_worker()
    worker._process_detections([_face_at_pixel(50.0)], 101, 101, _K, _D, np.eye(4))
    worker._process_detections(
        [_face_at_pixel(_pixel_for(40.0))], 101, 101, _K, _D, np.eye(4)
    )
    assert not _read_target(tracker).detected


def test_while_tracking_the_same_person_wins_over_a_larger_face() -> None:
    """Two people in view: when the head turns, keep the same one.

    In the picture both faces move; matching by picture position could take
    the larger face, here a second person nearer to the robot.
    """
    worker, tracker = _make_worker()
    me, other = 0.0, 35.0
    worker._process_detections(
        [_face_at_pixel(_pixel_for(me)), _face_at_pixel(_pixel_for(other), size=4.0)],
        101,
        101,
        _K,
        _D,
        np.eye(4),
    )
    # The head turns 25 degrees towards the other person, who is now nearer
    # the centre and appears larger (closer to the robot).
    head = _yaw_pose(25.0)
    worker._process_detections(
        [
            _face_at_pixel(_pixel_for(me - 25.0)),
            _face_at_pixel(_pixel_for(other - 25.0), size=20.0),
        ],
        101,
        101,
        _K,
        _D,
        head,
    )
    target = _read_target(tracker)
    assert target.detected
    assert np.degrees(
        np.arctan2(target.rotation[1, 0], target.rotation[0, 0])
    ) == pytest.approx(me, abs=1e-6)


def test_tracker_needs_a_confident_face_to_acquire_but_keeps_a_weaker_one() -> None:
    """A low score is not acquired; once followed, a dip in score keeps the track."""
    tracker = Tracker(min_area_frac=0.0, acquire_score=0.75)
    weak = _seen(SimpleNamespace(**{**vars(_BIG), "score": 0.65}), 0.0)
    strong = _seen(_BIG, 0.0)
    assert tracker.select([weak], 200, 200) is None
    assert tracker.select([strong], 200, 200) is strong
    assert tracker.select([weak], 200, 200) is weak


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
    *_extra: object,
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
    *_extra: object,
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
        *_extra: object,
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


# --- Head pose at the frame's capture time -----------------------------------


def _yaw(deg: float) -> np.ndarray:
    a = np.radians(deg)
    return np.array(
        [[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]]
    )


def _yaw_of(rotation: np.ndarray) -> float:
    return float(np.degrees(np.arctan2(rotation[1, 0], rotation[0, 0])))


def _timed_worker(
    timestamps: dict[int, float],
) -> tuple[_DetectionWorker, FaceTracker, _PoseHistory]:
    tracker = FaceTracker()
    history = _PoseHistory()
    worker = _DetectionWorker(
        ReachyMiniLiteCamSpecs(),
        tracker,
        threading.Event(),
        threading.Event(),
        history,
        lambda offset: timestamps.pop(offset, None),
    )
    return worker, tracker, history


def test_pose_history_interpolates_between_control_ticks() -> None:
    """Between two ticks the orientation is blended and stays a rotation."""
    history = _PoseHistory()
    history.append(10.00, _yaw(0.0))
    history.append(10.02, _yaw(10.0))

    rotation = history.at(10.01)

    assert rotation is not None
    assert _yaw_of(rotation) == pytest.approx(5.0, abs=0.01)
    np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-9)
    assert np.linalg.det(rotation) == pytest.approx(1.0)


def test_pose_history_edges_and_gaps() -> None:
    """Just past either end uses the nearest tick; further out there is no pose."""
    history = _PoseHistory(edge_s=0.05)
    assert history.at(10.0) is None  # empty

    history.append(10.00, _yaw(0.0))
    history.append(10.02, _yaw(10.0))

    early = history.at(9.97)
    late = history.at(10.06)
    assert early is not None and _yaw_of(early) == pytest.approx(0.0)
    assert late is not None and _yaw_of(late) == pytest.approx(10.0)
    assert history.at(9.90) is None
    assert history.at(10.10) is None


def test_pose_history_keeps_only_its_horizon() -> None:
    """Old ticks are dropped, so memory stays bounded at 50 Hz."""
    history = _PoseHistory(horizon_s=1.0)
    for i in range(500):  # 10 s at 50 Hz
        history.append(100.0 + 0.02 * i, _yaw(0.0))

    assert len(history._entries) <= 52
    assert history.at(100.0) is None
    assert history.at(109.5) is not None


def test_pose_history_never_blends_across_a_gap() -> None:
    """After a tracking pause, a pose 30 s old is not blended with a new one."""
    history = _PoseHistory(edge_s=0.05, max_gap_s=0.1)
    history.append(10.00, _yaw(0.0))
    history.append(40.00, _yaw(30.0))
    history.append(40.02, _yaw(30.0))

    near_new = history.at(39.97)
    assert near_new is not None and _yaw_of(near_new) == pytest.approx(30.0)
    near_old = history.at(10.03)
    assert near_old is not None and _yaw_of(near_old) == pytest.approx(0.0)
    assert history.at(25.0) is None


def test_worker_projects_from_the_capture_time_head_pose() -> None:
    """A frame captured before a head swing is projected from the pre-swing pose.

    The face is straight ahead of the head when the frame is captured (head at
    yaw 0, face centered). By the time the frame arrives the head has swung to
    yaw 20. Projecting from the pose at arrival puts the target at yaw 20,
    past the face; this is the overshoot. The capture-time pose gives yaw 0.
    """
    now = time.monotonic()
    captured = now - 0.12
    worker, tracker, history = _timed_worker({7: captured})
    history.append(captured - 0.01, _yaw(0.0))
    history.append(captured + 0.01, _yaw(0.0))
    history.append(now - 0.01, _yaw(20.0))
    arrival = np.eye(4)
    arrival[:3, :3] = _yaw(20.0)

    frame_time = worker._frame_capture_time(SimpleNamespace(offset=7))
    assert frame_time == pytest.approx(captured - face_tracking._CAPTURE_TIME_LAG_S)
    use, head_pose = worker._frame_head_pose(frame_time, arrival)
    assert use and head_pose is not None
    worker._process_detections([_CENTERED_FACE], 101, 101, _K, _D, head_pose)

    target = _read_target(tracker).rotation
    assert _yaw_of(target) == pytest.approx(0.0, abs=1e-6)

    # Paired with the pose at arrival instead, the same frame lands at yaw 20.
    worker._process_detections([_CENTERED_FACE], 101, 101, _K, _D, arrival)
    target = _read_target(tracker).rotation
    assert _yaw_of(target) == pytest.approx(20.0, abs=1e-6)


def test_frame_capture_time_rejects_unusable_stamps() -> None:
    """No offset, no recorded time, or a time in the future: no capture time."""
    now = time.monotonic()
    worker, _, _ = _timed_worker({1: now + 5.0, 2: now - 0.1})

    none_offset = int(face_tracking.Gst.BUFFER_OFFSET_NONE)
    assert worker._frame_capture_time(SimpleNamespace(offset=none_offset)) is None
    assert worker._frame_capture_time(SimpleNamespace(offset=1)) is None
    assert worker._frame_capture_time(SimpleNamespace(offset=3)) is None
    assert worker._frame_capture_time(SimpleNamespace(offset=2)) == pytest.approx(
        now - 0.1 - face_tracking._CAPTURE_TIME_LAG_S
    )


def test_capture_time_is_moved_back_by_the_measured_camera_lag() -> None:
    """The picture shows the scene about 12 ms before the camera's stamp."""
    now = time.monotonic()
    worker, _, _ = _timed_worker({4: now - 0.2})
    assert face_tracking._CAPTURE_TIME_LAG_S == pytest.approx(0.012)
    assert worker._frame_capture_time(SimpleNamespace(offset=4)) == pytest.approx(
        now - 0.212
    )


def test_untimed_frames_use_the_arrival_pose_until_capture_times_work(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Without capture times ever received, frames use the arrival pose.

    This is a platform whose IPC drops them: tracking keeps working as
    without capture times, with one warning.
    """
    worker, _, _ = _timed_worker({})
    arrival = np.eye(4)

    with caplog.at_level("WARNING", logger=face_tracking.__name__):
        for _ in range(2 * face_tracking._UNTIMED_FRAMES_WARNING):
            use, pose = worker._frame_head_pose(None, arrival)
            assert use and pose is arrival
    assert len([r for r in caplog.records if "no capture time" in r.message]) == 1


def test_untimed_frames_are_skipped_once_capture_times_worked(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Once capture times worked, a frame without a capture-time pose is skipped.

    Pairing it with a later pose is what overshoots. One warning is logged.
    """
    now = time.monotonic()
    worker, _, history = _timed_worker({})
    history.append(now - 0.02, np.eye(3))
    arrival = np.eye(4)

    use, pose = worker._frame_head_pose(now - 0.01, arrival)
    assert use and pose is not None and pose is not arrival

    assert worker._frame_head_pose(None, arrival) == (False, None)
    assert worker._frame_head_pose(now - 30.0, arrival) == (False, None)
    with caplog.at_level("WARNING", logger=face_tracking.__name__):
        for _ in range(2 * face_tracking._UNTIMED_FRAMES_WARNING):
            worker._frame_head_pose(None, arrival)
    assert len([r for r in caplog.records if "are skipped" in r.message]) == 1

    # A timed frame resets the streak.
    use, _ = worker._frame_head_pose(time.monotonic() - 0.005, arrival)
    assert use and worker._untimed_frames == 0


def test_worker_without_capture_times_uses_the_arrival_pose() -> None:
    """Without a timestamp lookup the detector keeps today's behaviour."""
    worker, _ = _make_worker()
    arrival = np.eye(4)

    assert worker._frame_head_pose(None, arrival) == (True, arrival)
    assert worker._frame_capture_time(SimpleNamespace(offset=3)) is None


def test_tracker_records_published_poses_and_forwards_the_lookup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Published poses feed the history, which start() clears and hands on.

    The pose is recorded at its measurement time when given. start() also
    forwards the timestamp lookup to the detector thread.
    """
    received: list[tuple[object, ...]] = []

    def fake_worker(*args: object) -> None:
        received.append(args)

    def lookup(offset: int) -> float | None:
        return None

    monkeypatch.setattr(face_tracking, "_worker_entry", fake_worker)
    tracker = FaceTracker(lookup)
    tracker.publish_head_pose(_yaw(5.0))
    recorded = tracker._pose_history.at(time.monotonic())
    assert recorded is not None and _yaw_of(recorded) == pytest.approx(5.0)
    tracker.publish_head_pose(_yaw(9.0), time.monotonic() + 0.001)
    assert tracker._pose_history._entries[-1][0] > time.monotonic() - 0.01

    tracker.start(cast("CameraSpecs", None))
    tracker.stop()

    assert len(received) == 1
    assert received[0][4] is tracker._pose_history
    assert received[0][5] is lookup
    assert tracker._pose_history.at(time.monotonic()) is None


def test_pose_history_ignores_repeated_or_older_samples() -> None:
    """A repeated reading or an older stamp leaves the history untouched."""
    history = _PoseHistory()
    history.append(10.00, _yaw(0.0))
    history.append(10.02, _yaw(10.0))
    history.append(10.02, _yaw(50.0))  # same reading time
    history.append(10.01, _yaw(50.0))  # older than the newest

    assert [t for t, _ in history._entries] == [10.00, 10.02]
    rotation = history.at(10.01)
    assert rotation is not None and _yaw_of(rotation) == pytest.approx(5.0, abs=0.01)
