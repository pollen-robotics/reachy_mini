"""Unit tests for daemon-side head-tracking backend plumbing."""

import time
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R

from reachy_mini.daemon.backend.mockup_sim.backend import MockupSimBackend
from reachy_mini.daemon.commands import CommandServer
from reachy_mini.io.protocol import (
    GetTrackedFaceCmd,
    SetHeadTrackingCmd,
    command_adapter,
)
from reachy_mini.vision.face_tracking import TrackingTarget


class DummyKinematics:
    """Kinematics spy that records the pose sent to IK."""

    def __init__(self) -> None:
        """Initialize spy state."""
        self.pose: np.ndarray | None = None

    def ik(self, pose: np.ndarray, body_yaw: float = 0.0) -> np.ndarray:
        """Record the IK input pose."""
        self.pose = pose
        return np.zeros(7, dtype=np.float64)


class DummyTracker:
    """Spy standing in for the face tracker."""

    def __init__(self, target: TrackingTarget | None = None) -> None:
        """Initialize spy state, optionally with a canned target."""
        self.started = False
        self.stopped = False
        self.active_calls: list[bool] = []
        self.published_times: list[float | None] = []
        self.published_poses: list[np.ndarray] = []
        self.target = target
        self.sound = True
        self.recording = False

    def start(self, camera_specs: object) -> None:
        """Record that the tracker was started."""
        self.started = True

    def set_active(self, active: bool) -> None:
        """Record pause/resume toggles."""
        self.active_calls.append(active)

    def publish_head_pose(
        self, rotation: np.ndarray, timestamp: float | None = None
    ) -> None:
        """Record the head orientation shared with the detector."""
        self.published_poses.append(np.array(rotation))
        self.published_times.append(timestamp)

    def latest(self) -> TrackingTarget | None:
        """Report the canned target."""
        return self.target

    def stop(self) -> None:
        """Record that the tracker was stopped."""
        self.stopped = True


def _make_backend() -> MockupSimBackend:
    backend = MockupSimBackend(use_audio=False)
    backend.current_head_pose = np.eye(4, dtype=np.float64)
    return backend


def _detected_target(seq: int = 1, yaw: float = 0.0) -> TrackingTarget:
    return TrackingTarget(
        seq=seq,
        detected=True,
        rotation=R.from_euler("z", yaw).as_matrix(),
        x=0.25,
        y=-0.5,
        face_roll=0.1,
    )


def test_set_head_tracking_command_toggles_tracking() -> None:
    """The protocol command arms the gate and starts/stops the tracker."""
    backend = _make_backend()
    backend._media_server = SimpleNamespace(camera_specs=object())
    tracker = DummyTracker()
    backend._tracker = tracker

    responses: list[dict[str, object]] = []
    cmd = command_adapter.validate_python(
        {"type": "set_head_tracking", "enabled": True, "weight": 0.6}
    )
    CommandServer(backend).process_command(cmd, send_response=responses.append)

    assert isinstance(cmd, SetHeadTrackingCmd)
    assert backend._tracking_enabled is True
    assert backend._tracking_requested_weight == 0.6
    assert tracker.started is True
    assert tracker.active_calls[-1] is True
    assert responses[-1] == {
        "status": "ok",
        "command": "set_head_tracking",
        "enabled": True,
    }

    CommandServer(backend).process_command(
        SetHeadTrackingCmd(enabled=False), send_response=responses.append
    )

    assert backend._tracking_enabled is False
    assert tracker.stopped is True
    assert responses[-1] == {
        "status": "ok",
        "command": "set_head_tracking",
        "enabled": False,
    }


def test_set_head_tracking_command_switches_sound_off_and_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``sound`` reaches the running tracker, and the DoA poller starts from here."""
    backend = _make_backend()
    backend._media_server = SimpleNamespace(camera_specs=object())
    tracker = DummyTracker()
    backend._tracker = tracker
    warmed: list[bool] = []
    monkeypatch.setattr(backend, "latest_doa_reading", lambda: warmed.append(True))
    server = CommandServer(backend)

    server.process_command(
        SetHeadTrackingCmd(enabled=True, sound=False), send_response=lambda r: None
    )
    assert tracker.sound is False
    assert warmed == []

    server.process_command(
        SetHeadTrackingCmd(enabled=True), send_response=lambda r: None
    )
    assert tracker.sound is True
    assert warmed == [True]


def test_get_tracked_face_command_returns_latest_face() -> None:
    """The query command returns the latest normalized face telemetry."""
    backend = _make_backend()
    backend._tracking_enabled = True
    backend._tracker = DummyTracker(target=_detected_target())

    backend.step_head_tracking()

    responses: list[dict[str, object]] = []
    CommandServer(backend).process_command(
        GetTrackedFaceCmd(), send_response=responses.append
    )

    face_target = responses[0]["face_target"]
    assert isinstance(face_target, dict)
    assert face_target["detected"] is True
    assert face_target["x"] == 0.25
    assert face_target["y"] == -0.5
    assert face_target["roll"] == 0.1
    assert face_target["ts"] is not None


def test_step_head_tracking_publishes_head_pose_to_detector() -> None:
    """Each tracking step shares the current head orientation with the detector."""
    backend = _make_backend()
    backend._tracking_enabled = True
    tracker = DummyTracker()
    backend._tracker = tracker

    backend.step_head_tracking()

    assert len(tracker.published_poses) == 1
    np.testing.assert_array_equal(tracker.published_poses[0], np.eye(3))


def test_step_head_tracking_servos_toward_target_angles() -> None:
    """The aim converges toward the target with a proportional step per tick."""
    backend = _make_backend()
    backend._tracking_enabled = True
    backend._tracking_target_rpy = (0.0, 0.0, 0.05)

    backend.step_head_tracking()
    assert backend._tracking_aim_rpy is not None
    first_yaw = backend._tracking_aim_rpy[2]
    assert first_yaw == backend._tracking_p * 0.05  # unclamped proportional step

    backend.step_head_tracking()
    second_yaw = backend._tracking_aim_rpy[2]
    assert first_yaw < second_yaw < 0.05
    assert backend.ik_required is True
    assert backend._tracking_aim is not None
    aim_yaw = float(R.from_matrix(backend._tracking_aim[:3, :3]).as_euler("xyz")[2])
    assert aim_yaw == second_yaw


def test_step_head_tracking_trims_large_jumps() -> None:
    """A distant target moves the aim at most max_step per tick (velocity limit)."""
    backend = _make_backend()
    backend._tracking_enabled = True
    backend._tracking_target_rpy = (0.0, 0.0, 1.0)

    backend.step_head_tracking()

    assert backend._tracking_aim_rpy is not None
    assert backend._tracking_aim_rpy[2] == backend._tracking_max_step_rad


def test_tracking_blend_respects_zero_and_full_weight() -> None:
    """Tracking blend should be identity at 0 and full aim at 1."""
    backend = _make_backend()
    kinematics = DummyKinematics()
    backend.head_kinematics = kinematics
    app_pose = np.eye(4, dtype=np.float64)
    aim = np.eye(4, dtype=np.float64)
    aim[:3, :3] = np.array(
        [
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    backend._tracking_aim = aim

    backend._tracking_weight = 0.0
    backend.update_target_head_joints_from_ik(app_pose)
    assert kinematics.pose is not None
    np.testing.assert_allclose(kinematics.pose, app_pose)

    backend._tracking_weight = 1.0
    backend.update_target_head_joints_from_ik(app_pose)
    assert kinematics.pose is not None
    np.testing.assert_allclose(kinematics.pose, aim, atol=1e-12)


def test_full_weight_tracking_ignores_unrelated_app_head_updates() -> None:
    """App head targets should not dirty IK while full tracking owns the head."""
    backend = _make_backend()
    app_pose = np.eye(4, dtype=np.float64)
    app_pose[0, 3] = 0.05
    backend._tracking_aim = np.eye(4, dtype=np.float64)
    backend._tracking_weight = 1.0

    backend.ik_required = False
    backend.set_target_head_pose(app_pose)
    assert backend.target_head_pose is app_pose
    assert backend.ik_required is False

    backend.target_body_yaw = 0.0
    backend.set_target_body_yaw(0.0)
    assert backend.ik_required is False


def test_tracking_face_loss_holds_last_target() -> None:
    """A transient face loss holds the target so the head doesn't lurch to neutral."""
    backend = _make_backend()
    backend._tracking_enabled = True
    backend._tracking_target_rpy = (0.0, 0.0, 0.4)
    backend._last_face_seen = time.monotonic()
    backend._tracker = DummyTracker(
        target=TrackingTarget(
            seq=5,
            detected=False,
            rotation=np.eye(3),
            x=None,
            y=None,
            face_roll=None,
        )
    )

    backend.step_head_tracking()

    assert backend.get_tracked_face().detected is False
    assert backend._tracking_target_rpy == (0.0, 0.0, 0.4)


def test_tracking_sustained_loss_recenters_to_neutral() -> None:
    """After the lost timeout the aim target returns to the neutral angles."""
    backend = _make_backend()
    backend._tracking_enabled = True
    backend._tracking_weight = 1.0
    backend._tracking_target_rpy = (0.0, 0.0, 0.5)
    backend._tracking_aim_rpy = (0.0, 0.0, 0.5)
    backend._last_face_seen = time.monotonic() - (backend._tracking_lost_timeout + 1.0)

    backend.step_head_tracking()

    assert backend._tracking_target_rpy == (0.0, 0.0, 0.0)


def test_tracking_sustained_loss_hands_head_back_to_client() -> None:
    """A completed recenter releases the head while keeping detection enabled."""
    backend = _make_backend()
    tracker = DummyTracker()
    backend._tracker = tracker  # type: ignore[assignment]
    backend._tracking_enabled = True
    backend._tracking_weight = 1.0
    backend._tracking_target_rpy = (0.0, 0.0, 0.5)
    backend._tracking_aim_rpy = (0.0, 0.0, 0.5)
    backend._last_face_seen = time.monotonic() - (backend._tracking_lost_timeout + 1.0)

    for _ in range(200):
        backend.step_head_tracking()

    assert backend._tracking_enabled is True
    assert backend._tracking_weight == 0.0
    assert backend._tracking_aim is None
    assert backend._tracking_target_rpy is None
    assert backend._last_face_seen is None
    assert tracker.stopped is False

    backend.ik_required = False
    client_pose = np.eye(4, dtype=np.float64)
    client_pose[2, 3] = 0.005
    backend.set_target_head_pose(client_pose)
    assert backend.ik_required is True


def test_tracking_release_eases_back_to_client_pose() -> None:
    """Releasing the head after a loss must not snap to the client pose."""
    backend = _make_backend()
    kinematics = DummyKinematics()
    backend.head_kinematics = kinematics  # type: ignore[assignment]
    backend._tracker = DummyTracker()  # type: ignore[assignment]
    backend._tracking_enabled = True
    backend._tracking_weight = 1.0
    backend._tracking_target_rpy = (0.0, 0.0, 0.0)
    backend._tracking_aim_rpy = (0.0, 0.0, 0.0)
    backend._tracking_aim = np.eye(4, dtype=np.float64)
    backend._last_face_seen = time.monotonic() - (backend._tracking_lost_timeout + 1.0)
    client_pose = np.eye(4, dtype=np.float64)
    client_pose[:3, :3] = R.from_euler("z", 0.3).as_matrix()
    backend.target_head_pose = client_pose

    yaws = [0.0]  # the head starts on the neutral aim
    for _ in range(200):
        backend.step_head_tracking()
        backend.update_target_head_joints_from_ik()
        assert kinematics.pose is not None
        yaws.append(R.from_matrix(kinematics.pose[:3, :3]).as_euler("xyz")[2])

    assert backend._tracking_aim is None
    assert yaws[-1] == pytest.approx(0.3)
    assert np.abs(np.diff(yaws)).max() < 0.1


def test_enable_head_tracking_weight_zero_pauses_without_stopping() -> None:
    """Weight 0 pauses the tracker and frees the head without stopping it."""
    backend = _make_backend()
    backend._media_server = SimpleNamespace(camera_specs=object())
    tracker = DummyTracker()
    backend._tracker = tracker
    backend._tracking_aim = np.eye(4, dtype=np.float64)
    backend._tracking_weight = 1.0

    backend.enable_head_tracking(weight=0.0)

    assert tracker.active_calls[-1] is False
    assert backend._tracking_weight == 0.0
    assert tracker.stopped is False


def test_resuming_holds_the_head_until_the_face_is_found_again() -> None:
    """Resume after a pause keeps the head where it is, not on the client pose."""
    backend = _make_backend()
    backend._media_server = SimpleNamespace(camera_specs=object())
    backend._tracker = DummyTracker()
    backend.enable_head_tracking(weight=1.0)
    backend.enable_head_tracking(weight=0.0)
    turned = R.from_euler("z", -1.0).as_matrix()
    backend.current_head_pose = np.eye(4, dtype=np.float64)
    backend.current_head_pose[:3, :3] = turned
    backend.target_head_pose = np.eye(4, dtype=np.float64)  # the client: centered

    backend.enable_head_tracking(weight=1.0)
    backend.step_head_tracking()

    assert backend._tracking_weight == 1.0
    assert backend._tracking_aim is not None
    np.testing.assert_allclose(backend._tracking_aim[:3, :3], turned, atol=1e-9)


def test_tracking_aims_straight_at_a_centered_face() -> None:
    """A detector target looking straight ahead keeps that aim: no pitch trim."""
    backend = _make_backend()
    backend._tracking_enabled = True
    backend._tracker = DummyTracker(target=_detected_target(yaw=0.2))

    backend.step_head_tracking()

    assert backend._tracking_target_rpy is not None
    roll, pitch, yaw = backend._tracking_target_rpy
    assert abs(roll) < 1e-9
    assert abs(pitch) < 1e-9
    assert abs(yaw - 0.2) < 1e-9


def test_voice_target_is_a_level_look_and_no_face() -> None:
    """A voice target aims without the face trim and reports no face."""
    backend = _make_backend()
    backend._tracking_enabled = True
    backend._tracker = DummyTracker(
        target=TrackingTarget(
            seq=1,
            detected=False,
            rotation=R.from_euler("z", 0.8).as_matrix(),
            x=None,
            y=None,
            face_roll=None,
            heard=True,
        )
    )

    backend.step_head_tracking()

    assert backend._tracking_target_rpy == pytest.approx((0.0, 0.0, 0.8))
    assert backend._tracking_weight == 1.0
    assert backend.get_tracked_face().detected is False


def test_enable_head_tracking_hands_frame_capture_times_to_the_tracker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The tracker is built with the capture-time and DoA lookups."""
    import reachy_mini.daemon.backend.abstract as abstract

    built: list[object] = []

    class SpyTracker(DummyTracker):
        def __init__(
            self, frame_timestamp_lookup: object = None, doa_lookup: object = None
        ) -> None:
            super().__init__()
            built.extend([frame_timestamp_lookup, doa_lookup])

    def lookup(offset: int) -> float | None:
        return None

    monkeypatch.setattr(abstract, "FaceTracker", SpyTracker)
    backend = _make_backend()
    backend._media_server = SimpleNamespace(
        camera_specs=object(), pop_camera_frame_timestamp=lookup
    )

    assert backend.enable_head_tracking(weight=1.0) is True
    assert built == [lookup, backend.latest_doa_reading]
    backend.disable_head_tracking()


def test_step_head_tracking_publishes_when_the_pose_was_measured() -> None:
    """The published pose carries the time its joints were read, if known."""
    backend = _make_backend()
    backend._tracking_enabled = True
    tracker = DummyTracker()
    backend._tracker = tracker

    backend.step_head_tracking()
    backend._present_head_pose_time = 123.25
    backend.step_head_tracking()

    assert tracker.published_times == [None, 123.25]


def test_paused_tracking_keeps_publishing_the_head_pose() -> None:
    """While paused (weight 0) the pose is still shared, but nothing is servoed.

    Frames captured during a pause reach the detector just after resuming; they
    need the head orientation of that moment, or they are dropped and the head
    first heads for the old target, then corrects (two separate movements).
    """
    backend = _make_backend()
    backend._tracking_enabled = True
    backend._tracking_requested_weight = 0.0
    tracker = DummyTracker(target=_detected_target(yaw=0.3))
    backend._tracker = tracker

    backend.step_head_tracking()

    assert len(tracker.published_poses) == 1
    assert backend._tracking_target_rpy is None
