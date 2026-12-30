"""Base class for robot backends, simulated or real.

This module defines the `Backend` class, which serves as a base for implementing
different types of robot backends, whether they are simulated (like Mujoco) or real
(connected via serial port). The class provides methods for managing joint positions,
torque control, and other backend-specific functionalities.
It is designed to be extended by subclasses that implement the specific behavior for
each type of backend.
"""

import asyncio
import contextlib
import contextvars
import logging
import math
import threading
import time
import typing
from abc import abstractmethod
from pathlib import Path
from typing import Annotated, Any, Callable, Dict, Iterator, Optional

import numpy as np
from numpy.typing import NDArray

from reachy_mini.io.protocol import (
    MOVE_BUSY_ERROR,
    DoaSnapshot,
    FaceTarget,
    ImuDataMsg,
    MockupSimBackendStatus,
    MotorControlMode,
    MoveBusyError,
    MujocoBackendStatus,
    PoseFrame,
    RecordedDataMsg,
    RobotBackendStatus,
    StateSnapshot,
)
from reachy_mini.io.publisher import Publisher
from reachy_mini.utils.rotation import Rotation as R

if typing.TYPE_CHECKING:
    from reachy_mini.kinematics import AnyKinematics
# MediaManager no longer used here — play_sound delegated to GstMediaServer
from reachy_mini.daemon.backend.body_follow import BodyFollow
from reachy_mini.media.audio_doa import AudioDoA
from reachy_mini.motion.goto import GotoMove
from reachy_mini.motion.move import Move
from reachy_mini.utils import create_head_pose
from reachy_mini.utils.constants import URDF_ROOT_PATH
from reachy_mini.utils.interpolation import (
    InterpolationTechnique,
    compose_world_offset,
    distance_between_poses,
    linear_pose_interpolation,
    time_trajectory,
)
from reachy_mini.vision.face_tracking import FaceTracker

# Set while a play_move runs, so a nested play_move (the initial goto) can tell
# itself apart from a sibling task re-entering the RLock on the same loop.
_IN_MOVE: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "reachy_mini_in_move", default=False
)

# Same wording as the Rust daemon.
NO_SUCH_SOUND = "no such sound: not uploaded, not a file, not an asset"


class _PlaybackCancelToken:
    """Per-run cancellation handle for ``Backend.play_move``.

    Created by ``_async_play_uploaded_move`` and stored on the backend
    under ``_active_move_token`` while the run is live. ``cancel_move``
    only flips the token whose ``upload_id`` matches the incoming
    command, so two back-to-back plays can't cross-cancel each other.
    """

    __slots__ = ("upload_id", "cancelled")

    def __init__(self, upload_id: str) -> None:
        self.upload_id = upload_id
        self.cancelled = False


class Backend:
    """Base class for robot backends, simulated or real."""

    def __init__(
        self,
        log_level: str = "INFO",
        check_collision: bool = False,
        kinematics_engine: str = "AnalyticalKinematics",
        use_audio: bool = True,
        wireless_version: bool = False,
    ) -> None:
        """Initialize the backend."""
        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(log_level)

        self.use_audio = use_audio

        self.doa = AudioDoA() if use_audio else None
        # Cache for the latest DoA reading, refreshed by a demand-driven
        # poller thread (see `_doa_poll_loop` for the rationale and the
        # locking rules).
        self._doa_lock = threading.Lock()
        # Serializes every daemon-side ReSpeaker USB conversation (DoA reads
        # and audio-config commands): `ReSpeaker.read()` is a multi-step
        # conversation on a non-thread-safe pyusb device, so two of them must
        # never interleave.
        self._doa_usb_lock = threading.Lock()
        self._last_doa: tuple[float, bool] | None = None
        # Monotonic time of the last cache consumer; keeps the poller alive.
        self._doa_demand_ts: float = 0.0
        self._doa_stop = threading.Event()
        self._doa_thread: threading.Thread | None = None

        self.should_stop = threading.Event()
        self.ready = threading.Event()

        self.check_collision = (
            check_collision  # Flag to enable/disable collision checking
        )
        self.kinematics_engine = kinematics_engine

        self.logger.info(f"Using {self.kinematics_engine} kinematics engine")

        if self.check_collision:
            assert self.kinematics_engine == "Placo", (
                "Collision checking is only available with Placo Kinematics"
            )

        self.gravity_compensation_mode = False  # Flag for gravity compensation mode

        if self.gravity_compensation_mode:
            assert self.kinematics_engine == "Placo", (
                "Gravity compensation is only available with Placo kinematics"
            )

        if self.kinematics_engine == "Placo":
            from reachy_mini.kinematics import PlacoKinematics

            self.head_kinematics: AnyKinematics = PlacoKinematics(
                URDF_ROOT_PATH, check_collision=self.check_collision
            )
        elif self.kinematics_engine == "AnalyticalKinematics":
            from reachy_mini.kinematics import AnalyticalKinematics

            self.head_kinematics = AnalyticalKinematics()
        else:
            raise ValueError(
                f"Unknown kinematics engine: {self.kinematics_engine}. Use 'Placo' or 'AnalyticalKinematics'."
            )

        self.current_head_pose: Annotated[NDArray[np.float64], (4, 4)] | None = (
            None  # 4x4 pose matrix
        )
        self.target_head_pose: Annotated[NDArray[np.float64], (4, 4)] | None = (
            None  # 4x4 pose matrix
        )
        self.target_body_yaw: float | None = (
            None  # Last body yaw used in IK computations
        )

        self.target_head_joint_positions: (
            Annotated[NDArray[np.float64], (7,)] | None
        ) = None  # [yaw, 0, 1, 2, 3, 4, 5]
        self.current_head_joint_positions: (
            Annotated[NDArray[np.float64], (7,)] | None
        ) = None  # [yaw, 0, 1, 2, 3, 4, 5]
        self.target_antenna_joint_positions: (
            Annotated[NDArray[np.float64], (2,)] | None
        ) = None  # [0, 1]
        self.current_antenna_joint_positions: (
            Annotated[NDArray[np.float64], (2,)] | None
        ) = None  # [0, 1]

        self.joint_positions_publisher: Publisher | None = None
        self.pose_publisher: Publisher | None = None
        self.recording_publisher: Publisher | None = None
        self.imu_publisher: Publisher | None = None
        self.error: str | None = None  # To store any error that occurs during execution
        self.is_recording = False  # Flag to indicate if recording is active
        self.recorded_data: list[dict[str, Any]] = []  # List to store recorded data

        self.target_head_joint_current: Annotated[NDArray[np.float64], (7,)] | None = (
            None  # Placeholder for head joint torque
        )
        self.ik_required = False  # Flag to indicate if IK computation is required

        self.is_shutting_down = False

        # Recording lock to guard buffer swaps and appends
        self._rec_lock = threading.Lock()

        # Monotonic time of the last IK error logged by the control loop.
        self._last_ik_error_log = float("-inf")

        # Reference to the media server for play_sound delegation.
        # Set via CommandServer.setup_media_server().
        self._media_server: Optional[Any] = None

        # Guard to ensure only one play_move/goto is executed at a time (goto itself uses play_move, so we need an RLock)
        self._play_move_lock = threading.RLock()
        self._active_move_depth = (
            0  # Tracks nested acquisitions within the owning thread
        )
        # Global "stop now" flag flipped by ``StopMoveCmd`` and polled by
        # every ``play_move`` loop (nested gotos included), regardless of
        # who started the move. Cleared when a new top-level move starts,
        # so a stale stop can't kill the next run.
        self._stop_move_requested = False

        # Per-run cancellation handle for the active play_uploaded_move.
        # Set by ``_async_play_uploaded_move`` before each play, cleared
        # in its finally. ``CancelMoveCmd`` only flips this token if its
        # upload_id matches — see _PlaybackCancelToken.
        # Mutated under ``_play_move_lock`` to close the race where a
        # cancel arrives between the play task being scheduled and the
        # token being installed.
        self._active_move_token: Optional[_PlaybackCancelToken] = None

        # Head wobbler speech offsets (x_m, y_m, z_m, roll_rad, pitch_rad, yaw_rad)
        self._speech_offsets: tuple[float, float, float, float, float, float] = (
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        )
        self._tracking_enabled = False
        self._tracking_requested_weight = 1.0
        self._tracking_weight = 0.0
        # Aim servo: each control tick moves the aim angles by
        # clip(p * error, +/-max_step) toward the latest absolute target angles
        # published by the detector thread. p is main's former easing constant;
        # max_step is a per-tick velocity limit (~90 deg/s at 50 Hz).
        self._tracking_p = 0.15
        self._tracking_max_step_rad = float(np.radians(1.8))
        self._tracking_lost_timeout = 2.0
        # Optional: the body turns to catch up with the head while tracking
        # (see body_follow.py). Off by default; the offset is added to the
        # body yaw the client or a move asks for.
        self._body_follow = BodyFollow()
        self._body_follow_enabled = False
        self._body_follow_offset = 0.0
        self._body_follow_client_yaw: float | None = None
        self._body_follow_quiet_since = 0.0
        self._tracking_last_step: float | None = None
        self._tracking_aim: Annotated[NDArray[np.float64], (4, 4)] | None = None
        self._tracking_aim_rpy: tuple[float, float, float] | None = None
        self._tracking_target_rpy: tuple[float, float, float] | None = None
        self._tracking_seq = 0
        # time.monotonic() at which the joints behind current_head_pose were
        # read, when the backend knows it (None: treat the pose as read now).
        self._present_head_pose_time: float | None = None
        self._last_face_seen: float | None = None
        self._tracker: FaceTracker | None = None
        self._tracking_lock = threading.Lock()
        self._face_target = FaceTarget()

        # Monotonic sequence number stamped on every pushed pose frame so the
        # client can drop out-of-order/stale frames that arrive on the
        # unordered `pose` data channel (see `build_state_json`). Bumped only
        # from the media server's GLib thread (single writer), so a plain int
        # is safe.
        self._pose_seq = 0

        # Synchronous callback fired once every time wake_up() completes. Wired
        # in by `Daemon` to auto-start a configured startup app after the robot
        # wakes (however the wake was triggered: on-start, button, or REST).
        self._on_wake_up_callback: Optional[Callable[[], None]] = None

    # Life cycle methods
    def wrapped_run(self) -> None:
        """Run the backend in a try-except block to store errors."""
        try:
            self.run()
        except Exception as e:
            self.error = str(e)
            self.close()
            raise e

    def run(self) -> None:
        """Run the backend.

        This method is a placeholder and should be overridden by subclasses.
        """
        raise NotImplementedError("The method run should be overridden by subclasses.")

    def close(self) -> None:
        """Close the backend and release resources.

        Subclasses should override this method to add their own cleanup logic,
        and call super().close() at the end.

        Note: This base implementation handles common cleanup.
        Subclasses must still implement their own cleanup for backend-specific resources.
        """
        self.logger.debug("Backend.close() - cleaning up resources")
        # Stop the DoA poller and release the ReSpeaker USB handle.
        self._doa_stop.set()
        if self._doa_thread is not None:
            self._doa_thread.join(timeout=self.DOA_CLOSE_JOIN_TIMEOUT_S)
            self._doa_thread = None
        # `join(timeout=...)` can return with a wedged USB read still in
        # flight, so only the lock proves the poller isn't mid-`ctrl_transfer`
        # when the device is disposed.
        with self._doa_usb_lock:
            if self.doa is not None:
                try:
                    self.doa.close()
                except Exception:  # noqa: BLE001 - best-effort teardown
                    self.logger.debug("DoA close failed", exc_info=True)
                self.doa = None
        self._media_server = None

    @property
    def is_move_running(self) -> bool:
        """Return True if a move is currently executing."""
        return self._active_move_depth > 0

    def _try_start_move(self) -> bool:
        """Attempt to acquire the move guard, returning False if another move already owns it."""
        if not self._play_move_lock.acquire(blocking=False):
            return False
        if self._active_move_depth > 0 and not _IN_MOVE.get():
            # Same thread, but a sibling task rather than a nested call.
            self._play_move_lock.release()
            return False
        if self._active_move_depth == 0:
            self._fold_body_follow_offset()
        self._active_move_depth += 1
        return True

    def _fold_body_follow_offset(self) -> None:
        """Hand the body to a starting move exactly where it is.

        The follow offset is folded into the client's body target, so the
        commanded body does not move, and body following stays off until the
        move ends.
        """
        offset = self._body_follow_offset
        self._body_follow.reset()
        self._body_follow_offset = 0.0
        if offset != 0.0:
            base = self.target_body_yaw if self.target_body_yaw is not None else 0.0
            self.target_body_yaw = float(base) + offset
            self.ik_required = True

    def _end_move(self) -> None:
        """Release the move guard; paired with every successful _try_start_move()."""
        if self._active_move_depth > 0:
            self._active_move_depth -= 1
        self._play_move_lock.release()

    def _enter_move(self) -> contextvars.Token[bool]:
        """Take the move guard (nesting if already inside a move), or raise MoveBusyError."""
        if not self._try_start_move():
            self.logger.warning("Rejecting move request: another move is running.")
            raise MoveBusyError(MOVE_BUSY_ERROR)
        if self._active_move_depth == 1:
            # New top-level move: clear any stop request left over from a
            # previous run so a stale stop_move can't kill this one. Nested
            # moves keep the flag so one stop interrupts the whole stack.
            self._stop_move_requested = False
        return _IN_MOVE.set(True)

    def _exit_move(self, in_move: contextvars.Token[bool]) -> None:
        """Release the guard taken by _enter_move()."""
        _IN_MOVE.reset(in_move)
        self._end_move()

    @contextlib.contextmanager
    def _move_guard(self) -> Iterator[None]:
        """Hold the move guard over a multi-goto sequence.

        Without it a client move can slip in between the gotos and the next
        one fails, aborting the sequence halfway.
        """
        in_move = self._enter_move()
        try:
            yield
        finally:
            self._exit_move(in_move)

    async def stop_running_move(self, timeout: float = 1.0) -> None:
        """Stop a move left running by another session, waiting up to ``timeout``."""
        # A move can outlive the session that started it (an uploaded dance
        # keeps playing after a Wi-Fi drop, a stopped app's goto). Our own
        # enclosing move is not one.
        if not self.is_move_running or _IN_MOVE.get():
            return
        self._stop_move_requested = True
        token = self._active_move_token
        if token is not None:
            token.cancelled = True
        deadline = time.monotonic() + timeout
        while self.is_move_running and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
        if self.is_move_running:
            self.logger.warning(
                f"Move still running {timeout:g} s after a stop request"
            )

    def get_status(
        self,
    ) -> "RobotBackendStatus | MujocoBackendStatus | MockupSimBackendStatus":
        """Return backend statistics.

        This method is a placeholder and should be overridden by subclasses.
        """
        raise NotImplementedError(
            "The method get_status should be overridden by subclasses."
        )

    # Present/Target joint positions
    def set_joint_positions_publisher(self, publisher: Publisher) -> None:
        """Set the publisher for joint positions.

        Args:
            publisher: A publisher object that will be used to publish joint positions.

        """
        self.joint_positions_publisher = publisher

    def set_pose_publisher(self, publisher: Publisher) -> None:
        """Set the publisher for head pose.

        Args:
            publisher: A publisher object that will be used to publish head pose.

        """
        self.pose_publisher = publisher

    def set_imu_publisher(self, publisher: Publisher) -> None:
        """Set the publisher for IMU data.

        Args:
            publisher: A publisher object that will be used to publish IMU data.

        """
        self.imu_publisher = publisher

    def get_imu_data(self) -> ImuDataMsg | None:
        """Latest IMU reading; None on backends without an IMU."""
        return None

    def _log_ik_error(self, e: ValueError) -> None:
        """Log an IK error from the control loop, at most once every 0.5 s."""
        now = time.monotonic()
        if now - self._last_ik_error_log >= 0.5:
            self._last_ik_error_log = now
            self.logger.warning(f"IK error: {e}")

    def update_target_head_joints_from_ik(
        self,
        pose: Annotated[NDArray[np.float64], (4, 4)] | None = None,
        body_yaw: float | None = None,
    ) -> None:
        """Update the target head joint positions from inverse kinematics.

        Args:
            pose (np.ndarray): 4x4 pose matrix representing the head pose.
            body_yaw (float): The yaw angle of the body, used to adjust the head pose.

        """
        if pose is None:
            pose = (
                self.target_head_pose
                if self.target_head_pose is not None
                else np.eye(4)
            )

        if body_yaw is None:
            body_yaw = self.target_body_yaw if self.target_body_yaw is not None else 0.0
        body_yaw = float(body_yaw) + self._body_follow_offset

        aim = self._tracking_aim
        if aim is not None and self._tracking_weight > 0.0:
            weight = min(max(self._tracking_weight, 0.0), 1.0)
            pose = linear_pose_interpolation(pose, aim, weight)

        # Compose speech wobbler offsets (if any) before IK
        if any(o != 0.0 for o in self._speech_offsets):
            x_m, y_m, z_m, roll_r, pitch_r, yaw_r = self._speech_offsets
            offset_pose = create_head_pose(
                x=x_m,
                y=y_m,
                z=z_m,
                roll=roll_r,
                pitch=pitch_r,
                yaw=yaw_r,
                degrees=False,
            )
            pose = compose_world_offset(pose, offset_pose)

        # Compute the inverse kinematics to get the head joint positions
        joints = self.head_kinematics.ik(pose, body_yaw=body_yaw)
        if joints is None or np.any(np.isnan(joints)):
            raise ValueError("WARNING: Collision detected or head pose not achievable!")

        self.target_head_joint_positions = joints

    def set_target_head_pose(
        self,
        pose: Annotated[NDArray[np.float64], (4, 4)],
    ) -> None:
        """Set the target head pose for the robot.

        Args:
            pose (np.ndarray): 4x4 pose matrix representing the head pose.

        """
        self.target_head_pose = pose
        if self._tracking_aim is not None and self._tracking_weight >= 1.0:
            return
        self.ik_required = True

    def set_target_body_yaw(self, body_yaw: float) -> None:
        """Set the target body yaw for the robot.

        Only used when doing a set_target() with a standalone body_yaw (no head pose).

        Args:
            body_yaw (float): The yaw angle of the body

        """
        if (
            self.target_body_yaw is not None
            and abs(self.target_body_yaw - body_yaw) <= 1e-9
        ):
            return
        self.target_body_yaw = body_yaw
        self.ik_required = True

    def set_target_head_joint_positions(
        self, positions: Annotated[NDArray[np.float64], (7,)] | None
    ) -> None:
        """Set the head joint positions.

        Args:
            positions (List[float]): A list of joint positions for the head.

        """
        self.target_head_joint_positions = positions
        self.ik_required = False

    def set_target(
        self,
        head: Annotated[NDArray[np.float64], (4, 4)] | None = None,  # 4x4 pose matrix
        antennas: Annotated[NDArray[np.float64], (2,)]
        | None = None,  # [right_angle, left_angle] (in rads)
        body_yaw: float | None = None,  # Body yaw angle in radians
    ) -> None:
        """Set the target head pose and/or antenna positions and/or body_yaw."""
        if head is not None:
            self.set_target_head_pose(head)

        if body_yaw is not None:
            self.set_target_body_yaw(body_yaw)

        if antennas is not None:
            self.set_target_antenna_joint_positions(antennas)

    def set_target_antenna_joint_positions(
        self,
        positions: Annotated[NDArray[np.float64], (2,)],
    ) -> None:
        """Set the antenna joint positions.

        Args:
            positions (List[float]): A list of joint positions for the antenna.

        """
        self.target_antenna_joint_positions = positions

    def set_speech_offsets(
        self,
        offsets: tuple[float, float, float, float, float, float],
    ) -> None:
        """Set head wobbler speech offsets, composed with target pose before IK.

        Args:
            offsets: ``(x_m, y_m, z_m, roll_rad, pitch_rad, yaw_rad)`` in
                world frame.  Zero tuple disables the offset.

        """
        self._speech_offsets = offsets
        self.ik_required = True

    def enable_head_tracking(
        self, weight: float = 1.0, follow_with_body: bool | None = None
    ) -> bool:
        """Enable head tracking; ``weight`` 0 pauses the worker without stopping it.

        ``follow_with_body`` turns the body to catch up with the head (see
        ``body_follow.py``); None keeps the current choice (off by default).
        """
        with self._tracking_lock:
            if follow_with_body is not None:
                self._body_follow_enabled = bool(follow_with_body)
            self._tracking_requested_weight = min(max(float(weight), 0.0), 1.0)
            if self._media_server is None:
                self.logger.warning("Cannot enable head tracking: no camera available")
                return False
            if self._tracking_requested_weight > 0.0:
                if self._tracker is None:
                    self._tracker = FaceTracker(
                        self._media_server.pop_camera_frame_timestamp
                    )
                self._tracker.start(self._media_server.camera_specs)
                self._tracker.set_active(True)
            else:
                if self._tracker is not None:
                    self._tracker.set_active(False)
                self.clear_tracking_aim()
            self._tracking_enabled = True
        return True

    def disable_head_tracking(self) -> None:
        """Disable daemon-side visual head tracking, stopping the detector thread."""
        with self._tracking_lock:
            self._tracking_enabled = False
            tracker = self._tracker
            self._tracker = None
            self.clear_tracking_aim()
        if tracker is not None:
            tracker.stop()

    def clear_tracking_aim(self) -> None:
        """Clear the tracking aim, latched target, and latest detected face."""
        self._tracking_aim = None
        self._tracking_aim_rpy = None
        self._tracking_target_rpy = None
        self._tracking_seq = 0
        self._tracking_weight = 0.0
        self._last_face_seen = None
        self._face_target = FaceTarget()
        self.ik_required = True

    @staticmethod
    def _pose_rpy(
        pose: Annotated[NDArray[np.float64], (4, 4)],
    ) -> tuple[float, float, float]:
        """Extract (roll, pitch, yaw), extrinsic x-y-z radians, from a pose."""
        roll, pitch, yaw = R.from_matrix(pose[:3, :3]).as_euler("xyz")
        return (float(roll), float(pitch), float(yaw))

    def step_head_tracking(self) -> None:
        """Servo the aim one bounded step toward the latest target angles.

        The detector thread publishes the absolute head orientation that looks
        at the face. Each tick converts the latest one to angles, adds the gaze
        trim and moves the aim by ``clip(p * error, +/-max_step)``: the same
        small cost whatever the detection rate. Re-applying a stale absolute
        target converges and stops, so no timestamps are needed. A brief
        detection gap holds the last target; a sustained loss returns the aim
        to neutral, then fades the weight out and hands the head back to the
        client.
        """
        with self._tracking_lock:
            if not self._tracking_enabled:
                return
            if self._tracker is not None:
                # Share the current head orientation so the detector can turn
                # a face pixel into an absolute orientation. Also while paused
                # (weight 0): the first frames after resuming were captured
                # during the pause and need the orientation at that time.
                self._tracker.publish_head_pose(
                    self.get_current_head_pose()[:3, :3],
                    self._present_head_pose_time,
                )
            if self._tracking_requested_weight <= 0.0:
                return
            now = time.monotonic()
            if self._tracker is not None:
                target = self._tracker.latest()
                if target is not None and target.seq != self._tracking_seq:
                    self._tracking_seq = target.seq
                    if target.detected:
                        roll, pitch, yaw = R.from_matrix(target.rotation).as_euler(
                            "xyz"
                        )
                        self._tracking_target_rpy = (
                            float(roll),
                            float(pitch),
                            float(yaw),
                        )
                        self._tracking_weight = self._tracking_requested_weight
                        self._last_face_seen = now
                        self._face_target = FaceTarget(
                            detected=True,
                            x=target.x,
                            y=target.y,
                            roll=target.face_roll,
                            ts=now,
                        )
                    else:
                        # Hold the last target on a transient loss so the head
                        # doesn't lurch to neutral.
                        self._face_target = FaceTarget(detected=False, ts=now)
            face_lost = (
                self._last_face_seen is not None
                and now - self._last_face_seen >= self._tracking_lost_timeout
            )
            if face_lost:
                self._tracking_target_rpy = (0.0, 0.0, 0.0)
            if self._tracking_target_rpy is None:
                return
            if self._tracking_aim_rpy is None:
                self._tracking_aim_rpy = self._pose_rpy(self.get_current_head_pose())
            max_step = self._tracking_max_step_rad
            last_step, self._tracking_last_step = self._tracking_last_step, now
            if face_lost and self._body_follow_enabled:
                # The body follows the head to much larger angles: return to
                # the front slowly, whatever the control rate.
                dt = 0.0 if last_step is None else min(max(now - last_step, 0.0), 0.1)
                max_step = min(
                    max_step,
                    math.radians(self._body_follow.settings.loss_return_deg_s) * dt,
                )
            roll, pitch, yaw = (
                current
                + min(
                    max(
                        self._tracking_p * math.remainder(target - current, math.tau),
                        -max_step,
                    ),
                    max_step,
                )
                for current, target in zip(
                    self._tracking_aim_rpy, self._tracking_target_rpy
                )
            )
            self._tracking_aim_rpy = (roll, pitch, yaw)
            self._tracking_aim = create_head_pose(
                roll=roll, pitch=pitch, yaw=yaw, degrees=False
            )
            self.ik_required = True
            if face_lost and all(abs(angle) < 1e-3 for angle in self._tracking_aim_rpy):
                # Fade the weight out so the head eases back to the client pose.
                self._tracking_weight *= 1.0 - self._tracking_p
                if self._tracking_weight < 1e-3:
                    self.clear_tracking_aim()

    def get_tracked_face(self) -> FaceTarget:
        """Return the latest face target observed by daemon-side tracking."""
        return self._face_target

    def step_body_follow(self) -> None:
        """Turn the body to catch up with the tracking aim (one control tick).

        Runs after ``step_head_tracking``, only while face tracking is on and
        active. It never adds to a body command: when a daemon move runs or
        the client's body target changes, following stops (a client's new
        target applies exactly as sent) and resumes calmly once body commands
        have stopped for the discomfort delay. While tracking is paused the
        body holds; when tracking or the option stops, it eases back to the
        client's yaw; with motors off it is released at once.
        """
        now = time.monotonic()
        with self._tracking_lock:
            enabled = self._body_follow_enabled and self._tracking_enabled
            aim = self._tracking_aim_rpy
            paused = self._tracking_requested_weight <= 0.0
        try:
            motors_on = self.get_motor_control_mode() == MotorControlMode.Enabled
        except Exception:  # unknown counts as off: nothing is turned
            motors_on = False

        client = (
            float(self.target_body_yaw) if self.target_body_yaw is not None else 0.0
        )
        previous, self._body_follow_client_yaw = self._body_follow_client_yaw, client
        changed = previous is not None and abs(client - previous) > math.radians(0.5)
        if changed and not self.is_move_running:
            # A client body command: it applies as sent, nothing added.
            self._body_follow.reset()
        if changed or self.is_move_running:
            self._body_follow_quiet_since = now
        quiet = (
            now - self._body_follow_quiet_since
            >= self._body_follow.settings.discomfort_delay_s
        )

        if not motors_on:
            offset = self._body_follow.step(now, None, False, False)
        elif not enabled:
            offset = self._body_follow.step(now, None, False, True)
        elif paused or not quiet or self.is_move_running:
            offset = self._body_follow.hold(now)
        else:
            head_yaw = None if aim is None else aim[2]
            offset = self._body_follow.step(now, head_yaw, True, True)
        if offset != self._body_follow_offset or offset != 0.0:
            self.ik_required = True
        self._body_follow_offset = offset

    def set_target_head_joint_current(
        self,
        current: Annotated[NDArray[np.float64], (7,)],
    ) -> None:
        """Set the head joint current.

        Args:
            current (Annotated[NDArray[np.float64], (7,)]): A list of current values for the head motors.

        """
        self.target_head_joint_current = current
        self.ik_required = False

    async def play_move(
        self,
        move: Move,
        play_frequency: float = 100.0,
        initial_goto_duration: float = 0.0,
        audio_lead_s: float = 0.0,
        cancel_token: Optional[_PlaybackCancelToken] = None,
    ) -> None:
        """Asynchronously play a Move.

        Args:
            move (Move): The Move object to be played.
            play_frequency (float): The frequency at which to evaluate the move (in Hz).
            initial_goto_duration (float): Duration for an initial goto to the move's starting position. If 0.0, no initial goto is performed.
            audio_lead_s (float): How many seconds the audio (if any) starts BEFORE the motion. Positive values compensate for the constant GStreamer playbin latency on the robot so the audio reaches the speaker at the same moment the actuator starts moving. Negative values delay audio relative to motion. No-op when the move has no sound_path. Default 0.
            cancel_token (_PlaybackCancelToken, optional): If provided, the inner loop polls ``cancel_token.cancelled`` every tick and exits when flipped. Used by ``_async_play_uploaded_move`` to wire ``cancel_move`` to a specific upload_id; direct callers (goto_target, etc.) pass None. Independently of the token, every loop also polls the global ``_stop_move_requested`` flag flipped by ``StopMoveCmd``, so any move is interruptible by ``stop_move``.

        Raises:
            MoveBusyError: If another move is already running.

        """
        in_move = self._enter_move()
        try:
            if initial_goto_duration > 0.0:
                start_head_pose, start_antennas_positions, start_body_yaw = (
                    move.evaluate(0.0)
                )
                await self.goto_target(
                    head=start_head_pose,
                    antennas=start_antennas_positions,
                    duration=initial_goto_duration,
                    body_yaw=start_body_yaw,
                )
            sleep_period = 1.0 / play_frequency

            # Sound handoff.  audio_lead_s shifts the audio start
            # relative to the motion loop:
            #   > 0: audio starts first, motion follows after the wait
            #   < 0: motion starts first, audio follows
            #   = 0: kick off audio just before entering the loop (legacy behaviour)
            if move.sound_path is not None and audio_lead_s > 0:
                self.play_sound(str(move.sound_path))
                await asyncio.sleep(audio_lead_s)
            elif move.sound_path is not None and audio_lead_s == 0:
                self.play_sound(str(move.sound_path))

            # Moves are timed with the monotonic clock: the robot has no
            # real-time clock, so its wall clock jumps when it syncs, often
            # during the first move after boot.
            t0 = time.monotonic()
            # Negative audio_lead_s: schedule sound to fire mid-loop,
            # |audio_lead_s| seconds after t0. We hold a reference to
            # the background task so the finally block can cancel it
            # if the motion loop exits before the sleep elapses (short
            # move + big negative lead would otherwise leak a task that
            # plays audio after the move has ended).
            delayed_sound_task: Optional["asyncio.Task[None]"] = None
            if move.sound_path is not None and audio_lead_s < 0:
                sound_path_str = str(move.sound_path)

                async def _delayed_sound() -> None:
                    try:
                        await asyncio.sleep(-audio_lead_s)
                    except asyncio.CancelledError:
                        return
                    if cancel_token is not None and cancel_token.cancelled:
                        return
                    if self._stop_move_requested:
                        return
                    self.play_sound(sound_path_str)

                delayed_sound_task = asyncio.create_task(_delayed_sound())
            interrupted = False
            try:
                while time.monotonic() - t0 < move.duration:
                    if self._stop_move_requested or (
                        cancel_token is not None and cancel_token.cancelled
                    ):
                        self.logger.info("play_move cancelled, exiting playback loop")
                        interrupted = True
                        break
                    t = time.monotonic() - t0

                    head, antennas, body_yaw = move.evaluate(t)
                    if head is not None:
                        self.set_target_head_pose(head)
                    if body_yaw is not None:
                        self.set_target_body_yaw(body_yaw)
                    if antennas is not None:
                        self.set_target_antenna_joint_positions(antennas)

                    elapsed = time.monotonic() - t0 - t
                    if elapsed < sleep_period:
                        await asyncio.sleep(sleep_period - elapsed)
                    else:
                        await asyncio.sleep(0.001)
            finally:
                # Don't leak the delayed-sound task past the loop. Two
                # cases this matters: the move duration was shorter
                # than |audio_lead_s|, or the loop was cancelled before
                # the sleep elapsed.
                if delayed_sound_task is not None and not delayed_sound_task.done():
                    delayed_sound_task.cancel()
                # Interrupted mid-move: silence the sidecar sound too,
                # otherwise a recorded move's audio would keep playing to
                # the end of the WAV after the motion has stopped.
                if interrupted and move.sound_path is not None:
                    try:
                        self.stop_sound()
                    except Exception as e:
                        self.logger.warning(f"play_move: stop_sound failed: {e}")
        finally:
            self._exit_move(in_move)

    async def goto_target(
        self,
        head: Annotated[NDArray[np.float64], (4, 4)] | None = None,  # 4x4 pose matrix
        antennas: Annotated[NDArray[np.float64], (2,)]
        | None = None,  # [right_angle, left_angle] (in rads)
        duration: float = 0.5,  # Duration in seconds for the movement, default is 0.5 seconds.
        method: InterpolationTechnique = InterpolationTechnique.MIN_JERK,  # can be "linear", "minjerk", "ease_in_out" or "cartoon", default is "minjerk"
        body_yaw: float | None = 0.0,  # Body yaw angle in radians
    ) -> None:
        """Asynchronously go to a target head pose and/or antennas position using task space interpolation, in "duration" seconds.

        Args:
            head (np.ndarray | None): 4x4 pose matrix representing the target head pose.
            antennas (np.ndarray | list[float] | None): 1D array with two elements representing the angles of the antennas in radians.
            duration (float): Duration of the movement in seconds.
            method (str): Interpolation method to use ("linear", "minjerk", "ease_in_out", "cartoon"). Default is "minjerk".
            body_yaw (float | None): Body yaw angle in radians.

        Raises:
            ValueError: If neither head nor antennas are provided, or if duration is not positive.

        """
        return await self.play_move(
            move=GotoMove(
                start_head_pose=self.get_present_head_pose(),
                target_head_pose=head,
                start_body_yaw=self.get_present_body_yaw(),
                target_body_yaw=body_yaw,
                start_antennas=np.array(self.get_present_antenna_joint_positions()),
                target_antennas=np.array(antennas) if antennas is not None else None,
                duration=duration,
                method=method,
            )
        )

    async def goto_joint_positions(
        self,
        head_joint_positions: list[float]
        | None = None,  # [yaw, stewart_platform x 6] length 7
        antennas_joint_positions: list[float]
        | None = None,  # [right_angle, left_angle] length 2
        duration: float = 0.5,  # Duration in seconds for the movement
        method: InterpolationTechnique = InterpolationTechnique.MIN_JERK,  # can be "linear", "minjerk", "ease_in_out" or "cartoon", default is "minjerk"
    ) -> None:
        """Asynchronously go to a target head joint positions and/or antennas joint positions using joint space interpolation, in "duration" seconds.

        Go to a target head joint positions and/or antennas joint positions using joint space interpolation, in "duration" seconds.

        Args:
            head_joint_positions (Optional[List[float]]): List of head joint positions in radians (length 7).
            antennas_joint_positions (Optional[List[float]]): List of antennas joint positions in radians (length 2).
            duration (float): Duration of the movement in seconds. Default is 0.5 seconds.
            method (str): Interpolation method to use ("linear", "minjerk", "ease_in_out", "cartoon"). Default is "minjerk".

        Raises:
            ValueError: If neither head_joint_positions nor antennas_joint_positions are provided, or if duration is not positive.

        """
        if duration <= 0.0:
            raise ValueError(
                "Duration must be positive and non-zero. Use set_target() for immediate position setting."
            )

        start_head = np.array(self.get_present_head_joint_positions())
        start_antennas = np.array(self.get_present_antenna_joint_positions())

        target_head = (
            np.array(head_joint_positions)
            if head_joint_positions is not None
            else start_head
        )
        target_antennas = (
            np.array(antennas_joint_positions)
            if antennas_joint_positions is not None
            else start_antennas
        )

        t0 = time.monotonic()
        while time.monotonic() - t0 < duration:
            t = time.monotonic() - t0

            interp_time = time_trajectory(t / duration, method=method)

            head_joint = start_head + (target_head - start_head) * interp_time
            antennas_joint = (
                start_antennas + (target_antennas - start_antennas) * interp_time
            )

            self.set_target_head_joint_positions(head_joint)
            self.set_target_antenna_joint_positions(antennas_joint)
            await asyncio.sleep(0.01)

    def set_recording_publisher(self, publisher: Publisher) -> None:
        """Set the publisher for recording data.

        Args:
            publisher: A publisher object that will be used to publish recorded data.

        """
        self.recording_publisher = publisher

    def append_record(self, record: dict[str, Any]) -> None:
        """Append a record to the recorded data.

        Args:
            record (dict): A dictionary containing the record data to be appended.

        """
        if not self.is_recording:
            return
        # Double-check under lock to avoid race with stop_recording
        with self._rec_lock:
            if self.is_recording:
                self.recorded_data.append(record)

    def start_recording(self) -> None:
        """Start recording data."""
        with self._rec_lock:
            self.recorded_data = []
            self.is_recording = True

    def stop_recording(self) -> None:
        """Stop recording data and publish the recorded data."""
        # Swap buffer under lock so writers cannot touch the published list
        with self._rec_lock:
            self.is_recording = False
            recorded_data, self.recorded_data = self.recorded_data, []
        # Publish outside the lock
        if self.recording_publisher is not None:
            self.recording_publisher.put(RecordedDataMsg(data=recorded_data))
        else:
            self.logger.warning(
                "stop_recording called but recording_publisher is not set; dropping data."
            )

    def get_present_head_joint_positions(self) -> Annotated[NDArray[np.float64], (7,)]:
        """Return the present head joint positions.

        This method is a placeholder and should be overridden by subclasses.
        """
        raise NotImplementedError(
            "The method get_present_head_joint_positions should be overridden by subclasses."
        )

    def get_present_body_yaw(self) -> float:
        """Return the present body yaw."""
        yaw: float = self.get_present_head_joint_positions()[0]
        return yaw

    def get_present_head_pose(self) -> Annotated[NDArray[np.float64], (4, 4)]:
        """Return the present head pose as a 4x4 matrix."""
        assert self.current_head_pose is not None, (
            "The current head pose is not set. Please call the update_head_kinematics_model method first."
        )
        return self.current_head_pose

    def get_current_head_pose(self) -> Annotated[NDArray[np.float64], (4, 4)]:
        """Return the present head pose as a 4x4 matrix."""
        return self.get_present_head_pose()

    def get_present_antenna_joint_positions(
        self,
    ) -> Annotated[NDArray[np.float64], (2,)]:
        """Return the present antenna joint positions.

        This method is a placeholder and should be overridden by subclasses.
        """
        raise NotImplementedError(
            "The method get_present_antenna_joint_positions should be overridden by subclasses."
        )

    # Kinematics methods
    def update_head_kinematics_model(
        self,
        head_joint_positions: Annotated[NDArray[np.float64], (7,)] | None = None,
        antennas_joint_positions: Annotated[NDArray[np.float64], (2,)] | None = None,
    ) -> None:
        """Update the placo kinematics of the robot.

        Args:
            head_joint_positions (List[float] | None): The joint positions of the head.
            antennas_joint_positions (List[float] | None): The joint positions of the antennas.

        Returns:
            None: This method does not return anything.

        This method updates the head kinematics model with the given joint positions.
        - If the joint positions are not provided, it will use the current joint positions.
        - If the head joint positions have not changed, it will return without recomputing the forward kinematics.
        - If the head joint positions have changed, it will compute the forward kinematics to get the current head pose.
        - If the forward kinematics fails, it will raise an assertion error.
        - If the antennas joint positions are provided, it will update the current antenna joint positions.

        Note:
            This method will update the `current_head_pose` and `current_head_joint_positions`
            attributes of the backend instance with the computed values. And the `current_antenna_joint_positions` if provided.

        """
        if head_joint_positions is None:
            head_joint_positions = self.get_present_head_joint_positions()

        # Compute the forward kinematics to get the current head pose
        self.current_head_pose = self.head_kinematics.fk(head_joint_positions)

        # Check if the FK was successful
        assert self.current_head_pose is not None, (
            "FK failed to compute the current head pose."
        )

        # Store the last head joint positions
        self.current_head_joint_positions = head_joint_positions

        if antennas_joint_positions is not None:
            self.current_antenna_joint_positions = antennas_joint_positions

    def set_automatic_body_yaw(self, body_yaw: bool) -> None:
        """Set the automatic body yaw.

        Args:
            body_yaw (bool): The yaw angle of the body.

        """
        self.head_kinematics.set_automatic_body_yaw(automatic_body_yaw=body_yaw)

    def get_urdf(self) -> str:
        """Get the URDF representation of the robot."""
        urdf_path = Path(URDF_ROOT_PATH) / "robot.urdf"

        with open(urdf_path, "r") as f:
            return f.read()

    # Multimedia methods
    def play_sound(self, sound_file: str) -> bool:
        """Play a sound file from the assets directory.

        Delegates to the media server's play_sound method.  If the server
        is not available (no_media mode), this is a no-op.

        Args:
            sound_file (str): The name of the sound file to play (e.g., "wake_up.wav").

        Returns:
            False if the media server could not play the file (see
            ``NO_SUCH_SOUND``); True otherwise, including in no_media mode.

        Raises:
            RuntimeError: If the media server found the file but could not
                start playback.

        """
        if self._media_server is None:
            return True
        played: bool = self._media_server.play_sound(sound_file)
        return played

    def stop_sound(self) -> None:
        """Stop the currently playing sound file.

        Delegates to the media server's stop_sound method.  If the server
        is not available (no_media mode), this is a no-op.
        """
        if self._media_server is not None:
            self._media_server.stop_sound()

    def clear_incoming_audio(self) -> None:
        """Flush incoming WebRTC audio queued for the speaker (barge-in).

        Delegates to the media server.  If the server is not available
        (no_media mode), this is a no-op.
        """
        if self._media_server is not None:
            self._media_server.clear_incoming_audio()

    # Basic move definitions
    INIT_HEAD_POSE = np.eye(4)

    SLEEP_HEAD_JOINT_POSITIONS = [
        0,
        -0.9848156658225817,
        1.2624661884298831,
        -0.24390294527381684,
        0.20555342557667577,
        -1.2363885150358267,
        1.0032234352772091,
    ]

    INIT_ANTENNAS_JOINT_POSITIONS = np.array(
        (-0.1745, 0.1745)
    )  # ~10° offset to reduce shaking at vertical
    SLEEP_ANTENNAS_JOINT_POSITIONS = np.array((-3.05, 3.05))
    SLEEP_HEAD_POSE = np.array(
        [
            [0.911, 0.004, 0.413, -0.021],
            [-0.004, 1.0, -0.001, 0.001],
            [-0.413, -0.001, 0.911, -0.044],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )

    # Bounds the goto interpolation tail, not the hardware: play_move never
    # evaluates a move at exactly t=duration, so the last written target sits
    # a (velocity-eased) tick short of the commanded endpoint.
    INIT_TARGET_ATOL: float = 1e-2

    # Radius (magic units) around SLEEP_HEAD_POSE within which the robot counts
    # as already down. Shared by goto_sleep's "no travel needed" branch and
    # is_at_sleep_pose() so the trajectory and the skip can't drift apart.
    SLEEP_POSE_MAGIC_ATOL: float = 10.0

    def is_awake_at_init_pose(self) -> bool:
        """Motors on and init is the pose the controller is actively holding.

        Compares the commanded targets, not the measured pose: a head sagging
        a few mm under its own weight while commanded to init IS standing at
        init, and per-unit calibration residual must not flip the answer.
        """
        if self.target_head_pose is None or self.target_antenna_joint_positions is None:
            return False
        return (
            self.get_motor_control_mode() == MotorControlMode.Enabled
            and bool(
                np.allclose(
                    self.target_head_pose,
                    self.INIT_HEAD_POSE,
                    atol=self.INIT_TARGET_ATOL,
                )
            )
            and bool(
                np.allclose(
                    self.target_antenna_joint_positions,
                    self.INIT_ANTENNAS_JOINT_POSITIONS,
                    atol=self.INIT_TARGET_ATOL,
                )
            )
        )

    def is_at_sleep_pose(self) -> bool:
        """Head physically resting within the sleep-pose radius.

        Reads the measured pose, not the commanded target: a limp robot has no
        meaningful target, and the whole point is to tell a robot parked down by
        a clean leave sequence from one left limp mid-pose by a crashed app.
        """
        if self.current_head_pose is None:
            return False
        _, _, dist_to_sleep_pose = distance_between_poses(
            self.get_current_head_pose(), self.SLEEP_HEAD_POSE
        )
        return bool(dist_to_sleep_pose <= self.SLEEP_POSE_MAGIC_ATOL)

    async def wake_up(self, *, force: bool = False) -> None:
        """Wake up the robot - go to the initial head position and play the wake up emote and sound.

        Stands down (silently - no motion, no sound) when the robot is already
        awake at the init pose, so a boot-time ``wake_up`` after a session
        handoff doesn't replay the emote. The wake-completed callback still
        fires either way: the robot IS awake. ``force=True`` bypasses the
        stand-down, e.g. for a deliberate replay or a caller that just
        enabled the motors itself and knows a real wake is due.
        """
        await asyncio.sleep(0.1)

        if not force and self.is_awake_at_init_pose():
            if self._on_wake_up_callback is not None:
                self._on_wake_up_callback()
            return

        with self._move_guard():
            _, _, magic_distance = distance_between_poses(
                self.get_current_head_pose(), self.INIT_HEAD_POSE
            )
            await self.goto_target(
                self.INIT_HEAD_POSE,
                antennas=self.INIT_ANTENNAS_JOINT_POSITIONS,
                duration=magic_distance * 20 / 1000,  # ms_per_magic_mm = 10
            )
            await asyncio.sleep(0.1)

            # Toudoum
            self.play_sound("wake_up.wav")

            # Roll 20° to the left
            pose = self.INIT_HEAD_POSE.copy()
            pose[:3, :3] = R.from_euler("xyz", [20, 0, 0], degrees=True).as_matrix()
            await self.goto_target(pose, duration=0.2)

            # Go back to the initial position
            await self.goto_target(self.INIT_HEAD_POSE, duration=0.2)

        # Outside the guard: the callback may start an app that moves at once.
        if self._on_wake_up_callback is not None:
            self._on_wake_up_callback()

    async def goto_sleep(self) -> None:
        """Put the robot to sleep by moving the head and antennas to a predefined sleep position.

        - If we are already very close to the sleep position, we do nothing.
        - If we are far from the sleep position:
            - If we are far from the initial position, we move there first.
            - If we are close to the initial position, we move directly to the sleep position.
        """
        self._quiesce_aim_sources()

        # Guard held until the torque cut, so no move lands on a limp robot.
        with self._move_guard():
            # Magic units
            _, _, dist_to_sleep_pose = distance_between_poses(
                self.get_current_head_pose(), self.SLEEP_HEAD_POSE
            )
            _, _, dist_to_init_pose = distance_between_poses(
                self.get_current_head_pose(), self.INIT_HEAD_POSE
            )
            sleep_time = 2.0

            # Thresholds found empirically.
            if dist_to_sleep_pose > self.SLEEP_POSE_MAGIC_ATOL:
                if dist_to_init_pose > 30:
                    # Move to the initial position
                    await self.goto_target(
                        self.INIT_HEAD_POSE,
                        antennas=self.INIT_ANTENNAS_JOINT_POSITIONS,
                        duration=1,
                    )
                    await asyncio.sleep(0.2)

                self.play_sound("go_sleep.wav")

                # Move to the sleep position
                await self.goto_target(
                    self.SLEEP_HEAD_POSE,
                    antennas=self.SLEEP_ANTENNAS_JOINT_POSITIONS,
                    duration=2,
                )
            else:
                # The sound doesn't play fully if we don't wait enough
                self.play_sound("go_sleep.wav")
                sleep_time += 3

            self._last_head_pose = self.SLEEP_HEAD_POSE
            await asyncio.sleep(sleep_time)

            # Rest limp at the sleep pose, like a fresh boot.
            self.set_motor_control_mode(MotorControlMode.Disabled)

    def _quiesce_aim_sources(self) -> None:
        """Silence every secondary head-aim source before a scripted move.

        Wobbling and leftover speech offsets are added on top of the commanded
        target, and head tracking is a primary aim source in its own right, so
        any of them left running would fight the trajectory.
        """
        if self._media_server is not None:
            self._media_server.disable_wobbling()
        self.set_speech_offsets((0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
        self.disable_head_tracking()

    async def reset_to_init(self) -> None:
        """Bring the robot to the init pose, under position control, from ANY motor state.

        Torque on (``enable_motors`` pins every target to the measured pose, so
        nothing snaps), gravity compensation and per-motor torque overrides
        cleared, aim sources quiesced, then a lift to the init pose.
        """
        await self.stop_running_move()

        # Ordered: quiesce first so tracking can't re-aim the head between the
        # torque coming back and the lift starting.
        self._quiesce_aim_sources()
        self.set_motor_control_mode(MotorControlMode.Enabled)

        _, _, magic_distance = distance_between_poses(
            self.get_current_head_pose(), self.INIT_HEAD_POSE
        )
        await self.goto_target(
            self.INIT_HEAD_POSE,
            antennas=self.INIT_ANTENNAS_JOINT_POSITIONS,
            # Same magic-unit scaling as wake_up, floored so a head already at
            # init still gets a real (if brief) move rather than a zero-length
            # one, and capped so a fully drooped head doesn't crawl back up.
            duration=float(np.clip(magic_distance * 20 / 1000, 0.3, 1.5)),
        )

    async def reset_to_sleep(self) -> None:
        """Put the robot to sleep from ANY motor state the last app left behind.

        ``goto_sleep()`` assumes it inherits a robot under position control.
        When that assumption is broken it degrades silently instead of failing:
        under gravity compensation the control loop ignores position targets
        outright, so the whole trajectory is written into the void and the final
        torque cut drops the head from wherever it happened to be. Motors left
        limp - globally or per-motor via ``set_torque(ids=...)`` - are just as
        bad, and none of these paths are hypothetical: a crashed app, a killed
        tab or a dropped Wi-Fi link all skip the client's own cleanup.

        So re-establish the assumption first with ``reset_to_init()``, then
        ``goto_sleep()``, which ends limp at the sleep pose. The lift to init is
        what makes the result predictable - it collapses every possible
        inherited pose into the one starting point the sleep trajectory was
        tuned for.
        """
        await self.stop_running_move()
        with self._move_guard():
            await self.reset_to_init()
            await asyncio.sleep(0.2)

            await self.goto_sleep()

    # Motor control modes
    @abstractmethod
    def get_motor_control_mode(self) -> MotorControlMode:
        """Get the motor control mode."""
        pass

    @abstractmethod
    def set_motor_control_mode(self, mode: MotorControlMode) -> None:
        """Set the motor control mode."""
        pass

    @abstractmethod
    def set_motor_torque_ids(self, ids: list[str], on: bool) -> None:
        """Set the motor torque for specific motor names."""
        pass

    def write_raw_packet(self, packet: bytes) -> bytes:
        """Write a raw packet to the motor controller and return the response.

        Args:
            packet (bytes): The raw packet to send to the motor controller.

        Returns:
            bytes: The raw response packet from the motor controller.

        """
        raise NotImplementedError(
            "The method write_raw_packet is only available for the real robot backend."
        )

    def get_present_passive_joint_positions(self) -> Optional[Dict[str, float]]:
        """Get the present passive joint positions.

        Requires the Placo kinematics engine.
        """
        # This is would be better, and fix mypy issues, but Placo is dynamically imported
        # if not isinstance(self.head_kinematics, PlacoKinematics):
        if self.kinematics_engine != "Placo":
            return None
        return {
            "passive_1_x": self.head_kinematics.get_joint("passive_1_x"),  # type: ignore [union-attr]
            "passive_1_y": self.head_kinematics.get_joint("passive_1_y"),  # type: ignore [union-attr]
            "passive_1_z": self.head_kinematics.get_joint("passive_1_z"),  # type: ignore [union-attr]
            "passive_2_x": self.head_kinematics.get_joint("passive_2_x"),  # type: ignore [union-attr]
            "passive_2_y": self.head_kinematics.get_joint("passive_2_y"),  # type: ignore [union-attr]
            "passive_2_z": self.head_kinematics.get_joint("passive_2_z"),  # type: ignore [union-attr]
            "passive_3_x": self.head_kinematics.get_joint("passive_3_x"),  # type: ignore [union-attr]
            "passive_3_y": self.head_kinematics.get_joint("passive_3_y"),  # type: ignore [union-attr]
            "passive_3_z": self.head_kinematics.get_joint("passive_3_z"),  # type: ignore [union-attr]
            "passive_4_x": self.head_kinematics.get_joint("passive_4_x"),  # type: ignore [union-attr]
            "passive_4_y": self.head_kinematics.get_joint("passive_4_y"),  # type: ignore [union-attr]
            "passive_4_z": self.head_kinematics.get_joint("passive_4_z"),  # type: ignore [union-attr]
            "passive_5_x": self.head_kinematics.get_joint("passive_5_x"),  # type: ignore [union-attr]
            "passive_5_y": self.head_kinematics.get_joint("passive_5_y"),  # type: ignore [union-attr]
            "passive_5_z": self.head_kinematics.get_joint("passive_5_z"),  # type: ignore [union-attr]
            "passive_6_x": self.head_kinematics.get_joint("passive_6_x"),  # type: ignore [union-attr]
            "passive_6_y": self.head_kinematics.get_joint("passive_6_y"),  # type: ignore [union-attr]
            "passive_6_z": self.head_kinematics.get_joint("passive_6_z"),  # type: ignore [union-attr]
            "passive_7_x": self.head_kinematics.get_joint("passive_7_x"),  # type: ignore [union-attr]
            "passive_7_y": self.head_kinematics.get_joint("passive_7_y"),  # type: ignore [union-attr]
            "passive_7_z": self.head_kinematics.get_joint("passive_7_z"),  # type: ignore [union-attr]
        }

    # ~10 Hz: fast enough to track a speaker turning, slow enough to keep the
    # blocking ReSpeaker USB reads off the ~30 Hz pose-push loop.
    DOA_POLL_INTERVAL_S = 0.1
    # How long close() waits for the poller thread before disposing the device
    # anyway (under `_doa_usb_lock`, so never mid-read).
    DOA_CLOSE_JOIN_TIMEOUT_S = 1.0
    # The poller exits after this long without a cache consumer. DoA rides
    # the state snapshot, so "demand" means any connected client reading
    # state; the gain is that an idle daemon (no client at all - the common
    # state for an always-on robot) generates zero USB traffic. Must stay
    # comfortably above any plausible REST polling cadence: the idle exit
    # clears the cache, so a client polling slower than this would only
    # ever see the null it re-primed on its previous request.
    DOA_IDLE_STOP_S = 60.0

    def _note_doa_demand(self) -> None:
        """Record cache demand and make sure the poller is running.

        Spawning is guarded by ``_doa_lock`` so the ~30 Hz push loop and
        concurrent REST requests can't start two threads.
        """
        now = time.monotonic()
        with self._doa_lock:
            self._doa_demand_ts = now
            if self._doa_thread is not None and self._doa_thread.is_alive():
                return
            self._doa_thread = threading.Thread(
                target=self._doa_poll_loop, name="doa-poller", daemon=True
            )
            self._doa_thread.start()

    def _doa_poll_loop(self) -> None:
        """Cache the latest DoA reading until shutdown or idle timeout.

        ``get_DoA()`` is a blocking USB control transfer with no bounded
        latency (retry handshake of up to 100 attempts, 100 s worst-case
        transfer timeout), so it must never run on the ~30 Hz pose-push
        path or the HTTP event loop. This thread is the only place the
        daemon reads DoA; every consumer goes through the cache (see
        :meth:`read_doa`). Reads hold ``_doa_usb_lock`` so they never
        interleave with the audio-config commands' own ReSpeaker
        conversation, and every failure path is swallowed so a flaky USB
        read can never take the thread down.
        """
        while not self._doa_stop.is_set():
            with self._doa_lock:
                idle_for = time.monotonic() - self._doa_demand_ts
            if idle_for > self.DOA_IDLE_STOP_S:
                with self._doa_lock:
                    # Never serve a pre-idle reading to a late consumer.
                    self._last_doa = None
                return
            try:
                with self._doa_usb_lock:
                    reading = self.doa.get_DoA() if self.doa is not None else None
            except Exception:  # noqa: BLE001 - never kill the poller
                reading = None
            with self._doa_lock:
                self._last_doa = reading
            # `wait()` returns True once stopped, False on timeout - so this
            # both paces the poll and exits promptly on shutdown.
            if self._doa_stop.wait(self.DOA_POLL_INTERVAL_S):
                return

    def read_doa(self) -> DoaSnapshot | None:
        """Return the latest cached DoA reading, or ``None``.

        Never blocks: serves both the ~30 Hz pose push (via
        :meth:`build_state_snapshot`) and the REST surface (`/state/doa`,
        `/state/full?with_doa=true`). Registers demand so the poller
        (re)starts, and returns ``None`` when no ReSpeaker is present or
        the first poll hasn't landed yet (~one ``DOA_POLL_INTERVAL_S``
        after the first demand).
        """
        if self.doa is None or not self.doa.available:
            return None
        self._note_doa_demand()
        with self._doa_lock:
            reading = self._last_doa
        if reading is None:
            return None
        angle, speech_detected = reading
        return DoaSnapshot(angle=angle, speech_detected=speech_detected)

    def build_state_snapshot(self) -> StateSnapshot:
        """Build the present-state snapshot sent to clients.

        Single source of truth for both the polled ``get_state`` reply and
        the pushed pose stream (see :meth:`build_state_json`). All getters
        read cached motor values (``get_last_position``), so this is cheap
        and safe to call from a thread other than the motor loop.
        """
        return StateSnapshot(
            head_pose=self.get_present_head_pose().tolist()
            if self.current_head_pose is not None
            else None,
            antennas=self.get_present_antenna_joint_positions().tolist()
            if self.current_antenna_joint_positions is not None
            else None,
            # Per-motor head values (7, body yaw at [0]) so WebRTC clients
            # can check the physical pose motor by motor without the LAN
            # /ws/sdk stream. The antennas need no twin field: `antennas`
            # already is the two motor values.
            head_joint_positions=self.get_present_head_joint_positions().tolist()
            if self.current_head_joint_positions is not None
            else None,
            body_yaw=self.get_present_body_yaw(),
            motor_mode=self.get_motor_control_mode(),
            is_recording=self.is_recording,
            is_move_running=self.is_move_running,
            face_target=self.get_tracked_face(),
            # Sound Direction of Arrival (ReSpeaker mic array), or None when
            # unavailable. Cached, never blocks (see _doa_poll_loop).
            doa=self.read_doa(),
            # IMU (wireless only), or None on Lite/sim or when the cache is stale.
            imu=self.get_imu_data(),
        )

    def build_state_dict(self) -> dict[str, Any]:
        """JSON-safe dict view of :meth:`build_state_snapshot`.

        Used by the ``get_state`` reply, whose envelope is assembled by the
        transport as a plain dict.
        """
        return self.build_state_snapshot().model_dump(mode="json")

    def build_state_json(self) -> Optional[str]:
        """Serialize the present state as the client-facing envelope.

        Returns the ``{"state": ..., "seq": ...}`` payload, or ``None`` if
        it can't be built yet. Wired into the media server as the
        pose-stream provider (``set_pose_provider``) so the daemon can
        *push* pose over the unreliable/unordered ``pose`` data channel at
        a steady rate instead of the client round-tripping ``get_state``
        over Wi-Fi. Returning ``None`` (e.g. before the first kinematics
        update, or during shutdown) simply skips that tick.
        """
        try:
            snapshot = self.build_state_snapshot()
        except Exception:
            return None
        self._pose_seq += 1
        return PoseFrame(state=snapshot, seq=self._pose_seq).model_dump_json()

    def set_on_wake_up_callback(self, callback: Callable[[], None]) -> None:
        """Wire a callback fired once each time ``wake_up()`` completes.

        ``Daemon`` injects this to auto-start a configured startup app after
        the robot wakes, regardless of how the wake was triggered. The callback
        runs inside the event loop, so it must return promptly (it schedules
        any async work as a task).
        """
        self._on_wake_up_callback = callback
