"""Face tracking: a detector thread publishing the absolute head orientation to aim at.

Detection runs in a low-priority daemon thread. Its cost is bounded by a
wall-clock rate cap (``_DETECTION_FPS``) applied before the frame copy and the
inference, so a faster camera feed cannot drag it up; the inference itself
runs in onnxruntime with the GIL released. The exchange with the daemon is
two "latest value" attributes on ``FaceTracker``, deliberately without
timestamps or queues; each is replaced whole, never mutated, so a reader sees
the old value or the new one:

- daemon -> detector: the current head orientation (a 3x3 rotation), so the
  detector can turn a face pixel into an *absolute* target orientation in the
  robot frame;
- detector -> daemon: "looking at the face means this absolute head
  orientation" (plus the normalized face position as telemetry for
  ``get_tracked_face``).

Both carry plain rotation matrices, so the detector needs no Euler
conversion and no rotation library; the daemon converts the target to angles
for its servo.

The daemon treats the latest published target as where the person is *now* and
servos toward it with a small bounded step per control tick. Re-applying a
stale absolute target converges toward it and stops; this is what makes the
no-timestamp design safe (a stale *delta* would instead be integrated over and
over and overshoot).

The head orientation used for a frame must be the one at the frame's
*capture* time. A frame reaches the detector roughly a hundred milliseconds
after capture; while the head swings, pairing it with the orientation at
arrival puts every target past the face and the head overshoots. When the
daemon's camera pipeline provides capture times (keyed by the buffer offset,
which survives the IPC socket while the PTS does not), the tracker keeps a
short time-stamped history of the orientations the daemon publishes each
control tick (stamped with the time the joints were read) and interpolates
the one at capture time. The lookup happens after inference, when the history
is sure to cover the capture instant. Once capture times have worked, a frame
without one is skipped rather than paired with a later orientation; until
then (a platform whose IPC does not carry them) the detector keeps using the
orientation at arrival and logs a warning.
"""

import logging
import math
import os
import platform
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable

import gi
import numpy as np
from numpy.typing import NDArray

from reachy_mini.media.camera_constants import CameraSpecs
from reachy_mini.media.camera_utils import intrinsics_for_size
from reachy_mini.utils.daemon import CAMERA_PIPE_NAME, CAMERA_SOCKET_PATH
from reachy_mini.vision.face_detector import Face, FaceDetector
from reachy_mini.vision.look_at import image_ray_world, look_at_world_pose

gi.require_version("Gst", "1.0")
gi.require_version("GstApp", "1.0")
# GstApp is unused directly but installs appsink.try_pull_sample().
from gi.repository import Gst, GstApp  # noqa: E402, F401

logger = logging.getLogger(__name__)

# Detector input width; smaller trades recall for CPU.
_TRACKING_WIDTH = 320

# The detector's own detection-rate cap. The local IPC feed is itself capped at
# 10 FPS today, so this is redundant until the feed rate becomes configurable
# (https://github.com/pollen-robotics/reachy_mini/issues/1263); at that point
# this constant should read the configured rate instead of being hardcoded.
_DETECTION_FPS = 10

# How much head-orientation history the tracker keeps to look up the
# orientation at a frame's capture time. Frames arrive ~0.1-0.2 s after
# capture; older frames are skipped.
_POSE_HISTORY_S = 1.0
# A capture time just outside the history (the first frame after enabling)
# may use the nearest entry if it is within this margin.
_POSE_HISTORY_EDGE_S = 0.05
# Never interpolate between two entries further apart than this (a tracking
# pause, a stalled control loop): the head may have moved anywhere in between.
_POSE_HISTORY_MAX_GAP_S = 0.1
# Warn once when this many consecutive frames lack a capture-time orientation.
_UNTIMED_FRAMES_WARNING = 30
# Camera lag: a frame's timestamp comes about 12 ms after the moment the
# picture actually shows, so capture times are moved back by this amount.
# Measured on a Reachy Mini Wireless (1280x720 stream): a person sat still while
# the head swung by itself at up to ~150 deg/s, with tracking at a very low
# weight so the detector kept running. Every frame placed the person ahead in
# the turning direction by 1.2-1.4 deg per 100 deg/s of head speed, i.e. a
# 12-14 ms timing error, over five runs in normal and dim light alike. With
# this correction the drift measured 0.05 deg per 100 deg/s.
_CAPTURE_TIME_LAG_S = 0.012

# A new face must score this to be acquired (fewer locks on posters and
# textures); a followed face keeps the detector's own threshold.
_ACQUIRE_SCORE = 0.75


class _RateGate:
    """Time-based frame gate allowing at most ``fps`` detections per second.

    The cap must live here, in the consumer loop, not in a GStreamer
    ``videorate``: buffers cross the unixfd IPC boundary with PTS 0 (verified
    on wireless hardware), so any timestamp-based dropping passes the first
    frame and then drops every one after it, silently disabling tracking.
    """

    def __init__(self, fps: float) -> None:
        self._interval = 1.0 / fps
        self._next: float | None = None

    def ready(self, now: float) -> bool:
        """Whether a frame arriving at ``now`` should be processed."""
        if self._next is None:
            self._next = now + self._interval
            return True
        # Quarter-interval tolerance so feed jitter at exactly the cap rate
        # does not drop every other frame.
        if now < self._next - 0.25 * self._interval:
            return False
        # Advance by whole intervals so a fast feed settles at the cap and a
        # slow feed passes straight through.
        self._next = max(self._next + self._interval, now)
        return True


@dataclass(frozen=True)
class TrackingTarget:
    """One published aim target: absolute head orientation plus face telemetry.

    ``seq`` increments on every processed frame; the daemon uses it to tell a
    fresh publication from the previous one. ``rotation`` is the 3x3 world
    orientation the head should take to look at the face (identity on a
    miss). ``x``/``y``/``face_roll`` are telemetry for ``get_tracked_face``
    (normalized face center in [-1, 1] and the eye-line roll), None when no
    face is detected.
    """

    seq: int
    detected: bool
    rotation: NDArray[np.float64]
    x: float | None
    y: float | None
    face_roll: float | None


def _area(face: Face) -> float:
    return face.bbox[2] * face.bbox[3]


def _center(face: Face, width: int, height: int) -> tuple[float, float]:
    # Aim at the nose, because centering on the eye midpoint makes the robot look slightly above.
    return (
        face.nose[0] / max(width - 1, 1) * 2 - 1,
        face.nose[1] / max(height - 1, 1) * 2 - 1,
    )


# How far a face may move between two frames and still count as the same
# person, as an angle in the room. About a quarter of the Wireless camera's
# width, like the picture-space limit it replaces, but head motion no longer
# counts: only the person moving does.
_MAX_JUMP_DEG = 20.0


@dataclass(frozen=True)
class FaceObservation:
    """A detected face and its unit direction in the room (world frame).

    The direction is computed from the head pose of the frame, so it stays
    the same when the head turns and only changes when the person moves.
    """

    face: Face
    direction: NDArray[np.float64]


def _angle_deg(a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
    return math.degrees(math.acos(min(max(float(np.dot(a, b)), -1.0), 1.0)))


class Tracker:
    """Track one face: acquire the largest, then follow it by its room direction.

    Matching by direction in the room rather than position in the picture keeps
    the same person while tracking, when the head turns. A pause starts afresh
    (the detection worker replaces the tracker), as before this change. The
    state of the followed person is just a direction and a miss count, so
    following several people means keeping one such state per person.
    """

    def __init__(
        self,
        min_area_frac: float = 0.003,
        max_jump_deg: float = _MAX_JUMP_DEG,
        max_misses: int = 20,
        acquire_score: float = _ACQUIRE_SCORE,
    ) -> None:
        """Create a tracker with the given selection gates."""
        self._min_area_frac = min_area_frac
        self._max_jump_deg = max_jump_deg
        self._max_misses = max_misses
        self._acquire_score = acquire_score
        self._score_rejections = 0
        self._direction: NDArray[np.float64] | None = None
        self._misses = 0

    def select(
        self, observations: list[FaceObservation], width: int, height: int
    ) -> FaceObservation | None:
        """Pick the face to aim at, or None when no plausible target is present.

        A new face must clear the size and score gates.
        """
        if not observations:
            self._miss()
            return None
        if self._direction is None:
            sized = [
                o
                for o in observations
                if _area(o.face) >= self._min_area_frac * width * height
            ]
            candidates = [o for o in sized if o.face.score >= self._acquire_score]
            if sized and not candidates:
                # shortcut: the gate is unmeasured; this log is how to tune it.
                self._score_rejections += 1
                if self._score_rejections % 50 == 1:
                    logger.info(
                        "Face tracking: a face scored %.2f, under the %.2f "
                        "needed to start following it (%d times so far).",
                        max(o.face.score for o in sized),
                        self._acquire_score,
                        self._score_rejections,
                    )
            if not candidates:
                self._miss()
                return None
            chosen = max(candidates, key=lambda o: _area(o.face))
            logger.info(
                "Face tracking: following a face scored %.2f.", chosen.face.score
            )
        else:
            last = self._direction
            chosen = min(observations, key=lambda o: _angle_deg(o.direction, last))
            if _angle_deg(chosen.direction, last) > self._max_jump_deg:
                self._miss()
                return None
        self._direction = chosen.direction
        self._misses = 0
        return chosen

    def _miss(self) -> None:
        self._misses += 1
        if self._misses > self._max_misses:
            self._direction = None

    @property
    def has_target(self) -> bool:
        """Whether the tracker is still associated with a face."""
        return self._direction is not None


class _PoseHistory:
    """Time-stamped head orientations published by the daemon, newest last.

    Thread-safe: the daemon appends from the control loop, the detector looks
    up from its own thread. Interpolation between two neighbouring control
    ticks (20 ms, at most a couple of degrees apart) is an element-wise blend
    projected back onto a rotation, so no rotation library is needed. Two
    entries further apart than ``max_gap_s`` are never blended.
    """

    def __init__(
        self,
        horizon_s: float = _POSE_HISTORY_S,
        edge_s: float = _POSE_HISTORY_EDGE_S,
        max_gap_s: float = _POSE_HISTORY_MAX_GAP_S,
    ) -> None:
        self._horizon_s = float(horizon_s)
        self._edge_s = float(edge_s)
        self._max_gap_s = float(max_gap_s)
        self._entries: deque[tuple[float, NDArray[np.float64]]] = deque()
        self._lock = threading.Lock()

    def append(self, timestamp: float, rotation: NDArray[np.float64]) -> None:
        """Record the orientation (3x3) measured at ``timestamp`` (monotonic s)."""
        entry = (float(timestamp), np.array(rotation, dtype=np.float64).reshape(3, 3))
        with self._lock:
            if self._entries and entry[0] <= self._entries[-1][0]:
                # The same reading again, or one older than the newest entry
                # (a tick whose read time was unknown and stamped "now"):
                # keep the history sorted and strictly increasing.
                return
            self._entries.append(entry)
            oldest = entry[0] - self._horizon_s
            while len(self._entries) > 1 and self._entries[1][0] < oldest:
                self._entries.popleft()

    def clear(self) -> None:
        """Forget every recorded orientation."""
        with self._lock:
            self._entries.clear()

    def at(self, timestamp: float) -> NDArray[np.float64] | None:
        """Return the orientation at ``timestamp``, or None outside the history."""
        with self._lock:
            entries = list(self._entries)
        if not entries:
            return None
        first_ts, first_rot = entries[0]
        last_ts, last_rot = entries[-1]
        if timestamp <= first_ts:
            return first_rot.copy() if first_ts - timestamp <= self._edge_s else None
        if timestamp >= last_ts:
            return last_rot.copy() if timestamp - last_ts <= self._edge_s else None
        for (t0, r0), (t1, r1) in zip(entries, entries[1:]):
            if timestamp <= t1:
                if t1 - t0 > self._max_gap_s:
                    # Across a gap only a close neighbour is trustworthy.
                    if timestamp - t0 <= self._edge_s:
                        return r0.copy()
                    if t1 - timestamp <= self._edge_s:
                        return r1.copy()
                    return None
                alpha = (timestamp - t0) / (t1 - t0) if t1 > t0 else 1.0
                blend = (1.0 - alpha) * r0 + alpha * r1
                u, _, vt = np.linalg.svd(blend)
                rotation = u @ vt
                if np.linalg.det(rotation) < 0.0:
                    u[:, -1] *= -1.0
                    rotation = u @ vt
                return np.asarray(rotation, dtype=np.float64)
        return None


class _DetectionWorker:
    """Detector-side pipeline, detection, selection, and target publication."""

    def __init__(
        self,
        camera_specs: CameraSpecs,
        tracker: "FaceTracker",
        active: threading.Event,
        stop: threading.Event,
        pose_history: _PoseHistory | None = None,
        frame_timestamp_lookup: Callable[[int], float | None] | None = None,
    ) -> None:
        """Wire the worker to its camera specs, tracker, and control events.

        With ``frame_timestamp_lookup`` (buffer offset -> capture time, in
        ``time.monotonic()`` seconds) and ``pose_history``, each frame is
        paired with the head orientation at its capture time; without them,
        with the latest published orientation.
        """
        self._camera_specs = camera_specs
        self._tracker = tracker
        self._active = active
        self._stop = stop
        self._selector = Tracker()
        self._seq = 0
        self._pose_history = pose_history
        self._frame_timestamp_lookup = frame_timestamp_lookup
        self._untimed_frames = 0
        self._capture_times_seen = False

    def _frame_capture_time(self, buffer: Gst.Buffer) -> float | None:
        """Return the frame's capture time (``time.monotonic()``), or None."""
        if self._frame_timestamp_lookup is None or self._pose_history is None:
            return None
        offset = int(buffer.offset)
        if offset == int(Gst.BUFFER_OFFSET_NONE):
            return None
        captured = self._frame_timestamp_lookup(offset)
        if captured is None or captured > time.monotonic():
            return None
        return captured - _CAPTURE_TIME_LAG_S

    def _capture_time_head_pose(self, captured: float) -> NDArray[np.float64] | None:
        """Return the head pose at ``captured``, or None if not in the history."""
        assert self._pose_history is not None
        rotation = self._pose_history.at(captured)
        if rotation is None:
            return None
        pose = np.eye(4, dtype=np.float64)
        pose[:3, :3] = rotation
        return pose

    def _frame_head_pose(
        self,
        captured: float | None,
        arrival_pose: NDArray[np.float64] | None,
    ) -> tuple[bool, NDArray[np.float64] | None]:
        """Choose the head pose to project a frame from: ``(use, pose)``.

        The pose at ``captured`` when the history has it. Otherwise the frame
        is skipped once capture times have worked, or projected from
        ``arrival_pose`` (the pose when the frame arrived) before that or
        when no capture times are configured.
        """
        if self._frame_timestamp_lookup is None or self._pose_history is None:
            return True, arrival_pose
        if captured is not None:
            pose = self._capture_time_head_pose(captured)
            if pose is not None:
                self._untimed_frames = 0
                self._capture_times_seen = True
                return True, pose
        if self._skip_untimed_frame():
            return False, None
        return True, arrival_pose

    def _skip_untimed_frame(self) -> bool:
        """Count a frame without a capture-time pose; whether to skip it.

        Once capture times have worked, such a frame is skipped: pairing it
        with a later pose is what causes overshoot. Before that (capture
        times configured but never received), the frame falls back to the
        pose at arrival, as without capture times.
        """
        self._untimed_frames += 1
        if self._untimed_frames == _UNTIMED_FRAMES_WARNING:
            if self._capture_times_seen:
                logger.warning(
                    "Face tracking: %d consecutive frames without a capture-time "
                    "head pose; they are skipped.",
                    self._untimed_frames,
                )
            else:
                logger.warning(
                    "Face tracking: camera frames carry no capture time; using "
                    "the head pose at arrival, which can overshoot while the "
                    "head moves."
                )
        return self._capture_times_seen

    def _current_head_pose(self) -> NDArray[np.float64] | None:
        """Return the daemon's last published head pose, or None if none yet."""
        rotation = self._tracker._head_rotation
        if rotation is None:
            return None
        pose = np.eye(4, dtype=np.float64)
        pose[:3, :3] = rotation
        return pose

    def _publish(
        self,
        detected: bool,
        rotation: NDArray[np.float64] | None = None,
        x: float | None = None,
        y: float | None = None,
        face_roll: float | None = None,
    ) -> None:
        """Publish one target (latest value wins)."""
        self._seq += 1
        self._tracker._target = TrackingTarget(
            seq=self._seq,
            detected=detected,
            rotation=np.eye(3) if rotation is None else rotation,
            x=x,
            y=y,
            face_roll=face_roll,
        )

    def _process_detections(
        self,
        faces: list[Face],
        width: int,
        height: int,
        camera_matrix: NDArray[np.float64],
        distortion: NDArray[np.float64],
        head_pose: NDArray[np.float64] | None = None,
    ) -> None:
        """Select a face and publish the absolute head orientation that aims at it.

        ``head_pose`` is the daemon's head orientation sampled when the frame
        arrived (before inference), the closest we get to capture time without
        timestamps; it defaults to the latest published pose.
        """
        if head_pose is None:
            head_pose = self._current_head_pose()
        if head_pose is None:
            # The daemon has not published its head pose yet; without it a
            # pixel cannot become a direction in the room, so report a miss.
            self._publish(detected=False)
            return
        observations = [
            FaceObservation(
                face,
                image_ray_world(
                    face.nose[0], face.nose[1], camera_matrix, distortion, head_pose
                ),
            )
            for face in faces
        ]
        chosen = self._selector.select(observations, width, height)
        if chosen is None:
            self._publish(detected=False)
            return
        face = chosen.face
        x_w, y_w, z_w = (float(c) for c in chosen.direction)
        target_pose = look_at_world_pose(x_w, y_w, z_w)
        face_roll = float(
            np.arctan2(
                face.left_eye[1] - face.right_eye[1],
                face.left_eye[0] - face.right_eye[0],
            )
        )
        x, y = _center(face, width, height)
        self._publish(
            detected=True,
            rotation=target_pose[:3, :3],
            x=x,
            y=y,
            face_roll=face_roll,
        )

    def run(self) -> None:
        """Consume the camera feed and publish aim targets until stopped."""
        Gst.init([])
        windows = platform.system() == "Windows"
        source = Gst.ElementFactory.make("win32ipcvideosrc" if windows else "unixfdsrc")
        queue_frames = Gst.ElementFactory.make("queue")
        # Prefer v4l2convert: on the RPi the ISP does the scale + convert in hardware.
        # Probe first because the bundled bindings raise when an optional factory is missing.
        if Gst.ElementFactory.find("v4l2convert") is not None:
            convert_chain = [Gst.ElementFactory.make("v4l2convert")]
        else:
            convert_chain = [
                Gst.ElementFactory.make("videoscale"),
                Gst.ElementFactory.make("videoconvert"),
            ]
        capsfilter = Gst.ElementFactory.make("capsfilter")
        appsink = Gst.ElementFactory.make("appsink")
        chain = [source, queue_frames, *convert_chain, capsfilter, appsink]
        if any(element is None for element in chain):
            logger.warning("Face tracking unavailable: missing GStreamer plugins.")
            return
        if windows:
            source.set_property("pipe-name", CAMERA_PIPE_NAME)
        else:
            source.set_property("socket-path", CAMERA_SOCKET_PATH)
        queue_frames.set_property("leaky", 2)
        queue_frames.set_property("max-size-buffers", 1)
        src_w, src_h = self._camera_specs.default_resolution.value[:2]
        width = min(_TRACKING_WIDTH, src_w)
        height = max(2, round(width * src_h / src_w / 2) * 2)
        capsfilter.set_property(
            "caps",
            Gst.Caps.from_string(
                f"video/x-raw,format=BGR,width={width},height={height}"
            ),
        )
        appsink.set_property("drop", True)
        appsink.set_property("max-buffers", 1)
        appsink.set_property("sync", False)

        pipeline = Gst.Pipeline.new("face-tracker")
        for element in chain:
            pipeline.add(element)
        for upstream, downstream in zip(chain, chain[1:]):
            if not upstream.link(downstream):
                logger.warning(
                    "Face tracking unavailable: could not link %s to %s.",
                    upstream.get_name(),
                    downstream.get_name(),
                )
                return

        crop_scale = self._camera_specs.default_resolution.value[3]
        camera_matrix: NDArray[np.float64] | None = None
        rate_gate = _RateGate(_DETECTION_FPS)
        playing = False
        feed_lost = False
        try:
            detector = FaceDetector()
            while not self._stop.is_set():
                if not self._active.is_set():
                    if playing:
                        # Disconnect while paused so the daemon serves nothing to this client.
                        pipeline.set_state(Gst.State.NULL)
                        playing = False
                        # After a pause, start afresh: re-acquire the largest
                        # face instead of looking for the person where they
                        # were before the pause.
                        self._selector = Tracker()
                    self._active.wait(0.2)
                    continue
                if not playing:
                    if (
                        pipeline.set_state(Gst.State.PLAYING)
                        == Gst.StateChangeReturn.FAILURE
                    ):
                        if not feed_lost:
                            feed_lost = True
                            logger.warning(
                                "Face tracker cannot reach the camera feed; retrying."
                            )
                        # A stopped appsink returns instantly, so back off instead of busy-polling it.
                        pipeline.set_state(Gst.State.NULL)
                        self._stop.wait(1.0)
                        continue
                    feed_lost = False
                    playing = True
                sample = appsink.try_pull_sample(200 * Gst.MSECOND)
                if sample is None:
                    continue
                # Cap the detection rate before the frame copy and inference.
                # The conversion upstream still runs per frame, but on the RPi
                # that is offloaded to the ISP; the CPU cost lives below here.
                if not rate_gate.ready(time.monotonic()):
                    continue
                structure = sample.get_caps().get_structure(0)
                frame_width = structure.get_value("width")
                frame_height = structure.get_value("height")
                buf = sample.get_buffer()
                captured = self._frame_capture_time(buf)
                if captured is None and self._capture_times_seen:
                    # Will be skipped anyway: spare the copy and the inference.
                    self._skip_untimed_frame()
                    continue
                # Fallback pose: sampled now, not after the ~35 ms inference.
                arrival_pose = self._current_head_pose()
                frame = np.frombuffer(
                    buf.extract_dup(0, buf.get_size()), dtype=np.uint8
                ).reshape((frame_height, frame_width, 3))
                if camera_matrix is None:
                    camera_matrix = intrinsics_for_size(
                        self._camera_specs.K, crop_scale, (frame_width, frame_height)
                    )
                faces = detector.detect(frame)
                # Looked up after inference: by now the history covers the
                # capture instant.
                use, head_pose = self._frame_head_pose(captured, arrival_pose)
                if not use:
                    continue
                self._process_detections(
                    faces,
                    frame_width,
                    frame_height,
                    camera_matrix,
                    self._camera_specs.D,
                    head_pose,
                )
        except Exception:
            # With no process boundary left, this is the only place a detector crash gets reported.
            logger.exception("Face tracker crashed.")
        finally:
            pipeline.set_state(Gst.State.NULL)


def _worker_entry(
    camera_specs: CameraSpecs,
    tracker: "FaceTracker",
    active: threading.Event,
    stop: threading.Event,
    pose_history: _PoseHistory | None = None,
    frame_timestamp_lookup: Callable[[int], float | None] | None = None,
) -> None:
    """Run the detection worker; entry point of the detector thread."""
    if platform.system() == "Linux":
        # Per-thread nice so the detector yields CPU to the control loop.
        os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 19)
    _DetectionWorker(
        camera_specs,
        tracker,
        active,
        stop,
        pose_history,
        frame_timestamp_lookup,
    ).run()


class FaceTracker:
    """Run the face detector in a daemon thread and expose the latest aim target."""

    # How long stop() waits for the detector thread before giving up on it.
    STOP_JOIN_TIMEOUT_S = 2.0

    def __init__(
        self,
        frame_timestamp_lookup: Callable[[int], float | None] | None = None,
    ) -> None:
        """Initialize the tracker; no thread is started until ``start``.

        ``frame_timestamp_lookup`` maps a camera buffer offset to the frame's
        capture time (``time.monotonic()`` seconds), consuming it. When given,
        each frame is projected from the head orientation at capture time and
        frames without one are skipped.
        """
        self._thread: threading.Thread | None = None
        # Written by the detector, read by the daemon.
        self._target: TrackingTarget | None = None
        # Written by the daemon, read by the detector.
        self._head_rotation: NDArray[np.float64] | None = None
        self._frame_timestamp_lookup = frame_timestamp_lookup
        self._pose_history = _PoseHistory()
        self._active = threading.Event()
        self._stop = threading.Event()

    def start(self, camera_specs: CameraSpecs) -> None:
        """Start the detector thread if it is not already running."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop = threading.Event()
        # Drop values from a previous run.
        self._target = None
        self._head_rotation = None
        self._pose_history.clear()
        self._thread = threading.Thread(
            target=_worker_entry,
            args=(
                camera_specs,
                self,
                self._active,
                self._stop,
                self._pose_history,
                self._frame_timestamp_lookup,
            ),
            daemon=True,
            name="face-tracker",
        )
        self._thread.start()

    def set_active(self, active: bool) -> None:
        """Pause or resume detection; a paused tracker disconnects from the camera feed."""
        if active:
            # Clear on resume, not on pause: a detection still running at pause
            # time would republish a pre-pause target after the clear.
            self._target = None
            self._active.set()
        else:
            self._active.clear()

    def publish_head_pose(
        self, rotation: NDArray[np.float64], timestamp: float | None = None
    ) -> None:
        """Share the daemon's head orientation (3x3), measured at ``timestamp``.

        ``timestamp`` defaults to now (``time.monotonic()``). It is recorded in
        the history used to look up the orientation at a frame's capture time.
        """
        self._pose_history.append(
            time.monotonic() if timestamp is None else timestamp, rotation
        )
        self._head_rotation = np.array(rotation, dtype=np.float64)

    def latest(self) -> TrackingTarget | None:
        """Return the latest published aim target, or None before the first one."""
        return self._target

    def stop(self) -> None:
        """Stop the detector thread."""
        self._stop.set()
        if self._thread is None:
            return
        self._thread.join(timeout=self.STOP_JOIN_TIMEOUT_S)
        if self._thread.is_alive():
            # Keep the handle: forgetting a live thread lets start() clear its stop flag and double-run.
            logger.warning("Face tracker thread did not stop in time.")
        else:
            self._thread = None
