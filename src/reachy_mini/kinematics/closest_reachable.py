"""Closest reachable head pose, for targets the analytical IK cannot reach.

The Placo engine treats the head target as a soft goal under hard joint limits, so an
unreachable target gives the closest pose the robot can reach. The analytical engine
returns NaN instead, and the daemon keeps the previous target. This module brings back
a simplified form of Placo's behaviour on top of the analytical engine.

A pose is reachable when the IK gives an answer and the six head motors stay within
their limits from ``hardware_config.yaml``. For an unreachable target, the search gives
things up in this order, keeping as much of each as it can:

1. the height and the shifts, towards neutral;
2. then the tilt, in the same direction;
3. then the yaw, towards the body.

Each step is a bisection along one line between the target and neutral. The search is
approximate on purpose: an out-of-reach target has no exact answer to look for, and a
good-enough pose that lets the movement go on matters more than precision. It starts
from the previous frame's answer, stops at ``precision`` of the distance, and after
``time_budget_s`` returns the best reachable pose found so far. Every pose it returns
has passed the reachability check.
"""

from __future__ import annotations

import logging
import math
import time
from typing import Annotated, Callable

import numpy as np
from numpy.typing import NDArray

from reachy_mini.utils.hardware_config.parser import parse_yaml_config

Pose = Annotated[NDArray[np.float64], (4, 4)]
Joints = Annotated[NDArray[np.float64], (7,)]

HEAD_MOTORS = tuple(f"stewart_{index}" for index in range(1, 7))
STEPS = ("offsets", "tilt", "yaw")
LOG_EVERY_S = 5.0

logger = logging.getLogger(__name__)


def head_motor_limits(
    config_path: str,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Lower and upper limits of the six head motors, in radians, IK joint order."""
    motors = parse_yaml_config(config_path).motors

    def radians(raw: int) -> float:
        return (int(raw) - 2048) * 2.0 * math.pi / 4096.0

    low = np.array([radians(motors[name].angle_limit_min) for name in HEAD_MOTORS])
    high = np.array([radians(motors[name].angle_limit_max) for name in HEAD_MOTORS])
    return low, high


def _rodrigues(vector: NDArray[np.float64]) -> NDArray[np.float64]:
    angle = math.sqrt(float(vector @ vector))
    if angle < 1e-12:
        return np.eye(3)
    k = vector / angle
    kx = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    rotation: NDArray[np.float64] = (
        np.eye(3) + math.sin(angle) * kx + (1.0 - math.cos(angle)) * (kx @ kx)
    )
    return rotation


def _rotation_vector(rotation: NDArray[np.float64]) -> NDArray[np.float64]:
    cos_angle = max(-1.0, min(1.0, (float(np.trace(rotation)) - 1.0) / 2.0))
    angle = math.acos(cos_angle)
    axis = np.array(
        [
            rotation[2, 1] - rotation[1, 2],
            rotation[0, 2] - rotation[2, 0],
            rotation[1, 0] - rotation[0, 1],
        ]
    )
    norm = float(np.linalg.norm(axis))
    if angle < 1e-12 or norm < 1e-12:
        return np.zeros(3)
    return axis / norm * angle


def _rz(angle: float) -> NDArray[np.float64]:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def yaw_of(rotation: NDArray[np.float64]) -> float:
    """Yaw about the vertical (swing-twist: rotation = Rz(yaw) @ tilt)."""
    return math.atan2(rotation[1, 0] - rotation[0, 1], rotation[0, 0] + rotation[1, 1])


class ClosestReachable:
    """Find a reachable head pose close to an unreachable target."""

    def __init__(
        self,
        low: NDArray[np.float64],
        high: NDArray[np.float64],
        time_budget_s: float = 0.001,
        precision: float = 1.0 / 256.0,
        hint_window: float = 1.0 / 64.0,
        hint_max_age_s: float = 0.2,
    ) -> None:
        """Set the head motor limits (radians) and the search settings."""
        self.low = [float(v) for v in low]
        self.high = [float(v) for v in high]
        self.time_budget_s = time_budget_s
        self.precision = precision
        self.hint_window = hint_window
        self.hint_max_age_s = hint_max_age_s
        self._hints: dict[str, tuple[float, float]] = {}
        self.corrected = 0
        self.unresolved = 0
        self.budget_reached = 0
        self._last_log = -math.inf

    def reachable(self, joints: Joints) -> bool:
        """IK answered (no NaN) and the six head motors are within their limits."""
        stewart = [float(v) for v in joints[1:7]]
        return len(stewart) == 6 and all(
            low <= value <= high
            for low, value, high in zip(self.low, stewart, self.high)
        )

    def search(
        self, pose: Pose, solve: Callable[[Pose], Joints], body_yaw: float
    ) -> tuple[Joints, Pose] | None:
        """(joints, pose played) for the closest reachable pose, or None."""
        deadline = time.perf_counter() + self.time_budget_s
        found = self._search(pose, solve, body_yaw, deadline)
        if found is None:
            self.unresolved += 1
            return None
        self.corrected += 1
        now = time.monotonic()
        if now - self._last_log >= LOG_EVERY_S:
            self._last_log = now
            logger.info(
                "Head target out of reach: playing the closest reachable pose "
                "(%d corrections so far).",
                self.corrected,
            )
        return found

    def _search(
        self,
        pose: Pose,
        solve: Callable[[Pose], Joints],
        body_yaw: float,
        deadline: float,
    ) -> tuple[Joints, Pose] | None:
        rotation = pose[:3, :3]
        offsets = pose[:3, 3].copy()

        def with_offsets(s: float) -> Pose:
            candidate = pose.copy()
            candidate[:3, 3] = offsets * s
            return candidate

        if float(offsets @ offsets) > 0.0:
            found = self._furthest(with_offsets, solve, "offsets", deadline)
            if found is not None:
                return found

        yaw = yaw_of(rotation)
        upright = _rz(yaw)
        tilt = _rotation_vector(upright.T @ rotation)

        def with_tilt(s: float) -> Pose:
            candidate = np.eye(4)
            candidate[:3, :3] = upright @ _rodrigues(tilt * s)
            return candidate

        found = self._furthest(with_tilt, solve, "tilt", deadline)
        if found is not None:
            return found

        difference = (yaw - body_yaw + math.pi) % (2.0 * math.pi) - math.pi

        def with_yaw(s: float) -> Pose:
            candidate = np.eye(4)
            candidate[:3, :3] = _rz(body_yaw + difference * s)
            return candidate

        return self._furthest(with_yaw, solve, "yaw", deadline)

    def _furthest(
        self,
        make: Callable[[float], Pose],
        solve: Callable[[Pose], Joints],
        step: str,
        deadline: float,
    ) -> tuple[Joints, Pose] | None:
        """Largest s in [0, 1) with make(s) reachable, or None if make(0) is not."""

        def test(fraction: float) -> Joints | None:
            joints = solve(make(fraction))
            return joints if self.reachable(joints) else None

        low: float | None = None
        high = 1.0
        best: Joints | None = None
        hint = self._hints.get(step)
        if hint is not None and time.monotonic() - hint[1] <= self.hint_max_age_s:
            guess = hint[0]
            found = test(guess)
            if found is not None:
                low, best = guess, found
                above = guess + self.hint_window
                if above < 1.0:
                    found = test(above)
                    if found is not None:
                        low, best = above, found
                    else:
                        high = above
            else:
                high = guess
                below = guess - self.hint_window
                if below > 0.0:
                    found = test(below)
                    if found is not None:
                        low, best = below, found
                    else:
                        high = below
        if low is None:
            found = test(0.0)
            if found is None:
                return None
            low, best = 0.0, found
        while high - low > self.precision:
            if time.perf_counter() > deadline:
                self.budget_reached += 1
                break
            middle = (low + high) / 2.0
            found = test(middle)
            if found is not None:
                low, best = middle, found
            else:
                high = middle
        self._hints[step] = (low, time.monotonic())
        assert best is not None
        return best, make(low)
