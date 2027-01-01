"""AnalyticalKinematics plays the closest reachable head pose when a target is out of reach."""

import math
import re
import time
from importlib.resources import files

import numpy as np
import pytest

import reachy_mini
from reachy_mini.kinematics import AnalyticalKinematics, closest_reachable
from reachy_mini.kinematics.closest_reachable import ClosestReachable, yaw_of
from reachy_mini.utils import create_head_pose


@pytest.fixture
def kin() -> AnalyticalKinematics:
    """Return the default engine, closest reachable on."""
    return AnalyticalKinematics()


@pytest.fixture
def stock() -> AnalyticalKinematics:
    """Return the engine with the option off, as before this change."""
    return AnalyticalKinematics(closest_reachable=False)


def angle_between(a: np.ndarray, b: np.ndarray) -> float:
    """Return the angle between two head orientations, in degrees."""
    r = a[:3, :3].T @ b[:3, :3]
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(r) - 1.0) / 2.0))))


def test_limits_match_the_simulation_model(kin: AnalyticalKinematics) -> None:
    """The motor limits read from hardware_config.yaml agree with the MuJoCo model."""
    model = (
        files(reachy_mini)
        .joinpath("descriptions/reachy_mini/mjcf/reachy_mini.xml")
        .read_text()
    )
    assert kin.closest_reachable is not None
    for index in range(6):
        match = re.search(
            rf'name="stewart_{index + 1}" type="hinge" range="([-\d.eE+]+) ([-\d.eE+]+)"',
            model,
        )
        assert match is not None
        assert kin.closest_reachable.low[index] == pytest.approx(
            float(match.group(1)), abs=math.radians(0.5)
        )
        assert kin.closest_reachable.high[index] == pytest.approx(
            float(match.group(2)), abs=math.radians(0.5)
        )


@pytest.mark.parametrize(
    "pose",
    [
        create_head_pose(),
        create_head_pose(z=10, roll=10, mm=True, degrees=True),
        create_head_pose(pitch=-20, yaw=30, degrees=True),
    ],
)
def test_reachable_target_is_unchanged(
    kin: AnalyticalKinematics, stock: AnalyticalKinematics, pose: np.ndarray
) -> None:
    """A reachable target gives exactly the same joints as before."""
    assert np.array_equal(kin.ik(pose), stock.ik(pose))
    assert kin.closest_reachable is not None and kin.closest_reachable.corrected == 0


def test_head_raised_and_tilted_keeps_the_tilt(
    kin: AnalyticalKinematics, stock: AnalyticalKinematics
) -> None:
    """Like cheerful1: 20 mm up with a 24 degree roll. The head is lowered, the roll kept."""
    pose = create_head_pose(z=20, roll=24, mm=True, degrees=True)
    assert kin.closest_reachable is not None
    assert not kin.closest_reachable.reachable(stock.ik(pose))
    joints = kin.ik(pose)
    assert kin.closest_reachable.reachable(joints)
    played = kin.fk(joints, no_iterations=10)
    assert angle_between(played, pose) < 0.5
    assert 0.0 < played[2, 3] < pose[2, 3]


def test_tilt_beyond_reach_is_reduced_in_the_same_direction(
    kin: AnalyticalKinematics,
) -> None:
    """A 70 degree pitch is played as the largest pitch in reach, with no yaw added."""
    pose = create_head_pose(pitch=70, degrees=True)
    joints = kin.ik(pose)
    assert kin.closest_reachable is not None and kin.closest_reachable.reachable(joints)
    played = kin.fk(joints, no_iterations=10)
    pitch = math.degrees(math.atan2(-played[2, 0], played[2, 2]))
    assert 40.0 < pitch < 70.0
    assert abs(math.degrees(yaw_of(played[:3, :3]))) < 1.0


def test_option_off_keeps_the_previous_behaviour(stock: AnalyticalKinematics) -> None:
    """With the option off, an unreachable target still gives NaN or joints past a limit."""
    joints = stock.ik(create_head_pose(pitch=70, degrees=True))
    assert stock.closest_reachable is None
    assert np.any(np.isnan(joints)) or not ClosestReachable(*_limits()).reachable(
        joints
    )


def _limits() -> tuple[np.ndarray, np.ndarray]:
    """Return the head motor limits from the package's hardware_config.yaml."""
    from reachy_mini.kinematics.closest_reachable import head_motor_limits

    return head_motor_limits(
        str(files(reachy_mini).joinpath("assets/config/hardware_config.yaml"))
    )


def test_nothing_reachable_returns_none() -> None:
    """If even the neutral pose fails, the search gives up and the IK result stays as it was."""
    search = ClosestReachable(*_limits())
    nan = np.full(7, np.nan)
    assert search.search(create_head_pose(z=20, mm=True), lambda _: nan, 0.0) is None
    assert search.unresolved == 1


def test_time_budget_returns_the_best_reachable_pose_so_far(
    kin: AnalyticalKinematics, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A slow solve hits the budget: fewer solves, and the answer is still reachable.

    A simulated clock advances 0.4 ms per solve, so the result does not depend on
    the speed of the machine running the test.
    """
    assert kin.closest_reachable is not None
    pose = create_head_pose(z=20, roll=24, mm=True, degrees=True)
    clock = [0.0]
    solves = [0]
    solve = kin._solve

    def slow(candidate: np.ndarray, body_yaw: float) -> np.ndarray:
        clock[0] += 0.0004
        solves[0] += 1
        return solve(candidate, body_yaw)

    monkeypatch.setattr(closest_reachable.time, "perf_counter", lambda: clock[0])
    kin._solve = slow  # type: ignore[method-assign]
    kin.closest_reachable.time_budget_s = 1e9
    kin.ik(pose)
    unlimited = solves[0]

    kin.closest_reachable._hints.clear()
    kin.closest_reachable.time_budget_s = 0.001
    solves[0] = 0
    joints = kin.ik(pose)
    assert kin.closest_reachable.reachable(joints)
    assert kin.closest_reachable.budget_reached == 1
    assert solves[0] < unlimited
    assert (
        solves[0] <= 5
    )  # the first stock solve, then the budget (1 ms at 0.4 ms each)


def test_a_smooth_move_stays_smooth(kin: AnalyticalKinematics) -> None:
    """A roll sweep at 20 mm, 50 frames a second: no motor steps more than 1 degree."""
    previous = None
    largest = 0.0
    for roll in np.linspace(0.0, 30.0, 150):
        joints = kin.ik(create_head_pose(z=20, roll=float(roll), mm=True, degrees=True))
        assert kin.closest_reachable is not None and kin.closest_reachable.reachable(
            joints
        )
        if previous is not None:
            largest = max(
                largest, float(np.max(np.abs(np.degrees(joints[1:] - previous[1:]))))
            )
        previous = joints
        time.sleep(0.001)
    assert largest < 1.0


def test_correction_is_fast(kin: AnalyticalKinematics) -> None:
    """A correction takes well under one control-loop period (20 ms), even on a slow machine."""
    pose = create_head_pose(z=20, roll=24, mm=True, degrees=True)
    kin.ik(pose)
    started = time.perf_counter()
    for _ in range(50):
        kin.ik(pose)
    assert (time.perf_counter() - started) / 50 < 0.01


def test_answer_past_a_motor_limit_is_corrected(
    kin: AnalyticalKinematics, stock: AnalyticalKinematics
) -> None:
    """The IK answers, but one head motor would pass its upper limit."""
    pose = create_head_pose(roll=40, pitch=40, degrees=True)
    raw = stock.ik(pose)
    assert kin.closest_reachable is not None
    assert np.all(np.isfinite(raw)) and np.any(raw[1:] > kin.closest_reachable.high)
    joints = kin.ik(pose)
    assert np.all(joints[1:] <= kin.closest_reachable.high)
    assert np.all(joints[1:] >= kin.closest_reachable.low)
