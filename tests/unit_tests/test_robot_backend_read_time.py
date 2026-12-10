"""Tests for the robot backend's joint read time."""

from types import SimpleNamespace

import pytest

from reachy_mini.daemon.backend.robot.backend import RobotBackend


def test_read_stamp_converts_to_monotonic_time() -> None:
    """A wall-clock read stamp 12 ms old maps to 12 ms before monotonic now."""
    assert RobotBackend._position_read_monotonic(
        1000.000, 1000.012, 50.0
    ) == pytest.approx(49.988)


@pytest.mark.parametrize("stamp", [None, 1000.020, 999.0])
def test_missing_future_or_stale_read_stamp_is_rejected(stamp: float | None) -> None:
    """No stamp, a stamp in the future or one older than 0.1 s gives no time."""
    assert RobotBackend._position_read_monotonic(stamp, 1000.0, 50.0) is None


def test_read_joint_positions_returns_the_read_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Joint positions come with their read time; the old accessor is unchanged."""
    import reachy_mini.daemon.backend.robot.backend as robot_backend

    backend = object.__new__(RobotBackend)
    backend.c = SimpleNamespace(
        get_last_position=lambda: SimpleNamespace(
            body_yaw=0.1,
            stewart=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            antennas=[0.2, 0.3],
            timestamp=500.0,
        )
    )
    monkeypatch.setattr(robot_backend.time, "time", lambda: 500.005)
    monkeypatch.setattr(robot_backend.time, "monotonic", lambda: 20.0)

    head, antennas, read_time = backend._read_joint_positions()

    assert head == [0.1, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    assert antennas == [0.2, 0.3]
    assert read_time == pytest.approx(19.995)
    assert backend.get_all_joint_positions() == (head, antennas)
