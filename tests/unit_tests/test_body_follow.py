"""Unit tests for the body following the head during face tracking."""

import math
from typing import Callable

import numpy as np
import pytest

from reachy_mini.daemon.backend import abstract
from reachy_mini.daemon.backend.body_follow import BodyFollow, BodyFollowSettings
from reachy_mini.daemon.backend.mockup_sim.backend import MockupSimBackend
from reachy_mini.daemon.commands import CommandServer
from reachy_mini.io.protocol import MotorControlMode, SetHeadTrackingCmd

DEG = math.pi / 180.0
TICK = 0.02


def _run(
    follow: BodyFollow,
    head: Callable[[float], float],
    t0: float,
    t1: float,
    following: bool = True,
    motors_on: bool = True,
) -> list[tuple[float, float]]:
    out = []
    t = t0
    while t < t1 + 1e-9:
        out.append((t, follow.step(t, head(t), following, motors_on)))
        t = round(t + TICK, 6)
    return out


# ----------------------------------------------------------------- the logic


def test_discomfort_turn_waits_then_faces_the_head() -> None:
    """Head steady 25 deg to one side: after the delay, one calm turn to face it."""
    follow = BodyFollow()
    trace = _run(follow, lambda t: 25 * DEG, 0.0, 4.0)
    start = next(t for t, off in trace if off > 0.0)
    assert 1.48 <= start < 1.6  # 1.5 s by default
    assert trace[-1][1] == pytest.approx(25 * DEG, abs=1e-6)
    steps = [b - a for (_, a), (_, b) in zip(trace, trace[1:])]
    assert max(steps) < 0.7 * DEG  # smooth: min-jerk over 1.5 s


def test_small_head_turns_leave_the_body_still() -> None:
    """Within the discomfort angle, the head alone faces the person."""
    follow = BodyFollow()
    trace = _run(follow, lambda t: 12 * DEG, 0.0, 5.0)
    assert all(off == 0.0 for _, off in trace)


def test_pain_border_makes_the_body_follow_at_once() -> None:
    """Head swings 70 deg away: the body follows at once, keeping it within 38 deg."""
    follow = BodyFollow()
    _run(follow, lambda t: 0.0, 0.0, 0.1)  # following normally, head in front
    trace = _run(follow, lambda t: 70 * DEG, 0.12, 0.2)
    assert trace[0][1] == pytest.approx(32 * DEG)
    assert 70 * DEG - trace[-1][1] <= 38 * DEG + 1e-9


def test_the_first_action_after_a_restart_is_calm() -> None:
    """Resuming with the head far away: a calm turn, not a snap."""
    follow = BodyFollow()
    trace = _run(follow, lambda t: 70 * DEG, 0.0, 2.0)
    assert trace[0][1] < 1 * DEG  # no snap
    assert trace[-1][1] == pytest.approx(32 * DEG, abs=1e-6)
    steps = [b - a for (_, a), (_, b) in zip(trace, trace[1:])]
    assert max(steps) < 0.9 * DEG


def test_hold_keeps_the_body_where_it_is() -> None:
    """While held (tracking paused, a command running) the body does not turn."""
    follow = BodyFollow()
    _run(follow, lambda t: 25 * DEG, 0.0, 4.0)
    for t in (4.02, 5.0, 8.0):
        assert follow.hold(t) == pytest.approx(25 * DEG, abs=1e-6)


def test_no_turn_towards_a_side_the_head_is_leaving() -> None:
    """A quick visit to one side and back does not turn the body that way."""
    follow = BodyFollow()

    def head(t: float) -> float:
        if t < 1.4:
            return 25 * DEG * min(t / 0.2, 1.0)
        return 25 * DEG - 42 * DEG * min((t - 1.4) / 0.4, 1.0)  # back to -17

    trace = _run(follow, head, 0.0, 2.0)
    assert max(off for _, off in trace) <= 0.0


def test_the_delay_is_a_setting() -> None:
    """A longer discomfort delay makes the body wait longer."""
    follow = BodyFollow(BodyFollowSettings(discomfort_delay_s=2.0))
    trace = _run(follow, lambda t: 25 * DEG, 0.0, 5.0)
    start = next(t for t, off in trace if off > 0.0)
    assert 1.98 <= start < 2.1


def test_stopping_eases_back_and_motors_off_release_at_once() -> None:
    """Following off: calm return to 0. Motors off: 0 at once."""
    follow = BodyFollow()
    _run(follow, lambda t: 25 * DEG, 0.0, 4.0)
    halfway = follow.step(4.0 + 0.75, 25 * DEG, following=False, motors_on=True)
    assert 5 * DEG < halfway < 25 * DEG  # easing, not a jump
    assert follow.step(4.75 + 1.5, 25 * DEG, False, True) == pytest.approx(0.0)
    _run(follow, lambda t: 25 * DEG, 10.0, 14.0)
    assert follow.step(14.02, 25 * DEG, True, motors_on=False) == 0.0


# --------------------------------------------------------------- the daemon


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class _BodySpy:
    """Kinematics spy that records the body yaw sent to IK."""

    def __init__(self) -> None:
        self.body_yaw: float | None = None

    def ik(self, pose: np.ndarray, body_yaw: float = 0.0) -> np.ndarray:
        self.body_yaw = body_yaw
        return np.zeros(7, dtype=np.float64)


def _backend(monkeypatch: pytest.MonkeyPatch) -> tuple[MockupSimBackend, _Clock]:
    backend = MockupSimBackend(use_audio=False)
    backend.current_head_pose = np.eye(4, dtype=np.float64)
    backend.set_motor_control_mode(MotorControlMode.Enabled)
    clock = _Clock()
    monkeypatch.setattr(abstract.time, "monotonic", clock)
    return backend, clock


def test_the_option_is_set_by_the_tracking_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """follow_with_body travels with the command; None keeps the choice."""
    backend, _ = _backend(monkeypatch)
    backend._media_server = None  # no camera: tracking itself is unavailable
    server = CommandServer(backend)
    assert backend._body_follow_enabled is False
    server.process_command(
        SetHeadTrackingCmd(enabled=True, follow_with_body=True), send_response=print
    )
    assert backend._body_follow_enabled is True
    server.process_command(SetHeadTrackingCmd(enabled=True), send_response=print)
    assert backend._body_follow_enabled is True
    server.process_command(
        SetHeadTrackingCmd(enabled=True, follow_with_body=False), send_response=print
    )
    assert backend._body_follow_enabled is False


def test_the_body_offset_reaches_ik(monkeypatch: pytest.MonkeyPatch) -> None:
    """With the option on, the body yaw sent to IK catches up with the aim."""
    backend, clock = _backend(monkeypatch)
    spy = _BodySpy()
    backend.head_kinematics = spy
    backend._tracking_enabled = True
    backend._body_follow_enabled = True
    backend._tracking_aim_rpy = (0.0, 0.0, 30 * DEG)
    for _ in range(int(4.0 / TICK)):
        clock.now += TICK
        backend.step_body_follow()
        backend.update_target_head_joints_from_ik(np.eye(4), 0.0)
    assert spy.body_yaw == pytest.approx(30 * DEG, abs=1e-6)


def test_the_option_off_keeps_the_clients_body_yaw(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Off by default: the body yaw is exactly what the client asks for."""
    backend, clock = _backend(monkeypatch)
    spy = _BodySpy()
    backend.head_kinematics = spy
    backend._tracking_enabled = True
    backend._tracking_aim_rpy = (0.0, 0.0, 30 * DEG)
    for _ in range(int(4.0 / TICK)):
        clock.now += TICK
        backend.step_body_follow()
        backend.update_target_head_joints_from_ik(np.eye(4), 0.1)
    assert spy.body_yaw == pytest.approx(0.1)


def test_return_to_front_after_a_loss_is_slower_while_the_body_follows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The face-loss return is capped at 40 deg/s with the option on."""
    yaws = {}
    for follow in (False, True):
        backend, clock = _backend(monkeypatch)
        backend._tracking_enabled = True
        backend._body_follow_enabled = follow
        backend._tracking_aim_rpy = (0.0, 0.0, 60 * DEG)
        backend._tracking_target_rpy = (0.0, 0.0, 60 * DEG)
        backend._last_face_seen = clock.now - 3.0  # lost for longer than the timeout
        for _ in range(int(0.5 / TICK)):
            clock.now += TICK
            backend.step_head_tracking()
        assert backend._tracking_aim_rpy is not None
        yaws[follow] = backend._tracking_aim_rpy[2]
    assert 60 * DEG - yaws[True] <= 40 * DEG * 0.5 + 1e-6
    assert yaws[False] < yaws[True]  # the stock return is faster


def test_a_move_takes_the_body_where_it_is(monkeypatch: pytest.MonkeyPatch) -> None:
    """When a move starts, the offset is folded in: the body does not jump."""
    backend, _ = _backend(monkeypatch)
    spy = _BodySpy()
    backend.head_kinematics = spy
    backend._body_follow_offset = 20 * DEG
    backend.target_body_yaw = 5 * DEG
    backend.update_target_head_joints_from_ik(np.eye(4))
    before = spy.body_yaw
    assert backend._try_start_move()
    try:
        assert backend._body_follow_offset == 0.0
        backend.update_target_head_joints_from_ik(np.eye(4))
        assert spy.body_yaw == pytest.approx(before)  # same commanded body
    finally:
        backend._end_move()


def test_no_body_following_while_a_move_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    """During a move the body is the move's; following resumes calmly after."""
    backend, clock = _backend(monkeypatch)
    backend._tracking_enabled = True
    backend._body_follow_enabled = True
    backend._tracking_aim_rpy = (0.0, 0.0, 70 * DEG)  # beyond the pain border
    assert backend._try_start_move()
    try:
        for _ in range(int(3.0 / TICK)):
            clock.now += TICK
            backend.step_body_follow()
        assert backend._body_follow_offset == 0.0
    finally:
        backend._end_move()
    for _ in range(int(1.4 / TICK)):  # quiet period after the move
        clock.now += TICK
        backend.step_body_follow()
    assert backend._body_follow_offset == 0.0
    for _ in range(int(2.0 / TICK)):  # then a calm turn
        clock.now += TICK
        backend.step_body_follow()
    assert backend._body_follow_offset == pytest.approx(32 * DEG, abs=1e-6)


def _follow_for(backend: MockupSimBackend, clock: _Clock, seconds: float) -> None:
    for _ in range(int(seconds / TICK)):
        clock.now += TICK
        backend.step_body_follow()


def test_a_client_body_command_applies_as_sent(monkeypatch: pytest.MonkeyPatch) -> None:
    """The client moving its body target stops following: nothing is added."""
    backend, clock = _backend(monkeypatch)
    spy = _BodySpy()
    backend.head_kinematics = spy
    backend._tracking_enabled = True
    backend._body_follow_enabled = True
    backend._tracking_aim_rpy = (0.0, 0.0, 30 * DEG)
    backend.target_body_yaw = 0.0
    _follow_for(backend, clock, 4.0)
    assert backend._body_follow_offset == pytest.approx(30 * DEG, abs=1e-6)
    backend.target_body_yaw = 120 * DEG  # "body next to the head"
    clock.now += TICK
    backend.step_body_follow()
    backend.update_target_head_joints_from_ik(np.eye(4))
    assert spy.body_yaw == pytest.approx(120 * DEG)
    _follow_for(backend, clock, 1.0)  # still within the quiet period
    assert backend._body_follow_offset == 0.0


def test_a_constant_client_body_target_does_not_stop_following(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An app re-sending the same body target (100 Hz) is not a command."""
    backend, clock = _backend(monkeypatch)
    backend._tracking_enabled = True
    backend._body_follow_enabled = True
    backend._tracking_aim_rpy = (0.0, 0.0, 30 * DEG)
    backend.target_body_yaw = 0.0
    for _ in range(int(4.0 / TICK)):
        clock.now += TICK
        backend.target_body_yaw = 0.0  # re-sent, unchanged
        backend.step_body_follow()
    assert backend._body_follow_offset == pytest.approx(30 * DEG, abs=1e-6)


def test_a_tracking_pause_holds_the_body(monkeypatch: pytest.MonkeyPatch) -> None:
    """Paused tracking (an app speaking): the body neither turns nor returns."""
    backend, clock = _backend(monkeypatch)
    backend._tracking_enabled = True
    backend._body_follow_enabled = True
    backend._tracking_aim_rpy = (0.0, 0.0, 30 * DEG)
    _follow_for(backend, clock, 4.0)
    backend._tracking_requested_weight = 0.0
    backend._tracking_aim_rpy = (0.0, 0.0, 60 * DEG)
    _follow_for(backend, clock, 3.0)
    assert backend._body_follow_offset == pytest.approx(30 * DEG, abs=1e-6)


def test_goto_starts_from_the_measured_body(monkeypatch: pytest.MonkeyPatch) -> None:
    """goto_target is unchanged: it starts where the body really is."""
    backend, _ = _backend(monkeypatch)
    backend._body_follow_offset = 20 * DEG
    monkeypatch.setattr(backend, "get_present_body_yaw", lambda: 25 * DEG)
    captured = {}

    class SpyGoto:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)

    async def no_play(move: object, **_: object) -> None:
        return None

    monkeypatch.setattr(abstract, "GotoMove", SpyGoto)
    monkeypatch.setattr(backend, "play_move", no_play)
    import asyncio

    asyncio.run(backend.goto_target(head=np.eye(4), body_yaw=0.0))
    assert captured["start_body_yaw"] == pytest.approx(25 * DEG)
