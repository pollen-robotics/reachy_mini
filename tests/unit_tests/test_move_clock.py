"""Moves are timed with the monotonic clock, so a wall-clock jump can't cut them.

The robot has no real-time clock: its wall clock jumps when it syncs, often
during the first move after boot (a startup app's first dance was cut 4 s in).
"""

import time
from typing import Any

import pytest

from reachy_mini import reachy_mini as sdk
from reachy_mini.daemon.backend import abstract

DURATION_S = 0.2


class JumpingClock:
    """The time module, with a wall clock 5 minutes ahead after its first read."""

    def __init__(self) -> None:
        """Start before the jump."""
        self._reads = 0

    def time(self) -> float:
        """Return the wall clock, jumped after the first read."""
        self._reads += 1
        return time.time() + (300.0 if self._reads > 1 else 0.0)

    def __getattr__(self, name: str) -> Any:
        """Delegate everything else to the real time module."""
        return getattr(time, name)


class Move:
    """A silent move that records the times it is evaluated at."""

    duration = DURATION_S
    sound_path = None

    def __init__(self) -> None:
        """Start with no frames."""
        self.times: list[float] = []

    def evaluate(self, t: float) -> tuple[None, None, None]:
        """Record ``t``; command nothing."""
        self.times.append(t)
        return None, None, None


@pytest.mark.asyncio
async def test_a_daemon_move_survives_a_clock_jump(
    sim_backend: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """play_move and goto run their whole duration across the jump."""
    monkeypatch.setattr(abstract, "time", JumpingClock())
    move = Move()
    await sim_backend.play_move(move)
    assert max(move.times) > DURATION_S / 2

    start = time.monotonic()
    await sim_backend.goto_joint_positions(
        antennas_joint_positions=[0.0, 0.0], duration=DURATION_S
    )
    assert time.monotonic() - start >= DURATION_S


@pytest.mark.asyncio
async def test_an_sdk_move_survives_a_clock_jump(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The SDK's own play loop runs its whole duration across the jump."""
    monkeypatch.setattr(sdk, "time", JumpingClock())
    robot = sdk.ReachyMini.__new__(sdk.ReachyMini)
    move = Move()
    await robot.async_play_move(move, sound=False)  # type: ignore[arg-type]
    assert max(move.times) > DURATION_S / 2
