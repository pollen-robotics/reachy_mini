"""A late motion tick must finish a goto without extrapolating its trajectory."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from reachy_mini.daemon.backend import abstract
from reachy_mini.daemon.backend.mockup_sim.backend import MockupSimBackend
from reachy_mini.motion.recorded_move import RecordedMove
from reachy_mini.utils.interpolation import InterpolationTechnique


@pytest.fixture
def late_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cross a one-second deadline between reads, without changing asyncio's clock."""
    read = Mock(side_effect=[0.0, 0.999, 1.001, 1.02])
    monkeypatch.setattr(abstract, "time", SimpleNamespace(time=read, monotonic=read))


@pytest.mark.asyncio
async def test_goto_late_tick(sim_backend: MockupSimBackend, late_clock: None) -> None:
    """The target pose is still commanded when the last tick arrives late."""
    head = np.eye(4)
    head[2, 3] = 0.01
    await sim_backend.goto_target(head=head, duration=1.0)
    np.testing.assert_allclose(sim_backend.target_head_pose, head, rtol=0, atol=1e-12)


@pytest.mark.asyncio
async def test_joint_goto_late_tick(
    sim_backend: MockupSimBackend, late_clock: None
) -> None:
    """Joint-space gotos also reach their endpoint."""
    target = [0.1, -0.1]
    await sim_backend.goto_joint_positions(
        antennas_joint_positions=target, duration=1.0
    )
    np.testing.assert_allclose(
        sim_backend.target_antenna_joint_positions, target, rtol=0, atol=1e-12
    )


@pytest.mark.asyncio
async def test_recorded_move_stays_before_end(
    sim_backend: MockupSimBackend, late_clock: None
) -> None:
    """RecordedMove rejects evaluation at or beyond its last sample."""
    sample = {"head": np.eye(4).tolist(), "antennas": [0.1, -0.1]}
    move = RecordedMove(
        {"description": "hold", "time": [0.0, 1.0], "set_target_data": [sample, sample]}
    )
    await sim_backend.play_move(move)
    np.testing.assert_allclose(
        sim_backend.target_antenna_joint_positions, sample["antennas"]
    )


@pytest.mark.asyncio
async def test_stop_before_last_tick(
    sim_backend: MockupSimBackend, late_clock: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stop after the penultimate command takes precedence over the final pose."""
    angles = []

    def stop_on_update(yaw: float) -> None:
        angles.append(yaw)
        sim_backend._stop_move_requested = True

    monkeypatch.setattr(sim_backend, "set_target_body_yaw", stop_on_update)
    await sim_backend.goto_target(
        body_yaw=1.0, duration=1.0, method=InterpolationTechnique.LINEAR
    )
    assert angles == pytest.approx([0.999])
