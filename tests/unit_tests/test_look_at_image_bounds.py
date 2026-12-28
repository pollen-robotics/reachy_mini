"""Pixel bounds for the SDK image targeting method."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from reachy_mini.reachy_mini import ReachyMini


@pytest.fixture
def robot() -> ReachyMini:
    """Build an SDK instance with a calibrated camera and no robot connection."""
    mini = ReachyMini.__new__(ReachyMini)
    mini.client = MagicMock()
    mini.media_manager = SimpleNamespace(
        camera=SimpleNamespace(
            resolution=(640, 480),
            camera_specs=object(),
            K=np.array([[500.0, 0, 320.0], [0, 500.0, 240.0], [0, 0, 1]]),
            D=np.zeros(5),
        )
    )
    mini.T_head_cam = np.eye(4)
    mini.get_current_head_pose = MagicMock(return_value=np.eye(4))
    mini.goto_target = MagicMock()
    mini.set_target = MagicMock()
    return mini


@pytest.mark.parametrize("u,v", [(0, 0), (0, 240), (320, 0), (639, 479)])
def test_edge_pixels_are_valid(robot: ReachyMini, u: int, v: int) -> None:
    """Zero and the last pixel are valid with movement disabled."""
    pose = robot.look_at_image(u, v, perform_movement=False)
    assert pose.shape == (4, 4)
    assert np.isfinite(pose).all()
    robot.goto_target.assert_not_called()
    robot.set_target.assert_not_called()


@pytest.mark.parametrize("u,v", [(-1, 240), (640, 240), (320, -1), (320, 480)])
def test_out_of_bounds_pixels_are_rejected(robot: ReachyMini, u: int, v: int) -> None:
    """Negative coordinates and dimensions themselves lie outside the frame."""
    with pytest.raises(AssertionError):
        robot.look_at_image(u, v, perform_movement=False)
