"""Tests for the look-at geometry shared by the SDK and the daemon's face tracking."""

import numpy as np
import pytest

from reachy_mini.utils.rotation import Rotation as R
from reachy_mini.vision.look_at import look_at_world_pose


@pytest.mark.parametrize("yaw_deg", [0.0, 90.0, 120.0, 150.0, -90.0])
def test_look_at_world_pose_aims_at_the_point_without_roll(yaw_deg: float) -> None:
    """A face 25 deg up off to the side is aimed at with yaw and pitch only.

    A shortest-arc rotation from +X rolls the head -25 deg at yaw 90, -42 at
    120 and -79 at 150 for this face.
    """
    elevation = np.deg2rad(25.0)
    yaw = np.deg2rad(yaw_deg)
    ray = np.array(
        [
            np.cos(elevation) * np.cos(yaw),
            np.cos(elevation) * np.sin(yaw),
            np.sin(elevation),
        ]
    )

    pose = look_at_world_pose(*(2.0 * ray))

    np.testing.assert_allclose(pose[:3, 0], ray, atol=1e-9)
    roll, pitch, yaw_out = R.from_matrix(pose[:3, :3]).as_euler("xyz")
    assert roll == pytest.approx(0.0, abs=1e-9)
    assert pitch == pytest.approx(-elevation)
    assert yaw_out == pytest.approx(yaw)


def test_look_at_world_pose_behind_stays_upright() -> None:
    """A point straight behind turns the head around, not upside down."""
    pose = look_at_world_pose(-1.0, 0.0, 0.0)

    np.testing.assert_allclose(pose[:3, 0], [-1.0, 0.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(pose[:3, 2], [0.0, 0.0, 1.0], atol=1e-9)
