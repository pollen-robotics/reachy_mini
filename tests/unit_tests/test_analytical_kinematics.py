"""Regression tests for the analytical head kinematics."""

import numpy as np
import pytest

from reachy_mini.kinematics import AnalyticalKinematics
from reachy_mini.utils.rotation import Rotation


def test_analytical_kinematics():
    """Round-trip the neutral head pose."""
    ak = AnalyticalKinematics()
    pose = np.eye(4)
    sol = ak.ik(pose)
    assert sol is not None, "IK solution should be found"
    fk_pose = ak.fk(sol, no_iterations=10)
    assert np.allclose(fk_pose, pose, atol=1e-2), "FK should match the original pose"


def test_analytical_kinematics_with_yaw():
    """Keep the world pose fixed when the body turns."""
    ak = AnalyticalKinematics()
    pose = np.eye(4)
    body_yaw = np.pi / 4  # 45 degrees
    sol = ak.ik(pose, body_yaw=body_yaw)
    assert sol is not None, "IK solution should be found with body yaw"
    fk_pose = ak.fk(sol, no_iterations=10)
    assert np.allclose(fk_pose, pose, atol=1e-2), (
        "FK should match the original pose with body yaw"
    )


@pytest.mark.parametrize(
    ("body_yaw", "relative_yaw", "z", "initial_yaw", "initial_z"),
    [
        (0, 0, 0, 180, -0.056),  # upright but facing backwards
        (0, 0, -0.015, 0, -0.163),  # upright but below the motors
        (0, 45, 0, 180, -0.056),  # upright but not yet converged
        (150, 65, 0, 180, -0.056),
        (-150, -65, 0, -180, -0.056),
    ],
)
def test_fk_recovers_from_wrong_assembly(
    body_yaw, relative_yaw, z, initial_yaw, initial_z
):
    """Recover on the first frame and remain on the same solution."""
    ak = AnalyticalKinematics(automatic_body_yaw=False)
    target = np.eye(4)
    target[:3, :3] = Rotation.from_euler(
        "z", body_yaw + relative_yaw, degrees=True
    ).as_matrix()
    target[2, 3] = z
    angles = ak.ik(target, body_yaw=np.deg2rad(body_yaw))

    # Reproduce a bad warm start without depending on a particular trajectory.
    seed = np.eye(4)
    seed[:3, :3] = Rotation.from_euler("z", initial_yaw, degrees=True).as_matrix()
    seed[2, 3] = ak.head_z_offset + initial_z
    ak.kin.reset_forward_kinematics(seed.tolist())

    np.testing.assert_allclose(ak.fk(angles), target, atol=1e-4)
    np.testing.assert_allclose(ak.fk(angles), target, atol=1e-4)


def test_fk_reports_invalid_frame_and_recovers(caplog):
    """Hold the last valid pose only when one is available."""
    ak = AnalyticalKinematics(automatic_body_yaw=False)
    beyond_limit = np.eye(4)
    beyond_limit[:3, :3] = Rotation.from_euler("z", 85, degrees=True).as_matrix()
    invalid = ak.ik(beyond_limit)
    with pytest.raises(RuntimeError, match="No physically plausible"):
        ak.fk(invalid)

    target = np.eye(4)
    target[:3, :3] = Rotation.from_euler("z", 150, degrees=True).as_matrix()
    target[0, 3] = 0.005
    valid = ak.ik(target, body_yaw=np.deg2rad(120))
    expected = ak.fk(valid, no_iterations=20)
    assert ak.last_fk_valid
    held = ak.fk(invalid)
    assert not ak.last_fk_valid
    np.testing.assert_array_equal(held, expected)
    # Callers can modify the returned matrix without changing the saved pose.
    held[2, 3] = 1
    np.testing.assert_array_equal(ak.fk(invalid), expected)
    assert caplog.text.count("keeping the last head pose") == 1

    # The solver should still be warm in the correct body frame.
    np.testing.assert_allclose(ak.fk(valid, no_iterations=1), expected, atol=1e-8)
    assert ak.last_fk_valid
