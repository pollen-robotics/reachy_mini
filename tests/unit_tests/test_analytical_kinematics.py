from reachy_mini.kinematics import AnalyticalKinematics
import numpy as np
import pytest

from reachy_mini.utils import create_head_pose

def test_analytical_kinematics():
    ak = AnalyticalKinematics()
    pose = np.eye(4)
    sol = ak.ik(pose)
    assert sol is not None, "IK solution should be found"
    fk_pose = ak.fk(sol, no_iterations=10)
    assert np.allclose(fk_pose, pose, atol=1e-2), "FK should match the original pose"
    
def test_analytical_kinematics_with_yaw():
    ak = AnalyticalKinematics()
    pose = np.eye(4)
    body_yaw = np.pi / 4  # 45 degrees
    sol = ak.ik(pose, body_yaw=body_yaw)
    assert sol is not None, "IK solution should be found with body yaw"
    fk_pose = ak.fk(sol, no_iterations=10)
    assert np.allclose(fk_pose, pose, atol=1e-2), "FK should match the original pose with body yaw"

def test_automatic_body_yaw_wraps_head_yaw_near_pi():
    """Crossing +/-180 deg must not flip the body to the opposite side (#1640)."""
    ak = AnalyticalKinematics(automatic_body_yaw=True)
    body_yaw = np.deg2rad(134)
    for head_yaw in (179.9, 180.1, 190.0):
        sol = ak.ik(create_head_pose(yaw=head_yaw, degrees=True), body_yaw=body_yaw)
        assert np.rad2deg(sol[0]) == pytest.approx(134.0, abs=1e-6), (
            f"head yaw {head_yaw} deg moved the body to {np.rad2deg(sol[0])} deg"
        )

    # The relative limit still applies: 66 deg away from the body is clamped
    # to 65 deg, so the body follows by 1 deg instead of staying put.
    sol = ak.ik(create_head_pose(yaw=200.0, degrees=True), body_yaw=body_yaw)
    assert np.rad2deg(sol[0]) == pytest.approx(135.0, abs=1e-6)


def test_automatic_body_yaw_wraps_head_yaw_near_minus_pi():
    """Crossing -180 deg in the other direction must stay continuous too."""
    ak = AnalyticalKinematics(automatic_body_yaw=True)
    body_yaw = np.deg2rad(-134)
    sol = ak.ik(create_head_pose(yaw=-180.1, degrees=True), body_yaw=body_yaw)
    assert np.rad2deg(sol[0]) == pytest.approx(-134.0, abs=1e-6)
