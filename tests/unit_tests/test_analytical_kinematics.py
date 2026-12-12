from reachy_mini.kinematics import AnalyticalKinematics
from reachy_mini.utils import create_head_pose
import numpy as np
import pytest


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
    assert np.allclose(fk_pose, pose, atol=1e-2), (
        "FK should match the original pose with body yaw"
    )


# Issue #1640: with automatic body yaw, the head yaw is read as a continuous
# value (the turn nearest the last request), with a hard limit at +-225 deg.
@pytest.mark.parametrize(
    "head_deg, body_deg, expected_deg",
    [
        (180.1, 134.0, 134.0),  # the issue: was a body jump to -115 deg
        (-180.1, -134.0, -134.0),
        (200.0, 134.0, 135.0),  # 65 deg relative limit: body follows the head
        (0.0, 134.0, 65.0),  # relative limit still applies
        (200.0, 200.0, 160.0),  # body limit still applies
    ],
)
def test_first_request_reads_the_head_yaw_near_the_body(
    head_deg, body_deg, expected_deg
):
    ak = AnalyticalKinematics(automatic_body_yaw=True)
    sol = ak.ik(
        create_head_pose(yaw=head_deg, degrees=True), body_yaw=np.deg2rad(body_deg)
    )
    assert np.rad2deg(sol[0]) == pytest.approx(expected_deg, abs=1e-6)


def test_unchanged_when_no_wrap_needed():
    # Where |body - head| < 180 deg the old Rust safe IK was right: same answer.
    ak = AnalyticalKinematics(automatic_body_yaw=True)
    rng = np.random.default_rng(0)
    for _ in range(300):
        roll, pitch = rng.uniform(-20, 20, 2)
        head = rng.uniform(-179, 179)
        body = head + rng.uniform(-170, 170)
        pose = create_head_pose(
            z=rng.uniform(-0.01, 0.01), roll=roll, pitch=pitch, yaw=head, degrees=True
        )
        _pose = pose.copy()
        _pose[2, 3] += ak.head_z_offset
        ref = ak.kin.inverse_kinematics_safe(
            _pose.tolist(),
            body_yaw=np.deg2rad(body),
            max_relative_yaw=np.deg2rad(65),
            max_body_yaw=np.deg2rad(160),
        )
        ak.head_yaw = None  # a first request
        sol = ak.ik(pose, body_yaw=np.deg2rad(body))
        assert np.allclose(sol, ref, atol=1e-9, equal_nan=True)


def _commanded_bodies(ak, heads_deg, bodies_deg):
    """Feed a set_target stream; a refused pose (NaN) leaves the last body commanded, as the backend does."""
    body, out, refused = 0.0, [], []
    for head_deg, body_deg in zip(heads_deg, bodies_deg):
        sol = ak.ik(
            create_head_pose(yaw=head_deg, degrees=True), body_yaw=np.deg2rad(body_deg)
        )
        refused.append(bool(np.isnan(sol).any()))
        if not refused[-1]:
            body = float(np.rad2deg(sol[0]))
        out.append(body)
    return np.array(out), np.array(refused)


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_body_keeps_its_side_when_the_head_crosses_180(sign):
    """Body request 0, head 0 -> 215: the body follows the head instead of switching side (was a 230 deg jump)."""
    heads = sign * np.arange(0.0, 215.01, 0.5)
    bodies, refused = _commanded_bodies(
        AnalyticalKinematics(automatic_body_yaw=True), heads, np.zeros_like(heads)
    )
    assert not refused.any()
    assert np.max(np.abs(np.diff(bodies))) <= 0.5 + 1e-6
    assert bodies[-1] == pytest.approx(sign * 150.0)


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_past_the_limit_the_head_stays_at_the_limit_until_it_comes_back(sign):
    """Head 0 -> 300 -> 0: held at 225 deg (body 160) past it, followed again on the way back, no jump."""
    heads = sign * np.concatenate(
        [np.arange(0.0, 300.01, 0.5), np.arange(300.0, -0.01, -0.5)]
    )
    ak = AnalyticalKinematics(automatic_body_yaw=True)
    at_limit = AnalyticalKinematics(automatic_body_yaw=True).ik(
        create_head_pose(yaw=sign * 225.0, degrees=True),
        body_yaw=np.deg2rad(sign * 160),
    )
    sols = [ak.ik(create_head_pose(yaw=h, degrees=True), body_yaw=0.0) for h in heads]
    for h, sol in zip(heads, sols):
        if abs(h) > 225.0:
            assert np.allclose(sol, at_limit, atol=1e-9)
    bodies = np.rad2deg([sol[0] for sol in sols])
    assert np.max(np.abs(np.diff(bodies))) <= 0.5 + 1e-6
    assert bodies[-1] == pytest.approx(0.0, abs=1e-9)


def test_past_the_limit_the_head_still_follows_pitch():
    """At the limit the head yaw stays at 225 deg, but the rest of the request is followed."""
    ak = AnalyticalKinematics(automatic_body_yaw=True)
    for h in np.arange(0.0, 260.01, 0.5):
        ak.ik(create_head_pose(yaw=h, degrees=True), body_yaw=0.0)
    flat = ak.ik(create_head_pose(yaw=260, degrees=True), body_yaw=0.0)
    pitched = ak.ik(create_head_pose(pitch=15, yaw=260, degrees=True), body_yaw=0.0)
    assert np.rad2deg(pitched[0]) == pytest.approx(160.0)
    assert np.all(np.isfinite(pitched))
    assert np.max(np.abs(np.rad2deg(pitched[1:] - flat[1:]))) > 5.0


def test_a_turn_and_a_half_past_the_limit_never_jumps():
    """Head 0 -> 540 -> 0: blocked from 225 deg, never a jump, back home at the end."""
    heads = np.concatenate([np.arange(0.0, 540.01, 0.5), np.arange(540.0, -0.01, -0.5)])
    bodies, _ = _commanded_bodies(
        AnalyticalKinematics(automatic_body_yaw=True), heads, np.zeros_like(heads)
    )
    assert np.max(np.abs(np.diff(bodies))) <= 0.5 + 1e-6
    assert bodies[-1] == pytest.approx(0.0, abs=1e-9)


def test_automatic_body_yaw_off_keeps_the_head_yaw_near_the_body():
    ak = AnalyticalKinematics(automatic_body_yaw=False)
    ak.ik(create_head_pose(yaw=-160, degrees=True), body_yaw=np.deg2rad(160))
    assert np.rad2deg(ak.head_yaw) == pytest.approx(200.0)
    ak.set_automatic_body_yaw(True)
    sol = ak.ik(create_head_pose(yaw=-160, degrees=True), body_yaw=0.0)
    assert np.rad2deg(sol[0]) == pytest.approx(135.0)  # head 200, not -160 (body -95)


def test_a_refused_request_with_automatic_body_yaw_off_is_not_remembered():
    """Automatic body yaw off then on: a refused pose must not move the count (was a 228 deg flip)."""
    ak = AnalyticalKinematics(automatic_body_yaw=True)
    for h in np.arange(0.0, 200.01, 0.5):
        ak.ik(create_head_pose(yaw=h, degrees=True), body_yaw=np.deg2rad(135))
    ak.set_automatic_body_yaw(False)
    refused = ak.ik(create_head_pose(yaw=201, degrees=True), body_yaw=0.0)
    assert np.isnan(refused).any()
    ak.set_automatic_body_yaw(True)
    sol = ak.ik(create_head_pose(yaw=202, degrees=True), body_yaw=np.deg2rad(135))
    assert np.rad2deg(sol[0]) == pytest.approx(137.0)
