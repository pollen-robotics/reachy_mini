import platform

import pytest


@pytest.mark.skipif(
    platform.system() == "Windows", reason="Placo is not available on Windows"
)
def test_load_kinematics():  # noqa: D100, D103
    from reachy_mini.utils.constants import URDF_ROOT_PATH
    from reachy_mini.kinematics import PlacoKinematics

    # Test loading the kinematics
    kinematics = PlacoKinematics(URDF_ROOT_PATH)
    assert kinematics is not None, "Failed to load PlacoKinematics."


def _body_yaw_for_a_far_head_yaw(kinematics) -> float:  # type: ignore[no-untyped-def]
    """Solve a head yaw past the 65 deg relative limit, with the body asked to stay at 0."""
    from reachy_mini.utils import create_head_pose

    pose = create_head_pose(yaw=100)
    joints = None
    for _ in range(50):
        joints = kinematics.ik(pose, body_yaw=0.0)
    assert joints is not None, "IK failed for a reachable head yaw."
    return float(joints[0])


@pytest.mark.skipif(
    platform.system() == "Windows", reason="Placo is not available on Windows"
)
@pytest.mark.parametrize("automatic_body_yaw", [True, False])
def test_constructor_and_setter_agree_on_automatic_body_yaw(  # noqa: D103
    automatic_body_yaw: bool,
) -> None:
    from reachy_mini.kinematics import PlacoKinematics
    from reachy_mini.utils.constants import URDF_ROOT_PATH

    from_constructor = PlacoKinematics(
        URDF_ROOT_PATH, automatic_body_yaw=automatic_body_yaw
    )
    from_setter = PlacoKinematics(
        URDF_ROOT_PATH, automatic_body_yaw=not automatic_body_yaw
    )
    from_setter.set_automatic_body_yaw(automatic_body_yaw)

    assert _body_yaw_for_a_far_head_yaw(from_constructor) == pytest.approx(
        _body_yaw_for_a_far_head_yaw(from_setter), abs=1e-6
    )


@pytest.mark.skipif(
    platform.system() == "Windows", reason="Placo is not available on Windows"
)
def test_automatic_body_yaw_turns_the_body_further():  # noqa: D103
    import numpy as np

    from reachy_mini.kinematics import PlacoKinematics
    from reachy_mini.utils.constants import URDF_ROOT_PATH

    automatic = PlacoKinematics(URDF_ROOT_PATH, automatic_body_yaw=True)
    manual = PlacoKinematics(URDF_ROOT_PATH, automatic_body_yaw=False)

    # Automatic: the body follows the head. Manual: it stays closer to the asked yaw.
    assert _body_yaw_for_a_far_head_yaw(automatic) > _body_yaw_for_a_far_head_yaw(
        manual
    ) + np.deg2rad(5)
