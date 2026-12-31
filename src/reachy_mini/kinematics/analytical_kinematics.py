"""An analytical kinematics engine for Reachy Mini, using Rust bindings.

The inverse kinematics use an analytical method, while the forward kinematics
use a numerical method (Newton).
"""

import json
import logging
from importlib.resources import files
from typing import Annotated

import numpy as np
from numpy.typing import NDArray
from reachy_mini_rust_kinematics import ReachyMiniRustKinematics

import reachy_mini
from reachy_mini.utils import angle_diff
from reachy_mini.utils.constants import MAX_BODY_YAW, MAX_HEAD_YAW, MAX_RELATIVE_YAW
from reachy_mini.utils.rotation import Rotation as R

# Duplicated for now.
SLEEP_HEAD_POSE = np.array(
    [
        [0.911, 0.004, 0.413, -0.021],
        [-0.004, 1.0, -0.001, 0.001],
        [-0.413, -0.001, 0.911, -0.044],
        [0.0, 0.0, 0.0, 1.0],
    ]
)


class AnalyticalKinematics:
    """Reachy Mini Analytical Kinematics class, implemented in Rust with python bindings."""

    def __init__(self, automatic_body_yaw: bool = True) -> None:
        """Initialize."""
        assets_root_path: str = str(files(reachy_mini).joinpath("assets/"))
        data_path = assets_root_path + "/kinematics_data.json"
        data = json.load(open(data_path, "rb"))

        self.automatic_body_yaw = automatic_body_yaw
        # The last requested head yaw, continuous (not modulo 2 pi), in radians.
        self.head_yaw: float | None = None

        self.head_z_offset = data["head_z_offset"]

        self.kin = ReachyMiniRustKinematics(
            data["motor_arm_length"], data["rod_length"]
        )

        self.start_body_yaw = 0.0

        self.motors = data["motors"]
        for motor in self.motors:
            self.kin.add_branch(
                motor["branch_position"],
                np.linalg.inv(motor["T_motor_world"]),  # type: ignore[arg-type]
                1 if motor["solution"] else -1,
            )

        # TODO test with init head pose instead of sleep pose
        sleep_head_pose = SLEEP_HEAD_POSE.copy()
        sleep_head_pose[:3, 3][2] += self.head_z_offset
        self.kin.reset_forward_kinematics(sleep_head_pose.tolist())

        self.logger = logging.getLogger(__name__)
        # self.logger.setLevel(logging.WARNING)

    def ik(
        self,
        pose: Annotated[NDArray[np.float64], (4, 4)],
        body_yaw: float = 0.0,
        check_collision: bool = False,
        no_iterations: int = 0,
    ) -> Annotated[NDArray[np.float64], (7,)]:
        """Compute the inverse kinematics for a given head pose.

        check_collision and no_iterations are not used by AnalyticalKinematics. We keep them for compatibility with the other kinematics engines
        """
        _pose = pose.copy()
        _pose[:3, 3][2] += self.head_z_offset

        # The head yaw of a pose is only known modulo 2 pi. Read it as a
        # continuous value: the turn nearest the last request (issue #1640).
        yaw = -np.arctan2(_pose[0, 1], _pose[0, 0])
        if self.automatic_body_yaw:
            reference = body_yaw if self.head_yaw is None else self.head_yaw
            head_yaw = reference + angle_diff(yaw, reference)
            self.head_yaw = head_yaw
            if abs(head_yaw) > MAX_HEAD_YAW:
                # Beyond the limit, go to the nearest reachable place: the head
                # stays at the limit (a turn about its own axis) and follows the
                # rest of the request. It turns again when the request comes back.
                delta = float(np.clip(head_yaw, -MAX_HEAD_YAW, MAX_HEAD_YAW) - head_yaw)
                c, s = np.cos(delta), np.sin(delta)
                _pose[:3, :3] = _pose[:3, :3] @ np.array(
                    [[c, -s, 0], [s, c, 0], [0, 0, 1.0]]
                )
                head_yaw += delta
            body_yaw = head_yaw + np.clip(
                body_yaw - head_yaw, -MAX_RELATIVE_YAW, MAX_RELATIVE_YAW
            )
            body_yaw = float(np.clip(body_yaw, -MAX_BODY_YAW, MAX_BODY_YAW))

        stewart_joints = self.kin.inverse_kinematics(_pose.tolist(), body_yaw)
        if not self.automatic_body_yaw and np.all(np.isfinite(stewart_joints)):
            # The body goes where it is asked; the head is the turn nearest it.
            self.head_yaw = body_yaw + angle_diff(yaw, body_yaw)
        reachy_joints = [body_yaw] + stewart_joints

        return np.array(reachy_joints)

    def reset_head_yaw(
        self, body_yaw: float, pose: NDArray[np.float64] | None = None
    ) -> None:
        """Restart the continuous head yaw where the robot is: the turn nearest the body (issue #1640)."""
        yaw = body_yaw if pose is None else -np.arctan2(pose[0, 1], pose[0, 0])
        self.head_yaw = body_yaw + angle_diff(yaw, body_yaw)

    def fk(
        self,
        joint_angles: Annotated[NDArray[np.float64], (7,)],
        check_collision: bool = False,
        no_iterations: int = 3,
    ) -> Annotated[NDArray[np.float64], (4, 4)]:
        """Compute the forward kinematics for a given set of joint angles.

        check_collision is not used by AnalyticalKinematics.
        """
        body_yaw = joint_angles[0]

        _joint_angles = joint_angles[1:].tolist()

        if no_iterations < 1:
            raise ValueError("no_iterations must be at least 1")

        T_world_platform = None
        ok = False
        while not ok:
            for _ in range(no_iterations):
                T_world_platform = np.array(
                    self.kin.forward_kinematics(_joint_angles, body_yaw)
                )
            assert T_world_platform is not None
            euler = R.from_matrix(T_world_platform[:3, :3]).as_euler(
                "xyz", degrees=True
            )
            # check that head is upright. Recompute with epsilon adjustments if not
            if not (euler[0] > 90 or euler[0] < -90 or euler[1] > 90 or euler[1] < -90):
                ok = True
            else:
                self.logger.warning("Head is not upright, recomputing FK")
                body_yaw += 0.001
                _joint_angles = list(np.array(_joint_angles) + 0.001)
                tmp = np.eye(4)
                tmp[:3, 3][2] += self.head_z_offset
                self.kin.reset_forward_kinematics(tmp)  # type: ignore[arg-type]

        assert T_world_platform is not None

        T_world_platform[:3, 3][2] -= self.head_z_offset

        return T_world_platform

    def set_automatic_body_yaw(self, automatic_body_yaw: bool) -> None:
        """Set the automatic body yaw.

        Args:
            automatic_body_yaw (bool): Whether to enable automatic body yaw.

        """
        self.automatic_body_yaw = automatic_body_yaw
