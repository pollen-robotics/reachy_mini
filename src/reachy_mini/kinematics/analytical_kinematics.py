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
from reachy_mini.kinematics.closest_reachable import ClosestReachable, head_motor_limits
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

    def __init__(
        self,
        automatic_body_yaw: bool = True,
        closest_reachable: bool = True,
        time_budget_s: float = 0.001,
    ) -> None:
        """Initialize.

        Args:
            automatic_body_yaw: let the IK move the body yaw to keep the head within limits.
            closest_reachable: for a target out of reach, return the joints of the closest
                reachable pose instead of NaN (see ``closest_reachable.py``).
            time_budget_s: time given to that search before it returns its best answer.

        """
        assets_root_path: str = str(files(reachy_mini).joinpath("assets/"))
        data_path = assets_root_path + "/kinematics_data.json"
        data = json.load(open(data_path, "rb"))

        self.automatic_body_yaw = automatic_body_yaw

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

        self.closest_reachable: ClosestReachable | None = None
        if closest_reachable:
            low, high = head_motor_limits(
                assets_root_path + "/config/hardware_config.yaml"
            )
            self.closest_reachable = ClosestReachable(
                low, high, time_budget_s=time_budget_s
            )

    def ik(
        self,
        pose: Annotated[NDArray[np.float64], (4, 4)],
        body_yaw: float = 0.0,
        check_collision: bool = False,
        no_iterations: int = 0,
    ) -> Annotated[NDArray[np.float64], (7,)]:
        """Compute the inverse kinematics for a given head pose.

        check_collision and no_iterations are not used by AnalyticalKinematics. We keep them for compatibility with the other kinematics engines

        A target out of reach (no answer, or a head motor past its limit) gives the joints
        of the closest reachable pose when ``closest_reachable`` is on, NaN otherwise.
        """
        joints = self._solve(pose, body_yaw)
        if self.closest_reachable is None or self.closest_reachable.reachable(joints):
            return joints
        found = self.closest_reachable.search(
            np.asarray(pose, dtype=np.float64),
            lambda candidate: self._solve(candidate, body_yaw),
            float(body_yaw),
        )
        return joints if found is None else found[0]

    def _solve(
        self, pose: Annotated[NDArray[np.float64], (4, 4)], body_yaw: float
    ) -> Annotated[NDArray[np.float64], (7,)]:
        """Joints for a head pose, as given by the Rust IK (NaN if out of reach)."""
        _pose = pose.copy()
        _pose[:3, 3][2] += self.head_z_offset

        reachy_joints = []
        if self.automatic_body_yaw:
            # inverse kinematics solution that modulates the body yaw to
            # stay within the mechanical limits (max_body_yaw)
            # additionally it makes sure the the relative yaw between the body and the head
            # stays within the mechanical limits (max_relative_yaw)
            reachy_joints = self.kin.inverse_kinematics_safe(
                _pose.tolist(),
                body_yaw=body_yaw,
                max_relative_yaw=np.deg2rad(65),
                max_body_yaw=np.deg2rad(160),
            )
        else:
            # direct inverse kinematics solution with given body yaw
            # it does not modify the body yaw
            stewart_joints = self.kin.inverse_kinematics(_pose.tolist(), body_yaw)
            reachy_joints = [body_yaw] + stewart_joints

        return np.array(reachy_joints)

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
