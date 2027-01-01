"""An analytical kinematics engine for Reachy Mini, using Rust bindings.

The inverse kinematics use an analytical method, while the forward kinematics
use a numerical method (Newton).
"""

import json
import logging
import math
from importlib.resources import files
from typing import Annotated

import numpy as np
from numpy.typing import NDArray
from reachy_mini_rust_kinematics import ReachyMiniRustKinematics

import reachy_mini
from reachy_mini.utils.rotation import Rotation as R

# See the safety limits in docs/source/SDK/core-concept.md.
_MAX_RELATIVE_YAW = 65
_MAX_TILT = 40
_FK_TOLERANCE_DEG = 1
# (height in metres relative to neutral, yaw in degrees relative to the body)
_FK_SEEDS = ((-0.03, 0), (-0.03, -60), (-0.03, 60), (0, 0), (0, -45), (0, 45))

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

        self.head_z_offset = data["head_z_offset"]

        self.kin = ReachyMiniRustKinematics(
            data["motor_arm_length"], data["rod_length"]
        )

        self.start_body_yaw = 0.0

        self.motors = data["motors"]
        mounts = [np.linalg.inv(motor["T_motor_world"]) for motor in self.motors]
        for motor, mount in zip(self.motors, mounts, strict=True):
            self.kin.add_branch(
                motor["branch_position"],
                mount.tolist(),
                1 if motor["solution"] else -1,
            )

        # All six motor axes are mounted in the same plane.
        self._motor_height = float(mounts[0][2, 3])
        self.last_fk_valid = False
        self._last_solution: tuple[NDArray[np.float64], float] | None = None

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

        reachy_joints = []
        if self.automatic_body_yaw:
            # inverse kinematics solution that modulates the body yaw to
            # stay within the mechanical limits (max_body_yaw)
            # additionally it makes sure the the relative yaw between the body and the head
            # stays within the mechanical limits (max_relative_yaw)
            reachy_joints = self.kin.inverse_kinematics_safe(
                _pose.tolist(),
                body_yaw=body_yaw,
                max_relative_yaw=np.deg2rad(_MAX_RELATIVE_YAW),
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

        Try the requested number of Newton steps from the previous solution.
        If that fails, retry from fixed poses with the same iteration budget
        as daemon startup (at least 20 steps). If no solution passes the checks,
        last_fk_valid is False and the last valid pose is returned. Without one,
        raise RuntimeError.

        check_collision is not used by AnalyticalKinematics.
        """
        if no_iterations < 1:
            raise ValueError("no_iterations must be at least 1")

        body_yaw = joint_angles[0]
        motors = joint_angles[1:].tolist()
        pose = self._solve_fk(motors, body_yaw, no_iterations)
        if pose is None:
            # Closed chains can have several solutions for the same angles.
            # Retry from level poses in the body frame. A lowered platform
            # and turns in either direction help near the edges of the workspace.
            for height, yaw in _FK_SEEDS:
                seed = np.eye(4)
                seed[:3, :3] = R.from_euler("z", yaw, degrees=True).as_matrix()
                seed[2, 3] = self.head_z_offset + height
                self.kin.reset_forward_kinematics(seed.tolist())
                pose = self._solve_fk(motors, body_yaw, max(no_iterations, 20))
                if pose is not None:
                    break

        if pose is None:
            if self._last_solution is None:
                raise RuntimeError("No physically plausible head pose found")
            if self.last_fk_valid:
                self.logger.warning(
                    "No plausible FK solution, keeping the last head pose"
                )
            self.last_fk_valid = False
            # Do not warm start the next frame from a rejected solution.
            last_pose, last_body_yaw = self._last_solution
            seed = last_pose.copy()
            seed[:3, :] = R.from_euler("z", -last_body_yaw).as_matrix() @ seed[:3, :]
            seed[2, 3] += self.head_z_offset
            self.kin.reset_forward_kinematics(seed.tolist())
            return last_pose.copy()

        pose[2, 3] -= self.head_z_offset
        self._last_solution = (pose.copy(), body_yaw)
        self.last_fk_valid = True
        return pose

    def _solve_fk(
        self, motors: list[float], body_yaw: float, iterations: int
    ) -> NDArray[np.float64] | None:
        for _ in range(iterations):
            result = self.kin.forward_kinematics(motors, body_yaw)
        pose = np.array(result)

        # An upright platform can still face backwards or sit below the motors.
        # The head can wrap through +/-180 degrees in the world frame.
        roll, pitch, yaw = R.from_matrix(pose[:3, :3]).as_euler("xyz", degrees=True)
        relative_yaw = math.remainder(yaw - math.degrees(body_yaw), 360)
        if (
            pose[2, 3] <= self._motor_height
            or max(abs(roll), abs(pitch)) > _MAX_TILT + _FK_TOLERANCE_DEG
            or abs(relative_yaw) > _MAX_RELATIVE_YAW + _FK_TOLERANCE_DEG
        ):
            return None

        # An intermediate Newton step can be upright but still far from
        # convergence. Check all six motors without automatic yaw adjustment.
        fitted = self.kin.inverse_kinematics(pose.tolist(), body_yaw)
        if not all(
            abs(a - b) < math.radians(_FK_TOLERANCE_DEG)
            for a, b in zip(fitted, motors, strict=True)
        ):
            return None
        return pose

    def set_automatic_body_yaw(self, automatic_body_yaw: bool) -> None:
        """Set the automatic body yaw.

        Args:
            automatic_body_yaw (bool): Whether to enable automatic body yaw.

        """
        self.automatic_body_yaw = automatic_body_yaw
