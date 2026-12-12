"""A goto move to a target head pose and/or antennas position."""

import numpy as np
import numpy.typing as npt

from reachy_mini.utils.interpolation import (
    InterpolationTechnique,
    linear_pose_interpolation,
    time_trajectory,
)

from .move import Move


class GotoMove(Move):
    """A goto move to a target head pose and/or antennas position."""

    def __init__(
        self,
        start_head_pose: npt.NDArray[np.float64],
        target_head_pose: npt.NDArray[np.float64] | None,
        start_antennas: npt.NDArray[np.float64],
        target_antennas: npt.NDArray[np.float64] | None,
        start_body_yaw: float,
        target_body_yaw: float | None,
        duration: float,
        method: InterpolationTechnique,
    ):
        """Set up the goto move."""
        self.start_head_pose = start_head_pose
        self.target_head_pose = (
            target_head_pose if target_head_pose is not None else start_head_pose
        )
        self.start_antennas = start_antennas
        self.target_antennas = (
            target_antennas if target_antennas is not None else start_antennas
        )
        self.start_body_yaw = start_body_yaw
        self.target_body_yaw = (
            target_body_yaw if target_body_yaw is not None else start_body_yaw
        )
        # The head's target yaw is read on the turn nearest the target body, or
        # as written when no body target is given (issue #1640).
        self.yaw_references = (
            start_body_yaw,
            target_body_yaw if target_body_yaw is not None else 0.0,
        )

        self._duration = duration
        self.method = method

    @property
    def duration(self) -> float:
        """Duration of the goto in seconds."""
        return self._duration

    def evaluate(
        self, t: float
    ) -> tuple[
        npt.NDArray[np.float64] | None, npt.NDArray[np.float64] | None, float | None
    ]:
        """Evaluate the goto at time t."""
        interp_time = time_trajectory(t / self.duration, method=self.method)

        interp_head_pose = linear_pose_interpolation(
            self.start_head_pose,
            self.target_head_pose,
            interp_time,
            yaw_as_scalar=True,
            # Head and body turn the same way, even past +-180 deg (issue #1640)
            yaw_references=self.yaw_references,
        )
        interp_antennas_joint = (
            self.start_antennas
            + (self.target_antennas - self.start_antennas) * interp_time
        )
        interp_body_yaw_joint = (
            self.start_body_yaw
            + (self.target_body_yaw - self.start_body_yaw) * interp_time
        )

        return interp_head_pose, interp_antennas_joint, interp_body_yaw_joint
