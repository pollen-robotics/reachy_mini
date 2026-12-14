"""Where someone may be around the robot: evidence on points of a sphere band.

Faces, voices and empty views all land on the same points, in the world frame
(x front, y left, z up), and fade over time. The points are a yaw/pitch
grid, so the map is also a flat image. The replay tool shows it to debug
tracking; it does not drive the head.
"""

import math

import numpy as np
from numpy.typing import NDArray

STEP_DEG = 5.0
# The body turns all the way around; faces sit from below the table to above the head.
PITCH_MIN_DEG = -30.0
PITCH_MAX_DEG = 50.0
HALF_LIFE_S = 3.0
FACE_SIGMA_DEG = 5.0
VOICE_SIGMA_DEG = 12.0
# Voices carry no elevation: spread them where faces usually are.
VOICE_PITCH_DEG = 10.0
VOICE_PITCH_SIGMA_DEG = 15.0
VOICE_GAIN = 0.1
# What is left of the evidence in view after a frame with no face there.
SEEN_EMPTY_KEEP = 0.5


class AttentionMap:
    """Evidence in [0, 1] on unit directions of a yaw/pitch grid."""

    def __init__(self, step_deg: float = STEP_DEG) -> None:
        """Build the grid: rows from the top down, columns from the robot's left (yaw 180) rightwards."""
        self.yaws = np.radians(np.arange(180.0, -180.0, -step_deg))
        self.pitches = np.radians(
            np.arange(PITCH_MAX_DEG, PITCH_MIN_DEG - 1e-9, -step_deg)
        )
        pitch, yaw = np.meshgrid(self.pitches, self.yaws, indexing="ij")
        self.yaw = yaw.ravel()
        self.pitch = pitch.ravel()
        self.points = np.stack(
            [
                np.cos(self.pitch) * np.cos(self.yaw),
                np.cos(self.pitch) * np.sin(self.yaw),
                np.sin(self.pitch),
            ],
            axis=1,
        )
        self.values = np.zeros(len(self.points))
        self._voice_pitch = np.exp(
            -0.5
            * (
                (self.pitch - math.radians(VOICE_PITCH_DEG))
                / math.radians(VOICE_PITCH_SIGMA_DEG)
            )
            ** 2
        )
        self._t: float | None = None

    def decay(self, t: float) -> None:
        """Fade the evidence up to time ``t`` (seconds, monotonic)."""
        if self._t is not None and t > self._t:
            self.values *= 0.5 ** ((t - self._t) / HALF_LIFE_S)
        self._t = t if self._t is None else max(self._t, t)

    def _bump(
        self, direction: NDArray[np.float64], sigma_deg: float
    ) -> NDArray[np.float64]:
        # 1 - cos(a) ~ a^2 / 2: a Gaussian in angle, with no seam at yaw 180.
        return np.exp((self.points @ direction - 1.0) / math.radians(sigma_deg) ** 2)

    def add_face(self, direction: NDArray[np.float64], score: float) -> None:
        """Mark a face seen along the unit world ``direction``."""
        np.maximum(
            self.values, score * self._bump(direction, FACE_SIGMA_DEG), out=self.values
        )

    def add_voice(self, yaw: float) -> None:
        """Add one speech reading heard from world ``yaw``, at any height."""
        flat = np.exp(
            (np.cos(self.yaw - yaw) - 1.0) / math.radians(VOICE_SIGMA_DEG) ** 2
        )
        self.values = np.minimum(
            self.values + VOICE_GAIN * flat * self._voice_pitch, 1.0
        )

    def clear_seen(
        self,
        world_from_camera: NDArray[np.float64],
        camera_matrix: NDArray[np.float64],
        width: int,
        height: int,
    ) -> None:
        """Lower the evidence the camera sees; call it before adding the frame's faces.

        ``world_from_camera`` is the camera's rotation in the world (optical
        axes: x right, y down, z forward).
        """
        cam = self.points @ world_from_camera
        z = cam[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = camera_matrix[0, 0] * cam[:, 0] / z + camera_matrix[0, 2]
            v = camera_matrix[1, 1] * cam[:, 1] / z + camera_matrix[1, 2]
        seen = (z > 0) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
        self.values[seen] *= SEEN_EMPTY_KEEP

    def peak(self) -> tuple[NDArray[np.float64], float]:
        """Return the strongest direction and its evidence."""
        i = int(np.argmax(self.values))
        return self.points[i], float(self.values[i])

    def image(self) -> NDArray[np.float64]:
        """Return the evidence as a (pitch, yaw) image, like a panorama seen by the robot."""
        return self.values.reshape(len(self.pitches), len(self.yaws))
