"""Utility constants for the reachy_mini package."""

import math
from importlib.resources import files

import reachy_mini

URDF_ROOT_PATH: str = str(files(reachy_mini).joinpath("descriptions/reachy_mini/urdf"))
ASSETS_ROOT_PATH: str = str(files(reachy_mini).joinpath("assets/"))

# Yaw limits: the body turns at most 160 deg and the head at most 65 deg on the
# body, so the head yaw reaches at most 225 deg (issue #1640).
MAX_BODY_YAW: float = math.radians(160)
MAX_RELATIVE_YAW: float = math.radians(65)
MAX_HEAD_YAW: float = MAX_BODY_YAW + MAX_RELATIVE_YAW
