"""Camera intrinsics from sensor crops, and the sim camera."""

import numpy as np
import pytest

from reachy_mini.media.camera_constants import (
    GenericWebcamSpecs,
    MujocoCameraSpecs,
    ReachyMiniLiteCamSpecs,
    ReachyMiniWirelessCamSpecs,
)
from reachy_mini.media.camera_utils import (
    default_crop,
    intrinsics_for_crop,
    intrinsics_for_resolution,
    intrinsics_to_calibration_frame,
)


@pytest.mark.parametrize(
    "specs", [ReachyMiniLiteCamSpecs(), ReachyMiniWirelessCamSpecs()]
)
def test_available_resolutions_keep_square_pixels(specs):
    """Every advertised mode is the default stream resized, never stretched."""
    ratio = specs.K[0, 0] / specs.K[1, 1]
    for res in specs.available_resolutions:
        K = intrinsics_for_resolution(specs, res.value[:2])
        assert K[0, 0] / K[1, 1] == pytest.approx(ratio)


def test_lite_1080p_is_the_2160p_crop_halved():
    """Lite 1080p shows the 3840x2160 center crop at half size."""
    specs = ReachyMiniLiteCamSpecs()
    K = intrinsics_for_resolution(specs, (1920, 1080))
    np.testing.assert_allclose(
        [K[0, 0], K[1, 1], K[0, 2], K[1, 2]],
        np.array([specs.K[0, 0], specs.K[1, 1], specs.K[0, 2], specs.K[1, 2] - 216])
        / 2,
    )


def test_wireless_720p_is_the_3072x1728_sensor_center():
    """The pinned crop is libcamera's own 720p choice: 3072x1728 centered."""
    specs = ReachyMiniWirelessCamSpecs()
    assert default_crop(specs) == (768, 432, 3072, 1728)
    K = intrinsics_for_resolution(specs, (1280, 720))
    assert K[0, 0] == pytest.approx(specs.K[0, 0] * 1280 / 3072)
    assert K[0, 2] == pytest.approx((specs.K[0, 2] - 768) * 1280 / 3072)


def test_sdk_resize_scales_each_axis():
    """A stream resized to another aspect ratio gets stretched pixels in K."""
    K = np.array([[1000.0, 0, 960], [0, 1000.0, 540], [0, 0, 1]])
    out = intrinsics_for_crop(K, (0, 0, 1920, 1080), (1920, 1296))
    assert out[0, 0] == pytest.approx(1000.0)
    assert out[1, 1] == pytest.approx(1200.0)


def test_calibration_frame_round_trip():
    """calibrate.py's conversion is the inverse of intrinsics_for_crop."""
    specs = ReachyMiniWirelessCamSpecs()
    crop = (512, 288, 3584, 2016)
    K_stream = intrinsics_for_crop(specs.K, crop, (1280, 720))
    np.testing.assert_allclose(
        intrinsics_to_calibration_frame(K_stream, crop, (1280, 720)), specs.K
    )


def test_unlisted_size_is_a_resize():
    """A 960x540 frame (e.g. a WebRTC downscale) is the 1080p stream halved."""
    specs = ReachyMiniLiteCamSpecs()
    half = intrinsics_for_resolution(specs, (960, 540))
    full = intrinsics_for_resolution(specs, (1920, 1080))
    np.testing.assert_allclose(half[:2], full[:2] / 2)


def test_mujoco_matches_the_rendered_eye_camera():
    """The sim K is the MJCF eye_camera pinhole, centered at any frame size."""
    K = intrinsics_for_resolution(MujocoCameraSpecs(), (320, 180))
    np.testing.assert_allclose(
        [K[0, 0], K[1, 1], K[0, 2], K[1, 2]],
        [107.26, 107.26, 160.0, 90.0],
        atol=0.01,
    )


def test_webcam_calibrated_at_stream_size_is_unchanged():
    """Webcams calibrated at their stream size keep K, other sizes scale."""
    specs = GenericWebcamSpecs()
    np.testing.assert_allclose(intrinsics_for_resolution(specs, (1280, 720)), specs.K)
    np.testing.assert_allclose(
        intrinsics_for_resolution(specs, (1920, 1080))[:2], specs.K[:2] * 1.5
    )
