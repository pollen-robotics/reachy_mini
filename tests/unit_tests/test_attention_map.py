"""Tests for the attention map."""

import math

import numpy as np

from reachy_mini.vision.attention_map import AttentionMap
from reachy_mini.vision.look_at import DEFAULT_HEAD_TO_CAMERA_TRANSFORM

# A 320x180 pinhole with about 90 degrees across.
K = np.array([[160.0, 0.0, 160.0], [0.0, 160.0, 90.0], [0.0, 0.0, 1.0]])


def _direction(yaw_deg: float, pitch_deg: float = 0.0) -> np.ndarray:
    yaw, pitch = math.radians(yaw_deg), math.radians(pitch_deg)
    return np.array(
        [
            math.cos(pitch) * math.cos(yaw),
            math.cos(pitch) * math.sin(yaw),
            math.sin(pitch),
        ]
    )


def _camera_facing(yaw_deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    head = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return head @ DEFAULT_HEAD_TO_CAMERA_TRANSFORM[:3, :3]


def _yaw_pitch_deg(d: np.ndarray) -> tuple[float, float]:
    return math.degrees(math.atan2(d[1], d[0])), math.degrees(math.asin(d[2]))


def _at(m: AttentionMap, yaw_deg: float, pitch_deg: float = 10.0) -> float:
    i = np.argmin(
        abs(m.yaw - math.radians(yaw_deg)) + abs(m.pitch - math.radians(pitch_deg))
    )
    return float(m.values[i])


def test_grid_is_a_panorama() -> None:
    """The flat image reads like a panorama: up is up, the robot's left is left."""
    m = AttentionMap()
    assert m.image().shape == (17, 72)
    m.add_face(_direction(90.0, 40.0), 1.0)  # up on the left
    row, col = np.unravel_index(np.argmax(m.image()), m.image().shape)
    assert row < 17 // 2 and col < 72 // 2


def test_face_peaks_where_seen_and_fades() -> None:
    """A face peaks at its direction and halves every half-life."""
    m = AttentionMap()
    m.decay(0.0)
    m.add_face(_direction(-40.0, 10.0), 0.9)
    peak, value = m.peak()
    yaw, pitch = _yaw_pitch_deg(peak)
    assert abs(yaw + 40.0) <= 2.5 and abs(pitch - 10.0) <= 2.5
    assert math.isclose(value, 0.9, abs_tol=0.05)
    m.decay(3.0)  # one half-life
    assert math.isclose(m.peak()[1], value / 2, rel_tol=1e-6)


def test_no_seam_behind() -> None:
    """A face right behind spreads to both sides of yaw 180."""
    m = AttentionMap()
    m.add_face(_direction(180.0), 1.0)
    assert math.isclose(_at(m, 175.0, 0.0), _at(m, -175.0, 0.0), rel_tol=1e-6)
    assert _at(m, 175.0, 0.0) > 0.5


def test_sustained_voice_builds_up_a_single_one_does_not() -> None:
    """One speech reading stays weak; a second of speech peaks at face height."""
    m = AttentionMap()
    m.add_voice(math.radians(60.0))
    once = m.peak()[1]
    for _ in range(9):
        m.add_voice(math.radians(60.0))
    peak, value = m.peak()
    assert once <= 0.1 and value > 0.5
    yaw, pitch = _yaw_pitch_deg(peak)
    assert abs(yaw - 60.0) <= 2.5 and 0.0 <= pitch <= 20.0


def test_an_empty_view_clears_a_voice_there_but_not_elsewhere() -> None:
    """Looking toward a voice and seeing nobody clears it; the other voice wins."""
    m = AttentionMap()
    for _ in range(10):
        m.add_voice(math.radians(60.0))
        m.add_voice(math.radians(-60.0))
    before = m.peak()[1]
    for _ in range(5):
        m.clear_seen(_camera_facing(60.0), K, 320, 180)
    peak, value = m.peak()
    assert _at(m, 60.0) < 0.1 * before
    assert _yaw_pitch_deg(peak)[0] < 0 and math.isclose(value, before)


def test_a_face_in_view_survives_clearing() -> None:
    """Clearing the view does not erase the face seen in it."""
    m = AttentionMap()
    for _ in range(5):
        m.clear_seen(_camera_facing(0.0), K, 320, 180)
        m.add_face(_direction(10.0), 0.9)
    peak, value = m.peak()
    assert abs(_yaw_pitch_deg(peak)[0] - 10.0) <= 2.5 and value > 0.85
