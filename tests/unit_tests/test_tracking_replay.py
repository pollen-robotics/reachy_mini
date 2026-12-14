"""Smoke test for the tracking replay tool."""

import math

import numpy as np
import pytest

pytest.importorskip("rerun")
pytest.importorskip("placo")

import rerun as rr  # noqa: E402

from reachy_mini.tools import tracking_replay  # noqa: E402
from reachy_mini.vision.tracking_recorder import TrackingRecorder  # noqa: E402


def test_replay_a_recorded_session(tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """A raw session replays, and a face to the left pulls the map there."""
    recorder = TrackingRecorder(tmp_path, images="raw")
    recorder.record(
        "camera",
        K=np.array([[200.0, 0, 160], [0, 200.0, 90], [0, 0, 1]]),
        D=np.zeros(5),
        width=320,
        height=180,
    )
    recorder.record(
        "robot",
        head_pose=np.eye(4),
        head_joints=[0.0] * 7,
        antennas=[0.0, 0.0],
        aim_rpy=None,
        target_rpy=None,
        weight=0.0,
    )
    recorder.record("doa", angle=math.pi / 2, speech=True, read_t=0.0)
    face = {
        "bbox": [20.0, 60.0, 40.0, 50.0],
        "right_eye": [30.0, 75.0],
        "left_eye": [50.0, 75.0],
        "nose": [40.0, 85.0],
        "score": 0.9,
    }
    recorder.record(
        "frame",
        image=np.zeros((180, 320, 3), np.uint8),
        seq=1,
        captured=None,
        used=True,
        head_rotation=np.eye(3),
        faces=[face],
        detect_ms=30.0,
        process_ms=2.0,
    )
    recorder.record(
        "target",
        seq=1,
        detected=True,
        rotation=np.eye(3),
        x=0.0,
        y=0.0,
        face_roll=0.0,
        heard=False,
        voice=None,
        voice_search=None,
        muted_voice=None,
        face_direction=[1.0, 0.0, 0.0],
    )
    recorder.close()

    maps = []
    monkeypatch.setattr(tracking_replay, "_log_map", maps.append)
    rr.init("test_tracking_replay", spawn=False)
    rr.memory_recording()
    tracking_replay.replay(recorder.path)

    assert len(maps) == 1
    peak, value = maps[0].peak()
    assert peak[1] > 0.3 and value > 0.8  # face on the left of the picture
