"""Tests for the face-tracking session recorder."""

import json
import threading
from pathlib import Path

import numpy as np
import pytest

from reachy_mini.media.camera_constants import ReachyMiniLiteCamSpecs
from reachy_mini.vision.face_tracking import FaceTracker, _DetectionWorker
from reachy_mini.vision.tracking_recorder import RECORD_ENV, TrackingRecorder


def _events(session: Path) -> list[dict]:
    return [
        json.loads(line) for line in (session / "events.jsonl").read_text().splitlines()
    ]


def test_raw_session_round_trips(tmp_path: Path) -> None:
    """Events land in order with their pictures, numpy values as plain JSON."""
    recorder = TrackingRecorder(tmp_path, "raw")
    image = np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3)
    recorder.record("camera", K=np.eye(3), width=6, height=4)
    recorder.record("frame", image, seq=np.int64(1), faces=[])
    recorder.record("frame", image[::-1].copy(), seq=2, faces=[])
    recorder.close()

    events = _events(recorder.path)
    assert [e["kind"] for e in events] == ["camera", "frame", "frame", "closed"]
    assert events[0]["K"] == np.eye(3).tolist()
    assert events[1]["seq"] == 1 and events[1]["image"] == 0
    assert events[2]["image"] == 1 and events[2]["image_shape"] == [4, 6, 3]
    assert events[-1]["dropped"] == 0
    frames = np.fromfile(recorder.path / "frames.bgr", dtype=np.uint8).reshape(
        2, 4, 6, 3
    )
    np.testing.assert_array_equal(frames[0], image)
    np.testing.assert_array_equal(frames[1], image[::-1])
    meta = json.loads((recorder.path / "meta.json").read_text())
    assert meta["images"] == "raw"


def test_jpeg_session_writes_one_file_per_picture(tmp_path: Path) -> None:
    """In jpeg mode each picture is its own file, named by its index."""
    recorder = TrackingRecorder(tmp_path, "jpeg")
    for _ in range(2):
        recorder.record("frame", np.full((8, 16, 3), 128, dtype=np.uint8))
    recorder.close()
    for name in ("000000.jpg", "000001.jpg"):
        assert (recorder.path / "frames" / name).read_bytes()[:2] == b"\xff\xd8"
    assert not (recorder.path / "frames.bgr").exists()
    assert _events(recorder.path)[-1]["kind"] == "closed"


def test_recording_is_off_unless_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    """No environment variable, no recorder."""
    monkeypatch.delenv(RECORD_ENV, raising=False)
    assert TrackingRecorder.from_env() is None


def test_published_targets_are_recorded_with_the_rules_state(tmp_path: Path) -> None:
    """Each target is recorded with what the rules knew when they chose it."""
    tracker = FaceTracker()
    recorder = TrackingRecorder(tmp_path, "none")
    tracker._recorder = recorder
    worker = _DetectionWorker(
        ReachyMiniLiteCamSpecs(), tracker, threading.Event(), threading.Event()
    )
    worker._voice = (0.5, 1.0)
    worker._publish(detected=False)
    recorder.close()

    target = next(e for e in _events(recorder.path) if e["kind"] == "target")
    assert target["seq"] == 1 and not target["detected"]
    assert target["rotation"] == np.eye(3).tolist()
    assert target["voice"] == [0.5, 1.0]
    assert target["face_direction"] is None
