"""Headless MuJoCo still renders the head camera."""

import threading

from reachy_mini.daemon.backend.mujoco.backend import CAMERA_REACHY, MujocoBackend


def test_headless_mujoco_starts_the_head_camera() -> None:
    """Without the viewer, the camera rendering loop still runs."""
    backend = MujocoBackend(headless=True)
    started = threading.Event()
    cameras: list[str] = []

    def rendering_loop(camera_name: str, port: int) -> None:
        cameras.append(camera_name)
        started.set()

    backend.rendering_loop = rendering_loop  # type: ignore[method-assign]
    thread = threading.Thread(target=backend.run, daemon=True)
    thread.start()
    try:
        assert started.wait(timeout=20.0), "head camera not rendered in headless mode"
    finally:
        backend.should_stop.set()
        thread.join(timeout=10.0)
        backend.close()
    assert cameras == [CAMERA_REACHY]
