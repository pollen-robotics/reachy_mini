"""The MuJoCo loop steps head tracking, like the robot loop (#1451)."""

import threading

from reachy_mini.daemon.backend.mujoco.backend import MujocoBackend


def test_mujoco_loop_steps_head_tracking_before_ik() -> None:
    """Each control tick consumes the latest face observation, then runs IK."""
    backend = MujocoBackend(headless=True)
    calls: list[str] = []
    stepped = threading.Event()
    real_ik = backend.update_target_head_joints_from_ik

    def step_head_tracking() -> None:
        calls.append("track")
        if calls.count("track") >= 3:
            stepped.set()

    def update_target_head_joints_from_ik(*args, **kwargs):  # type: ignore[no-untyped-def]
        calls.append("ik")
        return real_ik(*args, **kwargs)

    backend.step_head_tracking = step_head_tracking  # type: ignore[method-assign]
    backend.update_target_head_joints_from_ik = update_target_head_joints_from_ik  # type: ignore[method-assign]
    backend.ik_required = True

    thread = threading.Thread(target=backend.run, daemon=True)
    thread.start()
    try:
        assert stepped.wait(timeout=20.0), "step_head_tracking() was never called"
    finally:
        backend.should_stop.set()
        thread.join(timeout=10.0)
        backend.close()

    first_ik = calls.index("ik") if "ik" in calls else len(calls)
    assert "track" in calls[: first_ik + 1], calls[:10]
