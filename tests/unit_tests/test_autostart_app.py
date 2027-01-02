import asyncio
import json
import types
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from threading import Event

import pytest
from fastapi import HTTPException

from reachy_mini.apps import AppInfo, SourceKind
from reachy_mini.daemon import jsonrpc_relay, startup_app_config
from reachy_mini.daemon.app.routers import apps as apps_router
from reachy_mini.daemon.app.startup_app import (
    STARTUP_APP_ANTENNA_SETTLE_POLLS,
    AntennaTouchDetector,
    HeadRubDetector,
    _antennas_in_commanded_motion,
    apply_startup_app,
    arm_startup_app_at_boot,
    ensure_startup_app_installed,
    make_startup_app_launcher,
    rearm_startup_app_watcher,
    start_startup_app,
    start_startup_app_if_idle,
    wake_or_start_startup_app_if_idle,
    watch_antennas_for_startup_app,
)
from reachy_mini.daemon.jsonrpc_relay import JsonRpcRelay
from reachy_mini.daemon.robot_app_lock import RobotAppLock
from reachy_mini.io.protocol import MotorControlMode


class StubAppManager:
    """Records install/start calls and serves canned app lists per source."""

    def __init__(self, installed: list[str], catalog: list[str]) -> None:
        self._installed = installed
        self._catalog = catalog
        self.installed_calls: list[str] = []
        self.start_attempts: list[str] = []
        self.started: list[str] = []
        self.evict_remote_values: list[bool] = []
        self.running = False

    async def list_available_apps(self, source: SourceKind) -> list[AppInfo]:
        names = self._installed if source == SourceKind.INSTALLED else self._catalog
        return [AppInfo(name=n, source_kind=source) for n in names]

    async def install_new_app(self, app: AppInfo, logger: object) -> None:
        self.installed_calls.append(app.name)
        self._installed.append(app.name)

    async def remove_app(self, name: str, logger: object) -> None:
        if name in self._installed:
            self._installed.remove(name)

    def is_app_running(self) -> bool:
        return self.running

    async def start_app(self, name: str, *, evict_remote: bool = True) -> None:
        self.start_attempts.append(name)
        if self.running:
            raise RuntimeError("An app is already running")
        self.started.append(name)
        self.evict_remote_values.append(evict_remote)
        self.running = True


class StubBackend:
    """Mutable backend surface used by the antenna watcher tests."""

    def __init__(self) -> None:
        self.ready = Event()
        self.ready.set()
        self.present = [0.0, 0.0]
        self.target_antenna_joint_positions: list[float] | None = [0.0, 0.0]
        self.motor_control_mode = MotorControlMode.Enabled
        self.at_init_pose = True
        self.wake_up_calls = 0
        self.wake_up_forces: list[bool] = []
        self.played_sounds: list[str] = []
        self.goto_target_calls = 0
        self.on_wake_up_callback: Callable[[], None] | None = None
        self.head_joints = [0.0] * 7
        self.antenna_reads = 0

    def get_present_head_joint_positions(self) -> list[float]:
        return self.head_joints

    def get_present_antenna_joint_positions(self) -> list[float]:
        self.antenna_reads += 1
        return self.present

    def get_motor_control_mode(self) -> MotorControlMode:
        return self.motor_control_mode

    def set_motor_control_mode(self, mode: MotorControlMode) -> None:
        self.motor_control_mode = mode

    def is_awake_at_init_pose(self) -> bool:
        return self.motor_control_mode == MotorControlMode.Enabled and self.at_init_pose

    def set_on_wake_up_callback(self, callback: Callable[[], None]) -> None:
        self.on_wake_up_callback = callback

    async def wake_up(self, *, force: bool = False) -> None:
        self.wake_up_calls += 1
        self.wake_up_forces.append(force)
        if self.on_wake_up_callback is not None:
            self.on_wake_up_callback()

    def play_sound(self, sound_file: str) -> None:
        self.played_sounds.append(sound_file)

    async def goto_target(self, *args: object, **kwargs: object) -> None:
        self.goto_target_calls += 1


class StubDaemon:
    """Daemon-like object with just the fields the watcher needs."""

    def __init__(self) -> None:
        self.backend = StubBackend()
        self.robot_app_lock = RobotAppLock()
        self.startup_app_watcher_task: asyncio.Task[None] | None = None
        self.startup_app_lock = asyncio.Lock()


@pytest.mark.asyncio
async def test_already_installed_is_ready_without_install() -> None:
    mgr = StubAppManager(installed=["foo"], catalog=["foo", "bar"])
    assert await ensure_startup_app_installed(mgr, "foo") is True  # type: ignore[arg-type]
    assert mgr.installed_calls == []


@pytest.mark.asyncio
async def test_missing_app_installed_from_catalog() -> None:
    mgr = StubAppManager(installed=[], catalog=["bar"])
    assert await ensure_startup_app_installed(mgr, "bar") is True  # type: ignore[arg-type]
    assert mgr.installed_calls == ["bar"]


@pytest.mark.asyncio
async def test_unknown_app_not_ready_and_not_installed() -> None:
    mgr = StubAppManager(installed=[], catalog=["bar"])
    assert await ensure_startup_app_installed(mgr, "nope") is False  # type: ignore[arg-type]
    assert mgr.installed_calls == []


@pytest.mark.asyncio
async def test_install_failure_returns_false() -> None:
    mgr = StubAppManager(installed=[], catalog=["bar"])

    async def boom(app: AppInfo, logger: object) -> None:
        raise RuntimeError("network down")

    mgr.install_new_app = boom  # type: ignore[assignment]
    assert await ensure_startup_app_installed(mgr, "bar") is False  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_start_calls_start_app() -> None:
    mgr = StubAppManager(installed=["foo"], catalog=[])
    await start_startup_app(mgr, "foo")  # type: ignore[arg-type]
    assert mgr.started == ["foo"]
    assert mgr.evict_remote_values == [False]


def test_antenna_touch_detector_triggers_once_until_release() -> None:
    detector = AntennaTouchDetector(press_delta_rad=0.25, release_delta_rad=0.1)

    assert detector.update((0.0, 0.0)) is False
    assert detector.update((0.20, 0.0)) is False
    assert detector.update((0.26, 0.0)) is True
    assert detector.update((0.30, 0.0)) is False
    assert detector.update((0.05, 0.0)) is False
    assert detector.update((0.0, -0.26)) is True


def test_antenna_touch_detector_uses_present_baseline() -> None:
    detector = AntennaTouchDetector(press_delta_rad=0.25, release_delta_rad=0.1)

    assert detector.update((1.0, -1.0)) is False
    assert detector.update((1.2, -1.0)) is False
    assert detector.update((1.3, -1.0)) is True
    assert detector.update((1.3, -1.0)) is False
    assert detector.update((1.05, -1.0)) is False
    assert detector.update((1.0, -1.3)) is True


def test_antenna_touch_detector_arms_when_idle_pose_is_offset() -> None:
    detector = AntennaTouchDetector(press_delta_rad=0.25, release_delta_rad=0.1)

    assert detector.update((0.18, 0.0)) is False
    assert detector.update((0.40, 0.0)) is False
    assert detector.update((0.44, 0.0)) is True


@pytest.mark.asyncio
async def test_antenna_touch_start_uses_non_evicting_app_start() -> None:
    mgr = StubAppManager(installed=["foo"], catalog=[])
    daemon = StubDaemon()

    assert await start_startup_app_if_idle(mgr, daemon, "foo") is True  # type: ignore[arg-type]

    assert mgr.started == ["foo"]
    assert mgr.evict_remote_values == [False]


@pytest.mark.asyncio
async def test_antenna_touch_start_skips_when_remote_session_is_active() -> None:
    mgr = StubAppManager(installed=["foo"], catalog=[])
    daemon = StubDaemon()
    assert daemon.robot_app_lock.try_acquire_remote("remote") is True

    assert await start_startup_app_if_idle(mgr, daemon, "foo") is False  # type: ignore[arg-type]

    assert mgr.started == []


@pytest.mark.asyncio
async def test_antenna_touch_wakes_sleeping_robot_before_starting_app() -> None:
    mgr = StubAppManager(installed=["foo"], catalog=[])
    daemon = StubDaemon()
    daemon.backend.motor_control_mode = MotorControlMode.Disabled

    assert await wake_or_start_startup_app_if_idle(mgr, daemon, "foo") is True  # type: ignore[arg-type]

    assert daemon.backend.motor_control_mode == MotorControlMode.Enabled
    assert daemon.backend.wake_up_calls == 1
    # force=True: the touch path enables the motors right before waking, which
    # would otherwise satisfy wake_up's own stand-down and swallow the emote.
    # Note the stub rests at the init pose, so this is the exact trap case.
    assert daemon.backend.wake_up_forces == [True]
    assert daemon.backend.played_sounds == []
    assert daemon.backend.goto_target_calls == 0
    assert mgr.started == ["foo"]
    assert mgr.evict_remote_values == [False]


@pytest.mark.asyncio
async def test_antenna_touch_wake_does_not_duplicate_startup_callback() -> None:
    mgr = StubAppManager(installed=["foo"], catalog=[])
    daemon = StubDaemon()
    daemon.backend.motor_control_mode = MotorControlMode.Disabled
    daemon.backend.on_wake_up_callback = make_startup_app_launcher(
        mgr,
        "foo",  # type: ignore[arg-type]
    )

    assert await wake_or_start_startup_app_if_idle(mgr, daemon, "foo") is True  # type: ignore[arg-type]

    assert daemon.backend.wake_up_calls == 1
    assert mgr.start_attempts == ["foo"]
    assert mgr.started == ["foo"]
    assert mgr.evict_remote_values == [False]


@pytest.mark.asyncio
async def test_antenna_touch_plays_awake_sound_before_starting_app() -> None:
    mgr = StubAppManager(installed=["foo"], catalog=[])
    daemon = StubDaemon()

    assert await wake_or_start_startup_app_if_idle(mgr, daemon, "foo") is True  # type: ignore[arg-type]

    assert daemon.backend.wake_up_calls == 0
    assert daemon.backend.played_sounds == ["wake_up.wav"]
    assert daemon.backend.goto_target_calls == 0
    assert mgr.started == ["foo"]
    assert mgr.evict_remote_values == [False]


@pytest.mark.asyncio
async def test_antenna_touch_full_wake_when_enabled_but_off_pose() -> None:
    """Motors on but parked off init (e.g. crashed app): full wake, not cue.

    Locks the behavior change that came with routing this path through
    ``is_awake_at_init_pose``: the old ``motor_mode == Disabled`` branch would
    have played the cue and left the robot askew for the whole session.
    """
    mgr = StubAppManager(installed=["foo"], catalog=[])
    daemon = StubDaemon()
    daemon.backend.at_init_pose = False

    assert await wake_or_start_startup_app_if_idle(mgr, daemon, "foo") is True  # type: ignore[arg-type]

    assert daemon.backend.wake_up_calls == 1
    assert daemon.backend.wake_up_forces == [True]
    assert daemon.backend.played_sounds == []
    assert mgr.started == ["foo"]


@pytest.mark.asyncio
async def test_antenna_watcher_starts_app_on_touch() -> None:
    mgr = StubAppManager(installed=["foo"], catalog=[])
    daemon = StubDaemon()
    task = asyncio.create_task(
        watch_antennas_for_startup_app(
            mgr,  # type: ignore[arg-type]
            daemon,  # type: ignore[arg-type]
            "foo",
            idle_poll_interval_s=0.01,
            blocked_poll_interval_s=0.01,
        )
    )

    try:
        await asyncio.sleep(0.03)
        daemon.backend.present = [0.30, 0.0]
        await asyncio.sleep(0.03)

        assert mgr.started == ["foo"]
        assert mgr.evict_remote_values == [False]
        assert daemon.backend.played_sounds == ["wake_up.wav"]
        assert daemon.backend.goto_target_calls == 0
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


async def _wait_until(condition: Callable[[], bool], timeout_s: float = 5.0) -> None:
    """Wait for the watcher to get there, however slow the machine is."""
    async with asyncio.timeout(timeout_s):
        while not condition():
            await asyncio.sleep(0.001)


async def _wait_for_polls(backend: StubBackend, polls: int) -> None:
    """Let the watcher read the antennas ``polls`` more times."""
    target = backend.antenna_reads + polls
    await _wait_until(lambda: backend.antenna_reads >= target)


@pytest.mark.asyncio
async def test_antenna_watcher_ignores_the_drop_when_the_motors_switch_off() -> None:
    mgr = StubAppManager(installed=["foo"], catalog=[])
    daemon = StubDaemon()
    task = asyncio.create_task(
        watch_antennas_for_startup_app(
            mgr,  # type: ignore[arg-type]
            daemon,  # type: ignore[arg-type]
            "foo",
            idle_poll_interval_s=0.01,
            blocked_poll_interval_s=0.01,
        )
    )

    try:
        await _wait_for_polls(daemon.backend, 2)
        # The end of a go-to-sleep: the motors go off and the antennas drop
        # under their own weight, with no command.
        daemon.backend.motor_control_mode = MotorControlMode.Disabled
        for position in (0.1, 0.2, 0.3, 0.4):
            await _wait_for_polls(daemon.backend, 1)
            daemon.backend.present = [position, -position]
        await _wait_for_polls(daemon.backend, 2 * STARTUP_APP_ANTENNA_SETTLE_POLLS)
        assert mgr.started == []

        # A touch from where they came to rest still starts the app.
        daemon.backend.present = [0.7, -0.4]
        await _wait_until(lambda: bool(mgr.started))
        assert mgr.started == ["foo"]
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


def _count_rubs(
    detector: HeadRubDetector,
    readings: list[tuple[float, float, float | None]],
    asleep: bool = True,
) -> int:
    """Feed (time, head yaw, gyro x) readings; return how many rubs were reported."""
    return sum(
        detector.update(
            t, [yaw] + [0.5] * 6, None if gx is None else [gx, 0.0, 0.0], asleep
        )
        for t, yaw, gx in readings
    )


@pytest.mark.parametrize(
    ("turn_rad", "asleep", "rubs"),
    [(0.018, True, 1), (0.005, True, 0), (0.018, False, 0)],
)
def test_head_rub_detector_counts_a_clear_turn_of_a_sleeping_head(
    turn_rad: float, asleep: bool, rubs: int
) -> None:
    """A firm rub counts once; encoder noise and an awake robot's moves do not."""
    readings = [(i / 10, 0.0 if i < 60 else turn_rad, None) for i in range(80)]
    assert _count_rubs(HeadRubDetector(), readings, asleep) == rubs


def test_head_rub_detector_ignores_the_head_sinking_as_it_falls_asleep() -> None:
    sinking = [(i / 10, min(i * 0.01, 0.2), None) for i in range(80)]
    assert _count_rubs(HeadRubDetector(), sinking) == 0


@pytest.mark.parametrize(
    ("shake_rad_s", "shaking_s", "rubs"),
    [(0.06, 3.0, 1), (0.3, 0.3, 0), (0.01, 3.0, 0)],
)
@pytest.mark.parametrize("rate_hz", [10, 25])
def test_head_rub_detector_counts_a_gentle_shake_that_keeps_going(
    shake_rad_s: float, shaking_s: float, rubs: int, rate_hz: int
) -> None:
    """A lasting shake counts with no turn; a single knock and IMU noise do not."""
    readings = []
    for i in range(10 * rate_hz):
        t = i / rate_hz
        shaking = 5.0 <= t < 5.0 + shaking_s
        readings.append((t, 0.0, shake_rad_s * (-1) ** i if shaking else 0.0))
    assert _count_rubs(HeadRubDetector(), readings) == rubs


HEAD_RUB_TAKES = sorted((Path(__file__).parent / "data" / "head_rubs").glob("*.json"))


@pytest.mark.parametrize("path", HEAD_RUB_TAKES, ids=lambda p: p.stem)
def test_head_rub_detector_on_recordings(path: Path) -> None:
    """Recorded rubs count, the rest does not, wherever the 10 Hz polls fall."""
    take = json.loads(path.read_text(encoding="utf-8"))
    samples = take["samples"]
    detected = []
    for phase in range(10):
        detector = HeadRubDetector()
        next_poll = phase / 100
        rubs = 0
        for sample, following in zip(samples, samples[1:]):
            # Each poll reads the latest sample.
            while next_poll < following["t"]:
                rubs += detector.update(
                    next_poll, sample["joints"], sample["gyro"], asleep=True
                )
                next_poll += 0.1
        detected.append(rubs > 0)
    assert detected == [take["gesture"].endswith("_rub")] * 10


@pytest.mark.asyncio
async def test_watcher_wakes_and_starts_app_on_head_rub() -> None:
    mgr = StubAppManager(installed=["foo"], catalog=[])
    daemon = StubDaemon()
    daemon.backend.motor_control_mode = MotorControlMode.Disabled
    daemon.backend.at_init_pose = False
    task = asyncio.create_task(
        watch_antennas_for_startup_app(
            mgr,  # type: ignore[arg-type]
            daemon,  # type: ignore[arg-type]
            "foo",
            head_rub=HeadRubDetector(settle_s=0.05),
            idle_poll_interval_s=0.01,
            blocked_poll_interval_s=0.01,
        )
    )

    try:
        await asyncio.sleep(0.1)
        assert mgr.started == []
        daemon.backend.head_joints = [0.02] + [0.0] * 6
        await _wait_until(lambda: bool(mgr.started))

        assert daemon.backend.wake_up_calls == 1
        assert mgr.started == ["foo"]
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


@pytest.mark.asyncio
async def test_watcher_ignores_head_moves_while_the_motors_are_on() -> None:
    mgr = StubAppManager(installed=["foo"], catalog=[])
    daemon = StubDaemon()
    task = asyncio.create_task(
        watch_antennas_for_startup_app(
            mgr,  # type: ignore[arg-type]
            daemon,  # type: ignore[arg-type]
            "foo",
            head_rub=HeadRubDetector(settle_s=0.0),
            idle_poll_interval_s=0.01,
            blocked_poll_interval_s=0.01,
        )
    )

    try:
        for yaw in (0.0, 0.05, 0.1, 0.0):
            daemon.backend.head_joints = [yaw] + [0.0] * 6
            await asyncio.sleep(0.03)
        assert mgr.started == []
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


@pytest.mark.asyncio
async def test_antenna_watcher_resets_detector_after_start_failure() -> None:
    mgr = StubAppManager(installed=["foo"], catalog=[])
    daemon = StubDaemon()
    detector = AntennaTouchDetector()

    async def boom(name: str, *, evict_remote: bool = True) -> None:
        mgr.start_attempts.append(name)
        raise RuntimeError("start failed")

    mgr.start_app = boom  # type: ignore[assignment]
    task = asyncio.create_task(
        watch_antennas_for_startup_app(
            mgr,  # type: ignore[arg-type]
            daemon,  # type: ignore[arg-type]
            "foo",
            detector=detector,
            idle_poll_interval_s=0.01,
            blocked_poll_interval_s=1.0,
        )
    )

    try:
        await asyncio.sleep(0.03)
        daemon.backend.present = [0.30, 0.0]
        for _ in range(20):
            if mgr.start_attempts:
                break
            await asyncio.sleep(0.01)

        assert mgr.start_attempts == ["foo"]
        assert detector._reference is None
        assert detector._armed is False
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


@pytest.mark.asyncio
async def test_antenna_watcher_wakes_from_baseline_when_target_is_missing() -> None:
    mgr = StubAppManager(installed=["foo"], catalog=[])
    daemon = StubDaemon()
    daemon.backend.motor_control_mode = MotorControlMode.Disabled
    daemon.backend.target_antenna_joint_positions = None
    task = asyncio.create_task(
        watch_antennas_for_startup_app(
            mgr,  # type: ignore[arg-type]
            daemon,  # type: ignore[arg-type]
            "foo",
            idle_poll_interval_s=0.01,
            blocked_poll_interval_s=0.01,
        )
    )

    try:
        await asyncio.sleep(0.03)
        daemon.backend.present = [0.30, 0.0]
        for _ in range(50):
            if mgr.started:
                break
            await asyncio.sleep(0.01)

        assert daemon.backend.wake_up_calls == 1
        assert mgr.started == ["foo"]
        assert mgr.evict_remote_values == [False]
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


@pytest.mark.asyncio
async def test_antenna_watcher_does_not_start_while_app_is_running() -> None:
    mgr = StubAppManager(installed=["foo"], catalog=[])
    mgr.running = True
    daemon = StubDaemon()
    daemon.backend.present = [0.30, 0.0]
    task = asyncio.create_task(
        watch_antennas_for_startup_app(
            mgr,  # type: ignore[arg-type]
            daemon,  # type: ignore[arg-type]
            "foo",
            idle_poll_interval_s=0.01,
            blocked_poll_interval_s=0.01,
        )
    )

    try:
        await asyncio.sleep(0.05)
        assert mgr.started == []
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


@pytest.mark.asyncio
async def test_start_failure_is_swallowed() -> None:
    mgr = StubAppManager(installed=["foo"], catalog=[])

    async def boom(name: str, *, evict_remote: bool = True) -> None:
        raise RuntimeError("an app is already running")

    mgr.start_app = boom  # type: ignore[assignment]
    await start_startup_app(mgr, "foo")  # must not raise  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_launcher_starts_app_once_across_multiple_wakes() -> None:
    mgr = StubAppManager(installed=["foo"], catalog=[])
    launch = make_startup_app_launcher(mgr, "foo")  # type: ignore[arg-type]

    # Simulate several wake-ups; only the first should launch the app.
    launch()
    launch()
    launch()
    await asyncio.sleep(0)  # let the scheduled task(s) run

    assert mgr.started == ["foo"]


@pytest.fixture
def config_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Point the startup-app config at a temp file."""
    path = tmp_path / "daemon_config.json"
    monkeypatch.setattr(startup_app_config, "_config_path", lambda: path)
    return path


def test_config_round_trip(config_file: Path) -> None:
    assert startup_app_config.get_startup_app() is None  # missing file
    startup_app_config.set_startup_app("foo")
    assert startup_app_config.get_startup_app() == "foo"
    startup_app_config.set_startup_app("bar")
    assert startup_app_config.get_startup_app() == "bar"


def test_config_clear(config_file: Path) -> None:
    startup_app_config.set_startup_app("foo")
    startup_app_config.set_startup_app(None)
    assert startup_app_config.get_startup_app() is None


def test_config_corrupt_file_reads_as_none(config_file: Path) -> None:
    config_file.write_text("{ not json")
    assert startup_app_config.get_startup_app() is None


def _stub_request(daemon: object) -> object:
    """Minimal Request stand-in exposing app.state.daemon."""
    state = types.SimpleNamespace(daemon=daemon)
    return types.SimpleNamespace(app=types.SimpleNamespace(state=state))


@pytest.mark.asyncio
async def test_set_startup_app_endpoint_rejects_uninstalled(config_file: Path) -> None:
    mgr = StubAppManager(installed=["foo"], catalog=["bar"])
    request = _stub_request(StubDaemon())
    with pytest.raises(HTTPException) as exc:
        await apps_router.set_startup_app(
            apps_router.StartupApp(startup_app="bar"), request, mgr  # type: ignore[arg-type]
        )
    assert exc.value.status_code == 400
    assert startup_app_config.get_startup_app() is None  # nothing persisted


@pytest.mark.asyncio
async def test_set_startup_app_endpoint_persists_and_rearms(config_file: Path) -> None:
    mgr = StubAppManager(installed=["foo"], catalog=[])
    request = _stub_request(StubDaemon())
    result = await apps_router.set_startup_app(
        apps_router.StartupApp(startup_app="foo"), request, mgr  # type: ignore[arg-type]
    )
    task = request.app.state.daemon.startup_app_watcher_task  # type: ignore[attr-defined]
    try:
        assert result.startup_app == "foo"
        assert startup_app_config.get_startup_app() == "foo"
        assert (await apps_router.get_startup_app()).startup_app == "foo"
        # Applied live: a watcher was armed without a restart.
        assert task is not None
    finally:
        if task is not None:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task


@pytest.mark.asyncio
async def test_set_startup_app_endpoint_clears_with_null(config_file: Path) -> None:
    startup_app_config.set_startup_app("foo")
    mgr = StubAppManager(installed=["foo"], catalog=[])
    request = _stub_request(StubDaemon())
    result = await apps_router.set_startup_app(
        apps_router.StartupApp(startup_app=None), request, mgr  # type: ignore[arg-type]
    )
    assert result.startup_app is None
    assert startup_app_config.get_startup_app() is None
    assert request.app.state.daemon.startup_app_watcher_task is None  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_rearm_arms_watcher_and_wake_hook_for_installed_app() -> None:
    mgr = StubAppManager(installed=["foo"], catalog=[])
    daemon = StubDaemon()

    task = await rearm_startup_app_watcher(mgr, daemon, "foo", None)  # type: ignore[arg-type]
    try:
        assert task is not None
        # The one-shot wake launcher is re-set and starts the new app on wake.
        assert daemon.backend.on_wake_up_callback is not None
        await daemon.backend.wake_up()
        await asyncio.sleep(0)
        assert mgr.started == ["foo"]
    finally:
        if task is not None:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task


@pytest.mark.asyncio
async def test_rearm_cancels_previous_watcher() -> None:
    mgr = StubAppManager(installed=["foo", "bar"], catalog=[])
    daemon = StubDaemon()

    first = await rearm_startup_app_watcher(mgr, daemon, "foo", None)  # type: ignore[arg-type]
    second = await rearm_startup_app_watcher(mgr, daemon, "bar", first)  # type: ignore[arg-type]
    try:
        assert first is not None and first.cancelled()
        assert second is not None and not second.done()
    finally:
        if second is not None:
            second.cancel()
            with suppress(asyncio.CancelledError):
                await second


@pytest.mark.asyncio
async def test_rearm_with_none_cancels_and_neutralizes_wake_hook() -> None:
    mgr = StubAppManager(installed=["foo"], catalog=[])
    daemon = StubDaemon()

    first = await rearm_startup_app_watcher(mgr, daemon, "foo", None)  # type: ignore[arg-type]
    cleared = await rearm_startup_app_watcher(mgr, daemon, None, first)  # type: ignore[arg-type]

    assert cleared is None
    assert first is not None and first.cancelled()
    # A later wake must not start anything after the startup app is cleared.
    await daemon.backend.wake_up()
    await asyncio.sleep(0)
    assert mgr.started == []


@pytest.mark.asyncio
async def test_rearm_unknown_app_arms_nothing() -> None:
    mgr = StubAppManager(installed=["foo"], catalog=[])
    daemon = StubDaemon()

    task = await rearm_startup_app_watcher(mgr, daemon, "nope", None)  # type: ignore[arg-type]
    assert task is None


def test_commanded_motion_detects_moving_target() -> None:
    # Sleep swing: target jumps far between polls -> commanded motion.
    assert _antennas_in_commanded_motion((-0.17, 0.17), (-0.5, 0.5)) is True


def test_commanded_motion_false_for_stable_target() -> None:
    # Idle target barely changes (below eps) -> not commanded motion, so a
    # physical push (present-only) can still be detected.
    assert _antennas_in_commanded_motion((-0.17, 0.17), (-0.17, 0.171)) is False


def test_commanded_motion_false_when_sample_missing() -> None:
    assert _antennas_in_commanded_motion(None, (0.0, 0.0)) is False
    assert _antennas_in_commanded_motion((0.0, 0.0), None) is False


@pytest.mark.asyncio
async def test_remove_app_clears_startup_app(
    config_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    startup_app_config.set_startup_app("foo")
    monkeypatch.setattr(apps_router.bg_job_register, "run_command", lambda *a, **k: "j1")
    request = _stub_request(StubDaemon())
    await apps_router.remove_app(
        "foo", request, StubAppManager(installed=["foo"], catalog=[])  # type: ignore[arg-type]
    )
    assert startup_app_config.get_startup_app() is None
    assert request.app.state.daemon.startup_app_watcher_task is None  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_remove_other_app_keeps_startup_app(
    config_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    startup_app_config.set_startup_app("foo")
    monkeypatch.setattr(apps_router.bg_job_register, "run_command", lambda *a, **k: "j1")
    request = _stub_request(StubDaemon())
    await apps_router.remove_app(
        "bar", request, StubAppManager(installed=["foo", "bar"], catalog=[])  # type: ignore[arg-type]
    )
    assert startup_app_config.get_startup_app() == "foo"


async def _rpc(relay: JsonRpcRelay, method: str, params: dict[str, object]) -> dict:  # type: ignore[type-arg]
    replies: list[dict] = []  # type: ignore[type-arg]
    frame = {"jsonrpc": "2.0", "id": "1", "method": method, "params": params}
    await relay.handle(json.dumps(frame), replies.append)
    return replies[0]


@pytest.mark.asyncio
async def test_relay_sets_and_clears_the_startup_app(config_file: Path) -> None:
    """apps.set_startup persists and arms like the REST route; null clears."""
    daemon = StubDaemon()
    mgr = StubAppManager(installed=["foo"], catalog=[])
    relay = JsonRpcRelay(mgr, broadcast=lambda _: None, daemon=daemon)  # type: ignore[arg-type]

    reply = await _rpc(relay, "apps.set_startup", {"name": "foo"})
    assert reply["result"] == {"name": "foo"}
    assert (await _rpc(relay, "apps.get_startup", {}))["result"] == {"name": "foo"}
    assert daemon.startup_app_watcher_task is not None

    reply = await _rpc(relay, "apps.set_startup", {"name": "nope"})
    assert reply["error"]["data"]["reason"] == "not_installed"
    assert startup_app_config.get_startup_app() == "foo"

    reply = await _rpc(relay, "apps.set_startup", {"name": None})
    assert reply["result"] == {"name": None}
    assert startup_app_config.get_startup_app() is None
    assert daemon.startup_app_watcher_task is None


@pytest.mark.asyncio
async def test_relay_set_startup_requires_the_name_key(config_file: Path) -> None:
    """A bare {} is rejected rather than read as null (which would clear it)."""
    startup_app_config.set_startup_app("foo")
    mgr = StubAppManager(installed=["foo"], catalog=[])
    relay = JsonRpcRelay(mgr, broadcast=lambda _: None, daemon=StubDaemon())  # type: ignore[arg-type]

    reply = await _rpc(relay, "apps.set_startup", {})
    assert reply["error"]["data"]["reason"] == "invalid_params"
    assert startup_app_config.get_startup_app() == "foo"


@pytest.mark.asyncio
async def test_relay_remove_clears_the_startup_app(
    config_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """apps.remove of the startup app clears it first, like the REST route."""
    daemon = StubDaemon()
    mgr = StubAppManager(installed=["foo"], catalog=[])
    mgr.current_app = None  # type: ignore[attr-defined]
    relay = JsonRpcRelay(mgr, broadcast=lambda _: None, daemon=daemon)  # type: ignore[arg-type]
    await _rpc(relay, "apps.set_startup", {"name": "foo"})
    assert daemon.startup_app_watcher_task is not None
    monkeypatch.setattr(
        jsonrpc_relay.bg_job_register, "run_command", lambda *a, **k: "j1"
    )

    reply = await _rpc(relay, "apps.remove", {"name": "foo"})
    assert reply["result"] == {"job_id": "j1"}
    assert startup_app_config.get_startup_app() is None
    assert daemon.startup_app_watcher_task is None


@pytest.mark.asyncio
async def test_concurrent_startup_app_changes_leave_one_watcher(
    config_file: Path,
) -> None:
    """Overlapping set/clear must not leak a watcher the daemon no longer holds."""
    daemon = StubDaemon()
    mgr = StubAppManager(installed=["foo"], catalog=[])
    await apply_startup_app(mgr, daemon, "foo")  # armed, as after boot

    await asyncio.gather(
        apply_startup_app(mgr, daemon, "foo"),
        apply_startup_app(mgr, daemon, None),
    )

    watchers = [
        t
        for t in asyncio.all_tasks()
        if not t.done() and "watch_antennas" in repr(t.get_coro())
    ]
    try:
        assert startup_app_config.get_startup_app() is None
        assert daemon.startup_app_watcher_task is None
        assert watchers == []
    finally:
        for t in watchers:
            t.cancel()


@pytest.mark.asyncio
async def test_boot_arms_the_startup_app_read_before_start(config_file: Path) -> None:
    """Nothing changed during start(): boot arms the watcher."""
    startup_app_config.set_startup_app("foo")
    daemon = StubDaemon()
    await arm_startup_app_at_boot(
        StubAppManager(installed=["foo"], catalog=[]), daemon, "foo"  # type: ignore[arg-type]
    )
    task = daemon.startup_app_watcher_task
    assert task is not None
    task.cancel()
    with suppress(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
@pytest.mark.parametrize("changed_to", [None, "foo"])
async def test_boot_keeps_a_startup_app_change_made_during_start(
    config_file: Path, changed_to: str | None
) -> None:
    """A client clearing or re-setting it during start() wins; boot arms no extra watcher."""
    startup_app_config.set_startup_app("foo")  # what boot read
    daemon = StubDaemon()
    mgr = StubAppManager(installed=["foo"], catalog=[])
    await apply_startup_app(mgr, daemon, changed_to)  # relay, mid wake-up
    armed = daemon.startup_app_watcher_task

    await arm_startup_app_at_boot(mgr, daemon, "foo")  # type: ignore[arg-type]

    try:
        assert daemon.startup_app_watcher_task is armed
        watchers = [
            t
            for t in asyncio.all_tasks()
            if not t.done() and "watch_antennas" in repr(t.get_coro())
        ]
        assert watchers == ([] if armed is None else [armed])
    finally:
        if armed is not None:
            armed.cancel()
