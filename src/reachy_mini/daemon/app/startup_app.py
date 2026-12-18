"""Helpers for daemon startup-app installation and idle launch (antenna, wake word)."""

import asyncio
import concurrent.futures
import logging
import time
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from reachy_mini.apps import SourceKind
from reachy_mini.apps.manager import AppManager
from reachy_mini.apps.sources.app_update_checker import (
    check_app_update,
    get_hf_install_info,
)
from reachy_mini.daemon import startup_app_config
from reachy_mini.daemon.robot_app_lock import RobotAppLockState
from reachy_mini.io.protocol import MotorControlMode

if TYPE_CHECKING:
    from reachy_mini.daemon.daemon import Daemon
    from reachy_mini.media.wake_word import WakeWordDetector

logger = logging.getLogger(__name__)

STARTUP_APP_ANTENNA_IDLE_POLL_INTERVAL_S = 0.1
STARTUP_APP_ANTENNA_BLOCKED_POLL_INTERVAL_S = 0.5
# Per-poll target shift above this means a commanded move (not a physical touch).
STARTUP_APP_ANTENNA_MOTION_EPS_RAD = 0.02
# After the motors switch on or off, polls the antennas must hold still (within
# the motion eps) before the watcher takes their new rest position.
STARTUP_APP_ANTENNA_SETTLE_POLLS = 5
CONVERSATION_APP_NAME = "reachy_mini_conversation_app"
POST_UPDATE_CHECK_TIMEOUT_S = 3.0
WAKE_WORD_START_RETRY_S = 60.0


async def ensure_startup_app_installed(app_manager: AppManager, name: str) -> bool:
    """Install ``name`` from the catalog if it isn't already installed.

    Runs before wake-up so a long download/install doesn't leave the robot
    awake and idle. Installing needs no robot, only the apps venv. Best-effort:
    returns True if the app is ready to start, False (logged) on any failure.
    """
    try:
        installed = await app_manager.list_available_apps(SourceKind.INSTALLED)
        if any(a.name == name for a in installed):
            return True

        catalog = await app_manager.list_available_apps(SourceKind.HF_SPACE)
        match = next((a for a in catalog if a.name == name), None)
        if match is None:
            logger.error(f"Startup app '{name}' not installed and not in catalog")
            return False

        logger.info(f"Installing startup app: {name}")
        await app_manager.install_new_app(match, logger)
        return True
    except Exception as e:
        logger.error(f"Failed to install startup app '{name}': {e}")
        return False


async def update_conversation_app_after_daemon_update(
    app_manager: AppManager, version: str
) -> None:
    """On the first boot of a new daemon version, update the conversation app.

    A daemon update bumps the SDK in the apps venv but not the apps, so an
    installed conversation app may lag behind it, startup app or not. Only
    updates when the Hub has a newer one. Best-effort: on failure the version
    is not recorded, so the next boot tries again.
    """
    if startup_app_config.get_last_booted_version() == version:
        return
    updating = False
    try:
        installed = await app_manager.list_available_apps(SourceKind.INSTALLED)
        app = next((a for a in installed if a.name == CONVERSATION_APP_NAME), None)
        # Not from the Hub (local or git install): nothing to update it from.
        if app is not None and get_hf_install_info(
            CONVERSATION_APP_NAME,
            app_manager.wireless_version,
            app_manager.desktop_app_daemon,
        ):
            # Short cap: an offline robot retries on every boot, before the API.
            info = await asyncio.wait_for(
                check_app_update(
                    app,
                    wireless_version=app_manager.wireless_version,
                    desktop_app_daemon=app_manager.desktop_app_daemon,
                ),
                POST_UPDATE_CHECK_TIMEOUT_S,
            )
            if info is None:
                raise RuntimeError("could not check for an update")
            if info.update_available:
                logger.info(f"Updating {CONVERSATION_APP_NAME} after daemon update")
                updating = True
                await app_manager.update_app(CONVERSATION_APP_NAME, logger)
        startup_app_config.set_last_booted_version(version)
    except Exception as e:
        logger.error(f"Post-update check of {CONVERSATION_APP_NAME} failed: {e!r}")
        if updating:
            # update_app uninstalls before installing: don't leave it missing.
            await ensure_startup_app_installed(app_manager, CONVERSATION_APP_NAME)


async def start_startup_app(app_manager: AppManager, name: str) -> None:
    """Start ``name`` after wake-up. Best-effort: failures are logged, not raised."""
    try:
        logger.info(f"Auto-starting app: {name}")
        await app_manager.start_app(name, evict_remote=False)
    except Exception as e:
        logger.error(f"Failed to auto-start app '{name}': {e}")


def make_startup_app_launcher(app_manager: AppManager, name: str) -> Callable[[], None]:
    """Build a one-shot, synchronous callback that launches the startup app.

    Wired into the backend's wake-up hook so the app starts after the robot
    first wakes, however that wake is triggered. Fires once and schedules the
    async start as a task so the wake sequence is not blocked.
    """
    launched = False

    def launch() -> None:
        nonlocal launched
        if launched:
            return
        launched = True
        asyncio.create_task(start_startup_app(app_manager, name))

    return launch


@dataclass
class AntennaTouchDetector:
    """Hysteresis detector for antenna touches relative to the idle pose."""

    press_delta_rad: float = 0.25
    release_delta_rad: float = 0.10
    _reference: tuple[float, float] | None = None
    _armed: bool = False

    def reset(self) -> None:
        """Disarm until both antennas are back near their target positions."""
        self._reference = None
        self._armed = False

    def update(
        self,
        present: tuple[float, float],
    ) -> bool:
        """Return True once when either antenna is pushed away from reference."""
        if self._reference is None:
            self._reference = present
            self._armed = True
            return False

        assert self._reference is not None
        delta = max(abs(p - r) for p, r in zip(present, self._reference))

        if not self._armed:
            if delta <= self.release_delta_rad:
                self._armed = True
            return False

        if delta >= self.press_delta_rad:
            self._armed = False
            return True

        return False


def _as_antenna_pair(values: Any) -> tuple[float, float] | None:
    """Convert a backend antenna vector to a typed pair, or None if missing."""
    if values is None:
        return None

    try:
        return (float(values[0]), float(values[1]))
    except (IndexError, TypeError, ValueError):
        return None


def _read_current_antenna_pair(backend: Any) -> tuple[float, float] | None:
    """Read cached antenna positions when available, falling back to backend API."""
    current = _as_antenna_pair(
        getattr(backend, "current_antenna_joint_positions", None)
    )
    if current is not None:
        return current

    return _as_antenna_pair(backend.get_present_antenna_joint_positions())


def _antennas_in_commanded_motion(
    prev: tuple[float, float] | None,
    cur: tuple[float, float] | None,
    eps: float = STARTUP_APP_ANTENNA_MOTION_EPS_RAD,
) -> bool:
    """Whether the commanded antenna target moved between two polls.

    A commanded move shifts the target; a physical push moves only present.
    """
    if prev is None or cur is None:
        return False
    return max(abs(c - p) for c, p in zip(cur, prev)) > eps


def _startup_app_slot_is_free(app_manager: AppManager, daemon: "Daemon") -> bool:
    """Return whether no managed local or remote app currently owns the robot."""
    return (
        not app_manager.is_app_running()
        and daemon.robot_app_lock.status().state == RobotAppLockState.FREE
    )


async def start_startup_app_if_idle(
    app_manager: AppManager,
    daemon: "Daemon",
    name: str,
    source: str = "antenna touch",
) -> bool:
    """Start the startup app only if the managed app slot is still free."""
    if not _startup_app_slot_is_free(app_manager, daemon):
        return False

    try:
        logger.info(f"Auto-starting app from {source}: {name}")
        await app_manager.start_app(name, evict_remote=False)
        return True
    except Exception as e:
        logger.error(f"Failed to auto-start app '{name}' from {source}: {e}")
        return False


async def wake_or_start_startup_app_if_idle(
    app_manager: AppManager,
    daemon: "Daemon",
    name: str,
    source: str = "antenna touch",
) -> bool:
    """Wake a sleeping idle robot, then start the startup app if still idle."""
    if not _startup_app_slot_is_free(app_manager, daemon):
        return False

    backend = daemon.backend
    if backend is None:
        return False

    try:
        # Decide before touching the motors: enabling them pins the targets
        # to the measured pose, which for a robot resting at init could flip
        # the awake predicate and turn the wake below into a silent no-op.
        if backend.is_awake_at_init_pose():
            # Already up: just ack the touch with the wake sound.
            backend.play_sound("wake_up.wav")
        else:
            logger.info(f"Waking up from {source} before starting app: {name}")
            backend.set_motor_control_mode(MotorControlMode.Enabled)
            # force: the predicate above already ruled a wake is due, and the
            # set_motor_control_mode may have satisfied wake_up's own check.
            await backend.wake_up(force=True)
            # wake_up() may fire the daemon-level startup-app callback, which
            # schedules the same app start as a task. Yield once so that task
            # can acquire the app slot before this antenna path checks it.
            await asyncio.sleep(0)
            if not _startup_app_slot_is_free(app_manager, daemon):
                return True

        return await start_startup_app_if_idle(app_manager, daemon, name, source)
    except Exception as e:
        logger.error(f"Failed to wake/start app '{name}' from {source}: {e}")
        return False


async def watch_antennas_for_startup_app(
    app_manager: AppManager,
    daemon: "Daemon",
    name: str,
    *,
    detector: AntennaTouchDetector | None = None,
    idle_poll_interval_s: float = STARTUP_APP_ANTENNA_IDLE_POLL_INTERVAL_S,
    blocked_poll_interval_s: float = STARTUP_APP_ANTENNA_BLOCKED_POLL_INTERVAL_S,
) -> None:
    """Start the startup app when an idle robot receives an antenna touch."""
    detector = detector or AntennaTouchDetector()
    detector.reset()
    prev_target: tuple[float, float] | None = None
    # When the motors switch off (the end of a go-to-sleep), the antennas can
    # drop under their own weight with no command: that is no touch. Each
    # switch holds the detector until they rest again, then re-references it.
    prev_mode: Any = None
    settling = False
    still_polls = 0
    prev_present: tuple[float, float] | None = None

    while True:
        try:
            backend = daemon.backend
            if backend is None or not backend.ready.is_set():
                detector.reset()
                prev_target = None
                await asyncio.sleep(blocked_poll_interval_s)
                continue

            if not _startup_app_slot_is_free(app_manager, daemon):
                detector.reset()
                await asyncio.sleep(blocked_poll_interval_s)
                continue

            # Ignore commanded motion (e.g. the go-to-sleep swing) so it isn't
            # read as a touch.
            target = _as_antenna_pair(
                getattr(backend, "target_antenna_joint_positions", None)
            )
            if _antennas_in_commanded_motion(prev_target, target):
                prev_target = target
                detector.reset()
                await asyncio.sleep(idle_poll_interval_s)
                continue
            prev_target = target

            mode = backend.get_motor_control_mode()
            if prev_mode is not None and mode != prev_mode:
                settling, still_polls, prev_present = True, 0, None
            prev_mode = mode

            present = _read_current_antenna_pair(backend)
            if present is None:
                detector.reset()
                await asyncio.sleep(idle_poll_interval_s)
                continue

            if settling:
                moved = prev_present is None or _antennas_in_commanded_motion(
                    prev_present, present
                )
                still_polls = 0 if moved else still_polls + 1
                prev_present = present
                if still_polls >= STARTUP_APP_ANTENNA_SETTLE_POLLS:
                    settling = False
                    detector.reset()
                await asyncio.sleep(idle_poll_interval_s)
                continue

            if detector.update(present):
                started = await wake_or_start_startup_app_if_idle(
                    app_manager, daemon, name
                )
                if not started:
                    detector.reset()
                await asyncio.sleep(blocked_poll_interval_s)
                continue

            await asyncio.sleep(idle_poll_interval_s)
        except asyncio.CancelledError:
            logger.info("Startup app antenna watcher cancelled")
            raise
        except Exception as e:
            logger.warning(f"Startup app antenna watcher error: {e}")
            detector.reset()
            await asyncio.sleep(blocked_poll_interval_s)


async def rearm_startup_app_watcher(
    app_manager: AppManager,
    daemon: "Daemon",
    name: str | None,
    previous_task: asyncio.Task[None] | None,
) -> asyncio.Task[None] | None:
    """Apply a startup-app change to a running daemon, no restart needed.

    Cancels the previous watcher, re-sets the one-shot wake launcher, and starts
    a fresh watcher for ``name``. Returns the new watcher task (or ``None``).
    """
    if previous_task is not None and not previous_task.done():
        previous_task.cancel()
        with suppress(asyncio.CancelledError):
            await previous_task

    backend = daemon.backend

    if not name:
        if backend is not None:
            backend.set_on_wake_up_callback(lambda: None)  # kill the spent launcher
        return None

    if not await ensure_startup_app_installed(app_manager, name):
        return None

    if backend is None:
        return None  # not started; lifespan arms from config on start

    backend.set_on_wake_up_callback(make_startup_app_launcher(app_manager, name))
    logger.info(f"Startup app re-armed for app: {name}")
    return asyncio.create_task(
        watch_antennas_for_startup_app(app_manager, daemon, name)
    )


async def apply_startup_app(
    app_manager: AppManager, daemon: "Daemon", name: str | None
) -> None:
    """Persist the startup app (``None`` clears it) and re-arm its watcher live.

    Raises ``ValueError`` when ``name`` is not installed; nothing is persisted then.
    Calls are serialized, so the last one wins for both the config and the watcher.
    """
    async with daemon.startup_app_lock:
        if name:
            installed = await app_manager.list_available_apps(SourceKind.INSTALLED)
            if not any(a.name == name for a in installed):
                raise ValueError(f"App '{name}' is not installed")
        startup_app_config.set_startup_app(name)
        daemon.startup_app_watcher_task = await rearm_startup_app_watcher(
            app_manager, daemon, name, daemon.startup_app_watcher_task
        )


async def arm_startup_app_at_boot(
    app_manager: AppManager, daemon: "Daemon", name: str
) -> None:
    """Arm the watcher for ``name``, the startup app read before ``daemon.start()``.

    The relay is live during start() (a wake-up takes seconds), so a client may
    have changed the startup app meanwhile: its choice wins, boot arms nothing.
    """
    async with daemon.startup_app_lock:
        if (
            daemon.startup_app_watcher_task is None
            and startup_app_config.get_startup_app() == name
        ):
            daemon.startup_app_watcher_task = asyncio.create_task(
                watch_antennas_for_startup_app(app_manager, daemon, name)
            )
            logger.info(f"Startup app antenna watcher started for app: {name}")


def make_wake_word_detector(
    app_manager: AppManager,
    daemon: "Daemon",
    loop: asyncio.AbstractEventLoop,
    **detector_kwargs: Any,
) -> "WakeWordDetector":
    """Build the voice twin of the antenna watcher: the wake word starts the startup app.

    The startup app is read when the word is heard, so changing it at runtime
    needs no re-arming. Inference only runs while one is set and the slot is free.
    """
    from reachy_mini.media.wake_word import WakeWordDetector

    pending: list[concurrent.futures.Future[bool]] = []
    cached_app = startup_app_config.get_startup_app()
    cached_at = time.monotonic()

    def startup_app() -> str | None:
        # The config is a file read; the capture thread asks ~50 times a second.
        nonlocal cached_app, cached_at
        if time.monotonic() - cached_at > 1.0:
            cached_app = startup_app_config.get_startup_app()
            cached_at = time.monotonic()
        return cached_app

    def on_detection() -> None:
        name = startup_app()
        if not name or (pending and not pending[0].done()):
            return  # a previous wake + start is still running
        pending[:] = [
            asyncio.run_coroutine_threadsafe(
                wake_or_start_startup_app_if_idle(
                    app_manager, daemon, name, "wake word"
                ),
                loop,
            )
        ]

    def should_listen() -> bool:
        return startup_app() is not None and _startup_app_slot_is_free(
            app_manager, daemon
        )

    def card_speech() -> bool | None:
        backend = daemon.backend
        snapshot = backend.read_doa() if backend is not None else None
        return None if snapshot is None else snapshot.speech_detected

    return WakeWordDetector(
        on_detection=on_detection,
        should_listen=should_listen,
        card_speech=card_speech,
        **detector_kwargs,
    )


async def start_wake_word_detector(
    detector: "WakeWordDetector", retry_s: float = WAKE_WORD_START_RETRY_S
) -> None:
    """Start the detector, retrying until it works.

    A fresh robot often boots before Wi-Fi is set up, so the first model
    download fails; without a retry the wake word would stay off until reboot.
    """
    while not await asyncio.to_thread(detector.start):
        await asyncio.sleep(retry_s)
