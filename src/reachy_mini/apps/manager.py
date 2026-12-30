"""App management for Reachy Mini."""

import asyncio
import contextlib
import json
import logging
import os
import signal
import time
from collections import deque
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, AsyncIterator, Optional

import platformdirs
import psutil
from pydantic import BaseModel

from reachy_mini.daemon.telemetry import (
    app_id_for,
    error_type_from_stderr,
    telemetry,
)
from reachy_mini.io.protocol import MotorControlMode
from reachy_mini.utils.interpolation import distance_between_poses

from . import AppInfo, SourceKind
from .sources import hf_space, local_common_venv

if TYPE_CHECKING:
    from reachy_mini.daemon.daemon import Daemon

# Sleep-pose proximity in magic-mm (mm + deg), matching Backend.goto_sleep.
SLEEP_POSE_MAGIC_DISTANCE = 10.0


class AppState(str, Enum):
    """Status of a running app."""

    STARTING = "starting"
    RUNNING = "running"
    DONE = "done"
    STOPPING = "stopping"
    ERROR = "error"


class AppStatus(BaseModel):
    """Status of an app."""

    info: AppInfo
    state: AppState
    error: str | None = None


@dataclass
class RunningApp:
    """Information about a running app."""

    process: asyncio.subprocess.Process
    monitor_task: asyncio.Task[None]
    status: AppStatus
    # Set by stop_current_app; the state can't tell, the monitor overwrites it.
    stop_requested: asyncio.Event


async def _iter_output_lines(stream: asyncio.StreamReader) -> AsyncIterator[str]:
    """Yield an app's output line by line until EOF, without ever raising.

    ``async for line in stream`` raises ValueError on a line over the reader's
    limit (64 KiB), and ``bytes.decode()`` raises on non-UTF-8 output. Either
    ended the monitor while the app kept running, so an overlong line is
    yielded in pieces and undecodable bytes are replaced.
    """
    after_overrun = False
    while True:
        try:
            raw = await stream.readuntil(b"\n")
        except asyncio.IncompleteReadError as e:
            if e.partial:
                yield e.partial.decode("utf-8", errors="replace").rstrip()
            return
        except asyncio.LimitOverrunError as e:
            # Take the part of the line that fits; the rest comes next.
            yield (await stream.read(e.consumed)).decode("utf-8", errors="replace")
            after_overrun = True
            continue
        line = raw.decode("utf-8", errors="replace").rstrip()
        if line or not after_overrun:
            yield line
        after_overrun = False


def _get_catalog_app_key(app: AppInfo) -> str:
    """Return the Hugging Face space id used to deduplicate catalog entries."""
    value = app.extra.get("id")
    return value if isinstance(value, str) else ""


def _running_apps_dir() -> Path:
    """Return the directory of app records: one file per daemon of this user.

    Host-wide rather than per venv, so any next daemon (plain, desktop or
    wireless, whatever its venv) finds an app a dead daemon left behind.
    """
    return Path(platformdirs.user_config_dir("reachy_mini")) / "running_apps"


def _running_app_file() -> Path:
    """Record of the app this daemon spawned."""
    return _running_apps_dir() / f"{os.getpid()}.json"


def _same_process(pid: int, create_time: float) -> psutil.Process | None:
    """Return the process if ``pid`` is still the one started at ``create_time``."""
    try:
        proc = psutil.Process(pid)
        # create_time is rounded (Linux: clock ticks); 1 s is far below pid reuse time.
        return proc if abs(proc.create_time() - create_time) < 1.0 else None
    except psutil.Error:
        return None


class AppManager:
    """Manager for Reachy Mini apps."""

    def __init__(
        self,
        wireless_version: bool = False,
        desktop_app_daemon: bool = False,
        daemon: Optional["Daemon"] = None,
    ) -> None:
        """Initialize the AppManager."""
        self.current_app = None  # type: RunningApp | None
        self.logger = logging.getLogger("reachy_mini.apps.manager")
        self.wireless_version = wireless_version
        self.desktop_app_daemon = desktop_app_daemon
        self.running_on_wireless = wireless_version
        self.daemon = daemon
        self._kill_orphaned_apps()

    def _kill_orphaned_apps(self) -> None:
        """Kill apps left running by daemons that died without stopping them.

        Portable stand-in for PR_SET_PDEATHSIG (Linux only): the orphan would
        otherwise keep running next to the new daemon.
        """
        try:
            paths = list(_running_apps_dir().glob("*.json"))
        except OSError:
            return
        for path in paths:
            try:
                record = json.loads(path.read_text())
                if _same_process(record["daemon_pid"], record["daemon_create_time"]):
                    continue  # Its daemon is alive (e.g. a second daemon on this host).
                app = _same_process(record["pid"], record["create_time"])
            except OSError:
                continue
            except (ValueError, KeyError, TypeError):
                app = None  # Unreadable record (writes are atomic): drop it.
            with contextlib.suppress(OSError):
                path.unlink()
            if app is not None:
                self._kill_orphan(app)

    def _kill_orphan(self, app: psutil.Process) -> None:
        """Kill an orphaned app and its children, and wait for them to exit."""
        self.logger.warning(
            f"Killing app left running by a dead daemon (PID {app.pid})"
        )
        # Straight kill: Python apps only clean up on SIGINT, and that cleanup
        # would talk to the dead daemon.
        try:
            procs = [app, *app.children(recursive=True)]
        except psutil.Error:
            procs = [app]
        for proc in procs:
            with contextlib.suppress(psutil.Error):
                proc.kill()
        psutil.wait_procs(procs, timeout=3)

    def _record_running_app(self, pid: int) -> None:
        """Persist the app's identity so the next daemon can kill it if we die."""
        try:
            me = psutil.Process()
            record = {
                "pid": pid,
                "create_time": psutil.Process(pid).create_time(),
                "daemon_pid": me.pid,
                "daemon_create_time": me.create_time(),
            }
            path = _running_app_file()
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(record))
            os.replace(tmp, path)  # Atomic: never seen half-written.
        except (OSError, psutil.Error) as e:
            self.logger.warning(f"Could not record running app: {e}")

    async def close(self) -> None:
        """Clean up the AppManager, stopping any running app."""
        if self.is_app_running():
            await self.stop_current_app()

    def _kill_process_tree(self, pid: int) -> None:
        """Kill a process and all its children recursively."""
        try:
            parent = psutil.Process(pid)
            children = parent.children(recursive=True)
            for child in children:
                try:
                    child.kill()
                except psutil.NoSuchProcess:
                    pass
        except psutil.NoSuchProcess:
            pass

    # App lifecycle management
    # Only one app can be started at a time for now
    def is_app_running(self) -> bool:
        """Check if an app is currently running or stopping."""
        return self.current_app is not None and self.current_app.status.state in (
            AppState.STARTING,
            AppState.RUNNING,
            AppState.ERROR,
            AppState.STOPPING,
        )

    def get_running_app_url(self) -> str | None:
        """Return the running app's ``custom_app_url``, or ``None``.

        The JSON-RPC relay uses this to reach the app's ``/rpc`` endpoint. The
        URL is read from the app's ``main.py`` (same cheap scrape the launcher
        uses); the relay normalizes the host (``0.0.0.0`` -> ``127.0.0.1``).
        """
        if self.current_app is None or not self.is_app_running():
            return None
        return local_common_venv._get_custom_app_url_from_file(
            self.current_app.status.info.name,
            self.wireless_version,
            self.desktop_app_daemon,
        )

    async def start_app(
        self,
        app_name: str,
        *args: Any,
        evict_remote: bool = True,
        keep_remote: bool = False,
        **kwargs: Any,
    ) -> AppStatus:
        """Start the app as a subprocess.

        Raises RuntimeError if an app is already running. When
        ``evict_remote`` is false, a remote WebRTC session holding the app slot
        makes the start fail instead of being evicted.

        ``keep_remote`` (used when the start is *requested by* the connected
        remote client, e.g. the mobile app driving a conversation) takes the
        local-app slot **without** evicting the remote session: the client is a
        controller of this app, not a competitor for the robot, so its
        DataChannel must survive. Takes precedence over ``evict_remote``.
        """
        if self.is_app_running():
            raise RuntimeError("An app is already running")

        # Acquire the robot lock before spawning. If a remote WebRTC session
        # currently holds the robot, this notifies the relay so the remote
        # peer gets a clean endSession. Raises if another local app somehow
        # already holds it (belt-and-braces; is_app_running() above covers
        # the normal case, but the lock is the single source of truth
        # shared with the relay thread).
        if self.daemon is not None:
            if keep_remote:
                self.daemon.robot_app_lock.acquire_local_keeping_remote(app_name)
            elif evict_remote:
                await self.daemon.robot_app_lock.acquire_local_evicting_remote(app_name)
            elif not self.daemon.robot_app_lock.try_acquire_local(app_name):
                raise RuntimeError("The robot app slot is already in use")

            # We now own the app slot. Cancel any idle reset the daemon
            # scheduled when the slot last became free: this local app runs its
            # own wake/motion sequence and must not fight a stale goto_sleep.
            # Threadsafe; no-op if the command loop isn't up.
            commands = getattr(self.daemon, "commands", None)
            if commands is not None:
                commands.cancel_idle_reset()

        try:
            # Get module name and Python path for subprocess execution.
            module_name = local_common_venv.get_app_module(
                app_name, self.wireless_version, self.desktop_app_daemon
            )
            python_path = local_common_venv.get_app_python(
                app_name, self.wireless_version, self.desktop_app_daemon
            )

            # Launch app as subprocess with unbuffered output.
            #
            # Scrub GStreamer env vars that the daemon's own `.venv/.../gstreamer_bundle.pth`
            # set pointing at paths inside the daemon's .venv. The app runs in apps_venv and
            # its own gstreamer_bundle.pth will set fresh values at Python startup. Leaving
            # the parent's values in place is actively harmful:
            #   * Single-value vars like GST_REGISTRY_1_0 and GST_PLUGIN_SCANNER_1_0 get
            #     prepended to (via gstreamer_libs.setup_python_environment) producing a
            #     malformed `apps_venv_path:.venv_path` string that GStreamer can't parse.
            #   * The app ends up using .venv's plugin scanner binary and registry cache,
            #     which can mask issues specific to apps_venv's own gstreamer install.
            # See pollen-robotics/reachy-mini-desktop-app#185.
            #
            # PYTHONPATH and GST_PYTHONPATH_1_0 belong to the same set and are the
            # most damaging members: they point at the daemon's own site-packages and
            # take precedence over the target interpreter's. An app launched with
            # apps_venv's Python therefore imports `reachy_mini` and `gi` from the
            # *daemon's* venv, so an app pinned to a different SDK than the daemon
            # fails at import time (ModuleNotFoundError for `reachy_mini.io.jsonrpc`
            # and `gi` respectively). apps_venv's own gstreamer_bundle.pth sets both
            # afresh at interpreter startup.
            app_env = os.environ.copy()
            for key in (
                "GST_PLUGIN_PATH_1_0",
                "GST_PLUGIN_SYSTEM_PATH_1_0",
                "GST_REGISTRY_1_0",
                "GST_PLUGIN_SCANNER_1_0",
                "GI_TYPELIB_PATH",
                "PYGI_DLL_DIRS",
                "XDG_DATA_DIRS",
                "XDG_CONFIG_DIRS",
                "PYTHONPATH",
                "GST_PYTHONPATH_1_0",
            ):
                app_env.pop(key, None)

            self.logger.getChild("runner").info(f"Starting app {app_name}")
            process = await asyncio.create_subprocess_exec(
                str(python_path),
                "-u",  # Unbuffered stdout/stderr for real-time logging
                "-m",
                module_name,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=app_env,
            )
        except Exception:
            # Release the lock if we failed before the subprocess was created —
            # monitor_process is the normal release path but it depends on
            # the subprocess existing.
            if self.daemon is not None:
                self.daemon.robot_app_lock.release_local(app_name)
            raise

        self._record_running_app(process.pid)

        # Create status and monitor task
        status = AppStatus(
            info=AppInfo(name=app_name, source_kind=SourceKind.INSTALLED),
            state=AppState.STARTING,
            error=None,
        )
        app_id = app_id_for(local_common_venv._load_app_metadata(app_name))
        started_at = time.monotonic()
        stop_requested = asyncio.Event()
        telemetry.capture("robot_app_started", app_id=app_id)
        telemetry.session_begin(f"app:{app_name}", "python_app", app_id)

        async def monitor_process() -> None:
            """Monitor the subprocess and update status."""
            assert self.current_app is not None
            assert process.stdout is not None
            assert process.stderr is not None

            # Update to RUNNING once process starts
            self.current_app.status.state = AppState.RUNNING
            self.logger.getChild("runner").info(f"App {app_name} is running")

            # Stream stdout
            async def log_stdout() -> None:
                assert process.stdout is not None
                async for line in _iter_output_lines(process.stdout):
                    self.logger.getChild("runner").info(line)

            # Stream stderr - log as warning since it often contains errors/exceptions
            # Bounded: a long-running app logs to stderr for hours.
            stderr_lines: deque[str] = deque(maxlen=200)

            async def log_stderr() -> None:
                assert process.stderr is not None
                async for decoded in _iter_output_lines(process.stderr):
                    stderr_lines.append(decoded)
                    # Check if line looks like an error or exception
                    if any(
                        keyword in decoded
                        for keyword in ["Error:", "Exception:", "Traceback", "ERROR"]
                    ):
                        self.logger.getChild("runner").error(decoded)
                    else:
                        # Many libraries write INFO/WARNING to stderr
                        self.logger.getChild("runner").warning(decoded)

            try:
                # Run both streams concurrently
                await asyncio.gather(log_stdout(), log_stderr())

                # Wait for process to complete
                returncode = await process.wait()

                # Update status based on exit code
                if self.current_app is not None:
                    if returncode == 0:
                        self.current_app.status.state = AppState.DONE
                        self.logger.getChild("runner").info(f"App {app_name} finished")
                    else:
                        self.current_app.status.state = AppState.ERROR
                        error_msg = "\n".join(list(stderr_lines)[-10:])
                        self.current_app.status.error = (
                            f"Process exited with code {returncode}\n{error_msg}"
                        )
                        self.logger.getChild("runner").error(
                            f"App {app_name} exited with code {returncode}. "
                            f"Last stderr output:\n{error_msg}"
                        )
            finally:
                with contextlib.suppress(OSError):
                    _running_app_file().unlink(missing_ok=True)
                # Always release the robot lock when the subprocess exits, no
                # matter how: clean exit, crash, SIGKILL, OOM, or cancellation
                # of this monitor task. Idempotent — stop_current_app's own
                # release is fine too. A requested stop skips the daemon's idle
                # reset: stop_current_app resets the robot itself.
                if self.daemon is not None:
                    self.daemon.robot_app_lock.release_local(
                        app_name, cleaned_up=stop_requested.is_set()
                    )
                exit_code = process.returncode
                # SIGTERM comes from systemd stopping the daemon with its apps;
                # the daemon itself stops apps with SIGINT, then SIGKILL.
                crashed = (
                    exit_code not in (0, None, -signal.SIGTERM)
                    and not stop_requested.is_set()
                )
                telemetry.session_end(f"app:{app_name}")
                telemetry.capture(
                    "robot_app_stopped",
                    app_id=app_id,
                    duration_s=int(time.monotonic() - started_at),
                    exit_code=exit_code,
                    crashed=crashed,
                    # Python exits 1 on an uncaught error; a signal death has
                    # no traceback of its own, only older, handled ones.
                    error_type=error_type_from_stderr(list(stderr_lines))
                    if crashed and exit_code == 1
                    else None,
                )

        monitor_task = asyncio.create_task(monitor_process())

        self.current_app = RunningApp(
            process=process,
            monitor_task=monitor_task,
            status=status,
            stop_requested=stop_requested,
        )

        return self.current_app.status

    async def stop_current_app(self, timeout: float | None = 20.0) -> None:
        """Stop the current app subprocess."""
        if self.current_app is None or self.current_app.status.state in (
            AppState.DONE,
            AppState.STOPPING,
        ):
            raise RuntimeError("No app is currently running")

        assert self.current_app is not None

        self.current_app.status.state = AppState.STOPPING
        self.current_app.stop_requested.set()
        self.logger.getChild("runner").info(
            f"Stopping app {self.current_app.status.info.name}"
        )

        # Terminate subprocess
        process = self.current_app.process
        if process.returncode is None:
            # Send SIGINT to trigger KeyboardInterrupt (cross-platform, handled by template)
            try:
                if os.name == "posix":
                    # Unix/Linux/Mac: send SIGINT signal
                    os.kill(process.pid, signal.SIGINT)
                else:
                    # Windows: use CTRL_C_EVENT or fallback to terminate
                    process.terminate()

                # Wait for graceful shutdown
                await asyncio.wait_for(process.wait(), timeout=timeout)
                self.logger.getChild("runner").info("App stopped successfully")
            except asyncio.TimeoutError:
                # Force kill if timeout expires - also kill child processes
                self.logger.getChild("runner").warning(
                    "App did not stop within timeout, forcing termination"
                )
                self._kill_process_tree(process.pid)
                process.kill()
                await process.wait()

        # Cancel and wait for monitor task
        if not self.current_app.monitor_task.done():
            self.current_app.monitor_task.cancel()
            try:
                await self.current_app.monitor_task
            except asyncio.CancelledError:
                pass

        # Return to zero after an app stops, unless the app left it asleep.
        try:
            if self.daemon is not None and self.daemon.backend is not None:
                backend = self.daemon.backend
                try:
                    # Stop the app's move first: the asleep branch below would leave it
                    # running and holding the move guard (#1401).
                    await backend.stop_running_move()
                    _, _, dist_to_sleep = distance_between_poses(
                        backend.get_current_head_pose(), backend.SLEEP_HEAD_POSE
                    )
                    if dist_to_sleep <= SLEEP_POSE_MAGIC_DISTANCE:
                        # pose check only; ensure limp (idempotent)
                        backend.set_motor_control_mode(MotorControlMode.Disabled)
                        self.logger.getChild("runner").info(
                            "Robot is asleep; leaving it limp in the sleep pose."
                        )
                    else:
                        self.logger.getChild("runner").info(
                            "Returning robot to zero position"
                        )
                        # Not a bare goto: the app may have left gravity
                        # compensation, limp motors or head tracking behind.
                        await backend.reset_to_init()
                except Exception as e:
                    self.logger.getChild("runner").warning(
                        f"Could not return to zero position: {e}"
                    )
                    # The idle reset was skipped for this requested stop: fall
                    # back to it so the robot isn't left in whatever state the
                    # app (or the failed lift) left behind.
                    commands = getattr(self.daemon, "commands", None)
                    if commands is not None:
                        commands.request_idle_reset()
        finally:
            self.current_app = None

    async def restart_current_app(self, keep_remote: bool = False) -> AppStatus:
        """Restart the current app.

        ``keep_remote`` is forwarded to :meth:`start_app`: the JSON-RPC relay
        sets it so the remote client asking for the restart keeps its session.
        """
        if not self.is_app_running():
            raise RuntimeError("No app is currently running")

        assert self.current_app is not None

        app_info = self.current_app.status.info

        await self.stop_current_app()
        await self.start_app(app_info.name, keep_remote=keep_remote)

        return self.current_app.status

    async def current_app_status(self) -> Optional[AppStatus]:
        """Get the current status of the app."""
        if self.current_app is not None:
            return self.current_app.status
        return None

    # Apps management interface
    async def list_all_available_apps(self) -> list[AppInfo]:
        """List available apps while preserving curated-only entries."""
        (
            hf_space_apps,
            dashboard_selection_apps,
            local_apps,
            installed_apps,
        ) = await asyncio.gather(
            self.list_available_apps(SourceKind.HF_SPACE),
            self.list_available_apps(SourceKind.DASHBOARD_SELECTION),
            self.list_available_apps(SourceKind.LOCAL),
            self.list_available_apps(SourceKind.INSTALLED),
        )

        catalog_apps: list[AppInfo] = []
        seen_catalog_apps: set[str] = set()

        for app in [*dashboard_selection_apps, *hf_space_apps]:
            app_key = _get_catalog_app_key(app)
            if not app_key:
                continue
            if app_key in seen_catalog_apps:
                continue
            seen_catalog_apps.add(app_key)
            catalog_apps.append(app)

        return [*catalog_apps, *local_apps, *installed_apps]

    async def list_available_apps(self, source: SourceKind) -> list[AppInfo]:
        """List available apps for given source kind."""
        if source == SourceKind.HF_SPACE:
            return await hf_space.list_all_apps()
        elif source == SourceKind.DASHBOARD_SELECTION:
            return await hf_space.list_available_apps()
        elif source == SourceKind.INSTALLED:
            return await local_common_venv.list_available_apps(
                wireless_version=self.wireless_version,
                desktop_app_daemon=self.desktop_app_daemon,
            )
        elif source == SourceKind.LOCAL:
            return []
        else:
            raise NotImplementedError(f"Unknown source kind: {source}")

    async def install_new_app(self, app: AppInfo, logger: logging.Logger) -> None:
        """Install a new app by name."""
        success = -1
        try:
            success = await local_common_venv.install_package(
                app,
                logger,
                wireless_version=self.wireless_version,
                desktop_app_daemon=self.desktop_app_daemon,
            )
        finally:
            telemetry.capture(
                "robot_app_installed",
                app_id=app_id_for(app.extra),
                success=success == 0,
            )
        if success != 0:
            raise RuntimeError(f"Failed to install app '{app.name}'")

    async def remove_app(self, app_name: str, logger: logging.Logger) -> None:
        """Remove an installed app by name."""
        # Read before uninstalling, which may delete the metadata.
        app_id = app_id_for(local_common_venv._load_app_metadata(app_name))
        success = -1
        try:
            success = await local_common_venv.uninstall_package(
                app_name,
                logger,
                wireless_version=self.wireless_version,
                desktop_app_daemon=self.desktop_app_daemon,
            )
        finally:
            telemetry.capture("robot_app_removed", app_id=app_id, success=success == 0)
        if success != 0:
            raise RuntimeError(f"Failed to uninstall app '{app_name}'")

    async def update_app(self, app_name: str, logger: logging.Logger) -> None:
        """Update an installed app by reinstalling it from HuggingFace.

        This preserves the original source info and reinstalls to get the latest version.

        Args:
            app_name: Name of the app to update.
            logger: Logger for progress output.

        Raises:
            RuntimeError: If app is running, not found, or update fails.

        """
        # Check if this app is currently running
        if (
            self.is_app_running()
            and self.current_app is not None
            and self.current_app.status.info.name == app_name
        ):
            raise RuntimeError(
                f"Cannot update '{app_name}' while it is running. Please stop it first."
            )

        # Try to get space_id from pip install info (works without stored metadata)
        from .sources.app_update_checker import get_hf_install_info

        hf_info = get_hf_install_info(
            app_name, self.wireless_version, self.desktop_app_daemon
        )

        # Fall back to stored metadata
        metadata = local_common_venv._load_app_metadata(app_name)

        space_id: str | None = None
        if hf_info:
            space_id = hf_info.space_id
        elif metadata:
            space_id = metadata.get("id")

        if not space_id:
            raise RuntimeError(
                f"App '{app_name}' was not installed from HuggingFace - cannot update"
            )

        # Create AppInfo for reinstallation
        app_info = AppInfo(
            name=app_name,
            description=metadata.get("cardData", {}).get("short_description", "")
            if metadata
            else "",
            url=f"https://huggingface.co/spaces/{space_id}",
            source_kind=SourceKind.HF_SPACE,
            extra=metadata if metadata else {"id": space_id},
        )

        logger.info(f"Updating app '{app_name}' from {space_id}")

        # First uninstall the old version (handles package name changes)
        logger.info(f"Uninstalling old version of '{app_name}'")
        try:
            await local_common_venv.uninstall_package(
                app_name,
                logger,
                wireless_version=self.wireless_version,
                desktop_app_daemon=self.desktop_app_daemon,
            )
        except Exception as e:
            logger.warning(f"Could not uninstall old version: {e}")

        # Install the new version
        success = await local_common_venv.install_package(
            app_info,
            logger,
            wireless_version=self.wireless_version,
            desktop_app_daemon=self.desktop_app_daemon,
            force_reinstall=True,
        )

        if success != 0:
            raise RuntimeError(f"Failed to update app '{app_name}'")

        logger.info(f"Successfully updated '{app_name}'")
