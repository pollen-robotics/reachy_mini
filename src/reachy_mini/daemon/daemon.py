"""Daemon for Reachy Mini robot.

This module provides a daemon that runs a backend for either a simulated Reachy Mini using Mujoco or a real Reachy Mini robot using a serial connection.
It includes methods to start, stop, and restart the daemon, as well as to check its status.
It also provides a command-line interface for easy interaction.
"""

import asyncio
import json
import logging
import time
from collections.abc import Callable
from importlib.metadata import PackageNotFoundError, version
from threading import Event, Thread
from typing import TYPE_CHECKING, Any, Optional

from reachy_mini.apps.sources import hf_auth
from reachy_mini.daemon.commands import CommandServer
from reachy_mini.daemon.robot_app_lock import RobotAppLock
from reachy_mini.daemon.ws_server import WSServer
from reachy_mini.io.jsonrpc import JsonRpcError, make_error, parse_request
from reachy_mini.io.protocol import DaemonState, DaemonStatus, MotorControlMode
from reachy_mini.tools.reflash_motors import reflash_motors_if_needed
from reachy_mini.utils.daemon import (
    SimulationMode,
    find_serial_port,
    get_ip_address,
)

from .backend.mockup_sim import MockupSimBackend
from .backend.mujoco import MujocoBackend
from .backend.robot import RobotBackend
from .jsonrpc_relay import JsonRpcRelay

if TYPE_CHECKING:
    from reachy_mini.apps.manager import AppManager
    from reachy_mini.nfc import NfcReader

# Central signaling relay for WebRTC (optional)
_central_relay_task: Optional[asyncio.Task[Any]] = None


class Daemon:
    """Daemon for simulated or real Reachy Mini robot.

    Runs the server with the appropriate backend (Mujoco for simulation or RobotBackend for real hardware).
    """

    def __init__(
        self,
        log_level: str = "INFO",
        robot_name: str = "reachy_mini",
        wireless_version: bool = False,
        desktop_app_daemon: bool = False,
        no_media: bool = False,
        sim_mode: SimulationMode = SimulationMode.NONE,
    ) -> None:
        """Initialize the Reachy Mini daemon."""
        self.log_level = log_level
        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(self.log_level)

        self.robot_name = robot_name

        self.wireless_version = wireless_version
        self.desktop_app_daemon = desktop_app_daemon
        self.no_media = no_media

        self.backend: "RobotBackend | MujocoBackend | MockupSimBackend | None" = None
        self.commands: CommandServer | None = None
        # Get package version
        try:
            package_version = version("reachy_mini")
            self.logger.info(f"Daemon version: {package_version}")
        except PackageNotFoundError:
            package_version = None
            self.logger.warning("Could not determine daemon version")

        from reachy_mini.utils.hardware_id import get_hardware_id

        self._status = DaemonStatus(
            robot_name=robot_name,
            state=DaemonState.NOT_INITIALIZED,
            wireless_version=wireless_version,
            desktop_app_daemon=desktop_app_daemon,
            simulation_enabled=None,
            mockup_sim_enabled=None,
            no_media=no_media,
            backend_status=None,
            error=None,
            wlan_ip=None,
            version=package_version,
            hardware_id=get_hardware_id(),
        )
        self.ws_server: "WSServer | None" = None
        self.backend_run_thread: "Thread | None" = None
        self._thread_event_publish_status = Event()

        # Set by the daemon FastAPI factory so `Daemon.start` can wire the
        # JSON-RPC app relay (apps.* + conversation.* over the DataChannel).
        self.app_manager: "AppManager | None" = None
        # Set by the same factory, for the relay's nfc.* methods.
        self.nfc_reader: "NfcReader | None" = None
        self._jsonrpc_relay: "JsonRpcRelay | None" = None
        # Loop the JSON-RPC relay runs on, set by the FastAPI factory because
        # `start()` may itself run on a throwaway one (see `set_rpc_loop`).
        self._jsonrpc_loop: "asyncio.AbstractEventLoop | None" = None
        # Antenna watcher of the startup app; re-armed live by REST and JSON-RPC.
        self.startup_app_watcher_task: "asyncio.Task[None] | None" = None
        # Serializes those re-arms: two overlapping ones would both cancel the
        # old watcher and both start a new one, leaking one that still fires.
        self.startup_app_lock = asyncio.Lock()

        # Single source of truth for which managed app (local Python app or
        # remote WebRTC client) currently holds the robot's app slot. Shared
        # with AppManager and the central signaling relay. SDK clients that
        # talk to the daemon directly bypass this lock — it only coordinates
        # the two managed app entry points.
        # See reachy_mini/daemon/robot_app_lock.py.
        self.robot_app_lock = RobotAppLock()

        self._media_server: Optional["GstMediaServer"] = (
            None  # GstMediaServer when media is enabled
        )
        self._media_released = False
        if not no_media:
            from reachy_mini.media.media_server import GstMediaServer

            try:
                self._media_server = GstMediaServer(log_level, sim_mode=sim_mode)
                self._status.camera_specs_name = self._media_server.camera_specs.name
                self._media_server.set_gave_up_handler(self._on_media_gave_up)
            except Exception as e:
                self.logger.error(f"Failed to initialize media server: {e}")
                self._media_server = None
        else:
            self.logger.info(
                "Media disabled (--no-media). No camera, audio, or media server."
            )

    def __del__(self) -> None:
        """Destructor to ensure proper cleanup."""
        self.logger.debug("Cleaning up Daemon resources...")
        if self._media_server is not None:
            self._media_server.stop()
            self._media_server.close()
            self._media_server = None

    @property
    def media_released(self) -> bool:
        """Whether media hardware has been released for direct access."""
        return self._media_released

    @property
    def media_available(self) -> bool:
        """Whether the media pipeline is up: not released, nor stopped on a failure."""
        return self._media_server is not None and not self._media_down()

    async def release_media(self) -> None:
        """Release camera and audio hardware so clients can access them directly.

        Stops the GstMediaServer pipeline and central signalling relay.
        Idempotent: no-op if already released or no media server.
        """
        if self._media_released or self._media_server is None:
            return

        self.logger.info("Releasing media hardware for direct access...")
        # Relay first: it ends its sessions on central while they still exist.
        await self._stop_central_signaling_relay()
        self._media_server.stop()
        self._media_released = True
        self._status.media_released = True
        self.logger.info("Media hardware released.")

    def _on_media_gave_up(self) -> None:
        """Stop the relay: it would loop on the stopped pipeline's signalling server.

        Called on the GLib thread; the relay stops on a thread of its own.
        """
        Thread(
            target=lambda: asyncio.run(self._stop_central_signaling_relay()),
            daemon=True,
            name="media-gave-up-relay-stop",
        ).start()

    def _media_down(self) -> bool:
        """Whether media is released, or its pipeline is not running.

        The pipeline stops by itself when it fails to start (e.g. the camera is
        held by another process) or keeps failing after errors.
        """
        return self._media_released or (
            self._media_server is not None and not self._media_server.is_running
        )

    async def acquire_media(self) -> None:
        """Re-acquire camera and audio hardware after a release.

        Restarts the GstMediaServer pipeline and central signalling relay, also
        when the pipeline is down without a release (see `_media_down`).
        Idempotent: no-op if media is up or there is no media server.

        Raises:
            RuntimeError: the pipeline did not start; media stays down.

        """
        if self._media_server is None or not self._media_down():
            return

        self.logger.info("Re-acquiring media hardware...")
        # Off the event loop: start() may wait up to PIPELINE_START_TIMEOUT_S.
        if not await asyncio.to_thread(self._media_server.start):
            # Its local signalling server is down too: don't leave the relay
            # looping on it.
            await self._stop_central_signaling_relay()
            raise RuntimeError("Media pipeline failed to start")
        await self._start_central_signaling_relay()
        self._media_released = False
        self._status.media_released = False
        self.logger.info("Media hardware re-acquired.")

    def set_rpc_loop(self, loop: "asyncio.AbstractEventLoop") -> None:
        """Record the loop the JSON-RPC app relay must run on.

        It has to outlive `start()`. Starting the daemon over HTTP runs it as a
        background job, and those get a throwaway loop (`asyncio.run` in a
        thread) that closes the moment the job finishes; a relay scheduled onto
        it never answers again, so every `rpcCall` from a client times out until
        the process restarts. The app's own loop lives as long as the process,
        so the FastAPI factory hands it over here.
        """
        self._jsonrpc_loop = loop

    async def start_central_relay_if_running(self) -> None:
        """Start the relay after a login, but only while up (RUNNING or resting) with media acquired.

        Elsewhere the local signalling server is down and the relay would loop
        on connection errors; start()/acquire_media() start it themselves.
        """
        up = self._status.state == DaemonState.RUNNING or self._resting
        if not up or self._media_down():
            self.logger.info("Daemon not running, relay starts with it")
            return
        await self._start_central_signaling_relay()

    def _setup_jsonrpc_relay(
        self, commands: CommandServer, app_manager: "AppManager"
    ) -> None:
        """Create the JSON-RPC app relay and wire it into the command layer.

        The relay routes ``apps.*`` locally and relays every other namespace
        (``conversation.*`` ...) to the running app's ``/rpc``. The DataChannel
        handler fires on the media thread and hops frames onto the relay's loop
        with ``run_coroutine_threadsafe``.
        """
        loop = self._jsonrpc_loop or asyncio.get_running_loop()
        relay = JsonRpcRelay(
            app_manager,
            commands.broadcast_to_all_clients,
            nfc_reader=self.nfc_reader,
            daemon=self,
        )
        self._jsonrpc_relay = relay

        def handler(raw: str, reply: Callable[[dict[str, Any]], None]) -> None:
            coro = relay.handle(raw, reply)
            try:
                asyncio.run_coroutine_threadsafe(coro, loop)
                return
            except RuntimeError:
                # The loop is closed (shutdown). Checking is_closed() first
                # would still race with it, so catch the failure instead.
                coro.close()
            # Answer rather than drop the frame: a silent drop costs the
            # caller its whole timeout and reads as an unreachable robot.
            self.logger.error("JSON-RPC relay loop is closed, refusing %s", raw[:120])
            try:
                req = parse_request(raw)
            except JsonRpcError:
                return
            if not req.is_notification:
                reply(
                    make_error(
                        req.id,
                        message="daemon relay is not available",
                        reason="relay_unavailable",
                    )
                )

        commands.set_jsonrpc_handler(handler)
        self.logger.info("JSON-RPC app relay wired to the DataChannel")

    async def _start_central_signaling_relay(self) -> None:
        """Start the central signaling relay for remote WebRTC access."""
        global _central_relay_task

        if not self._media_server:
            return

        hf_token = hf_auth.get_hf_token()
        if not hf_token:
            self.logger.info("No HF token found, central signaling relay disabled")
            return

        try:
            from reachy_mini.media.central_signaling_relay import start_central_relay

            # ``transport`` reflects how a remote client physically
            # reaches this daemon: the Wireless variant runs autonomously
            # on its onboard CM4 and is reached over Wi-Fi (or LAN); the
            # Lite variant is plugged into the user's desktop and the
            # daemon runs there, reached over USB. Keyed off
            # ``wireless_version`` so the badging follows the robot SKU.
            transport = "wifi" if self.wireless_version else "usb"

            self.logger.info("Starting central signaling relay...")
            relay = await start_central_relay(
                hf_token=hf_token,
                robot_name=self.robot_name,
                transport=transport,
                robot_app_lock=self.robot_app_lock,
            )
            self.logger.info("Central signaling relay started")

            # Wire the negotiation watchdog: when GstMediaServer
            # detects a stuck WebRTC negotiation (typically libnice
            # frozen mid-CHECKING), it forwards the failure to central
            # via the relay so the JS client gets a typed
            # ``endSession`` instead of a spinner-on-blank-page UX.
            # See `media_server.set_session_failed_handler`.
            if self._media_server is not None:
                self._media_server.set_session_failed_handler(
                    relay.notify_peer_session_failed
                )
                # Let the relay judge each session's liveness on its own
                # peer-to-peer link (client RTCP + data channel) rather
                # than on central's signaling.
                relay.set_session_idle_probe(self._media_server.session_idle_seconds)
        except Exception as e:
            self.logger.warning(f"Failed to start central signaling relay: {e}")

    async def _stop_central_signaling_relay(self) -> None:
        """Stop the central signaling relay."""
        try:
            from reachy_mini.media.central_signaling_relay import stop_central_relay

            await stop_central_relay()
            self.logger.info("Central signaling relay stopped")
        except Exception as e:
            self.logger.debug(f"Error stopping central signaling relay: {e}")

    def _on_robot_slot_free(self, expect_handoff: bool) -> None:
        """Return the robot to a clean idle state when the app slot frees.

        Wired into ``robot_app_lock`` so that when a remote session ends/drops
        or a local app exits, the daemon - not the client - guarantees the robot
        doesn't stay parked awake (enabled / gravity_compensation) across
        sessions. Best-effort, non-blocking; the actual work is scheduled
        threadsafely on the backend's loop. Fires on both graceful and abnormal
        teardown (crash, killed tab, lost Wi-Fi), which is the whole point:
        those paths run no client-side cleanup.

        Args:
            expect_handoff: True when the session ended on purpose to let a
                successor take the slot, which buys the incoming session a much
                longer grace period before the robot is put back to sleep.

        """
        commands = self.commands
        if commands is None:
            return
        try:
            commands.request_idle_reset(expect_handoff=expect_handoff)
        except Exception as e:
            self.logger.warning(f"Idle reset request failed: {e}")

    def _on_robot_slot_acquired(self) -> None:
        """Cancel any pending idle reset when a remote session takes the slot.

        Counterpart of ``_on_robot_slot_free``: the successor now owns the
        robot, so the previous session's grace timer must not fire under it.
        Without this, only the successor's first data-channel command cancels
        the timer - a WebRTC handshake slower than the handoff grace would
        let the daemon goto_sleep mid-session.
        """
        commands = self.commands
        if commands is None:
            return
        try:
            commands.cancel_idle_reset()
        except Exception as e:
            self.logger.warning(f"Idle reset cancel failed: {e}")

    def apply_robot_name(self, name: str) -> None:
        """Apply a new robot name to the live daemon without a restart.

        Refreshes the in-memory name and the daemon status, then nudges the
        central relay so its next heartbeat advertises the new label. The
        persistent store (``utils/robot_name``) is written by the caller
        (the ``set_robot_name`` command handler); this only updates the
        live/advertised copies. mDNS re-registration is wired separately in
        the app lifespan, which owns the ``MdnsServiceRegistration``.

        Safe to call from the backend's command thread: it only mutates
        attributes and calls the relay's thread-safe name setter.
        """
        new_name = (name or "").strip()
        if not new_name:
            return
        self.robot_name = new_name
        self._status.robot_name = new_name
        try:
            from reachy_mini.media.central_signaling_relay import (
                notify_robot_name_change,
            )

            notify_robot_name_change(new_name)
        except Exception as e:
            self.logger.warning(f"Failed to update relay robot name: {e}")

    async def start(
        self,
        sim: bool = False,
        mockup_sim: bool = False,
        serialport: str = "auto",
        scene: str = "empty",
        wake_up_on_start: bool = True,
        check_collision: bool = False,
        kinematics_engine: str = "AnalyticalKinematics",
        headless: bool = False,
        use_audio: bool = True,  # kept for backward compat, overridden by no_media
        hardware_config_filepath: str | None = None,
        on_wake_up_callback: Callable[[], None] | None = None,
    ) -> "DaemonState":
        """Start the Reachy Mini daemon.

        Args:
            sim (bool): If True, run in simulation mode using Mujoco. Defaults to False.
            mockup_sim (bool): If True, run in lightweight simulation mode (no MuJoCo). Defaults to False.
            serialport (str): Serial port for real motors. Defaults to "auto", which will try to find the port automatically.
            scene (str): Name of the scene to load in simulation mode ("empty" or "minimal"). Defaults to "empty".
            wake_up_on_start (bool): If True, wake up Reachy Mini on start. Defaults to True.
            check_collision (bool): If True, enable collision checking. Defaults to False.
            kinematics_engine (str): Kinematics engine to use. Defaults to "AnalyticalKinematics".
            headless (bool): If True, run Mujoco in headless mode (no GUI). Defaults to False.
            use_audio (bool): If True, enable audio. Defaults to True.
            hardware_config_filepath (str | None): Path to the hardware configuration YAML file. Defaults to None.
            on_wake_up_callback (Callable[[], None] | None): Fired once each time the robot finishes waking up. Defaults to None.

        Returns:
            DaemonState: The current state of the daemon after attempting to start it.

        """
        if self._status.state == DaemonState.RUNNING:
            self.logger.warning("Daemon is already running.")
            return self._status.state

        if self._resting:
            # rest() kept everything up: only wake the robot.
            self.logger.info("Resuming Reachy Mini daemon...")
            if wake_up_on_start:
                self._status.state = DaemonState.STARTING
                if not await self._wake_up():
                    return self._status.state
            self._status.state = DaemonState.RUNNING
            return self._status.state

        self.logger.info(
            f"Daemon start parameters: sim={sim}, mockup_sim={mockup_sim}, serialport={serialport}, scene={scene}, wake_up_on_start={wake_up_on_start}, check_collision={check_collision}, kinematics_engine={kinematics_engine}, headless={headless}, hardware_config_filepath={hardware_config_filepath}"
        )

        # mockup-sim behaves exactly like a real robot for apps (they open webcam directly)
        # Only MuJoCo (--sim) sets simulation_enabled=True (streams video via UDP)
        self._status.simulation_enabled = sim
        self._status.mockup_sim_enabled = mockup_sim

        # The wireless version binds all interfaces and advertises its LAN
        # address; loopback-only configurations have no meaningful wlan_ip.
        if self.wireless_version:
            self._status.wlan_ip = get_ip_address()

        # When no_media is set, override use_audio to False
        effective_use_audio = use_audio and not self.no_media

        self._start_params = {
            "sim": sim,
            "mockup_sim": mockup_sim,
            "serialport": serialport,
            "headless": headless,
            "use_audio": effective_use_audio,
            "scene": scene,
        }

        self.logger.info("Starting Reachy Mini daemon...")
        self._status.state = DaemonState.STARTING

        try:
            self.backend = self._setup_backend(
                wireless_version=self.wireless_version,
                sim=sim,
                mockup_sim=mockup_sim,
                serialport=serialport,
                scene=scene,
                check_collision=check_collision,
                kinematics_engine=kinematics_engine,
                headless=headless,
                use_audio=effective_use_audio,
                hardware_config_filepath=hardware_config_filepath,
            )

            self.commands = CommandServer(self.backend)
            self.ws_server = WSServer(commands=self.commands)
            self.ws_server.start()
            self._thread_publish_status = Thread(
                target=self._publish_status, daemon=True
            )
            self._thread_publish_status.start()

            def backend_wrapped_run() -> None:
                assert self.backend is not None, (
                    "Backend should be initialized before running."
                )

                try:
                    self.backend.wrapped_run()
                except Exception as e:
                    self.logger.error(f"Backend encountered an error: {e}")
                    self._status.state = DaemonState.ERROR
                    self._status.error = str(e)
                    if self.ws_server is not None:
                        self.ws_server.stop()
                    self.backend = None
                    self.commands = None

            self.backend_run_thread = Thread(target=backend_wrapped_run)
            self.backend_run_thread.start()

            if not self.backend.ready.wait(timeout=2.0):
                self.logger.error(
                    "Backend is not ready after 2 seconds. Some error occurred."
                )
                self._status.state = DaemonState.ERROR
                self._status.error = self.backend.error
                return self._status.state

            if self._media_server and not self._media_released:
                if self.commands is not None:
                    self.commands.setup_media_server(self._media_server)
                    self.commands.set_restart_daemon_callback(
                        self._spawn_webrtc_restart
                    )
                    self.commands.set_start_update_callback(self._spawn_webrtc_update)
                # A failed start leaves it stopped: /api/media/acquire, or the
                # next daemon start, retries it.
                self._media_server.start()

            # Reset the robot to a clean idle state whenever the managed app
            # slot becomes free (remote session end/drop or local app exit), so
            # no client can leave it parked awake across sessions. Registered
            # after the command loop is up (setup_media_server) so
            # `request_idle_reset()` has a loop to hop onto, and *before* the
            # relay starts so no remote session can slip through unwired.
            self.robot_app_lock.set_on_became_free_handler(self._on_robot_slot_free)
            # Counterpart: a remote successor taking the slot cancels any
            # pending idle reset right away, instead of relying on its first
            # data-channel command to do it - a handshake slower than the
            # handoff grace would otherwise take a goto_sleep mid-session.
            self.robot_app_lock.set_on_remote_acquired_handler(
                self._on_robot_slot_acquired
            )

            # Wire the JSON-RPC app relay now that the backend + broadcast
            # paths exist. Runs on this (the main) loop; the DataChannel
            # transport schedules frames onto it.
            if self.commands is not None and self.app_manager is not None:
                self._setup_jsonrpc_relay(self.commands, self.app_manager)

                # Start central signaling relay for remote WebRTC access
                # (acquire_media starts it when media is down).
                if not self._media_down():
                    await self._start_central_signaling_relay()

            # Wire the wake-up hook before any wake can fire (on-start below, or
            # later via button/REST on the wireless unit, which boots asleep).
            if on_wake_up_callback is not None:
                self.backend.set_on_wake_up_callback(on_wake_up_callback)

            if wake_up_on_start and not await self._wake_up():
                return self._status.state

            if self._status.state != DaemonState.ERROR:
                self.logger.info("Daemon started successfully.")
                self._status.state = DaemonState.RUNNING
            else:
                self.logger.error("Daemon started with errors.")

        except Exception as e:
            self._status.state = DaemonState.ERROR
            self._status.error = str(e)
            self.logger.error(f"Failed to start daemon: {e}")

        return self._status.state

    async def _wake_up(self) -> bool:
        """Torque on and wake up; on failure set the state and return False."""
        assert self.backend is not None
        try:
            self.logger.info("Waking up Reachy Mini...")
            self.backend.set_motor_control_mode(MotorControlMode.Enabled)
            await self.backend.wake_up()
            return True
        except Exception as e:
            self.logger.error(f"Error while waking up Reachy Mini: {e}")
            self._status.state = DaemonState.ERROR
            self._status.error = str(e)
        except KeyboardInterrupt:
            self.logger.warning("Wake up interrupted by user.")
            self._status.state = DaemonState.STOPPING
        return False

    @property
    def _resting(self) -> bool:
        """Stopped by rest(): backend, media and relay still up."""
        return self._status.state == DaemonState.STOPPED and self.backend is not None

    async def rest(self, goto_sleep: bool = True) -> "DaemonState":
        """Rest the robot (asleep, or limp where it is) and report STOPPED.

        What ``/api/daemon/stop`` runs. Unlike ``stop()``, the backend, media
        and central relay stay up, so the robot stays reachable (e.g. from
        the phone after the desktop app closes); ``start()`` only wakes it.
        Outside RUNNING (e.g. ERROR) it falls back to a full ``stop()``.
        """
        if self._resting:
            return self._status.state
        if self._status.state != DaemonState.RUNNING or self.backend is None:
            return await self.stop(goto_sleep_on_stop=goto_sleep)

        self.logger.info("Resting Reachy Mini...")
        self._status.state = DaemonState.STOPPING
        try:
            if goto_sleep:
                # Ends limp at the sleep pose, whatever the last app left.
                await self.backend.reset_to_sleep()
            else:
                await self.backend.stop_running_move()
                self.backend.set_motor_control_mode(MotorControlMode.Disabled)
            self._status.state = DaemonState.STOPPED
        except Exception as e:
            self.logger.error(f"Error while resting Reachy Mini: {e}")
            self._status.state = DaemonState.ERROR
            self._status.error = str(e)
        return self._status.state

    async def stop(self, goto_sleep_on_stop: bool = True) -> "DaemonState":
        """Stop the Reachy Mini daemon.

        Args:
            goto_sleep_on_stop (bool): If True, put Reachy Mini to sleep on stop. Defaults to True.

        Returns:
            DaemonState: The current state of the daemon after attempting to stop it.

        Note:
            The relay releases its remote hold on ``self.robot_app_lock`` via
            ``relay.stop()``. A local-app hold is *not* force-released here
            because the daemon is going down; the lock object dies with the
            process. If restart-in-place is ever added, force-release the
            ``LOCAL_APP`` state here before restart.

        """
        if self._status.state == DaemonState.STOPPED and not self._resting:
            self.logger.warning("Daemon is already stopped.")
            return self._status.state

        if self.backend is None:
            self.logger.info("Daemon backend is not initialized.")
            if self.ws_server is not None:
                self.ws_server.stop()
            self._status.state = DaemonState.STOPPED
            return self._status.state

        try:
            # STOPPED here = resting: already asleep or limp.
            if self._status.state in (
                DaemonState.STOPPING,
                DaemonState.ERROR,
                DaemonState.STOPPED,
            ):
                goto_sleep_on_stop = False

            self.logger.info("Stopping Reachy Mini daemon...")
            self._status.state = DaemonState.STOPPING
            self.backend.is_shutting_down = True
            self._thread_event_publish_status.set()

            # Unwire the idle-reset hooks before tearing down the relay: stopping
            # the relay releases the remote hold on `robot_app_lock`, which would
            # otherwise fire `_on_robot_slot_free` and race the explicit
            # goto_sleep below with a second one.
            self.robot_app_lock.set_on_became_free_handler(None)
            self.robot_app_lock.set_on_remote_acquired_handler(None)

            # Close the JSON-RPC app relay (drops the app /rpc connection and
            # fails any in-flight calls) before tearing the backend down.
            if self._jsonrpc_relay is not None:
                await self._jsonrpc_relay.aclose()
                self._jsonrpc_relay = None

            if self._media_server and not self._media_released:
                # Stop the central signaling relay first: it ends its
                # sessions on central while they still exist, so clients
                # are told the robot is going away.
                await self._stop_central_signaling_relay()
                # Stop pipeline (NULL) to release camera/audio hardware so
                # external tools (rpicam-still, etc.) can access them.
                # start() will rebuild the pipeline from scratch.
                self._media_server.stop()

            if goto_sleep_on_stop:
                try:
                    self.logger.info("Putting Reachy Mini to sleep...")
                    # Whatever the last app left behind (gravity compensation,
                    # limp motors, a per-motor torque cut), reset_to_sleep
                    # re-establishes position control before moving and ends
                    # limp at the sleep pose - so no explicit disable here.
                    await self.backend.reset_to_sleep()
                except Exception as e:
                    self.logger.error(f"Error while putting Reachy Mini to sleep: {e}")
                    self._status.state = DaemonState.ERROR
                    self._status.error = str(e)
                except KeyboardInterrupt:
                    self.logger.warning("Sleep interrupted by user.")
                    self._status.state = DaemonState.STOPPING

            self.backend.should_stop.set()
            if self.backend_run_thread is not None:
                self.backend_run_thread.join(timeout=5.0)
                if self.backend_run_thread.is_alive():
                    self.logger.warning(
                        "Backend did not stop in time, forcing shutdown."
                    )
                    self._status.state = DaemonState.ERROR

            self.backend.close()
            self.backend.ready.clear()

            # WS server must be closed after backend finishes to publish all data
            if self.ws_server is not None:
                self.ws_server.stop()

            if self._status.state != DaemonState.ERROR:
                self.logger.info("Daemon stopped successfully.")
                self._status.state = DaemonState.STOPPED
        except Exception as e:
            self.logger.error(f"Error while stopping the daemon: {e}")
            self._status.state = DaemonState.ERROR
            self._status.error = str(e)
        except KeyboardInterrupt:
            self.logger.warning("Daemon already stopping...")

        if self.backend is not None:
            backend_status = self.backend.get_status()
            if backend_status.error:
                self._status.state = DaemonState.ERROR

            self.backend = None
            self.commands = None

        return self._status.state

    async def restart(
        self,
        sim: Optional[bool] = None,
        mockup_sim: Optional[bool] = None,
        serialport: Optional[str] = None,
        scene: Optional[str] = None,
        headless: Optional[bool] = None,
        use_audio: Optional[bool] = None,
        wake_up_on_start: Optional[bool] = None,
        goto_sleep_on_stop: Optional[bool] = None,
    ) -> "DaemonState":
        """Restart the Reachy Mini daemon.

        Args:
            sim (bool): If True, run in simulation mode using Mujoco. Defaults to None (uses the previous value).
            mockup_sim (bool): If True, run in lightweight simulation mode (no MuJoCo). Defaults to None (uses the previous value).
            serialport (str): Serial port for real motors. Defaults to None (uses the previous value).
            scene (str): Name of the scene to load in simulation mode ("empty" or "minimal"). Defaults to None (uses the previous value).
            headless (bool): If True, run Mujoco in headless mode (no GUI). Defaults to None (uses the previous value).
            use_audio (bool): If True, enable audio. Defaults to None (uses the previous value).
            wake_up_on_start (bool): If True, wake up Reachy Mini on start. Defaults to None (don't wake up).
            goto_sleep_on_stop (bool): If True, put Reachy Mini to sleep on stop. Defaults to None (don't go to sleep).

        Returns:
            DaemonState: The current state of the daemon after attempting to restart it.

        """
        if self._status.state == DaemonState.STOPPED:
            self.logger.warning("Daemon is not running.")
            return self._status.state

        if self._status.state in (DaemonState.RUNNING, DaemonState.ERROR):
            self.logger.info("Restarting Reachy Mini daemon...")

            await self.stop(
                goto_sleep_on_stop=goto_sleep_on_stop
                if goto_sleep_on_stop is not None
                else False
            )
            params: dict[str, Any] = {
                "sim": sim if sim is not None else self._start_params["sim"],
                "mockup_sim": mockup_sim
                if mockup_sim is not None
                else self._start_params["mockup_sim"],
                "serialport": serialport
                if serialport is not None
                else self._start_params["serialport"],
                "scene": scene if scene is not None else self._start_params["scene"],
                "headless": headless
                if headless is not None
                else self._start_params["headless"],
                "use_audio": use_audio
                if use_audio is not None
                else self._start_params["use_audio"],
                "wake_up_on_start": wake_up_on_start
                if wake_up_on_start is not None
                else False,
            }

            return await self.start(**params)

        raise NotImplementedError(
            "Restarting is only supported when the daemon is in RUNNING or ERROR state."
        )

    def _spawn_webrtc_restart(self) -> None:
        """Run ``self.restart()`` on a fresh thread.

        Called from the backend's WebRTC ``restart_daemon`` handler to
        recover from a broken backend state (e.g. a dead motor
        controller) without forcing a ``systemctl restart`` or a REST
        round-trip. Mirrors ``bg_job_register.run_command``: a daemon
        thread starts its own asyncio loop, runs ``restart()``, then
        exits. We can't reuse the FastAPI background-job registry from
        here because the backend has no FastAPI ``Request`` context.

        Returns immediately so the caller can flush its DataChannel
        ack before the WebRTC stack is torn down.
        """
        if self._status.state == DaemonState.STOPPED:
            self.logger.warning(
                "Ignoring WebRTC restart_daemon: daemon already stopped."
            )
            return

        def _run() -> None:
            try:
                asyncio.run(self.restart())
            except Exception as e:
                self.logger.error(f"WebRTC restart_daemon failed: {e}")

        Thread(target=_run, daemon=True, name="webrtc-restart-daemon").start()

    def _spawn_webrtc_update(self, pre_release: bool = False) -> Optional[str]:
        """Run a PyPI update of the daemon on a fresh thread.

        Called from the backend's WebRTC ``start_update`` handler. Mirrors
        ``_spawn_webrtc_restart`` and the REST ``/update/start`` endpoint:
        ``update_reachy_mini`` upgrades the package and ends with a
        ``systemctl restart``. We run it on a daemon thread with its own
        asyncio loop so the caller can flush its DataChannel ack before the
        WebRTC stack is torn down by the restart.

        Returns a refusal reason string when the update is declined so the
        caller can ack an error instead of ``ok`` (and never spawns the
        thread in that case); returns ``None`` once the job is accepted.
        The same guards as the REST endpoint are enforced:

        * wireless-only -- the self-update path lives in
          ``utils.wireless_version`` and has no meaning on a Lite, which is
          updated through its host machine;
        * an update must actually be available, otherwise we would force a
          needless reinstall + restart of the running version;
        * the shared ``busy_lock`` from ``routers/update.py`` is acquired so
          a WebRTC update and a concurrent REST update can never run at the
          same time and corrupt the venv.

        Progress is fanned out to every connected client as
        ``update_progress`` broadcasts (one per log line), mirroring the
        REST ``WS /update/ws/logs`` stream. A successful update restarts
        the daemon before a ``done`` event can be sent, so consumers infer
        success from the transport teardown + reconnect.
        """
        if self._status.state == DaemonState.STOPPED:
            self.logger.warning("Ignoring WebRTC start_update: daemon already stopped.")
            return "Daemon is stopped"

        # The PyPI self-update only exists on the wireless robot; a Lite is
        # updated via its host machine, so reject it here rather than failing
        # deep inside `update_reachy_mini`.
        if not self.wireless_version:
            return "start_update is only supported on Reachy Mini Wireless"

        # Local import: keeps the wireless-update dependency chain out of
        # the daemon module's import-time graph (matches routers/update.py).
        from reachy_mini.daemon.app.routers.update import busy_lock
        from reachy_mini.utils.wireless_version.update import update_reachy_mini
        from reachy_mini.utils.wireless_version.update_available import (
            is_update_available,
        )

        # Share the REST router's lock so a WebRTC-triggered update and an
        # HTTP-triggered one are mutually exclusive (a concurrent pip install
        # into the same venv would corrupt it). Acquire non-blocking up front
        # so we can reject immediately; on the accepted path the worker thread
        # owns the lock and releases it, on every rejection we release here.
        if not busy_lock.acquire(blocking=False):
            return "Update already in progress"

        try:
            if not is_update_available("reachy_mini", pre_release):
                busy_lock.release()
                return "No update available"
        except Exception as e:
            busy_lock.release()
            self.logger.error(f"WebRTC start_update availability check failed: {e}")
            return f"Update availability check failed: {e}"

        commands = self.commands

        def _broadcast(
            status: str, *, line: str | None = None, error: str | None = None
        ) -> None:
            if commands is None:
                return
            payload: dict[str, Any] = {"type": "update_progress", "status": status}
            if line is not None:
                payload["line"] = line
            if error is not None:
                payload["error"] = error
            try:
                commands.broadcast_to_all_clients(json.dumps(payload))
            except Exception as e:
                self.logger.warning(f"update_progress broadcast failed: {e}")

        class _ProgressHandler(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                _broadcast("in_progress", line=self.format(record))

        # Dedicated logger: streams update output to clients while still
        # propagating to the daemon's journalctl logs (propagate=True).
        update_logger = logging.getLogger("reachy_mini.webrtc_update")
        update_logger.setLevel(logging.INFO)
        update_logger.handlers.clear()
        update_logger.addHandler(_ProgressHandler())

        def _run() -> None:
            try:
                asyncio.run(update_reachy_mini(update_logger, pre_release=pre_release))
                _broadcast("done")
            except Exception as e:
                self.logger.error(f"WebRTC start_update failed: {e}")
                _broadcast("failed", error=str(e))
            finally:
                # On success `update_reachy_mini` triggers a `systemctl
                # restart` that kills this process before we get here; the
                # release only matters when the update failed without
                # restarting, freeing the lock for a retry.
                busy_lock.release()

        Thread(target=_run, daemon=True, name="webrtc-start-update").start()
        return None

    def status(self) -> "DaemonStatus":
        """Get the current status of the Reachy Mini daemon."""
        if self.backend is not None:
            self._status.backend_status = self.backend.get_status()
            self._status.face_target = self.backend.get_tracked_face()

            assert self._status.backend_status is not None, (
                "Backend status should not be None after backend initialization."
            )

            if self._status.backend_status.error:
                self._status.state = DaemonState.ERROR
            self._status.error = self._status.backend_status.error
        else:
            self._status.backend_status = None

        return self._status

    def _publish_status(self) -> None:
        self._thread_event_publish_status.clear()
        while self._thread_event_publish_status.is_set() is False:
            ws_server = self.ws_server
            if ws_server is not None:
                # Cleared before reading the status, so a client registered
                # from here on is woken for a status read after it connected.
                ws_server.client_connected_event().clear()
            json_str = self.status().model_dump_json()
            if ws_server is None:
                self.logger.warning(
                    f"WS server not initialized, cannot publish status: {json_str}"
                )
                time.sleep(1)
            else:
                ws_server.publish_status(json_str)
                ws_server.client_connected_event().wait(1)

    def _setup_backend(
        self,
        wireless_version: bool,
        sim: bool,
        mockup_sim: bool,
        serialport: str,
        scene: str,
        check_collision: bool,
        kinematics_engine: str,
        headless: bool,
        use_audio: bool,
        hardware_config_filepath: str | None = None,
        reflash_motors_on_start: bool = True,
    ) -> "RobotBackend | MujocoBackend | MockupSimBackend":
        if mockup_sim:
            return MockupSimBackend(
                check_collision=check_collision,
                kinematics_engine=kinematics_engine,
                use_audio=use_audio,
            )
        elif sim:
            return MujocoBackend(
                scene=scene,
                check_collision=check_collision,
                kinematics_engine=kinematics_engine,
                headless=headless,
                use_audio=use_audio,
            )
        else:
            if serialport == "auto":
                ports = find_serial_port(wireless_version=wireless_version)

                if len(ports) == 0:
                    raise RuntimeError(
                        "No Reachy Mini serial port found. "
                        "Check USB connection and permissions. "
                        "Or directly specify the serial port using --serialport."
                    )
                elif len(ports) > 1:
                    raise RuntimeError(
                        f"Multiple Reachy Mini serial ports found {ports}. "
                        "Please specify the serial port using --serialport."
                    )

                serialport = ports[0]
                self.logger.info(f"Found Reachy Mini serial port: {serialport}")

            self.logger.info(
                f"Creating RobotBackend with parameters: serialport={serialport}, check_collision={check_collision}, kinematics_engine={kinematics_engine}"
            )

            if reflash_motors_on_start:
                reflash_motors_if_needed(serialport, dont_light_up=True)

            return RobotBackend(
                serialport=serialport,
                log_level=self.log_level,
                check_collision=check_collision,
                kinematics_engine=kinematics_engine,
                use_audio=use_audio,
                wireless_version=wireless_version,
                hardware_config_filepath=hardware_config_filepath,
            )
