"""WebSocket client for Reachy Mini.

Connects to the daemon's /ws/sdk endpoint and provides cached state,
fire-and-forget commands, and task request/progress tracking.
"""

import ipaddress
import logging
import platform
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from importlib.metadata import version
from typing import Any, Dict, List, Optional
from uuid import UUID, uuid4

import numpy as np
import numpy.typing as npt
import requests
import websockets.exceptions
import websockets.sync.client as ws_sync
from pydantic import ValidationError

from reachy_mini.io.abstract import AbstractClient
from reachy_mini.io.protocol import (
    MOVE_BUSY_ERROR,
    AnyCommand,
    AnyTaskRequest,
    DaemonStatus,
    HeadPoseMsg,
    ImuDataMsg,
    JointPositionsMsg,
    MoveBusyError,
    RecordedDataMsg,
    SubscribeImuCmd,
    TaskProgress,
    TaskRequest,
    UnsubscribeImuCmd,
    server_msg_adapter,
)

logger = logging.getLogger(__name__)

# Waits between reconnection attempts: the first one, then doubled up to the cap.
RECONNECT_FIRST_DELAY_S = 0.5
RECONNECT_MAX_DELAY_S = 5.0

# Given to tasks still waiting when the line dies. Never sent by the daemon.
CONNECTION_LOST_ERROR = "Lost connection with the server."


def _is_loopback_host(host: str) -> bool:
    """Return True if `host` is localhost or a loopback IP address."""
    normalized_host = host.strip().strip("[]").lower()
    if normalized_host == "localhost":
        return True
    try:
        return ipaddress.ip_address(normalized_host).is_loopback
    except ValueError:
        return False


def _pin_localhost_to_ipv4(host: str) -> str:
    """Replace ``localhost`` with ``127.0.0.1``; leave any other host untouched.

    ``localhost`` resolves to ``::1`` first, but the daemon only listens on
    IPv4 (``127.0.0.1``, or ``0.0.0.0`` on the wireless). Linux and macOS
    refuse the IPv6 attempt instantly; Windows retries a refused connection
    for ~2 s before falling back to IPv4, which delayed every local SDK
    connection and every HTTP call built from ``WSClient.host``.
    """
    return "127.0.0.1" if host.strip().lower() == "localhost" else host


def _client_header() -> str:
    """Identify this SDK to the daemon's anonymous telemetry."""
    system = platform.system().lower()
    os_name = "macos" if system == "darwin" else system
    return f"python_sdk/{version('reachy_mini')} ({os_name})"


class WSClient(AbstractClient):
    """WebSocket client for Reachy Mini."""

    def __init__(self, host: str = "localhost", port: int = 8000) -> None:
        """Initialize the WebSocket client.

        Args:
            host: Hostname or IP of the daemon.
            port: Port of the daemon's FastAPI server.

        """
        host = _pin_localhost_to_ipv4(host)
        self.host = host
        self.port = port

        self.joint_position_received = threading.Event()
        self.head_pose_received = threading.Event()
        self.status_received = threading.Event()
        self.imu_data_received = threading.Event()

        self._last_joint_positions: JointPositionsMsg | None = None
        self._last_head_pose: HeadPoseMsg | None = None
        self._last_imu_data: ImuDataMsg | None = None
        self._imu_wanted = False
        self._last_recorded_data: RecordedDataMsg | None = None
        self._recorded_data_ready = threading.Event()
        self._is_alive = False
        self._last_status: DaemonStatus | None = None

        self.tasks: dict[UUID, TaskState] = {}
        self._tasks_lock = threading.Lock()

        self._ws: ws_sync.ClientConnection | None = None
        self._recv_thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._heartbeat = threading.Event()

        self._uri = f"ws://{host}:{port}/ws/sdk"
        self._ws = self._open_socket()

        # Start receive loop in background thread
        self._recv_thread = threading.Thread(target=self._recv_loop, daemon=True)
        self._recv_thread.start()

    def _open_socket(self) -> ws_sync.ClientConnection:
        """Open a WebSocket to the daemon.

        Raises:
            ConnectionError: If the daemon cannot be reached.

        """
        # permessage-deflate buys nothing on loopback (no network to save
        # bandwidth on) and costs CPU at the daemon's 50 Hz state stream rate.
        compression = None if _is_loopback_host(self.host) else "deflate"
        try:
            ws = ws_sync.connect(
                self._uri,
                compression=compression,
                additional_headers={"X-Reachy-Client": _client_header()},
            )
            # imu_data is opt-in: mute it until the first get_current_imu_data().
            if not self._imu_wanted:
                ws.send(UnsubscribeImuCmd().model_dump_json())
            return ws
        except (
            OSError,
            websockets.exceptions.InvalidHandshake,
            websockets.exceptions.ConnectionClosed,
            TimeoutError,
        ) as e:
            raise ConnectionError(f"Failed to connect to {self._uri}: {e}") from e

    def wait_for_connection(self, timeout: float = 5.0) -> None:
        """Wait for the client to receive initial data from the server.

        Args:
            timeout: Maximum time to wait for the connection in seconds.

        Raises:
            TimeoutError: If the connection is not established within the timeout.

        """
        start = time.time()
        while not self.joint_position_received.wait(
            timeout=1.0
        ) or not self.head_pose_received.wait(timeout=1.0):
            if time.time() - start > timeout:
                self.disconnect()
                raise TimeoutError(
                    "Timeout while waiting for connection with the server."
                )
            logger.info("Waiting for connection with the server...")

        self._is_alive = True
        self._check_alive_evt = threading.Event()
        threading.Thread(target=self._check_alive, daemon=True).start()

    def _check_alive(self) -> None:
        """Periodically check if the client is still connected."""
        while not self._stop_event.is_set():
            self._is_alive = self.is_connected()
            self._check_alive_evt.set()
            time.sleep(1.0)

    def is_connected(self) -> bool:
        """Check if the client is still receiving data from the server."""
        self._heartbeat.clear()
        return self._heartbeat.wait(timeout=1.0)

    def disconnect(self) -> None:
        """Disconnect the client from the server."""
        self._stop_event.set()
        if self._ws is not None:
            try:
                self._ws.close()
            except Exception:
                pass
            self._ws = None

    def send_command(self, cmd: AnyCommand) -> None:
        """Send a typed command to the server.

        Args:
            cmd: A validated command model (one of the AnyCommand types).

        Raises:
            ConnectionError: If the connection with the server is lost.

        """
        if not self._is_alive:
            raise ConnectionError("Lost connection with the server.")

        if self._ws is not None:
            try:
                self._ws.send(cmd.model_dump_json())
            except websockets.exceptions.ConnectionClosed as e:
                raise ConnectionError("Lost connection with the server.") from e

    # ------------------------------------------------------------------
    # Receive loop
    # ------------------------------------------------------------------

    def _recv_loop(self) -> None:
        """Background thread: read messages, and reconnect when the line drops."""
        while True:
            self._read_until_closed()
            # No answer can arrive on a dead line, whoever closed it.
            self._fail_pending_tasks()
            if self._stop_event.is_set():
                return
            # False until the daemon's first message on the new socket:
            # _check_alive sets it back to True when one arrives.
            self._is_alive = False
            logger.warning("Lost connection with %s, reconnecting.", self._uri)
            if not self._reconnect():
                return

    def _read_until_closed(self) -> None:
        """Read and dispatch messages until the current socket closes."""
        if self._ws is None:
            return
        try:
            for raw in self._ws:
                if self._stop_event.is_set():
                    break
                if isinstance(raw, bytes):
                    raw = raw.decode("utf-8")
                try:
                    msg = server_msg_adapter.validate_json(raw)
                except ValidationError:
                    continue
                self._heartbeat.set()
                self._dispatch(msg)
        except websockets.exceptions.ConnectionClosed:
            pass

    def _fail_pending_tasks(self) -> None:
        """Wake every task still waiting for an answer, with CONNECTION_LOST_ERROR."""
        with self._tasks_lock:
            for task in self.tasks.values():
                if not task.event.is_set():
                    task.error = CONNECTION_LOST_ERROR
                    task.event.set()

    def _reconnect(self) -> bool:
        """Open a new socket, waiting longer after each failed attempt.

        Returns:
            True once reconnected, False if disconnect() was called meanwhile.

        """
        delay = RECONNECT_FIRST_DELAY_S
        # wait() returns True as soon as disconnect() sets the event.
        while not self._stop_event.wait(delay):
            try:
                ws = self._open_socket()
            except ConnectionError as e:
                logger.debug("Reconnection attempt failed: %s", e)
                delay = min(delay * 2, RECONNECT_MAX_DELAY_S)
                continue
            self._ws = ws
            # A first IMU read during _open_socket may have subscribed on the old socket.
            if self._imu_wanted:
                try:
                    ws.send(SubscribeImuCmd().model_dump_json())
                except websockets.exceptions.ConnectionClosed:
                    pass  # dead already: the recv loop reconnects again
            # disconnect() may have run while we were connecting: close this socket.
            if self._stop_event.is_set():
                ws.close()
                return False
            logger.info("Reconnected to %s.", self._uri)
            return True
        return False

    def _dispatch(self, msg: Any) -> None:
        """Route an incoming message to the appropriate handler."""
        if isinstance(msg, JointPositionsMsg):
            self._last_joint_positions = msg
            self.joint_position_received.set()
        elif isinstance(msg, HeadPoseMsg):
            self._last_head_pose = msg
            self.head_pose_received.set()
        elif isinstance(msg, ImuDataMsg):
            self._last_imu_data = msg
            self.imu_data_received.set()
        elif isinstance(msg, DaemonStatus):
            self._last_status = msg
            self.status_received.set()
        elif isinstance(msg, TaskProgress):
            with self._tasks_lock:
                task = self.tasks.get(msg.uuid)
            if task is not None:
                if msg.error:
                    task.error = msg.error
                if msg.finished:
                    task.event.set()
        elif isinstance(msg, RecordedDataMsg):
            self._last_recorded_data = msg
            self._recorded_data_ready.set()

    # ------------------------------------------------------------------
    # Public query methods
    # ------------------------------------------------------------------

    def get_current_joints(self) -> tuple[list[float], list[float]]:
        """Get the current joint positions."""
        assert self._last_joint_positions is not None, (
            "No joint positions received yet. Wait for the client to connect."
        )
        return (
            self._last_joint_positions.head_joint_positions.copy(),
            self._last_joint_positions.antennas_joint_positions.copy(),
        )

    def get_current_head_pose(self) -> npt.NDArray[np.float64]:
        """Get the current head pose as a 4x4 matrix."""
        assert self._last_head_pose is not None, "No head pose received yet."
        return np.array(self._last_head_pose.head_pose)

    def get_status(self, wait: bool = True, timeout: float = 5.0) -> DaemonStatus:
        """Get the last received daemon status."""
        if wait and not self.status_received.wait(timeout):
            raise TimeoutError("Status not received in time.")
        self.status_received.clear()
        assert self._last_status is not None
        return self._last_status

    def get_current_imu_data(self) -> ImuDataMsg | None:
        """Get the current IMU data.

        Returns:
            ImuDataMsg with accelerometer, gyroscope, quaternion, and temperature,
            or None if no data has been received yet or IMU is not available.

        The daemon only streams IMU data once asked: the first call
        subscribes and waits up to 0.5 s for a fresh sample.

        """
        if not self._imu_wanted:
            self._imu_wanted = True
            self.imu_data_received.clear()
            try:
                if self._ws is not None:
                    self._ws.send(SubscribeImuCmd().model_dump_json())
            except websockets.exceptions.ConnectionClosed:
                pass  # _reconnect re-subscribes since _imu_wanted is set
            # Never set on IMU-less robots (Lite), hence the short timeout.
            self.imu_data_received.wait(0.5)
        return self._last_imu_data

    def wait_for_recorded_data(self, timeout: float = 5.0) -> bool:
        """Block until the daemon publishes the frames (or timeout)."""
        return self._recorded_data_ready.wait(timeout)

    def get_recorded_data(
        self, wait: bool = True, timeout: float = 5.0
    ) -> Optional[List[Dict[str, Any]]]:
        """Return the cached recording, optionally blocking until it arrives.

        Raises `TimeoutError` if nothing shows up in time.
        """
        if wait and not self._recorded_data_ready.wait(timeout):
            raise TimeoutError("Recording not received in time.")
        self._recorded_data_ready.clear()
        if self._last_recorded_data is not None:
            return self._last_recorded_data.data.copy()
        return None

    # ------------------------------------------------------------------
    # Task management
    # ------------------------------------------------------------------

    def send_task_request(self, task_req: AnyTaskRequest) -> UUID:
        """Send a task request to the server.

        Raises:
            ConnectionError: If the connection with the server is lost.

        """
        if not self._is_alive:
            raise ConnectionError("Lost connection with the server.")

        task = TaskRequest(uuid=uuid4(), req=task_req, timestamp=datetime.now())
        # Registered before sending: the daemon can answer before send() returns.
        with self._tasks_lock:
            self.tasks[task.uuid] = TaskState(event=threading.Event(), error=None)

        assert self._ws is not None
        try:
            self._ws.send(task.model_dump_json())
        except websockets.exceptions.ConnectionClosed as e:
            # The caller never gets the uuid, so nobody would remove the task.
            with self._tasks_lock:
                del self.tasks[task.uuid]
            raise ConnectionError("Lost connection with the server.") from e

        return task.uuid

    def wait_for_task_completion(self, task_uid: UUID, timeout: float = 5.0) -> None:
        """Wait for the specified task to complete."""
        with self._tasks_lock:
            task = self.tasks.get(task_uid)
        if task is None:
            raise ValueError("Task not found.")

        task.event.wait(timeout)

        if not task.event.is_set():
            raise TimeoutError("Task did not complete in time.")
        if task.error is not None:
            with self._tasks_lock:
                del self.tasks[task_uid]
            if task.error == CONNECTION_LOST_ERROR:
                raise ConnectionError(task.error)
            if task.error == MOVE_BUSY_ERROR:
                raise MoveBusyError(f"Task failed with error: {task.error}")
            raise Exception(f"Task failed with error: {task.error}")

        with self._tasks_lock:
            del self.tasks[task_uid]

    def release_media(self) -> bool:
        """Ask the daemon to release camera/audio hardware.

        Returns:
            True on success, False on failure.

        """
        return self._media_request("/api/media/release")

    def acquire_media(self) -> bool:
        """Ask the daemon to re-acquire camera/audio hardware.

        Returns:
            True on success, False on failure.

        """
        return self._media_request("/api/media/acquire")

    def _media_request(self, path: str) -> bool:
        """POST to a daemon media endpoint.

        Returns:
            True on success, False on failure.

        """
        url = f"http://{self.host}:{self.port}{path}"
        try:
            resp = requests.post(url, timeout=10)
            resp.raise_for_status()
            return True
        except requests.RequestException as e:
            logging.warning("Media request %s failed: %s", path, e)
            return False


@dataclass
class TaskState:
    """Represents the state of a task."""

    event: threading.Event
    error: str | None
