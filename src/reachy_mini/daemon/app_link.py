"""Loopback link that robot-side app code uses to drive the robot.

A JS app can ship a *robot module* that the daemon runs locally in a sandboxed
Deno process (see :mod:`reachy_mini.apps.js_runtime`). That code talks to the
robot with the very same JS SDK a browser uses; only the transport differs. In
the browser it is the WebRTC DataChannel, on the robot it is this link.

The link therefore speaks the DataChannel command protocol (``{"type": ...}``
commands in, the same replies / broadcasts / ``{"state", "seq"}`` pose frames
out) over a WebSocket bound to ``127.0.0.1`` on an ephemeral port. It is
deliberately **not** served by the FastAPI app on port 8000: the Deno sandbox
grants network access to this port only, so robot code can never reach the
daemon's REST admin surface (update, Wi-Fi, HF token, app install ...).

Every connection must present a token the app manager minted for the app it
launched (``?token=...``), and every command is checked against
:data:`APP_LINK_ALLOWED_COMMANDS`: robot code gets what a remote client gets,
minus the daemon administration commands.
"""

from __future__ import annotations

import asyncio
import json
import logging
import secrets
import time
from typing import TYPE_CHECKING, Any, Callable, Iterable, Optional
from urllib.parse import parse_qs, urlparse

from websockets.asyncio.server import Server, ServerConnection, serve

from reachy_mini.io.jsonrpc import looks_like_jsonrpc, make_error
from reachy_mini.io.protocol import PoseFrame, command_adapter

if TYPE_CHECKING:
    from reachy_mini.daemon.commands import CommandServer

# Commands robot-side app code may send. Anything else is refused, so a command
# added to the protocol later stays off-limits to apps until someone decides
# otherwise (tests/unit_tests/test_js_apps.py makes that decision explicit for
# every command).
APP_LINK_ALLOWED_COMMANDS: frozenset[str] = frozenset(
    {
        # Motion
        "set_target",
        "set_head_joints",
        "set_body_yaw",
        "set_antennas",
        "set_full_target",
        "goto_target",
        "wake_up",
        "goto_sleep",
        "play_recorded_move",
        "preload_dataset",
        "stop_move",
        "upload_move_start",
        "upload_move_chunk",
        "upload_move_finish",
        "play_uploaded_move",
        "cancel_move",
        "start_recording",
        "stop_recording",
        "append_record",
        # Motors
        "set_motor_mode",
        "set_torque",
        "get_motor_mode",
        "set_gravity_compensation",
        "set_automatic_body_yaw",
        # Built-in behaviours
        "set_speech_offsets",
        "set_wobbling",
        "set_head_tracking",
        "get_tracked_face",
        # Audio
        "play_sound",
        "upload_audio_start",
        "upload_audio_chunk",
        "upload_audio_finish",
        "play_uploaded_audio",
        "cancel_audio",
        "clear_incoming_audio",
        "get_volume",
        "set_volume",
        "get_microphone_volume",
        "set_microphone_volume",
        # State / identity
        "get_state",
        "get_version",
        "get_hardware_id",
        "get_imu",
        "get_robot_name",
        "get_first_wake_up",
        "subscribe_pose",
        "unsubscribe_pose",
        # Sent by the SDK on its own; ignored (see _Link._dispatch).
        "client_hello",
    }
)

# Daemon administration: never reachable from app code.
APP_LINK_DENIED_COMMANDS: frozenset[str] = frozenset(
    {
        "restart_daemon",
        "start_update",
        "delete_hf_token",
        "set_robot_name",
        "set_first_wake_up",
        "apply_audio_config",
        "read_audio_parameter",
        "subscribe_logs",
        "unsubscribe_logs",
        # The owner's privacy choice.
        "get_telemetry",
        "set_telemetry",
    }
)

# Pose frames pushed to a subscribed link, matching the control loop rate.
POSE_PUSH_HZ = 50.0
# Pose frames are dropped (not queued) while this many frames wait to be sent:
# a stale pose is worthless, a reply is not.
_MAX_QUEUED_BEFORE_POSE_DROP = 32


class AppLinkServer:
    """Loopback WebSocket server for robot-side app code."""

    def __init__(
        self,
        get_commands: Callable[[], Optional["CommandServer"]],
        logger: Optional[logging.Logger] = None,
    ) -> None:
        """Create the server (not started).

        Args:
            get_commands: returns the live command server, or ``None`` while
                the daemon is stopped (commands are then refused).
            logger: optional logger.

        """
        self._get_commands = get_commands
        self.logger = logger or logging.getLogger("reachy_mini.app_link")
        self._server: Optional[Server] = None
        self._port: Optional[int] = None
        # token -> (app name, datasets its manifest declares)
        self._tokens: dict[str, tuple[str, frozenset[str]]] = {}
        self._links: set[_Link] = set()

    @property
    def url(self) -> str:
        """Return the ``ws://`` base URL (server must be started)."""
        if self._port is None:
            raise RuntimeError("app link server is not started")
        return f"ws://127.0.0.1:{self._port}"

    @property
    def port(self) -> Optional[int]:
        """Return the bound port, or ``None`` when stopped."""
        return self._port

    async def start(self) -> int:
        """Bind ``127.0.0.1`` on an ephemeral port; idempotent."""
        if self._server is None:
            self._server = await serve(
                self._handle, "127.0.0.1", 0, compression=None, max_size=2**22
            )
            sock = next(iter(self._server.sockets))
            self._port = sock.getsockname()[1]
            self.logger.info("App link listening on %s", self.url)
        assert self._port is not None
        return self._port

    async def stop(self) -> None:
        """Close every link and the listening socket."""
        server, self._server = self._server, None
        self._port = None
        if server is not None:
            server.close()
            await server.wait_closed()

    def issue_token(self, app_name: str, datasets: Iterable[str] = ()) -> str:
        """Mint a token that lets the named app open links.

        ``datasets``: the recorded-move datasets its manifest declares, which
        it may play or preload besides the robot's default ones.
        """
        token = secrets.token_urlsafe(24)
        self._tokens[token] = (app_name, frozenset(datasets))
        return token

    def revoke_token(self, token: str) -> None:
        """Revoke a token and drop the links opened with it."""
        self._tokens.pop(token, None)
        for link in list(self._links):
            if link.token == token:
                asyncio.ensure_future(link.ws.close(code=1008, reason="revoked"))

    # -- connection handling ----------------------------------------------

    async def _handle(self, ws: ServerConnection) -> None:
        path = ws.request.path if ws.request is not None else ""
        token = (parse_qs(urlparse(path).query).get("token") or [""])[0]
        grant = self._tokens.get(token)
        if grant is None:
            await ws.close(code=1008, reason="invalid token")
            return
        app_name, datasets = grant

        link = _Link(self, ws, token, app_name, datasets)
        self._links.add(link)
        self.logger.info("App %s linked", app_name)
        try:
            await link.run()
        finally:
            self._links.discard(link)
            self.logger.info("App %s unlinked", app_name)


class _Link:
    """One robot-side app connection."""

    def __init__(
        self,
        server: AppLinkServer,
        ws: ServerConnection,
        token: str,
        app_name: str,
        datasets: frozenset[str] = frozenset(),
    ) -> None:
        self.server = server
        self.ws = ws
        self.token = token
        self.app_name = app_name
        self.datasets = datasets
        self.peer_id = f"app-link:{app_name}:{id(self):x}"
        self.loop = asyncio.get_running_loop()
        self.outbox: asyncio.Queue[str] = asyncio.Queue()
        self._pose_task: Optional[asyncio.Task[None]] = None
        # Own sequence: the backend's `_pose_seq` belongs to the GLib thread.
        self._pose_seq = 0

    # Thread-safe: the backend replies from its own loop thread.
    def enqueue(self, payload: str, droppable: bool = False) -> None:
        def _put() -> None:
            if droppable and self.outbox.qsize() >= _MAX_QUEUED_BEFORE_POSE_DROP:
                return
            self.outbox.put_nowait(payload)

        try:
            self.loop.call_soon_threadsafe(_put)
        except RuntimeError:
            pass  # loop closed: the link is going away anyway

    def _send_dict(self, resp: dict[str, Any]) -> None:
        self.enqueue(json.dumps(resp))

    def _on_broadcast(self, payload: str) -> None:
        # App JSON-RPC notifications are re-broadcast to every client; the app
        # already knows what it sent, so don't echo them back.
        if payload.lstrip().startswith('{"jsonrpc"'):
            return
        self.enqueue(payload)

    async def run(self) -> None:
        commands = self.server._get_commands()
        if commands is not None:
            commands.add_broadcast_sink(self._on_broadcast)
        writer = asyncio.create_task(self._write_loop())
        try:
            async for message in self.ws:
                text = message if isinstance(message, str) else message.decode()
                self._dispatch(text)
        except Exception as e:  # noqa: BLE001 - a dropped socket ends the link
            self.server.logger.debug("link %s read ended: %s", self.peer_id, e)
        finally:
            commands = self.server._get_commands()
            if commands is not None:
                commands.remove_broadcast_sink(self._on_broadcast)
            self._set_pose_push(False)
            writer.cancel()

    async def _write_loop(self) -> None:
        while True:
            payload = await self.outbox.get()
            await self.ws.send(payload)

    def _dispatch(self, text: str) -> None:
        try:
            obj = json.loads(text)
        except ValueError:
            self._send_dict({"error": "invalid JSON"})
            return
        if looks_like_jsonrpc(obj):
            # Robot code must not drive `apps.*` (or itself): refuse, answering
            # calls so the caller fails fast instead of timing out.
            if obj.get("id") is not None:
                self._send_dict(
                    make_error(
                        obj["id"],
                        message="JSON-RPC is not available on the app link",
                        reason="not_available",
                    )
                )
            return
        try:
            cmd = command_adapter.validate_python(obj)
        except Exception as e:  # noqa: BLE001 - echo validation errors to the app
            self._send_dict({"error": f"Invalid command: {e}"})
            return
        if cmd.type not in APP_LINK_ALLOWED_COMMANDS:
            self._send_dict(
                {
                    "error": f"command {cmd.type!r} is not available to apps",
                    "command": cmd.type,
                }
            )
            return
        if cmd.type == "client_hello":
            # The daemon already counts the module as an app session.
            return
        dataset = getattr(cmd, "dataset_name", None)
        if dataset is not None and not self._may_use_dataset(dataset):
            # The daemon downloads it, with the owner's token: only what the
            # manifest declares, not any repo an app names at run time.
            self._send_dict(
                {
                    "error": f"dataset {dataset!r} is not declared in the app's "
                    "manifest ('datasets')",
                    "command": cmd.type,
                }
            )
            return
        if cmd.type in ("subscribe_pose", "unsubscribe_pose"):
            self._set_pose_push(cmd.type == "subscribe_pose")
            self._send_dict({"status": "ok", "command": cmd.type})
            return

        commands = self.server._get_commands()
        if commands is None:
            self._send_dict({"error": "daemon is not running", "command": cmd.type})
            return
        commands.submit_command(cmd, self._send_dict, self.peer_id)

    def _may_use_dataset(self, dataset: str) -> bool:
        # Lazy: recorded_move pulls in huggingface_hub.
        from reachy_mini.motion.recorded_move import DEFAULT_DATASETS

        return dataset in DEFAULT_DATASETS or dataset in self.datasets

    # -- pose push ---------------------------------------------------------

    def _set_pose_push(self, enabled: bool) -> None:
        if enabled and self._pose_task is None:
            self._pose_task = asyncio.create_task(self._pose_loop())
        elif not enabled and self._pose_task is not None:
            self._pose_task.cancel()
            self._pose_task = None

    async def _pose_loop(self) -> None:
        # Deadline-scheduled so the stream doesn't drift slower than the rate.
        period = 1.0 / POSE_PUSH_HZ
        next_t = time.monotonic()
        while True:
            commands = self.server._get_commands()
            if commands is not None:
                try:
                    snapshot = commands.backend.build_state_snapshot()
                except Exception:  # noqa: BLE001 - not ready yet: skip the tick
                    snapshot = None
                if snapshot is not None:
                    self._pose_seq += 1
                    frame = PoseFrame(state=snapshot, seq=self._pose_seq)
                    self.enqueue(frame.model_dump_json(), droppable=True)
            next_t += period
            delay = next_t - time.monotonic()
            if delay < 0:
                next_t = time.monotonic()
                delay = 0
            await asyncio.sleep(delay)
