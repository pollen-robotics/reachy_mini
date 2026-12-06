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

A browser gets camera and audio as WebRTC tracks; robot code gets them on a
second path of the same server, ``/media`` (see :class:`_MediaLink` and
:mod:`reachy_mini.daemon.app_media`), within what its manifest declares.
"""

from __future__ import annotations

import asyncio
import json
import logging
import secrets
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, AsyncIterator, Callable, Iterable, Optional
from urllib.parse import parse_qs, urlparse

from websockets.asyncio.server import Server, ServerConnection, serve

from reachy_mini.daemon.app_media import (
    FRAME_FORMATS,
    MediaSource,
    MediaUnavailable,
    SpeechOffsets,
)
from reachy_mini.io.jsonrpc import looks_like_jsonrpc, make_error
from reachy_mini.io.protocol import PoseFrame, SetSpeechOffsetsCmd, command_adapter

if TYPE_CHECKING:
    from reachy_mini.daemon.commands import CommandServer

# Builds the robot's media for one module (see app_media.LocalMedia); takes
# where its head-wobble offsets go.
MediaFactory = Callable[[Callable[[SpeechOffsets], None]], MediaSource]

# Commands robot-side app code, and a client of /ws/client (see client_link),
# may send. Anything else is refused, so a command added to the protocol later
# stays off-limits to apps until someone decides otherwise
# (tests/unit_tests/test_js_apps.py makes that decision explicit for every
# command).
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
# Mic chunks are dropped while this many messages wait: a module that stalls
# loses audio, it does not grow the daemon's memory.
_MAX_QUEUED_BEFORE_MIC_DROP = 64

# What each media request needs the manifest to grant ("media").
_MEDIA_GRANT = {"frame": "camera", "mic": "microphone"}


@dataclass(frozen=True)
class AppGrant:
    """What the app a token was minted for may use, from its manifest."""

    app_name: str
    datasets: frozenset[str] = frozenset()
    media: frozenset[str] = frozenset()


def pack_media(header: dict[str, Any], payload: bytes = b"") -> bytes:
    """Frame a binary media message: u32 LE header length, JSON header, payload."""
    head = json.dumps(header).encode()
    return struct.pack("<I", len(head)) + head + payload


def unpack_media(message: bytes) -> tuple[dict[str, Any], bytes]:
    """Split a binary media message; raise ``ValueError`` if malformed."""
    if len(message) < 4:
        raise ValueError("media message too short")
    (size,) = struct.unpack_from("<I", message)
    if 4 + size > len(message):
        raise ValueError("media header overruns the message")
    header = json.loads(message[4 : 4 + size])
    if not isinstance(header, dict):
        raise ValueError("media header must be a JSON object")
    return header, message[4 + size :]


class AppLinkServer:
    """Loopback WebSocket server for robot-side app code."""

    def __init__(
        self,
        get_commands: Callable[[], Optional["CommandServer"]],
        logger: Optional[logging.Logger] = None,
        media: Optional[MediaFactory] = None,
    ) -> None:
        """Create the server (not started).

        Args:
            get_commands: returns the live command server, or ``None`` while
                the daemon is stopped (commands are then refused).
            logger: optional logger.
            media: builds the robot's media for a module; None when the daemon
                runs without media (media requests are then refused).

        """
        self._get_commands = get_commands
        self.logger = logger or logging.getLogger("reachy_mini.app_link")
        self._media = media
        self._server: Optional[Server] = None
        self._port: Optional[int] = None
        self._tokens: dict[str, AppGrant] = {}
        self._links: set[_Link | _MediaLink] = set()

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

    def issue_token(
        self,
        app_name: str,
        datasets: Iterable[str] = (),
        media: Iterable[str] = (),
    ) -> str:
        """Mint a token that lets the named app open links.

        ``datasets``: the recorded-move datasets its manifest declares, which
        it may play or preload besides the robot's default ones. ``media``:
        what of the camera and microphone it declares.
        """
        token = secrets.token_urlsafe(24)
        self._tokens[token] = AppGrant(app_name, frozenset(datasets), frozenset(media))
        return token

    def revoke_token(self, token: str) -> None:
        """Revoke a token and drop the links opened with it."""
        self._tokens.pop(token, None)
        for link in list(self._links):
            if link.token == token:
                asyncio.ensure_future(link.ws.close(code=1008, reason="revoked"))

    # -- connection handling ----------------------------------------------

    async def _handle(self, ws: ServerConnection) -> None:
        url = urlparse(ws.request.path if ws.request is not None else "")
        token = (parse_qs(url.query).get("token") or [""])[0]
        grant = self._tokens.get(token)
        if grant is None:
            await ws.close(code=1008, reason="invalid token")
            return

        link: _Link | _MediaLink
        if url.path == "/media":
            if any(isinstance(x, _MediaLink) and x.token == token for x in self._links):
                # Each would open its own audio pipeline.
                await ws.close(code=1008, reason="media link already open")
                return
            link = _MediaLink(self, ws, token, grant)
        else:
            link = _Link(self, ws, token, grant.app_name, grant.datasets)
        self._links.add(link)
        self.logger.info("App %s linked (%s)", grant.app_name, url.path or "/")
        try:
            await link.run()
        finally:
            self._links.discard(link)
            self.logger.info("App %s unlinked (%s)", grant.app_name, url.path or "/")


class QueuedLink:
    """A client of the DataChannel protocol over a WebSocket.

    What the robot module's link and ``/ws/client`` share: an outbox that
    replies and broadcasts from any thread go through, the pose stream (the
    WebRTC ``pose`` channel's frames, on this socket), and the session loop.
    A subclass gives the transport (``_receive``, ``_send_text``), the
    command server, and what its client may do (``_dispatch``).
    """

    def __init__(self, peer_id: str, logger: logging.Logger) -> None:
        """Name the client ``peer_id`` (the command server's key for it)."""
        self.peer_id = peer_id
        self.logger = logger
        self.loop = asyncio.get_running_loop()
        self.outbox: asyncio.Queue[str] = asyncio.Queue()
        self._pose_task: Optional[asyncio.Task[None]] = None

    def _receive(self) -> AsyncIterator[str]:
        raise NotImplementedError

    async def _send_text(self, text: str) -> None:
        raise NotImplementedError

    def _get_commands(self) -> Optional["CommandServer"]:
        raise NotImplementedError

    def _dispatch(self, text: str) -> None:
        raise NotImplementedError

    def _on_broadcast(self, payload: str) -> None:
        self.enqueue(payload)

    def _closed(self) -> None:
        """Run once the client is gone."""

    async def run(self) -> None:
        """Serve the client until it leaves."""
        commands = self._get_commands()
        if commands is not None:
            commands.add_broadcast_sink(self._on_broadcast)
        writer = asyncio.create_task(self._write_loop())
        try:
            async for text in self._receive():
                self._dispatch(text)
        except Exception as e:  # noqa: BLE001 - a dropped socket ends the link
            self.logger.debug("link %s read ended: %s", self.peer_id, e)
        finally:
            commands = self._get_commands()
            if commands is not None:
                commands.remove_broadcast_sink(self._on_broadcast)
            self._set_pose_push(False)
            writer.cancel()
            self._closed()

    # Thread-safe: replies come from the command loop, broadcasts from anywhere.
    def enqueue(self, payload: str, droppable: bool = False) -> None:
        """Queue ``payload`` for the client; ``droppable`` ones go when it lags."""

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

    async def _write_loop(self) -> None:
        while True:
            await self._send_text(await self.outbox.get())

    def _set_pose_push(self, enabled: bool) -> None:
        if enabled and self._pose_task is None:
            self._pose_task = asyncio.create_task(
                push_pose(
                    self._get_commands,
                    lambda frame: self.enqueue(frame, droppable=True),
                )
            )
        elif not enabled and self._pose_task is not None:
            self._pose_task.cancel()
            self._pose_task = None


class _Link(QueuedLink):
    """One robot-side app connection."""

    def __init__(
        self,
        server: AppLinkServer,
        ws: ServerConnection,
        token: str,
        app_name: str,
        datasets: frozenset[str] = frozenset(),
    ) -> None:
        super().__init__(f"app-link:{app_name}:{id(self):x}", server.logger)
        self.server = server
        self.ws = ws
        self.token = token
        self.app_name = app_name
        self.datasets = datasets

    async def _receive(self) -> AsyncIterator[str]:
        async for message in self.ws:
            yield message if isinstance(message, str) else message.decode()

    async def _send_text(self, text: str) -> None:
        await self.ws.send(text)

    def _get_commands(self) -> Optional["CommandServer"]:
        return self.server._get_commands()

    def _on_broadcast(self, payload: str) -> None:
        # App JSON-RPC notifications are re-broadcast to every client; the app
        # already knows what it sent, so don't echo them back.
        if payload.lstrip().startswith('{"jsonrpc"'):
            return
        self.enqueue(payload)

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

        commands = self._get_commands()
        if commands is None:
            self._send_dict({"error": "daemon is not running", "command": cmd.type})
            return
        commands.submit_command(cmd, self._send_dict, self.peer_id)

    def _may_use_dataset(self, dataset: str) -> bool:
        # Lazy: recorded_move pulls in huggingface_hub.
        from reachy_mini.motion.recorded_move import DEFAULT_DATASETS

        return dataset in DEFAULT_DATASETS or dataset in self.datasets


async def push_pose(
    get_commands: Callable[[], Optional["CommandServer"]],
    send: Callable[[str], None],
) -> None:
    """Send the robot state as pose frames at ``POSE_PUSH_HZ`` until cancelled.

    What the WebRTC ``pose`` channel carries (``{"seq", "state"}``), for
    transports that have no such channel. Own sequence: the backend's
    ``_pose_seq`` belongs to the GLib thread.
    """
    # Deadline-scheduled so the stream doesn't drift slower than the rate.
    period = 1.0 / POSE_PUSH_HZ
    next_t = time.monotonic()
    seq = 0
    while True:
        commands = get_commands()
        if commands is not None:
            try:
                snapshot = commands.backend.build_state_snapshot()
            except Exception:  # noqa: BLE001 - not ready yet: skip the tick
                snapshot = None
            if snapshot is not None:
                seq += 1
                send(PoseFrame(state=snapshot, seq=seq).model_dump_json())
        next_t += period
        delay = next_t - time.monotonic()
        if delay < 0:
            next_t = time.monotonic()
            delay = 0
        await asyncio.sleep(delay)


class _MediaLink:
    """One robot-side app's media connection (``/media``).

    Text requests carry an ``id`` and get a reply with it::

        {"type": "frame", "id": 1, "width": 640, "format": "jpeg", "quality": 80}
        {"type": "mic", "id": 2, "on": true}
        {"type": "speaker_clear", "id": 3}
        {"type": "wobble", "id": 4, "on": true}

    Binary messages (see :func:`pack_media`) carry samples and frames: from the
    app, ``{"type": "speaker"}`` + float32 samples; to it, ``{"type": "mic"}``
    + float32 samples and ``{"type": "frame", "id": ...}`` + the frame. Audio is
    interleaved at the rates and channels announced in the first message,
    ``{"type": "hello", ...}``.
    """

    def __init__(
        self, server: AppLinkServer, ws: ServerConnection, token: str, grant: AppGrant
    ) -> None:
        self.server = server
        self.ws = ws
        self.token = token
        self.grant = grant
        self.peer_id = f"app-media:{grant.app_name}:{id(self):x}"
        self.loop = asyncio.get_running_loop()
        self.outbox: asyncio.Queue[str | bytes] = asyncio.Queue()
        self._source: Optional[MediaSource] = None
        # Audio requests are served in order on one worker (speaker chunks
        # and barge-in must not overtake each other); frames are served aside,
        # on their own worker, so a slow camera never holds the audio back.
        self._audio_worker = ThreadPoolExecutor(1, thread_name_prefix="app-audio")
        self._camera_worker = ThreadPoolExecutor(1, thread_name_prefix="app-camera")
        self._frame_tasks: set[asyncio.Task[None]] = set()

    async def run(self) -> None:
        writer = asyncio.create_task(self._write_loop())
        try:
            self._send(self._hello())
            async for message in self.ws:
                if isinstance(message, bytes):
                    await self._on_binary(message)
                else:
                    await self._on_text(message)
        except Exception as e:  # noqa: BLE001 - a dropped socket ends the link
            self.server.logger.debug("media %s read ended: %s", self.peer_id, e)
        finally:
            writer.cancel()
            for task in self._frame_tasks:
                task.cancel()
            source, self._source = self._source, None
            if source is not None:
                await self.loop.run_in_executor(self._audio_worker, source.close)
            self._audio_worker.shutdown(wait=False)
            self._camera_worker.shutdown(wait=False)

    async def _write_loop(self) -> None:
        while True:
            await self.ws.send(await self.outbox.get())

    def _send(self, payload: dict[str, Any] | bytes) -> None:
        self.outbox.put_nowait(
            payload if isinstance(payload, bytes) else json.dumps(payload)
        )

    def _hello(self) -> dict[str, Any]:
        hello: dict[str, Any] = {"type": "hello", "grants": sorted(self.grant.media)}
        try:
            source = self._get_source()
        except MediaUnavailable as e:
            hello["error"] = str(e)
            return hello
        hello["mic"] = {"rate": source.mic_rate, "channels": source.mic_channels}
        hello["speaker"] = {
            "rate": source.speaker_rate,
            "channels": source.speaker_channels,
        }
        return hello

    def _get_source(self) -> MediaSource:
        if self._source is None:
            if self.server._media is None:
                raise MediaUnavailable("the daemon runs without media")
            self._source = self.server._media(self._on_speech_offsets)
        return self._source

    def _on_speech_offsets(self, offsets: SpeechOffsets) -> None:
        # From the wobbler's thread; submit_command is thread-safe.
        commands = self.server._get_commands()
        if commands is not None:
            commands.submit_command(
                SetSpeechOffsetsCmd(offsets=list(offsets)),
                lambda _: None,
                self.peer_id,
            )

    def _on_mic(self, chunk: bytes) -> None:
        # From the mic pump's thread.
        def _put() -> None:
            if self.outbox.qsize() < _MAX_QUEUED_BEFORE_MIC_DROP:
                self.outbox.put_nowait(pack_media({"type": "mic"}, chunk))

        try:
            self.loop.call_soon_threadsafe(_put)
        except RuntimeError:
            pass  # loop closed: the link is going away anyway

    async def _on_binary(self, message: bytes) -> None:
        try:
            header, payload = unpack_media(message)
            if header.get("type") != "speaker":
                raise ValueError(f"unknown media message {header.get('type')!r}")
            source = self._get_source()
            await self.loop.run_in_executor(self._audio_worker, source.play, payload)
        except Exception as e:  # noqa: BLE001 - one bad chunk must not end the link
            self._send({"type": "error", "error": f"speaker: {e}"})

    async def _on_text(self, text: str) -> None:
        try:
            req = json.loads(text)
        except ValueError:
            self._send({"type": "error", "error": "invalid JSON"})
            return
        if not isinstance(req, dict):
            self._send({"type": "error", "error": "a request is a JSON object"})
            return
        kind, req_id = req.get("type"), req.get("id")
        grant = _MEDIA_GRANT.get(str(kind))
        if grant is not None and grant not in self.grant.media:
            self._send(
                {
                    "id": req_id,
                    "error": f"{kind!r} needs the manifest to declare "
                    f'"media": ["{grant}"]',
                }
            )
            return
        if kind == "frame":
            task = asyncio.create_task(self._answer(kind, req))
            self._frame_tasks.add(task)
            task.add_done_callback(self._frame_tasks.discard)
        else:
            await self._answer(kind, req)

    async def _answer(self, kind: Any, req: dict[str, Any]) -> None:
        try:
            result = await self._serve(kind, req)
        except Exception as e:  # noqa: BLE001 - one failed request must not end the link
            self._send({"id": req.get("id"), "error": str(e)})
            return
        if isinstance(result, bytes):
            self._send(result)
        else:
            self._send({"id": req.get("id"), **result})

    async def _serve(self, kind: Any, req: dict[str, Any]) -> dict[str, Any] | bytes:
        source = self._get_source()
        audio, camera = self._audio_worker, self._camera_worker
        if kind == "frame":
            width = req.get("width")
            fmt = req.get("format", "jpeg")
            quality = req.get("quality", 80)
            if width is not None and (not isinstance(width, int) or width <= 0):
                raise ValueError("width must be a positive integer")
            if fmt not in FRAME_FORMATS:
                raise ValueError(f"format must be one of {', '.join(FRAME_FORMATS)}")
            if not isinstance(quality, int) or not 1 <= quality <= 100:
                raise ValueError("quality must be an integer from 1 to 100")
            frame = await self.loop.run_in_executor(
                camera, source.frame, width, fmt, quality
            )
            header = {
                "type": "frame",
                "id": req.get("id"),
                "width": frame.width,
                "height": frame.height,
                "format": frame.format,
                "ts": time.time(),
            }
            return pack_media(header, frame.data)
        if kind == "mic":
            if req.get("on"):
                await self.loop.run_in_executor(audio, source.start_mic, self._on_mic)
            else:
                await self.loop.run_in_executor(audio, source.stop_mic)
            return {"ok": True}
        if kind == "speaker_clear":
            await self.loop.run_in_executor(audio, source.clear_speaker)
            return {"ok": True}
        if kind == "wobble":
            on = bool(req.get("on"))
            await self.loop.run_in_executor(audio, source.set_wobbling, on)
            return {"ok": True}
        raise ValueError(f"unknown media request {kind!r}")
