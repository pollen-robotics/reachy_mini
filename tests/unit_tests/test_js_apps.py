"""Robot-side JS app modules: the app link.

What robot code may send through the daemon's loopback app link, and how the
link routes, filters and streams.
"""

import asyncio
import json
import typing
from typing import Any, Callable, Optional

import pytest
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

from reachy_mini.daemon.app_link import (
    APP_LINK_ALLOWED_COMMANDS,
    APP_LINK_DENIED_COMMANDS,
    AppLinkServer,
)
from reachy_mini.io.protocol import (
    AnyCommand,
    FaceTarget,
    MotorControlMode,
    StateSnapshot,
)


# ------------------------------------------------------------ command filter


def _all_command_types() -> set[str]:
    union = typing.get_args(typing.get_args(AnyCommand)[0])
    return {model.model_fields["type"].default for model in union}


def test_every_command_is_explicitly_allowed_or_denied_for_apps() -> None:
    # A new protocol command must be classified on purpose: apps only get it
    # once someone adds it to APP_LINK_ALLOWED_COMMANDS.
    types = _all_command_types()
    assert APP_LINK_ALLOWED_COMMANDS.isdisjoint(APP_LINK_DENIED_COMMANDS)
    assert APP_LINK_ALLOWED_COMMANDS | APP_LINK_DENIED_COMMANDS == types


def test_admin_commands_are_denied() -> None:
    for admin in (
        "restart_daemon",
        "start_update",
        "delete_hf_token",
        "subscribe_logs",
    ):
        assert admin in APP_LINK_DENIED_COMMANDS


# ------------------------------------------------------------ app link server


class FakeBackend:
    """Command server stand-in (and its backend): answers get_version, records
    other commands."""

    def __init__(self) -> None:
        self.backend = self
        self.sinks: list[Callable[[str], None]] = []
        self.commands: list[tuple[str, Optional[str]]] = []

    def add_broadcast_sink(self, sink: Callable[[str], None]) -> None:
        self.sinks.append(sink)

    def remove_broadcast_sink(self, sink: Callable[[str], None]) -> None:
        self.sinks.remove(sink)

    def broadcast(self, payload: str) -> None:
        for sink in list(self.sinks):
            sink(payload)

    def submit_command(
        self, cmd: Any, send: Callable[[dict[str, Any]], None], peer_id: Optional[str]
    ) -> None:
        self.commands.append((cmd.type, peer_id))
        if cmd.type == "get_version":
            send({"version": "test"})
        else:
            send({"status": "ok", "command": cmd.type})

    def build_state_snapshot(self) -> StateSnapshot:
        return StateSnapshot(
            antennas=[0.0, 0.0],
            body_yaw=0.0,
            motor_mode=MotorControlMode.Enabled,
            is_recording=False,
            is_move_running=False,
            face_target=FaceTarget(),
        )


async def _recv_json(ws: Any, timeout: float = 2.0) -> dict[str, Any]:
    return json.loads(await asyncio.wait_for(ws.recv(), timeout))


@pytest.mark.asyncio
async def test_app_link_requires_a_valid_token() -> None:
    server = AppLinkServer(lambda: FakeBackend())
    await server.start()
    try:
        async with connect(f"{server.url}/?token=nope") as ws:
            with pytest.raises(ConnectionClosed) as exc:
                await asyncio.wait_for(ws.recv(), 2)
            assert exc.value.rcvd is not None and exc.value.rcvd.code == 1008
    finally:
        await server.stop()


@pytest.mark.asyncio
async def test_app_link_routes_filters_and_streams() -> None:
    backend = FakeBackend()
    server = AppLinkServer(lambda: backend)
    await server.start()
    token = server.issue_token("demo")
    try:
        async with connect(f"{server.url}/?token={token}") as ws:
            # Allowed command: reaches the backend, reply comes back.
            await ws.send(json.dumps({"type": "get_version"}))
            assert await _recv_json(ws) == {"version": "test"}
            assert backend.commands[0][0] == "get_version"
            assert (
                backend.commands[0][1] is not None and "demo" in backend.commands[0][1]
            )

            # Admin command: refused, never reaches the backend.
            await ws.send(json.dumps({"type": "restart_daemon"}))
            reply = await _recv_json(ws)
            assert (
                reply["command"] == "restart_daemon"
                and "not available" in reply["error"]
            )
            assert [c for c, _ in backend.commands] == ["get_version"]

            # JSON-RPC is not routed from robot code.
            await ws.send(
                json.dumps({"jsonrpc": "2.0", "id": 1, "method": "apps.stop"})
            )
            refused = await _recv_json(ws)
            assert refused["id"] == 1
            assert refused["error"]["data"]["reason"] == "not_available"

            # Broadcasts reach the link, except app JSON-RPC notifications.
            backend.broadcast('{"jsonrpc":"2.0","method":"app.$event","params":{}}')
            backend.broadcast('{"type":"play_uploaded_move","started":true}')
            assert (await _recv_json(ws))["type"] == "play_uploaded_move"

            # Pose stream: ack, then seq-numbered frames.
            await ws.send(json.dumps({"type": "subscribe_pose"}))
            assert (await _recv_json(ws))["command"] == "subscribe_pose"
            frames = [await _recv_json(ws) for _ in range(3)]
            assert [f["seq"] for f in frames] == [1, 2, 3]
            assert frames[0]["state"]["antennas"] == [0.0, 0.0]

        # Disconnect unregisters the broadcast sink.
        await asyncio.sleep(0.05)
        assert backend.sinks == []
    finally:
        await server.stop()


@pytest.mark.asyncio
async def test_app_link_allows_only_default_and_declared_datasets() -> None:
    from reachy_mini.motion.recorded_move import DEFAULT_DATASETS

    backend = FakeBackend()
    server = AppLinkServer(lambda: backend)
    await server.start()
    token = server.issue_token("demo", ["me/moves"])
    try:
        async with connect(f"{server.url}/?token={token}") as ws:
            for cmd in (
                {"type": "preload_dataset", "dataset_name": "someone/huge"},
                {"type": "play_recorded_move", "move_name": "m", "dataset_name": "x/y"},
            ):
                await ws.send(json.dumps(cmd))
                reply = await _recv_json(ws)
                assert "not declared" in reply["error"]
                assert reply["command"] == cmd["type"]
            assert backend.commands == []

            for cmd in (
                {"type": "preload_dataset", "dataset_name": "me/moves"},
                {"type": "preload_dataset", "dataset_name": DEFAULT_DATASETS[0]},
                # No dataset: the default emotions library.
                {"type": "play_recorded_move", "move_name": "m"},
            ):
                await ws.send(json.dumps(cmd))
                assert (await _recv_json(ws))["status"] == "ok"
            assert len(backend.commands) == 3
    finally:
        await server.stop()


@pytest.mark.asyncio
async def test_revoking_a_token_closes_its_links() -> None:
    server = AppLinkServer(lambda: FakeBackend())
    await server.start()
    token = server.issue_token("demo")
    try:
        async with connect(f"{server.url}/?token={token}") as ws:
            await ws.send(json.dumps({"type": "get_version"}))
            await _recv_json(ws)
            server.revoke_token(token)
            with pytest.raises(ConnectionClosed):
                await asyncio.wait_for(ws.recv(), 2)
    finally:
        await server.stop()
