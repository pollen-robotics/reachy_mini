"""Tests that a bad SDK command doesn't end the /ws/sdk session (#1601).

A command that failed in ``Backend.process_command`` used to escape
``WSServer._recv_loop`` and close the client's connection. Target vectors
with the wrong length are now refused at validation, and any other command
error is logged while the session keeps running.
"""

import asyncio
import json
from typing import cast
from unittest.mock import MagicMock

import pytest
from fastapi import WebSocket, WebSocketDisconnect
from pydantic import ValidationError

from reachy_mini.daemon.ws_server import WSServer
from reachy_mini.io.protocol import SetBodyYawCmd, message_adapter

IDENTITY_POSE = [float(v) for v in (1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1)]


class ScriptedWebSocket:
    """Fake fastapi.WebSocket that delivers a fixed list of client messages."""

    def __init__(self, messages: list[str]) -> None:
        """Queue the messages ``receive_text`` returns, then disconnect."""
        self._messages = list(messages)
        self.sent: list[str] = []

    async def accept(self) -> None:
        """Accept the connection (no-op)."""

    async def send_text(self, msg: str) -> None:
        """Record an outbound message."""
        self.sent.append(msg)

    async def receive_text(self) -> str:
        """Return the next scripted message, then raise like a closed socket."""
        await asyncio.sleep(0)
        if not self._messages:
            raise WebSocketDisconnect(1000)
        return self._messages.pop(0)


async def _serve(server: WSServer, messages: list[str]) -> None:
    async with asyncio.timeout(2):
        await server.handle_client(cast(WebSocket, ScriptedWebSocket(messages)))


@pytest.mark.asyncio
async def test_failing_command_does_not_end_the_session() -> None:
    """A command that raises in the backend is logged; later commands still run."""
    backend = MagicMock()
    backend.process_command.side_effect = [ValueError("boom"), None]
    server = WSServer(backend=backend)

    await _serve(
        server,
        [
            '{"type": "set_body_yaw", "body_yaw": 0.1}',
            '{"type": "set_body_yaw", "body_yaw": 0.2}',
        ],
    )

    cmds = [call.args[0] for call in backend.process_command.call_args_list]
    assert cmds == [SetBodyYawCmd(body_yaw=0.1), SetBodyYawCmd(body_yaw=0.2)]


@pytest.mark.asyncio
async def test_malformed_set_target_is_refused_and_the_session_continues() -> None:
    """The #1601 repro: a 1-value head never reaches the backend."""
    backend = MagicMock()
    server = WSServer(backend=backend)

    await _serve(
        server,
        [
            '{"type": "set_target", "head": [0]}',
            json.dumps({"type": "set_target", "head": IDENTITY_POSE}),
        ],
    )

    assert backend.process_command.call_count == 1
    assert backend.process_command.call_args.args[0].head == IDENTITY_POSE


@pytest.mark.parametrize(
    "msg",
    [
        {"type": "set_target", "head": [0.0]},
        {"type": "set_target", "head": IDENTITY_POSE + [0.0]},
        {"type": "set_head_joints", "joints": [0.0] * 6},
        {"type": "set_antennas", "antennas": [0.0]},
        {"type": "set_full_target", "antennas": [0.0, 0.0, 0.0]},
        {"type": "goto_target", "head": [0.0] * 4},
        {
            "type": "task",
            "uuid": "00000000-0000-0000-0000-000000000000",
            "req": {
                "head": [0.0] * 9,
                "antennas": None,
                "duration": 1.0,
                "method": "minjerk",
                "body_yaw": None,
            },
            "timestamp": "2026-12-02T00:00:00",
        },
    ],
)
def test_wrong_length_target_vectors_fail_validation(msg: dict[str, object]) -> None:
    """Head poses need 16 values, head joints 7, and antennas 2."""
    with pytest.raises(ValidationError):
        message_adapter.validate_json(json.dumps(msg))


@pytest.mark.parametrize(
    "msg",
    [
        {"type": "set_target", "head": IDENTITY_POSE},
        {"type": "set_head_joints", "joints": [0.0] * 7},
        {"type": "set_antennas", "antennas": [0.1, -0.1]},
        {"type": "set_full_target", "head": IDENTITY_POSE, "antennas": [0.0, 0.0]},
        {"type": "set_full_target", "body_yaw": 0.3},
        {"type": "goto_target", "head": IDENTITY_POSE, "duration": 0.5},
    ],
)
def test_correct_length_target_vectors_validate(msg: dict[str, object]) -> None:
    """Well-formed commands from the SDKs still validate."""
    message_adapter.validate_json(json.dumps(msg))
