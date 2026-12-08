"""Tests for CommandServer.process_command, the transport-agnostic command dispatcher.

These tests guard the regression fixed in commit 06107016: when a
``GotoTargetCmd`` arrives via WebRTC (or any JSON transport), its ``head``
field is a flattened 16-element list. The command layer must reshape it to ``(4, 4)``
before passing to ``goto_target``, otherwise downstream code (``GotoMove``)
receives a 1D array and the move silently breaks.

The bug was not caught earlier because the Python SDK's ``set_target_head_pose``
also flattens, but ``goto_target`` was historically called as a Python method
on a 4x4 ``np.ndarray`` and never went through the JSON command path.
"""

import asyncio
import json
from typing import Any, Callable

import numpy as np
import pytest

from reachy_mini.daemon.backend.mockup_sim.backend import MockupSimBackend
from reachy_mini.daemon.commands import CommandServer
from reachy_mini.io.protocol import GotoTargetCmd


def _make_commands() -> CommandServer:
    """Build a command layer over a lightweight backend (no audio, no warmup)."""
    return CommandServer(MockupSimBackend(use_audio=False))


def _make_pose_matrix() -> np.ndarray:
    """A non-identity 4x4 pose so we can detect any axis-mixing bug."""
    pose = np.eye(4, dtype=np.float64)
    pose[:3, 3] = [0.1, 0.2, 0.3]
    pose[0, 0] = 0.5
    pose[1, 1] = 0.6
    return pose


def _patch_async_goto(
    commands: CommandServer,
) -> dict[str, Any]:
    """Replace ``_async_goto`` with a spy that records call arguments.

    Returns the dict the spy writes into.
    """
    captured: dict[str, Any] = {}

    async def fake_async_goto(
        send_response: Callable[[dict[str, Any]], None],
        head: Any,
        antennas: Any,
        duration: float,
        body_yaw: float | None,
    ) -> None:
        captured["head"] = head
        captured["antennas"] = antennas
        captured["duration"] = duration
        captured["body_yaw"] = body_yaw
        send_response({"status": "ok", "command": "goto_target", "completed": True})

    commands._async_goto = fake_async_goto  # type: ignore[assignment]
    return captured


@pytest.mark.asyncio
async def test_goto_target_reshapes_flat_head_to_4x4() -> None:
    """A flat 16-element head from JSON must reach goto_target as a 4x4 array.

    Before the fix, ``np.array(cmd.head)`` produced a shape-(16,) array, which
    silently broke goto via WebRTC.
    """
    commands = _make_commands()
    captured = _patch_async_goto(commands)

    pose = _make_pose_matrix()
    flat_head = pose.flatten().tolist()
    assert len(flat_head) == 16

    responses: list[dict[str, Any]] = []
    cmd = GotoTargetCmd(head=flat_head, duration=0.25, body_yaw=0.1)
    commands.process_command(cmd, send_response=responses.append)

    # process_command schedules _async_goto via asyncio.create_task; yield once
    # so the scheduled coroutine runs and the spy records its arguments.
    await asyncio.sleep(0)

    head = captured["head"]
    assert isinstance(head, np.ndarray)
    assert head.shape == (4, 4), (
        f"GotoTargetCmd head should be reshaped to (4, 4), got {head.shape}"
    )
    np.testing.assert_array_equal(head, pose)
    assert captured["duration"] == 0.25
    assert captured["body_yaw"] == 0.1
    assert captured["antennas"] is None


@pytest.mark.asyncio
async def test_goto_target_passes_none_when_head_omitted() -> None:
    """Antennas-only goto must keep head as None (no spurious reshape)."""
    commands = _make_commands()
    captured = _patch_async_goto(commands)

    cmd = GotoTargetCmd(antennas=[0.1, -0.1], duration=0.5)
    commands.process_command(cmd, send_response=lambda _: None)
    await asyncio.sleep(0)

    assert captured["head"] is None
    np.testing.assert_array_equal(captured["antennas"], np.array([0.1, -0.1]))


@pytest.mark.asyncio
async def test_goto_target_via_webrtc_json_message() -> None:
    """Full WebRTC entry path: JSON string in, 4x4 head out.

    This reproduces the exact code path that triggered the original bug:
    a JSON string arrives on the data channel, gets parsed by
    ``command_adapter``, and is dispatched through ``process_command``.
    """
    commands = _make_commands()
    captured = _patch_async_goto(commands)

    pose = _make_pose_matrix()
    message = json.dumps(
        {
            "type": "goto_target",
            "head": pose.flatten().tolist(),
            "duration": 0.5,
        }
    )

    commands._handle_webrtc_message(peer_id="test-peer", message=message)
    await asyncio.sleep(0)

    head = captured["head"]
    assert isinstance(head, np.ndarray)
    assert head.shape == (4, 4)
    np.testing.assert_array_equal(head, pose)


def _webrtc_replies(commands: CommandServer, message: str) -> list[dict]:
    replies: list[dict] = []
    commands._send_webrtc_response = lambda _peer, resp: replies.append(resp)  # type: ignore[method-assign]
    commands._handle_webrtc_message(peer_id="test-peer", message=message)
    return replies


@pytest.mark.parametrize(
    ("message", "command"),
    [
        # A command this daemon doesn't know (newer SDK, older robot).
        ('{"type": "set_something_new", "value": 1}', "set_something_new"),
        # A known command with bad fields.
        ('{"type": "goto_target", "duration": "soon"}', "goto_target"),
        ("not json", None),
        ('["goto_target"]', None),
    ],
)
def test_invalid_webrtc_command_reply_names_the_command(
    message: str, command: str | None
) -> None:
    """The error echoes `command` when known, so the client can match it."""
    replies = _webrtc_replies(_make_commands(), message)

    assert len(replies) == 1
    assert replies[0]["status"] == "error"
    assert replies[0]["error"].startswith("Invalid command")
    assert replies[0].get("command") == command


def test_failing_webrtc_command_reply_names_the_command() -> None:
    """A command that raises in process_command answers an error with its type."""
    commands = _make_commands()

    def boom(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("boom")

    commands.process_command = boom  # type: ignore[method-assign]

    replies = _webrtc_replies(commands, '{"type": "get_state"}')

    assert replies == [{"command": "get_state", "status": "error", "error": "boom"}]
