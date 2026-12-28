"""Move events reach healthy subscribers while another disconnects."""

import asyncio
import json

import pytest
from starlette.types import Message
from starlette.websockets import WebSocket, WebSocketState

from reachy_mini.daemon.app.routers import move


class _Subscriber:
    def __init__(self, *, transport_closed: bool = False) -> None:
        self.transport_closed = transport_closed
        self.listening = asyncio.Event()
        self.disconnect = asyncio.Event()
        self.notifications: list[str] = []
        self.websocket = WebSocket(
            {"type": "websocket", "headers": [], "query_string": b""},
            receive=self._receive,
            send=self._send,
        )

    async def _receive(self) -> Message:
        if self.websocket.client_state is WebSocketState.CONNECTING:
            return {"type": "websocket.connect"}
        self.listening.set()
        await self.disconnect.wait()
        return {"type": "websocket.disconnect", "code": 1001}

    async def _send(self, message: Message) -> None:
        if message["type"] == "websocket.send":
            if self.transport_closed:
                raise OSError("connection closed")
            self.notifications.append(json.loads(message["text"])["type"])


@pytest.mark.asyncio
async def test_move_updates_survive_one_subscriber_disconnect() -> None:
    """A send failure before receive-side disconnect must not skip a peer."""
    closed = _Subscriber(transport_closed=True)
    healthy = _Subscriber()
    closed_reader = asyncio.create_task(move.ws_move_updates(closed.websocket))
    try:
        await asyncio.wait_for(closed.listening.wait(), timeout=5)
        healthy_reader = asyncio.create_task(move.ws_move_updates(healthy.websocket))
        try:
            await asyncio.wait_for(healthy.listening.wait(), timeout=5)
            move_id = move.create_move_task(asyncio.sleep(0))
            await asyncio.wait_for(move.move_tasks[move_id.uuid], timeout=5)
        finally:
            healthy.disconnect.set()
            await asyncio.wait_for(healthy_reader, timeout=5)
    finally:
        closed.disconnect.set()
        await asyncio.wait_for(closed_reader, timeout=5)

    assert healthy.notifications == ["move_started", "move_completed"]
