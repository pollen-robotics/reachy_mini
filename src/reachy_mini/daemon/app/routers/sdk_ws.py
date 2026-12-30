"""WebSocket endpoints for SDK communication."""

from fastapi import APIRouter, WebSocket, WebSocketException

from reachy_mini.daemon.client_link import ClientLink

router = APIRouter()


@router.websocket("/ws/sdk")
async def ws_sdk(websocket: WebSocket) -> None:
    """Handle SDK WebSocket connections."""
    ws_server = websocket.app.state.daemon.ws_server
    if ws_server is None:
        raise WebSocketException(code=1013, reason="Daemon not ready")
    await ws_server.handle_client(websocket)


@router.websocket("/ws/client")
async def ws_client(websocket: WebSocket) -> None:
    """Serve a client on the robot's network in the DataChannel protocol.

    What a browser page gets over WebRTC, without WebRTC: see
    :mod:`reachy_mini.daemon.client_link`.
    """
    commands = websocket.app.state.daemon.commands
    if commands is None:
        raise WebSocketException(code=1013, reason="Daemon not ready")
    await websocket.accept()
    await ClientLink(websocket, commands).run()
