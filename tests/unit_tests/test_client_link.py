"""/ws/client: the DataChannel protocol for clients on the robot's network.

A real command server on the simulated backend, behind the real route: what a
browser page on the LAN gets must be what it gets over WebRTC's data channel.
"""

import json
from types import SimpleNamespace
from typing import Any, Callable, Optional

from fastapi import FastAPI
from fastapi.testclient import TestClient

from reachy_mini.daemon.app.routers import sdk_ws
from reachy_mini.daemon.commands import CommandServer


def _app(commands: Optional[CommandServer]) -> FastAPI:
    app = FastAPI()
    app.include_router(sdk_ws.router)
    app.state.daemon = SimpleNamespace(commands=commands, ws_server=None)
    return app


def _until(ws: Any, accept: Callable[[dict[str, Any]], bool]) -> dict[str, Any]:
    for _ in range(200):
        msg = json.loads(ws.receive_text())
        if accept(msg):
            return msg
    raise AssertionError("no matching message")


def test_a_lan_client_speaks_the_data_channel_protocol(sim_backend: Any) -> None:
    commands = CommandServer(sim_backend)
    rpc: list[tuple[dict[str, Any], Optional[str]]] = []

    def relay(raw: str, reply: Callable[[dict[str, Any]], None], peer: Optional[str]) -> None:
        req = json.loads(raw)
        rpc.append((req, peer))
        reply({"jsonrpc": "2.0", "id": req["id"], "result": {"apps": []}})

    commands.set_jsonrpc_handler(relay)
    closed: list[str] = []
    commands.add_peer_disconnect_listener(closed.append)

    with TestClient(_app(commands)) as client:
        with client.websocket_connect("/ws/client") as ws:
            # A command and its reply.
            ws.send_text(json.dumps({"type": "get_version"}))
            assert "version" in _until(ws, lambda m: "version" in m)

            # JSON-RPC goes to the app relay, with this client's peer id.
            ws.send_text(json.dumps({"jsonrpc": "2.0", "id": 7, "method": "apps.list_installed"}))
            assert _until(ws, lambda m: m.get("id") == 7)["result"] == {"apps": []}
            peer = rpc[0][1]
            assert peer is not None and peer.startswith("lan:")

            # Broadcasts (app notifications included) reach it.
            commands.broadcast_to_all_clients(
                json.dumps({"jsonrpc": "2.0", "method": "app.$state", "params": {"n": 1}})
            )
            assert _until(ws, lambda m: m.get("method") == "app.$state")["params"] == {"n": 1}

            # The pose stream, on this socket.
            ws.send_text(json.dumps({"type": "subscribe_pose"}))
            frame = _until(ws, lambda m: "seq" in m)
            assert frame["state"]["head_pose"] is not None

            # A bad frame gets an error, the link stays up.
            ws.send_text("not json")
            assert "error" in _until(ws, lambda m: m.get("status") == "error")

    # Leaving is a peer going away: a session app following it hears it.
    assert closed == [peer]


def test_a_lan_client_gets_what_an_app_gets(sim_backend: Any) -> None:
    """No daemon administration, and of the daemon's JSON-RPC only app control."""
    commands = CommandServer(sim_backend)
    restarted: list[bool] = []
    commands.set_restart_daemon_callback(lambda: restarted.append(True))
    rpc: list[str] = []

    def relay(raw: str, reply: Callable[[dict[str, Any]], None], peer: Optional[str]) -> None:
        req = json.loads(raw)
        rpc.append(req["method"])
        if req.get("id") is not None:
            reply({"jsonrpc": "2.0", "id": req["id"], "result": None})

    commands.set_jsonrpc_handler(relay)

    with TestClient(_app(commands)) as client:
        with client.websocket_connect("/ws/client") as ws:
            for kind in ("restart_daemon", "delete_hf_token", "start_update", "set_telemetry"):
                ws.send_text(json.dumps({"type": kind}))
                reply = _until(ws, lambda m: m.get("command") == kind)
                assert "not available" in reply["error"]

            ws.send_text(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "apps.install_space", "params": {}}))
            assert _until(ws, lambda m: m.get("id") == 1)["error"]["data"]["reason"] == "not_available"
            # A notification is dropped: nobody waits for its answer.
            ws.send_text(json.dumps({"jsonrpc": "2.0", "method": "apps.remove", "params": {}}))

            for i, method in enumerate(("apps.status", "apps.start", "app.wave"), start=2):
                ws.send_text(json.dumps({"jsonrpc": "2.0", "id": i, "method": method}))
                assert "result" in _until(ws, lambda m: m.get("id") == i)

    assert restarted == []
    assert rpc == ["apps.status", "apps.start", "app.wave"]


def test_a_lan_client_waits_for_the_daemon() -> None:
    with TestClient(_app(None)) as client:
        try:
            with client.websocket_connect("/ws/client") as ws:
                ws.receive_text()
        except Exception as e:  # noqa: BLE001 - starlette raises its own close type
            assert getattr(e, "code", None) == 1013
        else:
            raise AssertionError("connected without a daemon")
