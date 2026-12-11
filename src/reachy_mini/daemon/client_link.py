"""Clients on the robot's network: the DataChannel protocol over a WebSocket.

A browser page reaches the daemon over WebRTC, through the HF central relay:
that needs internet, an HF account and, in practice, the mobile app or the
Space's host shell. A page on the robot's own network, a JS app's page served
by the robot first of all, can instead open ``/ws/client`` and talk to the
daemon directly, in the very protocol the data channel carries: the same
commands and replies, JSON-RPC, broadcasts and the pose stream. The SDK side
is ``ReachyMini.connectLan``.

``LocalNetworkGuardMiddleware`` checks the Host and the Origin of the
handshake; there is no other authentication. So a client gets what an app
gets, not what the robot's owner gets: the commands robot modules may send
(:data:`~reachy_mini.daemon.app_link.APP_LINK_ALLOWED_COMMANDS`, daemon
administration refused), its app's own methods (``app.*``) and starting or
stopping apps (:data:`CLIENT_RPC_METHODS`). Installing apps, updates, the HF
token and the like stay with the REST API and WebRTC.
It is also the one daemon endpoint an installed app's page may use.
"""

from __future__ import annotations

import itertools
import json
import logging
from typing import TYPE_CHECKING, Any, AsyncIterator, Optional

from fastapi import WebSocket

from reachy_mini.daemon.app_link import APP_LINK_ALLOWED_COMMANDS, QueuedLink
from reachy_mini.io.jsonrpc import looks_like_jsonrpc, make_error

if TYPE_CHECKING:
    from reachy_mini.daemon.commands import CommandServer

# The daemon's JSON-RPC a client may call besides ``app.*``: what
# ``startRobotApp`` needs to start its app's robot module.
CLIENT_RPC_METHODS: frozenset[str] = frozenset(
    {"apps.status", "apps.list_installed", "apps.start", "apps.stop", "apps.restart"}
)

_ids = itertools.count(1)


def refusal(msg: Any) -> Optional[dict[str, Any]]:
    """Return the reply refusing ``msg`` from a LAN client, or None to serve it.

    An empty reply means: drop it, nobody waits for an answer. A frame that
    is no command at all passes: the command server answers it with its
    usual error.
    """
    if not isinstance(msg, dict):
        return None
    if looks_like_jsonrpc(msg):
        method = msg.get("method")
        if isinstance(method, str) and (
            method.startswith("app.") or method in CLIENT_RPC_METHODS
        ):
            return None
        if msg.get("id") is None:
            return {}
        return make_error(
            msg["id"],
            message=f"{method!r} is not available on /ws/client",
            reason="not_available",
        )
    kind = msg.get("type")
    if not isinstance(kind, str) or kind in APP_LINK_ALLOWED_COMMANDS:
        return None
    return {
        "status": "error",
        "error": f"command {kind!r} is not available on /ws/client",
        "command": kind,
    }


class ClientLink(QueuedLink):
    """One client connected to ``/ws/client``."""

    def __init__(
        self,
        ws: WebSocket,
        commands: "CommandServer",
        logger: Optional[logging.Logger] = None,
    ) -> None:
        """Serve ``ws`` (already accepted) with ``commands``."""
        super().__init__(
            f"lan:{next(_ids)}", logger or logging.getLogger("reachy_mini.client_link")
        )
        self.ws = ws
        self.commands = commands

    async def run(self) -> None:
        """Serve the client until it leaves."""
        self.logger.info("LAN client %s connected", self.peer_id)
        await super().run()

    def _closed(self) -> None:
        self.commands.client_closed(self.peer_id)
        self.logger.info("LAN client %s left", self.peer_id)

    async def _receive(self) -> AsyncIterator[str]:
        while True:
            message = await self.ws.receive()
            if message["type"] == "websocket.disconnect":
                return
            text = message.get("text")
            if text is None:
                text = (message.get("bytes") or b"").decode(errors="replace")
            yield text

    async def _send_text(self, text: str) -> None:
        await self.ws.send_text(text)

    def _get_commands(self) -> "CommandServer":
        return self.commands

    def _dispatch(self, text: str) -> None:
        try:
            msg = json.loads(text)
        except ValueError:
            msg = None
        refused = refusal(msg)
        if refused is not None:
            if refused:
                self._send_dict(refused)
            return
        kind = msg.get("type") if isinstance(msg, dict) else None
        # The pose stream rides the WebRTC `pose` channel; here, this socket.
        if kind in ("subscribe_pose", "unsubscribe_pose"):
            self._set_pose_push(kind == "subscribe_pose")
            self._send_dict({"status": "ok", "command": kind})
            return
        self.commands.submit_client_message(self.peer_id, text, self._send_dict)
