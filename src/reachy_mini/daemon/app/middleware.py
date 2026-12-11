"""Custom ASGI middleware for the daemon HTTP app."""

import ipaddress
import json
import logging
from collections.abc import Iterable
from urllib.parse import urlsplit

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from reachy_mini.daemon.telemetry import CLIENT_HEADER, telemetry

logger = logging.getLogger(__name__)

_CLIENT_HEADER_NAME = CLIENT_HEADER.lower().encode()


class ClientTelemetryMiddleware:
    """Report which kinds of client talk to the daemon, from ``X-Reachy-Client``."""

    def __init__(self, app: ASGIApp) -> None:
        """Wrap *app*."""
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Note the client header, then pass the request through."""
        if scope["type"] in ("http", "websocket") and telemetry.active:
            for name, value in scope.get("headers", []):
                if name == _CLIENT_HEADER_NAME:
                    telemetry.note_client(value.decode("latin-1"))
                    break
        await self.app(scope, receive, send)


class _BodyTooLarge(Exception):
    """Raised internally once a request body exceeds the configured limit."""


class MaxBodySizeMiddleware:
    """Reject requests to *paths* whose body exceeds *max_body_size* bytes.

    The limit is enforced *before* the body is parsed, so a large upload is
    never read in full:

    - an explicit ``Content-Length`` over the limit is rejected outright,
      before a single byte of the body is read;
    - a body that crosses the limit while streaming (chunked transfer, or an
      understated/absent ``Content-Length``) is aborted as soon as the
      threshold is passed.

    Other paths and non-HTTP scopes are passed through untouched.
    """

    def __init__(
        self, app: ASGIApp, *, max_body_size: int, paths: Iterable[str]
    ) -> None:
        """Wrap *app*, capping bodies on *paths* at *max_body_size* bytes."""
        self.app = app
        self.max_body_size = max_body_size
        self.paths = frozenset(paths)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Enforce the body-size limit on matching requests."""
        if scope["type"] != "http" or scope.get("path") not in self.paths:
            await self.app(scope, receive, send)
            return

        # Fast path: an honest, oversized Content-Length is rejected before the
        # body is read at all (covers curl, browsers, requests, ...).
        for name, value in scope.get("headers", []):
            if name == b"content-length":
                try:
                    declared = int(value)
                except ValueError:
                    break
                if declared > self.max_body_size:
                    await self._send_too_large(send)
                    return
                break

        received = 0
        response_started = False

        async def limited_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_body_size:
                    raise _BodyTooLarge
            return message

        async def tracking_send(message: Message) -> None:
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, limited_receive, tracking_send)
        except _BodyTooLarge:
            # The body parser raises before producing a response, so the
            # response stream is still ours to write.
            if not response_started:
                await self._send_too_large(send)
            else:
                logger.warning(
                    "Request body exceeded %d bytes after the response started",
                    self.max_body_size,
                )

    async def _send_too_large(self, send: Send) -> None:
        body = json.dumps(
            {"detail": f"Request body too large; maximum is {self.max_body_size} bytes"}
        ).encode()
        await send(
            {
                "type": "http.response.start",
                "status": 413,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode()),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})


# ---------------------------------------------------------------------------
# Local-network request guard (CAN-2026-2032024)
# ---------------------------------------------------------------------------

_SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
_LOCAL_HOSTNAMES = frozenset({"localhost", "tauri.localhost"})
_WEBVIEW_SCHEMES = frozenset({"tauri", "capacitor"})


def _parse_ip(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    try:
        return ipaddress.ip_address(host)
    except ValueError:
        return None


def _hostname_of(netloc: str) -> str | None:
    """Extract the hostname (no port, no brackets) from a netloc string."""
    try:
        return urlsplit(f"//{netloc}").hostname
    except ValueError:
        return None


def _is_local_name(host: str) -> bool:
    # Normalize case and the trailing-dot FQDN form ("reachy-mini.local.")
    # browsers may send. ".local" is never delegated in the public DNS root
    # (RFC 6762), so the suffix check alone is sound for this threat model.
    host = host.lower().rstrip(".")
    return host in _LOCAL_HOSTNAMES or host.endswith(".local")


def _is_local_origin_host(host: str) -> bool:
    """Tell whether a host is on the robot's own network (local name, private IP)."""
    if _is_local_name(host):
        return True
    ip = _parse_ip(host)
    return ip is not None and (ip.is_loopback or ip.is_private or ip.is_link_local)


def is_trusted_host(host: str | None) -> bool:
    """Check a request ``Host`` header hostname.

    IP literals are trusted (direct LAN access by IP); DNS names only if they
    are local names. A DNS-rebinding attack necessarily arrives under the
    attacker's public DNS name, which is neither.
    """
    if not host:
        return False
    if _parse_ip(host) is not None:
        return True
    return _is_local_name(host)


def is_app_page_origin(origin: str) -> bool:
    """Check whether ``origin`` is the page of a JS app installed here.

    The robot serves each installed JS app's page from its own address, on a
    port of the app's own (see ``reachy_mini.apps.js_sites``): code from the
    app's Space, at a private-network origin, which is not the local user.
    The port names the app; the host only has to be local, as the page may be
    reached under any of the robot's addresses or names. A website on the same
    port is not an app's page: it is refused like any other site.
    """
    try:
        parts = urlsplit(origin)
        port = parts.port
    except ValueError:
        return False
    if parts.scheme != "http" or port is None:
        return False
    if not parts.hostname or not _is_local_origin_host(parts.hostname):
        return False
    from reachy_mini.apps.js_installed import page_ports

    return port in page_ports()


def is_trusted_origin(origin: str) -> bool:
    """Check the ``Origin`` header of a state-changing request.

    Note there is deliberately no "same as the request Host" shortcut: it
    would let a public-IP origin through whenever the robot is reached at
    that same public IP, and every legitimate origin already matches the
    local-name or loopback/private/link-local branches below.
    """
    try:
        parts = urlsplit(origin)
    except ValueError:
        return False
    if parts.scheme in _WEBVIEW_SCHEMES:
        # The Tauri/Capacitor webviews only ever emit <scheme>://localhost.
        return parts.hostname == "localhost"
    if parts.scheme not in ("http", "https"):
        return False
    if is_app_page_origin(origin):
        return False
    host = parts.hostname
    return bool(host and _is_local_origin_host(host))


class LocalNetworkGuardMiddleware:
    """Reject browser-borne cross-site attacks on the unauthenticated API.

    The API relies on network locality instead of authentication. Two browser
    tricks let an internet page reach it anyway (CAN-2026-2032024):

    - DNS rebinding: the attacker's domain re-resolves to the robot's LAN IP,
      making the page same-origin with the API. Blocked by requiring the
      ``Host`` header to be an IP literal, ``localhost``, or a ``.local``
      mDNS name -- a rebound request arrives under a public DNS name.
    - Cross-site request forgery: CORS (see ``CORS_ORIGIN_REGEX``) only stops
      the page from *reading* responses; a preflight-free "simple" POST still
      executes server-side. Blocked by rejecting state-changing requests
      whose ``Origin`` is not the robot itself, a local/private-network
      origin, or a native webview scheme (Tauri/Capacitor).

    WebSocket handshakes get both checks too, and are never treated as a
    "safe" method: browsers apply no CORS to WebSockets, so a cross-site
    page would otherwise get read *and* write access to the WS endpoints.

    The page of a JS app installed here (``is_app_page_origin``) runs the
    app's own code: it reaches nothing but ``app_page_paths``, whatever the
    method.

    Requests without an ``Origin`` header (curl, the Python SDK, native apps)
    pass untouched: this guards against browsers acting as confused deputies,
    not against direct LAN clients.
    """

    def __init__(self, app: ASGIApp, app_page_paths: Iterable[str] = ()) -> None:
        """Wrap *app* with Host and Origin validation."""
        self.app = app
        self.app_page_paths = frozenset(app_page_paths)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Validate the Host and Origin headers of HTTP and WebSocket requests."""
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return

        # Collect ALL Host/Origin occurrences: uvicorn/h11 forwards requests
        # carrying duplicate Host headers (RFC 9112 mandates rejecting them),
        # and trusting "the first one" becomes a smuggling seam if a proxy
        # that picks the other one ever fronts the daemon. Browsers can't
        # emit duplicates (forbidden headers), so denying them costs nothing.
        host_headers: list[str] = []
        origin_headers: list[str] = []
        for name, value in scope.get("headers", []):
            if name == b"host":
                host_headers.append(value.decode("latin-1"))
            elif name == b"origin":
                origin_headers.append(value.decode("latin-1"))

        if len(host_headers) > 1 or len(origin_headers) > 1:
            await self._deny(scope, send, 400, "Duplicate Host or Origin header")
            return
        origin = origin_headers[0] if origin_headers else None

        host = _hostname_of(host_headers[0]) if host_headers else None
        if not is_trusted_host(host):
            await self._deny(scope, send, 400, "Untrusted Host header")
            return

        if origin is not None and is_app_page_origin(origin):
            if scope.get("path") not in self.app_page_paths:
                await self._deny(scope, send, 403, "Not open to an app's page")
                return
            await self.app(scope, receive, send)
            return

        # A WebSocket handshake is never "safe": the socket is readable
        # cross-origin, unlike a fetch() response blocked by CORS.
        method = (
            "POST"
            if scope["type"] == "websocket"
            else str(scope.get("method", "GET")).upper()
        )
        if (
            method not in _SAFE_METHODS
            and origin is not None
            and not is_trusted_origin(origin)
        ):
            await self._deny(scope, send, 403, "Cross-origin request rejected")
            return

        await self.app(scope, receive, send)

    async def _deny(
        self, scope: Scope, send: Send, status: int, detail: str
    ) -> None:
        if scope["type"] == "websocket":
            # 1008 = policy violation. Starlette turns this into a rejected
            # handshake (HTTP 403) for clients that never complete the upgrade.
            await send(
                {"type": "websocket.close", "code": 1008, "reason": detail}
            )
            return
        await self._reject(send, status, detail)

    async def _reject(self, send: Send, status: int, detail: str) -> None:
        body = json.dumps({"detail": detail}).encode()
        await send(
            {
                "type": "http.response.start",
                "status": status,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode()),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})
