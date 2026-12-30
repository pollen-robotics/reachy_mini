"""Serve installed JS apps' pages on the robot's network.

Each installed JS app with a built page (its manifest's ``site``) is served
on a port of its own, as a Python app serves its web UI: one app's page never
shares an origin, so its storage and its rights, with another app's page or
with the daemon's API (and a port is never reused, see ``js_installed``).
What is served is what the install downloaded and checked against the
manifest's SHA-256s, so the page opens with no internet, from any browser on
the robot's network. ``apps.list_installed`` gives its address as
``custom_app_lan_url``.

``/__reachy_mini__/lan.json`` tells the page it is served by a robot and
where that robot's daemon is; the SDK then connects to it directly (see
``ReachyMini.connectLan``), with no HF account or central relay.
"""

from __future__ import annotations

import json
import logging
import mimetypes
import socketserver
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional
from urllib.parse import unquote, urlsplit

from .js_installed import InstalledJsApp
from .js_manifest import SITE_INDEX

LAN_CONFIG_PATH = "/__reachy_mini__/lan.json"

# What browsers must get right whatever the platform's mimetypes table says.
_TYPES = {
    ".js": "text/javascript",
    ".mjs": "text/javascript",
    ".css": "text/css",
    ".html": "text/html; charset=utf-8",
    ".json": "application/json",
    ".wasm": "application/wasm",
    ".svg": "image/svg+xml",
    ".webmanifest": "application/manifest+json",
}

logger = logging.getLogger("reachy_mini.apps.js_sites")


class _SiteServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self,
        address: tuple[str, int],
        app_name: str,
        files: dict[str, Path],
        daemon_port: int,
    ) -> None:
        self.app_name = app_name
        self.files = files
        self.daemon_port = daemon_port
        super().__init__(address, _Handler)

    def server_bind(self) -> None:
        """Bind, without HTTPServer's reverse DNS lookup of the address."""
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = (
            str(self.server_address[0]),
            self.server_address[1],
        )


class _Handler(BaseHTTPRequestHandler):
    server: _SiteServer
    server_version = "ReachyMini"
    sys_version = ""

    def do_GET(self) -> None:  # noqa: N802 - http.server's naming
        """Serve a file of the page."""
        self._serve(body=True)

    def do_HEAD(self) -> None:  # noqa: N802
        """Serve a file's headers."""
        self._serve(body=False)

    def _serve(self, body: bool) -> None:
        from reachy_mini.daemon.app.middleware import is_trusted_host

        # Same rule as the daemon's API: a DNS-rebinding page arrives under
        # its own public name, which is neither an IP nor a local name.
        try:
            host = urlsplit("//" + (self.headers.get("Host") or "")).hostname
        except ValueError:
            self.send_error(HTTPStatus.BAD_REQUEST)
            return
        if not is_trusted_host(host):
            self.send_error(HTTPStatus.MISDIRECTED_REQUEST)
            return
        path = unquote(urlsplit(self.path).path)
        if path == LAN_CONFIG_PATH:
            client = f"ws://{_url_host(host or '')}:{self.server.daemon_port}/ws/client"
            data = json.dumps({"app": self.server.app_name, "client": client}).encode()
            self._send(data, "application/json", body)
            return
        rel = path.lstrip("/")
        if rel == "" or rel.endswith("/"):
            rel += SITE_INDEX
        # Only the files the manifest lists, which the install checked.
        file = self.server.files.get(rel)
        if file is None:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        try:
            data = file.read_bytes()
        except OSError:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        suffix = Path(rel).suffix.lower()
        ctype = _TYPES.get(suffix) or mimetypes.guess_type(rel)[0]
        self._send(data, ctype or "application/octet-stream", body)

    def _send(self, data: bytes, ctype: str, body: bool) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        # An update replaces the page under the same URLs.
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if body:
            self.wfile.write(data)

    def log_message(self, format: str, *args: object) -> None:
        """Log requests at debug level, not to stderr."""
        logger.debug("%s: %s", self.server.app_name, format % args)


def _url_host(host: str) -> str:
    return f"[{host}]" if ":" in host else host


class SiteServers:
    """The page servers of the installed JS apps, one per app."""

    def __init__(self, host: Optional[str], daemon_port: int = 8000) -> None:
        """Serve on ``host`` (the daemon's own bind address); None serves nothing."""
        self.host = host
        self.daemon_port = daemon_port
        self._servers: dict[str, _SiteServer] = {}
        self._lock = threading.Lock()

    def serve(self, app: InstalledJsApp, site_dir: Path) -> None:
        """Serve ``app``'s page from ``site_dir`` (replacing what it served)."""
        self.stop(app.name)
        site = app.site_manifest()
        if self.host is None or site is None or app.port is None:
            return
        files = {f.path: site_dir / f.path for f in site.files}
        try:
            server = _SiteServer(
                (self.host, app.port), app.name, files, self.daemon_port
            )
        except OSError as e:
            logger.error(
                "Cannot serve the page of %s on port %d: %s", app.name, app.port, e
            )
            return
        threading.Thread(
            target=server.serve_forever, name=f"site-{app.name}", daemon=True
        ).start()
        with self._lock:
            self._servers[app.name] = server
        logger.info("Serving the page of %s on port %d", app.name, app.port)

    def stop(self, name: str) -> None:
        """Stop serving ``name``'s page (blocks up to half a second)."""
        with self._lock:
            server = self._servers.pop(name, None)
        if server is not None:
            server.shutdown()
            server.server_close()

    def stop_all(self) -> None:
        """Stop every page server."""
        with self._lock:
            names = list(self._servers)
        for name in names:
            self.stop(name)

    def serving(self) -> list[str]:
        """Return the apps whose page is being served."""
        with self._lock:
            return sorted(self._servers)
