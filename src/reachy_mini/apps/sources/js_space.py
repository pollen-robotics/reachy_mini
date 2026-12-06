"""JS apps on Hugging Face Spaces: fetch the robot module a Space serves.

A JS app is a web page on a Space (tagged ``reachy_mini_js_app``). The part
that runs on the robot is declared by the ``reachy_mini.json`` the page
serves next to it, and its ``robot.entry`` names the bundled module. Both are
read from the Space's *served site*, not its git repo: a Vite-built Space
only has the built files there.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any
from urllib.parse import urljoin

import aiohttp

from reachy_mini.utils.proxy import proxy_for

from ..js_manifest import MANIFEST_FILE, RobotManifest, parse_manifest
from ..js_runtime import MAX_BUNDLE_BYTES

JS_APP_TAG = "reachy_mini_js_app"
# hf_space.HF_SPACES_FILTER (which imports this module).
_PYTHON_APP_TAG = "reachy_mini_python_app"
MAX_MANIFEST_BYTES = 64 * 1024
REQUEST_TIMEOUT = aiohttp.ClientTimeout(total=60)


class NoRobotModule(Exception):
    """The Space serves no ``reachy_mini.json``: nothing runs on the robot."""


@dataclass(frozen=True)
class RobotModule:
    """A robot module as a Space serves it."""

    manifest: RobotManifest
    code: str
    sha256: str


def is_js_space(extra: dict[str, Any]) -> bool:
    """Whether Space metadata (``AppInfo.extra``) is tagged as a JS app.

    A Space tagged as both stays a Python app, as it was before JS installs.
    """
    card = extra.get("cardData")
    tags: list[Any] = []
    for source in (
        extra.get("tags"),
        card.get("tags") if isinstance(card, dict) else None,
    ):
        if isinstance(source, list):
            tags.extend(source)
    return JS_APP_TAG in tags and _PYTHON_APP_TAG not in tags


def site_url(space_id: str, sdk: str | None) -> str:
    """Return the root URL a Space serves its app at.

    ``owner/My_App`` -> ``https://owner-my-app.static.hf.space/`` for a static
    Space, ``https://owner-my-app.hf.space/`` for the others.
    """
    slug = re.sub(r"[^a-z0-9-]", "-", space_id.lower())
    domain = "static.hf.space" if sdk == "static" else "hf.space"
    return f"https://{slug}.{domain}/"


async def fetch_robot_module(space_id: str, sdk: str | None) -> RobotModule:
    """Fetch and validate the manifest and robot module a Space serves.

    Raises ``NoRobotModule`` when the Space has no manifest, ``ValueError``
    when what it serves is invalid, ``RuntimeError`` when it can't be fetched.
    """
    base = site_url(space_id, sdk)
    async with aiohttp.ClientSession(timeout=REQUEST_TIMEOUT) as session:
        raw = await _get(session, urljoin(base, MANIFEST_FILE), MAX_MANIFEST_BYTES)
        if raw is None:
            raise NoRobotModule(f"{space_id} serves no {MANIFEST_FILE}")
        try:
            manifest = parse_manifest(json.loads(raw))
        except json.JSONDecodeError as e:
            raise ValueError(f"{MANIFEST_FILE} is not valid JSON: {e}") from None
        code = await _get(session, urljoin(base, manifest.entry), MAX_BUNDLE_BYTES)
        if code is None:
            raise ValueError(
                f"{MANIFEST_FILE} names {manifest.entry!r}, which {space_id} does not serve"
            )
    try:
        text = code.decode("utf-8")
    except UnicodeDecodeError:
        raise ValueError(f"{manifest.entry} is not UTF-8 text") from None
    return RobotModule(manifest, text, hashlib.sha256(code).hexdigest())


async def _get(session: aiohttp.ClientSession, url: str, limit: int) -> bytes | None:
    """GET ``url``; ``None`` if not served, at most ``limit`` bytes, else raise."""
    try:
        async with session.get(
            url,
            proxy=proxy_for(url),
            # A Space's site sits behind a CDN: ask for what it serves now.
            headers={"Cache-Control": "no-cache"},
        ) as response:
            # A single-page app answers every unknown path with its page.
            if response.status == 404 or response.content_type == "text/html":
                return None
            if response.status != 200:
                raise RuntimeError(f"{url} answered HTTP {response.status}")
            data = bytearray()
            async for chunk in response.content.iter_chunked(64 * 1024):
                data += chunk
                if len(data) > limit:
                    raise ValueError(f"{url} is larger than {limit} bytes")
    except (aiohttp.ClientError, asyncio.TimeoutError) as e:
        raise RuntimeError(f"could not fetch {url}: {e or type(e).__name__}") from e
    return bytes(data)
