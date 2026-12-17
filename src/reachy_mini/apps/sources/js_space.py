"""JS apps on Hugging Face Spaces: fetch what a Space serves for the robot.

A JS app is a web page on a Space (tagged ``reachy_mini_js_app``). The
``reachy_mini.json`` the page serves next to it declares the part that runs
on the robot (``robot.entry`` names the bundled module) and lists the files
of the built page (``site``). All are read from the Space's *served site*,
not its git repo: a Vite-built Space only has the built files there.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote, urljoin

import aiohttp

from reachy_mini.utils.proxy import proxy_for

from ..js_manifest import MANIFEST_FILE, RobotManifest, SiteFile, SiteManifest
from ..js_runtime import MAX_BUNDLE_BYTES

JS_APP_TAG = "reachy_mini_js_app"
# hf_space.HF_SPACES_FILTER (which imports this module).
_PYTHON_APP_TAG = "reachy_mini_python_app"
MAX_MANIFEST_BYTES = 1024 * 1024
REQUEST_TIMEOUT = aiohttp.ClientTimeout(total=60)
# Page files downloaded at once.
_SITE_CONCURRENCY = 6


class NoManifest(Exception):
    """The Space serves no ``reachy_mini.json``: nothing to install."""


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


async def fetch_manifest(space_id: str, sdk: str | None) -> dict[str, Any]:
    """Fetch the manifest document a Space serves (not validated).

    Raises ``NoManifest`` when the Space has none, ``ValueError`` when it is
    not JSON, ``RuntimeError`` when it can't be fetched.
    """
    url = urljoin(site_url(space_id, sdk), MANIFEST_FILE)
    async with aiohttp.ClientSession(timeout=REQUEST_TIMEOUT) as session:
        raw = await _get(session, url, MAX_MANIFEST_BYTES)
    if raw is None:
        raise NoManifest(f"{space_id} serves no {MANIFEST_FILE}")
    try:
        doc = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"{MANIFEST_FILE} is not valid JSON: {e}") from None
    if not isinstance(doc, dict):
        raise ValueError(f"{MANIFEST_FILE} must be a JSON object")
    return doc


async def fetch_robot_code(
    space_id: str, sdk: str | None, manifest: RobotManifest
) -> RobotModule:
    """Fetch the robot module ``manifest`` names (``ValueError`` if invalid)."""
    url = urljoin(site_url(space_id, sdk), manifest.entry)
    async with aiohttp.ClientSession(timeout=REQUEST_TIMEOUT) as session:
        code = await _get(session, url, MAX_BUNDLE_BYTES)
    if code is None:
        raise ValueError(
            f"{MANIFEST_FILE} names {manifest.entry!r}, which {space_id} does not serve"
        )
    try:
        text = code.decode("utf-8")
    except UnicodeDecodeError:
        raise ValueError(f"{manifest.entry} is not UTF-8 text") from None
    return RobotModule(manifest, text, hashlib.sha256(code).hexdigest())


async def fetch_site(
    space_id: str, sdk: str | None, site: SiteManifest, dest: Path
) -> None:
    """Download the page ``site`` lists into ``dest``, checking every file.

    Each file must have the size and SHA-256 the manifest gives: what the
    robot serves is exactly what the app's build produced. Raises
    ``ValueError`` on a mismatch, ``RuntimeError`` when a file can't be
    fetched.
    """
    base = site_url(space_id, sdk)
    limit = asyncio.Semaphore(_SITE_CONCURRENCY)

    async def fetch(session: aiohttp.ClientSession, f: SiteFile) -> None:
        # HF alters what it serves of some files (HTML): the plugin then
        # names an unaltered copy to fetch instead.
        source = f.source or f.path
        async with limit:
            data = await _get(
                session, urljoin(base, quote(source)), f.size, allow_html=True
            )
        if data is None:
            raise ValueError(
                f"{space_id} does not serve {source}, which its site lists"
            )
        # Off the event loop: up to 64 MB to hash and write on a CM4.
        await asyncio.to_thread(_check_and_write, data, f, source, dest)

    async with aiohttp.ClientSession(timeout=REQUEST_TIMEOUT) as session:
        await asyncio.gather(*(fetch(session, f) for f in site.files))


def _check_and_write(data: bytes, f: SiteFile, source: str, dest: Path) -> None:
    if len(data) != f.size or hashlib.sha256(data).hexdigest() != f.sha256:
        raise ValueError(
            f"{source} is not the file the site lists (rebuild and push the app)"
        )
    target = dest / f.path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)


async def _get(
    session: aiohttp.ClientSession, url: str, limit: int, allow_html: bool = False
) -> bytes | None:
    """GET ``url``; ``None`` if not served, at most ``limit`` bytes, else raise.

    A single-page app answers every unknown path with its page, so an HTML
    answer counts as "not served" unless ``allow_html`` (the caller then
    checks what it got).
    """
    try:
        async with session.get(
            url,
            proxy=proxy_for(url),
            # A Space's site sits behind a CDN: ask for what it serves now.
            headers={"Cache-Control": "no-cache"},
        ) as response:
            if response.status == 404 or (
                response.content_type == "text/html" and not allow_html
            ):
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
