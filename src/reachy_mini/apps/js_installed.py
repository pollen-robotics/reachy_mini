"""JS apps installed on the robot: their robot module and page, pinned by hash.

Installing a JS app keeps what its Space served at install time (manifest,
robot bundle, built page), so it starts with no client, no network, and
exactly the grants the user installed, and its page opens from the robot with
no internet. It changes only through an update.

Layout, under the user data dir (not the cache dir, which may be cleared)::

    js_apps/apps/<name>.json      one record per app
    js_apps/bundles/<sha256>.js   the robot bundles the records name
    js_apps/sites/<site_id>/      the built pages the records name
    js_apps/staging/              pages being downloaded
    js_apps/ports.json            the last page port handed out
    js_apps/data/<storage_key>/   what the app keeps (its localStorage), kept
                                  across updates, deleted with the app
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import tempfile
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

from platformdirs import user_data_dir

from . import AppInfo, SourceKind
from .js_manifest import RobotManifest, SiteManifest, parse_manifest, parse_site
from .js_runtime import validate_sha256

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")
# Installed pages are served from here up, one port per app, kept across
# updates (a bookmark keeps working) and never handed out again: a browser
# keeps an origin's storage, so a new app on an old port would read the
# removed app's (its keys, say).
FIRST_SITE_PORT = 8100


@dataclass(frozen=True)
class InstalledJsApp:
    """One installed JS app."""

    name: str
    space_id: str
    # Commit of the Space at install time: what update checks compare.
    space_sha: Optional[str]
    # The robot bundle's hash; None for an app with no code on the robot.
    sha256: Optional[str]
    # The normalized manifest: its robot and/or site sections.
    manifest: dict[str, Any]
    title: Optional[str] = None
    emoji: Optional[str] = None
    description: str = ""
    private: bool = False
    # The installed page (SiteManifest.site_id) and the port it is served on.
    site: Optional[str] = None
    port: Optional[int] = None

    @property
    def has_robot(self) -> bool:
        """Whether the app runs code on the robot (else it is a page only)."""
        return "robot" in self.manifest

    def robot_manifest(self) -> RobotManifest:
        """Return the robot section the app was installed with."""
        return parse_manifest(self.manifest)

    def site_manifest(self) -> Optional[SiteManifest]:
        """Return the files of the installed page, if it has one."""
        return parse_site(self.manifest)

    @property
    def storage_key(self) -> str:
        """Name of the app's own storage: its Space, not its (reusable) name.

        ``Owner/Repo`` -> ``owner--repo``: Hub ids are case-insensitive and
        never contain ``--``, so two Spaces never share a key.
        """
        return self.space_id.lower().replace("/", "--")

    def to_app_info(self, page_host: Optional[str] = None) -> AppInfo:
        """Describe the app the way installed Python apps are described.

        ``page_host`` is where installed pages are served (None: they aren't).
        """
        return AppInfo(
            name=self.name,
            source_kind=SourceKind.INSTALLED,
            description=self.description,
            url=f"https://huggingface.co/spaces/{self.space_id}",
            extra={
                "id": self.space_id,
                "private": self.private,
                "installed_sha": self.space_sha,
                "cardData": {
                    "title": self.title,
                    "emoji": self.emoji,
                    "short_description": self.description,
                },
                "js": {"sha256": self.sha256, "manifest": self.manifest},
                # Where its page is served, as for a Python app's web UI.
                "custom_app_url": self.page_url(page_host),
            },
        )

    def page_url(self, host: Optional[str]) -> Optional[str]:
        """Return the URL of the installed page served on ``host``, if any."""
        if host is None or self.site is None or self.port is None:
            return None
        return f"http://{host}:{self.port}/"


def default_root() -> Path:
    """Return where installed JS apps are kept."""
    return Path(user_data_dir("reachy_mini")) / "js_apps"


def page_ports(root: Optional[Path] = None) -> range:
    """Return every port ever handed out to an app's page under ``root``.

    A page still open in a browser after its app was removed counts too: its
    port is never handed out again.
    """
    path = (root or default_root()) / "ports.json"
    try:
        last = int(json.loads(path.read_text())["last"])
    except (OSError, ValueError, KeyError, TypeError):
        last = FIRST_SITE_PORT - 1
    return range(FIRST_SITE_PORT, last + 1)


class InstalledJsApps:
    """The installed JS apps of this robot."""

    def __init__(self, root: Optional[Path] = None) -> None:
        """Use ``root`` (default: the user data dir)."""
        self.root = root or default_root()
        # Installs, updates and removals run on several threads: the files
        # they share (and the ports) change under this lock.
        self._lock = threading.Lock()

    def bundle_path(self, sha256: str) -> Path:
        """Return where an installed bundle is (or would be) kept."""
        return self.root / "bundles" / f"{validate_sha256(sha256)}.js"

    def site_dir(self, site_id: str) -> Path:
        """Return where an installed page is (or would be) kept."""
        return self.root / "sites" / validate_sha256(site_id)

    def stage_site(self) -> Path:
        """Return a fresh directory to download a page into, before :meth:`save`."""
        (self.root / "staging").mkdir(parents=True, exist_ok=True)
        return Path(tempfile.mkdtemp(dir=self.root / "staging"))

    def discard_staged(self) -> None:
        """Delete what interrupted downloads left (when none is running)."""
        shutil.rmtree(self.root / "staging", ignore_errors=True)

    def reserve_port(self, name: str) -> int:
        """Return the port for ``name``'s page: its own if installed, else a new one."""
        with self._lock:
            apps = self.list_apps()
            recorded = page_ports(self.root).stop - 1
            # ports.json covers every port handed out, the installed apps' too
            # (the daemon's guard reads it): an install from before it existed
            # is counted at its next install or update.
            last = max([recorded, *(a.port for a in apps if a.port is not None)])
            port = next((a.port for a in apps if a.name == name and a.port), None)
            if port is None:
                port = last = last + 1
            if last != recorded:
                _write_atomic(
                    self.root / "ports.json", json.dumps({"last": last}).encode()
                )
            return port

    def data_dir(self, app: InstalledJsApp) -> Path:
        """Return (and create) the directory that holds ``app``'s own data."""
        path = self.root / "data" / app.storage_key
        path.mkdir(parents=True, exist_ok=True)
        return path

    def get(self, name: str) -> Optional[InstalledJsApp]:
        """Return the installed app called ``name``, if any."""
        if not _NAME_RE.match(name):
            return None
        return self._read(self._record_path(name))

    def list_apps(self) -> list[InstalledJsApp]:
        """Return every installed app, by name."""
        apps = (self._read(p) for p in sorted((self.root / "apps").glob("*.json")))
        return [a for a in apps if a is not None]

    def save(
        self,
        app: InstalledJsApp,
        code: Optional[str],
        staged_site: Optional[Path] = None,
    ) -> None:
        """Install (or replace) ``app``.

        ``code`` is its robot bundle (None for a page-only app), and
        ``staged_site`` the directory its page was downloaded into (from
        :meth:`stage_site`; moved into the store).
        """
        if not _NAME_RE.match(app.name):
            raise ValueError(f"invalid app name {app.name!r}")
        _validate(app)
        with self._lock:
            self._save(app, code, staged_site)

    def _save(
        self, app: InstalledJsApp, code: Optional[str], staged_site: Optional[Path]
    ) -> None:
        if app.sha256 is not None:
            if code is None:
                raise ValueError("an app with robot code needs its bundle")
            bundle = self.bundle_path(app.sha256)
            if not bundle.is_file():
                _write_atomic(bundle, code.encode("utf-8"))
        if app.site is not None:
            site = self.site_dir(app.site)
            if not site.is_dir():
                if staged_site is None:
                    raise ValueError("an app with a page needs its files")
                site.parent.mkdir(parents=True, exist_ok=True)
                os.replace(staged_site, site)
        if staged_site is not None:
            shutil.rmtree(staged_site, ignore_errors=True)
        # What the record names is in place before the record.
        _write_atomic(
            self._record_path(app.name), json.dumps(asdict(app), indent=2).encode()
        )
        self._prune()

    def remove(self, name: str) -> bool:
        """Uninstall ``name`` and delete its data; return whether it was installed."""
        with self._lock:
            app = self.get(name)
            if app is None:
                return False
            self._record_path(name).unlink()
            shutil.rmtree(self.root / "data" / app.storage_key, ignore_errors=True)
            self._prune()
            return True

    def _record_path(self, name: str) -> Path:
        return self.root / "apps" / f"{name}.json"

    def _read(self, path: Path) -> Optional[InstalledJsApp]:
        try:
            app = InstalledJsApp(**json.loads(path.read_text()))
            _validate(app)
            # A record whose files went missing can't run: not installed.
            if app.sha256 is not None and not self.bundle_path(app.sha256).is_file():
                return None
            if app.site is not None and not self.site_dir(app.site).is_dir():
                return None
            return app
        except (OSError, ValueError, TypeError):
            return None

    def _prune(self) -> None:
        apps = self.list_apps()
        bundles = {a.sha256 for a in apps}
        for bundle in (self.root / "bundles").glob("*.js"):
            if bundle.stem not in bundles:
                with contextlib.suppress(OSError):
                    bundle.unlink()
        sites = {a.site for a in apps}
        for site in (self.root / "sites").glob("*"):
            if site.name not in sites:
                shutil.rmtree(site, ignore_errors=True)


def _validate(app: InstalledJsApp) -> None:
    """Check a record names what its manifest declares; raise ``ValueError``."""
    site = app.site_manifest()
    if app.has_robot:
        app.robot_manifest()
        if app.sha256 is None:
            raise ValueError("an app with robot code needs its bundle hash")
    elif app.sha256 is not None:
        raise ValueError("a bundle hash without robot code")
    if (site.site_id if site else None) != app.site:
        raise ValueError("the record's site does not match its manifest")
    if site is not None and app.port is None:
        raise ValueError("an app with a page needs its port")
    if not app.has_robot and site is None:
        raise ValueError("an app needs robot code or a page")


def _write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)
