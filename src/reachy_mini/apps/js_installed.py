"""JS apps installed on the robot: their robot module, pinned by content hash.

Installing a JS app keeps what its Space served at install time (manifest and
bundle), so it starts with no client, no network, and exactly the grants the
user installed. It changes only through an update.

Layout, under the user data dir (not the cache dir, which may be cleared)::

    js_apps/apps/<name>.json      one record per app
    js_apps/bundles/<sha256>.js   the bundles the records name
    js_apps/data/<storage_key>/   what the app keeps (its localStorage), kept
                                  across updates, deleted with the app
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

from platformdirs import user_data_dir

from . import AppInfo, SourceKind
from .js_manifest import RobotManifest, parse_manifest
from .js_runtime import validate_sha256

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")


@dataclass(frozen=True)
class InstalledJsApp:
    """One installed JS app."""

    name: str
    space_id: str
    # Commit of the Space at install time: what update checks compare.
    space_sha: Optional[str]
    sha256: str
    # The normalized manifest (RobotManifest.to_dict()).
    manifest: dict[str, Any]
    title: Optional[str] = None
    emoji: Optional[str] = None
    description: str = ""
    private: bool = False

    def robot_manifest(self) -> RobotManifest:
        """Return the manifest the app was installed with."""
        return parse_manifest(self.manifest)

    @property
    def storage_key(self) -> str:
        """Name of the app's own storage: its Space, not its (reusable) name.

        ``Owner/Repo`` -> ``owner--repo``: Hub ids are case-insensitive and
        never contain ``--``, so two Spaces never share a key.
        """
        return self.space_id.lower().replace("/", "--")

    def to_app_info(self) -> AppInfo:
        """Describe the app the way installed Python apps are described."""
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
            },
        )


class InstalledJsApps:
    """The installed JS apps of this robot."""

    def __init__(self, root: Optional[Path] = None) -> None:
        """Use ``root`` (default: the user data dir)."""
        self.root = root or Path(user_data_dir("reachy_mini")) / "js_apps"

    def bundle_path(self, sha256: str) -> Path:
        """Return where an installed bundle is (or would be) kept."""
        return self.root / "bundles" / f"{validate_sha256(sha256)}.js"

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

    def save(self, app: InstalledJsApp, code: str) -> None:
        """Install (or replace) ``app`` with its bundle ``code``."""
        if not _NAME_RE.match(app.name):
            raise ValueError(f"invalid app name {app.name!r}")
        parse_manifest(app.manifest)
        bundle = self.bundle_path(app.sha256)
        if not bundle.is_file():
            _write_atomic(bundle, code.encode("utf-8"))
        # The bundle is in place before the record that names it.
        _write_atomic(
            self._record_path(app.name), json.dumps(asdict(app), indent=2).encode()
        )
        self._prune_bundles()

    def remove(self, name: str) -> bool:
        """Uninstall ``name`` and delete its data; return whether it was installed."""
        app = self.get(name)
        if app is None:
            return False
        self._record_path(name).unlink()
        shutil.rmtree(self.root / "data" / app.storage_key, ignore_errors=True)
        self._prune_bundles()
        return True

    def _record_path(self, name: str) -> Path:
        return self.root / "apps" / f"{name}.json"

    def _read(self, path: Path) -> Optional[InstalledJsApp]:
        try:
            app = InstalledJsApp(**json.loads(path.read_text()))
            app.robot_manifest()
            # A record whose bundle went missing can't start: not installed.
            return app if self.bundle_path(app.sha256).is_file() else None
        except (OSError, ValueError, TypeError):
            return None

    def _prune_bundles(self) -> None:
        keep = {a.sha256 for a in self.list_apps()}
        for bundle in (self.root / "bundles").glob("*.js"):
            if bundle.stem not in keep:
                with contextlib.suppress(OSError):
                    bundle.unlink()


def _write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)
