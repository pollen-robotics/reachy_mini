"""The manifest of a JS app (``reachy_mini.json``).

A JS app ships this file next to its page. Its ``robot`` section declares
the code that runs on the robot and everything the daemon must know *before*
running it: which file to run, how long it lives, and what it may reach. The
daemon builds the sandbox from it; nothing the module does at run time can
widen it. Its ``site`` section lists the files of the built page (with their
SHA-256), so that installing the app keeps a copy the robot serves on its
network, with no internet.

Version 1::

    {
      "manifest_version": 1,
      "site": {"files": [{"path": "index.html", "sha256": "...", "size": 1234}]},
      "robot": {
        "entry": "robot.js",
        "lifetime": "session",
        "net": ["api.example.com"],
        "datasets": ["owner/my-moves"],
        "media": ["camera", "microphone"],
        "heap_mb": 128
      }
    }

Only ``manifest_version`` is required, and an app needs ``robot`` or
``site`` (or both) to have anything to install. Every ``robot`` key has a
default. ``site`` is written by the build (the SDK's Vite plugin,
``reachyMiniSite``), not by hand. Unknown keys are ignored (and logged), so a
newer app still runs on an older robot without the features it can't have:
an unknown permission is simply not granted.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass
from enum import Enum
from typing import Any, Optional

from .js_runtime import DEFAULT_HEAP_MB, validate_hosts

MANIFEST_FILE = "reachy_mini.json"
MANIFEST_VERSION = 1

MIN_HEAP_MB = 32
MAX_HEAP_MB = 512

# A file next to the manifest: relative, no parent hops, a JS module.
_ENTRY_RE = re.compile(r"^(?!/)(?!.*(?:^|/)\.\.(?:/|$))[A-Za-z0-9._/-]+\.m?js$")
# A Hub dataset id, ``owner/name``.
_DATASET_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")

_ROBOT_KEYS = {"entry", "lifetime", "net", "datasets", "media", "heap_mb"}
# What of the robot's media a module may use. The speaker needs no grant, as
# for any client that plays a sound.
MEDIA_KINDS = ("camera", "microphone")

# A site file: a relative path, no parent hops, hidden or empty segments.
_SITE_PATH_RE = re.compile(
    r"^(?!/)(?!.*(?:^|/)\.)(?!.*//)(?!.*/$)[A-Za-z0-9._~@+-][A-Za-z0-9._~@+/-]{0,299}$"
)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
MAX_SITE_FILES = 2000
MAX_SITE_BYTES = 64 * 1024 * 1024
SITE_INDEX = "index.html"

logger = logging.getLogger("reachy_mini.apps.js_manifest")


class Lifetime(str, Enum):
    """How long a robot module runs."""

    # Stops shortly after the last client attached to it disconnects.
    SESSION = "session"
    # Runs until stopped, or until another app takes the robot.
    RESIDENT = "resident"


@dataclass(frozen=True)
class RobotManifest:
    """The ``robot`` section of a manifest, validated."""

    entry: str = "robot.js"
    lifetime: Lifetime = Lifetime.SESSION
    net: tuple[str, ...] = ()
    # Recorded-move datasets it may play, besides the robot's default ones.
    datasets: tuple[str, ...] = ()
    # Of MEDIA_KINDS, what it may read.
    media: tuple[str, ...] = ()
    heap_mb: int = DEFAULT_HEAP_MB

    def to_dict(self) -> dict[str, Any]:
        """Return the manifest document this was parsed from (normalized)."""
        return {
            "manifest_version": MANIFEST_VERSION,
            "robot": {
                "entry": self.entry,
                "lifetime": self.lifetime.value,
                "net": list(self.net),
                "datasets": list(self.datasets),
                "media": list(self.media),
                "heap_mb": self.heap_mb,
            },
        }


@dataclass(frozen=True)
class SiteFile:
    """One file of an app's built page."""

    path: str
    sha256: str
    size: int
    # Where the Space serves the file as built, when it alters the file at
    # ``path``: HF injects a script and meta tags into every HTML page.
    source: Optional[str] = None


@dataclass(frozen=True)
class SiteManifest:
    """The ``site`` section of a manifest: every file of the built page."""

    files: tuple[SiteFile, ...]

    @property
    def site_id(self) -> str:
        """Content hash of the whole page: where an install keeps it."""
        doc = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(doc.encode()).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        """Return the ``site`` section (normalized)."""
        files = []
        for f in self.files:
            entry: dict[str, Any] = {"path": f.path, "sha256": f.sha256, "size": f.size}
            if f.source is not None:
                entry["source"] = f.source
            files.append(entry)
        return {"files": files}


def parse_manifest(doc: object) -> RobotManifest:
    """Validate a manifest with code for the robot; raise ``ValueError``."""
    _check_version(doc)
    assert isinstance(doc, dict)
    robot = doc.get("robot")
    if not isinstance(robot, dict):
        raise ValueError("the manifest needs a 'robot' object")
    return _parse_robot(robot)


def parse_site(doc: object) -> SiteManifest | None:
    """Validate a manifest's ``site`` section, if it has one."""
    _check_version(doc)
    assert isinstance(doc, dict)
    site = doc.get("site")
    if site is None:
        return None
    if not isinstance(site, dict) or not isinstance(site.get("files"), list):
        raise ValueError("'site' must be an object with a 'files' list")
    entries = site["files"]
    if len(entries) > MAX_SITE_FILES:
        raise ValueError(f"'site' lists more than {MAX_SITE_FILES} files")
    files: dict[str, SiteFile] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("each 'site' file is an object")
        path, sha, size = entry.get("path"), entry.get("sha256"), entry.get("size")
        if not isinstance(path, str) or not _SITE_PATH_RE.fullmatch(path):
            raise ValueError(f"invalid site path {path!r}")
        if not isinstance(sha, str) or not _SHA256_RE.fullmatch(sha):
            raise ValueError(f"invalid sha256 for {path}")
        if not isinstance(size, int) or isinstance(size, bool) or size < 0:
            raise ValueError(f"invalid size for {path}")
        if path in files:
            raise ValueError(f"{path} is listed twice")
        source = entry.get("source")
        if source is not None and (
            not isinstance(source, str) or not _SITE_PATH_RE.fullmatch(source)
        ):
            raise ValueError(f"invalid source for {path}: {source!r}")
        files[path] = SiteFile(path, sha, size, source)
    if SITE_INDEX not in files:
        raise ValueError(f"'site' has no {SITE_INDEX}")
    if sum(f.size for f in files.values()) > MAX_SITE_BYTES:
        raise ValueError(f"the site is larger than {MAX_SITE_BYTES // 2**20} MB")
    # In path order: the same page, listed in any order, is the same site.
    return SiteManifest(tuple(sorted(files.values(), key=lambda f: f.path)))


def _check_version(doc: object) -> None:
    if not isinstance(doc, dict):
        raise ValueError("the manifest must be a JSON object")
    version = doc.get("manifest_version")
    if not isinstance(version, int) or isinstance(version, bool):
        raise ValueError("'manifest_version' must be an integer")
    if version > MANIFEST_VERSION:
        raise ValueError(
            f"manifest_version {version} needs a newer robot software "
            f"(this one reads up to {MANIFEST_VERSION})"
        )
    if version < 1:
        raise ValueError(f"invalid manifest_version {version}")


def _parse_robot(robot: dict[str, Any]) -> RobotManifest:
    unknown = sorted(set(robot) - _ROBOT_KEYS)
    if unknown:
        logger.warning("Ignoring unknown robot manifest keys: %s", ", ".join(unknown))

    entry = robot.get("entry", "robot.js")
    if not isinstance(entry, str) or not _ENTRY_RE.match(entry):
        raise ValueError(f"'entry' must be a relative .js path, got {entry!r}")

    try:
        lifetime = Lifetime(robot.get("lifetime", Lifetime.SESSION.value))
    except ValueError:
        choices = ", ".join(repr(x.value) for x in Lifetime)
        raise ValueError(f"'lifetime' must be one of {choices}") from None

    net = tuple(validate_hosts(_str_list(robot, "net")))
    datasets = tuple(_str_list(robot, "datasets"))
    for dataset in datasets:
        if not _DATASET_RE.match(dataset):
            raise ValueError(f"invalid dataset {dataset!r} (expected 'owner/name')")
    media = []
    for kind in _str_list(robot, "media"):
        if kind not in MEDIA_KINDS:
            # A newer robot's kind of media: not granted here, like any
            # permission this robot doesn't know.
            logger.warning("Ignoring unknown media %r", kind)
        elif kind not in media:
            media.append(kind)

    heap_mb = robot.get("heap_mb", DEFAULT_HEAP_MB)
    if not isinstance(heap_mb, int) or isinstance(heap_mb, bool):
        raise ValueError("'heap_mb' must be an integer")
    if not MIN_HEAP_MB <= heap_mb <= MAX_HEAP_MB:
        raise ValueError(f"'heap_mb' must be between {MIN_HEAP_MB} and {MAX_HEAP_MB}")

    return RobotManifest(
        entry=entry,
        lifetime=lifetime,
        net=net,
        datasets=datasets,
        media=tuple(media),
        heap_mb=heap_mb,
    )


def _str_list(robot: dict[str, Any], key: str) -> list[str]:
    value = robot.get(key, [])
    if not isinstance(value, list) or not all(isinstance(x, str) for x in value):
        raise ValueError(f"'{key}' must be a list of strings")
    return value
