"""The manifest of a JS app's robot module (``reachy_mini.json``).

A JS app that runs code on the robot ships this file next to its page. It
declares everything the daemon must know *before* running that code: which
file to run, how long it lives, and what it may reach. The daemon builds the
sandbox from it; nothing the module does at run time can widen it.

Version 1::

    {
      "manifest_version": 1,
      "robot": {
        "entry": "robot.js",
        "lifetime": "session",
        "net": ["api.example.com"],
        "datasets": ["owner/my-moves"],
        "media": ["camera", "microphone"],
        "heap_mb": 128
      }
    }

Only ``manifest_version`` and ``robot`` are required; every ``robot`` key has
a default. Unknown keys are ignored (and logged), so a newer app still runs on
an older robot without the features it can't have: an unknown permission is
simply not granted.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from enum import Enum
from typing import Any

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


def parse_manifest(doc: object) -> RobotManifest:
    """Validate a manifest document; raise ``ValueError`` on any problem."""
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
    robot = doc.get("robot")
    if not isinstance(robot, dict):
        raise ValueError("the manifest needs a 'robot' object")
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
