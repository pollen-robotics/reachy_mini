"""Metadata about apps."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict

# Set by the daemon for the apps it starts: the port its FastAPI server listens on.
DAEMON_PORT_ENV = "REACHY_MINI_DAEMON_PORT"


class SourceKind(str, Enum):
    """Kinds of app source."""

    HF_SPACE = "hf_space"
    DASHBOARD_SELECTION = "dashboard_selection"
    LOCAL = "local"
    INSTALLED = "installed"


@dataclass
class AppInfo:
    """Metadata about an app."""

    name: str
    source_kind: SourceKind
    description: str = ""
    url: str | None = None
    extra: Dict[str, Any] = field(default_factory=dict)
