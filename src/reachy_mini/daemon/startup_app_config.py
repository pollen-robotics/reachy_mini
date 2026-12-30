"""Persisted daemon config for the startup app.

The startup app and its triggers (what launches it: the daemon starting, an
antenna touch) are stored in a small JSON file in the user's config dir, so the
choice survives reboots and app updates, stays per-user (not shared across OS
accounts on one machine), and can be set over the REST API instead of only via
a CLI flag.
"""

import json
import logging
import threading
from collections.abc import Iterable
from pathlib import Path
from typing import Literal, get_args

import platformdirs

logger = logging.getLogger(__name__)

_KEY = "startup_app"
_TRIGGERS_KEY = "startup_app_triggers"
# What starts the startup app: "boot" right after the daemon starts, robot
# asleep or not; "antenna" a touch on an idle robot's antenna, which wakes it;
# "wake_word" is kept for the wake word, and does nothing until it lands.
StartupTrigger = Literal["boot", "antenna", "wake_word"]
STARTUP_TRIGGERS: tuple[StartupTrigger, ...] = get_args(StartupTrigger)
# Triggers never chosen: a client that sends none (the desktop app's "launch on
# startup", any startup app set before triggers existed) means at startup.
_DEFAULT_TRIGGERS: tuple[StartupTrigger, ...] = ("boot", "antenna")
# The conversation app by default: an antenna touch only, never at boot.
_CONVERSATION_DEFAULT_TRIGGERS: tuple[StartupTrigger, ...] = ("antenna",)
_EQ_KEY = "speaker_eq_gains"
_TURN_KEY = "turn_enabled"
_FIRST_WAKE_UP_KEY = "first_wake_up_completed"
_TELEMETRY_KEY = "telemetry_enabled"
_NFC_KEY = "nfc_enabled"
_WEBRTC_LATENCY_KEY = "webrtc_latency_ms"
_LAST_BOOTED_VERSION_KEY = "last_booted_version"
_WEBRTC_LATENCY_MAX_MS = 10_000
# Serialises _update(), called from the event loop and from worker threads.
_update_lock = threading.Lock()
# Stored as null: a value turned off, unlike a key never set.
_OFF = object()
# equalizer-10bands accepts per-band gains in [-24, +12] dB.
_EQ_GAIN_MIN, _EQ_GAIN_MAX = -24.0, 12.0


def _is_valid_gain(value: object) -> bool:
    """Return True for a real number within the equalizer dB range.

    The range comparison also rejects NaN and infinities (they compare False)
    and oversized ints (exact int/float compare, so no OverflowError) without
    converting the value.
    """
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and _EQ_GAIN_MIN <= value <= _EQ_GAIN_MAX
    )


def _config_path() -> Path:
    """Path to the daemon config file in the user's config dir."""
    return Path(platformdirs.user_config_dir("reachy_mini")) / "daemon_config.json"


def _read() -> dict:  # type: ignore[type-arg]
    """Load the config dict, or {} if missing/unreadable (best-effort)."""
    path = _config_path()
    try:
        with path.open() as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except FileNotFoundError:
        return {}
    except (OSError, json.JSONDecodeError) as e:
        logger.warning(f"Ignoring unreadable daemon config {path}: {e}")
        return {}


def get_startup_app() -> str | None:
    """Return the persisted startup app name, or None if unset."""
    value = _read().get(_KEY)
    return value if isinstance(value, str) else None


def get_speaker_eq_gains() -> list[float] | None:
    """Return the 10 speaker-EQ band gains (dB), or None if unset/invalid.

    Invalid values (wrong length, non-numeric, NaN/inf, or outside the
    equalizer-10bands [-24, +12] dB range) are treated as unset so the caller
    falls back to its built-in default.
    """
    config = _read()
    if _EQ_KEY not in config:
        return None
    value = config[_EQ_KEY]
    if (
        isinstance(value, list)
        and len(value) == 10
        and all(_is_valid_gain(x) for x in value)
    ):
        return [float(x) for x in value]
    # Present but malformed: warn so the user knows their values were ignored.
    logger.warning(
        "Ignoring invalid '%s' in daemon config (need 10 finite dB gains in "
        "[%g, %g]); using the built-in defaults.",
        _EQ_KEY,
        _EQ_GAIN_MIN,
        _EQ_GAIN_MAX,
    )
    return None


def _get_bool(key: str) -> bool | None:
    """Return the boolean at `key`, or None when unset or malformed.

    A present-but-malformed value is warned about (so the user knows their
    hand-edited config was ignored) and treated as unset.
    """
    config = _read()
    if key not in config:
        return None
    value = config[key]
    if isinstance(value, bool):
        return value
    logger.warning(
        "Ignoring invalid '%s' in daemon config (need true or false); "
        "using the built-in default.",
        key,
    )
    return None


def get_turn_enabled() -> bool | None:
    """Return whether the media server should offer TURN relay candidates.

    Returns None if unset or malformed, so the caller keeps its default. A
    relay lets a remote consumer behind a restrictive NAT reach the robot;
    turning it off saves a background thread refreshing credentials on a
    robot that is only ever reached from its own network.
    """
    return _get_bool(_TURN_KEY)


def get_webrtc_latency_ms() -> int | None:
    """Return the WebRTC receive jitter-buffer latency (ms), or None if unset/invalid.

    Read by the SDK's WebRTC client, so it is the config file of the machine
    receiving the stream (laptop, or the robot for on-robot apps).
    """
    config = _read()
    if _WEBRTC_LATENCY_KEY not in config:
        return None
    value = config[_WEBRTC_LATENCY_KEY]
    if (
        isinstance(value, int)
        and not isinstance(value, bool)
        and 0 <= value <= _WEBRTC_LATENCY_MAX_MS
    ):
        return value
    logger.warning(
        "Ignoring invalid '%s' in daemon config (need an integer in [0, %d] ms); "
        "using the built-in default.",
        _WEBRTC_LATENCY_KEY,
        _WEBRTC_LATENCY_MAX_MS,
    )
    return None


def _update(key: str, value: object | None) -> None:
    """Read-modify-write a single config key; `None` clears it, `_OFF` stores null.

    Other keys are preserved. May raise OSError on a write error; callers
    that must never raise (e.g. the daemon command loop) wrap it themselves.
    """
    with _update_lock:
        config = _read()
        if value is None:
            config.pop(key, None)
        else:
            config[key] = None if value is _OFF else value

        path = _config_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        # Write to a sibling then rename: a crash mid-write would otherwise
        # truncate the file, and the next _update() rebuilds it from the empty
        # dict _read() returns for unparseable JSON, dropping every other key.
        tmp = path.with_suffix(".json.tmp")
        with tmp.open("w") as f:
            json.dump(config, f, indent=2)
        tmp.replace(path)


def get_telemetry_enabled() -> bool | None:
    """Return whether anonymous telemetry is allowed, or None if unset.

    Privacy-safe: an unparseable file or a non-boolean value counts as False,
    so a typo made while opting out never turns telemetry on, and None (which
    lets the caller write the default) only means the key is really absent.
    """
    try:
        config = json.loads(_config_path().read_text())
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        return False
    if not isinstance(config, dict):
        return False
    if _TELEMETRY_KEY not in config:
        return None
    value = config[_TELEMETRY_KEY]
    return value if isinstance(value, bool) else False


def set_telemetry_enabled(enabled: bool) -> None:
    """Persist the telemetry choice. May raise OSError."""
    _update(_TELEMETRY_KEY, bool(enabled))


def set_startup_app(name: str | None) -> None:
    """Persist the startup app name; a falsy name turns it off.

    Off is stored (as ``null``), so :func:`default_startup_app` keeps it off.
    Turning it off also clears its triggers.
    """
    if name:
        _update(_KEY, name)
        return
    _update(_KEY, _OFF)
    _update(_TRIGGERS_KEY, None)


def forget_startup_app() -> None:
    """Forget the startup app and its triggers, as if none was ever chosen.

    For when its app is removed: a later install of the conversation app makes
    it the default again. May raise OSError.
    """
    _update(_KEY, None)
    forget_startup_app_triggers()


def forget_startup_app_triggers() -> None:
    """Go back to the default triggers. May raise OSError."""
    _update(_TRIGGERS_KEY, None)


def default_startup_app(name: str) -> bool:
    """Make ``name`` the startup app unless one was ever chosen, off included.

    On an antenna touch only. Returns whether it did. May raise OSError.
    """
    if _KEY in _read():
        return False
    _update(_KEY, name)
    _update(_TRIGGERS_KEY, list(_CONVERSATION_DEFAULT_TRIGGERS))
    return True


def get_startup_app_triggers() -> list[StartupTrigger]:
    """Return what starts the startup app, boot and antenna if unset or malformed."""
    config = _read()
    if _TRIGGERS_KEY not in config:
        return list(_DEFAULT_TRIGGERS)
    value = config[_TRIGGERS_KEY]
    if isinstance(value, list) and all(t in STARTUP_TRIGGERS for t in value):
        return [t for t in STARTUP_TRIGGERS if t in value]
    logger.warning(
        "Ignoring invalid '%s' in daemon config (need a list of %s); "
        "using the default.",
        _TRIGGERS_KEY,
        ", ".join(STARTUP_TRIGGERS),
    )
    return list(_DEFAULT_TRIGGERS)


def set_startup_app_triggers(triggers: Iterable[StartupTrigger]) -> None:
    """Persist what starts the startup app. May raise OSError."""
    chosen = set(triggers)
    _update(_TRIGGERS_KEY, [t for t in STARTUP_TRIGGERS if t in chosen])


def get_last_booted_version() -> str | None:
    """Return the daemon version that last finished its boot steps, or None."""
    value = _read().get(_LAST_BOOTED_VERSION_KEY)
    return value if isinstance(value, str) else None


def set_last_booted_version(version: str) -> None:
    """Persist the daemon version that just booted. May raise OSError."""
    _update(_LAST_BOOTED_VERSION_KEY, version)


def get_nfc_enabled() -> bool:
    """Return whether the NFC reader is switched on (default: True)."""
    return _get_bool(_NFC_KEY) is not False


def set_nfc_enabled(enabled: bool) -> bool:
    """Persist the NFC reader switch. Returns False on a write error."""
    try:
        _update(_NFC_KEY, bool(enabled))
        return True
    except OSError as e:
        logger.warning(f"Could not persist the NFC reader switch: {e}")
        return False


def get_first_wake_up_completed() -> bool:
    """Return True if the first wake-up setup wizard has been completed.

    Robot-wide, persistent flag (not per-session): the mobile / desktop apps
    run a one-time, post-connection hardware diagnostic wizard, and gate it on
    this so it only ever shows once, whichever client connects. Defaults to
    False (wizard pending) when unset or malformed, so a config problem can
    never trap the daemon command loop.
    """
    return _get_bool(_FIRST_WAKE_UP_KEY) is True


def set_first_wake_up_completed(is_completed: bool) -> bool:
    """Persist the first wake-up completion flag. Returns True on success.

    Fail-safe: a write error is logged and reported as False instead of
    raising, so a storage problem can't break the daemon command loop.
    """
    try:
        _update(_FIRST_WAKE_UP_KEY, bool(is_completed))
        return True
    except OSError as e:
        logger.warning(f"Could not persist first-wake-up flag: {e}")
        return False
