"""Regression test for #1517: disabling wobbling while a sample is in flight.

The fake buffer calls ``disable_wobbling()`` from inside ``extract_dup``, i.e.
after the callback's ``_head_wobbler`` check and before ``feed()``.
"""

import logging
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

import gi
import numpy as np
import pytest

gi.require_version("Gst", "1.0")
from gi.repository import Gst  # noqa: E402

from reachy_mini.media.audio_gstreamer import GStreamerAudio  # noqa: E402
from reachy_mini.media.media_server import GstMediaServer  # noqa: E402

ZERO = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


def _make_audio() -> Any:
    inst = cast(GStreamerAudio, object.__new__(GStreamerAudio))
    inst.logger = logging.getLogger(__name__)
    inst._head_wobbler = None
    # Stubs for __del__ -> cleanup().
    inst._doa = SimpleNamespace(close=lambda: None)
    inst._loop = SimpleNamespace(quit=lambda: None)
    inst._bus = SimpleNamespace(remove_watch=lambda: None)
    return inst


def _make_server() -> Any:
    inst = cast(GstMediaServer, object.__new__(GstMediaServer))
    inst._logger = logging.getLogger(__name__)
    inst._head_wobbler = None
    # Stubs for __del__ -> close().
    inst._loop = MagicMock()
    inst._bus_sender = MagicMock()
    return inst


@pytest.mark.parametrize("make", [_make_audio, _make_server])
def test_disable_mid_sample_neither_raises_nor_moves_the_head(
    make: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No AttributeError, and no hop fires after the head was zeroed."""
    schedule: list[tuple[Any, tuple]] = []
    monkeypatch.setattr(
        "reachy_mini.motion.head_wobbler.GLib.timeout_add",
        lambda _ms, fn, *args: schedule.append((fn, args)),
    )
    inst = make()
    received: list[tuple[float, ...]] = []
    inst.enable_wobbling(received.append)

    t = np.arange(8_000, dtype=np.float32) / 16_000
    data = (np.sin(2 * np.pi * 220 * t) * 0.5).astype(np.float32).tobytes()

    def extract_dup(offset: int, size: int) -> bytes:
        inst.disable_wobbling()
        return data[offset : offset + size]

    buf = SimpleNamespace(get_size=lambda: len(data), extract_dup=extract_dup)
    sink = SimpleNamespace(pull_sample=lambda: SimpleNamespace(get_buffer=lambda: buf))

    assert inst._on_wobbler_sample(sink) == Gst.FlowReturn.OK
    for fn, args in schedule:
        fn(*args)
    assert received == [ZERO]
