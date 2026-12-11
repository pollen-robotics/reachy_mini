"""Loading a recorded-move library must not block the daemon's event loop."""

import asyncio
import threading
from typing import Any

import pytest

from reachy_mini.daemon.app.routers import move as move_router


@pytest.mark.asyncio
async def test_slow_library_load_keeps_event_loop_free(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cold-cache download stalls only its own request, not the loop."""
    release = threading.Event()

    class SlowRecordedMoves:
        def __init__(self, name: str, token: Any = None) -> None:
            assert release.wait(timeout=5), "loop was blocked"

        def list_moves(self) -> list[str]:
            return ["hello"]

    monkeypatch.setattr(move_router, "RecordedMoves", SlowRecordedMoves)
    monkeypatch.setattr(move_router, "dataset_token", lambda name: False)

    request = asyncio.create_task(move_router.list_recorded_move_dataset("a/b"))
    await asyncio.sleep(0.05)
    # Only reached if the loop kept running while the library loads.
    assert not request.done()
    release.set()

    assert await asyncio.wait_for(request, timeout=5) == ["hello"]
