"""Tests for stopping REST move tasks."""

import asyncio
from threading import Event
from types import SimpleNamespace
from uuid import uuid4

from reachy_mini.daemon.app.routers import move


def test_stop_unknown_move_returns_not_found(router_app) -> None:
    """A valid UUID without a running move returns a client error."""
    move_uuid = str(uuid4())
    with router_app(move.router) as client:
        response = client.post("/move/stop", json={"uuid": move_uuid})

    assert response.status_code == 404
    assert response.json() == {
        "detail": f"Running move with UUID {move_uuid} not found"
    }


def test_stop_running_move_cancels_it_and_removes_its_uuid(router_app) -> None:
    """A repeated stop sees a missing move after the first stop completes."""
    started = Event()
    cancelled = Event()

    async def goto_target(**kwargs: object) -> None:
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    with router_app(
        move.router, backend=SimpleNamespace(goto_target=goto_target)
    ) as client:
        result = client.post("/move/goto", json={"duration": 1.0})
        assert result.status_code == 200
        body = result.json()
        assert started.wait(2)
        assert body in client.get("/move/running").json()

        response = client.post("/move/stop", json=body)
        assert response.status_code == 200
        assert cancelled.is_set()
        assert body not in client.get("/move/running").json()

        response = client.post("/move/stop", json=body)
        assert response.status_code == 404
