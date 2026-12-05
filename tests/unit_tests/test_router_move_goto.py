"""Tests that POST /move/goto passes the requested interpolation through (#1605)."""

from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from reachy_mini.daemon.app.dependencies import get_backend
from reachy_mini.daemon.app.routers import move
from reachy_mini.utils.interpolation import InterpolationTechnique


def _client(backend: MagicMock) -> TestClient:
    app = FastAPI()
    app.include_router(move.router)
    app.dependency_overrides[get_backend] = lambda: backend
    return TestClient(app)


@pytest.mark.parametrize("method", list(InterpolationTechnique))
def test_goto_passes_the_requested_interpolation(
    method: InterpolationTechnique,
) -> None:
    """Each interpolation technique reaches Backend.goto_target as `method`."""
    backend = MagicMock()
    backend.goto_target = AsyncMock()

    with _client(backend) as client:
        r = client.post(
            "/move/goto",
            json={
                "antennas": [1.0, 1.0],
                "duration": 2.0,
                "interpolation": method.value,
            },
        )

    assert r.status_code == 200
    assert backend.goto_target.call_args.kwargs["method"] == method


def test_goto_defaults_to_min_jerk() -> None:
    """Without `interpolation`, the goto still uses min-jerk."""
    backend = MagicMock()
    backend.goto_target = AsyncMock()

    with _client(backend) as client:
        r = client.post("/move/goto", json={"antennas": [1.0, 1.0], "duration": 2.0})

    assert r.status_code == 200
    assert (
        backend.goto_target.call_args.kwargs["method"]
        == InterpolationTechnique.MIN_JERK
    )
