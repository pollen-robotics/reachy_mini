"""Tests that POST /move/goto passes the requested interpolation through."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from reachy_mini.daemon.app.routers import move
from reachy_mini.utils.interpolation import InterpolationTechnique


@pytest.mark.parametrize(
    ("interpolation", "expected"),
    [(m.value, m) for m in InterpolationTechnique]
    + [(None, InterpolationTechnique.MIN_JERK)],  # omitted: default
)
def test_goto_passes_interpolation(
    router_app, interpolation: str | None, expected: InterpolationTechnique
) -> None:
    """The requested interpolation reaches Backend.goto_target as `method`."""
    backend = MagicMock()
    backend.goto_target = AsyncMock()
    body = {"antennas": [1.0, 1.0], "duration": 2.0}
    if interpolation is not None:
        body["interpolation"] = interpolation

    with router_app(move.router, backend=backend) as client:
        r = client.post("/move/goto", json=body)

    assert r.status_code == 200
    assert backend.goto_target.call_args.kwargs["method"] == expected
