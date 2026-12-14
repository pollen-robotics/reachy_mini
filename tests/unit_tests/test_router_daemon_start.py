"""POST /api/daemon/start must start the daemon with its launch flags (#1617)."""

import asyncio
import logging
from types import SimpleNamespace
from typing import Any, Callable, Coroutine
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from reachy_mini.daemon.app.dependencies import get_daemon
from reachy_mini.daemon.app.routers import daemon as daemon_router


def _args(**overrides: Any) -> SimpleNamespace:
    args = dict(
        sim=False,
        mockup_sim=False,
        serialport="auto",
        scene="empty",
        check_collision=False,
        kinematics_engine="AnalyticalKinematics",
        headless=False,
        no_media=False,
        hardware_config_filepath=None,
    )
    args.update(overrides)
    return SimpleNamespace(**args)


def _start(args: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Call the endpoint, run the job it registers, return the start kwargs."""
    daemon = MagicMock()
    daemon.start = AsyncMock()
    jobs: list[Callable[[logging.Logger], Coroutine[Any, Any, None]]] = []

    def run_command(command: str, coro_func: Any, *a: Any, **k: Any) -> str:
        jobs.append(coro_func)
        return "job"

    monkeypatch.setattr(daemon_router.bg_job_register, "run_command", run_command)

    app = FastAPI()
    app.include_router(daemon_router.router, prefix="/api")
    app.state.args = args
    app.dependency_overrides[get_daemon] = lambda: daemon

    response = TestClient(app).post("/api/daemon/start?wake_up=false")
    assert response.status_code == 200
    assert len(jobs) == 1
    asyncio.run(jobs[0](logging.getLogger("test")))

    daemon.start.assert_awaited_once()
    kwargs: dict[str, Any] = daemon.start.await_args.kwargs
    return kwargs


@pytest.mark.parametrize("mockup_sim", [True, False])
def test_start_keeps_mockup_sim(
    mockup_sim: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The --mockup-sim launch flag reaches daemon.start()."""
    kwargs = _start(_args(mockup_sim=mockup_sim), monkeypatch)

    assert kwargs["mockup_sim"] is mockup_sim


def test_start_passes_launch_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    """The other launch flags and the wake_up query reach daemon.start()."""
    args = _args(sim=True, serialport="/dev/ttyX", scene="minimal", no_media=True)
    kwargs = _start(args, monkeypatch)

    assert kwargs["sim"] is True
    assert kwargs["serialport"] == "/dev/ttyX"
    assert kwargs["scene"] == "minimal"
    assert kwargs["use_audio"] is False
    assert kwargs["wake_up_on_start"] is False
