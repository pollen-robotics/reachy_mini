"""Camera REST route: specs report the calibration frame and stream crop."""

from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient

from reachy_mini.daemon.app.dependencies import get_daemon
from reachy_mini.daemon.app.routers import camera


def _specs(name: str) -> dict:
    """GET /camera/specs on a daemon that detected camera ``name``."""
    daemon = SimpleNamespace(status=lambda: SimpleNamespace(camera_specs_name=name))
    app = FastAPI()
    app.include_router(camera.router)
    app.dependency_overrides[get_daemon] = lambda: daemon
    return TestClient(app).get("/camera/specs").json()


def test_wireless_specs_report_sensor_crop() -> None:
    """Wireless K is in sensor pixels; the 720p stream is its 3072x1728 center."""
    body = _specs("wireless")
    assert body["calibration_size"] == [4608, 2592]
    assert body["crop"] == [768, 432, 3072, 1728]


def test_lite_specs_report_default_crop() -> None:
    """Lite 1080p shows the 3840x2160 center of the 3840x2592 calibration."""
    body = _specs("lite")
    assert body["calibration_size"] == [3840, 2592]
    assert body["crop"] == [0, 216, 3840, 2160]
