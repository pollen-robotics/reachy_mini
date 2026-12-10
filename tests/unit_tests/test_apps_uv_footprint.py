"""Keep app installs and "reset apps" from filling the robot's small eMMC."""

import logging
from pathlib import Path

import pytest

from reachy_mini.apps import AppInfo, SourceKind
from reachy_mini.apps.sources import local_common_venv
from reachy_mini.daemon.app.routers import cache


async def _install(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    wireless_version: bool,
    desktop_app_daemon: bool,
) -> list[list[str]]:
    venv = tmp_path / "apps_venv"
    venv.mkdir()
    commands: list[list[str]] = []

    async def fake_running_command(command: list[str], logger: logging.Logger) -> int:
        commands.append(command)
        return 0

    monkeypatch.setattr(local_common_venv, "running_command", fake_running_command)
    monkeypatch.setattr(local_common_venv, "_check_uv_available", lambda: True)
    monkeypatch.setattr(
        local_common_venv, "_get_app_venv_path", lambda *args, **kwargs: venv
    )
    monkeypatch.setattr(
        local_common_venv, "_get_app_python", lambda *args, **kwargs: venv / "python"
    )
    monkeypatch.setattr(local_common_venv, "_save_app_metadata", lambda *args: None)
    app = AppInfo(name="demo", source_kind=SourceKind.LOCAL, extra={"path": "/x/demo"})
    ret = await local_common_venv.install_package(
        app,
        logging.getLogger("test"),
        wireless_version=wireless_version,
        desktop_app_daemon=desktop_app_daemon,
    )
    assert ret == 0
    return commands


@pytest.mark.asyncio
async def test_wireless_app_install_asks_uv_for_cpu_torch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    commands = await _install(
        monkeypatch, tmp_path, wireless_version=True, desktop_app_daemon=False
    )

    install = commands[-1]
    assert install[-1] == "/x/demo"
    assert install[install.index("--torch-backend") + 1] == "cpu"


@pytest.mark.asyncio
async def test_desktop_app_install_keeps_uv_default_torch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    commands = await _install(
        monkeypatch, tmp_path, wireless_version=False, desktop_app_daemon=True
    )

    assert "--torch-backend" not in commands[-1]


def test_reset_apps_also_clears_the_uv_cache(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cached = tmp_path / "uv"
    (cached / "archive-v0").mkdir(parents=True)
    (cached / "archive-v0" / "wheel").write_text("x")
    missing = tmp_path / "missing"
    monkeypatch.setattr(cache, "UV_CACHE_DIRS", (cached, missing))

    result = cache.reset_apps()

    assert result["status"] == "success"
    assert not cached.exists()


def test_reset_apps_survives_a_uv_cache_it_cannot_remove(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cached = tmp_path / "uv"
    cached.mkdir()
    monkeypatch.setattr(cache, "UV_CACHE_DIRS", (cached,))

    def refuse(path: Path) -> None:
        raise PermissionError("denied")

    monkeypatch.setattr(cache.shutil, "rmtree", refuse)

    cache._clear_uv_cache()

    assert cached.exists()
