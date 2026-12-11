"""An app update reinstalls the app alone, not the apps venv's dependencies."""

import logging
from pathlib import Path
from typing import Any

import pytest

from reachy_mini.apps import AppInfo, SourceKind
from reachy_mini.apps.sources import local_common_venv as venv


@pytest.mark.asyncio
async def test_update_reinstalls_only_the_app(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--force-reinstall would swap a pre-release reachy-mini for the latest stable."""
    commands: list[list[str]] = []

    async def run(cmd: list[str], logger: Any) -> int:
        commands.append(cmd)
        return 0

    monkeypatch.setattr(venv, "running_command", run)
    monkeypatch.setattr(venv, "_check_uv_available", lambda: True)
    monkeypatch.setattr(venv, "_should_use_separate_venvs", lambda *a: True)
    monkeypatch.setattr(venv, "_get_app_venv_path", lambda *a: tmp_path)
    monkeypatch.setattr(venv, "_get_app_python", lambda *a: tmp_path / "python")
    monkeypatch.setattr(venv, "_save_app_metadata", lambda *a: None)
    app = AppInfo(
        name="my_app", source_kind=SourceKind.LOCAL, extra={"path": "/apps/my_app"}
    )

    ret = await venv.install_package(
        app, logging.getLogger(__name__), wireless_version=True, force_reinstall=True
    )

    assert ret == 0
    (cmd,) = commands
    assert "--force-reinstall" not in cmd
    assert cmd[-3:] == ["--reinstall-package", "my_app", "/apps/my_app"]
