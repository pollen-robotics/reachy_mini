"""Tests for the app assistant."""

import io
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
from rich.console import Console

from reachy_mini.apps import assistant


class _InstallStepReached(Exception):
    """check() got past reading the app's files."""


def test_check_reads_app_files_as_utf8(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """check() does not depend on the locale encoding (#1694)."""

    def open_with_cp1252_locale(file: Any, mode: str = "r", **kwargs: Any) -> Any:
        if "b" not in mode:
            kwargs.setdefault("encoding", "cp1252")
        return open(file, mode, **kwargs)

    console = Console(file=io.StringIO())
    assistant.create(console, "my_app", tmp_path)
    app = tmp_path / "my_app"
    # The UTF-8 bytes of the variation selector include 0x8F, which cp1252
    # does not define.
    for path in (app / "my_app" / "main.py", app / "README.md"):
        path.write_text(
            path.read_text(encoding="utf-8") + "\n# \u26a0\ufe0f\n", encoding="utf-8"
        )

    monkeypatch.setattr(assistant, "open", open_with_cp1252_locale, raising=False)
    monkeypatch.setattr(
        assistant.subprocess, "run", Mock(side_effect=_InstallStepReached)
    )

    with pytest.raises(_InstallStepReached):
        assistant.check(console, app_path=str(app))
