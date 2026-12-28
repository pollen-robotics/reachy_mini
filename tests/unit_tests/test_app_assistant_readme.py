"""Validate app README metadata through the check command."""

import sys
from pathlib import Path

import pytest

from reachy_mini.apps import assistant
from reachy_mini.apps.app import main


@pytest.fixture
def app_readme(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Build a minimal app fixture and point the CLI at it."""
    package = tmp_path / "my_app"
    package.mkdir()
    (package / "__init__.py").touch()
    (package / "main.py").write_text(
        "from reachy_mini import ReachyMiniApp\n\n"
        "class MyApp(ReachyMiniApp):\n    pass\n",
        encoding="utf-8",
    )
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "my_app"\n'
        '[project.entry-points.reachy_mini_apps]\nmy_app = "my_app.main:MyApp"\n',
        encoding="utf-8",
    )
    (tmp_path / "index.html").touch()
    (tmp_path / "style.css").touch()
    monkeypatch.setattr(
        sys, "argv", ["reachy-mini-app-assistant", "check", str(tmp_path)]
    )
    return tmp_path / "README.md"


@pytest.mark.parametrize(
    ("metadata", "error"),
    [
        ("- invalid", "metadata must be a YAML mapping"),
        ("invalid", "metadata must be a YAML mapping"),
        ("42", "metadata must be a YAML mapping"),
        ("", "missing metadata section"),
        ("{}", "missing metadata section"),
        ("title: [", "Error parsing YAML metadata"),
    ],
    ids=["sequence", "text", "number", "empty", "empty-mapping", "malformed"],
)
def test_check_rejects_invalid_readme_metadata(
    app_readme: Path, capsys: pytest.CaptureFixture[str], metadata: str, error: str
) -> None:
    """Report invalid metadata with the check command's error status."""
    app_readme.write_text(f"---\n{metadata}\n---\n", encoding="utf-8")

    with pytest.raises(SystemExit) as exit_info:
        main()

    assert exit_info.value.code == 1
    assert error in capsys.readouterr().out


def test_check_accepts_readme_metadata_mapping(
    app_readme: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A valid README reaches the installation checks."""
    app_readme.write_text(
        "---\ntitle: My App\ntags: [reachy_mini, reachy_mini_python_app]\n---\n",
        encoding="utf-8",
    )

    class ReachedVenvCreation(Exception):
        pass

    def stop_at_venv_creation(args: list[str], *, check: bool) -> None:
        assert args[1:3] == ["-m", "venv"]
        assert check
        raise ReachedVenvCreation

    monkeypatch.setattr(assistant.subprocess, "run", stop_at_venv_creation)

    with pytest.raises(ReachedVenvCreation):
        main()

    assert "README.md contains the required metadata" in capsys.readouterr().out
