"""Tests for the first publish of an app, with a local Git repository as the Space."""

import io
import subprocess
import sys
from pathlib import Path

import huggingface_hub
import pytest
from rich.console import Console

from reachy_mini.apps import assistant, fork_conversation


def _git(path: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=path, capture_output=True, text=True, check=True
    ).stdout.strip()


@pytest.fixture
def space(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Replace Hugging Face with a local bare repository, and Git's settings with ours."""
    space_path = tmp_path / "space.git"
    git_config = tmp_path / "gitconfig"
    git_config.write_text(
        "[user]\n\tname = Test\n\temail = test@example.com\n"
        # Git's own default, which differs from the Space's branch.
        "[init]\n\tdefaultBranch = master\n"
        f'[url "{space_path.as_uri()}"]\n'
        "\tinsteadOf = https://huggingface.co/spaces/tester/my_app\n"
    )
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(git_config))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")

    def create_repo(*_args: object, **_kwargs: object) -> None:
        space_path.mkdir()
        _git(space_path, "init", "--bare", "-b", "main")

    monkeypatch.setattr(huggingface_hub, "get_token", lambda: "token")
    monkeypatch.setattr(huggingface_hub, "whoami", lambda: {"name": "tester"})
    monkeypatch.setattr(huggingface_hub, "repo_exists", lambda *_a, **_k: False)
    monkeypatch.setattr(huggingface_hub, "create_repo", create_repo)
    # A failed push must fail the test, not fall back to the real API.
    monkeypatch.setattr(assistant, "_upload_via_api", lambda *_a: False)
    return space_path


def _create_app(tmp_path: Path) -> Path:
    return assistant.create(Console(file=io.StringIO()), "my_app", tmp_path)


def _publish(app_path: Path) -> None:
    assistant.publish(
        Console(file=io.StringIO()),
        str(app_path),
        commit_message="",
        no_check=True,
        private=True,
    )


def test_publish_new_app_then_plain_git_push(tmp_path: Path, space: Path) -> None:
    """After the first publish, a plain `git push` updates the Space."""
    app_path = _create_app(tmp_path)

    _publish(app_path)
    (app_path / "notes.txt").write_text("change\n")
    _git(app_path, "add", ".")
    _git(app_path, "commit", "-m", "my changes")
    _git(app_path, "push")

    assert _git(space, "log", "--format=%s", "main").splitlines() == [
        "my changes",
        "Initial commit",
    ]


def test_publish_app_already_committed(tmp_path: Path, space: Path) -> None:
    """An app with nothing left to commit is published with its own history."""
    app_path = _create_app(tmp_path)
    _git(app_path, "init")
    _git(app_path, "add", ".")
    _git(app_path, "commit", "-m", "my first version")

    _publish(app_path)

    assert _git(space, "log", "--format=%s", "main") == "my first version"

    # What the docs tell users who ran `git init` themselves.
    _git(app_path, "branch", "-m", "main")
    (app_path / "notes.txt").write_text("change\n")
    _git(app_path, "add", ".")
    _git(app_path, "commit", "-m", "my changes")
    _git(app_path, "push")

    assert _git(space, "log", "-1", "--format=%s", "main") == "my changes"


def test_conversation_app_repository_uses_main(tmp_path: Path, space: Path) -> None:
    """The conversation template creates the same branch as the Space."""
    fork_conversation._init_git(tmp_path)

    assert _git(tmp_path, "symbolic-ref", "--short", "HEAD") == "main"


@pytest.mark.skipif(sys.platform == "win32", reason="The fake prompt is a shell script")
def test_git_never_opens_a_login_prompt(
    tmp_path: Path, space: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without a saved login, Git fails right away instead of waiting for an answer."""
    prompt_opened = tmp_path / "prompt_opened"
    askpass = tmp_path / "askpass.sh"
    askpass.write_text(f"#!/bin/sh\ntouch '{prompt_opened}'\necho answer\n")
    askpass.chmod(0o755)
    monkeypatch.setenv("GIT_ASKPASS", str(askpass))

    result = subprocess.run(
        ["git", "credential", "fill"],
        input="protocol=https\nhost=huggingface.co\n\n",
        capture_output=True,
        text=True,
        env=assistant._git_env(),
    )

    assert result.returncode != 0
    assert not prompt_opened.exists()
