"""App output that is overlong or not UTF-8 must not end app monitoring (#1606)."""

import asyncio
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from reachy_mini.apps import manager as manager_module
from reachy_mini.apps.manager import AppManager, AppState, _iter_output_lines
from reachy_mini.apps.sources import local_common_venv


async def _lines(data: bytes, limit: int = 2**16) -> list[str]:
    stream = asyncio.StreamReader(limit=limit)
    stream.feed_data(data)
    stream.feed_eof()
    return [line async for line in _iter_output_lines(stream)]


@pytest.mark.asyncio
async def test_plain_lines_are_yielded_stripped() -> None:
    """Normal output: one line per newline, empty lines kept, last line kept."""
    assert await _lines(b"one\n\ntwo\r\nthree") == ["one", "", "two", "three"]


@pytest.mark.asyncio
async def test_overlong_line_is_yielded_in_pieces() -> None:
    """A line over the limit comes out in pieces, with no extra empty line."""
    lines = await _lines(b"x" * 50 + b"\nafter\n", limit=16)

    assert lines[-1] == "after"
    assert "".join(lines[:-1]) == "x" * 50
    assert all(lines[:-1])


@pytest.mark.asyncio
async def test_overlong_line_without_newline_is_kept() -> None:
    """An overlong last line with no newline is not lost."""
    assert "".join(await _lines(b"y" * 40, limit=16)) == "y" * 40


@pytest.mark.asyncio
async def test_non_utf8_bytes_are_replaced() -> None:
    """Undecodable bytes become U+FFFD instead of raising."""
    assert await _lines(b"temp: 25\xb0C\nok\n") == ["temp: 25�C", "ok"]


APP = """
import sys
{bad}
for i in range(2000):
    print("line", i, "x" * 100)
"""


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad",
    [
        'print("y" * 100_000)',
        'sys.stdout.buffer.write(b"temp: 25\\xb0C\\n"); sys.stdout.flush()',
        'sys.stderr.buffer.write(b"\\xff" * 100_000 + b"\\n"); sys.stderr.flush()',
    ],
    ids=["long-stdout-line", "non-utf8-stdout", "long-non-utf8-stderr"],
)
async def test_app_with_bad_output_is_monitored_to_exit(
    bad: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The monitor sees the app exit before it releases the robot lock."""
    (tmp_path / "fake_app.py").write_text(APP.format(bad=bad))
    monkeypatch.chdir(tmp_path)  # `python -m` finds the module in the cwd
    monkeypatch.setattr(local_common_venv, "get_app_module", lambda *a: "fake_app")
    monkeypatch.setattr(local_common_venv, "get_app_python", lambda *a: sys.executable)
    monkeypatch.setattr(manager_module, "_running_apps_dir", lambda: tmp_path / "ra")
    monkeypatch.setattr(manager_module.telemetry, "capture", MagicMock())

    daemon = MagicMock()
    daemon.robot_app_lock.acquire_local_evicting_remote = AsyncMock()
    exit_code_at_release: list[int | None] = []
    daemon.robot_app_lock.release_local.side_effect = (
        lambda *a, **k: exit_code_at_release.append(app.process.returncode)
    )

    mngr = AppManager(daemon=daemon)
    await mngr.start_app("fake_app")
    app = mngr.current_app
    assert app is not None
    await asyncio.wait_for(app.monitor_task, timeout=10)

    assert app.status.state == AppState.DONE
    assert exit_code_at_release == [0]
