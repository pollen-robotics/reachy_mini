"""running_command, which runs the app installs, must not hang on a child's output."""

import asyncio
import logging
import sys

import pytest

from reachy_mini.apps.utils import running_command


@pytest.mark.asyncio
async def test_running_command_reads_stderr_while_stdout_is_open(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A child that writes more to stderr than the pipe holds still finishes."""
    # 1 MB: more than asyncio's reader and the OS pipe can hold between them.
    child = (
        "import sys\n"
        "sys.stderr.write('e' * 1_000_000)\n"
        "sys.stderr.flush()\n"
        "print('done')\n"
    )
    logger = logging.getLogger(__name__)

    with caplog.at_level(logging.INFO, logger=logger.name):
        ret = await asyncio.wait_for(
            running_command([sys.executable, "-c", child], logger=logger), timeout=10
        )

    assert ret == 0
    assert "done" in caplog.messages
    errors = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert [len(e) for e in errors] == [1_000_000]
