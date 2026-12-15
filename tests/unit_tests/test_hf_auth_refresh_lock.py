"""Token refresh must be serialised across processes sharing one credential store."""

import json
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

import reachy_mini
from reachy_mini.apps.sources import hf_auth

_WORKERS = 3

# Each worker points hf_auth at the shared store, fakes HF's rotating refresh
# (each refresh token is accepted once), waits for its peers so the refreshes
# overlap even when interpreter start-up is slow, then asks for a token.
_WORKER = textwrap.dedent(
    """
    import sys, time
    from pathlib import Path
    from reachy_mini.apps.sources import hf_auth

    token_path, run_dir, index, count = sys.argv[1:5]
    run = Path(run_dir)
    hf_auth.HF_TOKEN_PATH = token_path

    def fake_refresh(refresh_token):
        # One file per worker: appends to a shared file can interleave on Windows.
        with (run / f"calls-{index}").open("a", encoding="utf-8") as log:
            log.write(refresh_token + "\\n")
        time.sleep(0.5)
        return {
            "access_token": "access-new",
            "refresh_token": "refresh-2",
            "expires_in": 3600,
        }

    hf_auth.refresh_access_token = fake_refresh

    (run / f"ready-{index}").touch()
    deadline = time.monotonic() + 60
    while len(list(run.glob("ready-*"))) < int(count):
        if time.monotonic() > deadline:
            sys.exit("peers never started")
        time.sleep(0.01)
    print(hf_auth.get_hf_token())
    """
)


def test_concurrent_processes_refresh_a_rotating_token_once(tmp_path: Path) -> None:
    """Three processes due for a refresh redeem the refresh token only once."""
    home = tmp_path / "hf"
    home.mkdir()
    token_path = home / "token"
    store = home / "reachy_mini_daemon_credentials.json"
    store.write_text(
        json.dumps(
            {
                "version": 1,
                "signed_out": False,
                "access_token": "access-old",
                "refresh_token": "refresh-1",
                # Inside the refresh margin, so every worker wants to refresh.
                "expires_at": int(time.time()) + 120,
                "lifecycle_generation": 0,
            }
        ),
        encoding="utf-8",
    )
    run = tmp_path / "run"
    run.mkdir()

    # Inherit the environment: Windows needs SYSTEMROOT etc. to start Python.
    env = dict(os.environ)
    env.pop("HF_TOKEN", None)
    src = str(Path(reachy_mini.__file__).resolve().parents[1])
    env["PYTHONPATH"] = os.pathsep.join(p for p in (src, env.get("PYTHONPATH")) if p)

    workers = [
        subprocess.Popen(
            [sys.executable, "-c", _WORKER, str(token_path), str(run), str(i)]
            + [str(_WORKERS)],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for i in range(_WORKERS)
    ]
    try:
        results = [worker.communicate(timeout=120) for worker in workers]
    finally:
        for worker in workers:
            if worker.poll() is None:
                worker.kill()
                worker.communicate()

    for worker, (_, stderr) in zip(workers, results):
        assert worker.returncode == 0, stderr
    redeemed = [line for log in run.glob("calls-*") for line in log.read_text().split()]
    assert redeemed == ["refresh-1"]
    assert [stdout.strip() for stdout, _ in results] == ["access-new"] * _WORKERS
    assert json.loads(store.read_text(encoding="utf-8"))["refresh_token"] == (
        "refresh-2"
    )


def test_refresh_still_works_when_the_lock_file_cannot_be_opened(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A lock-file OSError (e.g. read-only HF home) must not escape get_hf_token."""
    hf_auth._write_store(
        hf_auth._Stored(
            access_token="access-old",
            refresh_token="refresh-1",
            expires_at=int(time.time()) + 120,
        )
    )

    class _UnopenableLock:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            pass

        def acquire(self, **_kwargs: object) -> None:
            raise PermissionError("lock file not writable")

    monkeypatch.setattr(hf_auth, "FileLock", _UnopenableLock)
    monkeypatch.setattr(
        hf_auth,
        "refresh_access_token",
        lambda _token: {"access_token": "access-new", "expires_in": 3600},
    )

    assert hf_auth.get_hf_token() == "access-new"
