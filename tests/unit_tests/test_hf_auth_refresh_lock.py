"""Token refresh must be serialised across processes sharing one credential store."""

import json
import subprocess
import sys
import textwrap
import time
from pathlib import Path

_WORKER = textwrap.dedent(
    """
    import sys, time
    from pathlib import Path
    from types import SimpleNamespace
    from reachy_mini.apps.sources import hf_auth

    calls = Path(sys.argv[1])

    def fake_refresh(refresh_token):
        # Rotating refresh tokens: HF accepts each one exactly once.
        with calls.open("a") as log:
            log.write(refresh_token + "\\n")
        time.sleep(0.5)
        return SimpleNamespace(
            access_token="access-new",
            refresh_token="refresh-2",
            expires_in=3600,
        )

    hf_auth.refresh_access_token = fake_refresh
    hf_auth._token_fields = lambda response, old: {
        "access_token": response.access_token,
        "refresh_token": response.refresh_token,
        "expires_at": int(time.time()) + response.expires_in,
    }
    print(hf_auth.get_hf_token())
    """
)

_SITE = textwrap.dedent(
    """
    import sys
    from unittest.mock import MagicMock
    sys.modules.setdefault("gi", MagicMock())
    sys.modules.setdefault("gi.repository", MagicMock())
    """
)


def test_concurrent_processes_refresh_a_rotating_token_once(tmp_path: Path) -> None:
    home = tmp_path / "hf"
    home.mkdir()
    store = home / "reachy_mini_daemon_credentials.json"
    store.write_text(
        json.dumps(
            {
                "version": 1,
                "signed_out": False,
                "access_token": "access-old",
                "refresh_token": "refresh-1",
                "expires_at": int(time.time()) + 10,
                "lifecycle_generation": 0,
            }
        )
    )
    calls = tmp_path / "calls.log"
    (tmp_path / "sitecustomize.py").write_text(_SITE)
    env = {
        "HF_HOME": str(home),
        "HF_TOKEN_PATH": str(home / "token"),
        "PYTHONPATH": str(tmp_path) + ":" + ":".join(p for p in sys.path if p),
        "PATH": "/usr/bin:/bin",
    }
    workers = [
        subprocess.Popen(
            [sys.executable, "-c", _WORKER, str(calls)],
            env=env,
            stdout=subprocess.PIPE,
            text=True,
        )
        for _ in range(3)
    ]
    outputs = [worker.communicate(timeout=60)[0].strip() for worker in workers]

    assert calls.read_text().split() == ["refresh-1"]
    assert outputs == ["access-new"] * 3
