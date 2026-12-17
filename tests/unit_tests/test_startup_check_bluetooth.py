"""Tests for the BLE service startup sync.

Newer images symlink /bluetooth/bluetooth_service.py to the venv, so the check
only restarts the service when the code changed under it. Stock images can't
sudo cp, so a stale copy or commands/ is reported, never copied.
"""

import os
import subprocess
from pathlib import Path

import pytest

from reachy_mini.utils.wireless_version import startup_check as sc

PACKAGED = (Path(sc.__file__).parent / "../../daemon/app/services/bluetooth").resolve()
RESTART = ["sudo", "systemctl", "restart", sc.BLUETOOTH_UNIT]


@pytest.fixture
def bt_dir(tmp_path, monkeypatch):
    """Redirect /bluetooth into a temp dir with up-to-date commands."""
    d = tmp_path / "bluetooth"
    (d / "commands").mkdir(parents=True)
    for f in (PACKAGED / "commands").glob("*.sh"):
        (d / "commands" / f.name).write_bytes(f.read_bytes())
    monkeypatch.setattr(sc, "BLUETOOTH_DIR", d)
    return d


def spy(monkeypatch, started: str = ""):
    """Record subprocess.run calls; `systemctl show` answers `started`."""
    calls: list[list[str]] = []

    def fake_run(cmd, *args, **kwargs):
        calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout=started, stderr="")

    monkeypatch.setattr(sc.subprocess, "run", fake_run)
    return calls


@pytest.mark.parametrize(("started_offset", "restarted"), [(-60, True), (60, False)])
def test_symlink_restarts_only_when_code_is_newer(
    bt_dir, monkeypatch, started_offset, restarted
):
    """Restart iff the service started before the venv copy last changed."""
    link = bt_dir / "bluetooth_service.py"
    link.symlink_to(PACKAGED / "bluetooth_service.py")
    ctime = os.stat(link).st_ctime
    calls = spy(monkeypatch, started=f"@{ctime + started_offset:.0f}\n")

    sc.check_and_update_bluetooth_service()

    assert (RESTART in calls) is restarted
    assert not any(c[:2] == ["sudo", "cp"] for c in calls)


def test_symlink_with_service_stopped_does_nothing(bt_dir, monkeypatch):
    """A stopped service reports no start time: nothing to restart."""
    (bt_dir / "bluetooth_service.py").symlink_to(PACKAGED / "bluetooth_service.py")
    calls = spy(monkeypatch, started="\n")

    sc.check_and_update_bluetooth_service()

    assert RESTART not in calls


@pytest.mark.parametrize("stale", ["service", "commands"])
def test_scoped_sudo_reports_instead_of_copying(bt_dir, monkeypatch, stale):
    """Stock images can't sudo cp into /bluetooth: no copy, no restart."""
    monkeypatch.setattr(sc, "_has_full_sudo", lambda: False)
    service = bt_dir / "bluetooth_service.py"
    if stale == "service":
        service.write_text("old\n")
    else:
        service.symlink_to(PACKAGED / "bluetooth_service.py")
        next((bt_dir / "commands").glob("*.sh")).write_text("old\n")
    calls = spy(monkeypatch)

    sc.check_and_update_bluetooth_service()

    assert not any(c[0] == "sudo" for c in calls)


def test_full_sudo_still_copies_a_stale_service(bt_dir, monkeypatch):
    """Old and dev images keep the copy + restart path."""
    monkeypatch.setattr(sc, "_has_full_sudo", lambda: True)
    service = bt_dir / "bluetooth_service.py"
    service.write_text("old\n")
    calls = spy(monkeypatch)

    sc.check_and_update_bluetooth_service()

    assert calls == [
        ["sudo", "cp", str(PACKAGED / "bluetooth_service.py"), str(service)],
        RESTART,
    ]


@pytest.mark.parametrize("full_sudo", [False, True])
@pytest.mark.parametrize("dangling", [True, False])
def test_symlink_to_the_wrong_place_is_relinked(
    bt_dir, tmp_path, monkeypatch, caplog, full_sudo, dangling
):
    """A link into a gone or other venv: hint the ln (scoped) or redo it (full)."""
    monkeypatch.setattr(sc, "_has_full_sudo", lambda: full_sudo)
    other = tmp_path / "old_venv_bluetooth_service.py"
    if not dangling:
        other.write_text("old\n")
    service = bt_dir / "bluetooth_service.py"
    service.symlink_to(other)
    calls = spy(monkeypatch)
    source = str(PACKAGED / "bluetooth_service.py")

    sc.check_and_update_bluetooth_service()

    if full_sudo:
        assert calls == [["sudo", "ln", "-sf", source, str(service)], RESTART]
    else:
        assert calls == []
        assert f"sudo ln -sf {source} {service}" in caplog.text
