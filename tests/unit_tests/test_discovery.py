"""Tests for mDNS service registration and discovery."""

from unittest.mock import MagicMock, patch

import pytest

zeroconf = pytest.importorskip("zeroconf")

from zeroconf import ServiceInfo, Zeroconf

from reachy_mini.utils.discovery import (
    SERVICE_TYPE,
    DiscoveredRobot,
    MdnsServiceRegistration,
    _dnssd_resolve,
    _RobotCollector,
    find_robots,
)


def test_discovered_robot_dataclass():
    """DiscoveredRobot stores name, host, port, addresses, and properties."""
    robot = DiscoveredRobot(
        name="test_robot",
        host="test.local.",
        port=8000,
        addresses=["192.168.1.10"],
        properties={"version": "1.0.0", "robot_name": "test_robot"},
    )
    assert robot.name == "test_robot"
    assert robot.host == "test.local."
    assert robot.port == 8000
    assert robot.addresses == ["192.168.1.10"]
    assert robot.properties["version"] == "1.0.0"


def test_discovered_robot_defaults():
    """DiscoveredRobot has sensible defaults for addresses and properties."""
    robot = DiscoveredRobot(name="r", host="h", port=1)
    assert robot.addresses == []
    assert robot.properties == {}


def _register(wireless_version: bool = False) -> MdnsServiceRegistration:
    """Return a MdnsServiceRegistration whose register() has completed."""
    reg = MdnsServiceRegistration("test_robot", 9999, wireless_version=wireless_version)
    reg.register()
    assert reg._register_thread is not None
    reg._register_thread.join(timeout=10.0)
    return reg


@pytest.fixture
def registered_mdns():
    """Yield a live (Lite) MdnsServiceRegistration after register() has completed."""
    reg = _register()
    try:
        yield reg
    finally:
        reg.unregister()


def test_register_unregister_lifecycle(registered_mdns):
    """MdnsServiceRegistration can register and unregister without error."""
    assert registered_mdns._zeroconf is not None
    assert registered_mdns._info is not None
    # Trigger the teardown half of the lifecycle here so we can assert
    # the cleared state — the fixture's finalizer would otherwise run
    # after the assertions.
    registered_mdns.unregister()
    assert registered_mdns._zeroconf is None
    assert registered_mdns._info is None


@pytest.mark.parametrize(
    "wireless_version,expected_model",
    [
        (True, "Reachy Mini Wireless"),
        (False, "Reachy Mini Lite"),
    ],
    ids=["wireless", "lite"],
)
def test_registered_txt_records_carry_metadata_keys(
    monkeypatch, wireless_version, expected_model
):
    """TXT records carry model (per SKU), manufacturer, api, and caps."""
    # Only the record matters here: skip the ~1.5 s of network probing a real
    # registration costs (test_register_unregister_lifecycle does one).
    monkeypatch.setattr(Zeroconf, "register_service", lambda self, info, **kw: None)
    monkeypatch.setattr(Zeroconf, "unregister_service", lambda self, info: None)
    reg = _register(wireless_version)
    info = reg._info
    reg.unregister()

    assert info is not None
    props = {
        (k.decode() if isinstance(k, bytes) else k): (
            v.decode() if isinstance(v, bytes) else v
        )
        for k, v in info.properties.items()
    }
    assert props.get("model") == expected_model
    assert props.get("manufacturer") == "Pollen Robotics"
    assert props.get("api") == "rest+ws"
    assert props.get("robot_name") == "test_robot"
    assert info.name == f"test_robot.{SERVICE_TYPE}"
    caps = set((props.get("caps") or "").split(","))
    assert {"camera", "mic", "speaker", "motion", "apps"} <= caps
    # unit_id is only present when a robot is attached. In CI it
    # won't be set; just make sure the key is either absent or a
    # 16-char hex string.
    if "unit_id" in props:
        uid = props["unit_id"]
        assert isinstance(uid, str) and len(uid) == 16
        assert all(c in "0123456789abcdef" for c in uid)


def test_unregister_is_noop_when_not_registered():
    """Calling unregister before register does nothing."""
    reg = MdnsServiceRegistration("test_robot", 9999)
    reg.unregister()  # should not raise


def test_robot_collector_add_service():
    """_RobotCollector correctly parses a ServiceInfo into a DiscoveredRobot."""
    import socket

    collector = _RobotCollector()

    info = ServiceInfo(
        SERVICE_TYPE,
        name=f"my_robot.{SERVICE_TYPE}",
        port=8000,
        properties={b"version": b"1.0.0", b"robot_name": b"my_robot", b"ws_path": b"/ws/sdk"},
        server="my_robot.local.",
        addresses=[socket.inet_aton("192.168.1.42")],
    )

    mock_zc = MagicMock(spec=Zeroconf)
    mock_zc.get_service_info.return_value = info

    collector.add_service(mock_zc, SERVICE_TYPE, f"my_robot.{SERVICE_TYPE}")

    assert len(collector.robots) == 1
    robot = collector.robots[0]
    assert robot.name == "my_robot"
    assert robot.host == "my_robot.local."
    assert robot.port == 8000
    assert robot.addresses == ["192.168.1.42"]
    assert robot.properties["version"] == "1.0.0"
    assert robot.properties["ws_path"] == "/ws/sdk"


def test_robot_collector_skips_none_info():
    """_RobotCollector ignores services that can't be resolved."""
    collector = _RobotCollector()
    mock_zc = MagicMock(spec=Zeroconf)
    mock_zc.get_service_info.return_value = None

    collector.add_service(mock_zc, SERVICE_TYPE, "unknown._reachy-mini._tcp.local.")
    assert len(collector.robots) == 0


@pytest.mark.parametrize(
    "printed,name",
    [
        (r"test_robot", "test_robot"),
        (r"Living\ Room", "Living Room"),
        (r"Rémi\'s\ Küche\ \(2\)", "Rémi's Küche (2)"),
        ("リビング\u3000ルーム", "リビング\u3000ルーム"),
        (r"a\\\\b", r"a\b"),
    ],
    ids=["plain", "space", "quote-and-parens", "wide-space", "backslash"],
)
def test_dnssd_resolve_unescapes_txt_values(monkeypatch, printed, name):
    """_dnssd_resolve undoes the shell escaping `dns-sd -L` applies to TXT values."""
    # Before 10:00 the timestamp is padded, so the first line starts with a space too.
    output = (
        " 9:41:00.000  Rémi's\\032robot._reachy-mini._tcp.local. can be reached at reachy-mini.local.:8000 (interface 15)\n"
        f" robot_name={printed} address=10.0.0.1 model=Reachy\\ Mini\\ Lite manufacturer=Pollen\\ Robotics api=rest+ws\n"
    )
    proc = MagicMock(stdout=output.encode().splitlines(keepends=True))
    monkeypatch.setattr("reachy_mini.utils.discovery.subprocess.Popen", lambda *a, **kw: proc)
    monkeypatch.setattr("reachy_mini.utils.discovery.time.sleep", lambda s: None)

    robot = _dnssd_resolve(name, "_reachy-mini._tcp")

    assert robot is not None
    assert (robot.name, robot.host, robot.port) == (name, "reachy-mini.local.", 8000)
    assert robot.properties == {
        "robot_name": name,
        "address": "10.0.0.1",
        "model": "Reachy Mini Lite",
        "manufacturer": "Pollen Robotics",
        "api": "rest+ws",
    }


@patch("reachy_mini.utils.discovery._filter_alive")
@patch("reachy_mini.utils.discovery._find_robots_dnssd")
@patch("reachy_mini.utils.discovery._find_robots_zeroconf")
def test_find_robots_returns_collected(mock_zeroconf, mock_dnssd, mock_alive):
    """find_robots() returns robots from the platform-appropriate backend."""
    robot = DiscoveredRobot(
        name="test", host="test.local.", port=7777, addresses=["10.0.0.1"],
    )

    # Simulate: zeroconf finds nothing, dnssd finds the robot (macOS path),
    # or zeroconf finds the robot directly (Linux path).
    import sys
    if sys.platform == "darwin":
        mock_zeroconf.return_value = []
        mock_dnssd.return_value = [robot]
    else:
        mock_zeroconf.return_value = [robot]

    mock_alive.side_effect = lambda robots: robots

    robots = find_robots(timeout=0.1)
    assert len(robots) == 1
    assert robots[0].name == "test"
    assert robots[0].port == 7777
    mock_alive.assert_called_once()


@patch("reachy_mini.utils.discovery._filter_alive", return_value=[])
@patch("reachy_mini.utils.discovery._find_robots_dnssd", return_value=[])
@patch("reachy_mini.utils.discovery._find_robots_zeroconf", return_value=[])
def test_find_robots_returns_empty(mock_zeroconf, mock_dnssd, mock_alive):
    """find_robots() returns empty list when no robots are found."""
    robots = find_robots(timeout=0.1)
    assert len(robots) == 0


@patch("reachy_mini.utils.discovery.socket.create_connection")
def test_filter_alive_keeps_reachable(mock_conn):
    """_filter_alive keeps robots that accept TCP connections."""
    from reachy_mini.utils.discovery import _filter_alive

    mock_conn.return_value.__enter__ = MagicMock()
    mock_conn.return_value.__exit__ = MagicMock(return_value=False)

    robot = DiscoveredRobot(
        name="test", host="test.local.", port=7777, addresses=["10.0.0.1"],
    )
    result = _filter_alive([robot])
    assert len(result) == 1
    mock_conn.assert_called_once_with(("10.0.0.1", 7777), timeout=0.5)


@patch("reachy_mini.utils.discovery.socket.create_connection", side_effect=OSError)
def test_filter_alive_removes_unreachable(mock_conn):
    """_filter_alive removes robots that can't be reached."""
    from reachy_mini.utils.discovery import _filter_alive

    robot = DiscoveredRobot(
        name="stale", host="stale.local.", port=8000, addresses=["10.0.0.99"],
    )
    result = _filter_alive([robot])
    assert len(result) == 0


def test_service_type_constant():
    """SERVICE_TYPE follows DNS-SD naming convention."""
    assert SERVICE_TYPE == "_reachy-mini._tcp.local."
