"""Robot-side JS app modules: app link, sandbox, manifest, session lifetime.

The last tests run the real robot runtime (``apps/js/runtime.js``) under the
real Deno binary, against the real app link and AppManager, with a fake
backend; they are skipped when Deno is not installed (``reachy_mini[js-apps]``).
"""

import asyncio
import hashlib
import json
import logging
import sys
import typing
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Optional

import pytest
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, InvalidStatus

from reachy_mini.apps import AppInfo, SourceKind, js_runtime
from reachy_mini.apps.js_installed import InstalledJsApp, InstalledJsApps
from reachy_mini.apps.js_manifest import Lifetime, RobotManifest, parse_manifest
from reachy_mini.apps.js_runtime import JsRuntimeUnavailable
from reachy_mini.apps.manager import AppManager, AppState
from reachy_mini.daemon import jsonrpc_relay
from reachy_mini.daemon.app_link import (
    APP_LINK_ALLOWED_COMMANDS,
    APP_LINK_DENIED_COMMANDS,
    AppLinkServer,
)
from reachy_mini.daemon.commands import CommandServer
from reachy_mini.daemon.jsonrpc_relay import JsonRpcRelay
from reachy_mini.daemon.robot_app_lock import RobotAppLock
from reachy_mini.io.protocol import (
    AnyCommand,
    FaceTarget,
    MotorControlMode,
    StateSnapshot,
)

FIXTURES = Path(__file__).parent.parent / "js_fixtures"


# ------------------------------------------------------------ command filter


def _all_command_types() -> set[str]:
    union = typing.get_args(typing.get_args(AnyCommand)[0])
    return {model.model_fields["type"].default for model in union}


def test_every_command_is_explicitly_allowed_or_denied_for_apps() -> None:
    # A new protocol command must be classified on purpose: apps only get it
    # once someone adds it to APP_LINK_ALLOWED_COMMANDS.
    types = _all_command_types()
    assert APP_LINK_ALLOWED_COMMANDS.isdisjoint(APP_LINK_DENIED_COMMANDS)
    assert APP_LINK_ALLOWED_COMMANDS | APP_LINK_DENIED_COMMANDS == types


def test_admin_commands_are_denied() -> None:
    for admin in (
        "restart_daemon",
        "start_update",
        "delete_hf_token",
        "subscribe_logs",
    ):
        assert admin in APP_LINK_DENIED_COMMANDS


# ------------------------------------------------------------ sandbox argv


@pytest.mark.parametrize(
    "host",
    [
        "localhost",
        "reachy-mini.local",
        "192.168.1.10",
        "::1",
        "http://x.com",
        "*.x.com",
    ],
)
def test_validate_hosts_refuses_local_and_malformed(host: str) -> None:
    with pytest.raises(ValueError):
        js_runtime.validate_hosts([host])


def test_validate_hosts_accepts_names() -> None:
    assert js_runtime.validate_hosts(["api.openai.com", "huggingface.co:443"]) == [
        "api.openai.com",
        "huggingface.co:443",
    ]


def test_manifest_defaults() -> None:
    m = parse_manifest({"manifest_version": 1, "robot": {}})
    assert m == RobotManifest()
    assert m.entry == "robot.js" and m.lifetime is Lifetime.SESSION
    assert m.net == ()
    assert parse_manifest(m.to_dict()) == m


def test_manifest_reads_every_field() -> None:
    m = parse_manifest(
        {
            "manifest_version": 1,
            "robot": {
                "entry": "dist/robot.mjs",
                "lifetime": "resident",
                "net": ["api.example.com"],
                "heap_mb": 64,
                "claims": ["head"],  # unknown here: ignored, not granted
            },
            "ui": {"anything": True},
        }
    )
    assert m == RobotManifest(
        entry="dist/robot.mjs",
        lifetime=Lifetime.RESIDENT,
        net=("api.example.com",),
        heap_mb=64,
    )


@pytest.mark.parametrize(
    "doc",
    [
        None,
        [],
        {"robot": {}},
        {"manifest_version": "1", "robot": {}},
        {"manifest_version": 2, "robot": {}},
        {"manifest_version": 1},
        {"manifest_version": 1, "robot": {"entry": "../robot.js"}},
        {"manifest_version": 1, "robot": {"entry": "/etc/robot.js"}},
        {"manifest_version": 1, "robot": {"entry": "robot.ts"}},
        {"manifest_version": 1, "robot": {"lifetime": "forever"}},
        {"manifest_version": 1, "robot": {"net": "api.example.com"}},
        {"manifest_version": 1, "robot": {"net": ["192.168.1.2"]}},
        {"manifest_version": 1, "robot": {"net": ["printer.local"]}},
        {"manifest_version": 1, "robot": {"net": ["api.example.com:8000"]}},
        {"manifest_version": 1, "robot": {"heap_mb": 4096}},
        {"manifest_version": 1, "robot": {"heap_mb": True}},
        {"manifest_version": 1, "robot": {"datasets": ["no-owner"]}},
        {"manifest_version": 1, "robot": {"datasets": ["a/b/c"]}},
        {"manifest_version": 1, "robot": {"datasets": "owner/moves"}},
    ],
)
def test_manifest_rejects(doc: Any) -> None:
    with pytest.raises(ValueError):
        parse_manifest(doc)


def test_manifest_declares_datasets() -> None:
    doc = {"manifest_version": 1, "robot": {"datasets": ["owner/my-moves"]}}
    m = parse_manifest(doc)
    assert m.datasets == ("owner/my-moves",)
    assert parse_manifest(m.to_dict()) == m
    # A manifest stored before the key existed still reads.
    assert parse_manifest({"manifest_version": 1, "robot": {}}).datasets == ()


def test_sandbox_command_grants_only_what_it_must(tmp_path: Path) -> None:
    bundle = tmp_path / "b.js"
    argv = js_runtime.build_command(
        "deno",
        bundle,
        app_name="x",
        link_url="ws://127.0.0.1:1/?token=t",
        link_port=1,
        rpc_port=2,
        allow_hosts=["api.example.com", "hub.example.org:443"],
    )
    flags = [a for a in argv if a.startswith("--")]
    # Port 443 only: a public name that resolves to 127.0.0.1 must not reach
    # the daemon's REST API or another app's port.
    assert (
        "--allow-net=127.0.0.1:1,127.0.0.1:2,api.example.com:443,hub.example.org:443"
        in flags
    )
    assert f"--allow-read={bundle}" in flags
    assert {"--no-prompt", "--no-remote", "--no-npm", "--no-config"} <= set(flags)
    assert any(f.startswith("--deny-net=") and "192.168.0.0/16" in f for f in flags)
    # Never: daemon port, writes, subprocesses, FFI, env, system info.
    joined = " ".join(flags)
    for forbidden in (
        "8000",
        "--allow-write",
        "--allow-run",
        "--allow-ffi",
        "--allow-env",
        "--allow-sys",
        "-A",
    ):
        assert forbidden not in joined.split() and forbidden not in flags
    assert "127.0.0.1:8000" not in joined


def test_storage_has_its_own_origin_only_when_asked(tmp_path: Path) -> None:
    kwargs: dict[str, Any] = dict(
        app_name="x", link_url="ws://127.0.0.1:1/?token=t", link_port=1, rpc_port=2
    )
    argv = js_runtime.build_command("deno", tmp_path / "b.js", **kwargs)
    assert not any(a.startswith("--location") for a in argv)
    origin = js_runtime.storage_origin("someone--demo")
    assert origin == "https://someone--demo.apps.reachy-mini.invalid/"
    argv = js_runtime.build_command(
        "deno", tmp_path / "b.js", location=origin, **kwargs
    )
    # A runtime flag: before the main module, not an argument of the app.
    assert argv.index(f"--location={origin}") < argv.index(
        str(js_runtime.RUNTIME_SCRIPT)
    )


def test_on_linux_a_module_runs_under_memory_and_cpu_limits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(js_runtime.sys, "platform", "linux")
    monkeypatch.setattr(js_runtime.shutil, "which", lambda name: f"/usr/bin/{name}")
    argv = js_runtime.build_command(
        "deno",
        tmp_path / "b.js",
        app_name="x",
        link_url="ws://127.0.0.1:1/?token=t",
        link_port=1,
        rpc_port=2,
        heap_mb=128,
    )
    data = (2 * 128 + js_runtime.DATA_LIMIT_BASE_MB) * 2**20
    assert argv[: argv.index("deno")] == [
        "/usr/bin/prlimit",
        f"--data={data}",
        "--core=0",
        "--",
        "/usr/bin/nice",
        "-n",
        "10",
    ]
    monkeypatch.setattr(js_runtime.sys, "platform", "darwin")
    assert js_runtime.limits_prefix(128) == []


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux limits")
@pytest.mark.asyncio
async def test_the_limits_hold_in_the_running_process() -> None:
    prefix = js_runtime.limits_prefix(64)
    assert prefix, "prlimit and nice are part of every Linux base system"
    process = await asyncio.create_subprocess_exec(*prefix, "sleep", "5")
    try:
        await asyncio.sleep(0.3)
        limits = Path(f"/proc/{process.pid}/limits").read_text()
        data = next(line for line in limits.splitlines() if "Max data size" in line)
        limit = (2 * 64 + js_runtime.DATA_LIMIT_BASE_MB) * 2**20
        assert data.split()[3:5] == [str(limit)] * 2
        assert int(Path(f"/proc/{process.pid}/stat").read_text().split()[18]) >= 10
    finally:
        process.kill()
        await process.wait()


@pytest.mark.parametrize("key", ["", "Upper", "a/b", "a b", "-x", "x" * 300])
def test_storage_origin_refuses_bad_keys(key: str) -> None:
    with pytest.raises(ValueError):
        js_runtime.storage_origin(key)


def test_child_env_is_minimal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_TOKEN", "secret")
    env = js_runtime.build_env(tmp_path)
    assert "HF_TOKEN" not in env
    assert env["DENO_DIR"] == str(tmp_path)


# ------------------------------------------------------------ app link server


class FakeBackend:
    """Command server stand-in (and its backend): answers get_version, records
    other commands."""

    def __init__(self) -> None:
        self.backend = self
        self.sinks: list[Callable[[str], None]] = []
        self.commands: list[tuple[str, Optional[str]]] = []

    def add_broadcast_sink(self, sink: Callable[[str], None]) -> None:
        self.sinks.append(sink)

    def remove_broadcast_sink(self, sink: Callable[[str], None]) -> None:
        self.sinks.remove(sink)

    def broadcast(self, payload: str) -> None:
        for sink in list(self.sinks):
            sink(payload)

    def submit_command(
        self, cmd: Any, send: Callable[[dict[str, Any]], None], peer_id: Optional[str]
    ) -> None:
        self.commands.append((cmd.type, peer_id))
        if cmd.type == "get_version":
            send({"version": "test"})
        else:
            send({"status": "ok", "command": cmd.type})

    def build_state_snapshot(self) -> StateSnapshot:
        return StateSnapshot(
            antennas=[0.0, 0.0],
            body_yaw=0.0,
            motor_mode=MotorControlMode.Enabled,
            is_recording=False,
            is_move_running=False,
            face_target=FaceTarget(),
        )


async def _recv_json(ws: Any, timeout: float = 2.0) -> dict[str, Any]:
    return json.loads(await asyncio.wait_for(ws.recv(), timeout))


@pytest.mark.asyncio
async def test_app_link_requires_a_valid_token() -> None:
    server = AppLinkServer(lambda: FakeBackend())
    await server.start()
    try:
        async with connect(f"{server.url}/?token=nope") as ws:
            with pytest.raises(ConnectionClosed) as exc:
                await asyncio.wait_for(ws.recv(), 2)
            assert exc.value.rcvd is not None and exc.value.rcvd.code == 1008
    finally:
        await server.stop()


@pytest.mark.asyncio
async def test_app_link_routes_filters_and_streams() -> None:
    backend = FakeBackend()
    server = AppLinkServer(lambda: backend)
    await server.start()
    token = server.issue_token("demo")
    try:
        async with connect(f"{server.url}/?token={token}") as ws:
            # Allowed command: reaches the backend, reply comes back.
            await ws.send(json.dumps({"type": "get_version"}))
            assert await _recv_json(ws) == {"version": "test"}
            assert backend.commands[0][0] == "get_version"
            assert (
                backend.commands[0][1] is not None and "demo" in backend.commands[0][1]
            )

            # Admin command: refused, never reaches the backend.
            await ws.send(json.dumps({"type": "restart_daemon"}))
            reply = await _recv_json(ws)
            assert (
                reply["command"] == "restart_daemon"
                and "not available" in reply["error"]
            )
            assert [c for c, _ in backend.commands] == ["get_version"]

            # JSON-RPC is not routed from robot code.
            await ws.send(
                json.dumps({"jsonrpc": "2.0", "id": 1, "method": "apps.stop"})
            )
            refused = await _recv_json(ws)
            assert refused["id"] == 1
            assert refused["error"]["data"]["reason"] == "not_available"

            # Broadcasts reach the link, except app JSON-RPC notifications.
            backend.broadcast('{"jsonrpc":"2.0","method":"app.$event","params":{}}')
            backend.broadcast('{"type":"play_uploaded_move","started":true}')
            assert (await _recv_json(ws))["type"] == "play_uploaded_move"

            # Pose stream: ack, then seq-numbered frames.
            await ws.send(json.dumps({"type": "subscribe_pose"}))
            assert (await _recv_json(ws))["command"] == "subscribe_pose"
            frames = [await _recv_json(ws) for _ in range(3)]
            assert [f["seq"] for f in frames] == [1, 2, 3]
            assert frames[0]["state"]["antennas"] == [0.0, 0.0]

        # Disconnect unregisters the broadcast sink.
        await asyncio.sleep(0.05)
        assert backend.sinks == []
    finally:
        await server.stop()


@pytest.mark.asyncio
async def test_app_link_allows_only_default_and_declared_datasets() -> None:
    from reachy_mini.motion.recorded_move import DEFAULT_DATASETS

    backend = FakeBackend()
    server = AppLinkServer(lambda: backend)
    await server.start()
    token = server.issue_token("demo", ["me/moves"])
    try:
        async with connect(f"{server.url}/?token={token}") as ws:
            for cmd in (
                {"type": "preload_dataset", "dataset_name": "someone/huge"},
                {"type": "play_recorded_move", "move_name": "m", "dataset_name": "x/y"},
            ):
                await ws.send(json.dumps(cmd))
                reply = await _recv_json(ws)
                assert "not declared" in reply["error"]
                assert reply["command"] == cmd["type"]
            assert backend.commands == []

            for cmd in (
                {"type": "preload_dataset", "dataset_name": "me/moves"},
                {"type": "preload_dataset", "dataset_name": DEFAULT_DATASETS[0]},
                # No dataset: the default emotions library.
                {"type": "play_recorded_move", "move_name": "m"},
            ):
                await ws.send(json.dumps(cmd))
                assert (await _recv_json(ws))["status"] == "ok"
            assert len(backend.commands) == 3
    finally:
        await server.stop()


@pytest.mark.asyncio
async def test_revoking_a_token_closes_its_links() -> None:
    server = AppLinkServer(lambda: FakeBackend())
    await server.start()
    token = server.issue_token("demo")
    try:
        async with connect(f"{server.url}/?token={token}") as ws:
            await ws.send(json.dumps({"type": "get_version"}))
            await _recv_json(ws)
            server.revoke_token(token)
            with pytest.raises(ConnectionClosed):
                await asyncio.wait_for(ws.recv(), 2)
    finally:
        await server.stop()


# ------------------------------------------------------------ relay verbs


class FakeJsApps:
    """App manager stand-in: installed JS apps start by name."""

    def __init__(self) -> None:
        self.manifests: dict[str, RobotManifest] = {}
        self.current_app: Any = None
        self.started: list[tuple[str, bool]] = []
        self.stops = 0

    def install(self, name: str, manifest: RobotManifest) -> None:
        self.manifests[name] = manifest

    def is_app_running(self) -> bool:
        return self.current_app is not None

    def get_running_app_url(self) -> Optional[str]:
        return None

    async def stop_current_app(self) -> None:
        self.stops += 1
        self.current_app = None

    async def restart_current_app(self, keep_remote: bool) -> Any:
        self.current_app = SimpleNamespace(status=self.current_app.status)
        return self.current_app.status

    async def start_app(self, name: str, *, keep_remote: bool) -> Any:
        manifest = self.manifests[name]
        self.started.append((name, keep_remote))
        self.current_app = SimpleNamespace(
            status=SimpleNamespace(
                state="running",
                error=None,
                info=AppInfo(
                    name=name,
                    source_kind=SourceKind.JS_BUNDLE,
                    extra={"sha256": "a" * 64, "manifest": manifest.to_dict()},
                ),
            )
        )
        return self.current_app.status


async def _rpc(
    relay: JsonRpcRelay,
    method: str,
    params: dict[str, Any],
    peer_id: Optional[str] = None,
) -> dict[str, Any]:
    replies: list[dict[str, Any]] = []
    await relay.handle(
        json.dumps({"jsonrpc": "2.0", "id": "1", "method": method, "params": params}),
        replies.append,
        peer_id,
    )
    return replies[0]


async def _start_session_app(
    relay: JsonRpcRelay, apps: FakeJsApps, lifetime: str, peer_id: str = "p1"
) -> None:
    apps.install("x", RobotManifest(lifetime=Lifetime(lifetime)))
    reply = await _rpc(relay, "apps.start", {"name": "x"}, peer_id)
    assert reply["result"]["state"] == "running"
    # Started on behalf of the connected client: its session must survive.
    assert apps.started[-1] == ("x", True)


@pytest.mark.asyncio
async def test_session_module_stops_after_its_last_client_leaves(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(jsonrpc_relay, "SESSION_GRACE_S", 0.05)
    apps = FakeJsApps()
    relay = JsonRpcRelay(apps, lambda _: None)  # type: ignore[arg-type]
    await _start_session_app(relay, apps, "session")

    # A second client attaches by calling into the module.
    await _rpc(relay, "app.$snapshot", {}, "p2")
    relay.peer_closed("p1")
    await asyncio.sleep(0.15)
    assert apps.stops == 0

    relay.peer_closed("p2")
    await asyncio.sleep(0.15)
    assert apps.stops == 1


@pytest.mark.asyncio
async def test_session_module_survives_a_reconnect_within_the_grace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(jsonrpc_relay, "SESSION_GRACE_S", 0.2)
    apps = FakeJsApps()
    relay = JsonRpcRelay(apps, lambda _: None)  # type: ignore[arg-type]
    await _start_session_app(relay, apps, "session")

    relay.peer_closed("p1")
    await asyncio.sleep(0.05)
    # The phone is back, under a new WebRTC session, and reattaches.
    await _rpc(relay, "app.$snapshot", {}, "p1-again")
    await asyncio.sleep(0.3)
    assert apps.stops == 0


@pytest.mark.asyncio
async def test_session_module_still_follows_its_clients_after_a_restart(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(jsonrpc_relay, "SESSION_GRACE_S", 0.05)
    apps = FakeJsApps()
    relay = JsonRpcRelay(apps, lambda _: None)  # type: ignore[arg-type]
    await _start_session_app(relay, apps, "session")
    assert "result" in await _rpc(relay, "apps.restart", {}, "p1")
    relay.peer_closed("p1")
    await asyncio.sleep(0.15)
    assert apps.stops == 1


@pytest.mark.asyncio
async def test_a_resident_module_outlives_its_clients(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(jsonrpc_relay, "SESSION_GRACE_S", 0.05)
    apps = FakeJsApps()
    relay = JsonRpcRelay(apps, lambda _: None)  # type: ignore[arg-type]
    await _start_session_app(relay, apps, "resident")
    relay.peer_closed("p1")
    await asyncio.sleep(0.15)
    assert apps.stops == 0


@pytest.mark.asyncio
async def test_status_names_the_running_bundle() -> None:
    apps = FakeJsApps()
    relay = JsonRpcRelay(apps, lambda _: None)  # type: ignore[arg-type]
    await _start_session_app(relay, apps, "session")
    reply = await _rpc(relay, "apps.status", {})
    assert reply["result"]["info"]["sha256"] == "a" * 64


@pytest.mark.asyncio
async def test_session_stop_spares_an_app_started_since(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(jsonrpc_relay, "SESSION_GRACE_S", 0.1)
    apps = FakeJsApps()
    relay = JsonRpcRelay(apps, lambda _: None)  # type: ignore[arg-type]
    await _start_session_app(relay, apps, "session")
    relay.peer_closed("p1")
    # Meanwhile someone else replaces it (not through this session).
    apps.current_app = SimpleNamespace(status=apps.current_app.status)
    await asyncio.sleep(0.2)
    assert apps.stops == 0


# ------------------------------------------------------------ real Deno runtime


def _deno_or_skip() -> str:
    try:
        return js_runtime.find_deno()
    except JsRuntimeUnavailable:
        pytest.skip("Deno not installed (reachy_mini[js-apps])")


async def _start_with_real_runtime(
    tmp_path: Path, code: str, manifest: RobotManifest | None = None
) -> tuple[AppManager, AppLinkServer, FakeBackend]:
    backend = FakeBackend()
    link = AppLinkServer(lambda: backend)
    daemon = SimpleNamespace(robot_app_lock=RobotAppLock(), backend=None, app_link=link)
    manager = AppManager(daemon=daemon)  # type: ignore[arg-type]
    manager.js_installed = InstalledJsApps(tmp_path)
    manager.js_installed.save(_installed("probe", code, manifest), code)
    await manager.start_app("probe")
    return manager, link, backend


def _installed(
    name: str, code: str, manifest: RobotManifest | None = None
) -> InstalledJsApp:
    return InstalledJsApp(
        name=name,
        space_id=f"test/{name}",
        space_sha=None,
        sha256=hashlib.sha256(code.encode()).hexdigest(),
        manifest=(manifest or RobotManifest()).to_dict(),
    )


async def _call(
    manager: AppManager, method: str, params: dict[str, Any] | None = None
) -> Any:
    url = manager.get_running_app_url()
    assert url is not None
    async with connect(url.replace("http://", "ws://").rstrip("/") + "/rpc") as ws:
        await ws.send(
            json.dumps(
                {"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}}
            )
        )
        while True:
            msg = json.loads(await asyncio.wait_for(ws.recv(), 15))
            if msg.get("id") == 1:
                return msg


@pytest.mark.asyncio
async def test_real_runtime_runs_a_module_inside_the_sandbox(tmp_path: Path) -> None:
    _deno_or_skip()
    manager, link, backend = await _start_with_real_runtime(
        tmp_path, (FIXTURES / "probe.js").read_text()
    )
    try:
        assert manager.daemon.robot_app_lock.status().holder_name == "probe"  # type: ignore[union-attr]
        snap = (await _call(manager, "app.$snapshot"))["result"]
        assert snap["app"] == "probe" and "network" in snap["methods"]

        system = (await _call(manager, "app.system"))["result"]
        for probe, outcome in system.items():
            assert outcome["ok"] is False, f"{probe} should be denied: {outcome}"

        net = (await _call(manager, "app.network", {"lan": "http://10.1.2.3/"}))[
            "result"
        ]
        assert net["daemonRestApi"]["ok"] is False
        assert net["lanHost"]["ok"] is False
        assert net["otherInternetHost"]["ok"] is False

        cmds = (await _call(manager, "app.linkCommands"))["result"]
        assert cmds["getVersion"] == "test"
        assert "not available" in cmds["restartDaemon"]["error"]
        assert "not available" in cmds["jsonRpc"]["error"]
        # The refused admin command never reached the backend.
        assert "restart_daemon" not in {c for c, _ in backend.commands}

        missing = await _call(manager, "app.nope")
        assert missing["error"]["data"]["reason"] == "method_not_found"
    finally:
        await manager.stop_current_app(timeout=5)
        await link.stop()
    assert manager.daemon.robot_app_lock.status().holder_name is None  # type: ignore[union-attr]


@pytest.mark.asyncio
async def test_real_runtime_heap_cap_kills_only_the_app(tmp_path: Path) -> None:
    _deno_or_skip()
    manager, link, _ = await _start_with_real_runtime(
        tmp_path, (FIXTURES / "probe.js").read_text(), RobotManifest(heap_mb=32)
    )
    try:
        await _call(manager, "app.oom")
        assert manager.current_app is not None
        await asyncio.wait_for(manager.current_app.monitor_task, 30)
        assert manager.current_app.status.state == AppState.ERROR
        # V8 aborts the process (the message itself is followed by a native
        # stack trace of platform-dependent length).
        assert manager.current_app.process.returncode not in (0, None)
        assert manager.daemon.robot_app_lock.status().holder_name is None  # type: ignore[union-attr]
    finally:
        await link.stop()


@pytest.mark.asyncio
async def test_real_runtime_reports_a_broken_module(tmp_path: Path) -> None:
    _deno_or_skip()
    with pytest.raises(RuntimeError, match="failed to start"):
        await _start_with_real_runtime(
            tmp_path, "export default 42; throw new Error('boom');"
        )


def test_commands_hand_the_peer_to_the_relay_and_report_its_loss(
    sim_backend: Any,
) -> None:
    # What the session lifetime rests on: each JSON-RPC frame comes with its
    # WebRTC peer, and the relay hears when that peer goes away.
    commands = CommandServer(sim_backend)
    frames: list[tuple[str, Optional[str]]] = []
    closed: list[str] = []
    commands.set_jsonrpc_handler(lambda raw, reply, peer: frames.append((raw, peer)))
    commands.add_peer_disconnect_listener(closed.append)

    frame = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "apps.status"})
    commands._handle_webrtc_message("p1", frame)
    commands._on_peer_disconnect("p1")

    assert frames == [(frame, "p1")]
    assert closed == ["p1"]


@pytest.mark.asyncio
async def test_real_runtime_stop_during_start_is_not_an_error(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # Stopping cuts `ctx.sleep` short; that is the app ending, not an app
    # error, whether `start` is still awaiting it or a coroutine nobody awaits.
    _deno_or_skip()
    code = """
    export default {
        async start(ctx) {
            (async () => { await ctx.sleep(60000); })();
            await ctx.sleep(60000);
        },
    };
    """
    manager, link, _ = await _start_with_real_runtime(tmp_path, code)
    try:
        await manager.stop_current_app(timeout=5)
    finally:
        await link.stop()
    errors = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert errors == []


@pytest.mark.asyncio
async def test_real_runtime_only_the_daemon_calls_a_module(tmp_path: Path) -> None:
    """A browser page on this machine could find the module's port: refused."""
    _deno_or_skip()
    manager, link, _ = await _start_with_real_runtime(tmp_path, STORAGE_MODULE)
    try:
        url = manager.get_running_app_url()
        assert url is not None
        ws_url = url.replace("http://", "ws://").rstrip("/") + "/rpc"
        with pytest.raises(InvalidStatus) as refused:
            async with connect(ws_url, origin="http://localhost:5173"):  # type: ignore[arg-type]
                pass
        assert refused.value.response.status_code == 403
        assert (await _call(manager, "app.put", {"k": "a", "v": "1"}))["result"]
    finally:
        await manager.stop_current_app(timeout=5)
        await link.stop()


STORAGE_MODULE = """export default { methods: {
  put: ({ k, v }) => { localStorage.setItem(k, v); return true; },
  get: ({ k }) => localStorage.getItem(k),
} };"""


@pytest.mark.asyncio
async def test_real_runtime_a_restart_keeps_the_app_storage(tmp_path: Path) -> None:
    _deno_or_skip()
    manager, link, _ = await _start_with_real_runtime(tmp_path, STORAGE_MODULE)
    try:
        assert (await _call(manager, "app.put", {"k": "a", "v": "1"}))["result"]
        await manager.restart_current_app()
        assert (await _call(manager, "app.get", {"k": "a"}))["result"] == "1"
    finally:
        if manager.is_app_running():
            await manager.stop_current_app(timeout=5)
        await link.stop()


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux /proc")
@pytest.mark.asyncio
async def test_a_module_is_the_oom_killer_first_pick() -> None:
    process = await asyncio.create_subprocess_exec("sleep", "5")
    try:
        js_runtime.lower_oom_priority(process.pid)
        assert Path(f"/proc/{process.pid}/oom_score_adj").read_text().strip() == "1000"
    finally:
        process.kill()
        await process.wait()
