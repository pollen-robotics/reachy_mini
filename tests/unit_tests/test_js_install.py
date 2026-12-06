"""Installing a JS app: its robot module, fetched from the Space's site.

A local HTTP server stands in for the Space's served site; everything else is
the real code: fetch, store, AppManager, relay jobs, and (when Deno is
installed) the real runtime running the installed module.
"""

import asyncio
import hashlib
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any, AsyncIterator, Optional

import pytest
import pytest_asyncio
from aiohttp import web

from reachy_mini.apps import AppInfo, SourceKind
from reachy_mini.apps import manager as manager_module
from reachy_mini.apps.js_installed import InstalledJsApp, InstalledJsApps
from reachy_mini.apps.js_manifest import Lifetime
from reachy_mini.apps.manager import AppManager
from reachy_mini.apps.sources import app_update_checker, hf_space, js_space
from reachy_mini.daemon import jsonrpc_relay
from reachy_mini.daemon.app_link import AppLinkServer
from reachy_mini.daemon.jsonrpc_relay import JsonRpcRelay
from reachy_mini.daemon.robot_app_lock import RobotAppLock

FIXTURES = Path(__file__).parent.parent / "js_fixtures"
LOG = logging.getLogger("test_js_install")

ROBOT_V1 = "export default { methods: { v: () => 1 } };"
ROBOT_V2 = "export default { methods: { v: () => 2 } };"


def _sha(code: str) -> str:
    return hashlib.sha256(code.encode()).hexdigest()


def _manifest(**robot: Any) -> bytes:
    return json.dumps({"manifest_version": 1, "robot": robot}).encode()


class Site:
    """A Space's served site: path -> body (or an HTTP status)."""

    def __init__(self) -> None:
        self.files: dict[str, bytes | int] = {}
        self.base = ""
        # Answer unknown paths with the page, like a single-page app server.
        self.spa_fallback = False

    async def handle(self, request: web.Request) -> web.StreamResponse:
        body = self.files.get(request.path.lstrip("/"))
        if body is None and self.spa_fallback:
            return web.Response(text="<!doctype html>", content_type="text/html")
        if body is None:
            return web.Response(status=404)
        if isinstance(body, int):
            return web.Response(status=body)
        return web.Response(body=body)


@pytest_asyncio.fixture
async def site(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[Site]:
    site = Site()
    app = web.Application()
    app.router.add_get("/{tail:.*}", site.handle)
    runner = web.AppRunner(app)
    await runner.setup()
    tcp = web.TCPSite(runner, "127.0.0.1", 0)
    await tcp.start()
    port = tcp._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    site.base = f"http://127.0.0.1:{port}/"
    monkeypatch.setattr(js_space, "site_url", lambda space_id, sdk: site.base)
    yield site
    await runner.cleanup()


def _space(name: str = "demo", sha: str = "a" * 40, **extra: Any) -> AppInfo:
    """What the Hub lookup returns for a JS app's Space."""
    return AppInfo(
        name=name,
        source_kind=SourceKind.HF_SPACE,
        description="A demo",
        url=f"https://huggingface.co/spaces/someone/{name}",
        extra={
            "id": f"someone/{name}",
            "sha": sha,
            "sdk": "static",
            "private": False,
            "tags": [js_space.JS_APP_TAG],
            "cardData": {"title": "Demo", "emoji": "🤖"},
            **extra,
        },
    )


@pytest.fixture
def manager(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AppManager:
    """An AppManager with its own JS stores and no Python app installed."""
    python_apps: list[AppInfo] = []

    async def list_python_apps(**_: Any) -> list[AppInfo]:
        return python_apps

    monkeypatch.setattr(
        manager_module.local_common_venv, "list_available_apps", list_python_apps
    )
    m = AppManager()
    m.js_installed = InstalledJsApps(tmp_path / "installed")
    m.python_apps = python_apps  # type: ignore[attr-defined]
    return m


# ------------------------------------------------------------- the Space


def test_site_url_follows_the_space_sdk() -> None:
    assert (
        js_space.site_url("Some.One/My_App", "static")
        == "https://some-one-my-app.static.hf.space/"
    )
    assert js_space.site_url("someone/app", "docker") == "https://someone-app.hf.space/"


@pytest.mark.parametrize(
    "extra, expected",
    [
        ({"tags": [js_space.JS_APP_TAG]}, True),
        ({"cardData": {"tags": [js_space.JS_APP_TAG]}}, True),
        ({"tags": [js_space.JS_APP_TAG, "reachy_mini_python_app"]}, False),
        ({"tags": ["reachy_mini_python_app"]}, False),
        ({}, False),
    ],
)
def test_is_js_space(extra: dict[str, Any], expected: bool) -> None:
    assert js_space.is_js_space(extra) is expected


@pytest.mark.asyncio
async def test_fetch_reads_the_manifest_then_the_entry_it_names(site: Site) -> None:
    site.files["reachy_mini.json"] = _manifest(entry="dist/robot.js", net=["a.com"])
    site.files["dist/robot.js"] = ROBOT_V1.encode()

    module = await js_space.fetch_robot_module("someone/demo", "static")

    assert module.code == ROBOT_V1
    assert module.sha256 == _sha(ROBOT_V1)
    assert module.manifest.entry == "dist/robot.js"
    assert module.manifest.net == ("a.com",)


@pytest.mark.parametrize("spa_fallback", [False, True])
@pytest.mark.asyncio
async def test_a_space_without_manifest_has_no_robot_module(
    site: Site, spa_fallback: bool
) -> None:
    site.spa_fallback = spa_fallback
    with pytest.raises(js_space.NoRobotModule):
        await js_space.fetch_robot_module("someone/demo", "static")


@pytest.mark.asyncio
async def test_a_page_served_for_the_entry_is_not_the_entry(site: Site) -> None:
    site.spa_fallback = True
    site.files["reachy_mini.json"] = _manifest()
    with pytest.raises(ValueError, match="does not serve"):
        await js_space.fetch_robot_module("someone/demo", "static")


@pytest.mark.parametrize(
    "files, error, match",
    [
        ({"reachy_mini.json": b"{nope"}, ValueError, "not valid JSON"),
        ({"reachy_mini.json": _manifest(heap_mb=1)}, ValueError, "heap_mb"),
        ({"reachy_mini.json": _manifest()}, ValueError, "does not serve"),
        (
            {"reachy_mini.json": _manifest(), "robot.js": b"\xff\xfe"},
            ValueError,
            "UTF-8",
        ),
        ({"reachy_mini.json": 500}, RuntimeError, "HTTP 500"),
        (
            {"reachy_mini.json": _manifest(), "robot.js": b"x" * 2048},
            ValueError,
            "larger than",
        ),
    ],
)
@pytest.mark.asyncio
async def test_fetch_refuses(
    site: Site,
    monkeypatch: pytest.MonkeyPatch,
    files: dict[str, Any],
    error: type[Exception],
    match: str,
) -> None:
    monkeypatch.setattr(js_space, "MAX_BUNDLE_BYTES", 1024)
    site.files.update(files)
    with pytest.raises(error, match=match):
        await js_space.fetch_robot_module("someone/demo", "static")


# ------------------------------------------------------------- the store


def _installed(name: str, code: str, space_sha: str = "a" * 40) -> InstalledJsApp:
    return InstalledJsApp(
        name=name,
        space_id=f"someone/{name}",
        space_sha=space_sha,
        sha256=_sha(code),
        manifest={"manifest_version": 1, "robot": {"lifetime": "resident"}},
    )


def test_store_installs_lists_replaces_and_removes(tmp_path: Path) -> None:
    store = InstalledJsApps(tmp_path)
    store.save(_installed("a", ROBOT_V1), ROBOT_V1)
    store.save(_installed("b", ROBOT_V1), ROBOT_V1)
    assert [a.name for a in store.list_apps()] == ["a", "b"]
    assert store.bundle_path(_sha(ROBOT_V1)).read_text() == ROBOT_V1
    assert store.get("a") is not None
    assert store.get("a").robot_manifest().lifetime is Lifetime.RESIDENT  # type: ignore[union-attr]

    # Replacing a's bundle keeps v1: b still uses it.
    store.save(_installed("a", ROBOT_V2), ROBOT_V2)
    assert store.bundle_path(_sha(ROBOT_V1)).is_file()
    assert store.remove("b")
    assert not store.bundle_path(_sha(ROBOT_V1)).is_file()
    assert store.remove("a")
    assert not store.remove("a")
    assert store.list_apps() == []
    assert list((tmp_path / "bundles").iterdir()) == []


def test_store_ignores_a_record_whose_bundle_is_gone(tmp_path: Path) -> None:
    store = InstalledJsApps(tmp_path)
    store.save(_installed("a", ROBOT_V1), ROBOT_V1)
    store.bundle_path(_sha(ROBOT_V1)).unlink()
    assert store.get("a") is None
    assert store.list_apps() == []


def test_each_space_has_its_own_data_kept_until_removed(tmp_path: Path) -> None:
    store = InstalledJsApps(tmp_path)
    app = InstalledJsApp(
        name="demo",
        space_id="SomeOne/Demo",
        space_sha=None,
        sha256=_sha(ROBOT_V1),
        manifest={"manifest_version": 1, "robot": {}},
    )
    assert app.storage_key == "someone--demo"
    store.save(app, ROBOT_V1)
    data = store.data_dir(app)
    assert data == tmp_path / "data" / "someone--demo"
    (data / "kept").write_text("x")

    # An update keeps it.
    store.save(_installed("other", ROBOT_V1), ROBOT_V1)
    store.save(app, ROBOT_V1)
    assert (data / "kept").is_file()
    assert store.remove("demo")
    assert not data.exists()


@pytest.mark.parametrize("name", ["", "../x", "a/b", ".hidden", "x" * 101])
def test_store_refuses_bad_names(tmp_path: Path, name: str) -> None:
    store = InstalledJsApps(tmp_path)
    assert store.get(name) is None
    with pytest.raises(ValueError):
        store.save(_installed(name, ROBOT_V1), ROBOT_V1)


# ----------------------------------------------------------- the manager


@pytest.mark.asyncio
async def test_manager_installs_starts_updates_and_removes_a_js_app(
    site: Site, manager: AppManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    site.files["reachy_mini.json"] = _manifest(lifetime="resident", net=["a.com"])
    site.files["robot.js"] = ROBOT_V1.encode()

    await manager.install_new_app(_space(), LOG)

    installed = await manager.list_available_apps(SourceKind.INSTALLED)
    assert [a.name for a in installed] == ["demo"]
    assert installed[0].extra["js"]["sha256"] == _sha(ROBOT_V1)
    assert installed[0].extra["installed_sha"] == "a" * 40
    assert manager.js_installed.bundle_path(_sha(ROBOT_V1)).is_file()

    started: list[tuple[Any, ...]] = []

    async def fake_start_js_app(name: str, sha: str, manifest: Any, **kw: Any) -> str:
        started.append((name, sha, manifest.lifetime, manifest.net, kw))
        return "status"

    monkeypatch.setattr(manager, "start_js_app", fake_start_js_app)
    assert await manager.start_app("demo", evict_remote=False) == "status"
    assert started == [
        (
            "demo",
            _sha(ROBOT_V1),
            Lifetime.RESIDENT,
            ("a.com",),
            {
                "evict_remote": False,
                "keep_remote": False,
                # Started as the installed app: it gets that app's storage.
                "installed": manager.js_installed.get("demo"),
            },
        )
    ]

    # The Space changed: an update takes what it serves now.
    site.files["robot.js"] = ROBOT_V2.encode()

    async def resolve(space_id: str) -> Optional[AppInfo]:
        assert space_id == "someone/demo"
        return _space(sha="b" * 40)

    monkeypatch.setattr(hf_space, "get_installable_app_info", resolve)
    await manager.update_app("demo", LOG)
    app = manager.js_installed.get("demo")
    assert app is not None
    assert (app.sha256, app.space_sha) == (_sha(ROBOT_V2), "b" * 40)
    assert not manager.js_installed.bundle_path(_sha(ROBOT_V1)).is_file()

    await manager.remove_app("demo", LOG)
    assert await manager.list_available_apps(SourceKind.INSTALLED) == []


@pytest.mark.asyncio
async def test_a_failed_update_keeps_the_installed_app(
    site: Site, manager: AppManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    site.files["reachy_mini.json"] = _manifest()
    site.files["robot.js"] = ROBOT_V1.encode()
    await manager.install_new_app(_space(), LOG)

    site.files["reachy_mini.json"] = _manifest(heap_mb=9999)

    async def resolve(space_id: str) -> AppInfo:
        return _space(sha="b" * 40)

    monkeypatch.setattr(hf_space, "get_installable_app_info", resolve)
    with pytest.raises(ValueError, match="heap_mb"):
        await manager.update_app("demo", LOG)
    app = manager.js_installed.get("demo")
    assert app is not None and app.sha256 == _sha(ROBOT_V1)


@pytest.mark.asyncio
async def test_a_browser_only_js_app_has_nothing_to_install(
    site: Site, manager: AppManager
) -> None:
    with pytest.raises(RuntimeError, match="runs only in the browser"):
        await manager.install_new_app(_space(), LOG)
    assert manager.js_installed.list_apps() == []


@pytest.mark.asyncio
async def test_js_and_python_apps_cannot_share_a_name(
    site: Site, manager: AppManager
) -> None:
    site.files["reachy_mini.json"] = _manifest()
    site.files["robot.js"] = ROBOT_V1.encode()

    manager.python_apps.append(  # type: ignore[attr-defined]
        AppInfo(name="demo", source_kind=SourceKind.INSTALLED)
    )
    with pytest.raises(RuntimeError, match="Python app named 'demo'"):
        await manager.install_new_app(_space(), LOG)

    manager.python_apps.clear()  # type: ignore[attr-defined]
    await manager.install_new_app(_space(), LOG)
    python_space = AppInfo(
        name="demo",
        source_kind=SourceKind.HF_SPACE,
        extra={"id": "other/demo", "tags": ["reachy_mini_python_app"]},
    )
    with pytest.raises(RuntimeError, match="JS app named 'demo'"):
        await manager.install_new_app(python_space, LOG)


@pytest.mark.asyncio
async def test_a_js_app_is_not_replaced_by_another_spaces_app_of_that_name(
    site: Site, manager: AppManager
) -> None:
    site.files["reachy_mini.json"] = _manifest()
    site.files["robot.js"] = ROBOT_V1.encode()
    await manager.install_new_app(_space(), LOG)

    impostor = _space(id="impostor/demo")
    with pytest.raises(RuntimeError, match="already installed from someone/demo"):
        await manager.install_new_app(impostor, LOG)
    installed = manager.js_installed.get("demo")
    assert installed is not None and installed.space_id == "someone/demo"
    # Reinstalling from the same Space (any case) is an update.
    await manager.install_new_app(_space(id="SomeOne/demo"), LOG)


# ------------------------------------------------------------- the relay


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


async def _wait_job(events: list[dict[str, Any]], job_id: str) -> dict[str, Any]:
    for _ in range(500):
        for e in events:
            if e["params"]["job_id"] == job_id and e["params"]["final"]:
                return e["params"]
        await asyncio.sleep(0.01)
    raise AssertionError("job never finished")


@pytest.mark.asyncio
async def test_relay_installs_checks_and_removes_a_js_space(
    site: Site, manager: AppManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    site.files["reachy_mini.json"] = _manifest(net=["api.example.com"])
    site.files["robot.js"] = ROBOT_V1.encode()

    async def resolve(space_id: str) -> Optional[AppInfo]:
        return _space() if space_id == "someone/demo" else None

    async def latest_sha(space_id: str, token: Any = None) -> tuple[str, None]:
        return "b" * 40, None

    monkeypatch.setattr(jsonrpc_relay, "get_installable_app_info", resolve)
    monkeypatch.setattr(app_update_checker, "get_space_latest_sha", latest_sha)
    monkeypatch.setattr(
        jsonrpc_relay.startup_app_config, "get_startup_app", lambda: None
    )
    events: list[dict[str, Any]] = []
    relay = JsonRpcRelay(manager, lambda s: events.append(json.loads(s)))

    job = await _rpc(relay, "apps.install_space", {"space_id": "someone/demo"})
    assert job["result"]["name"] == "demo"
    done = await _wait_job(events, job["result"]["job_id"])
    assert done["status"] == "done"
    assert any("sha256" in (e["params"]["line"] or "") for e in events)

    listed = (await _rpc(relay, "apps.list_installed", {}))["result"]["apps"]
    assert listed == [
        {
            "name": "demo",
            "description": "A demo",
            "url": "https://huggingface.co/spaces/someone/demo",
            "space_id": "someone/demo",
            "title": "Demo",
            "emoji": "🤖",
            "private": False,
            "custom_app_url": None,
            "custom_app_lan_url": None,
            "kind": "js",
            "robot": {
                "entry": "robot.js",
                "lifetime": "session",
                "net": ["api.example.com"],
                "datasets": [],
                "media": [],
                "heap_mb": 192,
            },
            "sha256": _sha(ROBOT_V1),
        }
    ]

    check = (await _rpc(relay, "apps.check_update", {"name": "demo"}))["result"]
    assert check["installed"] and check["checkable"]
    assert check["update_available"] and check["version"] == "aaaaaaa"

    job = await _rpc(relay, "apps.remove", {"name": "demo"})
    assert (await _wait_job(events, job["result"]["job_id"]))["status"] == "done"
    assert manager.js_installed.list_apps() == []


@pytest.mark.asyncio
@pytest.mark.parametrize("lifetime, stopped", [("session", True), ("resident", False)])
async def test_an_installed_app_started_by_a_client_lives_as_its_manifest_says(
    site: Site,
    manager: AppManager,
    monkeypatch: pytest.MonkeyPatch,
    lifetime: str,
    stopped: bool,
) -> None:
    site.files["reachy_mini.json"] = _manifest(lifetime=lifetime)
    site.files["robot.js"] = ROBOT_V1.encode()
    await manager.install_new_app(_space(), LOG)

    stops: list[str] = []

    async def start_js_app(name: str, sha: str, manifest: Any, **_: Any) -> Any:
        info = AppInfo(
            name=name,
            source_kind=SourceKind.JS_BUNDLE,
            extra={"sha256": sha, "manifest": manifest.to_dict()},
        )
        status = SimpleNamespace(state="running", error=None, info=info)
        manager.current_app = SimpleNamespace(status=status)  # type: ignore[assignment]
        return status

    async def stop_current_app() -> None:
        stops.append(manager.current_app.status.info.name)  # type: ignore[union-attr]
        manager.current_app = None

    monkeypatch.setattr(manager, "start_js_app", start_js_app)
    monkeypatch.setattr(manager, "stop_current_app", stop_current_app)
    monkeypatch.setattr(
        manager, "is_app_running", lambda: manager.current_app is not None
    )
    monkeypatch.setattr(jsonrpc_relay, "SESSION_GRACE_S", 0.05)
    relay = JsonRpcRelay(manager, lambda _: None)

    reply = await _rpc(relay, "apps.start", {"name": "demo"}, "p1")
    assert reply["result"]["state"] == "running"
    relay.peer_closed("p1")
    await asyncio.sleep(0.2)
    assert stops == (["demo"] if stopped else [])


# ------------------------------------------------------- the real runtime


@pytest.mark.asyncio
async def test_real_runtime_runs_an_installed_app(
    site: Site, manager: AppManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    from reachy_mini.apps import js_runtime
    from reachy_mini.apps.js_runtime import JsRuntimeUnavailable

    try:
        js_runtime.find_deno()
    except JsRuntimeUnavailable:
        pytest.skip("Deno not installed (reachy_mini[js-apps])")
    from test_js_apps import FakeBackend

    site.files["reachy_mini.json"] = _manifest(entry="probe.js", lifetime="resident")
    site.files["probe.js"] = (FIXTURES / "probe.js").read_bytes()
    await manager.install_new_app(_space(name="probe"), LOG)

    backend = FakeBackend()
    link = AppLinkServer(lambda: backend)
    manager.daemon = SimpleNamespace(  # type: ignore[assignment]
        robot_app_lock=RobotAppLock(), backend=None, app_link=link
    )
    try:
        await manager.start_app("probe", evict_remote=False)
        url = manager.get_running_app_url()
        assert url is not None
        from websockets.asyncio.client import connect

        async with connect(url.replace("http://", "ws://") + "rpc") as ws:
            await ws.send(
                json.dumps({"jsonrpc": "2.0", "id": 1, "method": "app.$snapshot"})
            )
            while True:
                msg = json.loads(await asyncio.wait_for(ws.recv(), 15))
                if msg.get("id") == 1:
                    break
        assert msg["result"]["app"] == "probe"
    finally:
        if manager.is_app_running():
            await manager.stop_current_app(timeout=5)
        await link.stop()


@pytest.mark.asyncio
async def test_real_runtime_installed_apps_keep_their_own_storage(
    site: Site, manager: AppManager, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from reachy_mini.apps import js_runtime
    from reachy_mini.apps.js_runtime import JsRuntimeUnavailable

    try:
        js_runtime.find_deno()
    except JsRuntimeUnavailable:
        pytest.skip("Deno not installed (reachy_mini[js-apps])")
    from test_js_apps import STORAGE_MODULE, FakeBackend, _call

    site.files["reachy_mini.json"] = _manifest(lifetime="resident")
    site.files["robot.js"] = STORAGE_MODULE.encode()
    await manager.install_new_app(_space(name="a"), LOG)
    await manager.install_new_app(_space(name="b"), LOG)

    link = AppLinkServer(lambda: FakeBackend())
    manager.daemon = SimpleNamespace(  # type: ignore[assignment]
        robot_app_lock=RobotAppLock(), backend=None, app_link=link
    )

    async def run(name: str, method: str, params: dict[str, Any]) -> Any:
        await manager.start_app(name, evict_remote=False)
        try:
            return (await _call(manager, method, params))["result"]
        finally:
            await manager.stop_current_app(timeout=5)

    try:
        assert await run("a", "app.put", {"k": "key", "v": "a's"})
        # Same app, new process: still there.
        assert await run("a", "app.get", {"k": "key"}) == "a's"
        # A daemon update moves the runtime (new venv): the data stays.
        moved = tmp_path / "new-venv" / "runtime.js"
        moved.parent.mkdir()
        moved.write_bytes(js_runtime.RUNTIME_SCRIPT.read_bytes())
        monkeypatch.setattr(js_runtime, "RUNTIME_SCRIPT", moved)
        assert await run("a", "app.get", {"k": "key"}) == "a's"
        # Same bundle, another app: its own, empty storage.
        assert await run("b", "app.get", {"k": "key"}) is None
        await manager.remove_app("a", LOG)
        await manager.install_new_app(_space(name="a"), LOG)
        assert await run("a", "app.get", {"k": "key"}) is None
    finally:
        await link.stop()
