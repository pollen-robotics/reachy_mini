"""Installing a JS app: its robot module and page, fetched from the Space's site.

A local HTTP server stands in for the Space's served site; everything else is
the real code: fetch, store, AppManager, relay jobs, and (when Deno is
installed) the real runtime running the installed module.
"""

import asyncio
import hashlib
import json
import logging
import socket
from pathlib import Path
from types import SimpleNamespace
from typing import Any, AsyncIterator, Iterator, Optional

import aiohttp
import pytest
import pytest_asyncio
from aiohttp import web

from reachy_mini.apps import AppInfo, SourceKind, js_installed
from reachy_mini.apps import manager as manager_module
from reachy_mini.apps.js_installed import InstalledJsApp, InstalledJsApps
from reachy_mini.apps.js_manifest import Lifetime, parse_manifest, parse_site
from reachy_mini.apps.js_sites import SiteServers
from reachy_mini.apps.manager import AppManager
from reachy_mini.apps.sources import app_update_checker, hf_space, js_space
from reachy_mini.daemon import jsonrpc_relay
from reachy_mini.daemon.app.startup_app import apply_startup_app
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


async def _fetch_robot(space_id: str, sdk: str) -> js_space.RobotModule:
    """The robot part of an install: the manifest, then the code it names."""
    doc = await js_space.fetch_manifest(space_id, sdk)
    return await js_space.fetch_robot_code(space_id, sdk, parse_manifest(doc))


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

    module = await _fetch_robot("someone/demo", "static")

    assert module.code == ROBOT_V1
    assert module.sha256 == _sha(ROBOT_V1)
    assert module.manifest.entry == "dist/robot.js"
    assert module.manifest.net == ("a.com",)


@pytest.mark.parametrize("spa_fallback", [False, True])
@pytest.mark.asyncio
async def test_a_space_without_manifest_has_nothing_to_install(
    site: Site, spa_fallback: bool
) -> None:
    site.spa_fallback = spa_fallback
    with pytest.raises(js_space.NoManifest):
        await js_space.fetch_manifest("someone/demo", "static")


@pytest.mark.asyncio
async def test_a_page_served_for_the_entry_is_not_the_entry(site: Site) -> None:
    site.spa_fallback = True
    site.files["reachy_mini.json"] = _manifest()
    with pytest.raises(ValueError, match="does not serve"):
        await _fetch_robot("someone/demo", "static")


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
        await _fetch_robot("someone/demo", "static")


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


def _page(files: dict[str, bytes]) -> dict[str, Any]:
    """A manifest's ``site`` section, as the SDK's Vite plugin writes it."""
    return {
        "files": [
            {"path": p, "sha256": hashlib.sha256(b).hexdigest(), "size": len(b)}
            for p, b in files.items()
        ]
    }


def _page_app(store: InstalledJsApps, name: str, body: bytes) -> InstalledJsApp:
    site = parse_site({"manifest_version": 1, "site": _page({"index.html": body})})
    assert site is not None
    staged = store.stage_site()
    (staged / "index.html").write_bytes(body)
    app = InstalledJsApp(
        name=name,
        space_id=f"someone/{name}",
        space_sha=None,
        sha256=None,
        manifest={"manifest_version": 1, "site": site.to_dict()},
        site=site.site_id,
        port=store.reserve_port(name),
    )
    store.save(app, None, staged)
    return app


@pytest.mark.parametrize(
    "section, match",
    [
        ({}, "'files' list"),
        ({"files": []}, "no index.html"),
        (_page({"index.html": b"", "../up": b""}), "invalid site path"),
        (_page({"index.html": b"", ".env": b""}), "invalid site path"),
        (_page({"index.html": b"", "assets/": b""}), "invalid site path"),
        (
            {"files": [{"path": "index.html", "sha256": "x", "size": 0}]},
            "invalid sha256",
        ),
        (
            {"files": [{"path": "index.html", "sha256": "0" * 64, "size": -1}]},
            "invalid size",
        ),
        (
            {"files": _page({"index.html": b""})["files"] * 2},
            "listed twice",
        ),
        (
            {"files": [{**_page({"index.html": b""})["files"][0], "source": "../x"}]},
            "invalid source",
        ),
    ],
)
def test_a_site_section_is_checked(section: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        parse_site({"manifest_version": 1, "site": section})


def test_a_page_is_the_same_site_in_any_order() -> None:
    files = {"index.html": b"i", "a.js": b"a"}
    one = parse_site({"manifest_version": 1, "site": _page(files)})
    other = _page(files)
    other["files"].reverse()
    two = parse_site({"manifest_version": 1, "site": other})
    assert one is not None and two is not None and one.site_id == two.site_id


def test_store_keeps_pages_each_on_its_own_port(tmp_path: Path) -> None:
    first = js_installed.FIRST_SITE_PORT
    store = InstalledJsApps(tmp_path)
    a = _page_app(store, "a", b"a")
    b = _page_app(store, "b", b"b")
    assert (a.port, b.port) == (first, first + 1)
    assert store.site_dir(a.site or "").joinpath("index.html").read_bytes() == b"a"
    # Its own port, kept across updates (a bookmark keeps working).
    assert store.reserve_port("b") == first + 1
    assert store.remove("a")
    # Never handed out again: browsers keep a removed app's storage by origin.
    assert store.reserve_port("c") == first + 2
    assert InstalledJsApps(tmp_path).reserve_port("d") == first + 3
    # What the daemon's guard counts as an app's page: a removed one's too.
    assert js_installed.page_ports(tmp_path) == range(first, first + 4)
    assert js_installed.page_ports(tmp_path / "none") == range(first, first)


def test_an_install_without_a_ports_file_gets_one(tmp_path: Path) -> None:
    store = InstalledJsApps(tmp_path)
    a = _page_app(store, "a", b"a")
    (tmp_path / "ports.json").unlink()
    assert js_installed.page_ports(tmp_path) == range(a.port or 0, a.port or 0)
    # Its next update records its port, which the guard then knows.
    assert store.reserve_port("a") == a.port
    assert a.port in js_installed.page_ports(tmp_path)


def test_a_download_survives_other_installs_and_removals(tmp_path: Path) -> None:
    store = InstalledJsApps(tmp_path)
    staged = store.stage_site()
    (staged / "index.html").write_bytes(b"in flight")
    _page_app(store, "a", b"a")
    assert store.remove("a")
    assert (staged / "index.html").is_file()
    assert list((tmp_path / "sites").iterdir()) == []
    # What a daemon that died mid-download left, discarded at startup.
    store.discard_staged()
    assert not staged.exists()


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
async def test_a_space_built_without_the_plugin_has_nothing_to_install(
    site: Site, manager: AppManager
) -> None:
    with pytest.raises(RuntimeError, match="Vite plugin"):
        await manager.install_new_app(_space(), LOG)
    # A manifest with neither a robot module nor a page.
    site.files["reachy_mini.json"] = b'{"manifest_version": 1}'
    with pytest.raises(RuntimeError, match="Vite plugin"):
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


# -------------------------------------------------------------- the page

INDEX = b"<!doctype html><script type=module src=/assets/app.js></script>"
APP_JS = b"console.log('hi')"


def _serve_page(
    site: Site, files: dict[str, bytes], robot: Optional[dict[str, Any]] = None
) -> None:
    doc: dict[str, Any] = {"manifest_version": 1, "site": _page(files)}
    if robot is not None:
        doc["robot"] = robot
    site.files["reachy_mini.json"] = json.dumps(doc).encode()
    site.files.update(files)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port: int = s.getsockname()[1]
        return port


@pytest.fixture
def pages(manager: AppManager, monkeypatch: pytest.MonkeyPatch) -> Iterator[AppManager]:
    """The manager, serving installed pages on loopback."""
    monkeypatch.setattr(js_installed, "FIRST_SITE_PORT", _free_port())
    manager.js_pages = SiteServers("127.0.0.1", daemon_port=8000)
    yield manager
    manager.js_pages.stop_all()


async def _get(url: str, **headers: str) -> tuple[int, dict[str, str], bytes]:
    async with aiohttp.ClientSession() as http:
        async with http.get(url, headers=headers) as r:
            return r.status, dict(r.headers), await r.read()


@pytest.mark.asyncio
async def test_fetch_site_checks_every_file(site: Site, tmp_path: Path) -> None:
    _serve_page(site, {"index.html": INDEX, "assets/app.js": APP_JS})
    page = parse_site(json.loads(site.files["reachy_mini.json"]))  # type: ignore[arg-type]
    assert page is not None

    await js_space.fetch_site("someone/demo", "static", page, tmp_path / "ok")
    assert (tmp_path / "ok" / "assets" / "app.js").read_bytes() == APP_JS

    site.files["assets/app.js"] = b"tampered"
    with pytest.raises(ValueError, match="not the file"):
        await js_space.fetch_site("someone/demo", "static", page, tmp_path / "bad")
    del site.files["assets/app.js"]
    with pytest.raises(ValueError, match="does not serve"):
        await js_space.fetch_site("someone/demo", "static", page, tmp_path / "bad")


@pytest.mark.asyncio
async def test_the_robot_serves_an_installed_page(
    site: Site, pages: AppManager
) -> None:
    _serve_page(site, {"index.html": INDEX, "assets/app.js": APP_JS})
    await pages.install_new_app(_space(), LOG)

    app = pages.js_installed.get("demo")
    assert app is not None and app.sha256 is None
    base = f"http://127.0.0.1:{app.port}/"
    info = (await pages.list_available_apps(SourceKind.INSTALLED))[0]
    assert info.extra["custom_app_url"] == base

    status, headers, body = await _get(base)
    assert (status, body) == (200, INDEX)
    assert headers["Content-Type"].startswith("text/html")
    assert headers["Cache-Control"] == "no-cache"
    status, headers, body = await _get(base + "assets/app.js")
    assert (status, body, headers["Content-Type"]) == (200, APP_JS, "text/javascript")
    # Only the files the manifest lists, which the install checked.
    assert (await _get(base + "reachy_mini.json"))[0] == 404
    # Where the page finds the daemon, with no HF account or relay.
    status, _, body = await _get(base + "__reachy_mini__/lan.json")
    assert json.loads(body) == {
        "app": "demo",
        "client": "ws://127.0.0.1:8000/ws/client",
    }
    # A DNS-rebinding page arrives under its own name.
    assert (await _get(base, Host="evil.example"))[0] == 421

    # A page only: nothing to run on the robot.
    with pytest.raises(RuntimeError, match="page only"):
        await pages.start_app("demo")

    # Malformed Host header: refused, not a crash.
    assert (await _get(base, Host="[::1"))[0] == 400

    # Advertised only where it is served; a restarted daemon serves it again.
    pages.js_pages.stop_all()
    info = (await pages.list_available_apps(SourceKind.INSTALLED))[0]
    assert info.extra["custom_app_url"] is None
    await pages.serve_js_pages()
    assert (await _get(base))[0] == 200

    await pages.remove_app("demo", LOG)
    assert pages.js_pages.serving() == []
    with pytest.raises(aiohttp.ClientConnectionError):
        await _get(base)


@pytest.mark.asyncio
async def test_html_comes_from_its_unaltered_copy(
    site: Site, pages: AppManager
) -> None:
    doc: dict[str, Any] = {"manifest_version": 1, "site": _page({"index.html": INDEX})}
    doc["site"]["files"][0]["source"] = "index.html.raw"
    site.files["reachy_mini.json"] = json.dumps(doc).encode()
    # What HF serves of every HTML page: with its own script injected.
    site.files["index.html"] = b"<script>window.huggingface={}</script>" + INDEX
    site.files["index.html.raw"] = INDEX

    await pages.install_new_app(_space(), LOG)

    app = pages.js_installed.get("demo")
    assert app is not None
    base = f"http://127.0.0.1:{app.port}/"
    assert (await _get(base))[2] == INDEX
    # The copy is how the page is fetched, not part of it.
    assert (await _get(base + "index.html.raw"))[0] == 404


@pytest.mark.asyncio
async def test_a_page_only_app_cannot_be_the_startup_app(
    site: Site, pages: AppManager
) -> None:
    _serve_page(site, {"index.html": INDEX})
    await pages.install_new_app(_space(), LOG)
    daemon = SimpleNamespace(startup_app_lock=asyncio.Lock())
    with pytest.raises(ValueError, match="page only"):
        await apply_startup_app(pages, daemon, "demo", ["boot"])  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_an_update_replaces_the_page_on_the_same_port(
    site: Site, pages: AppManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    robot = {"lifetime": "resident"}
    _serve_page(site, {"index.html": b"v1"}, robot=robot)
    site.files["robot.js"] = ROBOT_V1.encode()
    await pages.install_new_app(_space(), LOG)
    first = pages.js_installed.get("demo")
    assert first is not None and first.sha256 == _sha(ROBOT_V1) and first.site

    async def resolve(space_id: str) -> AppInfo:
        return _space(sha="b" * 40)

    monkeypatch.setattr(hf_space, "get_installable_app_info", resolve)
    # The same page is not downloaded again.
    del site.files["index.html"]
    await pages.update_app("demo", LOG)

    _serve_page(site, {"index.html": b"v2"}, robot=robot)
    await pages.update_app("demo", LOG)
    app = pages.js_installed.get("demo")
    assert app is not None and app.port == first.port and app.site != first.site
    assert (await _get(f"http://127.0.0.1:{app.port}/"))[2] == b"v2"
    sites = pages.js_installed.root / "sites"
    assert [d.name for d in sites.iterdir()] == [app.site]


@pytest.mark.asyncio
async def test_a_page_unlike_its_manifest_is_not_installed(
    site: Site, pages: AppManager
) -> None:
    _serve_page(site, {"index.html": INDEX, "assets/app.js": APP_JS})
    site.files["assets/app.js"] = b"tampered"
    with pytest.raises(ValueError, match="not the file"):
        await pages.install_new_app(_space(), LOG)
    assert pages.js_installed.list_apps() == []
    root = pages.js_installed.root
    assert not (root / "sites").exists()
    assert list((root / "staging").iterdir()) == []
    assert pages.js_pages.serving() == []
