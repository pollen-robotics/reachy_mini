"""Daemon-side JSON-RPC relay: the one control surface for apps over WebRTC/WS.

Incoming JSON-RPC frames from any client transport (WebRTC DataChannel,
``/ws/sdk``) are routed here by namespace:

* ``apps.*`` — handled locally against the :class:`AppManager`: lifecycle of
  the single running app (start / stop / restart / status), the installed
  set (list / install / remove / update, as background jobs whose progress is
  pushed as ``apps.job_progress`` notifications; check_update reports the
  installed version, whether the Hub has a newer one, and a running update)
  and the startup app the robot starts on its own, with its triggers (boot,
  antenna touch). Installing a JS app's Space keeps its robot module on the
  robot; it is then started, listed, updated and removed by name like a Python
  app. This *is* the "apps API" exposed over WebRTC, for clients that can't
  reach the LAN-only REST API.
* ``nfc.*`` — handled locally against the optional NFC reader, like the
  ``/api/nfc`` routes except ``dump``, which stays LAN-only.
* anything else (e.g. ``conversation.*``) — relayed to the running app's
  ``/rpc`` WebSocket. The relay holds one persistent connection to that
  endpoint, which doubles as the daemon's subscription to the app's event
  stream: notifications the app pushes are re-broadcast to every connected
  client.

The relay runs on the daemon's main asyncio loop (where the AppManager and the
app WS client live); transports schedule :meth:`handle` onto it.

A robot module whose manifest says ``"lifetime": "session"`` lives as long as
someone uses it: the relay counts the peers attached to it (the one that
started it, and any that call ``app.*`` on it) and stops it
:data:`SESSION_GRACE_S` after the last one disconnects, unless one comes back.
"""

from __future__ import annotations

import asyncio
import json
import logging
from importlib.metadata import Distribution, distributions
from typing import TYPE_CHECKING, Any, Callable, Optional
from urllib.parse import urlparse

from pydantic import ValidationError
from websockets.asyncio.client import ClientConnection, connect

from reachy_mini.apps import AppInfo, SourceKind
from reachy_mini.apps.js_manifest import Lifetime, parse_manifest
from reachy_mini.apps.manager import AppManager, AppState, RunningApp
from reachy_mini.apps.sources import app_update_checker, local_common_venv
from reachy_mini.apps.sources.hf_space import get_installable_app_info
from reachy_mini.daemon import nfc_switch, startup_app_config
from reachy_mini.daemon.app import bg_job_register
from reachy_mini.daemon.app.startup_app import (
    CONVERSATION_APP_NAME,
    apply_startup_app,
    default_to_conversation_app,
    ensure_startup_app_installed,
    forget_startup_app,
)
from reachy_mini.daemon.utils import get_ip_address
from reachy_mini.io.jsonrpc import (
    JsonRpcError,
    RpcErrorResponse,
    RpcRequest,
    RpcSuccess,
    error_from_exc,
    make_error,
    make_notification,
    make_result,
    parse_inbound,
    parse_request,
)
from reachy_mini.nfc import (
    NfcEnableRequest,
    NfcEraseRequest,
    NfcReader,
    NfcWriteRequest,
)

if TYPE_CHECKING:
    from reachy_mini.daemon.daemon import Daemon

Reply = Callable[[dict[str, Any]], None]

_CONNECT_TIMEOUT_S = 5.0

# Notification pushed for every line / the end of an install, remove or update
# job: {job_id, command, status, line, final}.
JOB_PROGRESS_METHOD = "apps.job_progress"

# How long a session-lifetime robot module outlives its last client: enough
# for a phone to reconnect after a network switch or a backgrounded tab.
SESSION_GRACE_S = 15.0


class JsonRpcRelay:
    """Routes JSON-RPC control frames to the daemon or the running app."""

    def __init__(
        self,
        app_manager: AppManager,
        broadcast: Callable[[str], None],
        logger: Optional[logging.Logger] = None,
        nfc_reader: "NfcReader | None" = None,
        daemon: Optional["Daemon"] = None,
    ) -> None:
        """Create the relay.

        Args:
            app_manager: source of app lifecycle + the running app URL.
            broadcast: sends a JSON string to *every* connected client (the
                backend's ``broadcast_to_all_clients``). Used to fan app
                notifications out.
            logger: optional logger.
            nfc_reader: the NFC reader, or None when the daemon runs without
                one (``--no-nfc``).
            daemon: owner of the startup-app watcher, for ``apps.set_startup``.

        """
        self._apps = app_manager
        self._nfc = nfc_reader
        self._broadcast = broadcast
        self._daemon = daemon
        self.logger = logger or logging.getLogger("reachy_mini.jsonrpc_relay")

        self._app_ws: Optional[ClientConnection] = None
        self._app_ws_lock = asyncio.Lock()
        self._reader_task: Optional[asyncio.Task[None]] = None
        # relay-assigned id -> caller reply callback, for correlating app replies,
        # plus the caller's original id to restore on the way back.
        self._pending: dict[str, Reply] = {}
        self._pending_original_id: dict[str, Any] = {}
        self._counter = 0
        # Legacy `apps.install` calls running inline (outside the job register).
        self._inline_installs = 0
        # App behind each install/remove/update job this relay started, so
        # apps.start can refuse an app whose files are being changed.
        self._job_apps: dict[str, str] = {}
        # apps.update: the job updating each app, and the last failure.
        self._update_jobs: dict[str, str] = {}
        self._update_errors: dict[str, str] = {}
        # Serializes job starts (check -> stop/lookup -> re-check -> register).
        # Each frame is its own coroutine, so without it a double tap passes
        # the checks twice while the first one awaits.
        self._job_start_lock = asyncio.Lock()
        # Session-lifetime robot module: the app instance it applies to, the
        # peers attached to it, and the pending stop once none is left.
        self._session_app: Optional[RunningApp] = None
        self._session_peers: set[str] = set()
        self._session_stop: Optional[asyncio.Task[None]] = None

    # -- entry point -------------------------------------------------------

    async def handle(
        self, raw: str, reply: Reply, peer_id: Optional[str] = None
    ) -> None:
        """Route one incoming frame; ``reply`` sends a response to its sender.

        ``peer_id`` identifies the sender's WebRTC session, when it has one.
        """
        try:
            req = parse_request(raw)
        except JsonRpcError as e:
            reply(error_from_exc(None, e))
            return

        try:
            if req.namespace == "apps":
                await self._handle_apps(req, reply, peer_id)
            elif req.namespace == "nfc":
                await self._handle_nfc(req, reply)
            else:
                if req.namespace == "app" and peer_id is not None:
                    self._attach_session_peer(peer_id)
                await self._relay_to_app(req, reply)
        except JsonRpcError as e:
            if not req.is_notification:
                reply(error_from_exc(req.id, e))
        except Exception as e:  # noqa: BLE001 - surface every failure to the caller
            self.logger.warning("relay error on %s: %s", req.method, e)
            if not req.is_notification:
                reply(error_from_exc(req.id, e))

    async def aclose(self) -> None:
        """Close the app connection and fail any pending calls."""
        self._clear_session()
        await self._drop_app_ws()

    def peer_closed(self, peer_id: str) -> None:
        """Forget a WebRTC peer that went away (call on the relay's loop)."""
        if not self._session_tracks_running_app():
            self._clear_session()
            return
        self._session_peers.discard(peer_id)
        if self._session_peers or self._session_stop is not None:
            return
        app = self._session_app
        assert app is not None
        self.logger.info(
            "last client of %s left; stopping it in %.0f s unless one returns",
            app.status.info.name,
            SESSION_GRACE_S,
        )
        self._session_stop = asyncio.create_task(self._stop_session_app(app))

    # -- session-lifetime robot modules -------------------------------------

    def _session_tracks_running_app(self) -> bool:
        app = self._session_app
        return app is not None and app is self._apps.current_app

    def _attach_session_peer(self, peer_id: str) -> None:
        if not self._session_tracks_running_app():
            return
        self._session_peers.add(peer_id)
        if self._session_stop is not None:
            self._session_stop.cancel()
            self._session_stop = None

    def _follow_session(self, peer_id: Optional[str]) -> None:
        """Tie the app just started to ``peer_id`` if its manifest says so."""
        self._clear_session()
        app = self._apps.current_app
        if app is None or peer_id is None:
            return
        info = app.status.info
        if info.source_kind != SourceKind.JS_BUNDLE:
            return
        if parse_manifest(info.extra["manifest"]).lifetime is Lifetime.SESSION:
            self._session_app = app
            self._session_peers = {peer_id}

    def _clear_session(self) -> None:
        if self._session_stop is not None:
            self._session_stop.cancel()
        self._session_app = None
        self._session_peers = set()
        self._session_stop = None

    async def _stop_session_app(self, app: RunningApp) -> None:
        await asyncio.sleep(SESSION_GRACE_S)
        self._session_stop = None
        if app is not self._apps.current_app or self._session_peers:
            return
        self._clear_session()
        if not self._apps.is_app_running():
            return
        self.logger.info("stopping %s: no client left", app.status.info.name)
        try:
            await self._apps.stop_current_app()
        except RuntimeError as e:
            # Already stopping (another client asked meanwhile).
            self.logger.info("session stop of %s: %s", app.status.info.name, e)

    # -- apps.* (daemon-local) --------------------------------------------

    def _lan_host(self) -> str | None:
        """Return the robot's Wi-Fi address, or None off a wireless robot.

        Read on each call rather than from the daemon status: the address
        can change under a running daemon (DHCP renewal, roaming).
        """
        if self._daemon is None or not self._daemon.wireless_version:
            return None
        return get_ip_address()

    async def _handle_apps(
        self, req: RpcRequest, reply: Reply, peer_id: Optional[str] = None
    ) -> None:
        verb = req.method.split(".", 1)[1] if "." in req.method else ""
        if verb == "start":
            name = req.params.get("name")
            if not isinstance(name, str) or not name:
                raise JsonRpcError(
                    "apps.start requires a 'name'", reason="invalid_params", code=-32602
                )
            if self._app_has_active_job(name):
                # Its files are being installed, removed or updated.
                raise JsonRpcError(
                    f"{name!r} is being installed or updated", reason="busy"
                )
            try:
                # keep_remote: the requester is this connected client that will
                # drive the app; don't evict its own WebRTC/DataChannel session.
                status = await self._apps.start_app(name, keep_remote=True)
            except RuntimeError as e:
                # start_app raises when an app already holds the robot slot.
                raise JsonRpcError(str(e), reason="already_running") from e
            # An installed JS app may be a session one.
            self._follow_session(peer_id)
            result: Any = _status_dict(status)
        elif verb == "stop":
            try:
                await self._apps.stop_current_app()
            except RuntimeError as e:
                # stop_current_app raises when nothing is running.
                raise JsonRpcError(str(e), reason="not_running") from e
            result = {"stopped": True}
        elif verb == "restart":
            if not self._apps.is_app_running():
                raise JsonRpcError("No app is currently running", reason="not_running")
            session = self._session_tracks_running_app()
            try:
                status = await self._apps.restart_current_app(keep_remote=True)
            except RuntimeError as e:
                # The stop went through but the start did not (another client
                # took the slot meanwhile): the app is now stopped.
                raise JsonRpcError(str(e), reason="already_running") from e
            if session:
                # Same module, new process: its clients stay attached.
                self._session_app = self._apps.current_app
            result = _status_dict(status)
        elif verb == "list_installed":
            installed = await self._apps.list_available_apps(SourceKind.INSTALLED)
            lan_host = self._lan_host()
            result = {"apps": [_installed_dict(a, lan_host) for a in installed]}
        elif verb == "install_space":
            space_id = _required_str(req, "space_id")
            async with self._job_start_lock:
                result = await self._start_install_job(space_id)
        elif verb == "remove":
            name = _required_str(req, "name")
            async with self._job_start_lock:
                result = await self._start_remove_job(name)
        elif verb == "check_update":
            result = await self._check_update(_required_str(req, "name"))
        elif verb == "update":
            name = _required_str(req, "name")
            async with self._job_start_lock:
                result = await self._start_update(name)
        elif verb == "job_status":
            job_id = _required_str(req, "job_id")
            try:
                info = bg_job_register.get_info(job_id)
            except ValueError as e:
                raise JsonRpcError(str(e), reason="unknown_job") from e
            result = {"job_id": job_id, **_job_dict(info)}
        elif verb == "install":
            self._ensure_no_active_job()
            name = req.params.get("name")
            if not isinstance(name, str) or not name:
                raise JsonRpcError(
                    "apps.install requires a 'name'",
                    reason="invalid_params",
                    code=-32602,
                )
            # Install-if-missing from the HF catalog (no-op when already
            # installed). Can take minutes on a first install — callers
            # should use a generous timeout. Runs as its own task, so
            # other RPCs (apps.status polling, ...) keep answering.
            self._inline_installs += 1
            try:
                # Only a real install of it gets the default, not a no-op.
                was_installed = name == CONVERSATION_APP_NAME and any(
                    a.name == name
                    for a in await self._apps.list_available_apps(SourceKind.INSTALLED)
                )
                installed_ok = await ensure_startup_app_installed(self._apps, name)
            finally:
                self._inline_installs -= 1
            if not installed_ok:
                raise JsonRpcError(
                    f"could not install app {name!r} (not in the catalog, "
                    "or the install failed — see the daemon logs)",
                    reason="install_failed",
                )
            if (
                name == CONVERSATION_APP_NAME
                and not was_installed
                and self._daemon is not None
                and self._daemon.wireless_version
            ):
                # The first conversation installs it: the antennas start the
                # next one, without waiting for a reboot.
                await default_to_conversation_app(self._apps, self._daemon)
            result = {"installed": True}
        elif verb == "status":
            result = self._current_status_dict()
        elif verb == "get_startup":
            result = {
                "name": startup_app_config.get_startup_app(),
                "triggers": startup_app_config.get_startup_app_triggers(),
            }
        elif verb == "set_startup":
            result = await self._set_startup(req)
        else:
            raise JsonRpcError(
                f"unknown method: {req.method}",
                reason="method_not_found",
                code=-32601,
            )
        if not req.is_notification:
            reply(make_result(req.id, result))

    async def _start_install_job(self, space_id: str) -> dict[str, Any]:
        if space_id.count("/") != 1 or not all(space_id.split("/")):
            raise JsonRpcError(
                "space_id must look like 'owner/repo'",
                reason="invalid_params",
                code=-32602,
            )
        self._ensure_no_active_job()
        app = await get_installable_app_info(space_id)
        if app is None:
            raise JsonRpcError(
                f"{space_id!r} is not a reachable Reachy Mini app",
                reason="not_found",
            )
        # Reinstalling would swap the files under a live process; refuse like
        # remove and update do (and clear a crashed one).
        await self._ensure_not_running(app.name)
        # Again: another install may have started during the awaits above.
        self._ensure_no_active_job()
        job_id = bg_job_register.run_command(
            "install", self._apps.install_new_app, app, on_event=self._on_job_event
        )
        self._job_apps[job_id] = app.name
        _invalidate_rest_update_cache()
        return {"job_id": job_id, "name": app.name}

    async def _start_remove_job(self, name: str) -> dict[str, Any]:
        self._ensure_no_active_job()
        await self._ensure_not_running(name)
        if startup_app_config.get_startup_app() == name:
            # Clear it like the REST route, so the watcher stops trying to
            # launch (and reinstall) it. Without a daemon there is no watcher
            # to disarm; refuse rather than leave one that would.
            if self._daemon is None:
                raise JsonRpcError(
                    f"{name!r} is the startup app; unset it before removing it",
                    reason="startup_app",
                )
            await forget_startup_app(self._apps, self._daemon)
        # Again, as in update: _ensure_not_running may have awaited.
        self._ensure_no_active_job()
        job_id = bg_job_register.run_command(
            "remove", self._apps.remove_app, name, on_event=self._on_job_event
        )
        self._job_apps[job_id] = name
        _invalidate_rest_update_cache()
        return {"job_id": job_id}

    async def _set_startup(self, req: RpcRequest) -> dict[str, Any]:
        """Set (``name``) or clear (``null``) the app the robot starts on its own.

        Optional ``triggers``: what starts it, a list of
        :data:`~reachy_mini.daemon.startup_app_config.STARTUP_TRIGGERS`;
        omitted, the current choice is kept.
        """
        # The key is required: a bare {} must not silently clear it.
        name = req.params.get("name", "")
        if name is not None and (not isinstance(name, str) or not name):
            raise JsonRpcError(
                "apps.set_startup takes a 'name' or null",
                reason="invalid_params",
                code=-32602,
            )
        triggers = req.params.get("triggers")
        if triggers is not None and not (
            isinstance(triggers, list)
            and all(t in startup_app_config.STARTUP_TRIGGERS for t in triggers)
        ):
            raise JsonRpcError(
                "apps.set_startup's 'triggers' must be a list of "
                + ", ".join(startup_app_config.STARTUP_TRIGGERS),
                reason="invalid_params",
                code=-32602,
            )
        if self._daemon is None:
            raise JsonRpcError("no daemon to arm the startup app", reason="unavailable")
        try:
            await apply_startup_app(self._apps, self._daemon, name, triggers)
        except ValueError as e:
            raise JsonRpcError(str(e), reason="not_installed") from e
        return {
            "name": name,
            "triggers": startup_app_config.get_startup_app_triggers(),
        }

    # -- apps.check_update / apps.update ----------------------------------

    async def _check_update(self, name: str) -> dict[str, Any]:
        """Whether ``name`` is installed, has an update, or is being updated."""
        updating = self._update_job_active(name)
        installed = await self._apps.list_available_apps(SourceKind.INSTALLED)
        app = next((a for a in installed if a.name == name), None)
        info = None
        version = None
        if app is not None and not updating:
            # One HF API call; None when the install source can't be checked.
            info = await app_update_checker.check_app_update(
                app,
                wireless_version=self._apps.wireless_version,
                desktop_app_daemon=self._apps.desktop_app_daemon,
            )
            version = self._installed_version(name)
        return {
            "installed": app is not None,
            "version": version,
            "update_available": bool(info and info.update_available),
            # False when the source can't be checked (not from the Hub, or the
            # Hub call failed), so "no update" is not read as "up to date".
            "checkable": info is not None,
            "updating": updating,
            "error": self._update_errors.get(name),
        }

    def _installed_version(self, name: str) -> str | None:
        """Version of the distribution that provides app ``name``.

        ``name`` is the ``reachy_mini_apps`` entry-point name, which need not
        match the distribution name (a Space can ship a package named
        otherwise), so look the entry point up first. A JS app has no
        distribution: its version is the Space commit it was installed from.
        """
        js_app = self._apps.js_installed.get(name)
        if js_app is not None:
            return (js_app.space_sha or js_app.sha256 or js_app.site or "")[:7]
        site_packages = local_common_venv.get_app_site_packages(
            name, self._apps.wireless_version, self._apps.desktop_app_daemon
        )
        paths = [str(site_packages)] if site_packages else None
        dists: list[Distribution] = list(
            distributions(path=paths) if paths else distributions()
        )
        for dist in dists:
            if any(
                ep.group == "reachy_mini_apps" and ep.name == name
                for ep in dist.entry_points
            ):
                return dist.version
        match = next((d for d in dists if d.metadata["Name"] == name), None)
        return match.version if match else None

    async def _start_update(self, name: str) -> dict[str, Any]:
        """Update ``name`` as a background job; follow it with check_update.

        Runs through the job register like install/remove, so it shares their
        busy guard (no two uv runs in the apps venv) and streams its log as
        ``apps.job_progress``. The app is stopped first if it's the one
        running, since the manager refuses otherwise.
        """
        current = self._update_jobs.get(name)
        if current is not None and self._update_job_active(name):
            return {"started": False, "job_id": current}
        self._ensure_no_active_job()
        running = self._apps.current_app
        if (
            self._apps.is_app_running()
            and running is not None
            and running.status.info.name == name
        ):
            try:
                await self._apps.stop_current_app()
            except RuntimeError:
                # Already stopping (another client, the Talk tab's teardown)
                # or exited meanwhile: the manager refuses to update until the
                # slot is free, so wait for it rather than start a doomed job.
                await self._wait_slot_released(name)
        # Again: the stop awaited, so a double tap or another client may have
        # started a job meanwhile. No await from here to run_command, which
        # registers the job synchronously.
        current = self._update_jobs.get(name)
        if current is not None and self._update_job_active(name):
            return {"started": False, "job_id": current}
        self._ensure_no_active_job()
        self._update_errors.pop(name, None)

        def on_event(
            job_id: str, info: bg_job_register.JobInfo, line: str | None
        ) -> None:
            self._on_job_event(job_id, info, line)
            if line is None and info.status == bg_job_register.JobStatus.FAILED:
                self._update_errors[name] = _job_error(info)

        job_id = bg_job_register.run_command(
            "update", self._apps.update_app, name, on_event=on_event
        )
        self._update_jobs[name] = job_id
        self._job_apps[job_id] = name
        _invalidate_rest_update_cache()
        return {"started": True, "job_id": job_id}

    async def _wait_slot_released(self, name: str, timeout: float = 25.0) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while loop.time() < deadline:
            app = self._apps.current_app
            if (
                app is None
                or not self._apps.is_app_running()
                or app.status.info.name != name
            ):
                return
            await asyncio.sleep(0.1)
        raise JsonRpcError(f"{name!r} did not stop", reason="app_running")

    def _update_job_active(self, name: str) -> bool:
        job_id = self._update_jobs.get(name)
        return job_id is not None and _job_is_active(job_id)

    def _app_has_active_job(self, name: str) -> bool:
        return any(
            app == name and _job_is_active(job_id)
            for job_id, app in list(self._job_apps.items())
        )

    def _ensure_no_active_job(self) -> None:
        # Two uv/pip runs in the shared apps venv at once can corrupt it. The
        # register also holds jobs started over REST, so an RPC job never
        # overlaps one (the REST routes themselves do not check), and the
        # legacy inline `apps.install` is counted separately.
        if bg_job_register.has_active_job() or self._inline_installs:
            raise JsonRpcError(
                "another install/remove/update is in progress", reason="busy"
            )

    async def _ensure_not_running(self, name: str) -> None:
        app = self._apps.current_app
        if app is None or not self._apps.is_app_running():
            return
        if app.status.info.name != name:
            return
        if app.status.state == AppState.ERROR:
            # Crashed: no process left, but it still holds the slot (and
            # update_app refuses while it does). Clear it instead of leaving
            # the user stuck between "stop it first" and nothing to stop.
            await self._apps.stop_current_app()
            return
        raise JsonRpcError(f"{name!r} is running; stop it first", reason="app_running")

    def _on_job_event(
        self, job_id: str, info: bg_job_register.JobInfo, line: str | None
    ) -> None:
        # Called from the job thread; broadcast_to_all_clients is thread-safe
        # (the WebRTC self-update streams its progress the same way).
        params = {
            "job_id": job_id,
            "command": info.command,
            "status": info.status.value,
            "line": line,
            "final": line is None,
        }
        self._broadcast(json.dumps(make_notification(JOB_PROGRESS_METHOD, params)))

    # -- nfc.* (daemon-local) ---------------------------------------------

    async def _handle_nfc(self, req: RpcRequest, reply: Reply) -> None:
        verb = req.method.split(".", 1)[1] if "." in req.method else ""
        reader = self._nfc

        try:
            if verb == "status":
                result: Any = nfc_switch.status(reader).model_dump(mode="json")
            elif verb == "tag":
                result = nfc_switch.tag(reader).model_dump(mode="json")
            elif verb == "set_enabled":
                enable = NfcEnableRequest.model_validate(req.params)
                status = await asyncio.to_thread(
                    nfc_switch.switch_reader,
                    nfc_switch.require_reader(reader),
                    enable.enabled,
                )
                result = status.model_dump(mode="json")
            elif verb == "erase":
                erase = NfcEraseRequest.model_validate(req.params)
                outcome = await asyncio.to_thread(
                    nfc_switch.require_enabled(reader).erase, erase
                )
                result = outcome.model_dump(mode="json")
            elif verb == "write":
                write = NfcWriteRequest.model_validate(req.params)
                outcome = await asyncio.to_thread(
                    nfc_switch.require_enabled(reader).write, write
                )
                result = outcome.model_dump(mode="json")
            else:
                raise JsonRpcError(
                    f"unknown method: {req.method}",
                    reason="method_not_found",
                    code=-32601,
                )
        except nfc_switch.NfcDisabledError as e:
            raise JsonRpcError(str(e), reason="nfc_disabled") from e
        except ValidationError as e:
            raise JsonRpcError(
                f"invalid params for {req.method}: {e.errors()[0]['msg']}",
                reason="invalid_params",
                code=-32602,
            ) from e
        if not req.is_notification:
            reply(make_result(req.id, result))

    def _current_status_dict(self) -> dict[str, Any]:
        app = self._apps.current_app
        if app is None or not self._apps.is_app_running():
            return {"state": "idle", "info": None, "error": None}
        return _status_dict(app.status)

    # -- relay to the running app's /rpc ----------------------------------

    async def _relay_to_app(self, req: RpcRequest, reply: Reply) -> None:
        ws = await self._ensure_app_ws()

        if req.is_notification:
            # Fire-and-forget: forward verbatim, nothing to correlate.
            await ws.send(req.model_dump_json())
            return

        self._counter += 1
        relay_id = f"relay-{self._counter}"
        # Record both correlation entries BEFORE the await: the reader task runs
        # on this same loop and can process the app's reply *during*
        # ``ws.send`` (a fast reply on the loopback WS). If `original_id` were
        # set after the await, that reply would restore id=None and the caller
        # would hang until timeout.
        self._pending[relay_id] = reply
        self._pending_original_id[relay_id] = req.id
        # Forward the request under a relay-assigned id (model_copy keeps every
        # other field intact); the reader restores `original_id` on the reply.
        outgoing = req.model_copy(update={"id": relay_id})
        try:
            await ws.send(outgoing.model_dump_json())
        except Exception as e:
            self._pending.pop(relay_id, None)
            self._pending_original_id.pop(relay_id, None)
            raise JsonRpcError(f"app unavailable: {e}", reason="app_unavailable") from e

    async def _ensure_app_ws(self) -> ClientConnection:
        async with self._app_ws_lock:
            if self._app_ws is not None:
                return self._app_ws

            url = self._apps.get_running_app_url()
            if not url:
                raise JsonRpcError(
                    "no app is running", reason="not_running", code=-32000
                )
            ws_url = _rpc_ws_url(url)
            try:
                self._app_ws = await asyncio.wait_for(
                    connect(ws_url), timeout=_CONNECT_TIMEOUT_S
                )
            except Exception as e:
                raise JsonRpcError(
                    f"cannot reach app /rpc at {ws_url}: {e}",
                    reason="app_unavailable",
                ) from e
            self._reader_task = asyncio.create_task(self._read_app(self._app_ws))
            self.logger.info("relay connected to app /rpc at %s", ws_url)
            return self._app_ws

    async def _read_app(self, ws: ClientConnection) -> None:
        try:
            async for message in ws:
                text = message if isinstance(message, str) else message.decode()
                self._on_app_frame(text)
        except Exception as e:
            self.logger.info("app /rpc reader ended: %s", e)
        finally:
            await self._drop_app_ws()

    def _on_app_frame(self, text: str) -> None:
        try:
            msg = parse_inbound(text)
        except JsonRpcError:
            return  # unparseable frame from the app — drop it
        # A correlated response (success or error) carries a relay-assigned id
        # (always a `relay-N` str) we're waiting on; restore the caller's id and
        # hand it back.
        if (
            isinstance(msg, (RpcSuccess, RpcErrorResponse))
            and isinstance(msg.id, str)
            and msg.id in self._pending
        ):
            reply = self._pending.pop(msg.id)
            original_id = self._pending_original_id.pop(msg.id, None)
            reply(msg.model_copy(update={"id": original_id}).model_dump())
        else:
            # A notification/event (or an uncorrelated response) — fan it out to
            # every client verbatim.
            self._broadcast(text)

    async def _drop_app_ws(self) -> None:
        ws, self._app_ws = self._app_ws, None
        task, self._reader_task = self._reader_task, None
        if ws is not None:
            try:
                await ws.close()
            except Exception:
                pass
        if task is not None and task is not asyncio.current_task():
            task.cancel()
        # Fail every in-flight call so callers don't hang.
        pending, self._pending = self._pending, {}
        originals, self._pending_original_id = self._pending_original_id, {}
        for rid, reply in pending.items():
            reply(
                make_error(
                    originals.get(rid),
                    message="app connection lost",
                    reason="app_unavailable",
                )
            )


def _rpc_ws_url(app_url: str) -> str:
    """Turn an app's ``custom_app_url`` into its ``/rpc`` WebSocket URL.

    ``http://0.0.0.0:7860/`` -> ``ws://127.0.0.1:7860/rpc``. Binding on
    ``0.0.0.0`` means "listen on all interfaces"; the daemon reaches it on the
    loopback.
    """
    p = urlparse(app_url)
    host = "127.0.0.1" if p.hostname in (None, "0.0.0.0") else p.hostname
    scheme = "wss" if p.scheme == "https" else "ws"
    port = f":{p.port}" if p.port else ""
    return f"{scheme}://{host}{port}/rpc"


def _job_is_active(job_id: str) -> bool:
    try:
        status = bg_job_register.get_info(job_id).status
    except ValueError:
        return False
    return status in (
        bg_job_register.JobStatus.PENDING,
        bg_job_register.JobStatus.IN_PROGRESS,
    )


def _job_error(info: bg_job_register.JobInfo) -> str:
    """Return the failure message of a finished job, from its last error line."""
    marker = "failed with error: "
    for line in reversed(info.logs):
        if marker in line:
            return line.split(marker, 1)[1]
    return info.logs[-1] if info.logs else "update failed"


def _invalidate_rest_update_cache() -> None:
    """Drop the REST /apps/check-updates cache, as the REST job routes do.

    Without it, the dashboard can show a stale "update available" for up to
    its 5 min TTL after an app changed over the relay.
    """
    from reachy_mini.daemon.app.routers import apps as apps_router

    apps_router._update_cache = None


def _required_str(req: RpcRequest, key: str) -> str:
    value = req.params.get(key)
    if not isinstance(value, str) or not value:
        raise JsonRpcError(
            f"{req.method} requires a '{key}'", reason="invalid_params", code=-32602
        )
    return value


# Wildcard hosts: the app listens on every interface, the Wi-Fi one included.
_WILDCARD_HOSTS = frozenset({"0.0.0.0", "::"})
# Loopback hosts: the app listens on the robot alone, so no LAN client gets in.
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _lan_url(url: Any, lan_host: str | None) -> str | None:
    """Return ``url`` as a client on the robot's LAN reaches it.

    Apps serve their web UI on the host named in ``custom_app_url``. A
    wildcard host (``0.0.0.0``) listens on Wi-Fi too but can't be opened as
    is: swap it for the robot's Wi-Fi address, keeping the scheme, port and
    path. A loopback host never answers from the LAN, so there is no URL to
    give. A URL that already names a real host is returned unchanged.
    """
    if not isinstance(url, str) or not url:
        return None
    try:
        p = urlparse(url)
        port = p.port
    except ValueError:
        return None
    if p.scheme not in ("http", "https") or not p.hostname:
        return None
    if p.hostname in _LOOPBACK_HOSTS:
        return None
    if p.hostname not in _WILDCARD_HOSTS:
        return url
    if lan_host is None:
        return None
    netloc = lan_host if port is None else f"{lan_host}:{port}"
    return p._replace(netloc=netloc).geturl()


def _installed_dict(app: AppInfo, lan_host: str | None = None) -> dict[str, Any]:
    """Serialize an installed app, without the bulky raw Space metadata.

    ``custom_app_lan_url`` is the app's web UI as a LAN client opens it
    (see ``_lan_url``), or None when the app serves none or the robot has
    no Wi-Fi address.
    """
    extra = app.extra or {}
    card = extra.get("cardData")
    card = card if isinstance(card, dict) else {}
    space_id = extra.get("id")
    js = extra.get("js")
    return {
        "name": app.name,
        "description": app.description or card.get("short_description") or "",
        "url": app.url,
        "space_id": space_id if isinstance(space_id, str) else None,
        "title": card.get("title"),
        "emoji": card.get("emoji"),
        "private": bool(extra.get("private")),
        "custom_app_url": extra.get("custom_app_url"),
        "custom_app_lan_url": _lan_url(extra.get("custom_app_url"), lan_host),
        "kind": "js" if js else "python",
        # A JS app's robot section: what it runs and may reach (None for an
        # app that is a page only).
        "robot": js["manifest"].get("robot") if js else None,
        "sha256": js["sha256"] if js else None,
    }


def _job_dict(info: bg_job_register.JobInfo) -> dict[str, Any]:
    return {"command": info.command, "status": info.status.value, "logs": info.logs}


def _status_dict(status: Any) -> dict[str, Any]:
    """Serialize an ``AppStatus`` to a plain JSON dict."""
    info = status.info
    sha256 = (info.extra or {}).get("sha256")
    return {
        "state": str(
            status.state.value if hasattr(status.state, "value") else status.state
        ),
        "error": status.error,
        "info": {
            "name": info.name,
            "description": info.description,
            "url": info.url,
            # A JS robot module: the bundle that runs.
            **({"sha256": sha256} if isinstance(sha256, str) else {}),
        },
    }
