"""Apps router for apps management."""

from datetime import datetime, timedelta
from typing import Optional

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Request,
    WebSocket,
)
from pydantic import BaseModel, Field

from reachy_mini.apps import AppInfo, SourceKind
from reachy_mini.apps.manager import AppManager, AppStatus
from reachy_mini.daemon import startup_app_config
from reachy_mini.daemon.app import bg_job_register
from reachy_mini.daemon.app.dependencies import get_app_manager
from reachy_mini.daemon.app.startup_app import (
    apply_startup_app,
    forget_startup_app,
)
from reachy_mini.daemon.startup_app_config import StartupTrigger

router = APIRouter(prefix="/apps")


# Update checking models and cache
class AppUpdateStatus(BaseModel):
    """Status of an app update check."""

    app_name: str
    space_id: str
    installed_sha: str
    latest_sha: str
    update_available: bool
    last_modified: Optional[str] = None


class AppUpdatesResponse(BaseModel):
    """Response for list of app updates."""

    apps_with_updates: list[AppUpdateStatus]
    apps_checked: int
    apps_skipped: int  # Apps without SHA tracking


_update_cache: Optional[tuple[datetime, AppUpdatesResponse]] = None
_cache_ttl = timedelta(minutes=5)


@router.get("/list-available/{source_kind}")
async def list_available_apps(
    source_kind: SourceKind,
    app_manager: "AppManager" = Depends(get_app_manager),
) -> list[AppInfo]:
    """List available apps (including not installed)."""
    return await app_manager.list_available_apps(source_kind)


@router.get("/list-available")
async def list_all_available_apps(
    app_manager: "AppManager" = Depends(get_app_manager),
) -> list[AppInfo]:
    """List all available apps (including not installed)."""
    return await app_manager.list_all_available_apps()


@router.post("/install")
async def install_app(
    app_info: AppInfo,
    app_manager: "AppManager" = Depends(get_app_manager),
) -> dict[str, str]:
    """Install a new app by its info (background, returns job_id)."""
    # HuggingFace Spaces are the only source kind installable via the API.
    if app_info.source_kind != SourceKind.HF_SPACE:
        raise HTTPException(
            status_code=400,
            detail=(
                f"source_kind '{app_info.source_kind.value}' is not installable "
                "via the API"
            ),
        )

    global _update_cache
    _update_cache = None  # Invalidate cache

    job_id = bg_job_register.run_command(
        "install", app_manager.install_new_app, app_info
    )
    return {"job_id": job_id}


@router.post("/remove/{app_name}")
async def remove_app(
    app_name: str,
    request: Request,
    app_manager: "AppManager" = Depends(get_app_manager),
) -> dict[str, str]:
    """Remove an installed app by its name (background, returns job_id)."""
    global _update_cache
    _update_cache = None  # Invalidate cache

    # Forget the startup app if it's the one being removed, so the watcher stops
    # trying to launch (and reinstall) it.
    if startup_app_config.get_startup_app() == app_name:
        await forget_startup_app(app_manager, request.app.state.daemon)

    job_id = bg_job_register.run_command("remove", app_manager.remove_app, app_name)
    return {"job_id": job_id}


@router.get("/job-status/{job_id}")
async def job_status(job_id: str) -> bg_job_register.JobInfo:
    """Get status/logs for a job."""
    try:
        return bg_job_register.get_info(job_id)
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))


# WebSocket route for live job status/logs
@router.websocket("/ws/apps-manager/{job_id}")
async def ws_apps_manager(websocket: WebSocket, job_id: str) -> None:
    """WebSocket route to stream live job status/logs for a job, sending updates as soon as new logs are available."""
    await websocket.accept()
    await bg_job_register.ws_poll_info(websocket, job_id)
    await websocket.close()


@router.post("/start-app/{app_name}")
async def start_app(
    app_name: str,
    app_manager: "AppManager" = Depends(get_app_manager),
) -> AppStatus:
    """Start an app by its name."""
    try:
        return await app_manager.start_app(app_name)
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/start-app/{app_name}/no-evict")
async def start_app_no_evict(
    app_name: str,
    app_manager: "AppManager" = Depends(get_app_manager),
) -> AppStatus:
    """Start an app only when the managed robot slot can be acquired atomically."""
    try:
        return await app_manager.start_app(app_name, evict_remote=False)
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/restart-current-app")
async def restart_app(
    app_manager: "AppManager" = Depends(get_app_manager),
) -> AppStatus:
    """Restart the currently running app."""
    try:
        return await app_manager.restart_current_app()
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/stop-current-app")
async def stop_app(
    app_manager: "AppManager" = Depends(get_app_manager),
) -> None:
    """Stop the currently running app."""
    try:
        return await app_manager.stop_current_app()
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/current-app-status")
async def current_app_status(
    app_manager: "AppManager" = Depends(get_app_manager),
) -> AppStatus | None:
    """Get the status of the currently running app, if any."""
    return await app_manager.current_app_status()


class StartupApp(BaseModel):
    """The app the robot starts on its own, and what starts it."""

    startup_app: Optional[str] = None
    triggers: Optional[list[StartupTrigger]] = Field(
        default=None,
        description=(
            "What starts it: 'boot' right after the daemon starts (a Wireless "
            "robot is still asleep then), 'antenna' a touch on an idle robot's "
            "antenna (it wakes the robot), 'wake_word' kept for the wake word "
            "(does nothing yet). Default ['boot', 'antenna']. Omitted or null in "
            "a PUT keeps the current choice for the same app, and gives another "
            "app the default; clearing the startup app clears it."
        ),
    )


@router.get("/startup-app")
async def get_startup_app() -> StartupApp:
    """Get the app the robot starts on its own (null if unset) and its triggers."""
    return StartupApp(
        startup_app=startup_app_config.get_startup_app(),
        triggers=startup_app_config.get_startup_app_triggers(),
    )


@router.put("/startup-app")
async def set_startup_app(
    body: StartupApp,
    request: Request,
    app_manager: "AppManager" = Depends(get_app_manager),
) -> StartupApp:
    """Set (or clear, with null) the app the robot starts on its own, and its triggers.

    Must already be installed (install via /apps/install first). Applied live, so
    no daemon restart is needed; the boot trigger acts at the next daemon start.
    """
    name = body.startup_app
    try:
        await apply_startup_app(
            app_manager, request.app.state.daemon, name, body.triggers
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return StartupApp(
        startup_app=name, triggers=startup_app_config.get_startup_app_triggers()
    )


class PrivateSpaceInstallRequest(BaseModel):
    """Request model for installing a private HuggingFace space."""

    space_id: str


@router.post("/install-private-space")
async def install_private_space(
    request: PrivateSpaceInstallRequest,
    app_manager: "AppManager" = Depends(get_app_manager),
) -> dict[str, str]:
    """Install a private HuggingFace space.

    Requires HF token to be stored via /api/hf-auth/save-token first.
    """
    from reachy_mini.apps.sources import hf_auth

    # Check if token is available
    token = hf_auth.get_hf_token()
    if not token:
        raise HTTPException(
            status_code=401,
            detail="No HuggingFace token found. Please authenticate first.",
        )

    # Create AppInfo for the private space
    space_name = request.space_id.split("/")[-1]
    app_info = AppInfo(
        name=space_name,
        description=f"Private space: {request.space_id}",
        url=f"https://huggingface.co/spaces/{request.space_id}",
        source_kind=SourceKind.HF_SPACE,
        extra={
            "id": request.space_id,
            "private": True,
            "cardData": {
                "title": space_name,
                "short_description": f"Private space: {request.space_id}",
            },
        },
    )

    global _update_cache
    _update_cache = None  # Invalidate cache

    job_id = bg_job_register.run_command(
        "install", app_manager.install_new_app, app_info
    )
    return {"job_id": job_id}


@router.get("/check-updates")
async def check_app_updates(
    force: bool = False,
    app_manager: "AppManager" = Depends(get_app_manager),
) -> AppUpdatesResponse:
    """Check all installed apps for available updates.

    Results are cached for 5 minutes unless force=True.
    This performs a 'slow' check with rate limiting to avoid overwhelming HuggingFace.
    """
    global _update_cache

    # Return cached result if available and not expired
    if not force and _update_cache:
        cache_time, cached_result = _update_cache
        if datetime.utcnow() - cache_time < _cache_ttl:
            return cached_result

    from reachy_mini.apps.sources import app_update_checker

    # Get installed apps
    installed = await app_manager.list_available_apps(SourceKind.INSTALLED)

    # Check for updates
    results = await app_update_checker.check_all_app_updates(
        installed,
        wireless_version=app_manager.wireless_version,
        desktop_app_daemon=app_manager.desktop_app_daemon,
    )

    # Filter to only apps with updates
    updates = [
        AppUpdateStatus(
            app_name=r.app_name,
            space_id=r.space_id,
            installed_sha=r.installed_sha,
            latest_sha=r.latest_sha,
            update_available=r.update_available,
            last_modified=r.last_modified,
        )
        for r in results
        if r.update_available
    ]

    response = AppUpdatesResponse(
        apps_with_updates=updates,
        apps_checked=len(results),
        apps_skipped=len(installed) - len(results),
    )

    # Cache result
    _update_cache = (datetime.utcnow(), response)

    return response


@router.post("/update/{app_name}")
async def update_app(
    app_name: str,
    app_manager: "AppManager" = Depends(get_app_manager),
) -> dict[str, str]:
    """Update an installed app to the latest version.

    This reinstalls the app from HuggingFace, which downloads the latest version.
    Returns a job_id for tracking progress via WebSocket.
    """
    global _update_cache
    # Invalidate cache so next check-updates sees the new version
    _update_cache = None

    job_id = bg_job_register.run_command("update", app_manager.update_app, app_name)
    return {"job_id": job_id}
