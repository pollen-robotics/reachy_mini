"""Movement-related API routes.

This exposes:
- goto
- play (wake_up, goto_sleep)
- stop running moves
- set_target and streaming set_target
"""

import asyncio
import json
from contextlib import suppress
from typing import Any, Coroutine
from uuid import UUID, uuid4

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, WebSocket, WebSocketDisconnect
from huggingface_hub.errors import RepositoryNotFoundError
from pydantic import BaseModel

from reachy_mini.daemon.telemetry import CLIENT_HEADER, parse_client_header, telemetry
from reachy_mini.motion.recorded_move import RecordedMoves, dataset_token
from reachy_mini.utils.interpolation import InterpolationTechnique

from ....daemon.backend.abstract import Backend
from ..dependencies import get_backend, ws_get_backend
from ..models import AnyPose, FullBodyTarget

move_tasks: dict[UUID, asyncio.Task[None]] = {}
move_listeners: list[WebSocket] = []


router = APIRouter(prefix="/move")


class GotoModelRequest(BaseModel):
    """Request model for the goto endpoint."""

    head_pose: AnyPose | None = None
    antennas: tuple[float, float] | None = None
    body_yaw: float | None = None
    duration: float
    interpolation: InterpolationTechnique = InterpolationTechnique.MIN_JERK

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "head_pose": {
                        "x": 0.0,
                        "y": 0.0,
                        "z": 0.0,
                        "roll": 0.0,
                        "pitch": 0.0,
                        "yaw": 0.0,
                    },
                    "antennas": [0.0, 0.0],
                    "body_yaw": 0.0,
                    "duration": 2.0,
                    "interpolation": "minjerk",
                },
                {
                    "antennas": [0.0, 0.0],
                    "duration": 1.0,
                    "interpolation": "linear",
                },
            ],
        }
    }


class MoveUUID(BaseModel):
    """Model representing a unique identifier for a move task."""

    uuid: UUID


def create_move_task(coro: Coroutine[Any, Any, None]) -> MoveUUID:
    """Create a new move task using async task coroutine."""
    uuid = uuid4()

    async def notify_listeners(message: str, details: str = "") -> None:
        for ws in move_listeners.copy():
            try:
                await ws.send_json(
                    {
                        "type": message,
                        "uuid": str(uuid),
                        "details": details,
                    }
                )
            except (RuntimeError, WebSocketDisconnect):
                with suppress(ValueError):
                    move_listeners.remove(ws)

    async def wrap_coro() -> None:
        try:
            await notify_listeners("move_started")
            await coro
            await notify_listeners("move_completed")
        except Exception as e:
            await notify_listeners("move_failed", details=str(e))
        except asyncio.CancelledError:
            await notify_listeners("move_cancelled")
        finally:
            move_tasks.pop(uuid, None)

    task = asyncio.create_task(wrap_coro())
    move_tasks[uuid] = task

    return MoveUUID(uuid=uuid)


async def stop_move_task(uuid: UUID) -> dict[str, str]:
    """Stop a running move task by cancelling it."""
    if uuid not in move_tasks:
        raise KeyError(f"Running move with UUID {uuid} not found")

    task = move_tasks.pop(uuid, None)
    assert task is not None

    if task:
        if task.cancel():
            try:
                await task
            except asyncio.CancelledError:
                pass

    return {
        "message": f"Stopped move with UUID: {uuid}",
    }


@router.get("/running")
async def get_running_moves() -> list[MoveUUID]:
    """Get a list of currently running move tasks."""
    return [MoveUUID(uuid=uuid) for uuid in move_tasks.keys()]


@router.post("/goto")
async def goto(
    goto_req: GotoModelRequest, backend: Backend = Depends(get_backend)
) -> MoveUUID:
    """Request a movement to a specific target."""
    return create_move_task(
        backend.goto_target(
            head=goto_req.head_pose.to_pose_array() if goto_req.head_pose else None,
            antennas=np.array(goto_req.antennas) if goto_req.antennas else None,
            body_yaw=goto_req.body_yaw,
            duration=goto_req.duration,
            method=goto_req.interpolation,
        )
    )


@router.post("/play/wake_up")
async def play_wake_up(backend: Backend = Depends(get_backend)) -> MoveUUID:
    """Request the robot to wake up."""
    return create_move_task(backend.wake_up())


@router.post("/play/goto_sleep")
async def play_goto_sleep(backend: Backend = Depends(get_backend)) -> MoveUUID:
    """Request the robot to go to sleep."""
    return create_move_task(backend.goto_sleep())


async def load_recorded_moves(dataset_name: str) -> RecordedMoves:
    """Load a recorded-move library off the event loop (a cold cache downloads it)."""
    try:
        # dataset_token may refresh the HF login over the network: in the thread too.
        return await asyncio.to_thread(
            lambda: RecordedMoves(dataset_name, token=dataset_token(dataset_name))
        )
    except RepositoryNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.get("/recorded-move-datasets/list/{dataset_name:path}")
async def list_recorded_move_dataset(
    dataset_name: str,
) -> list[str]:
    """List available recorded moves in a dataset."""
    moves = await load_recorded_moves(dataset_name)

    return moves.list_moves()


@router.post("/play/recorded-move-dataset/{dataset_name:path}/{move_name}")
async def play_recorded_move_dataset(
    dataset_name: str,
    move_name: str,
    backend: Backend = Depends(get_backend),
) -> MoveUUID:
    """Request the robot to play a predefined recorded move from a dataset."""
    recorded_moves = await load_recorded_moves(dataset_name)
    try:
        move = recorded_moves.get(move_name)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    if not backend.is_move_running:  # play_move ignores it otherwise
        telemetry.note_move(dataset_name, move_name)
    return create_move_task(backend.play_move(move))


@router.post("/stop")
async def stop_move(uuid: MoveUUID) -> dict[str, str]:
    """Stop a running move task."""
    return await stop_move_task(uuid.uuid)


@router.websocket("/ws/updates")
async def ws_move_updates(
    websocket: WebSocket,
) -> None:
    """WebSocket route to stream move updates.

    Browsers can't set headers on a WebSocket, so a client may name itself
    with ``?client=<type>/<version> (<os>)`` for the anonymous telemetry;
    the ``X-Reachy-Client`` header is used otherwise.
    """
    await websocket.accept()
    # Long-lived (the desktop app keeps it open while connected): counts as use.
    session_key = f"move_ws:{id(websocket)}"
    raw_client = websocket.query_params.get("client", "")
    client = parse_client_header(raw_client)
    if client is not None:
        telemetry.note_client(raw_client)
    else:  # the middleware already noted the header
        client = parse_client_header(websocket.headers.get(CLIENT_HEADER, ""))
    telemetry.session_begin(
        session_key, client["client_type"] if client else "move_listener"
    )
    try:
        move_listeners.append(websocket)
        while True:
            _ = await websocket.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        with suppress(ValueError):
            move_listeners.remove(websocket)
        telemetry.session_end(session_key)


# --- FullBodyTarget streaming and single set_target ---
@router.post("/set_target")
async def set_target(
    target: FullBodyTarget,
    backend: Backend = Depends(get_backend),
) -> dict[str, str]:
    """POST route to set a single FullBodyTarget."""
    if backend.is_move_running:
        # Avoid fighting with the daemon while a trajectory is running
        backend.logger.warning("Ignoring set_target request: move already running.")
        return {"status": "ignored", "reason": "move_running"}
    backend.set_target(
        head=target.target_head_pose.to_pose_array()
        if target.target_head_pose
        else None,
        antennas=np.array(target.target_antennas) if target.target_antennas else None,
        body_yaw=target.target_body_yaw,
    )
    return {"status": "ok"}


@router.websocket("/ws/set_target")
async def ws_set_target(
    websocket: WebSocket, backend: Backend = Depends(ws_get_backend)
) -> None:
    """WebSocket route to stream FullBodyTarget set_target calls."""
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_text()
            try:
                target = FullBodyTarget.model_validate_json(data)
                await set_target(target, backend)

            except Exception as e:
                await websocket.send_text(
                    json.dumps({"status": "error", "detail": str(e)})
                )
    except WebSocketDisconnect:
        pass


@router.websocket("/ws/raw/write")
async def write(
    websocket: WebSocket,
    backend: Backend = Depends(ws_get_backend),
) -> None:
    """WebSocket endpoint to stream raw packet to the serialport and return any response buffer.

    Returns an empty bytes if no response is received.
    """
    await websocket.accept()

    try:
        while True:
            data = await websocket.receive_bytes()
            raw_response_packet: bytes = backend.write_raw_packet(data)
            await websocket.send_bytes(raw_response_packet)
    except WebSocketDisconnect:
        pass
