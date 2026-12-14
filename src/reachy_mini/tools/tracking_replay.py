"""Replay a recorded face-tracking session in Rerun.

Usage: ``python -m reachy_mini.tools.tracking_replay <session folder> [--save out.rrd]``

Shows on one timeline: the robot posed from its recorded joints, the
detector's picture with its faces, the board's voice readings, what the rules
decided, and the attention map rebuilt from the same inputs (flat image and a
dome around the head). Sessions come from ``REACHY_TRACKING_RECORD`` (see
``reachy_mini.vision.tracking_recorder``). Needs the ``rerun`` and
``placo_kinematics`` extras.
"""

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from numpy.typing import NDArray

from reachy_mini.utils.rerun import RobotModel
from reachy_mini.vision.attention_map import AttentionMap
from reachy_mini.vision.face_detector import Face
from reachy_mini.vision.face_tracking import _aim_pixel, doa_world_yaw
from reachy_mini.vision.look_at import DEFAULT_HEAD_TO_CAMERA_TRANSFORM, image_ray_world

ROOT_FRAME = "body_foot_3dprint"
# shortcut: arrows start at the head's rest height, it moves a few cm at most.
HEAD_CENTER = np.array([0.0, 0.0, 0.177])
ARROW_M = 0.6
DOME_M = 0.5
WORLD = (
    "world/head",
    "world/faces",
    "world/voice",
    "world/rules",
    "world/map_peak",
    "world/map_dome",
    "world/map_grid",
)
_HEAT = np.array([[0, 0, 0], [120, 30, 140], [240, 110, 40], [255, 240, 120]], float)


def heat(values: NDArray[np.float64]) -> NDArray[np.uint8]:
    """Map values in [0, 1] to RGB, black through purple and orange to yellow."""
    x = np.clip(values, 0.0, 1.0) * (len(_HEAT) - 1)
    stops = np.arange(len(_HEAT))
    return np.stack(
        [np.interp(x, stops, _HEAT[:, c]) for c in range(3)], axis=-1
    ).astype(np.uint8)


def _arrow(path: str, direction: Any, color: tuple[int, int, int], label: str) -> None:
    rr.log(
        path,
        rr.Arrows3D(
            origins=[HEAD_CENTER],
            vectors=[np.asarray(direction) * ARROW_M],
            colors=[color],
            labels=[label],
        ),
    )


def _yaw_direction(yaw: float) -> NDArray[np.float64]:
    return np.array([math.cos(yaw), math.sin(yaw), 0.0])


def _images(session: Path, meta: dict[str, Any]) -> Any:
    """Return a function giving the picture of a frame event, or None."""
    if meta.get("images") == "jpeg":
        return lambda e: rr.EncodedImage(
            path=session / "frames" / f"{e['image']:06d}.jpg"
        )
    raw_path = session / "frames.bgr"
    if meta.get("images") != "raw" or not raw_path.exists():
        return lambda e: None
    raw = np.memmap(raw_path, dtype=np.uint8, mode="r")

    def picture(e: dict[str, Any]) -> Any:
        # shortcut: assumes one picture size per session (the tracker's is fixed).
        shape = tuple(e["image_shape"])
        size = int(np.prod(shape))
        start = e["image"] * size
        return rr.Image(
            raw[start : start + size].reshape(shape), color_model="BGR"
        ).compress()

    return picture


def blueprint() -> rrb.Blueprint:
    """Lay out the robot in 3D, the camera, the flat map, plots and events."""
    return rrb.Blueprint(
        rrb.Horizontal(
            rrb.Vertical(
                rrb.Spatial3DView(
                    name="Robot",
                    origin="/",
                    contents=["+ /**", "- /map/**", "- /plots/**", "- /events/**"],
                ),
                rrb.TimeSeriesView(name="Plots", origin="/plots"),
                row_shares=[3, 2],
            ),
            rrb.Vertical(
                rrb.Spatial2DView(name="Camera", origin="/camera/image"),
                rrb.Spatial2DView(
                    name="Attention map (left to right, up is up)", origin="/map"
                ),
                rrb.TextLogView(name="Events", origin="/events"),
            ),
            column_shares=[3, 2],
        ),
        collapse_panels=True,
    )


def replay(session: Path) -> None:
    """Log the whole session to the current Rerun recording."""
    meta = json.loads((session / "meta.json").read_text())
    events = [json.loads(line) for line in (session / "events.jsonl").open()]
    if not events:
        return
    picture = _images(session, meta)
    t0 = events[0]["t"]

    rr.send_blueprint(blueprint())
    model = RobotModel(static=True)
    for path in WORLD:
        rr.log(path, rr.CoordinateFrame(ROOT_FRAME), static=True)
    rr.log("camera", rr.Transform3D(parent_frame="camera_optical"), static=True)

    amap = AttentionMap()
    rr.log(
        "world/map_grid",
        rr.Points3D(
            HEAD_CENTER + amap.points * DOME_M, radii=0.002, colors=[60, 60, 60]
        ),
        static=True,
    )
    cam_axes = DEFAULT_HEAD_TO_CAMERA_TRANSFORM[:3, :3]
    K = D = None
    width = height = 0
    head = np.eye(3)
    prev_rules: dict[str, Any] = {}

    for e in events:
        kind = e["kind"]
        rr.set_time("session", duration=e["t"] - t0)
        if kind == "camera":
            K, D = np.array(e["K"]), np.array(e["D"])
            width, height = e["width"], e["height"]
            rr.log(
                "camera/image",
                rr.Pinhole(
                    image_from_camera=K,
                    width=width,
                    height=height,
                    image_plane_distance=0.3,
                    camera_xyz=rr.ViewCoordinates.RDF,
                ),
                static=True,
            )
        elif kind == "robot":
            if e.get("head_joints") is not None:
                model.log_head_joints(e["head_joints"])
                rr.log(
                    "plots/body_yaw_deg", rr.Scalars(math.degrees(e["head_joints"][0]))
                )
            if e.get("antennas") is not None:
                model.log_antennas(e["antennas"])
            if e.get("head_pose") is not None:
                head = np.array(e["head_pose"])[:3, :3]
                _arrow("world/head", head[:, 0], (230, 230, 230), "head")
                rr.log(
                    "plots/head_yaw_deg",
                    rr.Scalars(math.degrees(math.atan2(head[1, 0], head[0, 0]))),
                )
        elif kind == "doa":
            rr.log("plots/doa_deg", rr.Scalars(math.degrees(e["angle"])))
            rr.log("plots/speech", rr.Scalars(float(e["speech"])))
            if e["speech"] and 0.0 < e["angle"] < math.pi:
                yaw = doa_world_yaw(e["angle"], head)
                amap.decay(e.get("read_t", e["t"]))
                amap.add_voice(yaw)
                _arrow("world/voice", _yaw_direction(yaw), (255, 150, 0), "speech")
            else:
                rr.log("world/voice", rr.Clear(recursive=False))
        elif kind == "frame":
            faces = [Face(**f) for f in e["faces"]]
            image = picture(e) if "image" in e else None
            if image is not None:
                rr.log("camera/image", image)
            rr.log(
                "camera/image/faces",
                rr.Boxes2D(
                    array=np.array([f.bbox for f in faces]).reshape(-1, 4),
                    array_format=rr.Box2DFormat.XYWH,
                    labels=[f"{f.score:.2f}" for f in faces],
                    colors=[
                        (0, 220, 0) if f.score >= 0.75 else (220, 220, 0) for f in faces
                    ],
                ),
            )
            rr.log("plots/faces", rr.Scalars(len(faces)))
            rr.log("plots/detect_ms", rr.Scalars(e["detect_ms"]))
            rr.log("plots/process_ms", rr.Scalars(e["process_ms"]))
            if e.get("head_rotation") is None or K is None or D is None:
                continue
            frame_head = np.eye(4)
            frame_head[:3, :3] = e["head_rotation"]
            amap.decay(e.get("captured") or e["t"])
            amap.clear_seen(frame_head[:3, :3] @ cam_axes, K, width, height)
            rays = [image_ray_world(*_aim_pixel(f), K, D, frame_head) for f in faces]
            for f, ray in zip(faces, rays):
                amap.add_face(ray, f.score)
            if rays:
                rr.log(
                    "world/faces",
                    rr.Arrows3D(
                        origins=[HEAD_CENTER] * len(rays),
                        vectors=[r * ARROW_M for r in rays],
                        colors=[(0, 220, 0)] * len(rays),
                    ),
                )
            else:
                rr.log("world/faces", rr.Clear(recursive=False))
            _log_map(amap)
        elif kind == "target":
            _log_rules(e, prev_rules)
        elif kind == "closed":
            rr.log("events", rr.TextLog(f"closed, {e['dropped']} records dropped"))


def _log_map(amap: AttentionMap) -> None:
    rr.log("map", rr.Image(heat(amap.image())))
    peak, value = amap.peak()
    rr.log("plots/map_peak", rr.Scalars(value))
    _arrow("world/map_peak", peak * max(value, 0.1), (230, 0, 230), f"map {value:.2f}")
    live = amap.values > 0.02
    rr.log(
        "world/map_dome",
        rr.Points3D(
            HEAD_CENTER + amap.points[live] * DOME_M,
            radii=0.004 + 0.012 * amap.values[live],
            colors=heat(amap.values[live]),
        ),
    )


def _log_rules(e: dict[str, Any], prev: dict[str, Any]) -> None:
    """Log what the rules aimed at, and their voice state changes as events."""
    if e["detected"] and e.get("rotation") is not None:
        _arrow("world/rules", np.array(e["rotation"])[:, 0], (60, 120, 255), "rules")
    else:
        rr.log("world/rules", rr.Clear(recursive=False))
    rr.log("plots/rules_detected", rr.Scalars(float(e["detected"])))
    state = {
        "face": e.get("face_direction") is not None,
        "voice": e.get("voice") is not None,
        "search": None
        if e.get("voice_search") is None
        else round(math.degrees(e["voice_search"][0])),
        "muted": None
        if e.get("muted_voice") is None
        else round(math.degrees(e["muted_voice"][0])),
    }
    for key, value in state.items():
        if prev and prev[key] != value:
            level = (
                "WARN" if key in ("search", "muted") and value is not None else "INFO"
            )
            rr.log("events", rr.TextLog(f"{key}: {value}", level=level))
    prev.update(state)


def main(argv: list[str] | None = None) -> None:
    """Replay a session in a new Rerun viewer, or save it to a .rrd file."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("session", type=Path, help="session folder (has events.jsonl)")
    parser.add_argument(
        "--save", type=Path, help="write a .rrd file instead of opening the viewer"
    )
    args = parser.parse_args(argv)
    rr.init("reachy_mini_tracking_replay", spawn=args.save is None)
    if args.save is not None:
        rr.save(args.save)
    replay(args.session)


if __name__ == "__main__":
    main()
