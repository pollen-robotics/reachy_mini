"""Record head rubs, and what must not pass for one, on a sleeping robot.

Usage:
    python scripts/record_head_rubs.py --robot my-wireless
    python scripts/record_head_rubs.py --robot my-lite --host localhost --gestures firm_rub knock

The recordings are the data to tune and test ``HeadRubDetector`` on. Put the
robot to sleep first, and select no startup app: an antenna touch would start
it. The script only reads the robot's state, it never moves it: for the
``falling_asleep`` takes, wake it up and put it to sleep yourself.

Each take is one JSON file, ``<robot>_<gesture>_<number>.json``, and is replayed
through the detector of this checkout to show what it makes of it. Keep the takes
the detector gets wrong: they are the most useful ones. Delete a take only when
the gesture itself was not done as asked.
"""

import argparse
import json
import re
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

from websockets.exceptions import WebSocketException
from websockets.sync.client import connect

from reachy_mini.daemon.app.startup_app import (
    STARTUP_APP_ANTENNA_IDLE_POLL_INTERVAL_S,
    HeadRubDetector,
)

DEFAULT_OUTPUT = (
    Path(__file__).resolve().parent.parent
    / "tests"
    / "unit_tests"
    / "data"
    / "head_rubs"
)
# Faster than the daemon's 10 Hz watcher, so that a replay can thin it out.
FREQUENCY_HZ = 25.0
# The detector wants the head at rest for 3 s before a rub.
REST_S = 5.0
GESTURE_S = 6.0
FALL_ASLEEP_TIMEOUT_S = 60.0
REPLAYS = 10

GESTURES = {
    "firm_rub": "rub the head firmly, so that it turns a little",
    "gentle_rub": "stroke the head very gently",
    "knock": "knock ONCE on the table, then keep your hands off",
    "footsteps": "walk around the robot, without touching it or the table",
    "still": "do nothing",
    "falling_asleep": "with the robot AWAKE, put it to sleep from the app",
}


class TakeError(Exception):
    """The take cannot be used."""


def stream_states(host: str, port: int) -> Iterator[dict[str, Any]]:
    """Yield the robot's states, live, with ``t`` the robot's clock in seconds."""
    query = urlencode(
        {
            "frequency": FREQUENCY_HZ,
            "with_head_joints": "true",
            "with_imu": "true",
            "with_head_pose": "false",
        }
    )
    with connect(f"ws://{host}:{port}/api/state/ws/full?{query}") as ws:
        while True:
            state = json.loads(ws.recv(timeout=5.0))
            state["t"] = datetime.fromisoformat(state["timestamp"]).timestamp()
            yield state


def to_sample(state: dict[str, Any], start: float) -> dict[str, Any]:
    """Keep what the detector reads: the time, the head joints and the gyroscope."""
    if state["head_joints"] is None:
        raise TakeError("the robot does not report its head joints")
    imu = state["imu"]
    return {
        "t": round(state["t"] - start, 3),
        "joints": [round(j, 5) for j in state["head_joints"]],
        "gyro": None if imu is None else [round(g, 5) for g in imu["gyroscope"]],
    }


def record_take(host: str, port: int, instruction: str) -> list[dict[str, Any]]:
    """Record the head at rest, then the gesture."""
    samples: list[dict[str, Any]] = []
    start: float | None = None
    countdown = int(REST_S)
    print("  Hands off, wait for the beep...", flush=True)
    for state in stream_states(host, port):
        if state["control_mode"] != "disabled":
            raise TakeError("the robot is awake: put it to sleep, then try again")
        if start is None:
            start = state["t"]
        samples.append(to_sample(state, start))
        elapsed = samples[-1]["t"]
        if countdown and elapsed >= REST_S - countdown + 1:
            countdown -= 1
            if countdown:
                print(f"  {countdown}...", flush=True)
            else:
                print(f"\a  >>> NOW, for {GESTURE_S:.0f} s: {instruction}", flush=True)
        if elapsed >= REST_S + GESTURE_S:
            break
    print("\a  Done, stop.")
    return samples


def record_falling_asleep(host: str, port: int) -> list[dict[str, Any]]:
    """Record the head from the moment the motors switch off."""
    samples: list[dict[str, Any]] = []
    first: float | None = None
    start: float | None = None
    for state in stream_states(host, port):
        asleep = state["control_mode"] == "disabled"
        if first is None:
            if asleep:
                raise TakeError("the robot already sleeps: wake it up, then try again")
            print("  NOW: put the robot to sleep, and keep your hands off", flush=True)
            first = state["t"]
        if start is None:
            if not asleep:
                if state["t"] - first > FALL_ASLEEP_TIMEOUT_S:
                    raise TakeError("the robot did not fall asleep")
                continue
            start = state["t"]
        elif not asleep:
            raise TakeError("the robot woke up")
        samples.append(to_sample(state, start))
        if samples[-1]["t"] >= REST_S + GESTURE_S:
            break
    print("  Done.")
    return samples


def count_detections(samples: list[dict[str, Any]]) -> int:
    """Replay a take at the watcher's pace; return in how many replays a rub counts.

    The watcher's polls can fall anywhere, and a jolt may show in one sample
    only: each of the ``REPLAYS`` replays starts a little later.
    """
    period = STARTUP_APP_ANTENNA_IDLE_POLL_INTERVAL_S
    detections = 0
    for phase in range(REPLAYS):
        detector = HeadRubDetector()
        next_poll = phase * period / REPLAYS
        rub = False
        for sample, following in zip(samples, samples[1:]):
            # Each poll reads the latest sample.
            while next_poll < following["t"]:
                rub |= detector.update(
                    next_poll, sample["joints"], sample["gyro"], asleep=True
                )
                next_poll += period
        detections += rub
    return detections


def verdict(gesture: str, detections: int) -> str:
    """Say what the detector found, and whether it is right."""
    right = detections == (REPLAYS if gesture.endswith("_rub") else 0)
    return (
        f"rub in {detections} of {REPLAYS} replays "
        f"({'as expected' if right else 'WRONG: keep this take if you did as asked'})"
    )


def save_take(
    output: Path, robot: str, gesture: str, samples: list[dict[str, Any]]
) -> Path:
    """Write the take to the first free file name; never overwrite one."""
    output.mkdir(parents=True, exist_ok=True)
    take = {
        "robot": robot,
        "gesture": gesture,
        "gesture_start_s": 0.0 if gesture == "falling_asleep" else REST_S,
        "samples": samples,
    }
    number = 1
    while True:
        path = output / f"{robot}_{gesture}_{number:02d}.json"
        try:
            with path.open("x", encoding="utf-8") as f:
                json.dump(take, f, separators=(",", ":"))
                f.write("\n")
            return path
        except FileExistsError:
            number += 1


def robot_name(value: str) -> str:
    """Check that the robot's name can go in a file name."""
    if not re.fullmatch(r"[A-Za-z0-9-]+", value):
        raise argparse.ArgumentTypeError("use letters, digits and dashes only")
    return value


def main() -> None:
    """Record the takes one by one, waiting for Enter before each."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--robot",
        type=robot_name,
        required=True,
        help="a name to tell robots apart, e.g. my-wireless; it is saved in the files",
    )
    parser.add_argument("--host", default="reachy-mini.local", help="daemon host")
    parser.add_argument("--port", type=int, default=8000, help="daemon port")
    parser.add_argument(
        "--gestures", nargs="+", choices=GESTURES, default=list(GESTURES)
    )
    parser.add_argument("--takes", type=int, default=3, help="takes per gesture")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    try:
        for gesture in args.gestures:
            take = 1
            while take <= args.takes:
                print(f"\n{gesture} {take}/{args.takes}: {GESTURES[gesture]}")
                input("  Press Enter, but do NOT start yet: a beep tells you when. ")
                try:
                    if gesture == "falling_asleep":
                        samples = record_falling_asleep(args.host, args.port)
                    else:
                        samples = record_take(args.host, args.port, GESTURES[gesture])
                except TakeError as e:
                    print(f"  Not saved: {e}.")
                    continue
                path = save_take(args.output, args.robot, gesture, samples)
                if all(s["gyro"] is None for s in samples):
                    print("  No IMU data: normal on a Lite, not on a Wireless.")
                print(f"  Detector: {verdict(gesture, count_detections(samples))}")
                print(f"  Saved {path}")
                take += 1
    except (KeyboardInterrupt, EOFError):
        print("\nStopped. The takes already saved are kept.")
    except (OSError, WebSocketException) as e:
        parser.exit(1, f"\nLost the robot at {args.host}:{args.port}: {e!r}\n")


if __name__ == "__main__":
    main()
