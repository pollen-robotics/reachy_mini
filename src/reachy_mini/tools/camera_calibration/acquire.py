#!/usr/bin/env python3
"""Acquire calibration images from the daemon's camera stream.

The daemon captures one mode only (Lite 1080p, Wireless 720p), so this
calibrates exactly what SDK clients receive. To calibrate the whole sensor
field instead (as the Wireless specs are), see the README.

This script:
1. Captures images when user presses Enter
2. Saves images and capture.yaml (stream size, sensor crop) to ./images/
"""

import argparse
import os
import time
from typing import Any

import cv2
import numpy.typing as npt
import yaml

from reachy_mini import ReachyMini
from reachy_mini.media.camera_utils import default_crop


def main() -> None:
    """Acquire calibration images from the default camera stream."""
    parser = argparse.ArgumentParser(
        description="Acquire calibration images from the daemon's camera stream"
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run in headless mode (no display, use terminal input). For RPi CM4/wireless version.",
    )
    parser.add_argument(
        "--save-path",
        type=str,
        default="./images",
        help="Directory to save images (default: ./images)",
    )

    args = parser.parse_args()

    save_path = args.save_path
    os.makedirs(save_path, exist_ok=True)

    print("=" * 70)
    print("CALIBRATION IMAGE ACQUISITION")
    print("=" * 70)
    print(f"Save directory: {save_path}")
    print(
        f"Mode: {'HEADLESS (terminal input)' if args.headless else 'GUI (press Enter to save)'}"
    )
    print("=" * 70 + "\n")

    # Create window only if not headless
    if not args.headless:
        cv2.namedWindow("Reachy Mini Camera")

    with ReachyMini(media_backend="local") as reachy_mini:
        if (
            reachy_mini.media.camera is None
            or reachy_mini.media.camera.camera_specs is None
        ):
            print("ERROR: Could not access camera")
            return

        camera = reachy_mini.media.camera
        specs = camera.camera_specs
        crop = default_crop(specs)
        width, height = camera.resolution
        print(f"Camera '{specs.name}': {width}x{height}, sensor crop {crop}\n")
        cal_size = specs.calibration_size or (width, height)
        with open(os.path.join(save_path, "capture.yaml"), "w") as f:
            yaml.dump(
                {
                    "camera": specs.name,
                    "stream_size": [width, height],
                    "crop": list(crop),
                    "calibration_size": list(cal_size),
                },
                f,
            )

        time.sleep(2)

        if args.headless:
            print("HEADLESS MODE")
            print("=" * 70)
            print("Instructions:")
            print("1. Position the Charuco board at different angles and distances")
            print("2. Press ENTER to capture an image")
            print("3. Type 'q' and press ENTER to quit")
            print("4. Aim for 20-30 images with varied positions")
            print("=" * 70 + "\n")
        else:
            print("GUI MODE")
            print("=" * 70)
            print("Instructions:")
            print("1. Position the Charuco board at different angles and distances")
            print("2. Press ENTER in the camera window to capture")
            print("3. Press 'q' to quit")
            print("4. Aim for 20-30 images with varied positions")
            print("=" * 70 + "\n")

        try:
            i = 0
            while True:
                if args.headless:
                    # Headless mode: prompt for input
                    user_input = (
                        input(
                            f"[{i} images saved] Press ENTER to capture, or type 'q' to quit: "
                        )
                        .strip()
                        .lower()
                    )

                    if user_input == "q":
                        print("Quitting...")
                        break

                    frame = reachy_mini.media.get_frame()
                    if frame is None:
                        print("ERROR: Failed to grab frame!")
                        continue

                    image_save_path = os.path.join(save_path, f"{i}.png")
                    cv2.imwrite(image_save_path, frame)
                    print(f"✓ Saved: {image_save_path}")
                    i += 1

                else:
                    # GUI mode: show preview
                    frame = reachy_mini.media.get_frame()
                    if frame is None:
                        print("Failed to grab frame.")
                        time.sleep(0.1)
                        continue

                    # Show frame (resized if too large for display)
                    display_frame: npt.NDArray[Any] = frame
                    if frame.shape[0] > 1296:  # If height > 1296, scale down
                        display_frame = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)

                    cv2.imshow("Reachy Mini Camera", display_frame)

                    key = cv2.waitKey(1) & 0xFF
                    if key == 13:  # Enter key
                        image_save_path = os.path.join(save_path, f"{i}.png")
                        cv2.imwrite(image_save_path, frame)
                        print(f"✓ Saved [{i}]: {image_save_path}")
                        i += 1
                    elif key == ord("q"):
                        print("Quitting...")
                        break

                    time.sleep(1.0 / 30)

        except KeyboardInterrupt:
            print("\nInterrupted by user")

        finally:
            if not args.headless:
                cv2.destroyAllWindows()

        print(f"\n{'=' * 70}")
        print(f"✓ Captured {i} images total")
        print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
