# Camera Calibration for Reachy Mini

This directory contains tools for calibrating the Reachy Mini camera using a Charuco board.

## Charuco Board Specifications

- Dictionary: DICT_4X4_1000
- Grid size: 11x8 squares
- Square length: 20.75mm
- Marker length: 15.58mm
- Legacy pattern: Enabled (required for proper detection)

## How the camera geometry works

The daemon captures **one camera mode only** (Lite 1920x1080, Wireless
1280x720) and shares it with every client. That stream shows a region of the
calibration frame, the `crop` (x, y, w, h):

- **Lite**: `K` is calibrated on the 3840x2592 USB mode; 1080p is the
  3840x2160 center crop, halved (`mode_crop` in `camera_constants.py`).
- **Wireless**: `K` is in native sensor pixels (4608x2592), calibrated on the
  whole sensor field. 720p is the 3072x1728 center of the sensor, 2x2 binned;
  the daemon pins that sensor mode and crop (`sensor-config`, `scaler-crop`)
  so an OS update cannot change it. Both are in `GET /api/camera/specs`.

Any other resolution an SDK client asks for with `set_resolution()` is that
stream resized on each axis. `camera_utils.intrinsics_for_resolution` builds
`K` for all of this; `media.camera.K` in the SDK uses it.

Check the sensor mode and crop libcamera uses on a Wireless with
`media-ctl -d /dev/media0 -p` while the daemon streams.

## Calibration Workflow

### 1. Acquire Calibration Images

Use `acquire.py` to capture images from the daemon's stream:

```bash
# With display (GUI mode)
python acquire.py

# Without display (headless mode - for Raspberry Pi/wireless version)
python acquire.py --headless
```

To calibrate the **whole Wireless sensor field** (as the specs are), capture
outside the daemon instead, on the robot: release the camera
(`curl -X POST localhost:8000/api/media/release`), record the full-field
binned mode, then `.../api/media/acquire` when done:

```bash
mkdir -p ~/fullfield && gst-launch-1.0 libcamerasrc \
  sensor-config="sensor/config,width=2304,height=1296,depth=10" \
  ! video/x-raw,width=2304,height=1296,format=YUY2,framerate=30/1 \
  ! videorate ! video/x-raw,framerate=1/2 ! videoconvert ! pngenc \
  ! multifilesink location=$HOME/fullfield/%03d.png
```

Then write `capture.yaml` next to the images by hand: `stream_size: [2304, 1296]`,
`crop: [0, 0, 4608, 2592]`, `calibration_size: [4608, 2592]`.

- Move the Charuco board to different positions and angles
- Cover the whole frame, corners and edges included: that is where the
  distortion is strongest (aim for 30+ images)
- GUI: press **Enter** in the camera window to capture, **'q'** to quit
- Headless: press **Enter** in the terminal to capture, type **'q'** to quit

Images are saved to `./images/`, with `capture.yaml` (stream size and sensor
crop) for the next step.

### 2. Calibrate the Camera

Run the calibration script to compute camera intrinsics and distortion coefficients:

```bash
python calibrate.py [--images-dir ./images] [--output calibration.yaml] [--visualize]
```

Options:
- `--images-dir`: Directory containing calibration images (default: ./images)
- `--output`: Output calibration file (default: calibration.yaml)
- `--min-markers`: Minimum corners per image (default: 20)
- `--visualize`: Show detected corners during processing

The script will:
- Detect Charuco corners in each image
- Perform camera calibration using rational distortion model
- Save calibration parameters to YAML file
- Display RMS reprojection error (should be < 1 pixel for good calibration)
- With `capture.yaml`, also print and save `K` in the calibration frame
  (`camera_matrix_calibration_frame`), the form `CameraSpecs.K` takes

### 3. Visualize Undistorted Feed

Check the calibration by viewing the live undistorted camera feed:

```bash
python visualize_undistorted.py [--calibration calibration.yaml]
```

Without `--calibration` it uses the SDK's own `K` and `D`. Press **'s'** to
toggle between split and full undistorted view,
**'q'** to quit. Straight lines should look straight, edges included.

Note: The undistorted view automatically crops to remove black borders (alpha=0), showing only the valid pixel region.

## Analysis Tools

- **`test_detection.py`**: Simple Charuco detection check on an image
