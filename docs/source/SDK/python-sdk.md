# Python SDK Reference

> **Heads up:** The Python and **[JavaScript](javascript-sdk.md)** SDKs both give you full control of the robot — they simply target different audiences. If you want to build apps that are easy to share (zero-install, open a link in a browser), the JavaScript/Web path is usually the better fit. The Python SDK shines for scripting, control loops, and code running directly on the robot.

> **💡 Reminder:** The SDK now auto-detects whether it should connect over USB/localhost or over the network, so `ReachyMini()` works out of the box. You can still force a mode with `ReachyMini(connection_mode="localhost_only" | "network")` if needed.

## Movement

### Basic Control (`goto_target`)
Smooth interpolation between points. You can control `head`, `antennas`, and `body_yaw`.

```python
from reachy_mini import ReachyMini
from reachy_mini.utils import create_head_pose
import numpy as np

with ReachyMini() as mini:
    # Move everything at once
    mini.goto_target(
        head=create_head_pose(z=10, mm=True),    # Up 10mm
        antennas=np.deg2rad([45, 45]),           # Antennas out
        body_yaw=np.deg2rad(30),                 # Turn body
        duration=2.0,                            # Take 2 seconds
        method="minjerk"                         # Smooth acceleration
    )
```

**Interpolation methods:** `linear`, `minjerk` (default), `ease_in_out`, `cartoon`.

### Instant Control (`set_target`)
Bypasses interpolation. Use this for high-frequency control (e.g., following a joystick or generated trajectory).

## Sensors & Media

The media architecture is described in detail in the [Media Architecture](media-architecture.md) section. Although accesssing audio and video from the SDK is similar across Reachy Mini versions, the underlying implementation differs.

### Camera 📷

The frames of the camera can be accessed as follows :

```python
from reachy_mini import ReachyMini

with ReachyMini(media_backend="default") as mini:
    frame = mini.media.get_frame()
```
The returned frame is a numpy array with shape `(height, width, 3)` and data type `uint8`.

### Head Tracking 👀

The daemon can track the closest face and turn the head to follow it (aiming at the lower third of the face). Detection runs inside the daemon.

```python
from reachy_mini import ReachyMini

with ReachyMini() as mini:
    mini.start_head_tracking()
    face = mini.get_tracked_face()  # detected, x, y in [-1, 1], roll
    mini.stop_head_tracking()
```

`start_head_tracking(weight=...)` blends tracking with application motion: `1.0` lets tracking own the head, `0.0` pauses detection (freeing the head and CPU) without stopping the tracker, so applications can toggle it cheaply per turn. See the [Head Tracking example](../examples/head_tracking.md).

### IMU 🧭

> ⚠️ The IMU is only available with the wireless version of Reachy Mini

Take a look at [this example](https://github.com/pollen-robotics/reachy_mini/tree/main/examples/imu_example.py)
```python
with ReachyMini() as mini:
    imu_data = mini.imu
    accel_x, accel_y, accel_z = imu_data["accelerometer"] # (m/s^2)
    gyro_x, gyro_y, gyro_z = imu_data["gyroscope"] # (rad/s)
    quat_w, quat_x, quat_y, quat_z = imu_data["quaternion"] # (w, x, y, z)
    temperature = imu_data["temperature"] # (°C)

```

The first `mini.imu` read subscribes your app to the 50 Hz IMU stream (it waits up to 0.5 s for a first sample), and the stream stays on until the app disconnects. Use `mini.imu` when you read the IMU continuously. For an occasional reading, ask the daemon instead, which keeps the stream off:

```python
import requests

imu_data = requests.get("http://localhost:8000/api/state/imu").json()  # None on a Lite
```


### Audio 🎙️ 🔊

Record for two seconds and play back the audio. `get_audio_sample()` returns one chunk at a time and can return `None` while the microphone starts up or between chunks.

```python
import time

import numpy as np

from reachy_mini import ReachyMini

with ReachyMini() as mini:
    chunks = []
    mini.media.start_recording()
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        chunk = mini.media.get_audio_sample()
        if chunk is None:
            time.sleep(0.005)
            continue
        chunks.append(chunk)
    mini.media.stop_recording()

    if not chunks:
        raise TimeoutError("No microphone audio received in two seconds")

    doa = mini.media.get_DoA()
    if doa is not None:
        angle, speech_detected = doa
        print(f"Direction {angle:.2f} rad, speech detected={speech_detected}")

    samples = np.concatenate(chunks, axis=0)
    mini.media.start_playing()
    mini.media.push_audio_sample(samples)
    time.sleep(len(samples) / mini.media.get_output_audio_samplerate())
    mini.media.stop_playing()
```

**Audio data format**
- `get_audio_sample()` returns a `float32` NumPy array of shape `(frames, 2)` when audio is available. Concatenating along axis 0 keeps the channels separate.
- `push_audio_sample()` accepts `float32` arrays of shape `(frames,)`, `(frames, 1)` or `(frames, 2)`.

The local and WebRTC backends both capture and play audio at 16 kHz, so this example needs no resampling. Use `get_input_audio_samplerate()` and `get_output_audio_samplerate()` to check the rates, and `get_input_channels()` and `get_output_channels()` to check the channel counts.

> **⚠️ Note:** `push_audio_sample()` returns immediately. The example waits for the duration of the recorded frames before stopping playback.

`get_DoA()` reads the direction of arrival from a local USB microphone array and can return `None`. The angle is 0 on the left, π/2 in front or behind, and π on the right. For a remote robot, query the daemon's `/api/state/doa` endpoint as in [Sound Direction of Arrival](../examples/sound_doa.md).

## Media Backend Options

Choose the appropriate media backend based on your Reachy Mini version and requirements:

- `media_backend="default"` - Auto-detects the best backend: LOCAL when running on the same machine as the daemon, WEBRTC when remote (recommended for most users).
- `media_backend="local"` - Forces the LOCAL backend (GStreamer IPC camera + GStreamer audio). Use when running on the same machine as the daemon.
- `media_backend="webrtc"` - Forces the WEBRTC backend. The daemon streams H.264 video and Opus audio over WebRTC to the client.
- `media_backend="no_media"` - Deactivates the media manager and tells the daemon to release camera and audio hardware. Use this when you need direct access via OpenCV, sounddevice, or any other external library. The hardware is automatically re-acquired when the context manager exits. See [Media Architecture - Disabling Media](media-architecture.md#disabling-media--direct-hardware-access) and the [Custom Media Manager](../examples/custom_media_manager.md) example.

> **💡 Tip:** For most setups, the backend is automatically selected based on whether you're running locally or remotely. No need to specify the `media_backend` value!

> **💡 Tip:** The WebRTC backend requires GStreamer to be installed on the client machine. See [GStreamer Installation](gstreamer-installation.md). It ships as Python wheels on macOS and Windows, so it works out of the box there; Linux requires a manual installation.

## Recording Moves
You can record a motion by moving the robot (compliant mode) or sending commands, and save it for later replay.

```python
from reachy_mini import ReachyMini
with ReachyMini() as mini:
    mini.start_recording()
    # ... robot moves ...
    recorded_data = mini.stop_recording()
```

## Next Steps
* **[Browse the Examples Folder](https://github.com/pollen-robotics/reachy_mini/tree/main/examples)**
* **[AI Integrations](integration.md)**: Connect LLMs, build Apps, and publish to Hugging Face.
* **[Core Concepts](core-concept.md)**: Architecture, coordinate systems, and safety limits.

## ❓ Troubleshooting

Encountering an issue? 👉 **[Check the Troubleshooting & FAQ Guide](../troubleshooting.md)**
