# Head Tracking

This example enables daemon-side head tracking: Reachy Mini turns its head to follow the closest face, aiming at the lower third of the face. Detection runs inside the daemon (YuNet on ONNX Runtime), so the script only toggles tracking and polls the latest face target.

Run with:
```bash
python head_tracking.py
```

`start_head_tracking(weight=...)` accepts a blend factor: `1.0` lets tracking own the head, `0.0` pauses detection (freeing the head and CPU) without stopping the tracker — useful to hand the head back to an application between conversation turns.

`start_head_tracking(sound=...)` (default `True`) also uses the microphone array: the head turns toward a voice when no face is visible, and toward someone talking from the side while the tracked face stays silent. Pass `sound=False` to track faces only, for instance in a noisy room. Calling `start_head_tracking` again while tracking runs switches it on the fly.

Limits of voice following: the microphone array reports a direction and whether it hears speech, not who is speaking.

- A TV, radio or podcast pulls the head like a person. When the head finds no face toward a voice that keeps talking, it ignores that direction for 30 s, then the source can pull it again.
- The array cannot tell front from back: a voice behind the robot is taken as coming from the side, or from straight ahead when it is right behind (the head then looks up and finds nobody).
- In a quiet room the array sometimes reports speech straight ahead; the head may then look up briefly.

<literalinclude>
{"path": "../../../examples/head_tracking.py",
"language": "python",
"start-after": "START doc_example",
"end-before": "END doc_example"
}
</literalinclude>

## Record and replay a tracking session

To find out why the head moved, the daemon can record what tracking sees and decides, and you can replay it in [Rerun](https://rerun.io) with the robot model.

1. **Record.** Set `REACHY_TRACKING_RECORD` to a folder in the daemon's environment. Each time tracking starts, it writes a session folder there at 10 Hz: the detector's pictures, the faces found, the microphone array's readings, the tracking decisions and the robot's joints. `REACHY_TRACKING_RECORD_IMAGES` stores the pictures as `raw` (default, about 100 MB per minute), `jpeg` (about 18 MB per minute) or `none`. Recording never blocks tracking: on a Wireless (CM4) it costs about 1% of a core in `raw` and 6% in `jpeg`.
   - Lite or simulation: `REACHY_TRACKING_RECORD=~/tracking_sessions reachy-mini-daemon`.
   - Wireless: run `sudo systemctl edit reachy-mini-daemon`, add `Environment=REACHY_TRACKING_RECORD=/home/pollen/tracking_sessions` under `[Service]`, then `sudo systemctl restart reachy-mini-daemon`. Remove it when you are done, as sessions fill the disk.
2. **Copy** a session to your computer, for example `scp -r pollen@reachy-mini.local:tracking_sessions/20261214_155847 .`.
3. **Replay** it: install the extras with `pip install "reachy-mini[rerun,placo_kinematics]"`, then run `python -m reachy_mini.tools.tracking_replay 20261214_155847`. Add `--save session.rrd` to write a Rerun file instead of opening the viewer.

The replay shows, on one timeline:

- the robot posed from its recorded joints, with arrows from the head: where it points (white), the faces seen (green), each speech reading (orange) and where tracking aimed (blue);
- the camera picture with the detected faces and their scores;
- an attention map rebuilt from the same faces and voices: where someone may be, as a flat image and as a dome around the head, with its strongest point (magenta). It only helps reading the session, it does not drive the head;
- plots of the voice direction, speech flag, detection time and head yaw, and a log of the tracking events (voice search, ignored direction).
