# Skill: Testing Apps

## When to Use

- Before considering an app "done"
- After making significant changes
- When debugging issues

---

## Know the User's Setup First

If not recorded in `agents.local.md`, ask:

> "What type of Reachy Mini do you have: **Lite** or **Wireless**?"

This affects how testing works.

---

## Step 1: Prepare the Robot

**The daemon must be running before your app can connect.**

Ask the user how they want to test:

| Test mode | Lite | Wireless |
|-----------|------|----------|
| **Simulation** | Start daemon: `reachy-mini-daemon --sim` | Start daemon: `reachy-mini-daemon --sim` |
| **Physical robot** | Start daemon: `reachy-mini-daemon` | Turn on robot (daemon runs automatically) |

**Important:**
- Make sure no other daemon is already running
- For Wireless, the daemon starts automatically on boot - just power on and wait for WiFi

Wait for user to confirm they're ready.

---

## Step 2: Run the App

Run it directly through its app entry point:

```bash
cd ~/reachy_mini_apps/my_app
python -m my_app.main
```

Or if the app has a different entry point, use that.

---

## Step 3: Check for Issues

### Immediate crashes

- Import errors?
- Missing dependencies?
- Syntax errors?

### Runtime issues

- Does the control loop run without exceptions?
- Are there type errors or None values?
- Does motion look correct?

### Behavioral issues

- Does the app do what the user requested?
- Are there edge cases not handled?
- Does it exit cleanly?

---

## Testing Checklist

- [ ] App starts without crashing
- [ ] No import errors
- [ ] No missing dependencies
- [ ] Control loop runs (if applicable)
- [ ] Basic functionality works
- [ ] App exits cleanly (Ctrl+C or natural end)
- [ ] No error messages in console

---

## Simulation Limitations

The simulation tests the app, not the robot's hardware. It replaces the camera with an image of the 3D scene (`--sim`) or the computer's webcam (`--mockup-sim`), and the sound with the computer's microphone and speakers.

These still need a real robot:
- Built-in face tracking, and the robot's own camera
- The robot's microphones and speaker, and the direction of a voice
- Physical antenna button presses
- Real motor behavior

For these features, tell the user they'll need to test on physical hardware. All modes are compared in `docs/source/platforms/simulation/get_started.md`.

---

## Automated Tests

Keep the app's logic in plain functions and test them with `pytest`: no daemon needed.

When a test needs a robot, start a daemon without window, MuJoCo, camera or sound:

```bash
reachy-mini-daemon --mockup-sim --no-media
```

Then connect without media:

```python
from reachy_mini import ReachyMini
from reachy_mini.utils import create_head_pose


def test_head_turns() -> None:
    target = create_head_pose(yaw=20, degrees=True)
    with ReachyMini(media_backend="no_media") as mini:
        mini.goto_target(head=target, duration=0.5)
        assert abs(mini.get_current_head_pose() - target).max() < 0.01
```

---

## Quick Smoke Test

If you just want to verify the app doesn't crash immediately:

```bash
# Run with timeout (Linux/macOS)
timeout 5 python -m my_app.main

# Or on Windows PowerShell
# $p = Start-Process python -ArgumentList "-m","my_app.main" -PassThru
# Wait-Process -Id $p.Id -Timeout 5 -ErrorAction SilentlyContinue
# Stop-Process -Id $p.Id -ErrorAction SilentlyContinue
```

---

## Fix and Repeat

If issues are found:
1. Fix the issue
2. Run the app again
3. Repeat until it runs cleanly

Only mark the app as done when testing passes.
