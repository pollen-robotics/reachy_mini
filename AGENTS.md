# Reachy Mini Development Guide for AI Agents

This guide helps AI agents assist users in developing Reachy Mini applications.

---

## Agent Behavior

### FIRST: Check for agents.local.md

**Before doing anything else**, search for `agents.local.md` in your working directory (the folder where the app lives or will be created — not the reachy_mini repo clone):

```
IF agents.local.md exists:
    Read it immediately
    It contains user configuration and session context
ELSE:
    → Python path: run skills/setup-environment.md to set up the environment
    → JS path: skip it (Node.js is all you need), just create agents.local.md in that working directory
```

This file stores the user's robot type, preferences, and setup status. Always check it first.

### Be a Teacher

Unless the user explicitly requests otherwise:
- Explain concepts as you go
- Encourage questions ("Let me know if you'd like more detail on any of this")
- Guide non-technical users through each step
- Don't assume prior knowledge

### Two App Flavours — Default to JS, Python for developers

Reachy Mini supports two app types. **Default to a JS (Live/Web) app** unless the user explicitly wants on-robot Python, or has a need that only Python can cover (Python-only libraries, heavy on-robot ML, files or other programs on the robot). A JS app that must run on the robot by itself gets a robot module (third row).

| Flavour | Default for | Where it runs | Constraints |
|---|---|---|---|
| **JS app (recommended)** | End-users, shareable-by-URL experiences, anyone who wants "open a link, use the robot". Remote launch, zero-install, streaming A/V UIs. | Static HF Space; reaches the robot over WebRTC via the central signaling server. | A page only runs while a browser tab is open, needs internet and an HF account for every session; one controlling session per robot. Works on Wireless and Lite. |
| **Standalone JS app** (a JS app with a robot module) | Apps that must run unattended or always-on: schedules, idle behaviours, reactions to sensors, the robot's startup app. | Same Space; its robot module runs on the robot itself (sandboxed Deno), its page is a remote, also served by the robot on the home network. | Needs a daemon with robot modules. The module is sandboxed: no files, no local network, no Python libraries. See [Standalone JS apps](#standalone-js-apps-code-that-runs-on-the-robot). |
| **Python app** | Developer tools, heavy on-robot ML, Python-only libraries. | Robot owner's machine (laptop / CM4), optionally with a bundled web UI. | Pick it when the robot-side code needs what a module's sandbox refuses: Python libraries, files or programs on the robot, or being reachable by other local services (e.g. Home Assistant). |

They coexist — a Python app can bundle a browser UI, and a JS app can call the Python daemon's REST API.

**When unsure, start JS.** If the user later discovers they need on-robot compute they can graduate to a Python app; the reverse migration is rarely needed.

Confirm the choice with the user up front, then jump to the corresponding section:
- JS path → [Live/Web/JS Apps](#livewebjs-apps)
- Python path → instructions below

---

**Python path (for developers):**

- **NEVER create app folders manually** — use `reachy-mini-app-assistant`.
- **If a command fails**, ask the user to run it in their terminal — don't attempt complex workarounds.

```bash
# Default template (minimal app - good for most cases):
reachy-mini-app-assistant create <app_name> <path> --publish

# Conversation template (for LLM integration, speech, making robot talk):
reachy-mini-app-assistant create --template conversation <app_name> <path> --publish
```

Python apps put web UIs in `static/`. See `skills/create-app.md` for details.

### Always Create plan.md Before Coding

Before implementing any app:
1. Create `plan.md` in the app directory
2. Write your understanding of what the user wants
3. List your technical approach
4. Ask clarifying questions and provide answer fields inside `plan.md`
5. Wait for answers before coding

### Keep Notes in agents.local.md

Use `agents.local.md` to store:
- User's robot type (Lite/Wireless)
- Environment preferences
- Useful context for future sessions
- Keep it concise

---

## Robot Basics

**Reachy Mini** is a small expressive robot:

| Component | Description |
|-----------|-------------|
| **Head** | 6 DOF: x, y, z, roll, pitch, yaw (via Stewart platform) |
| **Body** | Rotation around vertical axis |
| **Antennas** | 2 motors, also usable as physical buttons |

**Hardware variants:**
- **Lite**: USB connection to laptop (full compute power)
- **Wireless**: Onboard CM4, connects via WiFi (limited compute)

---

## SDK Essentials

### Connection

```python
from reachy_mini import ReachyMini

with ReachyMini() as mini:
    # Your code here
```

### Two Motion Methods

| Method | Use when |
|--------|----------|
| `goto_target()` | **Default** - smooth interpolation for gestures that last at least 0.5s each |
| `set_target()` | Real-time control loops (e.g. tracking) at 10Hz+ |

### Basic Example

See and run `examples/minimal_demo.py` - demonstrates connection, head motion, and antenna control.

### Before Writing Code

- Read `docs/source/SDK/python-sdk.md` for API overview
- Skim `src/reachy_mini/reachy_mini.py` for method signatures and docstrings
- Check `examples/` for runnable code patterns

---

## Live/Web/JS Apps

> ### START HERE: [`ts/APP_CREATION_GUIDE.md`](ts/APP_CREATION_GUIDE.md)
>
> That guide is the **single source of truth** for building a Reachy Mini JS app: scaffolding, `public/icon.svg`, host shell, `sdk: static` deploy, `mountHost()` / `connectToHost()` API, local dev, FAQ, and the host ↔ embed architecture reference. Everything that used to live in `SPEC.md` and `APP_AUTHOR_GUIDE.md` is folded in.
>
> **SDK pin**: all reference apps pin the latest stable `@pollen-robotics/reachy-mini-sdk` release from [npm](https://www.npmjs.com/package/@pollen-robotics/reachy-mini-sdk). Install with `npm install @pollen-robotics/reachy-mini-sdk@latest`. See [§10 SDK version pinning](ts/APP_CREATION_GUIDE.md#10-sdk-version-pinning).

Browser apps that drive a Reachy Mini over WebRTC, deployed as Hugging Face Spaces. Any HF-authenticated user opens the Space URL from anywhere and reaches any robot they have access to, through the central signaling server.

**What this flavour unlocks:**

- **Zero-install sharing** - the Space URL *is* the product. No LAN, no USB, no local daemon on the end-user side.
- **Off-robot compute** - work lives in the browser or the Space backend; the robot stays a pure IO device.
- **Bidirectional media** - robot camera/mic → browser; optionally user's mic → robot speaker.
- **Free OAuth + robot picker + top bar + leave flow** via the host shell (`@pollen-robotics/reachy-mini-sdk/host`). You only write the app's UI; use any framework you want inside the iframe.

> **Agent shortcut**: to scaffold a JS app fast (any author profile, "vibe coding"), read [`skills/create-js-app.md`](skills/create-js-app.md) first - it gives the golden path, the Always/Ask-First/Never boundaries, a copy-paste scaffold with animation best-practices pre-wired, and a definition of done. Use [`ts/APP_CREATION_GUIDE.md`](ts/APP_CREATION_GUIDE.md) as the deep reference it points into.

### Clone a reference app and trim

| Reference app | Stack | Use it for |
|---|---|---|
| [`tfrere/minimal-conversation`](https://huggingface.co/spaces/tfrere/minimal-conversation) | **Vanilla TS + Vite** | Smallest runtime, zero framework. |
| [`pollen-robotics/emotions`](https://huggingface.co/spaces/pollen-robotics/emotions) | React 19 + MUI 7 + Vite | UI-rich apps (rich components, theming, deep links). |
| [`pollen-robotics/telepresence`](https://huggingface.co/spaces/pollen-robotics/telepresence) | React 19 + MUI 7 + Vite | Camera / media-stream apps. |
| [`pollen-robotics/sdk-js-demo-app`](https://huggingface.co/spaces/pollen-robotics/sdk-js-demo-app) | Vanilla TS + Vite | Tour of every SDK primitive (camera, 3D pose view, moves, conversation). |
| [`pollen-robotics/reachy-mini-js-template`](https://huggingface.co/spaces/pollen-robotics/reachy-mini-js-template) | **Bare HTML, no build** | Smallest correct starting point: one `index.html` with short recipes (robot mic, head poses, emotions, app audio on the robot speaker, record & replay, head tracking, clean leave). |

These are kept in lockstep with every SDK release. **Mimicking them is the fastest path to a working app.** The 3-file contract, deploy steps, gotchas, and SDK pin all live in [`ts/APP_CREATION_GUIDE.md`](ts/APP_CREATION_GUIDE.md) - read it before scaffolding anything non-trivial.

> **One non-negotiable**: write `plan.md` first (same rule as Python apps) and wait for user approval before scaffolding.

### Mobile-first by default

Unless the user explicitly asks for a desktop-only / kiosk / dev-tool UI, **assume the app will be opened on a smartphone**. The Space URL is shareable, and "open this link on your phone and play with the robot" is the most common end-user flow. The reference apps are already responsive; cloning them gets you the mobile baseline for free - don't undo it by hardcoding desktop widths. Use the viewport meta with `width=device-width, initial-scale=1, viewport-fit=cover`, fluid `rem` / `vh` / `vw` units, touch hit targets ≥ 44×44 px, no hover-only affordances, and test in Chrome devtools' phone emulation before declaring the app done.

### SDK runtime API (motion + media + daemon-side playback)

Once `connectToHost()` resolves you get a live `ReachyMini` instance (`handle.reachy`). The full method/event reference lives in [`docs/source/SDK/javascript-sdk.md`](docs/source/SDK/javascript-sdk.md). The quick mental model:

- **Motion (degrees)**: `setHeadRpyDeg(r, p, y)`, `setAntennasDeg(right, left)`, `setBodyYawDeg(yaw)`. Atomic raw-units: `setTarget({ head?: number[16], antennas?: [rRad, lRad], body_yaw?: rad })`. The head matrix is in world frame, so `body_yaw` alone pivots the body under the head — to make the head follow the body, ship a `head` matrix in the same call with the body delta added to the head yaw. Use your own last-commanded buffer as the baseline, not telemetry (lags by one RTT).
- **Recorded-move playback (daemon-side, single-clock A/V sync)**: `playMove(motion, { audioBlob?, audioLeadMs? = -100 })` → `{finished|cancelled|error}`. `cancelMove()` stops mid-play. For record-time flows: `uploadAudio(blob)` returns `uploadId`, then `playUploadedAudio(uploadId)` resolves on the daemon's `started` broadcast (sync anchor). **Use these instead of hand-rolling `sendRaw` chunked uploads.**
- **Audio**: `setAudioMuted(bool)`, `setMicMuted(bool)`, `getVolume()` / `setVolume(0-100)`, `getMicrophoneVolume()` / `setMicrophoneVolume(0-100)`. `playSound(file)`.
- **Wake / torque**: `setMotorMode("enabled"|"disabled"|"gravity_compensation")`, `wakeUp()` / `gotoSleep()` / `isAwake()` / `ensureAwake()`. `gravity_compensation` needs the Placo engine, absent on stock Wireless robots — for move-by-hand apps use `"disabled"`.
- **Media flow**: `<video>` passed to `handle.media.attachVideo()` receives the **robot's** camera/mic over WebRTC (in a standalone `mountHost` app, use `reachy.attachVideo()`). Do NOT call `navigator.mediaDevices.getUserMedia()` to read robot media - that grabs the user's *own* laptop camera. Robot audio arrives without any flag; `enableMicrophone: true` on `mountHost()` only lets the app use the *user's* microphone. The robot's mic track also works for **voice input / speech recognition entirely in-browser** — no server needed: feed it to `SpeechRecognition.start(track)` (Chrome 135+), a client-side ASR model, or the HF realtime backend; [`tfrere/minimal-conversation`](https://huggingface.co/spaces/tfrere/minimal-conversation) is a full static voice app doing exactly this.
- **Events**: `connected`, `disconnected`, `robotsChanged`, `streaming`, `sessionStopped`, `sessionRejected` (robot busy - inspect `e.detail.activeApp`), `state` (every ~500 ms), `videoTrack`, `micSupported`, `error`.
- **Math utilities**: `rpyToMatrix`, `matrixToRpy`, `degToRad`, `radToDeg`.
- **Motion utilities** (subpath `@pollen-robotics/reachy-mini-sdk/animation`): `Pose` / `PartialPose` types, `INIT_POSE` safe-rest constant, `distanceBetweenPoses` (per-channel raw distance, head in magic-mm), `scaledDuration` → `{ duration, limiter, perChannel }` (synchronous client-side duration math, mirrors the daemon so you can sync audio cues without an RPC), `safelyReturnToPose(reachy)` (canonical `onLeave` one-liner: enables torque safely, computes scaled duration, dispatches goto to `INIT_POSE`, returns synchronously after dispatch), `installShutdownHandler(reachy)` (**standalone apps only** - host-shell apps use `handle.onLeave()` instead, mixing both double-fires the goto). Full recipe and anti-patterns: [§14 of the JS App Creation Guide](ts/APP_CREATION_GUIDE.md#14-robotics-best-practices).

**The host owns all teardown** - never call `reachy.stopSession()` yourself, register an `onLeave` callback instead. For the canonical `onLeave` body, see [§14.3](ts/APP_CREATION_GUIDE.md#143-safe-return-to-home-pose-safelyreturntopose).

### Alternative: bare HTML + CDN (no bundler)

For prototypes, learners, or anyone who'd rather not run `npm install`, a JS app can ship as a single `index.html` that imports the SDK from jsDelivr. No `package.json`, no `app_build_command`, no build step. Two sub-variants exist in the wild:

- **Modern (recommended for new apps)**: import the npm SDK from `cdn.jsdelivr.net/npm/@pollen-robotics/reachy-mini-sdk@<sha>/+esm` and use the host shell (`mountHost` + `connectToHost`). Same OAuth / picker / top bar / mode-B handoff as the bundled path - the host shell is identical, just loaded from the CDN instead of npm.
- **Legacy single-file (pre-host-shell)**: import the SDK bundle from `cdn.jsdelivr.net/gh/pollen-robotics/reachy_mini@<tag>/js/reachy-mini.js`, instantiate `new ReachyMini(...)` directly, render your own picker / gate / top bar. Useful when you want full control over the pre-session UI; otherwise prefer the modern variant.

The two variants are interoperable at the daemon level - they hit the same REST + WebRTC surface, so the motion API (`setTarget`, `setMotorMode`, `gotoTarget`, `setHeadRpyDeg`, `setAntennasDeg`, etc.) is identical on both. Migrating an existing legacy app to the modern host shell is a four-step swap that leaves motion code untouched.

Full recipe (frontmatter, CDN imports, scaling guidance, when to graduate to Vite, legacy -> modern migration): [§11.5 of the App Creation Guide](ts/APP_CREATION_GUIDE.md#115-alternative-bare-html--cdn-no-bundler).

### Standalone JS apps: code that runs on the robot

A JS app can ship a **robot module**: one bundled JS file that the robot's daemon runs by itself, in a sandboxed Deno process next to the motors. The app's page then becomes a remote: it calls the module's methods and shows its state. With a module, a JS app keeps going with the phone locked or closed, works without internet, has its page served by the robot itself on the home network (no account, no phone app), and can be the robot's startup app.

**Read first:** [`examples/js_robot_module/README.md`](examples/js_robot_module/README.md) (the contract, the manifest, camera/mic/speaker, install, sandbox) and [`examples/js_robot_module/alive.ts`](examples/js_robot_module/alive.ts).

**Pick it** when the app must run unattended (a schedule, an idle behaviour, reacting to the antennas or the microphone) or start by itself. Keep a page-only app when everything happens while someone looks at the page.

**Layout:** a Vite JS app (scaffold it as in [`skills/create-js-app.md`](skills/create-js-app.md)) plus:

```
robot/robot.ts            # export default defineRobotApp({ state, methods, start, stop })
public/reachy_mini.json   # {"manifest_version": 1, "robot": {"entry": "robot.js", "lifetime": "resident", ...}}
vite.config.ts            # plugins: [reachyMiniSite()] from '@pollen-robotics/reachy-mini-sdk/vite'
```

The `build` script bundles the module into `public/` before the page build, which then ships it: `esbuild robot/robot.ts --bundle --format=esm --outfile=public/robot.js && vite build` (add `esbuild` to the dev dependencies). After a build, `dist/reachy_mini.json` has a `robot` and a `site` section, and `dist/robot.js` exists. Push source only, as for any JS app: Hugging Face runs the build. Hugging Face builds static Spaces only for accounts with credits (otherwise the Space stops in `CONFIG_ERROR`, "Static space builds require credits"): without credits, run the build yourself and push `dist/` with the source, keeping `app_file: dist/index.html` and dropping `app_build_command`. The Space then serves `dist/` at its root, which is what the robot installs from. The robot module imports `defineRobotApp` from `@pollen-robotics/reachy-mini-sdk/robot` (types only: it adds nothing to the bundle).

Robot modules need `@pollen-robotics/reachy-mini-sdk` with the `/robot` and `/vite` entry points: the release published with the daemon that runs robot modules, or later.

Tag the Space `reachy_mini_js_app` only: a Space tagged both `reachy_mini_python_app` and `reachy_mini_js_app` installs as a Python app.

**In the module:**

- The module owns the behaviour and the state; the page only calls methods (`app.call`) and renders the state (`app.onState`). Whatever must go on with the page closed lives in the module.
- `"lifetime": "resident"` keeps it running when the last page closes; `"session"` stops it 15 s later.
- `ctx.reachy` is the SDK object a page gets (`setTarget`, `gotoTarget`, `setMotorMode`, `robotState`, ...; the fields of `robotState` are in `ts/lib/types.ts`, `RobotState`). Robot camera/mic/speaker: `ctx.media`. For camera frames, ask `format: 'rgb'` to work on the pixels; keep the default `jpeg` to send the image on (a vision API, say): a JPEG the module decodes is an encode and a decode for nothing. `wakeUp()` and `gotoSleep()` also play the daemon's wake-up and go-to-sleep sounds; for silent moves, use `gotoTarget` and `setMotorMode`.
- Most commands are sent without waiting for the daemon (`gotoTarget`, `playRecordedMove`, ... return `true` once sent). To know the daemon accepted a command or finished it, send it with `await ctx.reachy.request({ type: '<command>', ... })`, which resolves with the daemon's reply (`null` after 4 s; pass `{ timeoutMs }` for longer ones): `goto_target` replies once the move is done, `play_recorded_move` once the move is loaded and started, with `status: "error"` and the reason when it is refused. The command names and fields are in `src/reachy_mini/io/protocol.py`.
- Wait with `await ctx.sleep(ms)` and loop with `ctx.every(periodMs, fn)`: both stop with the app. The module has one thread: keep handlers short, never busy-wait.
- `stop()` runs when the app is stopped, after `ctx.signal` is aborted, so `ctx.sleep` already rejects there (use a plain `setTimeout` for a last move), and it has 5 s before the process exits. Then the daemon stops any move still running and puts the robot back to its zero pose, unless the robot is in the sleep pose, which it leaves with the motors off.
- A module can't end itself, and it stops when the daemon stops: it starts again only from a page's Start or as the startup app.
- State a page reads is the last state pushed: fields that change with time (a countdown, a position) are stale between pushes. Push them now and then while they matter (`ctx.every`), or send times the page counts from.
- Settings: `localStorage`, the app's own, kept across restarts and updates.
- Internet: `fetch` reaches only the hosts the manifest lists in `net` (`huggingface.co` to read a dataset's files, say), on port 443 (HTTPS, WSS). No local network, no daemon REST API, no file system.
- Recorded moves with their sound (dances, emotions: any dataset in the SDK's recorded-move format, `<id>.json` + `<id>.wav`): list the dataset in the manifest's `datasets`, warm it up with `await ctx.reachy.preloadDatasetAndWait(dataset)`, then `ctx.reachy.playRecordedMove(id, { dataset, initialGotoDuration })` plays motion and sound together on the daemon's clock (there is no offset to tune between them). `ctx.reachy.robotState.is_move_running` turns false when the move ends, and `ctx.reachy.stopMove()` stops it, sound included. `datasets` is an exact list: a dataset the user picks at run time is refused unless the manifest lists it. To list a dataset's moves, `fetch` the Hub API (`https://huggingface.co/api/datasets/<owner>/<name>/tree/main`, with `huggingface.co` in `net`); a module has no Hugging Face token, so it can't list a private dataset.
- Time zone: `Date` and `Intl` use the robot's, which may not be the user's. For times of day (a daily window, say), keep the zone the page sends.
- `ctx.log(...)` goes to the daemon's journal and to pages listening with `app.onLog`.
- Leave the robot's volume alone unless the user asked the app to set it.

**The page:**

```ts
import { startRobotApp } from '@pollen-robotics/reachy-mini-sdk';
import { connectToHost } from '@pollen-robotics/reachy-mini-sdk/host/embed';
import type robot from '../robot/robot';

const { reachy } = await connectToHost({ wakeAndSleep: false });
const app = await startRobotApp<typeof robot>(reachy, { name: '<the Space repo name>' });
app.onState((s) => render(s));
await app.call('playNow', {});
```

`startRobotApp` starts the installed module or attaches to the running one. It stops any other app that is running first, and throws when the app isn't installed: check `apps.status` and `apps.list_installed` (JSON-RPC, `reachy.rpcCall`) before calling it, and ask before replacing another app. The app's name on the robot is its Space repo name: a page opened from the Space reads it from the Space id, one served by the robot from `readLanConfig().app`.

The same page works opened from the Space or the phone app (WebRTC, through the host shell) and opened from the robot (`custom_app_lan_url` in `apps.list_installed`, `http://reachy-mini.local:8100/` and up). On the robot-served page there are no video or audio streams (media belongs to the module), and the daemon only answers `app.*` and `apps.{status,list_installed,start,stop,restart}`: no install or update from there. The robot serves it over plain HTTP, where browsers give a page no microphone or camera (they need HTTPS): a page that uses the phone's microphone (speech recognition included) or camera works opened from the Space, not from the robot, and the phone app's "Open app interface" opens the robot's copy.

Call `connectToHost({ wakeAndSleep: false })` in a module's page. By default the host shell wakes the robot (with the wake-up sound) when the page opens and puts it to sleep with the motors off when the user leaves, which would cut into what the module is doing. For the same reason, don't register `safelyReturnToPose` on leave (unlike `skills/create-js-app.md`): `onLeave` only detaches. The phone's power-off, and leaving the robot in the phone app, still stop the app, as they stop any app.

**Run it by itself:** a page's Start, or make it the startup app (`PUT /api/apps/startup-app {"startup_app": "<name>", "triggers": ["boot"]}`; `"antenna"` starts it on an antenna touch instead, and leaving `triggers` out means both): the robot then starts it with no client, and keeps it running whatever its `lifetime`.

**Test it:**

1. Without a robot: `defineRobotApp` returns a plain object, so unit-test `methods`, `start` and `stop` with a fake `ctx`: a stub `reachy` that records commands, a `setState` that records, and a simulated clock that the test moves forward (`ctx.sleep` and the module's own timers wait on it; `ctx.sleep` rejects once the app is stopped, as on the robot). Give the module its clock, `fetch` and `localStorage` as parameters so tests can replace them.
2. `npm run build`, and check `dist/reachy_mini.json` and `dist/robot.js` as above.
3. On a robot: the daemon installs a JS app from its Space only (public, `sdk: static`, tagged `reachy_mini_js_app`), so the Space must be pushed first: ask the owner before creating or pushing one. Install with `POST http://<robot>:8000/api/apps/install` and the body `{"name": "<repo>", "source_kind": "hf_space", "extra": {"id": "<owner>/<repo>", "sdk": "static", "tags": ["reachy_mini_js_app"]}}`, poll `GET /api/apps/job-status/<job_id>`, then open the page.

---

## REST API

The daemon exposes an HTTP/WebSocket API at `http://{daemon-ip}:8000/api`.

> REST and the JS SDK's WebRTC data channel are **sibling transports** into the same `process_command()` backend on the daemon — WebRTC is a JSON subset (motion, audio, state). Commands you send from JS (`setHeadRpyDeg`, `setAntennasDeg`, …) reach the same handler as the corresponding REST endpoints; picking one transport or the other is a deployment choice, not a functional one.

- **Lite**: `localhost:8000` (daemon runs on your machine)
- **Wireless**: `reachy-mini.local:8000` or the robot's IP address

**Use REST API for:** Web UIs, non-Python clients, remote control, AI/LLM integration via HTTP.

**Interactive docs:** `http://{daemon-ip}:8000/docs` (when daemon is running)

See `skills/rest-api.md` for details.

---

## Platform Compatibility

| Setup | Compute | Camera | Notes |
|-------|---------|--------|-------|
| **Lite** | Full (laptop) | Direct USB | Most flexible, best for dev |
| **Wireless (local)** | Limited (CM4) | Direct | Memory/CPU constrained |
| **Wireless (streamed)** | Full (laptop) | Via network | Some tracking quality loss |
| **Simulation** | Full | N/A | Can't test camera features |

---

## Safety Limits

| Joint | Range |
|-------|-------|
| Head pitch/roll | [-40, +40] degrees |
| Head yaw | [-180, +180] degrees |
| Body yaw | [-160, +160] degrees |
| Yaw delta (head - body) | Max 65° difference |

Gentle collisions with body are safe. SDK clamps values automatically.

For coordinate systems and architecture details, see `docs/source/SDK/core-concept.md`.

---

## Example Apps

| App | Key Patterns | Source |
|-----|--------------|--------|
| **reachy_mini_conversation_app** | AI integration, control loops, LLM tools | [GitHub](https://github.com/pollen-robotics/reachy_mini_conversation_app) |
| **marionette** | Recording motion, safe torque, HF dataset | [HF Space](https://huggingface.co/spaces/RemiFabre/marionette) |
| **fire_nation_attacked** | Head-as-controller, leaderboards, games | [HF Space](https://huggingface.co/spaces/RemiFabre/fire_nation_attacked) |
| **spaceship_game** | Head-as-joystick, antenna buttons | [HF Space](https://huggingface.co/spaces/apirrone/spaceship_game) |
| **reachy_mini_radio** | Antenna interaction pattern | [HF Space](https://huggingface.co/spaces/pollen-robotics/reachy_mini_radio) |
| **reachy_mini_simon** | No-GUI pattern (antenna to start) | [HF Space](https://huggingface.co/spaces/apirrone/reachy_mini_simon) |
| **hand_tracker_v2** | Camera-based control loop | [HF Space](https://huggingface.co/spaces/pollen-robotics/hand_tracker_v2) |
| **reachy_mini_dances_library** | Symbolic motion definition | [GitHub](https://github.com/pollen-robotics/reachy_mini_dances_library) |

---

## Documentation

| Topic | File |
|-------|------|
| **Build a JS app (single source of truth)** | **[`ts/APP_CREATION_GUIDE.md`](ts/APP_CREATION_GUIDE.md)** |
| JavaScript SDK runtime API (motion, events, daemon-side playback) | [`docs/source/SDK/javascript-sdk.md`](docs/source/SDK/javascript-sdk.md) |
| Robot modules (JS code that runs on the robot) | [`examples/js_robot_module/README.md`](examples/js_robot_module/README.md) |
| Quickstart | `docs/source/SDK/quickstart.md` |
| Python SDK | `docs/source/SDK/python-sdk.md` |
| Core concepts | `docs/source/SDK/core-concept.md` |
| Media architecture (WebRTC / GStreamer) | `docs/source/SDK/media-architecture.md` |
| AI integration | `docs/source/SDK/integration.md` |
| Troubleshooting | `docs/source/troubleshooting.md` |

For platform-specific guides (Lite, Wireless, Simulation), see `docs/source/platforms/`.

**Changing the daemon itself** (REST API, JSON-RPC relay, app manager, media):
see [`docs/AGENT_TESTING.md`](docs/AGENT_TESTING.md) for unit tests, putting a branch
on a robot, and observing it.

**Releasing the package:** see [`RELEASE.md`](RELEASE.md) — the `Release` workflow
(`workflow_dispatch`, modes `minor-prerelease` / `minor-release` / `patch-release`)
handles version bump, tag, PyPI publish, AI release notes, and downstream RC testing.

---

## Skills Reference

Read these files in `skills/` when you need detailed knowledge:

| Skill | When to use |
|-------|-------------|
| **setup-environment.md** | First session, no `agents.local.md` exists |
| **create-js-app.md** | Creating a browser/JS app (HF Space, host shell + SDK) - the agent-first golden path for vibe-coding shareable apps. For code that runs on the robot, add a robot module: [Standalone JS apps](#standalone-js-apps-code-that-runs-on-the-robot) |
| **create-app.md** | Creating a new on-robot Python app with `reachy-mini-app-assistant` |
| **control-loops.md** | Building real-time reactive apps (tracking, games) |
| **motion-philosophy.md** | Choosing between `goto_target` and `set_target` |
| **safe-torque.md** | Enabling/disabling motors without jerky motion |
| **ai-integration.md** | Building LLM-powered apps |
| **symbolic-motion.md** | Defining motion mathematically (dances, rhythms) |
| **interaction-patterns.md** | Using antennas as buttons, head as controller |
| **debugging.md** | App crashes, connectivity issues, basic checks |
| **testing-apps.md** | Testing before delivery (sim vs physical) |
| **rest-api.md** | HTTP/WebSocket API for non-Python clients |
| **deep-dive-docs.md** | When to read full SDK documentation |

---

## Quick Reference

**Motor names:** `body_rotation`, `stewart_1-6`, `right_antenna`, `left_antenna`

**Interpolation methods:** `linear`, `minjerk` (default), `ease_in_out`, `cartoon`

**Emotions library:**
```python
from reachy_mini.motion.recorded_move import RecordedMoves
moves = RecordedMoves("pollen-robotics/reachy-mini-emotions-library")
mini.play_move(moves.get("happy"), initial_goto_duration=1.0)
```

---

## Community

- **App guide**: https://huggingface.co/blog/pollen-robotics/make-and-publish-your-reachy-mini-apps
- **Source code**: https://github.com/pollen-robotics/reachy_mini
- **Community apps**: https://huggingface.co/spaces?q=reachy_mini
- **Discord**: https://discord.gg/Y7FgMqHsub
