# Robot modules: JS app code that runs on the robot

A JS app can ship a *robot module*: code the daemon runs on the robot itself,
in a sandboxed Deno process, next to the motors. The browser/phone part of the
app keeps the UI; the robot module keeps whatever must not depend on the
network: control loops, reactions to sensors, behaviour that goes on while the
phone is locked.

| File | What it shows |
|---|---|
| `alive.ts` | Idle breathing, client-driven look-at with on-robot smoothing, antenna-press events, a `wiggle` coroutine the client awaits |
| `reachy_mini.json` | The manifest: which file runs on the robot, for how long, with what access |

## The contract

The module default-exports `defineRobotApp({ state, methods, start, stop })`:

- **methods**: what the client calls, `await app.call('wiggle', {times: 3})`.
  A method may run for as long as it needs, the call resolves when it returns.
- **state**: owned by the robot, pushed to clients on change and read in full
  on (re)attach, so a client that reconnects only reads it.
- **events**: one-off notifications, `ctx.emit('antennaPressed', {side})`.

`ctx.reachy` is the same SDK object a browser gets (`setTarget`, `gotoTarget`,
`robotState`, ...), driven over a loopback link instead of WebRTC. `ctx.every`
runs a drift-free loop, `ctx.sleep` waits and aborts when the app stops.
`ctx.media` is the robot's camera, microphone and speaker (below).

## Camera, microphone and speaker

The daemon opens them for the module the way a Python app opens them on the
robot (same camera reader, same echo-cancelled microphone, same speaker path),
and releases them when the module stops:

| Call | What it does |
|---|---|
| `ctx.media.camera.frame({width, format, quality})` | The latest frame, `jpeg` (default) or raw `rgb`, scaled down to `width` if given. Needs `camera` |
| `ctx.media.mic.listen(onSamples, {rate, channels})` | Streams the microphone, converted to the format asked for; resolves with a function that stops it. Needs `microphone` |
| `ctx.media.speaker.play(samples, {rate, channels})` | Queues samples on the speaker; says what format they are in, the conversion is done for you |
| `ctx.media.speaker.clear()` | Drops what is queued (barge-in) |
| `ctx.media.speaker.wobble(on)` | Moves the head with what is played, as when speaking |
| `ctx.media.formats()` | The robot's own audio formats (16 kHz stereo) |

Audio is float32, interleaved. A call that needs a grant the manifest doesn't
declare fails with an error that says so.

## The manifest

`reachy_mini.json` sits next to the app's page (in a Vite app, in `public/`).
The daemon builds the module's sandbox from it before running any of its code:

```json
{
  "manifest_version": 1,
  "robot": {
    "entry": "robot.js",
    "lifetime": "session",
    "net": ["api.example.com"],
    "datasets": ["owner/my-moves"],
    "media": ["camera", "microphone"],
    "heap_mb": 128
  }
}
```

| Key | Default | Meaning |
|---|---|---|
| `entry` | `robot.js` | The bundled module, relative to the manifest |
| `lifetime` | `session` | `session`: stops 15 s after the last client using it disconnects (a phone that comes back in time keeps it). `resident`: runs until stopped or until another app takes the robot |
| `net` | none | Internet hosts it may reach (`host` or `host:port`, no IP literals or `.local` names) |
| `datasets` | none | Recorded-move datasets (`owner/name`) it may play or preload, besides the robot's default libraries |
| `media` | none | `camera` and/or `microphone` (the speaker needs no grant) |
| `heap_mb` | 192 | V8 heap cap, 32 to 512 MB |

Unknown keys are ignored, so an app written for a newer robot still runs on an
older one, without what that one cannot grant.

## Build and run

Bundle the module into one file (the robot never resolves dependencies):

```bash
npx esbuild alive.ts --bundle --format=esm --outfile=public/alive.js
```

The app's Space serves the page, `reachy_mini.json` and the bundle; install
the Space on the robot (below), then, from the app's client code:

```ts
import { startRobotApp } from '@pollen-robotics/reachy-mini-sdk';
import type alive from './alive';

const app = await startRobotApp<typeof alive>(reachy, { name: 'alive' });
app.onState((s) => render(s));
app.on('antennaPressed', ({ side }) => flash(side));
await app.call('wiggle', { times: 3 });
```

`startRobotApp` starts the installed version, with the access the user
installed it with, or attaches to it if it already runs: every client of the
app shares one module.

## Install it on the robot

A JS app's Space (tagged `reachy_mini_js_app`, public) installs like a Python
app, with the same JSON-RPC calls:

| Call | What it does for a JS app |
|---|---|
| `apps.install_space {space_id}` | Fetches `reachy_mini.json` and its `entry` from the Space's site (what it serves, so a Vite build's output) and keeps both on the robot. Runs as a job, like a Python install |
| `apps.list_installed` | Lists it with `kind: "js"` and its `robot` section (what it may reach) |
| `apps.start {name}` | Starts the installed module. Started by a client, a `session` app follows that client; started otherwise, it runs until stopped |
| `apps.check_update` / `apps.update` | Compares with the Space's latest commit; an update fetches what the Space serves now, and keeps the installed version if that fails |
| `apps.remove {name}` | Uninstalls it |
| `apps.set_startup {name}` | Starts it when the antennas are touched, with no client |

An installed app keeps the manifest it was installed with: it only gains new
hosts through an update. Installing a Space whose name is taken by an app from
another Space fails instead of replacing it. A Space that serves no
`reachy_mini.json` runs only in the browser and has nothing to install.

## Sandbox

The module runs under Deno with access to the robot (through the daemon's app
link) and to the hosts its manifest lists only. It cannot reach the daemon's
REST API, nor the local network. It has no
file system access, no environment variables, no subprocesses and no FFI; it
gets the camera and the microphone only if its manifest asks for them. Its
heap is capped (`heap_mb`) and, on Linux, so is everything else it allocates
(ArrayBuffers, wasm memory, workers), at twice the heap plus 512 MB of address
space, of which Deno itself takes about 300 MB and each worker about 280 MB:
past it, allocations fail in the module. It runs below the daemon's CPU
priority, and if the robot runs out of memory anyway the module is killed
before the daemon. Daemon administration commands (update, restart, HF token,
...) are refused on the link, and it may only play the datasets its manifest
declares.

An installed app keeps data in `localStorage` (up to 10 MB): its own, kept
across restarts and updates, deleted when the app is removed. Apps never see
each other's.

A module runs on a single thread: a long CPU-bound call stalls its own loops.
Keep handlers short.
