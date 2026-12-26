# Telemetry

The daemon sends anonymous usage data to help us see how Reachy Mini is used and where it breaks. It is **on by default** and you can turn it off at any time (see below).

## What is sent

Every event carries:

- a random robot id, created when telemetry is enabled and deleted when it is disabled
- the form factor (`wireless`, `lite`, or `mujoco` / `mockup` for the simulators)
- the daemon version and how it was installed (`pypi`, `git`, `editable`)
- the OS and its version (the ReachyMiniOS image version on Reachy Mini Wireless; macOS, Windows or Linux and their version on the computer running the daemon for Reachy Mini Lite), and the CPU architecture

Events:

| Event | Extra data |
|---|---|
| `daemon_started` | time to ready, whether the previous run exited cleanly |
| `daily_heartbeat` | uptime |
| `robot_app_started` / `robot_app_stopped` | app id, duration, exit code, crashed (not when systemd stops the daemon with the app); for a crash, the class name of the uncaught exception (e.g. `ModuleNotFoundError`), never its message |
| `robot_app_installed` / `robot_app_removed` | app id, success |
| `update_result` | previous and new version, success, error type |
| `client_connected` | client kind (desktop, mobile, web, Python SDK), its version and OS; for an unknown kind, its short name |
| `js_app_started` / `js_app_stopped` | app id of the JS app, duration |
| `usage_tick` | sent when the robot stops being used, every hour while use goes on, and when the daemon stops; never while idle: how many seconds it was in use, the kinds of clients, the app ids and the NFC hats in use. An open desktop or mobile app counts as use, even while the robot sleeps |
| `move_played` | dataset and move name for Pollen's move libraries; `other` for any other dataset. Moves a Python app plays itself, through the SDK, aren't seen |
| `nfc_reader_connected` | once per run, when the NFC reader of the Accessory Pack answers: its board version |
| `nfc_tag_placed` | each time a tag is put on the NFC reader: the personality of one of the Accessory Pack's three hats; otherwise only `builtin`, `user` (a personality you created, never its name), `blank`, `other` or `unreadable`. The tag's id and content are never sent |

The app id is the Hugging Face Space id for public apps only. Private or local apps are reported as `private`. A JS app's id is checked by the app itself, which asks the Hugging Face Hub, without credentials, whether its Space is public.

## What is never sent

IP addresses, location, Wi-Fi names, hostname, robot name, Hugging Face account or token, hardware serial or id, logs, conversation content, camera images or audio.

## Where it goes

Events are sent to [PostHog](https://posthog.com) EU Cloud (servers in the European Union), with IP-based location disabled and no person profiles.

## Turning it off

The controls in this section apply to Reachy Mini daemon usage events.

The simplest way is the **Share anonymous usage data** switch: in the desktop app's settings, or under **About & diagnostics** in the mobile app. It applies right away, no restart needed.

You can also set `telemetry_enabled` to `false` in the daemon config file, then restart the daemon:

- Reachy Mini Wireless: `/home/pollen/.config/reachy_mini/daemon_config.json`
- Reachy Mini Lite: `daemon_config.json` in the `reachy_mini` folder of your user config directory (`~/.config/reachy_mini/` on Linux, `~/Library/Application Support/reachy_mini/` on macOS, `%LOCALAPPDATA%\reachy_mini\reachy_mini\` on Windows)

```json
{
  "telemetry_enabled": false
}
```

The key is written with its default value the first time the daemon starts. If the file can't be parsed or the value isn't `true` or `false`, telemetry stays off.

Or, without a restart, from the daemon API:

```bash
curl http://reachy-mini.local:8000/api/telemetry
curl -X PUT http://reachy-mini.local:8000/api/telemetry \
  -H "Content-Type: application/json" -d '{"enabled": false}'
```

Use `localhost` instead of `reachy-mini.local` for Reachy Mini Lite. Disabling deletes the robot id and drops any events not yet sent.

Any of these environment variables disables telemetry whatever the setting: `REACHY_MINI_TELEMETRY=0`, `DO_NOT_TRACK=1`, `HF_HUB_DISABLE_TELEMETRY=1`.

ONNX Runtime has separate telemetry controls that depend on the installed version and build. For a build with 1DS telemetry enabled, set `ORT_DISABLE_TELEMETRY=1` in the daemon process's environment before starting the daemon. The [ONNX Runtime v1.32.0 privacy guide](https://github.com/microsoft/onnxruntime/blob/v1.32.0/docs/Privacy.md#disabling-telemetry) covers this setting on supported platforms, including Linux, and describes separate controls for legacy Windows TraceLogging.

The implementation is in [`src/reachy_mini/daemon/telemetry.py`](https://github.com/pollen-robotics/reachy_mini/blob/main/src/reachy_mini/daemon/telemetry.py). Questions: contact@pollen-robotics.com.
