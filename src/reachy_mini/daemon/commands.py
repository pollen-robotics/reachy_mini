"""Remote command layer of the daemon.

Serves the typed commands every transport (WebRTC data channel, WebSocket,
Bluetooth) sends to the robot: dispatch, move/audio uploads, log and pose
subscriptions, broadcasts, and the idle reset after a session ends. Drives the
robot through a ``Backend`` reference.
"""

import asyncio
import json
import os
import re
import tempfile
import threading
import time
from typing import Any, Callable, Dict, Optional

import numpy as np

from reachy_mini.daemon.backend.abstract import (
    NO_SUCH_SOUND,
    Backend,
    _PlaybackCancelToken,
)
from reachy_mini.io.jsonrpc import looks_like_jsonrpc
from reachy_mini.io.protocol import (
    MOVE_BUSY_ERROR,
    AnyCommand,
    AppendRecordCmd,
    ApplyAudioConfigCmd,
    CancelAudioCmd,
    CancelMoveCmd,
    ClearIncomingAudioCmd,
    ClientHelloCmd,
    DeleteHfTokenCmd,
    GetFirstWakeUpCmd,
    GetHardwareIdCmd,
    GetImuCmd,
    GetMicrophoneVolumeCmd,
    GetMotorModeCmd,
    GetRobotNameCmd,
    GetStateCmd,
    GetTelemetryCmd,
    GetTrackedFaceCmd,
    GetVersionCmd,
    GetVolumeCmd,
    GotoSleepCmd,
    GotoTargetCmd,
    LogLineMsg,
    LogStreamErrorMsg,
    MotorControlMode,
    MoveBusyError,
    PlayRecordedMoveCmd,
    PlaySoundCmd,
    PlayUploadedAudioCmd,
    PlayUploadedMoveCmd,
    PreloadDatasetCmd,
    ReadAudioParameterCmd,
    RestartDaemonCmd,
    SetAntennasCmd,
    SetAutomaticBodyYawCmd,
    SetBodyYawCmd,
    SetFirstWakeUpCmd,
    SetFullTargetCmd,
    SetGravityCompensationCmd,
    SetHeadJointsCmd,
    SetHeadTrackingCmd,
    SetMicrophoneVolumeCmd,
    SetMotorModeCmd,
    SetRobotNameCmd,
    SetSpeechOffsetsCmd,
    SetTargetCmd,
    SetTelemetryCmd,
    SetTorqueCmd,
    SetVolumeCmd,
    SetWobblingCmd,
    StartRecordingCmd,
    StartUpdateCmd,
    StopMoveCmd,
    StopRecordingCmd,
    SubscribeLogsCmd,
    SubscribePoseCmd,
    UnsubscribeLogsCmd,
    UnsubscribePoseCmd,
    UploadAudioChunkCmd,
    UploadAudioFinishCmd,
    UploadAudioStartCmd,
    UploadMoveChunkCmd,
    UploadMoveFinishCmd,
    UploadMoveStartCmd,
    WakeUpCmd,
    command_adapter,
)


class CommandServer:
    """Typed command processing on top of a ``Backend``."""

    def __init__(self, backend: Backend) -> None:
        """Bind the command layer to ``backend``."""
        self.backend = backend
        self.logger = backend.logger

        # upload_id of the standalone audio currently playing via
        # ``play_uploaded_audio``. None when no standalone audio is
        # playing. ``CancelAudioCmd`` only stops if its upload_id
        # matches — keeps cancel_audio from killing the audio
        # attached to a play_uploaded_move that's also running.
        self._active_audio_upload_id: Optional[str] = None
        # In-progress uploads keyed by client-supplied upload_id.
        # ``_chunks`` is a list of received fragments (string parts of
        # the JSON-serialized move) appended in chunk_index order;
        # any out-of-order delivery discards the slot.  ``_meta``
        # holds the declared total_chunks + description so we can
        # validate completeness.
        self._upload_chunks: Dict[str, list[str]] = {}
        self._upload_meta: Dict[str, dict[str, Any]] = {}
        self._upload_ts: Dict[str, float] = {}
        # Parsed RecordedMove instances, keyed by upload_id.  Filled
        # by upload_move_finish, consumed by play_uploaded_move, and
        # evicted whenever the slot is no longer needed (play
        # finished/cancelled, or TTL expiry).
        self._uploaded_moves: Dict[str, Any] = {}
        # Audio upload slots, parallel to the move ones.  The audio
        # bytes are base64-encoded WAV fragments; on finish we decode
        # and write to ``<tempdir>/reachy-mini-uploads/audio/{upload_id}.wav``
        # so GStreamer playbin can consume them by path.
        # ``_uploaded_audios`` maps upload_id -> on-disk path; cleared
        # after play.
        self._audio_chunks: Dict[str, list[str]] = {}
        self._audio_meta: Dict[str, dict[str, Any]] = {}
        self._audio_ts: Dict[str, float] = {}
        self._uploaded_audios: Dict[str, str] = {}
        # Soft caps to keep memory bounded.  At 100 Hz a 10-minute
        # move is ~60 000 frames; one slot at a time is the expected
        # use; the limits exist to fail fast on misuse.
        self._upload_ttl_s: float = 300.0  # evict half-finished slots
        self._upload_max_active_slots: int = 4
        # Where uploaded audio files are written before GStreamer
        # plays them. Created lazily on first upload. Uses the
        # platform-native tempdir (``/tmp`` on Linux/macOS,
        # ``%TEMP%`` on Windows) so the daemon works whether it's
        # bundled inside the desktop app or running on the CM4.
        self._audio_temp_dir: str = os.path.join(
            tempfile.gettempdir(), "reachy-mini-uploads", "audio"
        )
        # WebRTC support
        self._send_message_to_webrtc: Optional[Callable[[Optional[str], str], None]] = (
            None
        )
        # JSON-RPC control surface. When set, DataChannel frames carrying a
        # ``"jsonrpc": "2.0"`` field are handed to this handler (the daemon's
        # app relay) instead of the legacy ``{"type": ...}`` command path.
        # Signature: ``handler(raw_message, reply)`` where ``reply`` sends a
        # response dict back to the originating peer. Wired by ``Daemon.start``.
        self._jsonrpc_handler: Optional[
            Callable[[str, Callable[[dict[str, Any]], None]], None]
        ] = None
        # WS broadcast callback. Set by WSServer.start() so the
        # backend can fan unsolicited events out to every WS client
        # using the same drop-oldest queues the state publishers use.
        # The WebRTC broadcast path goes through
        # ``_send_message_to_webrtc(None, ...)`` instead.
        self._ws_broadcast_callback: Optional[Callable[[str], None]] = None
        # Per-peer journalctl streaming tasks. Populated when a peer
        # sends `subscribe_logs`, cancelled on `unsubscribe_logs` or
        # peer disconnect (the latter is wired in setup_media_server).
        self._log_tasks: dict[str, "asyncio.Task[None]"] = {}
        # Asyncio loop on which the log-streaming tasks run. Captured
        # in setup_media_server alongside the WebRTC handler loop, so
        # cross-thread cleanup (peer disconnect fires from gstreamer's
        # GLib thread) can schedule cancellation correctly.
        self._log_loop: Optional["asyncio.AbstractEventLoop"] = None
        # Synchronous callback that triggers a full daemon restart
        # (motor controller, kinematics, media server, ...). Wired in
        # by `Daemon` after `setup_media_server` so that the typed
        # `restart_daemon` DataChannel command can recover from a
        # broken backend (e.g. dead motor controller) without forcing
        # an out-of-band `systemctl restart` or REST round-trip.
        # Returns immediately - the actual restart runs on a fresh
        # thread so the data channel can flush its ack first.
        self._restart_daemon_callback: Optional[Callable[[], None]] = None
        # Synchronous callback that triggers a PyPI update of the daemon
        # followed by a restart. Wired in by `Daemon`, same fire-and-ack
        # contract as `_restart_daemon_callback`: the update ends with a
        # `systemctl restart` that tears the transport down, so the
        # callback must return promptly (it spawns its own thread). It runs
        # cheap pre-checks (wireless robot, update available, not already
        # running) synchronously and returns a refusal reason string when it
        # declines, or ``None`` once the update job has been accepted.
        self._start_update_callback: Optional[Callable[[bool], Optional[str]]] = None
        # In-flight "return to a clean idle state" task, scheduled by
        # request_idle_reset() when the managed app slot becomes free. Kept so a
        # fast reconnect (or a local app grabbing the robot) can cancel it
        # instead of letting a stale goto_sleep fight the new session.
        self._idle_reset_task: Optional["asyncio.Task[None]"] = None
        # Synchronous callback fired after a `set_robot_name` command persists
        # a new name. Wired in by the app lifespan to apply the rename live
        # (daemon status + central relay + mDNS) so it takes effect without a
        # restart. Receives the stored (trimmed) name and must return promptly.
        self._set_robot_name_callback: Optional[Callable[[str], None]] = None

    # ------------------------------------------------------------------
    # Transport-agnostic command processing
    # ------------------------------------------------------------------

    def process_command(
        self,
        cmd: AnyCommand,
        send_response: Callable[[dict[str, Any]], None],
        peer_id: Optional[str] = None,
    ) -> None:
        """Process a command from any transport (WebRTC data channel, WebSocket, ...).

        Args:
            cmd: A validated command model (parsed via command_adapter).
            send_response: Callback to send a response dict back to the caller.
            peer_id: Optional caller identity for transports that multiplex
                multiple peers on a single backend (WebRTC). Used to scope
                per-peer state such as the journalctl log subscription so
                two peers can each have their own active stream.
                Non-multiplexed transports (HTTP/WebSocket) leave it as
                ``None`` — log subscription requires a peer id and quietly
                no-ops without one.

        """
        block_targets = self.backend.is_move_running

        def _maybe_ignore(field: str) -> bool:
            if not block_targets:
                return False
            self.logger.warning(
                f"Ignoring {field} command: a move is currently running."
            )
            return True

        if isinstance(cmd, SetTargetCmd):
            if not _maybe_ignore("set_target"):
                self.backend.set_target_head_pose(np.array(cmd.head).reshape(4, 4))
            send_response({"status": "ok", "command": "set_target"})

        elif isinstance(cmd, SetHeadJointsCmd):
            if not _maybe_ignore("set_head_joints"):
                self.backend.set_target_head_joint_positions(np.array(cmd.joints))
            send_response({"status": "ok", "command": "set_head_joints"})

        elif isinstance(cmd, SetBodyYawCmd):
            if not _maybe_ignore("set_body_yaw"):
                self.backend.set_target_body_yaw(cmd.body_yaw)
            send_response({"status": "ok", "command": "set_body_yaw"})

        elif isinstance(cmd, SetAntennasCmd):
            if not _maybe_ignore("set_antennas"):
                self.backend.set_target_antenna_joint_positions(np.array(cmd.antennas))
            send_response({"status": "ok", "command": "set_antennas"})

        elif isinstance(cmd, SetFullTargetCmd):
            if not _maybe_ignore("set_full_target"):
                if cmd.head is not None:
                    self.backend.set_target_head_pose(np.array(cmd.head).reshape(4, 4))
                if cmd.body_yaw is not None:
                    self.backend.set_target_body_yaw(cmd.body_yaw)
                if cmd.antennas is not None:
                    self.backend.set_target_antenna_joint_positions(
                        np.array(cmd.antennas)
                    )
            send_response({"status": "ok", "command": "set_full_target"})

        elif isinstance(cmd, GotoTargetCmd):
            head = np.array(cmd.head).reshape(4, 4) if cmd.head else None
            antennas = np.array(cmd.antennas) if cmd.antennas else None
            asyncio.create_task(
                self._async_goto(
                    send_response, head, antennas, cmd.duration, cmd.body_yaw
                )
            )

        elif isinstance(cmd, WakeUpCmd):
            asyncio.create_task(self._async_wake_up(send_response))

        elif isinstance(cmd, GotoSleepCmd):
            asyncio.create_task(self._async_goto_sleep(send_response))

        elif isinstance(cmd, PlaySoundCmd):
            try:
                played = self.backend.play_sound(cmd.file)
            except RuntimeError as e:
                send_response({"error": str(e), "command": "play_sound"})
                return
            if played:
                send_response({"status": "ok", "command": "play_sound"})
            else:
                send_response({"error": NO_SUCH_SOUND, "command": "play_sound"})

        elif isinstance(cmd, PlayRecordedMoveCmd):
            asyncio.create_task(self._async_play_recorded_move(cmd, send_response))

        elif isinstance(cmd, PreloadDatasetCmd):
            asyncio.create_task(self._async_preload_dataset(cmd, send_response))

        elif isinstance(cmd, ClearIncomingAudioCmd):
            self.backend.clear_incoming_audio()
            send_response({"status": "ok", "command": "clear_incoming_audio"})

        elif isinstance(cmd, SetSpeechOffsetsCmd):
            offsets = cmd.offsets
            if len(offsets) == 6:
                self.backend.set_speech_offsets(
                    (
                        offsets[0],
                        offsets[1],
                        offsets[2],
                        offsets[3],
                        offsets[4],
                        offsets[5],
                    )
                )
            send_response({"status": "ok", "command": "set_speech_offsets"})

        elif isinstance(cmd, SetWobblingCmd):
            if self.backend._media_server is not None:
                if cmd.enabled:
                    self.backend._media_server.enable_wobbling(
                        self.backend.set_speech_offsets
                    )
                else:
                    self.backend._media_server.disable_wobbling()
                    self.backend.set_speech_offsets((0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
            send_response({"status": "ok", "command": "set_wobbling"})

        elif isinstance(cmd, SetHeadTrackingCmd):
            if cmd.enabled:
                enabled = self.backend.enable_head_tracking(weight=cmd.weight)
                send_response(
                    {
                        "status": "ok" if enabled else "unavailable",
                        "command": "set_head_tracking",
                        "enabled": enabled,
                    }
                )
            else:
                self.backend.disable_head_tracking()
                send_response(
                    {
                        "status": "ok",
                        "command": "set_head_tracking",
                        "enabled": False,
                    }
                )

        elif isinstance(cmd, GetTrackedFaceCmd):
            send_response(
                {
                    "command": "get_tracked_face",
                    "face_target": self.backend.get_tracked_face().model_dump(),
                }
            )

        elif isinstance(cmd, SetMotorModeCmd):
            try:
                self.backend.set_motor_control_mode(MotorControlMode(cmd.mode))
            except ValueError as e:
                send_response({"error": str(e), "command": "set_motor_mode"})
                return
            send_response({"motor_mode": cmd.mode, "status": "ok"})

        elif isinstance(cmd, SetTorqueCmd):
            if cmd.ids is not None:
                self.backend.set_motor_torque_ids(cmd.ids, cmd.on)
            elif cmd.on:
                self.backend.set_motor_control_mode(MotorControlMode.Enabled)
            else:
                self.backend.set_motor_control_mode(MotorControlMode.Disabled)
            send_response({"status": "ok", "command": "set_torque"})

        elif isinstance(cmd, GetMotorModeCmd):
            send_response({"motor_mode": self.backend.get_motor_control_mode().value})

        elif isinstance(cmd, SetGravityCompensationCmd):
            try:
                if cmd.enabled:
                    self.backend.set_motor_control_mode(
                        MotorControlMode.GravityCompensation
                    )
                else:
                    self.backend.set_motor_control_mode(MotorControlMode.Enabled)
            except ValueError as e:
                send_response({"error": str(e), "command": "set_gravity_compensation"})
                return
            send_response({"status": "ok", "command": "set_gravity_compensation"})

        elif isinstance(cmd, SetAutomaticBodyYawCmd):
            self.backend.set_automatic_body_yaw(cmd.enabled)
            send_response({"status": "ok", "command": "set_automatic_body_yaw"})

        elif isinstance(cmd, GetStateCmd):
            send_response({"state": self.backend.build_state_dict()})

        elif isinstance(cmd, GetVersionCmd):
            from importlib.metadata import version

            from reachy_mini.daemon.telemetry import telemetry

            # client_hello: the JS SDK may send it (no Hub lookup when opted out).
            send_response(
                {"version": version("reachy_mini"), "client_hello": telemetry.active}
            )

        elif isinstance(cmd, GetHardwareIdCmd):
            from reachy_mini.utils.hardware_id import get_hardware_id

            send_response({"hardware_id": get_hardware_id()})

        elif isinstance(cmd, GetImuCmd):
            # `imu` is None on IMU-less hardware (Lite, simulation) so
            # clients can tell "no IMU" from "no reply" (old daemon).
            imu = self.backend.get_imu_data()
            payload = imu.model_dump(exclude={"type"}) if imu is not None else None
            send_response({"command": "get_imu", "imu": payload})

        elif isinstance(cmd, (GetRobotNameCmd, SetRobotNameCmd)):
            # Robot display name is a persistent, robot-wide string stored on
            # disk. A rename is applied live below (status + central relay +
            # mDNS) via the set-robot-name callback, so no daemon restart is
            # needed; the persisted value also overrides the --robot-name
            # default on the next start.
            from reachy_mini.utils.robot_name import get_robot_name, set_robot_name

            if isinstance(cmd, SetRobotNameCmd):
                stored = set_robot_name(cmd.name)
                # Apply the rename live (status + central relay + mDNS) so it
                # takes effect without a daemon restart. Fail-safe: a wiring
                # error here must not break the persisted rename or the ack.
                if stored is not None and self._set_robot_name_callback is not None:
                    try:
                        self._set_robot_name_callback(stored)
                    except Exception as e:  # noqa: BLE001 - never break the cmd loop
                        self.logger.warning(f"set_robot_name live-apply failed: {e}")
                send_response(
                    {
                        "command": "set_robot_name",
                        "status": "ok" if stored is not None else "error",
                        "name": stored if stored is not None else get_robot_name(),
                    }
                )
            else:  # GetRobotNameCmd
                send_response(
                    {
                        "command": "get_robot_name",
                        "name": get_robot_name(),
                    }
                )

        elif isinstance(cmd, DeleteHfTokenCmd):
            # Sign the robot out of Hugging Face: clears the daemon's stored
            # token and notifies the central relay (drops it to
            # WAITING_FOR_TOKEN), so the robot de-registers and disappears
            # from its owner's list until it is set up again. Fail-safe:
            # delete_hf_token() never raises (returns False on failure), so
            # a storage error can't break the command loop.
            from reachy_mini.apps.sources.hf_auth import delete_hf_token

            ok = delete_hf_token()
            send_response(
                {
                    "command": "delete_hf_token",
                    "status": "ok" if ok else "error",
                }
            )

        elif isinstance(cmd, (GetFirstWakeUpCmd, SetFirstWakeUpCmd)):
            # First wake-up wizard completion is a persistent, robot-wide
            # flag stored in the daemon config file (next to startup_app &
            # co) so the post-connection setup wizard only ever shows once,
            # whichever client connects. Read/write helpers are fail-safe
            # (never raise) so a storage error can't break the command loop.
            from reachy_mini.daemon.startup_app_config import (
                get_first_wake_up_completed,
                set_first_wake_up_completed,
            )

            if isinstance(cmd, SetFirstWakeUpCmd):
                ok = set_first_wake_up_completed(cmd.is_completed)
                send_response(
                    {
                        "command": "set_first_wake_up",
                        "status": "ok" if ok else "error",
                        "is_completed": cmd.is_completed
                        if ok
                        else get_first_wake_up_completed(),
                    }
                )
            else:  # GetFirstWakeUpCmd
                send_response(
                    {
                        "command": "get_first_wake_up",
                        "is_completed": get_first_wake_up_completed(),
                    }
                )

        elif isinstance(cmd, GetTelemetryCmd):
            send_response(self._telemetry_status("get_telemetry", "ok"))

        elif isinstance(cmd, SetTelemetryCmd):
            asyncio.create_task(self._async_set_telemetry(cmd, send_response))

        elif isinstance(cmd, ClientHelloCmd):
            from reachy_mini.daemon.telemetry import telemetry

            # Fire-and-forget; only multiplexed transports (WebRTC) have peers.
            if peer_id is not None:
                telemetry.note_hello(peer_id, cmd.client, cmd.app)

        elif isinstance(
            cmd,
            (
                SetVolumeCmd,
                GetVolumeCmd,
                SetMicrophoneVolumeCmd,
                GetMicrophoneVolumeCmd,
            ),
        ):
            # Volume is a global robot setting, not per-session: a remote
            # change persists for the next connection. This matches the
            # semantics of the local REST /api/volume endpoints, which
            # share the same VolumeControl singleton.
            from reachy_mini.daemon.app.routers.volume_control import (
                get_volume_control,
            )

            try:
                vc = get_volume_control()
            except Exception as e:
                # Unsupported platform or audio stack down — don't crash
                # the command loop, just report failure to the caller.
                self.logger.warning("Volume command failed (no control): %s", e)
                send_response(
                    {"error": f"Volume control unavailable: {e}", "command": cmd.type}
                )
            else:
                if isinstance(cmd, SetVolumeCmd):
                    ok = vc.set_output_volume(cmd.volume)
                    send_response(
                        {
                            "status": "ok" if ok else "error",
                            "command": "set_volume",
                            "volume": cmd.volume if ok else vc.get_output_volume(),
                        }
                    )
                elif isinstance(cmd, GetVolumeCmd):
                    send_response(
                        {"command": "get_volume", "volume": vc.get_output_volume()}
                    )
                elif isinstance(cmd, SetMicrophoneVolumeCmd):
                    ok = vc.set_input_volume(cmd.volume)
                    send_response(
                        {
                            "status": "ok" if ok else "error",
                            "command": "set_microphone_volume",
                            "volume": cmd.volume if ok else vc.get_input_volume(),
                        }
                    )
                else:  # GetMicrophoneVolumeCmd
                    send_response(
                        {
                            "command": "get_microphone_volume",
                            "volume": vc.get_input_volume(),
                        }
                    )

        elif isinstance(cmd, (ApplyAudioConfigCmd, ReadAudioParameterCmd)):
            from reachy_mini.media.audio_control_utils import init_respeaker_usb

            # This is a multi-transfer ReSpeaker conversation, so it holds
            # `_doa_usb_lock` end to end: it must never interleave with the
            # DoA poller (see _doa_poll_loop). Reuse the long-lived DoA
            # handle when the probe found a device; fall back to a transient
            # handle otherwise (no DoA handle also means no poller).
            with self.backend._doa_usb_lock:
                transient = None
                if self.backend.doa is not None and self.backend.doa.available:
                    respeaker = self.backend.doa.respeaker
                else:
                    try:
                        transient = init_respeaker_usb()
                    except Exception as e:
                        self.logger.warning("ReSpeaker init failed: %s", e)
                        send_response(
                            {
                                "error": f"ReSpeaker init failed: {e}",
                                "command": cmd.type,
                            }
                        )
                        return
                    respeaker = transient

                if respeaker is None:
                    send_response(
                        {
                            "error": "ReSpeaker audio board not available",
                            "command": cmd.type,
                        }
                    )
                    return

                try:
                    if isinstance(cmd, ApplyAudioConfigCmd):
                        config = [(p.name, p.values) for p in cmd.config]
                        applied = respeaker.apply_audio_config(
                            config, verify=cmd.verify
                        )
                        send_response(
                            {
                                "status": "ok" if applied else "error",
                                "command": "apply_audio_config",
                                "applied": applied,
                            }
                        )
                    else:  # ReadAudioParameterCmd
                        values = respeaker.read_values(cmd.name)
                        send_response(
                            {
                                "command": "read_audio_parameter",
                                "name": cmd.name,
                                "values": list(values) if values is not None else None,
                            }
                        )
                except Exception as e:
                    self.logger.warning(
                        "Audio config command %s failed: %s", cmd.type, e
                    )
                    send_response(
                        {
                            "error": f"Audio config command failed: {e}",
                            "command": cmd.type,
                        }
                    )
                finally:
                    if transient is not None:
                        transient.close()

        elif isinstance(cmd, StartRecordingCmd):
            self.backend.start_recording()
            send_response(
                {"status": "ok", "command": "start_recording", "is_recording": True}
            )
        elif isinstance(cmd, StopRecordingCmd):
            self.backend.stop_recording()
            send_response(
                {"status": "ok", "command": "stop_recording", "is_recording": False}
            )
        elif isinstance(cmd, AppendRecordCmd):
            self.backend.append_record(cmd.record)
            send_response({"status": "ok", "command": "append_record"})

        elif isinstance(cmd, SubscribeLogsCmd):
            self._start_log_subscription(peer_id, send_response)
        elif isinstance(cmd, UnsubscribeLogsCmd):
            self._cancel_log_subscription(peer_id)

        elif isinstance(cmd, SubscribePoseCmd):
            self._set_pose_subscription(peer_id, True)
            send_response({"status": "ok", "command": "subscribe_pose"})
        elif isinstance(cmd, UnsubscribePoseCmd):
            self._set_pose_subscription(peer_id, False)
            send_response({"status": "ok", "command": "unsubscribe_pose"})

        elif isinstance(cmd, RestartDaemonCmd):
            # Ack BEFORE triggering the restart: the WebRTC transport
            # is torn down by `daemon.stop()` so any later send on
            # this peer's channel would silently drop. The callback
            # spawns its own thread and returns immediately.
            if self._restart_daemon_callback is None:
                send_response(
                    {
                        "error": "restart_daemon not supported by this backend host",
                        "command": "restart_daemon",
                    }
                )
                return
            send_response({"status": "ok", "command": "restart_daemon"})
            try:
                self._restart_daemon_callback()
            except Exception as e:
                self.logger.error(f"restart_daemon callback failed: {e}")

        elif isinstance(cmd, StartUpdateCmd):
            # Same fire-and-ack contract as `restart_daemon`: a successful
            # update ends with a `systemctl restart` that tears this
            # transport down. The callback runs cheap pre-checks (wireless
            # robot, an update is available, none already running)
            # synchronously and returns a refusal reason if it declined; we
            # only ack ok once the update job has actually been accepted, so
            # the consumer can surface a real error instead of waiting for a
            # reconnect that never comes.
            if self._start_update_callback is None:
                send_response(
                    {
                        "error": "start_update not supported by this backend host",
                        "command": "start_update",
                    }
                )
                return
            try:
                refusal = self._start_update_callback(cmd.pre_release)
            except Exception as e:
                self.logger.error(f"start_update callback failed: {e}")
                send_response(
                    {"error": f"start_update failed: {e}", "command": "start_update"}
                )
                return
            if refusal is not None:
                send_response({"error": refusal, "command": "start_update"})
                return
            send_response({"status": "ok", "command": "start_update"})

        elif isinstance(cmd, UploadMoveStartCmd):
            self._handle_upload_start(cmd)
        elif isinstance(cmd, UploadMoveChunkCmd):
            self._handle_upload_chunk(cmd)
        elif isinstance(cmd, UploadMoveFinishCmd):
            self._handle_upload_finish(cmd)
        elif isinstance(cmd, UploadAudioStartCmd):
            self._handle_audio_start(cmd)
        elif isinstance(cmd, UploadAudioChunkCmd):
            self._handle_audio_chunk(cmd)
        elif isinstance(cmd, UploadAudioFinishCmd):
            self._handle_audio_finish(cmd)
        elif isinstance(cmd, PlayUploadedMoveCmd):
            asyncio.create_task(self._async_play_uploaded_move(cmd))
        elif isinstance(cmd, CancelMoveCmd):
            self._handle_cancel_move(cmd)
        elif isinstance(cmd, StopMoveCmd):
            self._handle_stop_move(send_response)
        elif isinstance(cmd, PlayUploadedAudioCmd):
            self._handle_play_uploaded_audio(cmd)
        elif isinstance(cmd, CancelAudioCmd):
            self._handle_cancel_audio(cmd)

    # ------------------------------------------------------------------
    # Inline-move upload + daemon-side playback
    # ------------------------------------------------------------------

    def _evict_stale_uploads(self) -> None:
        """Drop in-progress upload slots older than ``_upload_ttl_s``.

        Called opportunistically on every new upload_move_start so we
        never accumulate orphans (client crashed mid-upload, dropped
        the data channel, etc.).
        """
        now = time.time()
        stale = [
            uid for uid, ts in self._upload_ts.items() if now - ts > self._upload_ttl_s
        ]
        for uid in stale:
            self._upload_chunks.pop(uid, None)
            self._upload_meta.pop(uid, None)
            self._upload_ts.pop(uid, None)
            self.logger.warning(f"upload_move: evicted stale slot {uid} (TTL exceeded)")

    # All upload_* handlers are fire-and-forget. The client pipelines
    # chunks at line rate (relying on SCTP's ordered, reliable delivery)
    # and the daemon silently drops failed slots. The eventual
    # play_uploaded_move broadcast will surface a "no such upload"
    # error if anything went wrong during upload.

    def _handle_upload_start(self, cmd: UploadMoveStartCmd) -> None:
        self._evict_stale_uploads()
        if len(self._upload_chunks) >= self._upload_max_active_slots:
            self.logger.warning(
                f"upload_move_start: refusing {cmd.upload_id}, too many active slots"
            )
            return
        # Sending start twice for the same id resets the slot, which
        # lets a client retry after a transient send failure without
        # needing to allocate a new id.
        self._upload_chunks[cmd.upload_id] = []
        self._upload_meta[cmd.upload_id] = {
            "total_chunks": cmd.total_chunks,
            "description": cmd.description,
            "estimated_duration_s": cmd.estimated_duration_s,
            "encoding": cmd.encoding,
        }
        self._upload_ts[cmd.upload_id] = time.time()

    def _handle_upload_chunk(self, cmd: UploadMoveChunkCmd) -> None:
        slot = self._upload_chunks.get(cmd.upload_id)
        meta = self._upload_meta.get(cmd.upload_id)
        if slot is None or meta is None:
            self.logger.warning(
                f"upload_move_chunk: no slot {cmd.upload_id}, dropping chunk {cmd.chunk_index}"
            )
            return
        expected_index = len(slot)
        if cmd.chunk_index != expected_index:
            # Out-of-order on an ordered SCTP transport means a client
            # bug. Drop the slot so the next start can recover cleanly.
            self.logger.warning(
                f"upload_move_chunk: out-of-order on {cmd.upload_id} "
                f"(expected {expected_index}, got {cmd.chunk_index}); dropping slot"
            )
            self._upload_chunks.pop(cmd.upload_id, None)
            self._upload_meta.pop(cmd.upload_id, None)
            self._upload_ts.pop(cmd.upload_id, None)
            return
        if cmd.chunk_index >= meta["total_chunks"]:
            self.logger.warning(
                f"upload_move_chunk: index {cmd.chunk_index} exceeds declared "
                f"total {meta['total_chunks']} for slot {cmd.upload_id}; dropping slot"
            )
            self._upload_chunks.pop(cmd.upload_id, None)
            self._upload_meta.pop(cmd.upload_id, None)
            self._upload_ts.pop(cmd.upload_id, None)
            return
        slot.append(cmd.chunk)
        self._upload_ts[cmd.upload_id] = time.time()

    def _evict_stale_audios(self) -> None:
        """Drop in-progress audio slots older than ``_upload_ttl_s``.

        Mirrors :meth:`_evict_stale_uploads` for the parallel audio
        path. Also nukes the on-disk WAV if it exists.
        """
        now = time.time()
        stale = [
            uid for uid, ts in self._audio_ts.items() if now - ts > self._upload_ttl_s
        ]
        for uid in stale:
            self._audio_chunks.pop(uid, None)
            self._audio_meta.pop(uid, None)
            self._audio_ts.pop(uid, None)
            self.logger.warning(
                f"upload_audio: evicted stale slot {uid} (TTL exceeded)"
            )
        # Also remove any orphaned finished audios past TTL: a client
        # may upload audio + never call play_uploaded_move.
        stale_files = []
        for uid, path in list(self._uploaded_audios.items()):
            try:
                age = time.time() - os.path.getmtime(path)
                if age > self._upload_ttl_s:
                    stale_files.append((uid, path))
            except OSError:
                stale_files.append((uid, path))
        for uid, path in stale_files:
            self._uploaded_audios.pop(uid, None)
            try:
                os.remove(path)
            except OSError:
                pass
            self.logger.warning(
                f"upload_audio: evicted orphaned audio {uid} (TTL exceeded)"
            )

    # upload_id ends up in os.path.join(self._audio_temp_dir,
    # f"{upload_id}.{ext}") at audio-finish time. Only ids matching this
    # pattern may open a slot, so traversal (``..``, ``/``, absolute
    # paths) and absolute-join escapes are rejected at the single
    # point where slots are created. The JS SDK generates
    # 'u' + base36 + base36, well within this charset.
    _SAFE_UPLOAD_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

    # Per-slot cap on the assembled wire (base64) payload, matching the
    # HTTP sound-upload route's MAX_SOUND_UPLOAD_BYTES budget
    # (daemon/app/routers/media.py): base64 inflates decoded bytes by
    # 4/3, so 25 MiB decoded ≈ 33.6 MiB on the wire. A slot pushing
    # past this is either hostile or a runaway client; drop it so the
    # WS channel can't write more to disk per upload than the REST
    # one does.
    _MAX_AUDIO_UPLOAD_WIRE_BYTES = (25 * 1024 * 1024) * 4 // 3

    def _handle_audio_start(self, cmd: UploadAudioStartCmd) -> None:
        self._evict_stale_audios()
        if not self._SAFE_UPLOAD_ID_RE.fullmatch(cmd.upload_id):
            self.logger.warning(
                f"upload_audio_start: refusing unsafe upload_id {cmd.upload_id!r}"
            )
            return
        if len(self._audio_chunks) >= self._upload_max_active_slots:
            self.logger.warning(
                f"upload_audio_start: refusing {cmd.upload_id}, too many active slots"
            )
            return
        # Restart-friendly: if the client retries with the same id we
        # just reset the slot.
        self._audio_chunks[cmd.upload_id] = []
        self._audio_meta[cmd.upload_id] = {
            "total_chunks": cmd.total_chunks,
            "encoding": cmd.encoding,
            "description": cmd.description,
            "wire_bytes": 0,
        }
        self._audio_ts[cmd.upload_id] = time.time()

    def _handle_audio_chunk(self, cmd: UploadAudioChunkCmd) -> None:
        slot = self._audio_chunks.get(cmd.upload_id)
        meta = self._audio_meta.get(cmd.upload_id)
        if slot is None or meta is None:
            self.logger.warning(
                f"upload_audio_chunk: no slot {cmd.upload_id!r}, dropping chunk {cmd.chunk_index}"
            )
            return
        expected_index = len(slot)
        if cmd.chunk_index != expected_index:
            self.logger.warning(
                f"upload_audio_chunk: out-of-order on {cmd.upload_id} "
                f"(expected {expected_index}, got {cmd.chunk_index}); dropping slot"
            )
            self._audio_chunks.pop(cmd.upload_id, None)
            self._audio_meta.pop(cmd.upload_id, None)
            self._audio_ts.pop(cmd.upload_id, None)
            return
        if cmd.chunk_index >= meta["total_chunks"]:
            self.logger.warning(
                f"upload_audio_chunk: index {cmd.chunk_index} exceeds declared "
                f"total {meta['total_chunks']} for slot {cmd.upload_id}; dropping slot"
            )
            self._audio_chunks.pop(cmd.upload_id, None)
            self._audio_meta.pop(cmd.upload_id, None)
            self._audio_ts.pop(cmd.upload_id, None)
            return
        slot.append(cmd.chunk)
        meta["wire_bytes"] += len(cmd.chunk)
        if meta["wire_bytes"] > self._MAX_AUDIO_UPLOAD_WIRE_BYTES:
            self.logger.warning(
                f"upload_audio_chunk: slot {cmd.upload_id} exceeds "
                f"{self._MAX_AUDIO_UPLOAD_WIRE_BYTES} wire bytes; dropping slot"
            )
            self._audio_chunks.pop(cmd.upload_id, None)
            self._audio_meta.pop(cmd.upload_id, None)
            self._audio_ts.pop(cmd.upload_id, None)
            return
        self._audio_ts[cmd.upload_id] = time.time()

    def _handle_audio_finish(self, cmd: UploadAudioFinishCmd) -> None:
        slot = self._audio_chunks.pop(cmd.upload_id, None)
        meta = self._audio_meta.pop(cmd.upload_id, None)
        self._audio_ts.pop(cmd.upload_id, None)
        if slot is None or meta is None:
            self.logger.warning(f"upload_audio_finish: no such slot {cmd.upload_id!r}")
            return
        if len(slot) != meta["total_chunks"]:
            self.logger.warning(
                f"upload_audio_finish: chunk count mismatch on {cmd.upload_id} "
                f"(declared {meta['total_chunks']}, received {len(slot)})"
            )
            return
        payload = "".join(slot)
        try:
            import base64

            raw = base64.b64decode(payload, validate=False)
            os.makedirs(self._audio_temp_dir, exist_ok=True)
            # encoding "<container>-base64" → file extension; wav for legacy clients.
            ext = str(meta.get("encoding", "wav-base64")).split("-")[0] or "wav"
            path = os.path.join(self._audio_temp_dir, f"{cmd.upload_id}.{ext}")
            with open(path, "wb") as f:
                f.write(raw)
        except Exception as e:
            self.logger.warning(
                f"upload_audio_finish: write failed for slot {cmd.upload_id}: {e}"
            )
            return
        # If a previous audio was uploaded for this id, replace it.
        old = self._uploaded_audios.get(cmd.upload_id)
        if old and old != path:
            try:
                os.remove(old)
            except OSError:
                pass
        self._uploaded_audios[cmd.upload_id] = path
        self.logger.info(f"upload_audio_finish: stored {len(raw)} bytes at {path}")

    def _handle_play_uploaded_audio(self, cmd: PlayUploadedAudioCmd) -> None:
        """Play an uploaded audio standalone (no motion).

        Used during recording so the audio pipeline is identical to
        the eventual play_uploaded_move that will replay this audio.

        Broadcast ordering is deliberately symmetric to
        play_uploaded_move: broadcast STARTED first, then call
        play_sound.  Same order means the broadcast-vs-audio-at-speaker
        delta is identical in record and play, so the user's slider
        becomes a single per-robot constant (system latency, network
        RTT) rather than something that drifts between code paths.

        Records the upload_id on ``_active_audio_upload_id`` so the
        next ``cancel_audio`` knows which (if any) audio is live.
        """
        upload_id = cmd.upload_id
        audio_path = self._uploaded_audios.get(upload_id)
        if not audio_path:
            self.broadcast_to_all_clients(
                json.dumps(
                    {
                        "type": "play_uploaded_audio",
                        "upload_id": upload_id,
                        "error": "no such uploaded audio",
                    }
                )
            )
            return
        # Broadcast BEFORE play_sound, matching play_uploaded_move.
        self.broadcast_to_all_clients(
            json.dumps(
                {
                    "type": "play_uploaded_audio",
                    "upload_id": upload_id,
                    "started": True,
                }
            )
        )
        # Claim the active-audio slot before kicking off playback so a
        # cancel_audio arriving immediately after the start broadcast
        # finds the right id. Best-effort: GStreamer doesn't notify on
        # natural end, so this id may linger until either the next
        # play_uploaded_audio overwrites it or a cancel arrives.
        self._active_audio_upload_id = upload_id
        try:
            self.backend.play_sound(audio_path)
        except Exception as e:
            self.logger.warning(f"play_uploaded_audio: play_sound failed: {e}")
            if self._active_audio_upload_id == upload_id:
                self._active_audio_upload_id = None
            # Broadcast a follow-up error so the client knows the
            # started event isn't actionable.
            self.broadcast_to_all_clients(
                json.dumps(
                    {
                        "type": "play_uploaded_audio",
                        "upload_id": upload_id,
                        "error": str(e),
                    }
                )
            )

    def _handle_cancel_audio(self, cmd: CancelAudioCmd) -> None:
        """Stop play_uploaded_audio iff its upload_id matches.

        Scoped so a stale cancel_audio against an already-finished id
        doesn't kill the audio attached to a play_uploaded_move that
        happens to be running. Idempotent.
        """
        active = self._active_audio_upload_id
        if active is None or active != cmd.upload_id:
            return
        self._active_audio_upload_id = None
        try:
            self.backend.stop_sound()
        except Exception as e:
            self.logger.warning(f"cancel_audio: stop_sound failed: {e}")

    def _handle_cancel_move(self, cmd: CancelMoveCmd) -> None:
        """Cancel the active play_uploaded_move iff upload_id matches.

        Idempotent: a stale cancel against a no-longer-active id is a
        no-op, so two back-to-back plays can't cross-cancel each other.
        Acquires ``_play_move_lock`` so we never read a half-installed
        token from ``_async_play_uploaded_move``.
        """
        with self.backend._play_move_lock:
            token = self.backend._active_move_token
            if token is None or token.upload_id != cmd.upload_id:
                return
            token.cancelled = True

    def _handle_stop_move(
        self, send_response: Callable[[dict[str, Any]], None]
    ) -> None:
        """Stop whatever move is currently playing (recorded, uploaded, goto).

        The blunt client-facing counterpart of ``_handle_cancel_move``: no
        upload_id needed, it flips the global stop flag every ``play_move``
        loop polls, and also cancels the active uploaded-move token (if any)
        so that run's end broadcast reports ``cancelled`` instead of
        ``finished``. Idempotent: always acks ok, with ``stopped`` telling
        whether a move was actually interrupted.
        """
        if not self.backend.is_move_running:
            send_response(
                {
                    "status": "ok",
                    "command": "stop_move",
                    "stopped": False,
                    "info": "no active move",
                }
            )
            return
        self.backend._stop_move_requested = True
        # Also flip the per-run token (RLock is reentrant on the event-loop
        # thread, same as _handle_cancel_move) so an in-flight
        # play_uploaded_move bookkeeps this as a cancellation.
        with self.backend._play_move_lock:
            token = self.backend._active_move_token
            if token is not None:
                token.cancelled = True
        send_response({"status": "ok", "command": "stop_move", "stopped": True})

    def _handle_upload_finish(self, cmd: UploadMoveFinishCmd) -> None:
        slot = self._upload_chunks.pop(cmd.upload_id, None)
        meta = self._upload_meta.pop(cmd.upload_id, None)
        self._upload_ts.pop(cmd.upload_id, None)
        if slot is None or meta is None:
            self.logger.warning(f"upload_move_finish: no such slot {cmd.upload_id}")
            return
        if len(slot) != meta["total_chunks"]:
            self.logger.warning(
                f"upload_move_finish: chunk count mismatch on {cmd.upload_id} "
                f"(declared {meta['total_chunks']}, received {len(slot)})"
            )
            return
        payload = "".join(slot)
        encoding = meta.get("encoding", "json")
        # Cap on the assembled-then-decoded JSON size. Anything past
        # this means either a malicious gzip bomb (typical recorded
        # moves are < 10 MB JSON, < 5 MB gzipped) or a runaway
        # client; stop before allocating hundreds of MB on the CM4.
        max_decoded_bytes = 64 * 1024 * 1024
        try:
            if encoding == "gzip+base64":
                # Decompressing the assembled base64+gzip payload back
                # to UTF-8 JSON. Compute is small even for multi-MB
                # moves (gzip is fast on the CM4).
                import base64
                import gzip

                raw = base64.b64decode(payload, validate=False)
                # gzip.decompress reads the whole stream into RAM; use
                # GzipFile.read(max_decoded_bytes + 1) so a bomb can't
                # exhaust memory before we notice it's oversize.
                import io

                with gzip.GzipFile(fileobj=io.BytesIO(raw), mode="rb") as gz:
                    raw_text = gz.read(max_decoded_bytes + 1)
                if len(raw_text) > max_decoded_bytes:
                    self.logger.warning(
                        f"upload_move_finish: decoded payload exceeds "
                        f"{max_decoded_bytes} bytes on {cmd.upload_id}; dropping"
                    )
                    return
                payload_text = raw_text.decode("utf-8")
            elif encoding == "json":
                if len(payload) > max_decoded_bytes:
                    self.logger.warning(
                        f"upload_move_finish: payload exceeds "
                        f"{max_decoded_bytes} bytes on {cmd.upload_id}; dropping"
                    )
                    return
                payload_text = payload
            else:
                self.logger.warning(
                    f"upload_move_finish: unknown encoding {encoding!r} on {cmd.upload_id}"
                )
                return
            move_dict = json.loads(payload_text)
            # Reuse the RecordedMove parser; same JSON shape as the
            # HF dance/emotion datasets, no on-disk sound path.
            from reachy_mini.motion.recorded_move import RecordedMove

            parsed = RecordedMove(move_dict, sound_path=None)
        except Exception as e:
            self.logger.warning(
                f"upload_move_finish: parse failed for slot {cmd.upload_id}: {e}"
            )
            return
        self._uploaded_moves[cmd.upload_id] = parsed

    # ------------------------------------------------------------------
    # journalctl log streaming over the typed transport (subscribe_logs)
    # ------------------------------------------------------------------

    def _start_log_subscription(
        self,
        peer_id: Optional[str],
        send_response: Callable[[dict[str, Any]], None],
    ) -> None:
        if peer_id is None:
            send_response(
                LogStreamErrorMsg(
                    error="subscribe_logs requires a peer-aware transport"
                ).model_dump()
            )
            return
        # Cancel any pre-existing task for this peer; subscribing twice
        # is a no-op error rather than an exception so the consumer can
        # blindly call `subscribeLogs` on every reconnect.
        self._cancel_log_subscription(peer_id)
        task = asyncio.create_task(self._async_subscribe_logs(peer_id, send_response))
        self._log_tasks[peer_id] = task

    def _cancel_log_subscription(self, peer_id: Optional[str]) -> None:
        if peer_id is None:
            return
        task = self._log_tasks.pop(peer_id, None)
        if task is not None and not task.done():
            task.cancel()

    def _set_pose_subscription(self, peer_id: Optional[str], enabled: bool) -> None:
        """Enable/disable the pushed pose stream for a peer.

        Delegated to the media server, which owns the per-peer ``pose`` data
        channels and the push timer. No-op without a peer id (non-multiplexed
        transports) or on an older media server lacking the hook.
        """
        if peer_id is None or self.backend._media_server is None:
            return
        if hasattr(self.backend._media_server, "set_pose_subscription"):
            self.backend._media_server.set_pose_subscription(peer_id, enabled)

    def _on_peer_disconnect(self, peer_id: str) -> None:
        """Cancel any per-peer state when the WebRTC peer goes away.

        Called from the media server's GStreamer/GLib thread, so we hop
        back onto the asyncio loop before touching task state.
        """
        from reachy_mini.daemon.telemetry import telemetry

        loop = self._log_loop
        if loop is None:
            telemetry.peer_closed(peer_id)
            return
        # Same queue as data-channel messages: a hello still waiting there
        # is handled first, instead of opening a session nothing closes.
        loop.call_soon_threadsafe(telemetry.peer_closed, peer_id)
        if peer_id not in self._log_tasks:
            return
        loop.call_soon_threadsafe(self._cancel_log_subscription, peer_id)

    async def _async_subscribe_logs(
        self,
        peer_id: str,
        send_response: Callable[[dict[str, Any]], None],
    ) -> None:
        """Stream `journalctl -u reachy-mini-daemon` lines until cancelled.

        Mirrors the flags used by the WS route at
        ``daemon/app/routers/logs.py`` (and, modulo ``-n``, the BT
        pull-model path) so all three transports surface the same lines.
        """
        process: Optional[asyncio.subprocess.Process] = None
        try:
            try:
                process = await asyncio.create_subprocess_exec(
                    "journalctl",
                    "-u",
                    "reachy-mini-daemon",
                    "-b",
                    "-f",
                    "-n",
                    "100",
                    "--output",
                    "short-iso",
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.STDOUT,
                )
            except FileNotFoundError:
                send_response(
                    LogStreamErrorMsg(error="journalctl not found").model_dump()
                )
                return

            assert process.stdout is not None
            while True:
                raw = await process.stdout.readline()
                if not raw:
                    # journalctl -f shouldn't EOF except on shutdown;
                    # surface it so the consumer can decide to retry.
                    send_response(
                        LogStreamErrorMsg(error="journalctl stream ended").model_dump()
                    )
                    return
                line = raw.decode("utf-8", errors="replace").rstrip("\n")
                # short-iso prefixes each line with an ISO-8601 timestamp
                # followed by a single space: split once so consumers
                # can render them separately without re-parsing.
                ts, sep, rest = line.partition(" ")
                if not sep:
                    ts, rest = "", line
                send_response(LogLineMsg(timestamp=ts, line=rest).model_dump())
        except asyncio.CancelledError:
            raise
        except Exception as e:
            self.logger.warning("[subscribe_logs] %s: %s", peer_id, e)
            try:
                send_response(LogStreamErrorMsg(error=str(e)).model_dump())
            except Exception:
                pass
        finally:
            if process is not None and process.returncode is None:
                try:
                    process.terminate()
                except ProcessLookupError:
                    pass
                try:
                    await asyncio.wait_for(process.wait(), timeout=2.0)
                except asyncio.TimeoutError:
                    process.kill()
                    await process.wait()

    async def _async_goto(
        self,
        send_response: Callable[[dict[str, Any]], None],
        head: Any,
        antennas: Any,
        duration: float,
        body_yaw: float | None,
    ) -> None:
        """Execute goto_target and send response when done."""
        try:
            await self.backend.goto_target(
                head=head, antennas=antennas, duration=duration, body_yaw=body_yaw
            )
            send_response({"status": "ok", "command": "goto_target", "completed": True})
        except Exception as e:
            send_response({"error": str(e), "command": "goto_target"})

    async def _async_wake_up(
        self, send_response: Callable[[dict[str, Any]], None]
    ) -> None:
        """Execute wake_up and send response when done."""
        try:
            await self.backend.wake_up()
            send_response({"status": "ok", "command": "wake_up", "completed": True})
        except Exception as e:
            send_response({"error": str(e), "command": "wake_up"})

    async def _async_goto_sleep(
        self, send_response: Callable[[dict[str, Any]], None]
    ) -> None:
        """Execute goto_sleep and send response when done."""
        try:
            await self.backend.goto_sleep()
            send_response({"status": "ok", "command": "goto_sleep", "completed": True})
        except Exception as e:
            send_response({"error": str(e), "command": "goto_sleep"})

    async def _async_play_recorded_move(
        self,
        cmd: PlayRecordedMoveCmd,
        send_response: Callable[[dict[str, Any]], None],
    ) -> None:
        """Load a named move from a dataset and play it (motion + sound).

        Mirrors the ``/api/move/play/recorded-move-dataset`` route but over the
        data channel so it works on a remote WebRTC session. Fire-and-forget:
        the ack reports dispatch success/failure (unknown move, missing
        dataset), not playback completion. ``RecordedMoves`` reads the local
        HF cache first, so on a pre-downloaded robot this stays off the
        network.
        """
        from reachy_mini.motion.recorded_move import (
            DEFAULT_EMOTIONS_DATASET,
            RecordedMoves,
            dataset_token,
        )

        dataset = cmd.dataset_name or DEFAULT_EMOTIONS_DATASET
        try:
            # On a cold cache RecordedMoves() triggers a blocking
            # snapshot_download: run it in a worker thread so it cannot stall
            # the daemon's event loop (and its pose stream) mid-session.
            move = await asyncio.to_thread(
                lambda: RecordedMoves(dataset, token=dataset_token(dataset)).get(
                    cmd.move_name
                )
            )
        except Exception as e:
            self.logger.warning(
                f"play_recorded_move: {cmd.move_name!r} from {dataset!r} "
                f"failed to load: {e}"
            )
            send_response(
                {
                    "command": "play_recorded_move",
                    "status": "error",
                    "error": str(e),
                }
            )
            return

        if self.backend.is_move_running:
            send_response(
                {
                    "command": "play_recorded_move",
                    "status": "error",
                    "error": MOVE_BUSY_ERROR,
                }
            )
            return

        from reachy_mini.daemon.telemetry import telemetry

        telemetry.note_move(dataset, cmd.move_name)
        # Dispatched: ack now (fire-and-forget), then run the move.
        send_response(
            {
                "command": "play_recorded_move",
                "status": "ok",
                "move_name": cmd.move_name,
            }
        )
        try:
            await self.backend.play_move(
                move, initial_goto_duration=cmd.initial_goto_duration
            )
        except Exception as e:
            self.logger.warning(f"play_recorded_move: playback failed: {e}")

    @staticmethod
    def _telemetry_status(command: str, status: str) -> dict[str, Any]:
        from reachy_mini.daemon.telemetry import disabled_by_env, user_enabled

        return {
            "command": command,
            "status": status,
            "enabled": user_enabled(),
            "disabled_by_env": disabled_by_env(),
        }

    async def _async_set_telemetry(
        self,
        cmd: SetTelemetryCmd,
        send_response: Callable[[dict[str, Any]], None],
    ) -> None:
        from reachy_mini.daemon.telemetry import telemetry

        status = "ok"
        try:
            # File writes and the toggle lock: keep them off the loop.
            await asyncio.to_thread(telemetry.set_enabled, cmd.enabled)
        except OSError as e:
            self.logger.warning(f"set_telemetry failed: {e}")
            status = "error"
        send_response(self._telemetry_status("set_telemetry", status))

    async def _async_preload_dataset(
        self,
        cmd: PreloadDatasetCmd,
        send_response: Callable[[dict[str, Any]], None],
    ) -> None:
        """Warm the local HF cache for a recorded-move dataset.

        Runs ``snapshot_download`` (cache-first, so a no-op when already
        cached) in a worker thread: it does blocking network + disk IO and
        must not stall the daemon's event loop mid-session. The ack carries
        the cached path on success so clients can log/verify; a failure is
        reported but deliberately not fatal - ``play_recorded_move`` will
        retry the download on demand at playback time.
        """
        from reachy_mini.motion.recorded_move import dataset_token, preload_dataset

        local_path = await asyncio.to_thread(
            preload_dataset, cmd.dataset_name, dataset_token(cmd.dataset_name)
        )
        if local_path is None:
            send_response(
                {
                    "command": "preload_dataset",
                    "status": "error",
                    "dataset_name": cmd.dataset_name,
                    "error": "download failed (see daemon logs)",
                }
            )
            return
        send_response(
            {
                "command": "preload_dataset",
                "status": "ok",
                "dataset_name": cmd.dataset_name,
                "local_path": local_path,
            }
        )

    async def _async_play_uploaded_move(self, cmd: PlayUploadedMoveCmd) -> None:
        """Run Backend.play_move on a previously-uploaded move slot.

        If an audio payload was uploaded with the same upload_id, it
        is attached as the move's sound_path so GStreamer playbin
        plays it on the robot speaker in lockstep with the motion
        loop (single-clock sync, no cross-network drift).

        Emits two unsolicited broadcast messages of type
        ``"play_uploaded_move"``: one when the playback loop actually
        starts (with ``has_audio`` indicating whether the daemon will
        also be emitting audio), one when it ends (``finished`` /
        ``cancelled`` / ``error``).  Clients filter by ``upload_id``.

        Going through broadcast (not per-call send_response) keeps the
        existing fire-and-forget semantics of process_command; the
        broadcast reaches both WS and WebRTC peers through the same
        path the daemon already uses for state messages.

        Cleans up the on-disk audio file after playback ends so the
        temp dir doesn't accumulate.
        """
        upload_id = cmd.upload_id
        if self.backend.is_move_running and upload_id in self._uploaded_moves:
            # Keep the upload (and its audio) so the client can retry the
            # same upload_id once the running move ends.
            self.broadcast_to_all_clients(
                json.dumps(
                    {
                        "type": "play_uploaded_move",
                        "upload_id": upload_id,
                        "error": MOVE_BUSY_ERROR,
                    }
                )
            )
            return
        move = self._uploaded_moves.pop(upload_id, None)
        audio_path = self._uploaded_audios.pop(upload_id, None)
        if move is None:
            # Don't leave the audio orphaned on disk if the move side
            # failed.
            if audio_path:
                try:
                    os.remove(audio_path)
                except OSError:
                    pass
            self.broadcast_to_all_clients(
                json.dumps(
                    {
                        "type": "play_uploaded_move",
                        "upload_id": upload_id,
                        "error": "no such uploaded move (upload first)",
                    }
                )
            )
            return

        # Attach the uploaded audio to the move so Backend.play_move
        # picks it up via the existing sound_path path.  RecordedMove
        # stores the path on a private attribute; we mutate it
        # directly because the slot is single-use and about to be
        # discarded.
        if audio_path:
            move._sound_path = audio_path

        # Broadcast start with the declared duration so any client
        # waiting on the started event knows the loop is live.
        self.broadcast_to_all_clients(
            json.dumps(
                {
                    "type": "play_uploaded_move",
                    "upload_id": upload_id,
                    "started": True,
                    "duration_s": move.duration,
                    "has_audio": audio_path is not None,
                }
            )
        )

        result: dict[str, Any] = {
            "type": "play_uploaded_move",
            "upload_id": upload_id,
            "has_audio": audio_path is not None,
        }
        # Install the per-run cancel token under the lock so a
        # cancel_move arriving in this exact window can't see a stale
        # (or absent) token. The token is removed in finally.
        token = _PlaybackCancelToken(upload_id)
        with self.backend._play_move_lock:
            self.backend._active_move_token = token
        try:
            await self.backend.play_move(
                move,
                play_frequency=cmd.play_frequency,
                initial_goto_duration=cmd.initial_goto_duration,
                audio_lead_s=cmd.audio_lead_ms / 1000.0,
                cancel_token=token,
            )
            # play_move exits its loop in two cases: natural end or
            # cancel. The token preserves which one happened.
            if token.cancelled:
                result["cancelled"] = True
            else:
                result["finished"] = True
        except MoveBusyError as e:
            # Another thread's move started after the check above.
            self.logger.warning(f"play_uploaded_move: {e}")
            result["error"] = str(e)
        except Exception as e:
            self.logger.exception(f"play_uploaded_move failed: {e}")
            result["error"] = str(e)
        finally:
            with self.backend._play_move_lock:
                if self.backend._active_move_token is token:
                    self.backend._active_move_token = None
            # Always stop any sound that is still running and remove
            # the temp audio file.  Without stop_sound a cancelled
            # play would leave music playing until the WAV ends.
            if audio_path:
                try:
                    self.backend.stop_sound()
                except Exception:
                    pass
                try:
                    os.remove(audio_path)
                except OSError:
                    pass
        try:
            self.broadcast_to_all_clients(json.dumps(result))
        except Exception as e:
            self.logger.warning(f"broadcast of play_uploaded_move end failed: {e}")

    # ------------------------------------------------------------------
    # Unsolicited broadcast (fan out to every connected client across
    # all transports). Used by the async play_uploaded_move handler to
    # report start / end events without going through the per-call
    # send_response (which is fire-and-forget on WS).
    # ------------------------------------------------------------------

    def set_ws_broadcast_callback(self, cb: Callable[[str], None]) -> None:
        """Register the WS broadcast hook. Called by WSServer.start()."""
        self._ws_broadcast_callback = cb

    def broadcast_to_all_clients(self, payload: str) -> None:
        """Send a JSON string to every connected client.

        Goes out on the WebRTC data channel (peer_id=None broadcasts)
        and on every WS client queue. Older clients that don't
        recognize the payload's type field just ignore it.
        """
        if self._send_message_to_webrtc is not None:
            try:
                self._send_message_to_webrtc(None, payload)
            except Exception as e:
                self.logger.warning(f"broadcast: WebRTC send failed: {e}")
        if self._ws_broadcast_callback is not None:
            try:
                self._ws_broadcast_callback(payload)
            except Exception as e:
                self.logger.warning(f"broadcast: WS broadcast failed: {e}")

    # ------------------------------------------------------------------
    # WebRTC data channel interface (delegates to process_command)
    # ------------------------------------------------------------------

    def set_restart_daemon_callback(self, callback: Callable[[], None]) -> None:
        """Wire the synchronous trigger used by the ``restart_daemon`` cmd.

        ``Daemon`` injects a callback that schedules ``daemon.restart()``
        on a fresh background thread (mirroring what
        ``bg_job_register.run_command`` does for the REST endpoint).
        The callback MUST return promptly so ``process_command`` can
        flush its ack on the about-to-be-torn-down DataChannel.
        """
        self._restart_daemon_callback = callback

    def set_start_update_callback(
        self, callback: Callable[[bool], Optional[str]]
    ) -> None:
        """Wire the trigger used by the ``start_update`` DataChannel cmd.

        ``Daemon`` injects a callback that runs ``update_reachy_mini`` on
        a fresh background thread (mirroring ``set_restart_daemon_callback``).
        Takes the ``pre_release`` flag and MUST return promptly so the ack
        is flushed before the update's ``systemctl restart`` tears the
        DataChannel down. It returns a refusal reason string when it declines
        the update (non-wireless robot, no update available, or one already
        running), or ``None`` once the job has been accepted.
        """
        self._start_update_callback = callback

    def set_robot_name_callback(self, callback: Callable[[str], None]) -> None:
        """Wire the live-apply hook for the ``set_robot_name`` DataChannel cmd.

        The app lifespan injects a callback that refreshes the advertised
        name in place (daemon status + central relay + mDNS) so a rename
        takes effect without a daemon restart. It receives the persisted
        (trimmed) name and MUST return promptly (any slow work is
        thread-offloaded on its side).
        """
        self._set_robot_name_callback = callback

    def setup_media_server(self, media_server: Any) -> None:
        """Connect the command layer to the media server.

        Stores a reference to the ``GstMediaServer`` for:
        - WebRTC data channel message handling (robot control)
        - Sound playback delegation (play_sound)

        Args:
            media_server: The ``GstMediaServer`` instance.

        """
        self.backend._media_server = media_server

        _loop = asyncio.new_event_loop()
        threading.Thread(target=_loop.run_forever, daemon=True).start()
        # Capture the loop so peer-disconnect cleanup (which fires on
        # gstreamer's GLib thread) can schedule task cancellation
        # threadsafely. Same loop used by `_handle_webrtc_message`.
        self._log_loop = _loop

        def _threadsafe_handler(peer_id: str, message: str) -> None:
            _loop.call_soon_threadsafe(self._handle_webrtc_message, peer_id, message)

        media_server.set_message_handler(_threadsafe_handler)
        # Ask the media server to notify us when a peer goes away so we
        # can cancel any pending journalctl subprocess for it. No-op
        # if the running media server doesn't support the hook (older
        # builds): log subscription cleanup just falls back to manual
        # `unsubscribe_logs` from the consumer side.
        if hasattr(media_server, "set_peer_disconnect_handler"):
            media_server.set_peer_disconnect_handler(self._on_peer_disconnect)
        self._send_message_to_webrtc = media_server.send_data_message
        # Feed the media server the present-state snapshot so it can *push*
        # pose over the unreliable/unordered `pose` data channel at a steady
        # rate (immune to Wi-Fi jitter), instead of the client polling
        # `get_state` on the reliable-ordered channel. No-op on older media
        # servers that don't expose the hook (falls back to polling).
        if hasattr(media_server, "set_pose_provider"):
            media_server.set_pose_provider(self.backend.build_state_json)

    def set_jsonrpc_handler(
        self, handler: Callable[[str, Callable[[dict[str, Any]], None]], None]
    ) -> None:
        """Wire the JSON-RPC control handler (the daemon app relay)."""
        self._jsonrpc_handler = handler

    def _handle_webrtc_message(self, peer_id: str, message: str) -> None:
        # A fresh command means someone owns the robot again: cancel any pending
        # idle-reset goto_sleep so it doesn't fight the new session. Runs on the
        # same loop as the task, so the cancel is race-free.
        self._cancel_idle_reset()

        def send(resp: dict[str, Any]) -> None:
            self._send_webrtc_response(peer_id, resp)

        try:
            obj = json.loads(message)
        except (json.JSONDecodeError, ValueError):
            obj = None

        # JSON-RPC frames go to the app relay; legacy {"type": ...} commands
        # fall through to command_adapter. Both share the DataChannel.
        if self._jsonrpc_handler is not None and looks_like_jsonrpc(obj):
            self._jsonrpc_handler(message, send)
            return

        try:
            cmd = command_adapter.validate_json(message)
        except Exception as e:
            self.logger.error(f"WebRTC invalid command: {e}")
            resp: dict[str, Any] = {"status": "error", "error": f"Invalid command: {e}"}
            # Echo the type so the client fails the matching call, e.g. a
            # command this daemon is too old to know, instead of timing out.
            kind = obj.get("type") if isinstance(obj, dict) else None
            if isinstance(kind, str):
                resp["command"] = kind
            send(resp)
            return
        try:
            self.process_command(cmd, send_response=send, peer_id=peer_id)
        except Exception as e:
            self.logger.error(f"WebRTC command error: {e}")
            send({"command": cmd.type, "status": "error", "error": str(e)})

    def _send_webrtc_response(self, peer_id: str, response: dict[str, Any]) -> None:
        if self._send_message_to_webrtc:
            self._send_message_to_webrtc(peer_id, json.dumps(response))

    # ------------------------------------------------------------------
    # Idle reset (clean state when no managed app owns the robot)
    # ------------------------------------------------------------------

    # Grace period before an idle reset actually moves the robot. A transient
    # drop (Wi-Fi blip, fast session hand-off, quick app switch) frees the lock
    # and immediately reschedules a new owner; waiting this long before starting
    # goto_sleep lets that reconnect cancel the reset *before* any motion, so we
    # don't start a trajectory only to yank it mid-flight and leave the robot in
    # an intermediate pose.
    IDLE_RESET_DEBOUNCE_S: float = 1.5

    # Longer grace used when the slot was released on purpose for a successor
    # (covers a Space cold-start). Also bounds how long a client that died on
    # the endSession path keeps the robot needlessly awake.
    IDLE_RESET_HANDOFF_GRACE_S: float = 15.0

    def request_idle_reset(self, *, expect_handoff: bool = False) -> None:
        """Return the robot to a clean idle state when no managed app owns it.

        Called by the daemon when the shared ``RobotAppLock`` transitions to
        ``free`` (a remote WebRTC session ended or dropped, or a local app
        exited). The daemon never resets motor state on session teardown, and
        clients are not guaranteed to run a clean leave sequence: a crash, a
        buggy app, or a lost Wi-Fi link all skip it. Without this, whatever
        motor mode the last app left behind - notably ``gravity_compensation`` -
        survives into the next session, where the client's ``ensureAwake()``
        sees ``isAwake() == true`` and skips the wake animation, leaving the
        robot parked in a weird state.

        Threadsafe and non-blocking: hops onto the command loop (the
        one that also handles data-channel commands) and returns immediately.
        No-op when that loop isn't up yet (e.g. ``--no-media`` daemons, which
        have no remote sessions anyway).

        Args:
            expect_handoff: True when the slot was released on purpose for a
                successor session, which earns the longer
                ``IDLE_RESET_HANDOFF_GRACE_S`` instead of the default debounce.

        """
        loop = getattr(self, "_log_loop", None)
        if loop is None:
            return
        grace_s = (
            self.IDLE_RESET_HANDOFF_GRACE_S
            if expect_handoff
            else self.IDLE_RESET_DEBOUNCE_S
        )
        loop.call_soon_threadsafe(self._maybe_start_idle_reset, grace_s)

    def cancel_idle_reset(self) -> None:
        """Cancel a pending/in-flight idle reset from any thread.

        Called when a new owner grabs the robot from a path that doesn't go
        through the data channel - notably a local Python app acquiring the app
        slot (``AppManager.start_app``) - so the daemon's teardown goto_sleep
        doesn't fight the app's own wake/motion. Threadsafe: hops onto the
        command loop that owns the reset task. No-op when that loop isn't up yet.
        """
        loop = getattr(self, "_log_loop", None)
        if loop is None:
            return
        loop.call_soon_threadsafe(self._cancel_idle_reset)

    def _cancel_idle_reset(self) -> None:
        """Cancel an in-flight idle reset. Must run on the command loop."""
        task = self._idle_reset_task
        if task is not None and not task.done():
            task.cancel()
        self._idle_reset_task = None

    def _already_idle(self) -> bool:
        """Nothing left to do: the robot is limp AND physically at the sleep pose.

        Both halves matter. A well-behaved client (e.g. the mobile app, which
        sleeps then disables on leave) satisfies them and must not get a
        redundant trajectory + sound. Limp *anywhere else* is the crashed-app
        signature - torque cut mid-pose, head drooped - and does need the reset,
        which is why the motor mode alone is not a sufficient test.
        """
        return (
            self.backend.get_motor_control_mode() == MotorControlMode.Disabled
            and self.backend.is_at_sleep_pose()
        )

    def _maybe_start_idle_reset(self, grace_s: float) -> None:
        """Kick off a sleep reset if the robot isn't already idle. Runs on the loop."""
        try:
            if not self.backend.ready.is_set() or self.backend.is_shutting_down:
                return
            if self._already_idle():
                return
            self._cancel_idle_reset()
            self._idle_reset_task = asyncio.create_task(self._async_idle_reset(grace_s))
        except Exception:
            self.logger.warning("Idle reset scheduling failed", exc_info=True)

    async def _async_idle_reset(self, grace_s: float) -> None:
        """Graceful return to the sleep pose, which ends with motors disabled.

        Starts with a debounce (``grace_s``): a fast reconnect or a local app
        grabbing the robot cancels the task during that window, so no motion
        happens at all on transient drops. Only if the slot stays free past the
        grace period do we actually reset.

        Goes through ``reset_to_sleep()`` rather than ``goto_sleep()`` directly:
        the client that just vanished may have left the motors limp or in
        gravity compensation, and a bare ``goto_sleep()`` degrades silently in
        both cases. ``reset_to_sleep()`` finishes with
        ``set_motor_control_mode(Disabled)``, which also clears
        ``gravity_compensation_mode`` - so the next session's ``ensureAwake()``
        correctly triggers a fresh wake.
        """
        try:
            await asyncio.sleep(grace_s)
            # Conditions may have changed during the grace period (shutdown
            # started, or the robot was already put to sleep by whoever briefly
            # held the slot). Re-check before committing to the trajectory.
            if self.backend.is_shutting_down:
                return
            if self._already_idle():
                return
            await self.backend.reset_to_sleep()
        except asyncio.CancelledError:
            # A new session (or local app) grabbed the robot before/mid-reset:
            # let it take over without noise.
            raise
        except Exception:
            self.logger.warning("Idle reset to sleep failed", exc_info=True)
        finally:
            # Only clear the handle if it still points at *this* task: a
            # concurrent _cancel_idle_reset()+reschedule may have already
            # installed a newer task, and blindly nulling would orphan it
            # (a later cancel would then miss it).
            if self._idle_reset_task is asyncio.current_task():
                self._idle_reset_task = None
