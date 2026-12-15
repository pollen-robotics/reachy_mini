"""GStreamer audio backend.

Handles microphone input, speaker output, and sound-file playback using
GStreamer pipelines.  Also provides Direction of Arrival (DoA) estimation
via the ReSpeaker microphone array (see ``AudioDoA``).

Recording pipeline::

    platform_source → queue → audioconvert → audioresample → appsink(F32LE)

Playback pipeline::

    appsrc(F32LE) → audioconvert → audioresample → platform_sink

Platform audio sources / sinks are discovered at runtime:

* **Linux (PipeWire / PulseAudio)**: ``pulsesrc`` / ``pulsesink``
* **Linux (ALSA, Reachy Mini Wireless)**: ``alsasrc`` / ``alsasink``
  with the preconfigured ``reachymini_audio_src`` / ``reachymini_audio_sink``
  devices from ``~/.asoundrc``.
* **Windows**: ``wasapi2src`` / ``wasapi2sink``
* **macOS**: ``osxaudiosrc`` / ``osxaudiosink``
* **Fallback**: ``autoaudiosrc`` / ``autoaudiosink``

The "Reachy Mini Audio" card is located by name via GStreamer device
discovery (see :func:`~reachy_mini.media.device_detection.get_audio_device`).
If no matching card is found the platform default is used instead.

Note:
    This class is typically used internally by ``MediaManager`` when the
    ``LOCAL`` backend is selected.  Direct usage is possible but usually
    not necessary.

Example usage via MediaManager::

    from reachy_mini.media.media_manager import MediaManager, MediaBackend

    media = MediaManager(backend=MediaBackend.LOCAL)
    media.start_recording()

    samples = media.get_audio_sample()
    if samples is not None:
        print(f"Captured {len(samples)} audio samples")

    doa = media.get_DoA()
    if doa is not None:
        angle, speech_detected = doa
        print(f"Sound direction: {angle} rad, speech detected: {speech_detected}")

    media.stop_recording()
    media.close()

"""

import os
import platform
import time
from collections.abc import Callable
from threading import Thread
from typing import Optional

import numpy as np
import numpy.typing as npt

from reachy_mini.media.audio_base import (
    AEC_PROBE_NAME,
    AEC_RATE,
    AudioBase,
    make_speaker_eq,
)
from reachy_mini.media.audio_utils import has_reachymini_asoundrc
from reachy_mini.media.device_detection import get_audio_device
from reachy_mini.media.gstreamer_utils import SoundPlaybin
from reachy_mini.motion.head_wobbler import HeadWobbler, SpeechOffsets
from reachy_mini.utils.constants import ASSETS_ROOT_PATH

try:
    import gi
except ImportError as e:
    raise ImportError(
        "The 'gi' module is required for GStreamerAudio but could not be imported. "
        "Please check the gstreamer installation."
    ) from e

gi.require_version("Gst", "1.0")
gi.require_version("GstApp", "1.0")

from gi.repository import GLib, Gst  # noqa: E402


class GStreamerAudio(AudioBase):
    """Audio implementation using GStreamer.

    Extends ``AudioBase`` with a GStreamer-specific helper:

    - ``clear_player()``: flush the playback path (appsrc branch and mixer
      output) via GStreamer flush events, dropping any queued audio.

    (``clear_output_buffer()`` is deprecated and does nothing; use
    ``clear_player()`` instead.)

    """

    PLAYBACK_SINK_BUFFER_TIME_US = 50_000
    PLAYBACK_SINK_LATENCY_TIME_US = 5_000

    def __init__(self, log_level: str = "INFO") -> None:
        """Initialize recording and playback pipelines.

        Args:
            log_level: Logging level for audio operations.
                Options: ``'DEBUG'``, ``'INFO'``, ``'WARNING'``, ``'ERROR'``,
                ``'CRITICAL'``.

        """
        super().__init__(log_level=log_level)

        self._head_wobbler: Optional[HeadWobbler] = None

        self._loop = GLib.MainLoop()
        self._thread_bus_calls = Thread(target=lambda: self._loop.run(), daemon=True)
        self._thread_bus_calls.start()

        self._webrtcechoprobe: Optional[Gst.Element] = None

        self._recording = False
        self._playing = False

        self._pipeline_record = Gst.Pipeline.new("reachymini_audio_record")
        self._init_pipeline_record(self._pipeline_record)
        # One pipeline per direction, so stopping or flushing playback never
        # touches the mic. Except with the software AEC: webrtcdsp and
        # webrtcechoprobe must share a clock and base time to align the
        # far-end reference with the mic, and restarting playback in its own
        # pipeline loses that alignment.
        self._shared_pipeline = self._webrtcechoprobe is not None
        self._pipeline_playback = (
            self._pipeline_record
            if self._shared_pipeline
            else Gst.Pipeline.new("reachymini_audio_playback")
        )
        self._buses: list[Gst.Bus] = []
        self._watch_bus(self._pipeline_record)
        if not self._shared_pipeline:
            self._watch_bus(self._pipeline_playback)

        self._sound = SoundPlaybin(self.logger, on_end=self._on_sound_end)
        self._init_pipeline_playback(self._pipeline_playback)

    def _watch_bus(self, pipeline: Gst.Pipeline) -> None:
        bus = pipeline.get_bus()
        bus.add_watch(GLib.PRIORITY_DEFAULT, self._on_bus_message, pipeline)
        self._buses.append(bus)

    def _init_pipeline_record(self, pipeline: Gst.Pipeline) -> None:
        self._appsink_audio = Gst.ElementFactory.make("appsink")
        caps = Gst.Caps.from_string(
            f"audio/x-raw,rate={self.SAMPLE_RATE},channels={self.CHANNELS},format=F32LE,layout=interleaved"
        )
        self._appsink_audio.set_property("caps", caps)
        self._appsink_audio.set_property("drop", True)  # avoid overflow
        self._appsink_audio.set_property("max-buffers", 200)

        audiosrc: Optional[Gst.Element] = None
        webrtcdsp: Optional[Gst.Element] = None

        if has_reachymini_asoundrc():
            # Wireless CM4: use the preconfigured .asoundrc ALSA devices
            # which route through the XMOS AEC loopback properly.
            audiosrc = Gst.ElementFactory.make("alsasrc")
            audiosrc.set_property("device", "reachymini_audio_src")
            self.logger.info("Using .asoundrc audio source: reachymini_audio_src")
        else:
            id_audio_card = get_audio_device("Source")

            if id_audio_card is None:
                self.logger.warning(
                    "No specific audio card found, using default audio source."
                )
                audiosrc = Gst.ElementFactory.make("autoaudiosrc")  # use default mic
                self._webrtcechoprobe = Gst.ElementFactory.make("webrtcechoprobe")
                webrtcdsp = Gst.ElementFactory.make("webrtcdsp")
                if self._webrtcechoprobe is None or webrtcdsp is None:
                    self.logger.warning(
                        "Cannot enable webrtcdsp. Check if gst-plugins-bad are available."
                    )
                    # Drop both so the playback chain doesn't wire a probe
                    # without a matching DSP (or vice versa).
                    self._webrtcechoprobe = None
                    webrtcdsp = None
                else:
                    # Pair probe ↔ dsp so the playback signal is used as the
                    # far-end reference for echo cancellation on the mic path.
                    self._webrtcechoprobe.set_property("name", AEC_PROBE_NAME)
                    webrtcdsp.set_property("probe", AEC_PROBE_NAME)
                    self.logger.info("Enabling webRTC echo cancellation.")
            elif platform.system() == "Windows":
                audiosrc = Gst.ElementFactory.make("wasapi2src")
                audiosrc.set_property("device", id_audio_card)
            elif platform.system() == "Darwin":
                audiosrc = Gst.ElementFactory.make("osxaudiosrc")
                audiosrc.set_property("unique-id", id_audio_card)
            else:
                audiosrc = Gst.ElementFactory.make("pulsesrc")
                audiosrc.set_property("device", f"{id_audio_card}")

        queue = Gst.ElementFactory.make("queue")
        audioconvert = Gst.ElementFactory.make("audioconvert")
        audioresample = Gst.ElementFactory.make("audioresample")

        if not all([audiosrc, queue, audioconvert, audioresample, self._appsink_audio]):
            raise RuntimeError("Failed to create GStreamer elements")

        pipeline.add(audiosrc)
        pipeline.add(queue)
        pipeline.add(audioconvert)
        pipeline.add(audioresample)
        pipeline.add(self._appsink_audio)

        if webrtcdsp:
            # webrtcdsp requires S16LE at 8/16/32/48 kHz — convert/resample
            # in, then convert back to F32LE at SAMPLE_RATE for the appsink.
            ac_in = Gst.ElementFactory.make("audioconvert")
            ar_in = Gst.ElementFactory.make("audioresample")
            cf_in = Gst.ElementFactory.make("capsfilter")
            cf_in.set_property(
                "caps",
                Gst.Caps.from_string(
                    f"audio/x-raw,format=S16LE,rate={AEC_RATE},"
                    f"channels={self.CHANNELS},layout=interleaved"
                ),
            )
            for el in (ac_in, ar_in, cf_in, webrtcdsp):
                pipeline.add(el)
            audiosrc.link(ac_in)
            ac_in.link(ar_in)
            ar_in.link(cf_in)
            cf_in.link(webrtcdsp)
            webrtcdsp.link(queue)
        else:
            audiosrc.link(queue)

        queue.link(audioconvert)
        audioconvert.link(audioresample)
        audioresample.link(self._appsink_audio)

    def _build_audiosink_element(self) -> Gst.Element:
        """Create a platform-appropriate audio sink element."""
        audiosink: Optional[Gst.Element] = None

        if has_reachymini_asoundrc():
            audiosink = Gst.ElementFactory.make("alsasink")
            audiosink.set_property("device", "reachymini_audio_sink")
            self.logger.info("Using .asoundrc audio sink: reachymini_audio_sink")
        else:
            id_audio_card = get_audio_device("Sink")

            if id_audio_card is None:
                self.logger.warning(
                    "No specific audio card found, using default audio sink."
                )
                audiosink = Gst.ElementFactory.make("autoaudiosink")
            elif platform.system() == "Windows":
                audiosink = Gst.ElementFactory.make("wasapi2sink")
                audiosink.set_property("device", id_audio_card)
            elif platform.system() == "Darwin":
                audiosink = Gst.ElementFactory.make("osxaudiosink")
                audiosink.set_property("unique-id", id_audio_card)
            else:
                audiosink = Gst.ElementFactory.make("pulsesink")
                audiosink.set_property("device", f"{id_audio_card}")

        if audiosink is None:
            raise RuntimeError("Failed to create audio sink element")

        if audiosink.find_property("buffer-time") is not None:
            audiosink.set_property("buffer-time", self.PLAYBACK_SINK_BUFFER_TIME_US)
        if audiosink.find_property("latency-time") is not None:
            audiosink.set_property("latency-time", self.PLAYBACK_SINK_LATENCY_TIME_US)

        return audiosink

    def _make_wobbler_appsink(self) -> Gst.Element:
        """Create an appsink that feeds audio to the head wobbler.

        ``sync=True`` so new-sample fires at the buffer's PTS on the
        pipeline clock — i.e. when the audiosink outputs it. The local
        pipeline has a deterministic clock and no network jitter, so
        PTS-based sync gives correct A/V timing for both playbin
        (``play_sound``) and push (``push_audio_sample``) paths.
        """
        appsink = Gst.ElementFactory.make("appsink")
        # Force mono so the speech tapper receives a 1-D float32 array.
        # The per-branch audioconvert in _build_audiosink_tee_bin /
        # _init_pipeline_playback handles the downmix.
        caps = Gst.Caps.from_string(
            f"audio/x-raw,format=F32LE,channels=1,"
            f"rate={self.SAMPLE_RATE},layout=interleaved"
        )
        appsink.set_property("caps", caps)
        appsink.set_property("drop", True)
        appsink.set_property("max-buffers", 5)
        appsink.set_property("sync", True)
        appsink.set_property("emit-signals", True)
        appsink.connect("new-sample", self._on_wobbler_sample)
        return appsink

    def _on_wobbler_sample(self, appsink: Gst.Element) -> Gst.FlowReturn:
        """GStreamer callback: forward audio buffer to the head wobbler.

        The appsink is ``sync=True``, so this callback fires at the
        buffer's PTS on the pipeline clock — audio is playing NOW.
        """
        sample = appsink.pull_sample()
        # Read once: disable_wobbling() may clear the field meanwhile.
        wobbler = self._head_wobbler
        if sample is None or wobbler is None:
            return Gst.FlowReturn.OK
        buf = sample.get_buffer()
        data = buf.extract_dup(0, buf.get_size())
        pcm = np.frombuffer(data, dtype=np.float32)
        wobbler.feed(pcm, time.monotonic_ns())
        return Gst.FlowReturn.OK

    def _build_audiosink_tee_bin(self) -> Gst.Bin:
        """Build a Gst.Bin with a tee splitting audio to speaker and wobbler.

        Per-branch audioconvert+audioresample isolate each leaf's caps
        from the other (the wobbler appsink demands F32LE/2/16000; the
        audiosink wants whatever the device prefers — e.g. on the
        wireless XMOS PCM, anything but its native rate triggers an
        IEC958 fallback that fails to open).

        The bin exposes a single ghost sink pad for use as a playbin audio-sink::

            ghost_sink → tee ─┬→ queue → audioconvert → audioresample → audiosink
                               └→ queue → audioconvert → audioresample → appsink

        """
        audio_bin = Gst.Bin.new("audio_tee_bin")

        tee = Gst.ElementFactory.make("tee")
        queue_speaker = Gst.ElementFactory.make("queue")
        ac_speaker = Gst.ElementFactory.make("audioconvert")
        ar_speaker = Gst.ElementFactory.make("audioresample")
        eq_speaker = make_speaker_eq(self.logger)
        audiosink = self._build_audiosink_element()
        queue_wobbler = Gst.ElementFactory.make("queue")
        ac_wobbler = Gst.ElementFactory.make("audioconvert")
        ar_wobbler = Gst.ElementFactory.make("audioresample")
        appsink_wobbler = self._make_wobbler_appsink()

        for el in (
            tee,
            queue_speaker,
            ac_speaker,
            ar_speaker,
            audiosink,
            queue_wobbler,
            ac_wobbler,
            ar_wobbler,
            appsink_wobbler,
        ):
            audio_bin.add(el)

        tee.link(queue_speaker)
        queue_speaker.link(ac_speaker)
        ac_speaker.link(ar_speaker)
        if eq_speaker is not None:
            audio_bin.add(eq_speaker)
            ar_speaker.link(eq_speaker)
            eq_speaker.link(audiosink)
        else:
            ar_speaker.link(audiosink)

        tee.link(queue_wobbler)
        queue_wobbler.link(ac_wobbler)
        ac_wobbler.link(ar_wobbler)
        ar_wobbler.link(appsink_wobbler)

        ghost_pad = Gst.GhostPad.new("sink", tee.get_static_pad("sink"))
        audio_bin.add_pad(ghost_pad)

        return audio_bin

    def _init_pipeline_playback(self, pipeline: Gst.Pipeline) -> None:
        self._appsrc = Gst.ElementFactory.make("appsrc")
        # We stamp the first buffer of each utterance ourselves (DISCONT +
        # running-time PTS) and leave follow-up buffers with no timestamp
        # so the audiomixer places them contiguously by byte offset.
        self._appsrc.set_property("do-timestamp", False)
        self._appsrc.set_property("format", Gst.Format.TIME)
        self._appsrc.set_property("is-live", True)
        caps = Gst.Caps.from_string(
            f"audio/x-raw,format=F32LE,channels={self.CHANNELS},rate={self.SAMPLE_RATE},layout=interleaved"
        )
        self._appsrc.set_property("caps", caps)

        mixer = Gst.ElementFactory.make("audiomixer")
        self._mixer = mixer
        appsrc_queue = Gst.ElementFactory.make("queue")

        silence = Gst.ElementFactory.make("audiotestsrc")
        silence.set_property("is-live", True)
        silence.set_property("wave", 4)  # silence
        # Pin silence caps to the appsrc format so audiomixer sees matching
        # inputs (it can't aggregate F32LE@N and S16@44100 together).
        silence_caps = Gst.ElementFactory.make("capsfilter")
        silence_caps.set_property("caps", caps)
        silence_queue = Gst.ElementFactory.make("queue")

        tee = Gst.ElementFactory.make("tee")
        queue_speaker = Gst.ElementFactory.make("queue")
        ac_speaker = Gst.ElementFactory.make("audioconvert")
        ar_speaker = Gst.ElementFactory.make("audioresample")
        eq_speaker = make_speaker_eq(self.logger)
        audiosink = self._build_audiosink_element()
        queue_wobbler = Gst.ElementFactory.make("queue")
        ac_wobbler = Gst.ElementFactory.make("audioconvert")
        ar_wobbler = Gst.ElementFactory.make("audioresample")
        appsink_wobbler = self._make_wobbler_appsink()

        for el in (
            self._appsrc,
            appsrc_queue,
            silence,
            silence_caps,
            silence_queue,
            mixer,
            tee,
            queue_speaker,
            ac_speaker,
            ar_speaker,
            audiosink,
            queue_wobbler,
            ac_wobbler,
            ar_wobbler,
            appsink_wobbler,
        ):
            pipeline.add(el)
        if eq_speaker is not None:
            pipeline.add(eq_speaker)

        self._appsrc.link(appsrc_queue)
        appsrc_queue.link(mixer)
        silence.link(silence_caps)
        silence_caps.link(silence_queue)
        silence_queue.link(mixer)

        # Pin output to the input format: mixer-side conversion segfaults on GStreamer 1.28 (#1525).
        mixer_caps = Gst.ElementFactory.make("capsfilter")
        mixer_caps.set_property("caps", caps)
        pipeline.add(mixer_caps)
        mixer.link(mixer_caps)

        if self._webrtcechoprobe is not None:
            # webrtcechoprobe requires S16LE at 8/16/32/48 kHz.
            ac_probe = Gst.ElementFactory.make("audioconvert")
            ar_probe = Gst.ElementFactory.make("audioresample")
            cf_probe = Gst.ElementFactory.make("capsfilter")
            cf_probe.set_property(
                "caps",
                Gst.Caps.from_string(
                    f"audio/x-raw,format=S16LE,rate={AEC_RATE},"
                    f"channels={self.CHANNELS},layout=interleaved"
                ),
            )
            for el in (ac_probe, ar_probe, cf_probe, self._webrtcechoprobe):
                pipeline.add(el)
            mixer_caps.link(ac_probe)
            ac_probe.link(ar_probe)
            ar_probe.link(cf_probe)
            cf_probe.link(self._webrtcechoprobe)
            self._webrtcechoprobe.link(tee)
        else:
            mixer_caps.link(tee)

        tee.link(queue_speaker)
        queue_speaker.link(ac_speaker)
        ac_speaker.link(ar_speaker)
        if eq_speaker is not None:
            ar_speaker.link(eq_speaker)
            eq_speaker.link(audiosink)
        else:
            ar_speaker.link(audiosink)
        tee.link(queue_wobbler)
        queue_wobbler.link(ac_wobbler)
        ac_wobbler.link(ar_wobbler)
        ar_wobbler.link(appsink_wobbler)

    def _on_bus_message(
        self, bus: Gst.Bus, msg: Gst.Message, pipeline: Gst.Pipeline
    ) -> bool:
        wobbler = self._head_wobbler
        if msg.type == Gst.MessageType.EOS and wobbler is not None:
            wobbler.stop()
        return super()._on_bus_message(bus, msg, pipeline)

    def _dump_latency(self) -> None:
        query = Gst.Query.new_latency()
        self._pipeline_playback.query(query)
        self.logger.info(f"Audio pipeline latency {query.parse_latency()}")

    def start_recording(self) -> None:
        """Start capturing audio from the microphone."""
        if self._shared_pipeline and self._playing and not self._recording:
            # Drop what the mic captured for playback's sake and realign the AEC.
            self._pipeline_record.set_state(Gst.State.NULL)
        self._recording = True
        self._pipeline_record.set_state(Gst.State.PLAYING)

    def get_audio_sample(self) -> Optional[npt.NDArray[np.float32]]:
        """Pull the next recorded audio chunk; ``None`` unless recording."""
        if self._shared_pipeline and not self._recording:
            # The pipeline may be running for playback alone.
            return None
        return super().get_audio_sample()

    def stop_recording(self) -> None:
        """Stop capturing audio; playback goes on."""
        self._recording = False
        if not (self._shared_pipeline and self._playing):
            self._pipeline_record.set_state(Gst.State.NULL)

    def start_playing(self) -> None:
        """Start the playback pipeline so ``push_audio_sample`` can feed data."""
        wobbler = self._head_wobbler
        if wobbler is not None:
            wobbler.start()
        self._appsrc_pts = -1
        self._playing = True
        self._pipeline_playback.set_state(Gst.State.PLAYING)
        GLib.timeout_add_seconds(5, self._dump_latency)

    def stop_playing(self) -> None:
        """Stop playback and drop queued audio; recording goes on."""
        wobbler = self._head_wobbler
        if wobbler is not None:
            wobbler.stop()
        self._appsrc_pts = -1
        self._playing = False
        self._pipeline_playback.set_state(Gst.State.NULL)
        if self._shared_pipeline and self._recording:
            # Restart for the mic. A flush would keep it gapless, but the AEC
            # drifts out of alignment after a few of them.
            self._pipeline_record.set_state(Gst.State.PLAYING)
        self._sound.stop()

    def push_audio_sample(self, data: npt.NDArray[np.float32]) -> None:
        """Push audio data to the speaker; dropped unless playback is started."""
        if self._shared_pipeline and not self._playing:
            # The pipeline may be running for the mic alone.
            return
        super().push_audio_sample(data)

    def clear_player(self) -> None:
        """Drop all queued playback audio immediately (barge-in)."""
        wobbler = self._head_wobbler
        if wobbler is not None:
            wobbler.reset()
        if self._appsrc is not None:
            self._appsrc_pts = -1
            # Paused so the mixer can't push into the flush: FLUSHING would
            # stop its output task for good.
            self._pipeline_playback.set_state(Gst.State.PAUSED)
            self._appsrc.send_event(Gst.Event.new_flush_start())
            self._appsrc.send_event(Gst.Event.new_flush_stop(reset_time=False))
            # audiomixer doesn't forward a single-pad flush: flush its output
            # too, then resend the segment the flush cleared downstream.
            mixer_src = self._mixer.get_static_pad("src")
            segment = mixer_src.get_sticky_event(Gst.EventType.SEGMENT, 0)
            mixer_src.push_event(Gst.Event.new_flush_start())
            mixer_src.push_event(Gst.Event.new_flush_stop(reset_time=False))
            if segment is not None:
                # A copy: GStreamer 1.24 skips re-pushing the same event object.
                mixer_src.push_event(Gst.Event.new_segment(segment.parse_segment()))
            self._pipeline_playback.set_state(Gst.State.PLAYING)
            self.logger.info("Cleared player queue")
        else:
            self.logger.warning(
                "AppSrc is not initialized. Call start_playing() first."
            )

    def play_sound(self, sound_file: str) -> None:
        """Play a sound file through the Reachy Mini Audio card.

        The file is played via a GStreamer ``playbin`` routed to the same
        audio sink used by the push-based playback pipeline.  When the head
        wobbler is enabled the audio is also forked to it via a tee.

        Args:
            sound_file: Absolute path **or** filename relative to the
                built-in assets directory.

        Raises:
            FileNotFoundError: If the file cannot be found.

        """
        if not os.path.exists(sound_file):
            file_path = f"{ASSETS_ROOT_PATH}/{sound_file}"
            if not os.path.exists(file_path):
                raise FileNotFoundError(
                    f"Sound file {sound_file} not found in assets directory or given path."
                )
        else:
            file_path = sound_file

        playbin = Gst.ElementFactory.make("playbin", "player")
        if not playbin:
            self.logger.error("Failed to create playbin element")
            return

        # Fix for Windows: use file:/// and forward slashes
        if os.name == "nt":
            uri_path = file_path.replace("\\", "/")
            if not uri_path.startswith("/") and ":" in uri_path:
                # Ensure three slashes after file: for absolute paths (file:///C:/...)
                uri = f"file:///{uri_path}"
            else:
                uri = f"file://{uri_path}"
        else:
            uri = f"file://{file_path}"
        playbin.set_property("uri", uri)

        playbin.set_property("audio-sink", self._build_audiosink_tee_bin())
        wobbler = self._head_wobbler
        if wobbler is not None:
            wobbler.reset()
            wobbler.start()

        self._sound.play(playbin)

    def _on_sound_end(self) -> None:
        wobbler = self._head_wobbler
        if wobbler is not None:
            wobbler.stop()

    def upload_sound(self, sound_file: str) -> str:
        """No-op for the local backend — the file is already accessible.

        Returns:
            The unchanged *sound_file* path.

        """
        return sound_file

    def list_sounds(self) -> list[str]:
        """No-op for the local backend.

        Returns:
            An empty list.

        """
        return []

    def delete_sound(self, filename: str) -> bool:
        """No-op for the local backend.

        Returns:
            Always ``False``.

        """
        return False

    def get_DoA(self) -> tuple[float, bool] | None:
        """Get the Direction of Arrival (DoA) from the ReSpeaker.

        Returns:
            A tuple ``(angle_radians, speech_detected)`` or ``None``
            if the device is unavailable.

        """
        return self._doa.get_DoA()

    def enable_wobbling(self, callback: Callable[[SpeechOffsets], None]) -> None:
        """Enable head wobbling driven by audio playback.

        Args:
            callback: Called with ``(x_m, y_m, z_m, roll_rad, pitch_rad,
                yaw_rad)`` for each movement hop.

        """
        old, self._head_wobbler = (
            self._head_wobbler,
            HeadWobbler(callback, sample_rate=self.SAMPLE_RATE),
        )
        if old is not None:
            old.close()
        self.logger.info("Head wobbler enabled")

    def disable_wobbling(self) -> None:
        """Disable head wobbling."""
        old, self._head_wobbler = self._head_wobbler, None
        if old is not None:
            old.close()
            self.logger.info("Head wobbler disabled")

    def cleanup(self) -> None:
        """Release all resources (pipelines, USB devices)."""
        wobbler = self._head_wobbler
        if wobbler is not None:
            wobbler.stop()
        self._doa.close()

    def __del__(self) -> None:
        """Ensure GStreamer resources are released."""
        self.cleanup()
        self._loop.quit()
        for bus in self._buses:
            bus.remove_watch()
