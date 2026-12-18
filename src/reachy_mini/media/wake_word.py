"""Wake-word detection for the Reachy Mini daemon.

A GStreamer pipeline (mic -> appsink) feeds 16 kHz mono int16 audio to an
openWakeWord-format model, run directly on onnxruntime: a frozen melspectrogram
and embedding model shared by all wake words, plus a small per-phrase head.

The embedding is ~90% of the cost (about 15 ms per 80 ms frame on a CM4), so a
gate skips it while nobody speaks: the sound card's speech flag when there is
one, else an energy detector. The last ~1.9 s of audio is kept and replayed
when the gate opens, so the start of the phrase is not lost.
"""

import logging
import threading
import time
from collections import deque
from pathlib import Path
from typing import Callable, Optional

import gi
import numpy as np
import numpy.typing as npt

from reachy_mini.media.media_server import build_audio_source

gi.require_version("Gst", "1.0")
gi.require_version("GstApp", "1.0")

from gi.repository import Gst, GstApp  # noqa: E402, F401

# Full head, not lite: lite fired on keyboard typing at 0.91, inside the range
# of real hits, while full kept real hits at 0.97-1.00 for the same cost.
DEFAULT_MODEL = "pollen-robotics/nanowakeword-wake-up:wake_up_v1.onnx"
DEFAULT_THRESHOLD = 0.85

SAMPLE_RATE = 16_000
CHUNK = 1280  # 80 ms, the model's frame size
MEL_CONTEXT = 480  # 3 mel hops carried over from the previous frame
N_MELS = 76  # mel frames per embedding
EMBEDDING_DIM = 96
PREROLL_FRAMES = 24  # 1.92 s: a full 16-frame head window plus some slack
GATE_HOLD_S = 2.0  # keep scoring this long after the last speech signal
ENERGY_WINDOW_FRAMES = 75  # 6 s of frame RMS for the noise floor
ENERGY_RATIO = 3.0  # open when a frame is this much louder than the floor

GATE_MODES = ("card", "energy", "off")

# The shared feature models every head is trained on, from openWakeWord's v0.5.1
# release (nanowakeword ships the same bytes). Pinned so a head never silently
# runs on different features.
_FEATURES_URL = "https://github.com/dscripka/openWakeWord/releases/download/v0.5.1"
FEATURE_MODELS = {
    "melspectrogram.onnx": "ba2b0e0f8b7b875369a2c89cb13360ff53bac436f2895cced9f479fa65eb176f",
    "embedding_model.onnx": "70d164290c1d095d1d4ee149bc5e00543250a7316b59f31d056cff7bd3075c1f",
}


def _feature_model(name: str) -> Path:
    """Return the cached feature model, downloading and checking it once."""
    import hashlib
    import urllib.request

    from platformdirs import user_cache_dir

    path = Path(user_cache_dir("reachy_mini")) / "wake_word" / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(f"{_FEATURES_URL}/{name}", timeout=30) as r:
            data = r.read()
        if hashlib.sha256(data).hexdigest() != FEATURE_MODELS[name]:
            raise ValueError(f"{name}: sha256 mismatch, refusing to use it")
        tmp = path.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.rename(path)
    return path


def resolve_model(model: str) -> tuple[Path, Path, Path]:
    """Return (melspectrogram, embedding, head) paths for ``<repo or dir>[:<head>]``.

    Without ``:<head>``, the source must hold exactly one head ``.onnx``.
    """
    source, _, head_name = model.rpartition(":")  # rpartition: Windows drive letters
    if not source:  # no ":" at all
        source, head_name = model, ""
    if Path(model).exists():  # a local path that happens to contain ":"
        source, head_name = model, ""
    root = Path(source)
    if not root.is_dir():
        from huggingface_hub import snapshot_download

        pattern = head_name or "*.onnx"
        root = Path(snapshot_download(source, allow_patterns=[pattern]))
    if head_name:
        head = root / head_name
        if not head.is_file():
            raise ValueError(f"no wake-word head {head_name} in {source}")
    else:
        heads = sorted(p for p in root.glob("*.onnx") if p.name not in FEATURE_MODELS)
        if len(heads) != 1:
            raise ValueError(f"expected one wake-word head in {source}, found {heads}")
        head = heads[0]
    mel, emb = (_feature_model(n) for n in FEATURE_MODELS)
    return mel, emb, head


class WakeWordModel:
    """openWakeWord streaming inference, one 80 ms int16 frame per call."""

    def __init__(self, melspec: Path, embedding: Path, head: Path) -> None:
        """Load the three ONNX models on one CPU thread each."""
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1

        def load(p: Path) -> "ort.InferenceSession":
            return ort.InferenceSession(
                str(p), opts, providers=["CPUExecutionProvider"]
            )

        self._mel = load(melspec)
        self._emb = load(embedding)
        self._head = load(head)
        self._mel_in = self._mel.get_inputs()[0].name
        self._emb_in = self._emb.get_inputs()[0].name
        self._head_in = self._head.get_inputs()[0].name
        self._n_feat = int(self._head.get_inputs()[0].shape[1])
        self.name = head.stem
        self.reset()

    def reset(self) -> None:
        """Forget all audio context."""
        self._raw: npt.NDArray[np.float32] = np.zeros(
            CHUNK + MEL_CONTEXT, dtype=np.float32
        )
        self._mels: npt.NDArray[np.float32] = np.ones((N_MELS, 32), dtype=np.float32)
        self._feats: npt.NDArray[np.float32] = np.zeros(
            (self._n_feat, EMBEDDING_DIM), dtype=np.float32
        )
        self._frames = 0

    def predict(self, frame: npt.NDArray[np.int16]) -> float:
        """Push one CHUNK-sample frame, return the wake-word score (0-1)."""
        self._raw = np.concatenate((self._raw[-MEL_CONTEXT:], frame.astype(np.float32)))
        mel = self._mel.run(None, {self._mel_in: self._raw[None]})[0].squeeze()
        self._mels = np.vstack((self._mels, mel / 10 + 2))[-N_MELS:]
        emb = self._emb.run(None, {self._emb_in: self._mels[None, :, :, None]})[0]
        self._feats = np.vstack((self._feats, emb.reshape(1, EMBEDDING_DIM)))[
            -self._n_feat :
        ]
        self._frames += 1
        score = float(
            self._head.run(None, {self._head_in: self._feats[None]})[0].item()
        )
        # Score only full windows of real embeddings: some heads fire on the
        # zero padding (nanowakeword's "wake up" scores it 0.995).
        return score if self._frames >= self._n_feat else 0.0


class SpeechGate:
    """Decide per frame whether to run the model, with pre-roll and hold."""

    def __init__(
        self,
        mode: str,
        card_speech: Optional[Callable[[], Optional[bool]]] = None,
    ) -> None:
        """``card_speech`` returns the sound card's speech flag, None if unknown."""
        if mode not in GATE_MODES:
            raise ValueError(f"gate must be one of {GATE_MODES}, got {mode!r}")
        self.mode = mode
        self._card_speech = card_speech
        self._rms: deque[float] = deque(maxlen=ENERGY_WINDOW_FRAMES)
        self._open_until = 0.0

    def _speech(self, frame: npt.NDArray[np.int16]) -> bool:
        rms = float(np.sqrt(np.mean(frame.astype(np.float32) ** 2)))
        self._rms.append(rms)
        if self.mode == "card" and self._card_speech is not None:
            flag = self._card_speech()
            if flag is not None:
                return flag
        # Energy fallback: louder than the quietest frame of the last 6 s.
        return rms > ENERGY_RATIO * max(min(self._rms), 1.0)

    def update(self, frame: npt.NDArray[np.int16], now: float) -> bool:
        """Return True when this frame should be scored."""
        if self.mode == "off":
            return True
        if self._speech(frame):
            self._open_until = now + GATE_HOLD_S
        return now < self._open_until


class WakeWordDetector:
    """Listen for the wake word on the mic and fire a callback on detection."""

    def __init__(
        self,
        on_detection: Callable[[], None],
        should_listen: Callable[[], bool] = lambda: True,
        card_speech: Optional[Callable[[], Optional[bool]]] = None,
        model: str = DEFAULT_MODEL,
        threshold: float = DEFAULT_THRESHOLD,
        gate: str = "card",
        cooldown_s: float = 2.0,
    ) -> None:
        """Create a detector; nothing is loaded or captured until :meth:`start`.

        Args:
            on_detection: Called on the capture thread. Must return promptly.
            should_listen: When False, audio is dropped without inference.
            card_speech: The sound card's speech flag, None when unknown.
            model: Hub repo id or local dir of an openWakeWord-format model.
            threshold: Detection score threshold (0-1).
            gate: "card" (speech flag, energy fallback), "energy" or "off".
            cooldown_s: Minimum seconds between two detections.

        """
        self._logger = logging.getLogger(__name__)
        self._on_detection = on_detection
        self._should_listen = should_listen
        self._model_id = model
        self._threshold = threshold
        self._cooldown_s = cooldown_s
        self._gate = SpeechGate(gate, card_speech)

        self._model: Optional[WakeWordModel] = None
        self._pipeline: Optional[Gst.Pipeline] = None
        self._appsink: Optional[Gst.Element] = None
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._lock = threading.Lock()

        self._buf: npt.NDArray[np.int16] = np.empty(0, dtype=np.int16)
        self._preroll: deque[npt.NDArray[np.int16]] = deque(maxlen=PREROLL_FRAMES)
        self._scoring = False
        self._last_detection = 0.0
        self._burst_max = 0.0
        self._recent: deque[float] = deque(maxlen=5)  # logged on detection

        Gst.init([])

    def start(self) -> bool:
        """Load the model and start capturing; return False if unavailable."""
        with self._lock:
            if self._running:
                return True
            try:
                if self._model is None:
                    self._model = WakeWordModel(*resolve_model(self._model_id))
            except Exception as e:
                self._logger.warning(f"Wake word disabled, model failed to load: {e}")
                return False
            if not self._start_pipeline():
                return False
            self._logger.info(
                f"Wake word '{self._model.name}' listening "
                f"(gate={self._gate.mode}, threshold={self._threshold})."
            )
            return True

    def stop(self) -> None:
        """Stop capturing and tear the pipeline down."""
        with self._lock:
            self._running = False
            if self._thread is not None:
                self._thread.join(timeout=1.0)
                self._thread = None
            if self._pipeline is not None:
                self._pipeline.set_state(Gst.State.NULL)
                self._pipeline = None
            self._appsink = None

    # -- capture ---------------------------------------------------------
    def _start_pipeline(self) -> bool:
        src = build_audio_source(
            self._logger
        )  # wireless: ALSA dsnoop, shared with apps
        if src is None:
            self._logger.warning("Wake word disabled, no audio source.")
            return False
        pipeline = Gst.Pipeline.new("wake_word")
        convert = Gst.ElementFactory.make("audioconvert")
        resample = Gst.ElementFactory.make("audioresample")
        appsink = Gst.ElementFactory.make("appsink")
        appsink.set_property(
            "caps",
            Gst.Caps.from_string(
                f"audio/x-raw,format=S16LE,rate={SAMPLE_RATE},channels=1,"
                "layout=interleaved"
            ),
        )
        appsink.set_property("drop", True)
        # ~1.6 s of 16 ms ALSA periods: holds the audio that arrives while the
        # pre-roll replay (~450 ms on a CM4) runs, so the phrase isn't cut.
        appsink.set_property("max-buffers", 100)
        appsink.set_property("sync", False)
        for el in (src, convert, resample, appsink):
            pipeline.add(el)
        src.link(convert)
        convert.link(resample)
        resample.link(appsink)
        if pipeline.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
            self._logger.warning("Wake word disabled, capture pipeline failed.")
            pipeline.set_state(Gst.State.NULL)
            return False
        self._pipeline = pipeline
        self._appsink = appsink
        self._running = True
        self._thread = threading.Thread(target=self._run, name="wake-word", daemon=True)
        self._thread.start()
        return True

    def _run(self) -> None:
        appsink = self._appsink
        bus = self._pipeline.get_bus() if self._pipeline else None
        assert appsink is not None and bus is not None
        while self._running:
            msg = bus.pop_filtered(Gst.MessageType.ERROR)
            if msg is not None:
                err, debug = msg.parse_error()
                self._logger.warning(
                    f"Wake word capture error: {err.message} ({debug})"
                )
            sample = appsink.try_pull_sample(int(0.1 * Gst.SECOND))
            if sample is None:
                continue
            buf = sample.get_buffer()
            pcm = np.frombuffer(buf.extract_dup(0, buf.get_size()), dtype=np.int16)
            try:
                self.process(pcm)
            except Exception:
                self._logger.exception("Wake word processing failed")

    # -- detection -------------------------------------------------------
    def process(self, pcm: npt.NDArray[np.int16]) -> None:
        """Feed raw 16 kHz int16 audio (any length). Public for tests."""
        if not self._should_listen():
            self._buf = np.empty(0, dtype=np.int16)
            self._preroll.clear()
            self._scoring = False
            return
        self._buf = np.concatenate((self._buf, pcm))
        while len(self._buf) >= CHUNK:
            frame, self._buf = self._buf[:CHUNK], self._buf[CHUNK:]
            self._frame(frame)

    def _frame(self, frame: npt.NDArray[np.int16]) -> None:
        assert self._model is not None
        now = time.monotonic()
        open_ = self._gate.update(frame, now)
        if not open_:
            if self._scoring:
                self._end_burst()
            self._preroll.append(frame)
            return

        if not self._scoring:
            # Gate just opened: rebuild context from the pre-roll first.
            self._scoring = True
            self._model.reset()
            frames = [*self._preroll, frame]
            self._preroll.clear()
        else:
            frames = [frame]

        score = 0.0
        for f in frames:
            s = self._model.predict(f)
            self._recent.append(s)
            score = max(score, s)
        self._burst_max = max(self._burst_max, score)

        if score >= self._threshold and now - self._last_detection >= self._cooldown_s:
            self._last_detection = now
            # The frames before the hit show a real phrase's ramp vs a lone spike.
            trace = " ".join(f"{s:.2f}" for s in self._recent)
            self._logger.info(f"Wake word detected (score={score:.3f}, last {trace}).")
            self._model.reset()
            self._burst_max = 0.0  # logged above; don't report it again as a near miss
            try:
                self._on_detection()
            except Exception:
                self._logger.exception("Wake word on_detection callback failed")

    def _end_burst(self) -> None:
        self._scoring = False
        if self._burst_max >= 0.3:  # near misses help tune the threshold
            self._logger.info(
                f"Wake word burst ended, max score {self._burst_max:.3f}."
            )
        self._burst_max = 0.0
