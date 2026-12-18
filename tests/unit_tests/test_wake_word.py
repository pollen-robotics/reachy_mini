"""Tests for the wake-word gate and detection loop (no model, no audio device)."""

import numpy as np
import pytest

from reachy_mini.media import wake_word
from reachy_mini.media.wake_word import (
    CHUNK,
    GATE_HOLD_S,
    PREROLL_FRAMES,
    SpeechGate,
    WakeWordDetector,
)

QUIET = np.full(CHUNK, 10, dtype=np.int16)
LOUD = np.full(CHUNK, 3000, dtype=np.int16)


def test_gate_off_always_scores() -> None:
    gate = SpeechGate("off")
    assert gate.update(QUIET, 0.0)


def test_gate_rejects_unknown_mode() -> None:
    with pytest.raises(ValueError):
        SpeechGate("silero")


def test_energy_gate_opens_on_loud_frame_and_holds() -> None:
    gate = SpeechGate("energy")
    assert not any(gate.update(QUIET, t * 0.08) for t in range(20))
    assert gate.update(LOUD, 2.0)
    assert gate.update(QUIET, 2.0 + GATE_HOLD_S - 0.1)  # held open
    assert not gate.update(QUIET, 2.0 + GATE_HOLD_S + 0.1)


def test_card_gate_uses_flag_then_falls_back_to_energy() -> None:
    flag: list[bool | None] = [True]
    gate = SpeechGate("card", card_speech=lambda: flag[0])
    assert gate.update(QUIET, 0.0)  # card says speech, even if quiet
    flag[0] = None  # no card reading yet: energy decides
    assert not gate.update(QUIET, 10.0)
    assert gate.update(LOUD, 10.1)


class FakeModel:
    """Scores 1.0 on loud frames, records every frame it sees."""

    name = "fake"

    def __init__(self) -> None:
        self.seen: list[int] = []
        self.resets = 0

    def reset(self) -> None:
        self.resets += 1

    def predict(self, frame: np.ndarray) -> float:
        self.seen.append(int(frame[0]))
        return 1.0 if frame[0] >= 3000 else 0.0


def make_detector(**kwargs) -> tuple[WakeWordDetector, FakeModel, list[int]]:  # type: ignore[no-untyped-def]
    hits: list[int] = []
    det = WakeWordDetector(on_detection=lambda: hits.append(1), gate="energy", **kwargs)
    model = FakeModel()
    det._model = model  # type: ignore[assignment]
    return det, model, hits


def test_preroll_is_replayed_when_gate_opens() -> None:
    det, model, hits = make_detector()
    for i in range(30):  # quiet: nothing scored, last PREROLL_FRAMES kept
        det.process(np.full(CHUNK, 100 + i, dtype=np.int16))
    assert model.seen == []
    det.process(LOUD)
    assert model.seen == [*range(100 + 30 - PREROLL_FRAMES, 100 + 30), 3000]
    assert hits == [1]


def test_cooldown_and_should_listen() -> None:
    listening = [True]
    det, model, hits = make_detector(should_listen=lambda: listening[0])
    det.process(QUIET)  # noise floor
    det.process(np.concatenate([LOUD, LOUD]))
    assert hits == [1]  # second frame within the cooldown
    scored = len(model.seen)
    listening[0] = False
    det.process(LOUD)
    assert len(model.seen) == scored  # dropped without inference


def test_resolve_model_picks_the_head(tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setattr(wake_word, "_feature_model", lambda n: tmp_path / "cache" / n)
    for name in ("melspectrogram.onnx", "embedding_model.onnx", "hey_x.onnx"):
        (tmp_path / name).touch()
    mel, emb, head = wake_word.resolve_model(str(tmp_path))
    assert (mel.name, emb.name, head.name) == (
        "melspectrogram.onnx",
        "embedding_model.onnx",
        "hey_x.onnx",
    )
    assert mel.parent.name == "cache"  # always the pinned features, never the repo's
    (tmp_path / "hey_x_lite.onnx").touch()
    with pytest.raises(ValueError):  # two heads: ambiguous without ":<head>"
        wake_word.resolve_model(str(tmp_path))
    assert (
        wake_word.resolve_model(f"{tmp_path}:hey_x_lite.onnx")[2].name
        == "hey_x_lite.onnx"
    )
    with pytest.raises(ValueError):
        wake_word.resolve_model(f"{tmp_path}:missing.onnx")


def test_feature_model_rejects_bad_sha(tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    import io
    import urllib.request

    monkeypatch.setattr("platformdirs.user_cache_dir", lambda _: str(tmp_path))
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b"evil"))
    with pytest.raises(ValueError):
        wake_word._feature_model("melspectrogram.onnx")
    assert not (tmp_path / "wake_word" / "melspectrogram.onnx").exists()


def test_resolve_model_splits_head_at_the_last_colon(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    import huggingface_hub

    asked: list[str] = []

    def fake_snapshot(source: str, **kwargs):  # type: ignore[no-untyped-def]
        asked.append(source)
        raise RuntimeError("stop here")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot)
    with pytest.raises(RuntimeError):
        wake_word.resolve_model(r"C:\models\ww:wake.onnx")  # Windows drive letter
    assert asked == [r"C:\models\ww"]


@pytest.mark.asyncio
async def test_start_wake_word_detector_retries_until_it_starts() -> None:
    from reachy_mini.daemon.app.startup_app import start_wake_word_detector

    results = [False, False, True]

    class Det:
        def start(self) -> bool:
            return results.pop(0)

    await start_wake_word_detector(Det(), retry_s=0)  # type: ignore[arg-type]
    assert results == []


@pytest.mark.asyncio
async def test_wake_word_does_not_start_the_app_twice(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    import asyncio

    from reachy_mini.daemon.app import startup_app

    calls: list[str] = []
    release = asyncio.Event()

    async def fake_wake_or_start(app_manager, daemon, name, source):  # type: ignore[no-untyped-def]
        calls.append(name)
        await release.wait()  # a wake-up motion takes seconds
        return True

    monkeypatch.setattr(
        startup_app, "wake_or_start_startup_app_if_idle", fake_wake_or_start
    )
    monkeypatch.setattr(
        startup_app.startup_app_config, "get_startup_app", lambda: "conv"
    )
    det = startup_app.make_wake_word_detector(None, None, asyncio.get_running_loop())  # type: ignore[arg-type]

    det._on_detection()
    await asyncio.sleep(0.01)
    det._on_detection()  # heard again during the wake-up: ignored
    await asyncio.sleep(0.01)
    assert calls == ["conv"]

    release.set()
    await asyncio.sleep(0.01)
    det._on_detection()  # previous start done: a new one is allowed
    await asyncio.sleep(0.01)
    assert calls == ["conv", "conv"]
