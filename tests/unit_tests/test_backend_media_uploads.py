"""Cover the inline-move / audio upload, play, and cancel handlers.

Exercises ``daemon/backend/abstract.py``'s fire-and-forget upload state
machine (start/chunk/finish for moves and audio), the stale-slot
eviction, and the play/cancel paths — all with no hardware or network.
"""

import base64
import gzip
import json
import os
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from reachy_mini.daemon.backend.abstract import _PlaybackCancelToken
from reachy_mini.io.protocol import (
    CancelAudioCmd,
    CancelMoveCmd,
    PlayUploadedAudioCmd,
    PlayUploadedMoveCmd,
    UploadAudioChunkCmd,
    UploadAudioFinishCmd,
    UploadAudioStartCmd,
    UploadMoveChunkCmd,
    UploadMoveFinishCmd,
    UploadMoveStartCmd,
)
from reachy_mini.motion.recorded_move import RecordedMove


def _minimal_move_dict() -> dict:
    """Smallest RecordedMove-parsable dict: 2 frames, identity head poses."""
    return {
        "description": "unit-test move",
        "time": [0.0, 0.1],
        "set_target_data": [
            {"head": np.eye(4).tolist(), "antennas": [0.0, 0.0], "body_yaw": 0.0},
            {"head": np.eye(4).tolist(), "antennas": [0.0, 0.0], "body_yaw": 0.0},
        ],
    }


def _split(payload: str, n: int) -> list[str]:
    """Split a string into n roughly-equal contiguous chunks (>=1 each)."""
    size = max(1, len(payload) // n + 1)
    parts = [payload[i : i + size] for i in range(0, len(payload), size)]
    return parts or [""]


def _feed_move(commands, upload_id, chunks, encoding) -> None:
    """Drive start + in-order chunks for a move upload slot."""
    commands._handle_upload_start(
        UploadMoveStartCmd(
            upload_id=upload_id, total_chunks=len(chunks), encoding=encoding
        )
    )
    for i, part in enumerate(chunks):
        commands._handle_upload_chunk(
            UploadMoveChunkCmd(upload_id=upload_id, chunk_index=i, chunk=part)
        )


# --------------------------------------------------------------------------
# Move upload — happy paths
# --------------------------------------------------------------------------


def test_move_upload_json_happy(sim_backend, sim_commands):
    """JSON-encoded move assembled from >=2 chunks parses into a RecordedMove."""
    payload = json.dumps(_minimal_move_dict())
    chunks = _split(payload, 2)
    assert len(chunks) >= 2
    _feed_move(sim_commands, "m-json", chunks, "json")
    sim_commands._handle_upload_finish(UploadMoveFinishCmd(upload_id="m-json"))
    move = sim_commands._uploaded_moves["m-json"]
    assert isinstance(move, RecordedMove)
    # slot state is cleaned up on finish
    assert "m-json" not in sim_commands._upload_chunks


def test_move_upload_gzip_base64_happy(sim_backend, sim_commands):
    """gzip+base64 move round-trips through decode + decompress."""
    raw = gzip.compress(json.dumps(_minimal_move_dict()).encode())
    payload = base64.b64encode(raw).decode()
    chunks = _split(payload, 2)
    assert len(chunks) >= 2
    _feed_move(sim_commands, "m-gz", chunks, "gzip+base64")
    sim_commands._handle_upload_finish(UploadMoveFinishCmd(upload_id="m-gz"))
    assert isinstance(sim_commands._uploaded_moves["m-gz"], RecordedMove)


# --------------------------------------------------------------------------
# Move upload — error branches
# --------------------------------------------------------------------------


def test_recorded_move_accepts_flat_heads():
    """Flat row-major 16-float heads (what state/set_target carry) evaluate like nested 4x4."""
    nested = _minimal_move_dict()
    flat = _minimal_move_dict()
    yaw = np.array(
        [
            [0.0, -1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    for move in (nested, flat):
        move["set_target_data"][1]["head"] = yaw.tolist()
    for frame in flat["set_target_data"]:
        frame["head"] = np.array(frame["head"]).flatten().tolist()
    head_nested, _, _ = RecordedMove(nested).evaluate(0.05)
    head_flat, _, _ = RecordedMove(flat).evaluate(0.05)
    assert head_flat.shape == (4, 4)
    np.testing.assert_allclose(head_flat, head_nested)


def test_move_chunk_no_slot_dropped(sim_backend, sim_commands):
    """Chunk for an unopened slot is dropped without crashing."""
    sim_commands._handle_upload_chunk(
        UploadMoveChunkCmd(upload_id="ghost", chunk_index=0, chunk="x")
    )
    assert "ghost" not in sim_commands._upload_chunks


def test_move_chunk_out_of_order_drops_slot(sim_backend, sim_commands):
    """A misordered chunk discards the whole slot."""
    sim_commands._handle_upload_start(
        UploadMoveStartCmd(upload_id="ooo", total_chunks=2)
    )
    sim_commands._handle_upload_chunk(
        UploadMoveChunkCmd(upload_id="ooo", chunk_index=1, chunk="x")
    )
    assert "ooo" not in sim_commands._upload_chunks
    assert "ooo" not in sim_commands._upload_meta


def test_move_chunk_index_exceeds_total_drops_slot(sim_backend, sim_commands):
    """A chunk_index past the declared total discards the slot."""
    sim_commands._handle_upload_start(
        UploadMoveStartCmd(upload_id="ovf", total_chunks=1)
    )
    sim_commands._handle_upload_chunk(
        UploadMoveChunkCmd(upload_id="ovf", chunk_index=0, chunk="a")
    )
    # index 1 == expected len, but >= total_chunks (1) -> dropped
    sim_commands._handle_upload_chunk(
        UploadMoveChunkCmd(upload_id="ovf", chunk_index=1, chunk="b")
    )
    assert "ovf" not in sim_commands._upload_chunks


def test_move_finish_count_mismatch_stores_nothing(sim_backend, sim_commands):
    """Finishing with fewer chunks than declared stores no move."""
    sim_commands._handle_upload_start(
        UploadMoveStartCmd(upload_id="mm", total_chunks=2)
    )
    sim_commands._handle_upload_chunk(
        UploadMoveChunkCmd(upload_id="mm", chunk_index=0, chunk="{}")
    )
    sim_commands._handle_upload_finish(UploadMoveFinishCmd(upload_id="mm"))
    assert "mm" not in sim_commands._uploaded_moves


def test_move_finish_unknown_slot(sim_backend, sim_commands):
    """Finishing an id that was never started is a no-op."""
    sim_commands._handle_upload_finish(UploadMoveFinishCmd(upload_id="nope"))
    assert "nope" not in sim_commands._uploaded_moves


def test_move_finish_unknown_encoding_stores_nothing(sim_backend, sim_commands):
    """An unrecognized encoding on finish drops the slot."""
    _feed_move(sim_commands, "enc", ["{}"], "json")
    sim_commands._upload_meta["enc"]["encoding"] = "bogus"
    sim_commands._handle_upload_finish(UploadMoveFinishCmd(upload_id="enc"))
    assert "enc" not in sim_commands._uploaded_moves


def test_move_start_too_many_active_slots_refused(sim_backend, sim_commands):
    """A second slot is refused when the active-slot cap is reached."""
    sim_commands._upload_max_active_slots = 1
    sim_commands._handle_upload_start(
        UploadMoveStartCmd(upload_id="s1", total_chunks=1)
    )
    sim_commands._handle_upload_start(
        UploadMoveStartCmd(upload_id="s2", total_chunks=1)
    )
    assert "s1" in sim_commands._upload_chunks
    assert "s2" not in sim_commands._upload_chunks


def test_move_evict_stale_uploads(sim_backend, sim_commands):
    """Slots older than the TTL are evicted."""
    sim_commands._handle_upload_start(
        UploadMoveStartCmd(upload_id="old", total_chunks=1)
    )
    sim_commands._upload_ts["old"] = 0.0  # epoch -> ancient
    sim_commands._upload_ttl_s = 1.0
    sim_commands._evict_stale_uploads()
    assert "old" not in sim_commands._upload_chunks
    assert "old" not in sim_commands._upload_meta
    assert "old" not in sim_commands._upload_ts


# --------------------------------------------------------------------------
# Audio upload
# --------------------------------------------------------------------------


def test_audio_upload_happy(sim_backend, sim_commands, tmp_path):
    """Base64 audio assembled from chunks is written under the temp dir."""
    sim_commands._audio_temp_dir = str(tmp_path)
    raw = b"RIFF----WAVEfake-pcm-bytes"
    payload = base64.b64encode(raw).decode()
    chunks = _split(payload, 2)
    sim_commands._handle_audio_start(
        UploadAudioStartCmd(upload_id="a1", total_chunks=len(chunks))
    )
    for i, part in enumerate(chunks):
        sim_commands._handle_audio_chunk(
            UploadAudioChunkCmd(upload_id="a1", chunk_index=i, chunk=part)
        )
    sim_commands._handle_audio_finish(UploadAudioFinishCmd(upload_id="a1"))
    path = sim_commands._uploaded_audios["a1"]
    assert os.path.dirname(path) == str(tmp_path)
    assert path.endswith(".wav")
    with open(path, "rb") as f:
        assert f.read() == raw


def test_audio_upload_rejects_unsafe_upload_id(sim_backend, sim_commands, tmp_path):
    """Traversal / absolute / oversized upload_ids can't open a slot.

    upload_id reaches os.path.join(self._audio_temp_dir, ...) at finish
    time; without this guard a ``..``-segment or absolute id escapes the
    audio temp dir (GHSA-q5c4-34xp-mvw9). Finish on a never-opened slot
    must be a no-op, and nothing may land in the temp dir either.
    """
    sim_commands._audio_temp_dir = str(tmp_path)
    payload = base64.b64encode(b"RIFF").decode()
    for bad_id in ("../escape", "/etc/cron.d/evil", "a/b", "a\\b", "..", "x" * 65):
        sim_commands._handle_audio_start(
            UploadAudioStartCmd(upload_id=bad_id, total_chunks=1)
        )
        assert bad_id not in sim_commands._audio_chunks, bad_id
    # One full cycle on a refused id stays a no-op end to end.
    sim_commands._handle_audio_chunk(
        UploadAudioChunkCmd(upload_id="..", chunk_index=0, chunk=payload)
    )
    sim_commands._handle_audio_finish(UploadAudioFinishCmd(upload_id=".."))
    assert os.listdir(tmp_path) == []


def test_audio_upload_accepts_sdk_style_ids(sim_backend, sim_commands):
    """Ids the JS SDK generates (base36, dashes, underscores) still open slots."""
    good_id = "uk3f9z1a_mZx9-Lw7p"
    sim_commands._handle_audio_start(
        UploadAudioStartCmd(upload_id=good_id, total_chunks=1)
    )
    assert good_id in sim_commands._audio_chunks


def test_audio_chunk_no_slot_dropped(sim_backend, sim_commands):
    """Audio chunk for an unopened slot is dropped."""
    sim_commands._handle_audio_chunk(
        UploadAudioChunkCmd(upload_id="ghost", chunk_index=0, chunk="x")
    )
    assert "ghost" not in sim_commands._audio_chunks


def test_audio_chunk_out_of_order_drops_slot(sim_backend, sim_commands):
    """A misordered audio chunk discards the slot."""
    sim_commands._handle_audio_start(
        UploadAudioStartCmd(upload_id="ooo", total_chunks=2)
    )
    sim_commands._handle_audio_chunk(
        UploadAudioChunkCmd(upload_id="ooo", chunk_index=1, chunk="x")
    )
    assert "ooo" not in sim_commands._audio_chunks


def test_audio_chunk_index_exceeds_total_drops_slot(sim_backend, sim_commands):
    """An audio chunk_index past the declared total discards the slot."""
    sim_commands._handle_audio_start(
        UploadAudioStartCmd(upload_id="ovf", total_chunks=1)
    )
    sim_commands._handle_audio_chunk(
        UploadAudioChunkCmd(upload_id="ovf", chunk_index=0, chunk="a")
    )
    sim_commands._handle_audio_chunk(
        UploadAudioChunkCmd(upload_id="ovf", chunk_index=1, chunk="b")
    )
    assert "ovf" not in sim_commands._audio_chunks


def test_audio_chunk_over_size_cap_drops_slot(sim_backend, sim_commands):
    """A slot whose assembled payload passes the wire-byte cap is dropped.

    The cap mirrors the HTTP sound-upload route's 25 MiB budget so the
    WS channel can't write more per upload than the REST one does
    (GHSA-q5c4-34xp-mvw9 disk-exhaustion primitive).
    """
    sim_commands._MAX_AUDIO_UPLOAD_WIRE_BYTES = 8  # tiny cap for the test
    sim_commands._handle_audio_start(
        UploadAudioStartCmd(upload_id="big", total_chunks=3)
    )
    sim_commands._handle_audio_chunk(
        UploadAudioChunkCmd(upload_id="big", chunk_index=0, chunk="x" * 5)
    )
    assert "big" in sim_commands._audio_chunks
    sim_commands._handle_audio_chunk(
        UploadAudioChunkCmd(upload_id="big", chunk_index=1, chunk="x" * 5)
    )
    assert "big" not in sim_commands._audio_chunks


def test_audio_finish_count_mismatch_writes_nothing(
    sim_backend, sim_commands, tmp_path
):
    """Audio finish with the wrong chunk count writes no file."""
    sim_commands._audio_temp_dir = str(tmp_path)
    sim_commands._handle_audio_start(
        UploadAudioStartCmd(upload_id="mm", total_chunks=2)
    )
    sim_commands._handle_audio_chunk(
        UploadAudioChunkCmd(upload_id="mm", chunk_index=0, chunk="AA==")
    )
    sim_commands._handle_audio_finish(UploadAudioFinishCmd(upload_id="mm"))
    assert "mm" not in sim_commands._uploaded_audios


def test_audio_evict_stale_slots_and_orphan_file(sim_backend, sim_commands, tmp_path):
    """In-progress slots and orphaned finished files past TTL are evicted."""
    sim_commands._audio_temp_dir = str(tmp_path)
    sim_commands._upload_ttl_s = 1.0
    # in-progress stale slot
    sim_commands._handle_audio_start(
        UploadAudioStartCmd(upload_id="old", total_chunks=1)
    )
    sim_commands._audio_ts["old"] = 0.0
    # orphaned finished audio file, aged past TTL
    orphan = tmp_path / "orphan.wav"
    orphan.write_bytes(b"data")
    os.utime(orphan, (0, 0))  # mtime at epoch
    sim_commands._uploaded_audios["orph"] = str(orphan)

    sim_commands._evict_stale_audios()

    assert "old" not in sim_commands._audio_chunks
    assert "orph" not in sim_commands._uploaded_audios
    assert not orphan.exists()


# --------------------------------------------------------------------------
# play / cancel audio
# --------------------------------------------------------------------------


def test_play_uploaded_audio_no_such_audio(sim_backend, sim_commands, monkeypatch):
    """Playing an unknown audio id broadcasts an error."""
    sent: list[dict] = []
    monkeypatch.setattr(
        sim_commands, "broadcast_to_all_clients", lambda p: sent.append(json.loads(p))
    )
    monkeypatch.setattr(sim_backend, "play_sound", MagicMock())
    sim_commands._handle_play_uploaded_audio(PlayUploadedAudioCmd(upload_id="none"))
    assert sent[-1]["error"] == "no such uploaded audio"
    assert sim_commands._active_audio_upload_id is None


def test_play_uploaded_audio_happy(sim_backend, sim_commands, monkeypatch):
    """A known audio id broadcasts started, plays, and claims the active slot."""
    sent: list[dict] = []
    play = MagicMock()
    monkeypatch.setattr(
        sim_commands, "broadcast_to_all_clients", lambda p: sent.append(json.loads(p))
    )
    monkeypatch.setattr(sim_backend, "play_sound", play)
    sim_commands._uploaded_audios["a"] = "/tmp/a.wav"
    sim_commands._handle_play_uploaded_audio(PlayUploadedAudioCmd(upload_id="a"))
    assert sent[-1]["started"] is True
    play.assert_called_once_with("/tmp/a.wav")
    assert sim_commands._active_audio_upload_id == "a"


def test_play_uploaded_audio_play_sound_raises(sim_backend, sim_commands, monkeypatch):
    """A play_sound failure broadcasts an error and clears the active slot."""
    sent: list[dict] = []
    monkeypatch.setattr(
        sim_commands, "broadcast_to_all_clients", lambda p: sent.append(json.loads(p))
    )
    monkeypatch.setattr(
        sim_backend, "play_sound", MagicMock(side_effect=RuntimeError("boom"))
    )
    sim_commands._uploaded_audios["a"] = "/tmp/a.wav"
    sim_commands._handle_play_uploaded_audio(PlayUploadedAudioCmd(upload_id="a"))
    assert sent[-1]["error"] == "boom"
    assert sim_commands._active_audio_upload_id is None


def test_cancel_audio_matching(sim_backend, sim_commands, monkeypatch):
    """cancel_audio for the active id stops sound and clears the slot."""
    stop = MagicMock()
    monkeypatch.setattr(sim_backend, "stop_sound", stop)
    sim_commands._active_audio_upload_id = "a"
    sim_commands._handle_cancel_audio(CancelAudioCmd(upload_id="a"))
    stop.assert_called_once()
    assert sim_commands._active_audio_upload_id is None


def test_cancel_audio_non_matching_noop(sim_backend, sim_commands, monkeypatch):
    """cancel_audio for a different id is a no-op."""
    stop = MagicMock()
    monkeypatch.setattr(sim_backend, "stop_sound", stop)
    sim_commands._active_audio_upload_id = "a"
    sim_commands._handle_cancel_audio(CancelAudioCmd(upload_id="other"))
    stop.assert_not_called()
    assert sim_commands._active_audio_upload_id == "a"


# --------------------------------------------------------------------------
# cancel move
# --------------------------------------------------------------------------


def test_cancel_move_matching(sim_backend, sim_commands):
    """cancel_move flips the active token when its upload_id matches."""
    token = _PlaybackCancelToken("m1")
    sim_backend._active_move_token = token
    sim_commands._handle_cancel_move(CancelMoveCmd(upload_id="m1"))
    assert token.cancelled is True


def test_cancel_move_non_matching_noop(sim_backend, sim_commands):
    """cancel_move leaves a non-matching token untouched."""
    token = _PlaybackCancelToken("m1")
    sim_backend._active_move_token = token
    sim_commands._handle_cancel_move(CancelMoveCmd(upload_id="other"))
    assert token.cancelled is False


# --------------------------------------------------------------------------
# async play uploaded move
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_async_play_uploaded_move_no_such_move(
    sim_backend, sim_commands, monkeypatch
):
    """Playing an unknown move id broadcasts an error."""
    sent: list[dict] = []
    monkeypatch.setattr(
        sim_commands, "broadcast_to_all_clients", lambda p: sent.append(json.loads(p))
    )
    await sim_commands._async_play_uploaded_move(PlayUploadedMoveCmd(upload_id="none"))
    assert sent[-1]["error"].startswith("no such uploaded move")


@pytest.mark.asyncio
async def test_async_play_uploaded_move_happy(sim_backend, sim_commands, monkeypatch):
    """A known move broadcasts started then finished; token installed then cleared."""
    sent: list[dict] = []
    monkeypatch.setattr(
        sim_commands, "broadcast_to_all_clients", lambda p: sent.append(json.loads(p))
    )
    play = AsyncMock()
    monkeypatch.setattr(sim_backend, "play_move", play)
    sim_commands._uploaded_moves["m1"] = RecordedMove(_minimal_move_dict())

    await sim_commands._async_play_uploaded_move(PlayUploadedMoveCmd(upload_id="m1"))

    play.assert_awaited_once()
    assert sent[0]["started"] is True
    assert sent[-1]["finished"] is True
    assert sim_backend._active_move_token is None
