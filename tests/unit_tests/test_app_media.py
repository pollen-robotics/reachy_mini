"""Media for robot modules: the app link's /media endpoint and ctx.media.

A fake media source stands in for the robot's camera and audio (the real one,
``LocalMedia``, opens them as a Python app would). The link is real, and so,
when Deno is installed, are the robot runtime and a module using ``ctx.media``.
"""

import asyncio
import json
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Optional

import cv2
import numpy as np
import pytest
from test_js_apps import FakeBackend, _call, _deno_or_skip, _installed
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

from reachy_mini.apps.js_installed import InstalledJsApps
from reachy_mini.apps.js_manifest import RobotManifest, parse_manifest
from reachy_mini.apps.manager import AppManager
from reachy_mini.daemon.app_link import AppLinkServer, pack_media, unpack_media
from reachy_mini.daemon.app_media import (
    SPEAKER_MAX_QUEUED_S,
    Frame,
    LocalMedia,
    MediaUnavailable,
    encode_frame,
)
from reachy_mini.daemon.robot_app_lock import RobotAppLock
from reachy_mini.media.camera_base import CameraBase

FRAME = np.zeros((480, 640, 3), dtype=np.uint8)
FRAME[:, :, 2] = 200  # red, in BGR
# A stereo mic chunk: left 0.25, right 0.75 (mono: 0.5).
MIC_CHUNK = np.tile(np.array([0.25, 0.75], dtype=np.float32), 160)


def cv2_jpeg(bgr: Any, quality: int) -> bytes:
    ok, data = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert ok
    return bytes(data)


class FakeMedia:
    """The robot's media, recorded."""

    mic_rate = speaker_rate = 16000
    mic_channels = speaker_channels = 2

    def __init__(self, on_speech_offsets: Callable[[Any], None]) -> None:
        self.on_speech_offsets = on_speech_offsets
        self.played = bytearray()
        self.cleared = 0
        self.wobbling: Optional[bool] = None
        self.closed = threading.Event()
        self._mic: Optional[Callable[[bytes], None]] = None
        # Cleared to make the camera hang; set to let it answer.
        self.camera_ready = threading.Event()
        self.camera_ready.set()
        self.fail_play: Optional[Exception] = None

    def frame(self, width: Optional[int], fmt: str, quality: int) -> Frame:
        self.camera_ready.wait(5)
        return encode_frame(FRAME, width, fmt, quality, cv2_jpeg)

    def start_mic(self, on_chunk: Callable[[bytes], None]) -> None:
        self._mic = on_chunk

        def feed() -> None:
            while self._mic is not None and not self.closed.is_set():
                self._mic(MIC_CHUNK.tobytes())
                self.closed.wait(0.01)

        threading.Thread(target=feed, daemon=True).start()

    def stop_mic(self) -> None:
        self._mic = None

    def play(self, pcm: bytes) -> None:
        if self.fail_play is not None:
            raise self.fail_play
        self.played += pcm

    def clear_speaker(self) -> None:
        self.cleared += 1

    def set_wobbling(self, enabled: bool) -> None:
        self.wobbling = enabled
        self.on_speech_offsets((0.0, 0.0, 0.01, 0.0, 0.0, 0.0))

    def close(self) -> None:
        self._mic = None
        self.closed.set()


class Media:
    """Factory that keeps what it built."""

    def __init__(self) -> None:
        self.sources: list[FakeMedia] = []

    def __call__(self, on_speech_offsets: Callable[[Any], None]) -> FakeMedia:
        self.sources.append(FakeMedia(on_speech_offsets))
        return self.sources[-1]


# ----------------------------------------------------------------- pieces


def test_frames_scale_down_and_encode() -> None:
    jpeg = encode_frame(FRAME, 320, "jpeg", 80, cv2_jpeg)
    assert (jpeg.width, jpeg.height, jpeg.format) == (320, 240, "jpeg")
    decoded = cv2.imdecode(np.frombuffer(jpeg.data, np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape == (240, 320, 3)

    rgb = encode_frame(FRAME, None, "rgb", 80, cv2_jpeg)
    assert (rgb.width, rgb.height) == (640, 480)
    assert len(rgb.data) == 640 * 480 * 3
    assert rgb.data[:3] == bytes([200, 0, 0])  # RGB order
    # Never scaled up.
    assert encode_frame(FRAME, 4000, "rgb", 80, cv2_jpeg).width == 640
    with pytest.raises(ValueError):
        encode_frame(FRAME, None, "png", 80, cv2_jpeg)

    # Scaling keeps the picture: each quadrant's colour stays in its corner.
    quads = np.zeros((480, 640, 3), dtype=np.uint8)
    quads[240:, :, 0] = 255  # bottom half blue
    quads[:, 320:, 1] = 255  # right half green
    small = encode_frame(quads, 101, "rgb", 80, cv2_jpeg)
    assert (small.width, small.height) == (101, 76)
    px = np.frombuffer(small.data, np.uint8).reshape(76, 101, 3)
    assert px[0, 0].tolist() == [0, 0, 0]
    assert px[0, -1].tolist() == [0, 255, 0]
    assert px[-1, 0].tolist() == [0, 0, 255]
    assert px[-1, -1].tolist() == [0, 255, 255]


def test_the_camera_encodes_jpeg_without_opencv() -> None:
    class Camera(CameraBase):
        def _apply_resolution(self, resolution: Any) -> None:
            pass

        def open(self) -> None:
            pass

        def read(self) -> None:
            return None

        def close(self) -> None:
            self._release_jpeg_encoder()

    camera = Camera()
    try:
        frame = encode_frame(FRAME, 320, "jpeg", 50, camera.encode_jpeg)
    finally:
        camera.close()
    decoded = cv2.imdecode(np.frombuffer(frame.data, np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape == (240, 320, 3)
    # Still red (BGR), give or take what JPEG does to saturated colour.
    assert decoded[120, 160].tolist() == pytest.approx([0, 0, 200], abs=25)


def test_media_messages_round_trip() -> None:
    header, payload = unpack_media(pack_media({"type": "mic", "n": 1}, b"\x01\x02"))
    assert header == {"type": "mic", "n": 1} and payload == b"\x01\x02"
    for bad in (b"", b"\x09\x00\x00\x00{}", b"\x02\x00\x00\x00[]"):
        with pytest.raises(ValueError):
            unpack_media(bad)


def test_manifest_declares_media() -> None:
    doc = {
        "manifest_version": 1,
        "robot": {"media": ["camera", "microphone", "camera", "lidar"]},
    }
    m = parse_manifest(doc)
    # Duplicates folded; an unknown kind is not granted.
    assert m.media == ("camera", "microphone")
    assert parse_manifest(m.to_dict()) == m
    assert parse_manifest({"manifest_version": 1, "robot": {}}).media == ()


# ----------------------------------------------------------------- the link


async def _media_link(
    server: AppLinkServer, media: tuple[str, ...]
) -> tuple[Any, dict[str, Any]]:
    token = server.issue_token("demo", (), media)
    ws = await connect(f"{server.url}/media?token={token}")
    hello = json.loads(await asyncio.wait_for(ws.recv(), 2))
    return ws, hello


async def _reply(ws: Any) -> Any:
    msg = await asyncio.wait_for(ws.recv(), 2)
    return unpack_media(msg) if isinstance(msg, bytes) else json.loads(msg)


@pytest.mark.asyncio
async def test_media_link_serves_what_the_manifest_grants() -> None:
    backend = FakeBackend()
    media = Media()
    server = AppLinkServer(lambda: backend, media=media)
    await server.start()
    try:
        ws, hello = await _media_link(server, ("camera",))
        assert hello == {
            "type": "hello",
            "grants": ["camera"],
            "mic": {"rate": 16000, "channels": 2},
            "speaker": {"rate": 16000, "channels": 2},
        }
        await ws.send(json.dumps({"type": "frame", "id": 1, "width": 160}))
        header, data = await _reply(ws)
        assert header["id"] == 1 and (header["width"], header["height"]) == (160, 120)
        assert data[:2] == b"\xff\xd8"  # JPEG

        # Not declared: refused, the mic never opens.
        await ws.send(json.dumps({"type": "mic", "id": 2, "on": True}))
        reply = await _reply(ws)
        assert reply["id"] == 2 and '"microphone"' in reply["error"]
        assert media.sources[0]._mic is None

        # The speaker needs no grant.
        samples = np.full(64, 0.5, dtype=np.float32)
        await ws.send(pack_media({"type": "speaker"}, samples.tobytes()))
        await ws.send(json.dumps({"type": "speaker_clear", "id": 3}))
        assert (await _reply(ws)) == {"id": 3, "ok": True}
        assert bytes(media.sources[0].played) == samples.tobytes()
        assert media.sources[0].cleared == 1

        # Bad requests get an error, the link stays up.
        await ws.send(json.dumps({"type": "frame", "id": 4, "format": "png"}))
        assert "format" in (await _reply(ws))["error"]
        await ws.send(json.dumps({"type": "teleport", "id": 5}))
        assert "unknown" in (await _reply(ws))["error"]
        await ws.close()
        await asyncio.sleep(0.1)
        assert media.sources[0].closed.is_set()
    finally:
        await server.stop()


@pytest.mark.asyncio
async def test_media_link_streams_the_mic_and_wobbles_through_the_backend() -> None:
    backend = FakeBackend()
    media = Media()
    server = AppLinkServer(lambda: backend, media=media)
    await server.start()
    try:
        ws, _ = await _media_link(server, ("microphone",))
        await ws.send(json.dumps({"type": "mic", "id": 1, "on": True}))
        chunks = []
        while len(chunks) < 3:
            reply = await _reply(ws)
            if isinstance(reply, tuple):
                chunks.append(reply)
            else:
                assert reply == {"id": 1, "ok": True}
        assert all(h == {"type": "mic"} and p == MIC_CHUNK.tobytes() for h, p in chunks)

        await ws.send(json.dumps({"type": "wobble", "id": 3, "on": True}))
        while isinstance(reply := await _reply(ws), tuple):
            pass
        assert reply == {"id": 3, "ok": True}
        # Head offsets go to the backend, like an SDK client's.
        assert any(c == "set_speech_offsets" for c, _ in backend.commands)
        await ws.close()
    finally:
        await server.stop()


@pytest.mark.asyncio
async def test_a_slow_camera_never_holds_the_speaker_back() -> None:
    media = Media()
    server = AppLinkServer(lambda: FakeBackend(), media=media)
    await server.start()
    try:
        ws, _ = await _media_link(server, ("camera",))
        source = media.sources[0]
        source.camera_ready.clear()
        await ws.send(json.dumps({"type": "frame", "id": 1}))
        # Barge-in while the camera hangs: answered first.
        await ws.send(
            pack_media({"type": "speaker"}, np.zeros(4, np.float32).tobytes())
        )
        await ws.send(json.dumps({"type": "speaker_clear", "id": 2}))
        assert (await _reply(ws)) == {"id": 2, "ok": True}
        assert source.cleared == 1 and len(source.played) == 16
        source.camera_ready.set()
        header, _ = await _reply(ws)
        assert header["id"] == 1
        await ws.close()
    finally:
        await server.stop()


@pytest.mark.asyncio
async def test_a_failing_request_does_not_end_the_media_link() -> None:
    media = Media()
    server = AppLinkServer(lambda: FakeBackend(), media=media)
    await server.start()
    try:
        ws, _ = await _media_link(server, ())
        media.sources[0].fail_play = OSError("USB hiccup")
        await ws.send(
            pack_media({"type": "speaker"}, np.zeros(4, np.float32).tobytes())
        )
        assert "USB hiccup" in (await _reply(ws))["error"]
        await ws.send(json.dumps({"type": "speaker_clear", "id": 1}))
        assert (await _reply(ws)) == {"id": 1, "ok": True}
        await ws.close()
    finally:
        await server.stop()


@pytest.mark.asyncio
async def test_a_module_gets_one_media_link() -> None:
    media = Media()
    server = AppLinkServer(lambda: FakeBackend(), media=media)
    await server.start()
    try:
        token = server.issue_token("demo", (), ())
        async with connect(f"{server.url}/media?token={token}") as first:
            await first.recv()
            async with connect(f"{server.url}/media?token={token}") as second:
                with pytest.raises(ConnectionClosed):
                    await asyncio.wait_for(second.recv(), 2)
                assert second.close_reason == "media link already open"
            assert len(media.sources) == 1
    finally:
        await server.stop()


def test_the_speaker_queue_is_capped() -> None:
    class Audio:
        def __init__(self) -> None:
            self.pushed = 0

        def start_playing(self) -> None:
            pass

        def push_audio_sample(self, frames: Any) -> None:
            self.pushed += len(frames)

        def clear_player(self) -> None:
            pass

    media = LocalMedia(None, None, lambda _: None)
    audio = Audio()
    media._audio = audio  # type: ignore[assignment]
    ten_s = np.zeros(10 * 16000 * 2, np.float32).tobytes()
    for _ in range(int(SPEAKER_MAX_QUEUED_S / 10)):
        media.play(ten_s)
    # Faster than it plays: refused, not queued in the daemon.
    with pytest.raises(ValueError, match="queued on the speaker"):
        media.play(ten_s)
    assert audio.pushed == SPEAKER_MAX_QUEUED_S * 16000
    media.clear_speaker()
    media.play(ten_s)


@pytest.mark.asyncio
async def test_media_link_without_media_says_so() -> None:
    def unavailable(_: Any) -> Any:
        raise MediaUnavailable("the daemon runs without media")

    server = AppLinkServer(lambda: FakeBackend(), media=unavailable)
    await server.start()
    try:
        ws, hello = await _media_link(server, ("camera",))
        assert hello["error"] == "the daemon runs without media"
        await ws.send(json.dumps({"type": "frame", "id": 1}))
        assert (await _reply(ws))["error"] == "the daemon runs without media"
        await ws.close()
    finally:
        await server.stop()


@pytest.mark.asyncio
async def test_revoking_the_token_closes_the_media_link() -> None:
    media = Media()
    server = AppLinkServer(lambda: FakeBackend(), media=media)
    await server.start()
    try:
        token = server.issue_token("demo", (), ("camera",))
        async with connect(f"{server.url}/media?token={token}") as ws:
            await ws.recv()
            server.revoke_token(token)
            await asyncio.sleep(0.2)
        assert media.sources[0].closed.is_set()
    finally:
        await server.stop()


# ------------------------------------------------------- a module, for real

MEDIA_MODULE = """export default { methods: {
  frame: async (p, ctx) => {
    const f = await ctx.media.camera.frame({ width: 320, format: p.format });
    return { width: f.width, height: f.height, format: f.format, bytes: f.data.length,
             head: Array.from(f.data.slice(0, 3)) };
  },
  hear: async (p, ctx) => {
    const got = [];
    const stop = await ctx.media.mic.listen((s) => got.push(...s), { channels: 1 });
    while (got.length < 400) await ctx.sleep(10);
    await stop();
    return { n: got.length, first: got[0] };
  },
  say: async (p, ctx) => {
    await ctx.media.speaker.wobble(true);
    await ctx.media.speaker.play(new Float32Array(240).fill(0.5), { rate: 24000, channels: 1 });
    await ctx.media.speaker.clear();
    return true;
  },
  formats: (p, ctx) => ctx.media.formats(),
} };"""


async def _run_media_module(
    tmp_path: Path, media: Media, grants: tuple[str, ...]
) -> tuple[AppManager, AppLinkServer]:
    backend = FakeBackend()
    link = AppLinkServer(lambda: backend, media=media)
    daemon = SimpleNamespace(robot_app_lock=RobotAppLock(), backend=None, app_link=link)
    manager = AppManager(daemon=daemon)  # type: ignore[arg-type]
    manager.js_installed = InstalledJsApps(tmp_path)
    manifest = RobotManifest(media=grants)
    manager.js_installed.save(_installed("media", MEDIA_MODULE, manifest), MEDIA_MODULE)
    await manager.start_app("media")
    return manager, link


@pytest.mark.asyncio
async def test_real_runtime_a_module_sees_hears_and_speaks(tmp_path: Path) -> None:
    _deno_or_skip()
    media = Media()
    manager, link = await _run_media_module(tmp_path, media, ("camera", "microphone"))
    try:
        frame = (await _call(manager, "app.frame", {"format": "rgb"}))["result"]
        assert frame == {
            "width": 320,
            "height": 240,
            "format": "rgb",
            "bytes": 320 * 240 * 3,
            "head": [200, 0, 0],
        }
        jpeg = (await _call(manager, "app.frame", {"format": "jpeg"}))["result"]
        assert jpeg["head"][:2] == [0xFF, 0xD8]

        # Stereo 16 kHz on the robot, mono as the module asked.
        heard = (await _call(manager, "app.hear"))["result"]
        assert heard["n"] >= 400 and heard["first"] == pytest.approx(0.5)

        # 240 samples of 24 kHz mono -> about 160 frames of 16 kHz stereo.
        assert (await _call(manager, "app.say"))["result"] is True
        source = media.sources[-1]
        played = np.frombuffer(bytes(source.played), dtype=np.float32)
        assert abs(played.size / 2 - 160) <= 2 and played == pytest.approx(0.5)
        assert source.wobbling is True and source.cleared == 1

        formats = (await _call(manager, "app.formats"))["result"]
        assert formats["mic"] == {"rate": 16000, "channels": 2}
    finally:
        await manager.stop_current_app(timeout=5)
        await link.stop()
    assert all(s.closed.is_set() for s in media.sources)


@pytest.mark.asyncio
async def test_real_runtime_media_the_manifest_does_not_declare_is_refused(
    tmp_path: Path,
) -> None:
    _deno_or_skip()
    manager, link = await _run_media_module(tmp_path, Media(), ())
    try:
        reply = await _call(manager, "app.frame", {"format": "jpeg"})
        assert '"camera"' in reply["error"]["message"]
    finally:
        await manager.stop_current_app(timeout=5)
        await link.stop()
