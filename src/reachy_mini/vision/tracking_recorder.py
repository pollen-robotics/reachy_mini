"""Record face-tracking sessions to disk, for offline replay (opt-in).

Set ``REACHY_TRACKING_RECORD=<dir>`` in the daemon's environment: each tracker
start writes a session folder there, until the tracker stops.
``REACHY_TRACKING_RECORD_IMAGES`` stores the detector's pictures as ``raw``
(default, no encoding: about 1.7 MB/s at 320x180 and 10 Hz), ``jpeg`` or
``none``.

A session folder holds:

- ``meta.json``: start time (wall clock and ``time.monotonic()``), image format;
- ``events.jsonl``: one JSON object per line, with ``kind`` and ``t``
  (``time.monotonic()`` seconds when recorded) plus the kind's own fields;
- the pictures: ``frames.bgr`` (raw; picture ``i`` starts at byte
  ``i * height * width * 3``) or ``frames/{i:06d}.jpg``. A ``frame`` event
  names its picture with ``image``.

``record`` never blocks the caller: records go on a bounded queue and a writer
thread does the encoding and the disk work. When it falls behind, records are
dropped and counted in the final ``closed`` event.
"""

import json
import logging
import os
import queue
import socket
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)

RECORD_ENV = "REACHY_TRACKING_RECORD"
IMAGES_ENV = "REACHY_TRACKING_RECORD_IMAGES"
_IMAGE_FORMATS = ("raw", "jpeg", "none")
_JPEG_QUALITY = 85


class _JpegEncoder:
    """Encode BGR pictures to JPEG with GStreamer (the robot has no OpenCV)."""

    def __init__(self, width: int, height: int) -> None:
        import gi

        gi.require_version("Gst", "1.0")
        gi.require_version("GstApp", "1.0")
        from gi.repository import Gst, GstApp  # noqa: F401

        Gst.init([])
        self._gst = Gst
        self.shape = (height, width, 3)
        self._pipeline = Gst.parse_launch(
            "appsrc name=src format=time "
            f"caps=video/x-raw,format=BGR,width={width},height={height},framerate=0/1"
            f" ! videoconvert ! jpegenc quality={_JPEG_QUALITY}"
            " ! appsink name=sink sync=false"
        )
        self._src = self._pipeline.get_by_name("src")
        self._sink = self._pipeline.get_by_name("sink")
        self._pipeline.set_state(Gst.State.PLAYING)

    def encode(self, image: NDArray[np.uint8]) -> bytes:
        """Return the JPEG bytes of one picture."""
        self._src.emit(
            "push-buffer",
            self._gst.Buffer.new_wrapped(np.ascontiguousarray(image).tobytes()),
        )
        sample = self._sink.try_pull_sample(self._gst.SECOND)
        if sample is None:
            raise RuntimeError("JPEG encoder timed out")
        buf = sample.get_buffer()
        return bytes(buf.extract_dup(0, buf.get_size()))

    def close(self) -> None:
        """Release the pipeline."""
        self._pipeline.set_state(self._gst.State.NULL)


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"not JSON serializable: {type(value).__name__}")


class TrackingRecorder:
    """Write one tracking session from a background thread."""

    def __init__(
        self, root: str | Path, images: str = "raw", queue_size: int = 64
    ) -> None:
        """Create the session folder under ``root`` and start the writer thread."""
        if images not in _IMAGE_FORMATS:
            raise ValueError(f"images must be one of {_IMAGE_FORMATS}, not {images!r}")
        self.path = Path(root) / time.strftime("%Y%m%d_%H%M%S")
        self.path.mkdir(parents=True, exist_ok=True)
        self._images = images
        (self.path / "meta.json").write_text(
            json.dumps(
                {
                    "wall_time": time.time(),
                    "monotonic": time.monotonic(),
                    "host": socket.gethostname(),
                    "images": images,
                },
                indent=2,
            )
        )
        self._queue: queue.Queue[
            tuple[str, float, dict[str, Any], NDArray[np.uint8] | None] | None
        ] = queue.Queue(maxsize=queue_size)
        self.dropped = 0
        self._thread = threading.Thread(
            target=self._write, daemon=True, name="tracking-recorder"
        )
        self._thread.start()
        logger.info("Recording face tracking to %s (images: %s).", self.path, images)

    @classmethod
    def from_env(cls) -> "TrackingRecorder | None":
        """Return a recorder when ``REACHY_TRACKING_RECORD`` is set, else None."""
        root = os.environ.get(RECORD_ENV)
        if not root:
            return None
        try:
            return cls(root, os.environ.get(IMAGES_ENV, "raw"))
        except (OSError, ValueError):
            logger.exception("Face tracking recording disabled.")
            return None

    def record(
        self, kind: str, image: NDArray[np.uint8] | None = None, **data: Any
    ) -> None:
        """Queue one event; ``image`` must not be modified afterwards."""
        try:
            self._queue.put_nowait((kind, time.monotonic(), data, image))
        except queue.Full:
            self.dropped += 1

    def close(self) -> None:
        """Flush the queue and stop the writer thread."""
        try:
            self._queue.put(None, timeout=1.0)
        except queue.Full:
            logger.warning("Face tracking recorder is stuck; closing without flushing.")
            return
        self._thread.join(timeout=5.0)

    def _write(self) -> None:
        frames_dir = self.path / "frames"
        if self._images == "jpeg":
            frames_dir.mkdir(exist_ok=True)
        raw = open(self.path / "frames.bgr", "ab") if self._images == "raw" else None
        jpeg: _JpegEncoder | None = None
        count = 0
        try:
            with open(self.path / "events.jsonl", "a", buffering=1) as events:
                while (item := self._queue.get()) is not None:
                    kind, t, data, image = item
                    if image is not None and self._images != "none":
                        data["image"] = count
                        data["image_shape"] = image.shape
                        if raw is not None:
                            raw.write(np.ascontiguousarray(image).tobytes())
                        else:
                            if jpeg is None or jpeg.shape != image.shape:
                                if jpeg is not None:
                                    jpeg.close()
                                jpeg = _JpegEncoder(image.shape[1], image.shape[0])
                            (frames_dir / f"{count:06d}.jpg").write_bytes(
                                jpeg.encode(image)
                            )
                        count += 1
                    events.write(
                        json.dumps({"kind": kind, "t": t, **data}, default=_jsonable)
                        + "\n"
                    )
                events.write(
                    json.dumps(
                        {
                            "kind": "closed",
                            "t": time.monotonic(),
                            "dropped": self.dropped,
                        }
                    )
                    + "\n"
                )
        except Exception:
            logger.exception("Face tracking recorder failed; recording stopped.")
        finally:
            if raw is not None:
                raw.close()
            if jpeg is not None:
                jpeg.close()
