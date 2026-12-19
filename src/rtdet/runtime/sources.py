"""Frame sources: video files, image folders and cameras.

Decoding runs on a background thread so it overlaps with inference. The two
sources differ in what they do when the consumer is slower than the producer:

* files and folders are processed completely: the reader blocks on a small queue,
  so no frame is skipped (unless ``realtime=True``, which drops frames to follow
  the file's own frame rate, i.e. behaves like a live feed);
* live sources (cameras, and files with ``realtime=True``) keep only the newest
  frame. Queuing live frames would make latency grow without bound whenever
  inference is slower than the sensor.
"""

from __future__ import annotations

import queue
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class Frame:
    index: int  # position in the source (gaps mean frames were dropped)
    image: np.ndarray  # BGR uint8
    captured: float  # time.perf_counter() when the frame was read


class FrameSource:
    def __init__(self, source: str | int, realtime: bool | None = None, prefetch: int = 4) -> None:
        self.source = source
        self.is_camera = isinstance(source, int) or (isinstance(source, str) and source.isdigit())
        self.realtime = self.is_camera if realtime is None else realtime
        path = Path(str(source))
        self._images = (
            sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
            if not self.is_camera and path.is_dir()
            else None
        )
        self._cap = None
        if self._images is None:
            self._cap = cv2.VideoCapture(int(source) if self.is_camera else str(source))
            if not self._cap.isOpened():
                raise FileNotFoundError(f"cannot open video source {source!r}")
        fps = self._cap.get(cv2.CAP_PROP_FPS) if self._cap is not None else 0.0
        self.fps = fps if fps and fps > 1 else 30.0
        self._queue: queue.Queue[Frame | None] = queue.Queue(maxsize=1 if self.realtime else prefetch)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="frame-reader", daemon=True)
        self.dropped = 0

    # -- producer --------------------------------------------------------------------------------

    def _read(self, index: int) -> np.ndarray | None:
        if self._images is not None:
            return cv2.imread(str(self._images[index])) if index < len(self._images) else None
        ok, image = self._cap.read()
        return image if ok else None

    def _put_latest(self, frame: Frame) -> None:
        try:
            self._queue.put_nowait(frame)
        except queue.Full:
            try:
                self._queue.get_nowait()
                self.dropped += 1
            except queue.Empty:
                pass
            self._queue.put_nowait(frame)

    def _run(self) -> None:
        index, t0 = 0, time.perf_counter()
        try:
            while not self._stop.is_set():
                if self.realtime and not self.is_camera:
                    # Play the file like a live feed: frame i exists from t0 + i / fps on.
                    # Wait if we are early; skip ahead to the current frame if we are late.
                    early = index / self.fps - (time.perf_counter() - t0)
                    if early > 0 and self._stop.wait(early):
                        break
                    due = int((time.perf_counter() - t0) * self.fps)
                    while index < due and self._skip():
                        index += 1
                        self.dropped += 1
                image = self._read(index)
                if image is None:
                    break
                frame = Frame(index, image, time.perf_counter())
                index += 1
                if self.realtime:
                    self._put_latest(frame)
                else:
                    while not self._stop.is_set():
                        try:
                            self._queue.put(frame, timeout=0.1)
                            break
                        except queue.Full:
                            continue
        finally:
            # End-of-stream marker. If the consumer has already gone away, do not block on it.
            while True:
                try:
                    self._queue.put(None, timeout=0.1)
                    break
                except queue.Full:
                    if self._stop.is_set():
                        break

    def _skip(self) -> bool:
        if self._images is not None:
            return True
        return bool(self._cap.grab())

    # -- consumer --------------------------------------------------------------------------------

    def __iter__(self) -> Iterator[Frame]:
        self._thread.start()
        try:
            while (frame := self._queue.get()) is not None:
                yield frame
        finally:
            self.close()

    def close(self) -> None:
        self._stop.set()
        # Unblock the producer if it is waiting on a full queue.
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        if self._thread.is_alive():
            self._thread.join(timeout=2)
        if self._cap is not None:
            self._cap.release()
