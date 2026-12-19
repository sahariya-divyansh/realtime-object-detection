"""The real-time loop: read -> letterbox -> infer -> map back -> track -> draw -> write.

Every stage is timed separately and reported as mean / p50 / p95, because a single
"FPS" number hides where the time goes (on a small CPU model, the resize and the
video encoder are a visible share of the frame budget, not just the network).
For live sources (a camera, or a file with ``--realtime``) end-to-end latency, from
capture to rendered frame, is reported as well; that is what a user perceives, and
frame dropping in the reader keeps it bounded. For offline files it is left out:
there the reader runs ahead on purpose, and the number would mostly measure queueing.
"""

from __future__ import annotations

import logging
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from ..tracking.byte_tracker import ByteTracker, TrackerConfig
from .backends import Backend, load_backend
from .detector import Detections, Detector
from .render import draw_boxes, draw_hud
from .sources import FrameSource

log = logging.getLogger(__name__)


class StageTimer:
    def __init__(self) -> None:
        self.samples: dict[str, list[float]] = defaultdict(list)

    def add(self, stage: str, seconds: float) -> None:
        self.samples[stage].append(1000.0 * seconds)

    def last(self, stage: str) -> float:
        return self.samples[stage][-1] if self.samples[stage] else 0.0

    def summary(self) -> dict[str, dict[str, float]]:
        return {
            stage: {"mean": float(np.mean(v)), "p50": float(np.percentile(v, 50)), "p95": float(np.percentile(v, 95))}
            for stage, v in self.samples.items()
            if v
        }


class Pipeline:
    """Detection + optional tracking on single frames. No I/O, so it is easy to test."""

    def __init__(self, backend: Backend, score_threshold: float = 0.35, track: bool = True) -> None:
        self.detector = Detector(backend, score_threshold)
        self.class_names = backend.class_names or tuple(str(i) for i in range(1000))
        self.score_threshold = score_threshold
        self.tracker = None
        if track:
            # BYTE needs the low-score boxes too; the high threshold is the user's score threshold.
            self.tracker = ByteTracker(
                TrackerConfig(
                    high_threshold=score_threshold,
                    low_threshold=0.1,
                    new_track_threshold=min(score_threshold + 0.1, 0.95),
                )
            )
        self.timer = StageTimer()
        self.track_ids: set[int] = set()

    def process(self, image: np.ndarray) -> tuple[np.ndarray, list[dict]]:
        """Returns the annotated frame and a list of objects (box, class, score, track id)."""
        t = time.perf_counter()
        net_input, m = self.detector.preprocess(image)
        self.timer.add("preprocess", time.perf_counter() - t)

        t = time.perf_counter()
        boxes, scores, classes = self.detector.backend.infer(net_input[None])
        self.timer.add("inference", time.perf_counter() - t)

        t = time.perf_counter()
        floor = self.tracker.config.low_threshold if self.tracker else self.score_threshold
        dets: Detections = self.detector.postprocess(boxes[0], scores[0], classes[0], m, image.shape, floor)
        self.timer.add("postprocess", time.perf_counter() - t)

        t = time.perf_counter()
        if self.tracker is not None:
            tracks = self.tracker.update(dets.boxes, dets.scores, dets.classes)
            objects = [
                {"box": tr.box.tolist(), "class": tr.cls, "score": tr.score, "track_id": tr.track_id} for tr in tracks
            ]
            self.track_ids.update(o["track_id"] for o in objects)
        else:
            objects = [
                {"box": b.tolist(), "class": int(c), "score": float(s), "track_id": None}
                for b, s, c in zip(dets.boxes, dets.scores, dets.classes, strict=True)
            ]
        self.timer.add("track", time.perf_counter() - t)

        t = time.perf_counter()
        annotated = image.copy()
        labels = [
            f"{self.class_names[o['class']]}"
            + (f" #{o['track_id']}" if o["track_id"] is not None else "")
            + f" {o['score']:.2f}"
            for o in objects
        ]
        keys = [o["track_id"] if o["track_id"] is not None else o["class"] for o in objects]
        draw_boxes(annotated, np.array([o["box"] for o in objects]).reshape(-1, 4), labels, keys)
        self.timer.add("render", time.perf_counter() - t)
        return annotated, objects


def _writer(path: str | Path, fps: float, shape: tuple[int, ...]) -> cv2.VideoWriter:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*("MJPG" if path.suffix.lower() == ".avi" else "mp4v"))
    writer = cv2.VideoWriter(str(path), fourcc, fps, (shape[1], shape[0]))
    if not writer.isOpened():
        raise RuntimeError(f"cannot open video writer for {path}")
    return writer


def run_pipeline(
    weights: str | Path,
    source: str | int,
    out: str | Path | None = None,
    show: bool = False,
    track: bool = True,
    score_threshold: float = 0.35,
    realtime: bool | None = None,
    max_frames: int | None = None,
    threads: int | None = None,
    backend: Backend | None = None,
) -> dict:
    backend = backend or load_backend(weights, threads)
    pipe = Pipeline(backend, score_threshold, track)
    frames = FrameSource(source, realtime=realtime or None)
    writer = None
    fps_ema = None
    n = 0
    t_start = time.perf_counter()
    try:
        for frame in frames:
            t0 = time.perf_counter()
            annotated, objects = pipe.process(frame.image)
            dt = time.perf_counter() - t0
            fps_ema = 1 / dt if fps_ema is None else 0.9 * fps_ema + 0.1 / dt
            draw_hud(
                annotated,
                [
                    f"{fps_ema:5.1f} FPS  |  model {pipe.timer.last('inference'):.1f} ms",
                    f"{len(objects)} {'tracks' if track else 'objects'}",
                ],
            )
            if frames.realtime:
                pipe.timer.add("latency", time.perf_counter() - frame.captured)

            if out is not None:
                t = time.perf_counter()
                writer = writer or _writer(out, frames.fps, annotated.shape)
                writer.write(annotated)
                pipe.timer.add("write", time.perf_counter() - t)
            if show:
                try:
                    cv2.imshow("rtdet", annotated)
                    if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                        break
                except cv2.error:
                    log.warning("this OpenCV build has no GUI support; drop --show or install opencv-python")
                    show = False
            n += 1
            if max_frames and n >= max_frames:
                break
    finally:
        frames.close()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()

    wall = time.perf_counter() - t_start
    stats = {
        "frames": n,
        "dropped": frames.dropped,
        "wall_fps": n / wall if wall > 0 else 0.0,
        "source_fps": frames.fps,
        "stages_ms": pipe.timer.summary(),
    }
    if track:
        stats["unique_tracks"] = len(pipe.track_ids)
    if out is not None:
        stats["out"] = str(out)
    return stats
