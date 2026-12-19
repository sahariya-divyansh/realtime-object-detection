"""Frame-level detection: letterbox -> backend -> map boxes back -> threshold. NumPy/OpenCV only."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..geometry import clip_boxes, invert_affine, letterbox_matrix, transform_boxes, warp
from .backends import Backend


@dataclass
class Detections:
    boxes: np.ndarray  # (N, 4) x1 y1 x2 y2 in frame pixels
    scores: np.ndarray  # (N,)
    classes: np.ndarray  # (N,) int

    def __len__(self) -> int:
        return len(self.scores)

    @classmethod
    def empty(cls) -> Detections:
        return cls(np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int64))


class Detector:
    def __init__(self, backend: Backend, score_threshold: float = 0.3) -> None:
        self.backend = backend
        self.size = backend.input_size
        self.score_threshold = score_threshold

    def preprocess(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        m = letterbox_matrix(frame.shape[0], frame.shape[1], self.size)
        return warp(frame, m, self.size), m

    def postprocess(
        self,
        boxes: np.ndarray,
        scores: np.ndarray,
        classes: np.ndarray,
        m: np.ndarray,
        frame_shape: tuple[int, ...],
        threshold: float | None = None,
    ) -> Detections:
        keep = scores >= (self.score_threshold if threshold is None else threshold)
        h, w = frame_shape[:2]
        frame_boxes = clip_boxes(transform_boxes(boxes[keep], invert_affine(m)), w, h)
        return Detections(frame_boxes, scores[keep].astype(np.float32), classes[keep].astype(np.int64))

    def __call__(self, frames: list[np.ndarray], threshold: float | None = None) -> list[Detections]:
        inputs, mats = zip(*(self.preprocess(f) for f in frames), strict=True)
        boxes, scores, classes = self.backend.infer(np.stack(inputs))
        return [
            self.postprocess(boxes[i], scores[i], classes[i], mats[i], frames[i].shape, threshold)
            for i in range(len(frames))
        ]
