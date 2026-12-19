"""Run any backend over a VOC split and compute mAP, plus model-only throughput."""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ..data.voc import Sample, read_image
from ..metrics.voc_map import VOCEvaluator
from ..runtime.backends import Backend
from ..runtime.detector import Detector

log = logging.getLogger(__name__)


def evaluate(
    backend: Backend, samples: list[Sample], num_classes: int = 20, batch_size: int = 16, score_threshold: float = 0.01
) -> dict:
    """mAP@0.5 over ``samples``. A low score threshold is standard for AP: it costs nothing in
    precision at high ranks and lets the curve reach higher recall."""
    detector = Detector(backend, score_threshold)
    evaluator = VOCEvaluator(num_classes)
    infer_seconds = 0.0
    with ThreadPoolExecutor(max_workers=4) as pool:  # image decoding releases the GIL
        for start in range(0, len(samples), batch_size):
            chunk = samples[start : start + batch_size]
            frames = list(pool.map(lambda s: read_image(s.path), chunk))
            inputs, mats = zip(*(detector.preprocess(f) for f in frames), strict=True)
            t0 = time.perf_counter()
            boxes, scores, classes = backend.infer(np.stack(inputs))
            infer_seconds += time.perf_counter() - t0
            for i, s in enumerate(chunk):
                det = detector.postprocess(boxes[i], scores[i], classes[i], mats[i], frames[i].shape)
                evaluator.add(s.image_id, s.boxes, s.labels, s.difficult, det.boxes, det.scores, det.classes)
    result = evaluator.compute()
    result["images"] = len(samples)
    result["model_ms_per_image"] = 1000 * infer_seconds / max(len(samples), 1)
    return result
