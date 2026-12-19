"""PASCAL VOC detection mAP, following the official devkit's matching rules.

For each class, detections from all images are sorted by score. A detection is a
true positive if its best-overlapping ground-truth box of that class has IoU >= 0.5
and has not been matched before; otherwise it is a false positive. Detections whose
best match is a "difficult" object count as neither, and difficult objects are not
counted in the number of positives.

Two AP definitions are reported:
    ap_07   11-point interpolated AP, the official metric for VOC2007 test
    ap      area under the interpolated precision/recall curve (VOC2010+ style)
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from ..geometry import box_iou


def average_precision(recall: np.ndarray, precision: np.ndarray, eleven_point: bool = False) -> float:
    if eleven_point:
        ap = 0.0
        for t in np.linspace(0, 1, 11):
            p = precision[recall >= t]
            ap += (p.max() if p.size else 0.0) / 11
        return float(ap)
    mrec = np.concatenate([[0.0], recall, [1.0]])
    mpre = np.concatenate([[0.0], precision, [0.0]])
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]  # make precision monotonically decreasing
    i = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1]))


@dataclass
class _GroundTruth:
    boxes: np.ndarray
    difficult: np.ndarray
    matched: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.matched = np.zeros(len(self.boxes), dtype=bool)


class VOCEvaluator:
    def __init__(self, num_classes: int, iou_threshold: float = 0.5) -> None:
        self.num_classes = num_classes
        self.iou_threshold = iou_threshold
        self._gt: dict[tuple[int, int], _GroundTruth] = {}
        self._npos = np.zeros(num_classes, dtype=np.int64)
        self._dets: dict[int, list[tuple[float, int, np.ndarray]]] = defaultdict(list)

    def add(
        self,
        image_id: int,
        gt_boxes: np.ndarray,
        gt_labels: np.ndarray,
        gt_difficult: np.ndarray,
        boxes: np.ndarray,
        scores: np.ndarray,
        labels: np.ndarray,
    ) -> None:
        for c in range(self.num_classes):
            sel = gt_labels == c
            if sel.any():
                self._gt[(image_id, c)] = _GroundTruth(gt_boxes[sel], gt_difficult[sel])
                self._npos[c] += int((~gt_difficult[sel]).sum())
        for box, score, label in zip(boxes, scores, labels, strict=True):
            self._dets[int(label)].append((float(score), image_id, box))

    def compute(self) -> dict[str, float | list[float]]:
        ap, ap07 = [], []
        for c in range(self.num_classes):
            for gt in (g for (_, cls), g in self._gt.items() if cls == c):
                gt.matched[:] = False
            dets = sorted(self._dets.get(c, []), key=lambda d: -d[0])
            tp = np.zeros(len(dets))
            fp = np.zeros(len(dets))
            for i, (_, image_id, box) in enumerate(dets):
                gt = self._gt.get((image_id, c))
                if gt is None:
                    fp[i] = 1
                    continue
                ious = box_iou(box[None], gt.boxes)[0]
                j = int(ious.argmax())
                if ious[j] < self.iou_threshold:
                    fp[i] = 1
                elif gt.difficult[j]:
                    continue
                elif not gt.matched[j]:
                    tp[i] = 1
                    gt.matched[j] = True
                else:
                    fp[i] = 1
            tp, fp = np.cumsum(tp), np.cumsum(fp)
            recall = tp / max(self._npos[c], 1)
            precision = tp / np.maximum(tp + fp, np.finfo(np.float64).eps)
            ap.append(average_precision(recall, precision))
            ap07.append(average_precision(recall, precision, eleven_point=True))
        return {"mAP": float(np.mean(ap)), "mAP_07": float(np.mean(ap07)), "ap": ap, "ap_07": ap07}
