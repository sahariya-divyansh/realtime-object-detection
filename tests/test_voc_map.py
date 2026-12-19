import numpy as np
import pytest

from rtdet.metrics.voc_map import VOCEvaluator, average_precision

GT = np.array([[0, 0, 10, 10], [20, 20, 40, 40]], np.float32)


def _eval(dets, scores, gt_difficult=(False, False), labels=None):
    ev = VOCEvaluator(num_classes=1)
    labels = np.zeros(len(dets), np.int64) if labels is None else labels
    ev.add(
        0,
        GT,
        np.zeros(2, np.int64),
        np.array(gt_difficult),
        np.array(dets, np.float32).reshape(-1, 4),
        np.array(scores, np.float32),
        labels,
    )
    return ev.compute()


def test_perfect_detections():
    r = _eval(GT, [0.9, 0.8])
    assert r["mAP"] == pytest.approx(1.0)
    assert r["mAP_07"] == pytest.approx(1.0)


def test_duplicate_is_a_false_positive():
    # TP, duplicate of the same object (FP), then the second object
    r = _eval([GT[0], GT[0], GT[1]], [0.9, 0.8, 0.7])
    # precision/recall points: (0.5, 1.0), (0.5, 0.5), (1.0, 2/3)
    assert r["mAP"] == pytest.approx(0.5 * 1.0 + 0.5 * 2 / 3)


def test_difficult_objects_are_ignored():
    # Detecting a difficult object is neither a TP nor an FP, and it does not count towards recall.
    r = _eval([GT[0], GT[1]], [0.9, 0.8], gt_difficult=(False, True))
    assert r["mAP"] == pytest.approx(1.0)
    r = _eval([GT[0]], [0.9], gt_difficult=(False, True))
    assert r["mAP"] == pytest.approx(1.0)


def test_low_iou_is_a_false_positive():
    r = _eval([[5, 5, 15, 15], GT[1]], [0.9, 0.8])  # IoU 25/175 with GT[0]
    assert r["mAP"] == pytest.approx(0.5 * 0.5)


def test_eleven_point_differs_from_all_point():
    recall = np.array([0.25, 0.5, 0.5, 1.0])
    precision = np.array([1.0, 1.0, 0.67, 0.8])
    all_point = average_precision(recall, precision)
    assert all_point == pytest.approx(0.5 * 1.0 + 0.5 * 0.8)
    eleven = average_precision(recall, precision, eleven_point=True)
    assert eleven == pytest.approx((6 * 1.0 + 5 * 0.8) / 11)
