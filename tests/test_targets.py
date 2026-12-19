import numpy as np
import pytest

from rtdet.data.targets import MAX_OBJECTS, draw_gaussian, encode, gaussian_radius

torch = pytest.importorskip("torch")
from rtdet.models.detector import decode  # noqa: E402


def test_gaussian_peaks_at_one_and_decays():
    hm = np.zeros((20, 20), np.float32)
    draw_gaussian(hm, 10, 10, 3)
    assert hm[10, 10] == 1.0
    assert hm[10, 11] < 1.0 and hm[10, 11] > hm[10, 12] > 0
    assert hm[0, 0] == 0.0


def test_gaussian_radius_grows_with_box_size():
    assert gaussian_radius(10, 10) < gaussian_radius(40, 40) < gaussian_radius(160, 160)


def test_overlapping_gaussians_take_the_max():
    hm = np.zeros((20, 20), np.float32)
    draw_gaussian(hm, 8, 10, 3)
    draw_gaussian(hm, 10, 10, 3)
    assert hm[10, 8] == 1.0 and hm[10, 10] == 1.0


def test_encode_decode_round_trip():
    """Perfect head outputs must decode back to the original boxes, sub-pixel offsets included."""
    boxes = np.array([[10.3, 20.7, 90.1, 150.2], [150.0, 30.0, 300.5, 120.9], [200, 200, 230, 260]], np.float32)
    labels = np.array([3, 14, 14])
    t = encode(boxes, labels, num_classes=20, input_size=320)
    out = 320 // 4

    heat = np.clip(t["heatmap"], 1e-6, 1 - 1e-6)
    logits = torch.from_numpy(np.log(heat / (1 - heat)))[None]
    size = torch.zeros(1, 2, out, out)
    offset = torch.zeros(1, 2, out, out)
    for k in np.flatnonzero(t["mask"]):
        y, x = divmod(int(t["index"][k]), out)
        size[0, :, y, x] = torch.from_numpy(t["size"][k])
        offset[0, :, y, x] = torch.from_numpy(t["offset"][k])

    pred_boxes, scores, classes = decode(logits, size, offset, k=10)
    top = scores[0] > 0.99
    assert int(top.sum()) == 3
    got = sorted(zip(classes[0][top].tolist(), pred_boxes[0][top].tolist(), strict=True))
    want = sorted(zip(labels.tolist(), boxes.tolist(), strict=True))
    for (gc, gb), (wc, wb) in zip(got, want, strict=True):
        assert gc == wc
        np.testing.assert_allclose(gb, wb, atol=1e-3)


def test_encode_ignores_degenerate_boxes_and_caps_objects():
    boxes = np.array([[10, 10, 10, 50]], np.float32)  # zero width
    assert encode(boxes, np.array([0]), 20, 320)["mask"].sum() == 0
    many = np.tile(np.array([[0, 0, 32, 32]], np.float32), (MAX_OBJECTS + 10, 1))
    many += np.arange(len(many))[:, None]
    assert encode(many, np.zeros(len(many), np.int64), 20, 320)["mask"].sum() == MAX_OBJECTS
