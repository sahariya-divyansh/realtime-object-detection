import numpy as np

from rtdet.data.transforms import random_affine


def test_random_affine_moves_boxes_with_the_pixels(rng):
    image = np.zeros((240, 320, 3), np.uint8)
    image[60:180, 80:200] = (0, 0, 255)
    boxes = np.array([[80, 60, 200, 180]], np.float32)
    for _ in range(20):
        out, moved, keep = random_affine(image, boxes, 160, rng, scale_range=(0.8, 1.2), shift=0.1, flip_prob=0.5)
        assert out.shape == (160, 160, 3)
        if not keep[0]:
            continue
        x1, y1, x2, y2 = moved[0]
        inner = out[int(y1) + 2 : int(y2) - 2, int(x1) + 2 : int(x2) - 2]
        assert inner.size and (inner[..., 2] > 200).mean() > 0.95


def test_random_affine_drops_boxes_pushed_out_of_view(rng):
    image = np.zeros((100, 1000, 3), np.uint8)
    boxes = np.array([[0, 0, 5, 5], [400, 20, 600, 80]], np.float32)
    _, moved, keep = random_affine(image, boxes, 128, rng, scale_range=(1.0, 1.0), shift=0.0, flip_prob=0.0)
    assert keep.tolist() == [False, True]
    assert len(moved) == 1
