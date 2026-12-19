import numpy as np
import pytest

from rtdet.geometry import affine_matrix, box_iou, clip_boxes, invert_affine, letterbox_matrix, transform_boxes, warp


def test_affine_round_trip(rng):
    m = affine_matrix((123.4, 56.7), 300.0, 320)
    boxes = rng.uniform(0, 400, (10, 4)).astype(np.float32)
    back = transform_boxes(transform_boxes(boxes, m), invert_affine(m))
    np.testing.assert_allclose(back, boxes, rtol=1e-5, atol=1e-3)


def test_letterbox_centres_and_fits_the_long_side():
    m = letterbox_matrix(height=480, width=640, size=320)
    corners = transform_boxes(np.array([[0, 0, 640, 480]], np.float32), m)[0]
    # long side fills the input, short side is padded equally on both sides
    np.testing.assert_allclose(corners, [0, 40, 320, 280], atol=1e-4)


def test_warp_puts_pixels_where_the_matrix_says():
    image = np.zeros((200, 300, 3), np.uint8)
    image[50:100, 100:150] = 255
    m = letterbox_matrix(200, 300, 150)
    out = warp(image, m, 150)
    x1, y1, x2, y2 = transform_boxes(np.array([[100, 50, 150, 100]], np.float32), m)[0]
    assert out[int(y1) + 2 : int(y2) - 2, int(x1) + 2 : int(x2) - 2].min() == 255
    assert out[0, 0].tolist() == [114, 114, 114]  # padding


def test_box_iou_known_values():
    a = np.array([[0, 0, 10, 10]], np.float32)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]], np.float32)
    np.testing.assert_allclose(box_iou(a, b)[0], [1.0, 50 / 150, 0.0], atol=1e-6)
    assert box_iou(a, np.zeros((0, 4), np.float32)).shape == (1, 0)


@pytest.mark.parametrize("w,h", [(100, 50), (30, 300)])
def test_clip_boxes(w, h):
    boxes = np.array([[-10, -10, 500, 500]], np.float32)
    np.testing.assert_array_equal(clip_boxes(boxes, w, h), [[0, 0, w, h]])
