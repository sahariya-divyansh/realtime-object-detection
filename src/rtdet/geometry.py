"""Image <-> network-input geometry. NumPy only, shared by training and the runtime.

Every image is mapped to the square network input by a similarity transform
(scale + translation, no rotation) described by a center ``c`` and a side ``s``
in source pixels: the square of side ``s`` centred on ``c`` is scaled to fill the
``size x size`` input. Inference uses ``c`` = image center and ``s`` = longest side,
which is a centred letterbox. Training jitters both (random scale and crop).
"""

from __future__ import annotations

import cv2
import numpy as np

PAD_VALUE = (114, 114, 114)


def affine_matrix(center: tuple[float, float], side: float, size: int) -> np.ndarray:
    """2x3 matrix mapping source pixels to network-input pixels."""
    k = size / side
    cx, cy = center
    return np.array([[k, 0.0, size / 2 - k * cx], [0.0, k, size / 2 - k * cy]], dtype=np.float32)


def invert_affine(m: np.ndarray) -> np.ndarray:
    k, tx, ty = m[0, 0], m[0, 2], m[1, 2]
    return np.array([[1 / k, 0.0, -tx / k], [0.0, 1 / k, -ty / k]], dtype=np.float32)


def letterbox_matrix(height: int, width: int, size: int) -> np.ndarray:
    return affine_matrix((width / 2, height / 2), float(max(height, width)), size)


def warp(image: np.ndarray, m: np.ndarray, size: int) -> np.ndarray:
    return cv2.warpAffine(
        image, m, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=PAD_VALUE
    )


def transform_boxes(boxes: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Apply a scale+translation matrix to (N, 4) x1 y1 x2 y2 boxes."""
    if len(boxes) == 0:
        return boxes.reshape(0, 4).astype(np.float32)
    out = boxes.astype(np.float32).copy()
    out[:, [0, 2]] = out[:, [0, 2]] * m[0, 0] + m[0, 2]
    out[:, [1, 3]] = out[:, [1, 3]] * m[1, 1] + m[1, 2]
    return out


def clip_boxes(boxes: np.ndarray, width: float, height: float) -> np.ndarray:
    out = boxes.copy()
    out[:, [0, 2]] = out[:, [0, 2]].clip(0, width)
    out[:, [1, 3]] = out[:, [1, 3]].clip(0, height)
    return out


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between (N, 4) and (M, 4) x1 y1 x2 y2 boxes -> (N, M)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(br - tl, 0, None), axis=2)
    area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
    area_b = np.prod(b[:, 2:] - b[:, :2], axis=1)
    return (inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)).astype(np.float32)
