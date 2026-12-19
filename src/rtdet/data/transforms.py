"""Training augmentation: random scale/crop, horizontal flip, photometric jitter.

This is the augmentation recipe of CenterNet: crop a randomly scaled and shifted
square from the image and resize it to the input, so objects appear at many scales
and partially cut off at the borders.
"""

from __future__ import annotations

import cv2
import numpy as np

from ..geometry import affine_matrix, clip_boxes, letterbox_matrix, transform_boxes, warp

MIN_BOX_SIDE = 2.0  # px in network input; smaller boxes are dropped
MIN_VISIBLE_FRACTION = 0.25  # of the box area that must survive the crop


def random_affine(
    image: np.ndarray,
    boxes: np.ndarray,
    size: int,
    rng: np.random.Generator,
    scale_range: tuple[float, float] = (0.6, 1.4),
    shift: float = 0.2,
    flip_prob: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (warped image, boxes in input pixels, keep mask over the input boxes)."""
    h, w = image.shape[:2]
    side = max(h, w) * rng.uniform(*scale_range)
    cx = w / 2 + rng.uniform(-shift, shift) * w
    cy = h / 2 + rng.uniform(-shift, shift) * h

    if rng.random() < flip_prob:
        image = image[:, ::-1]
        boxes = boxes.copy()
        boxes[:, [0, 2]] = w - boxes[:, [2, 0]]
        cx = w - cx

    m = affine_matrix((cx, cy), side, size)
    out = warp(np.ascontiguousarray(image), m, size)
    moved = transform_boxes(boxes, m)
    clipped = clip_boxes(moved, size, size)

    area_before = np.prod(moved[:, 2:] - moved[:, :2], axis=1)
    sides = clipped[:, 2:] - clipped[:, :2]
    keep = (sides.min(axis=1) >= MIN_BOX_SIDE) & (sides.prod(axis=1) >= MIN_VISIBLE_FRACTION * area_before)
    return out, clipped[keep], keep


def letterbox(image: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Inference preprocessing: fit the image in the square input. Returns (input, matrix)."""
    m = letterbox_matrix(image.shape[0], image.shape[1], size)
    return warp(image, m, size), m


def color_jitter(image: np.ndarray, rng: np.random.Generator, strength: float = 0.4) -> np.ndarray:
    """Random brightness, contrast and saturation in [1 - strength, 1 + strength], in random order."""
    img = image.astype(np.float32)
    ops = rng.permutation(3)
    for op in ops:
        factor = 1.0 + rng.uniform(-strength, strength)
        if op == 0:
            img *= factor
        elif op == 1:
            img = (img - img.mean()) * factor + img.mean()
        else:
            gray = cv2.cvtColor(img.clip(0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
            img = (img - gray[..., None]) * factor + gray[..., None]
    return img.clip(0, 255).astype(np.uint8)
