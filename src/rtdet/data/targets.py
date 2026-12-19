"""CenterNet training targets.

Each object is represented by the point at its box center on the stride-4 output
grid. Per image we build:

    heatmap  (C, H, W)  one Gaussian bump per object on its class channel, peak = 1
    size     (M, 2)     box width and height in output-grid units
    offset   (M, 2)     sub-pixel offset lost when the center is quantised to the grid
    index    (M,)       flat index y * W + x of each center
    mask     (M,)       1 for real objects, 0 for padding

M is a fixed maximum so targets can be batched.
"""

from __future__ import annotations

import math

import numpy as np

MAX_OBJECTS = 64


def gaussian_radius(height: float, width: float, min_overlap: float = 0.7) -> float:
    """Gaussian radius such that a box whose corners are displaced within it keeps IoU >= min_overlap.

    This is the formula of the CornerNet / CenterNet reference implementation. It is known
    not to be the literal solution of the three quadratics (the roots are not divided by
    2a and two use the larger root), which gives larger radii than the exact solution.
    The published CenterNet results were produced with this version, so it is kept as is.
    """
    a1, b1 = 1.0, height + width
    c1 = width * height * (1 - min_overlap) / (1 + min_overlap)
    r1 = (b1 + math.sqrt(b1**2 - 4 * a1 * c1)) / 2

    a2, b2 = 4.0, 2 * (height + width)
    c2 = (1 - min_overlap) * width * height
    r2 = (b2 + math.sqrt(b2**2 - 4 * a2 * c2)) / 2

    a3, b3 = 4 * min_overlap, -2 * min_overlap * (height + width)
    c3 = (min_overlap - 1) * width * height
    r3 = (b3 + math.sqrt(b3**2 - 4 * a3 * c3)) / 2
    return min(r1, r2, r3)


def draw_gaussian(heatmap: np.ndarray, cx: int, cy: int, radius: int) -> None:
    """Splat a Gaussian of the given radius at (cx, cy), keeping the element-wise max."""
    diameter = 2 * radius + 1
    sigma = diameter / 6
    ys, xs = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    gaussian = np.exp(-(xs * xs + ys * ys) / (2 * sigma * sigma)).astype(np.float32)

    h, w = heatmap.shape
    left, right = min(cx, radius), min(w - cx, radius + 1)
    top, bottom = min(cy, radius), min(h - cy, radius + 1)
    region = heatmap[cy - top : cy + bottom, cx - left : cx + right]
    patch = gaussian[radius - top : radius + bottom, radius - left : radius + right]
    np.maximum(region, patch, out=region)


def encode(
    boxes: np.ndarray, labels: np.ndarray, num_classes: int, input_size: int, stride: int = 4
) -> dict[str, np.ndarray]:
    """Build targets from boxes in network-input pixels."""
    out = input_size // stride
    heatmap = np.zeros((num_classes, out, out), dtype=np.float32)
    size = np.zeros((MAX_OBJECTS, 2), dtype=np.float32)
    offset = np.zeros((MAX_OBJECTS, 2), dtype=np.float32)
    index = np.zeros(MAX_OBJECTS, dtype=np.int64)
    mask = np.zeros(MAX_OBJECTS, dtype=np.float32)

    # larger objects first, so that if MAX_OBJECTS is exceeded the small ones are dropped
    order = np.argsort(-np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)) if len(boxes) else []
    for k, i in enumerate(order[:MAX_OBJECTS]):
        x1, y1, x2, y2 = boxes[i] / stride
        w, h = x2 - x1, y2 - y1
        if w <= 0 or h <= 0:
            continue
        center = np.array([(x1 + x2) / 2, (y1 + y2) / 2], dtype=np.float32)
        cx, cy = np.clip(center.astype(np.int64), 0, out - 1)
        radius = max(0, int(gaussian_radius(math.ceil(h), math.ceil(w))))
        draw_gaussian(heatmap[labels[i]], int(cx), int(cy), radius)
        size[k] = (w, h)
        offset[k] = center - (cx, cy)
        index[k] = cy * out + cx
        mask[k] = 1.0
    return {"heatmap": heatmap, "size": size, "offset": offset, "index": index, "mask": mask}
