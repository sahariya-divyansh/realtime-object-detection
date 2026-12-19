"""Drawing detections and tracks onto frames."""

from __future__ import annotations

import colorsys

import cv2
import numpy as np

_GOLDEN = 0.618033988749895


def color(key: int) -> tuple[int, int, int]:
    """A stable, well-spread BGR colour for a class id or track id."""
    r, g, b = colorsys.hsv_to_rgb((key * _GOLDEN) % 1.0, 0.75, 0.95)
    return int(b * 255), int(g * 255), int(r * 255)


def draw_boxes(image: np.ndarray, boxes: np.ndarray, labels: list[str], keys: list[int]) -> np.ndarray:
    scale = max(image.shape[:2]) / 900
    thickness = max(1, round(2 * scale))
    font_scale = max(0.4, 0.5 * scale)
    for box, label, key in zip(boxes, labels, keys, strict=True):
        x1, y1, x2, y2 = (round(float(v)) for v in box)
        c = color(key)
        cv2.rectangle(image, (x1, y1), (x2, y2), c, thickness, cv2.LINE_AA)
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        ty = max(y1, th + base + 2)
        cv2.rectangle(image, (x1, ty - th - base - 2), (x1 + tw + 4, ty), c, -1)
        cv2.putText(image, label, (x1 + 2, ty - base), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), 1, cv2.LINE_AA)
    return image


def draw_hud(image: np.ndarray, lines: list[str]) -> np.ndarray:
    scale = max(0.45, max(image.shape[:2]) / 1600)
    y = 8
    for line in lines:
        (tw, th), base = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        cv2.rectangle(image, (6, y), (14 + tw, y + th + base + 6), (0, 0, 0), -1)
        cv2.putText(image, line, (10, y + th + 3), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
        y += th + base + 10
    return image
