"""Constant-velocity Kalman filter over boxes, as in SORT (Bewley et al., 2016).

State ``x = [u, v, s, r, u', v', s']``: box centre, area and aspect ratio, plus the
velocities of the first three. The aspect ratio is assumed constant. Measurements
are ``z = [u, v, s, r]``.

The noise settings are the ones SORT ships with. They are tuned for frame-to-frame
pedestrian motion, so I left them as they are: large initial uncertainty on the
unobserved velocities, a noisier measurement of scale and ratio than of position,
and small process noise on the velocity terms.

Everything is written for a batch of tracks: ``mean`` is (N, 7) and ``cov`` is
(N, 7, 7), so one call predicts every track in the frame.
"""

from __future__ import annotations

import numpy as np

DIM_X, DIM_Z = 7, 4

F = np.eye(DIM_X)
F[0, 4] = F[1, 5] = F[2, 6] = 1.0  # u += u', v += v', s += s'
H = np.eye(DIM_Z, DIM_X)

R = np.diag([1.0, 1.0, 10.0, 10.0])  # measurement noise
Q = np.diag([1.0, 1.0, 1.0, 1.0, 0.01, 0.01, 0.0001])  # process noise
P0 = np.diag([10.0, 10.0, 10.0, 10.0, 1e4, 1e4, 1e4])  # initial covariance


def box_to_z(boxes: np.ndarray) -> np.ndarray:
    """(N, 4) x1 y1 x2 y2 -> (N, 4) u v s r."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    w = boxes[:, 2] - boxes[:, 0]
    h = boxes[:, 3] - boxes[:, 1]
    return np.stack([boxes[:, 0] + w / 2, boxes[:, 1] + h / 2, w * h, w / np.maximum(h, 1e-6)], axis=1)


def x_to_box(x: np.ndarray) -> np.ndarray:
    """(N, >=4) states -> (N, 4) x1 y1 x2 y2."""
    x = np.asarray(x).reshape(-1, x.shape[-1])
    s = np.maximum(x[:, 2], 1e-6)
    r = np.maximum(x[:, 3], 1e-6)
    w = np.sqrt(s * r)
    h = s / w
    return np.stack([x[:, 0] - w / 2, x[:, 1] - h / 2, x[:, 0] + w / 2, x[:, 1] + h / 2], axis=1)


def initiate(boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    z = box_to_z(boxes)
    mean = np.zeros((len(z), DIM_X))
    mean[:, :DIM_Z] = z
    cov = np.repeat(P0[None], len(z), axis=0)
    return mean, cov


def predict(mean: np.ndarray, cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = mean.copy()
    # An area that would go negative means the box is shrinking fast: stop the shrink
    # rather than produce an invalid box (SORT does the same).
    shrinking = mean[:, 2] + mean[:, 6] <= 0
    mean[shrinking, 6] = 0.0
    mean = mean @ F.T
    cov = F @ cov @ F.T + Q
    return mean, cov


def update(mean: np.ndarray, cov: np.ndarray, boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    z = box_to_z(boxes)
    innovation = z - mean @ H.T  # (N, 4)
    s = H @ cov @ H.T + R  # (N, 4, 4)
    gain = np.linalg.solve(s, (cov @ H.T).transpose(0, 2, 1)).transpose(0, 2, 1)  # (N, 7, 4)
    mean = mean + np.einsum("nij,nj->ni", gain, innovation)
    # Joseph form keeps the covariance symmetric positive definite under round-off.
    i_kh = np.eye(DIM_X) - gain @ H
    cov = i_kh @ cov @ i_kh.transpose(0, 2, 1) + gain @ R @ gain.transpose(0, 2, 1)
    return mean, cov
