"""Multi-object tracking with BYTE association (Zhang et al., 2022) on a SORT motion model.

The idea of BYTE: low-score detections are mostly background, but some of them are
real objects that are occluded or blurred. Throwing them away (as score-thresholded
trackers do) breaks tracks exactly when objects are hardest to see. BYTE first
matches tracks to the confident detections, then gives the tracks that are still
unmatched a second chance against the low-score ones, using IoU only, because
appearance is unreliable for those boxes. Unmatched low-score boxes are dropped.

Differences from the reference ByteTrack, all deliberate:

* motion model is SORT's (centre, area, ratio) rather than DeepSORT's (centre, ratio, height);
* association is class-aware: a "dog" detection cannot extend a "cat" track;
* no score fusion into the IoU cost; the detector here is not trained on MOT data,
  so its scores are less calibrated for that.

Track lifecycle: a new track is *tentative* until it is matched once more (except on
the first frame), then *confirmed*. A confirmed track that misses a frame becomes
*lost*, is still predicted and can be re-matched for ``max_lost`` frames, then is removed.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from enum import Enum

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..geometry import box_iou
from . import kalman


class TrackState(Enum):
    TENTATIVE = 0
    CONFIRMED = 1
    LOST = 2


@dataclass
class Track:
    track_id: int
    cls: int
    score: float
    mean: np.ndarray
    cov: np.ndarray
    start_frame: int
    last_frame: int
    state: TrackState = TrackState.TENTATIVE
    hits: int = 1

    @property
    def box(self) -> np.ndarray:
        return kalman.x_to_box(self.mean[None])[0]


@dataclass
class TrackerConfig:
    high_threshold: float = 0.5  # D_high: first association and new tracks
    low_threshold: float = 0.1  # D_low: second association only
    new_track_threshold: float = 0.6
    match_iou: float = 0.2  # ByteTrack rejects first-stage matches below 0.2 IoU
    second_match_iou: float = 0.5  # stricter for the low-score stage
    tentative_match_iou: float = 0.3
    max_lost: int = 30  # frames a lost track is kept for re-identification


@dataclass
class ByteTracker:
    config: TrackerConfig = field(default_factory=TrackerConfig)

    def __post_init__(self) -> None:
        self.tracks: list[Track] = []
        self.frame = 0
        self._ids = itertools.count(1)

    def reset(self) -> None:
        self.__post_init__()

    def update(self, boxes: np.ndarray, scores: np.ndarray, classes: np.ndarray) -> list[Track]:
        """Advance one frame. Returns the confirmed tracks that were matched in this frame."""
        cfg = self.config
        self.frame += 1
        boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
        scores = np.asarray(scores, dtype=np.float64)
        classes = np.asarray(classes, dtype=np.int64)

        high = np.flatnonzero(scores >= cfg.high_threshold)
        low = np.flatnonzero((scores >= cfg.low_threshold) & (scores < cfg.high_threshold))

        self._predict()
        tracked = [t for t in self.tracks if t.state is TrackState.CONFIRMED]
        lost = [t for t in self.tracks if t.state is TrackState.LOST]
        tentative = [t for t in self.tracks if t.state is TrackState.TENTATIVE]

        # 1st association: confident detections against every live track, lost ones included.
        pool = tracked + lost
        matches, rest_tracks, rest_high = self._associate(pool, boxes, classes, high, cfg.match_iou)
        for t, d in matches:
            self._apply(t, boxes[d], scores[d])

        # 2nd association: tracks that were visible last frame against low-score detections.
        still_tracked = [t for t in rest_tracks if t.state is TrackState.CONFIRMED]
        matches, unmatched, _ = self._associate(still_tracked, boxes, classes, low, cfg.second_match_iou)
        for t, d in matches:
            self._apply(t, boxes[d], scores[d])
        for t in unmatched:
            t.state = TrackState.LOST

        # Tentative tracks get one try against the leftover confident detections.
        matches, unmatched, rest_high = self._associate(tentative, boxes, classes, rest_high, cfg.tentative_match_iou)
        for t, d in matches:
            self._apply(t, boxes[d], scores[d])
            t.state = TrackState.CONFIRMED
        dead = {id(t) for t in unmatched}

        # Births.
        for d in rest_high:
            if scores[d] >= cfg.new_track_threshold:
                self._birth(boxes[d], scores[d], classes[d])

        # Deaths.
        self.tracks = [
            t
            for t in self.tracks
            if id(t) not in dead and not (t.state is TrackState.LOST and self.frame - t.last_frame > cfg.max_lost)
        ]
        return [t for t in self.tracks if t.state is TrackState.CONFIRMED and t.last_frame == self.frame]

    # -- internals -------------------------------------------------------------------------------

    def _predict(self) -> None:
        if not self.tracks:
            return
        mean, cov = kalman.predict(np.stack([t.mean for t in self.tracks]), np.stack([t.cov for t in self.tracks]))
        for t, m, c in zip(self.tracks, mean, cov, strict=True):
            t.mean, t.cov = m, c

    def _apply(self, track: Track, box: np.ndarray, score: float) -> None:
        mean, cov = kalman.update(track.mean[None], track.cov[None], box[None])
        track.mean, track.cov = mean[0], cov[0]
        track.score = float(score)
        track.last_frame = self.frame
        track.hits += 1
        if track.state is TrackState.LOST:
            track.state = TrackState.CONFIRMED

    def _birth(self, box: np.ndarray, score: float, cls: int) -> None:
        mean, cov = kalman.initiate(box[None])
        # Everything seen on the first frame is trusted straight away, as in ByteTrack.
        state = TrackState.CONFIRMED if self.frame == 1 else TrackState.TENTATIVE
        self.tracks.append(
            Track(next(self._ids), int(cls), float(score), mean[0], cov[0], self.frame, self.frame, state)
        )

    @staticmethod
    def _associate(
        tracks: list[Track], boxes: np.ndarray, classes: np.ndarray, det_idx: np.ndarray, min_iou: float
    ) -> tuple[list[tuple[Track, int]], list[Track], np.ndarray]:
        """Hungarian matching on IoU. Returns matches, unmatched tracks, unmatched detection indices."""
        if not tracks or len(det_idx) == 0:
            return [], list(tracks), det_idx
        iou = box_iou(np.stack([t.box for t in tracks]), boxes[det_idx]).astype(np.float64)
        iou[np.array([t.cls for t in tracks])[:, None] != classes[det_idx][None, :]] = 0.0
        # Gate before solving, so that an impossible pair cannot displace a valid one.
        cost = np.where(iou >= min_iou, 1.0 - iou, 1e6)
        rows, cols = linear_sum_assignment(cost)
        ok = cost[rows, cols] < 1e6
        rows, cols = rows[ok], cols[ok]
        matched_t, matched_d = set(rows.tolist()), set(cols.tolist())
        matches = [(tracks[r], int(det_idx[c])) for r, c in zip(rows, cols, strict=True)]
        rest_t = [t for i, t in enumerate(tracks) if i not in matched_t]
        rest_d = np.array([d for j, d in enumerate(det_idx) if j not in matched_d], dtype=np.int64)
        return matches, rest_t, rest_d
