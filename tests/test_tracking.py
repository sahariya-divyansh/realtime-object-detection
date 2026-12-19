import numpy as np
import pytest

from rtdet.tracking import kalman
from rtdet.tracking.byte_tracker import ByteTracker, TrackerConfig, TrackState


def _box(cx, cy, w=40, h=80):
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], np.float64)


def test_state_box_round_trip():
    boxes = np.array([_box(100, 50), _box(10, 20, 4, 30)])
    z = kalman.box_to_z(boxes)
    np.testing.assert_allclose(kalman.x_to_box(z), boxes, atol=1e-9)


def test_kalman_learns_constant_velocity():
    mean, cov = kalman.initiate(_box(100, 100)[None])
    for t in range(1, 15):
        mean, cov = kalman.predict(mean, cov)
        mean, cov = kalman.update(mean, cov, _box(100 + 5 * t, 100 - 2 * t)[None])
    assert mean[0, 4] == pytest.approx(5.0, abs=0.3)
    assert mean[0, 5] == pytest.approx(-2.0, abs=0.3)
    # Prediction alone now extrapolates the motion.
    pred, _ = kalman.predict(mean, cov)
    np.testing.assert_allclose(kalman.x_to_box(pred)[0], _box(100 + 5 * 15, 100 - 2 * 15), atol=1.5)
    # Covariance stays symmetric and shrinks from its prior.
    np.testing.assert_allclose(cov[0], cov[0].T, atol=1e-9)
    assert np.trace(cov[0]) < np.trace(kalman.P0)


def _step(tracker, dets):
    if not dets:
        return tracker.update(np.zeros((0, 4)), np.zeros(0), np.zeros(0, np.int64))
    boxes, scores, classes = zip(*dets, strict=True)
    return tracker.update(np.array(boxes), np.array(scores), np.array(classes))


def test_ids_are_stable_for_two_objects_moving_past_each_other():
    tracker = ByteTracker()
    ids_a, ids_b = set(), set()
    for t in range(30):
        a, b = _box(50 + 6 * t, 100), _box(250 - 6 * t, 130)
        out = _step(tracker, [(a, 0.9, 0), (b, 0.9, 0)])
        for tr in out:
            (ids_a if abs(tr.box[1] + 40 - 100) < abs(tr.box[1] + 40 - 130) else ids_b).add(tr.track_id)
    assert len(ids_a) == 1 and len(ids_b) == 1 and ids_a != ids_b


def test_low_score_detection_keeps_a_track_alive():
    """The point of BYTE: an occluded object (low score) still extends its track."""
    tracker = ByteTracker(TrackerConfig(high_threshold=0.5, low_threshold=0.1))
    for t in range(5):
        (tr,) = _step(tracker, [(_box(100 + 4 * t, 100), 0.9, 0)])
    track_id = tr.track_id
    out = _step(tracker, [(_box(120, 100), 0.2, 0)])  # occluded frame
    assert [o.track_id for o in out] == [track_id]


def test_lost_track_is_recovered_then_eventually_removed():
    cfg = TrackerConfig(max_lost=5)
    tracker = ByteTracker(cfg)
    for t in range(5):
        (tr,) = _step(tracker, [(_box(100 + 4 * t, 100), 0.9, 0)])
    track_id = tr.track_id
    for _ in range(3):
        assert _step(tracker, []) == []
    assert tracker.tracks[0].state is TrackState.LOST
    (back,) = _step(tracker, [(_box(100 + 4 * 8, 100), 0.9, 0)])
    assert back.track_id == track_id
    for _ in range(cfg.max_lost + 1):
        _step(tracker, [])
    assert tracker.tracks == []


def test_new_tracks_need_confirmation_and_class_must_match():
    tracker = ByteTracker()
    _step(tracker, [])  # frame 1 is empty
    assert _step(tracker, [(_box(100, 100), 0.9, 7)]) == []  # tentative
    (tr,) = _step(tracker, [(_box(102, 100), 0.9, 7)])  # confirmed
    assert tr.cls == 7
    # A detection of another class at the same place does not continue the track.
    _step(tracker, [(_box(104, 100), 0.9, 3)])
    assert tracker.tracks[0].state is TrackState.LOST


def test_one_off_false_positive_never_becomes_a_track():
    tracker = ByteTracker()
    _step(tracker, [])
    _step(tracker, [(_box(300, 300), 0.95, 0)])
    _step(tracker, [])
    assert tracker.tracks == []
