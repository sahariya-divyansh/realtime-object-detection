"""End-to-end runtime test with a stand-in model, so it needs no weights and no PyTorch."""

import time

import cv2
import numpy as np
import pytest

from rtdet.runtime.pipeline import Pipeline, run_pipeline
from rtdet.runtime.sources import FrameSource

SIZE = 160


class RedBoxBackend:
    """'Detects' red pixels. Exercises letterboxing, box mapping, tracking and drawing."""

    input_size = SIZE
    class_names = ("red",)

    def infer(self, batch):
        b = len(batch)
        boxes = np.zeros((b, 5, 4), np.float32)
        scores = np.zeros((b, 5), np.float32)
        classes = np.zeros((b, 5), np.int64)
        for i, img in enumerate(batch):
            ys, xs = np.nonzero((img[..., 2] > 200) & (img[..., 1] < 50))
            if len(xs):
                boxes[i, 0] = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
                scores[i, 0] = 0.9
        return boxes, scores, classes


def _frame(t, w=320, h=240):
    img = np.full((h, w, 3), 40, np.uint8)
    x = 20 + 6 * t
    img[80:140, x : x + 50] = (0, 0, 255)
    return img, np.array([x, 80, x + 50, 140], np.float32)


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "in.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25, (320, 240))
    for t in range(40):
        writer.write(_frame(t)[0])
    writer.release()
    return path


@pytest.fixture
def short_video(tmp_path):
    """30 frames at 50 fps: 0.6 s of footage."""
    path = tmp_path / "short.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 50, (320, 240))
    for t in range(30):
        writer.write(_frame(t)[0])
    writer.release()
    return path


def test_process_maps_boxes_back_to_the_frame():
    pipe = Pipeline(RedBoxBackend(), score_threshold=0.5, track=False)
    img, truth = _frame(10)
    annotated, objects = pipe.process(img)
    assert annotated.shape == img.shape and not np.array_equal(annotated, img)
    assert len(objects) == 1
    np.testing.assert_allclose(objects[0]["box"], truth, atol=3)  # 2x downscale + resampling


def test_run_pipeline_tracks_and_writes_video(video, tmp_path):
    out = tmp_path / "out.avi"
    stats = run_pipeline(None, str(video), out=out, backend=RedBoxBackend(), score_threshold=0.5)
    assert stats["frames"] == 40 and stats["dropped"] == 0
    assert stats["unique_tracks"] == 1
    assert {"preprocess", "inference", "postprocess", "track", "render", "write"} <= set(stats["stages_ms"])
    cap = cv2.VideoCapture(str(out))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 40
    cap.release()


def test_frame_source_reads_an_image_folder(tmp_path):
    for t in range(5):
        cv2.imwrite(str(tmp_path / f"{t:03d}.png"), _frame(t)[0])
    frames = list(FrameSource(str(tmp_path)))
    assert [f.index for f in frames] == list(range(5))
    assert frames[0].image.shape == (240, 320, 3)


def test_frame_source_rejects_missing_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        FrameSource(str(tmp_path / "nope.mp4"))


def test_realtime_file_is_paced_by_its_frame_rate(short_video):
    start = time.perf_counter()
    frames = list(FrameSource(str(short_video), realtime=True))
    assert time.perf_counter() - start > 0.45  # a live feed cannot be read ahead of the clock
    assert len(frames) >= 25


def test_realtime_file_keeps_the_newest_frame_for_a_slow_consumer(short_video):
    source = FrameSource(str(short_video), realtime=True)
    seen = []
    for frame in source:
        seen.append(frame.index)
        time.sleep(0.08)  # four frame periods per frame
    assert len(seen) < 15 and len(seen) + source.dropped == 30
    assert seen == sorted(seen) and seen[-1] == 29
