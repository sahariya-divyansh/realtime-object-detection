"""Training smoke test on a tiny synthetic VOC-format dataset (no downloads)."""

import json

import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from rtdet.config import load_config  # noqa: E402
from rtdet.engine.train import train  # noqa: E402


def make_dataset(root, rng, n_train=8, n_test=4):
    """Red squares on noise, labelled as 'person' (VOC class 14), in the fast.ai COCO-style layout."""
    for split, folder, n in (("train", "train", n_train), ("test", "test", n_test)):
        (root / folder).mkdir(parents=True, exist_ok=True)
        images, annotations = [], []
        for i in range(n):
            image = rng.integers(0, 60, (96, 128, 3), dtype=np.uint8)
            x, y, s = int(rng.integers(5, 70)), int(rng.integers(5, 40)), int(rng.integers(20, 40))
            image[y : y + s, x : x + s] = (0, 0, 255)
            name = f"{split}_{i}.jpg"
            cv2.imwrite(str(root / folder / name), image)
            images.append({"id": i, "file_name": name, "width": 128, "height": 96})
            annotations.append({"id": i, "image_id": i, "category_id": 15, "bbox": [x, y, s, s], "ignore": 0})
        meta = {"images": images, "annotations": annotations, "categories": [{"id": 15, "name": "person"}]}
        (root / f"{split}.json").write_text(json.dumps(meta))


def test_train_resume_and_final_checkpoint(tmp_path, rng):
    make_dataset(tmp_path / "voc", rng)
    overrides = {
        "model.input_size": 64,
        "model.pretrained": None,
        "data.root": str(tmp_path / "voc"),
        "data.train_splits": ["train"],
        "data.num_workers": 0,
        "train.epochs": 2,
        "train.batch_size": 4,
        "train.warmup_iters": 1,
        "train.bf16": False,
        "train.out_dir": str(tmp_path / "run"),
    }
    # one epoch, then resume for the second: the schedule and EMA state must survive the restart
    torch.manual_seed(0)
    out = train(load_config(None, overrides), stop_after=1)
    assert (out / "last.pt").exists() and not (out / "final.pt").exists()
    out = train(load_config(None, overrides), resume=str(out / "last.pt"))

    final = torch.load(out / "final.pt", weights_only=True)
    assert final["epoch"] == 1 and 0.0 <= final["mAP"] <= 1.0
    records = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    assert [r["epoch"] for r in records] == [0, 1]
    assert "mAP" not in records[0] and "mAP" in records[1]  # test split evaluated once, at the end
    assert all(np.isfinite(r["loss"]) for r in records)
