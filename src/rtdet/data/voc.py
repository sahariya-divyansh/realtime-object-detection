"""PASCAL VOC 2007 in COCO-style JSON (the layout distributed by fast.ai).

    pascal_2007/
        train/  test/          JPEG images
        train.json valid.json  VOC2007 trainval (2501 + 2510 images)
        test.json              VOC2007 test (4952 images)

Boxes are converted to ``x1, y1, x2, y2`` in pixels and labels to 0..19. The JSON
``ignore`` flag is VOC's "difficult" flag: those objects are excluded from training
targets and ignored (neither TP nor FP) during evaluation, as in the official protocol.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..config import VOC_CLASSES


@dataclass(frozen=True)
class Sample:
    image_id: int
    path: Path
    width: int
    height: int
    boxes: np.ndarray  # (N, 4) float32, x1 y1 x2 y2
    labels: np.ndarray  # (N,) int64 in [0, num_classes)
    difficult: np.ndarray  # (N,) bool


def _image_dir(root: Path, split: str) -> Path:
    return root / ("test" if split == "test" else "train")


def load_split(root: str | Path, split: str) -> list[Sample]:
    root = Path(root)
    meta = json.loads((root / f"{split}.json").read_text())
    cat_to_label = {c["id"]: VOC_CLASSES.index(c["name"]) for c in meta["categories"]}
    by_image: dict[int, list[dict]] = {}
    for ann in meta["annotations"]:
        by_image.setdefault(ann["image_id"], []).append(ann)

    samples = []
    for img in sorted(meta["images"], key=lambda m: m["id"]):
        anns = by_image.get(img["id"], [])
        boxes = np.array(
            [[a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]] for a in anns],
            dtype=np.float32,
        ).reshape(-1, 4)
        samples.append(
            Sample(
                image_id=img["id"],
                path=_image_dir(root, split) / img["file_name"],
                width=img["width"],
                height=img["height"],
                boxes=boxes,
                labels=np.array([cat_to_label[a["category_id"]] for a in anns], dtype=np.int64),
                difficult=np.array([bool(a.get("ignore", 0)) for a in anns], dtype=bool),
            )
        )
    return samples


def read_image(path: str | Path) -> np.ndarray:
    """BGR uint8, as OpenCV and video sources deliver frames."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return img
