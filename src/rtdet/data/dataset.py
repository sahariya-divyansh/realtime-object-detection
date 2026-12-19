"""PyTorch dataset producing augmented images and CenterNet targets."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from ..config import DataConfig
from ..geometry import transform_boxes
from ..models.detector import IMAGENET_MEAN, IMAGENET_STD
from .targets import encode
from .transforms import color_jitter, letterbox, random_affine
from .voc import Sample, read_image

_MEAN = np.array(IMAGENET_MEAN, dtype=np.float32) * 255
_STD = np.array(IMAGENET_STD, dtype=np.float32) * 255


def to_tensor(image_bgr: np.ndarray) -> torch.Tensor:
    """uint8 HWC BGR -> normalised float CHW RGB."""
    rgb = image_bgr[:, :, ::-1].astype(np.float32)
    return torch.from_numpy(((rgb - _MEAN) / _STD).transpose(2, 0, 1).copy())


class DetectionDataset(Dataset):
    def __init__(
        self, samples: list[Sample], input_size: int, num_classes: int, cfg: DataConfig, train: bool = True
    ) -> None:
        self.samples = samples
        self.size = input_size
        self.num_classes = num_classes
        self.cfg = cfg
        self.train = train

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        s = self.samples[i]
        image = read_image(s.path)
        if self.train:
            # drawn from torch's RNG, which DataLoader seeds differently per worker and epoch
            rng = np.random.default_rng(int(torch.randint(0, 2**31 - 1, (1,)).item()))
            image, boxes, keep = random_affine(
                image, s.boxes, self.size, rng, self.cfg.scale_range, self.cfg.shift, self.cfg.flip
            )
            labels = s.labels[keep]
            if self.cfg.color_jitter > 0:
                image = color_jitter(image, rng, self.cfg.color_jitter)
        else:
            image, m = letterbox(image, self.size)
            boxes, labels = transform_boxes(s.boxes, m), s.labels
        targets = encode(boxes, labels, self.num_classes, self.size)
        return to_tensor(image), {k: torch.from_numpy(v) for k, v in targets.items()}
