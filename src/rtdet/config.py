"""Typed configuration, loadable from YAML.

Every experiment is described by one YAML file in ``configs/``. Unknown keys are an
error, so a typo in a config fails loudly instead of silently using a default.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, TypeVar

import yaml

VOC_CLASSES = (
    "aeroplane",
    "bicycle",
    "bird",
    "boat",
    "bottle",
    "bus",
    "car",
    "cat",
    "chair",
    "cow",
    "diningtable",
    "dog",
    "horse",
    "motorbike",
    "person",
    "pottedplant",
    "sheep",
    "sofa",
    "train",
    "tvmonitor",
)


@dataclass
class ModelConfig:
    num_classes: int = 20
    input_size: int = 320  # square network input, multiple of 32
    neck_channels: int = 96
    head_channels: int = 64
    max_detections: int = 100  # top-K peaks kept by the decoder
    pretrained: str | None = None  # path to ImageNet backbone weights


@dataclass
class DataConfig:
    root: str = "data/pascal_2007"
    train_splits: list[str] = field(default_factory=lambda: ["train", "valid"])  # VOC2007 trainval
    test_split: str = "test"
    scale_range: tuple[float, float] = (0.6, 1.4)
    shift: float = 0.2
    flip: float = 0.5
    color_jitter: float = 0.4
    num_workers: int = 2


@dataclass
class TrainConfig:
    epochs: int = 60
    batch_size: int = 32
    lr: float = 2e-3
    weight_decay: float = 1e-4
    warmup_iters: int = 300
    ema_decay: float = 0.9998
    hm_weight: float = 1.0
    wh_weight: float = 0.1
    off_weight: float = 1.0
    bf16: bool = True  # autocast on CPU (fast on AMX / AVX512-BF16) and CUDA
    eval_every: int = 0  # 0: evaluate on the test split once, after the last epoch
    seed: int = 0
    out_dir: str = "runs/voc_mbv3_320"


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


T = TypeVar("T")


def _build(cls: type[T], values: dict[str, Any]) -> T:
    known = {f.name: f for f in fields(cls)}  # type: ignore[arg-type]
    unknown = set(values) - set(known)
    if unknown:
        raise ValueError(f"unknown {cls.__name__} keys: {sorted(unknown)}")
    kwargs = {}
    for name, value in values.items():
        default = getattr(cls(), name)
        if is_dataclass(default) and isinstance(value, dict):
            value = _build(type(default), value)
        elif isinstance(default, tuple):
            value = tuple(value)
        kwargs[name] = value
    return cls(**kwargs)


def load_config(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> Config:
    """Load a YAML config. ``overrides`` uses dotted keys, e.g. {"train.epochs": 1}."""
    raw: dict[str, Any] = {}
    if path is not None:
        raw = yaml.safe_load(Path(path).read_text()) or {}
    for dotted, value in (overrides or {}).items():
        section, key = dotted.split(".", 1)
        raw.setdefault(section, {})[key] = value
    return _build(Config, raw)
