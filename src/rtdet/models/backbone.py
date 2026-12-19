"""MobileNetV3-Large feature extractor.

The architecture is torchvision's. The ImageNet weights are timm's
``mobilenetv3_large_100`` (75.8% top-1), which is the same network with
different parameter names, so they are mapped by position with a strict
shape check. timm trains with BatchNorm eps=1e-5, so we build with that eps
rather than torchvision's 1e-3.
"""

from __future__ import annotations

import logging
from functools import partial
from pathlib import Path

import torch
from torch import nn
from torchvision.models import mobilenet_v3_large

log = logging.getLogger(__name__)

# indices into ``features`` whose outputs are taken, and their strides and channels
OUT_INDICES = (3, 6, 12, 16)
OUT_STRIDES = (4, 8, 16, 32)
OUT_CHANNELS = (24, 40, 112, 960)


class MobileNetV3Backbone(nn.Module):
    channels = OUT_CHANNELS
    strides = OUT_STRIDES

    def __init__(self) -> None:
        super().__init__()
        net = mobilenet_v3_large(norm_layer=partial(nn.BatchNorm2d, eps=1e-5))
        self.features = net.features[: OUT_INDICES[-1] + 1]

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        out = []
        for i, layer in enumerate(self.features):
            x = layer(x)
            if i in OUT_INDICES:
                out.append(x)
        return out


def map_timm_state_dict(
    timm_sd: dict[str, torch.Tensor], target_keys: list[str], target_shapes: list[torch.Size]
) -> dict[str, torch.Tensor]:
    """Map timm MobileNetV3 parameters onto torchvision names, in order, checking every shape."""
    source = [(k, v) for k, v in timm_sd.items() if not k.startswith(("conv_head", "classifier"))]
    if len(source) != len(target_keys):
        raise ValueError(f"parameter count mismatch: timm {len(source)} vs torchvision {len(target_keys)}")
    mapped = {}
    for (src_key, tensor), dst_key, shape in zip(source, target_keys, target_shapes, strict=True):
        if tensor.shape != shape:
            raise ValueError(f"shape mismatch {src_key} {tuple(tensor.shape)} -> {dst_key} {tuple(shape)}")
        mapped[dst_key] = tensor
    return mapped


def load_imagenet_weights(backbone: MobileNetV3Backbone, path: str | Path) -> None:
    timm_sd = torch.load(path, map_location="cpu", weights_only=True)
    target = backbone.features.state_dict()
    mapped = map_timm_state_dict(timm_sd, list(target), [v.shape for v in target.values()])
    backbone.features.load_state_dict(mapped, strict=True)
    log.info("loaded ImageNet weights from %s (%d tensors)", path, len(mapped))
