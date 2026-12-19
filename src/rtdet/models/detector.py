"""CenterNet-style detector: backbone -> FPN-lite neck at stride 4 -> three small heads.

    heatmap  (B, C, H, W)  per-class object-center logits
    size     (B, 2, H, W)  box width/height in output-grid units
    offset   (B, 2, H, W)  sub-pixel center offset

Decoding needs no NMS: a 3x3 max-pool keeps local peaks of the heatmap and the
top-K peaks become detections. That keeps post-processing a fixed, tiny amount of
work and lets the whole model, decoder included, be exported as one ONNX graph.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from ..config import ModelConfig
from .backbone import MobileNetV3Backbone

STRIDE = 4
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ConvBNReLU(nn.Sequential):
    def __init__(self, cin: int, cout: int, k: int = 1, groups: int = 1) -> None:
        super().__init__(
            nn.Conv2d(cin, cout, k, padding=k // 2, groups=groups, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )


class SepConv(nn.Sequential):
    """Depthwise 3x3 + pointwise 1x1: ~9x fewer multiply-adds than a full 3x3 conv."""

    def __init__(self, cin: int, cout: int) -> None:
        super().__init__(ConvBNReLU(cin, cin, 3, groups=cin), ConvBNReLU(cin, cout, 1))


class FPNLite(nn.Module):
    """Top-down feature pyramid that merges all levels into one stride-4 map."""

    def __init__(self, in_channels: tuple[int, ...], channels: int) -> None:
        super().__init__()
        self.lateral = nn.ModuleList([ConvBNReLU(c, channels, 1) for c in in_channels])
        self.smooth = nn.ModuleList([SepConv(channels, channels) for _ in in_channels[:-1]])

    def forward(self, feats: list[torch.Tensor]) -> torch.Tensor:
        x = self.lateral[-1](feats[-1])
        for i in range(len(feats) - 2, -1, -1):
            x = F.interpolate(x, size=feats[i].shape[-2:], mode="nearest") + self.lateral[i](feats[i])
            x = self.smooth[i](x)
        return x


def _branch(cin: int, mid: int, cout: int) -> nn.Sequential:
    return nn.Sequential(SepConv(cin, mid), nn.Conv2d(mid, cout, 1))


class CenterNet(nn.Module):
    stride = STRIDE

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.backbone = MobileNetV3Backbone()
        self.neck = FPNLite(self.backbone.channels, cfg.neck_channels)
        self.heatmap = _branch(cfg.neck_channels, cfg.head_channels, cfg.num_classes)
        self.size = _branch(cfg.neck_channels, cfg.head_channels, 2)
        self.offset = _branch(cfg.neck_channels, cfg.head_channels, 2)
        # start every location at p = 0.1 "object", so the many negatives don't swamp the
        # loss in the first iterations (focal-loss prior initialisation)
        nn.init.constant_(self.heatmap[-1].bias, -math.log((1 - 0.1) / 0.1))

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        p = self.neck(self.backbone(x))
        return {"heatmap": self.heatmap(p), "size": self.size(p), "offset": self.offset(p)}


def decode(
    heatmap: torch.Tensor, size: torch.Tensor, offset: torch.Tensor, k: int = 100, stride: int = STRIDE
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Turn head outputs into (boxes (B, K, 4) in input pixels, scores (B, K), classes (B, K))."""
    b, _, h, w = heatmap.shape
    hm = heatmap.sigmoid()
    peaks = F.max_pool2d(hm, 3, stride=1, padding=1)
    hm = hm * (peaks == hm).to(hm.dtype)

    scores, flat = hm.reshape(b, -1).topk(k)
    classes = torch.div(flat, h * w, rounding_mode="floor")
    pix = flat - classes * (h * w)
    ys = torch.div(pix, w, rounding_mode="floor").to(hm.dtype)
    xs = (pix - torch.div(pix, w, rounding_mode="floor") * w).to(hm.dtype)

    idx = pix.unsqueeze(1).expand(b, 2, k)
    wh = size.reshape(b, 2, -1).gather(2, idx).to(hm.dtype)
    off = offset.reshape(b, 2, -1).gather(2, idx).to(hm.dtype)
    cx, cy = xs + off[:, 0], ys + off[:, 1]
    half_w, half_h = wh[:, 0] / 2, wh[:, 1] / 2
    boxes = torch.stack([cx - half_w, cy - half_h, cx + half_w, cy + half_h], dim=-1) * stride
    return boxes, scores, classes


class DeployModel(nn.Module):
    """Everything from raw pixels to detections, for export.

    Input: (B, S, S, 3) uint8 BGR, already letterboxed to the network size (what
    ``cv2.warpAffine`` produces). Output: boxes (B, K, 4) in input pixels, scores (B, K),
    classes (B, K). The runtime then only maps boxes back to the frame and thresholds.
    """

    def __init__(self, model: CenterNet) -> None:
        super().__init__()
        self.model = model
        self.k = model.cfg.max_detections
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1) * 255)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1) * 255)

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = image.permute(0, 3, 1, 2).flip(1).float()  # NHWC BGR -> NCHW RGB
        x = (x - self.mean) / self.std
        out = self.model(x)
        return decode(out["heatmap"], out["size"], out["offset"], self.k, self.model.stride)
