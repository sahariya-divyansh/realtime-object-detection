"""CenterNet losses.

Heatmap: penalty-reduced pixel-wise focal loss (CornerNet / CenterNet), alpha=2, beta=4.
Negatives near an object center are down-weighted by (1 - Y)^beta, because a
prediction one pixel off the center is nearly right.

Size and offset: L1, only at object centers, averaged over objects.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def heatmap_focal_loss(
    logits: torch.Tensor, target: torch.Tensor, alpha: float = 2.0, beta: float = 4.0
) -> torch.Tensor:
    logits = logits.float()
    pred = logits.sigmoid()
    pos = target.eq(1).float()
    neg = 1.0 - pos
    # log(p) and log(1 - p) computed from logits, which is stable where p saturates
    pos_loss = F.logsigmoid(logits) * (1 - pred).pow(alpha) * pos
    neg_loss = F.logsigmoid(-logits) * pred.pow(alpha) * (1 - target).pow(beta) * neg
    num_pos = pos.sum().clamp(min=1.0)
    return -(pos_loss.sum() + neg_loss.sum()) / num_pos


def gather_at(feature: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """(B, C, H, W) gathered at flat indices (B, M) -> (B, M, C)."""
    b, c = feature.shape[:2]
    flat = feature.reshape(b, c, -1)
    return flat.gather(2, index.unsqueeze(1).expand(b, c, index.shape[1])).permute(0, 2, 1)


def masked_l1(pred: torch.Tensor, index: torch.Tensor, mask: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    values = gather_at(pred.float(), index)
    m = mask.unsqueeze(-1)
    return (torch.abs(values - target) * m).sum() / (m.sum() * values.shape[-1] + 1e-4)


def centernet_loss(
    out: dict[str, torch.Tensor],
    targets: dict[str, torch.Tensor],
    hm_weight: float = 1.0,
    wh_weight: float = 0.1,
    off_weight: float = 1.0,
) -> dict[str, torch.Tensor]:
    hm = heatmap_focal_loss(out["heatmap"], targets["heatmap"])
    wh = masked_l1(out["size"], targets["index"], targets["mask"], targets["size"])
    off = masked_l1(out["offset"], targets["index"], targets["mask"], targets["offset"])
    total = hm_weight * hm + wh_weight * wh + off_weight * off
    return {"loss": total, "heatmap": hm.detach(), "size": wh.detach(), "offset": off.detach()}
