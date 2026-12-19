"""Training loop: AdamW, linear warmup + cosine decay, bf16 autocast, weight EMA, resumable."""

from __future__ import annotations

import copy
import json
import logging
import math
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from ..config import VOC_CLASSES, Config
from ..data.dataset import DetectionDataset
from ..data.voc import load_split
from ..models.backbone import load_imagenet_weights
from ..models.detector import CenterNet, DeployModel
from ..models.losses import centernet_loss
from ..runtime.backends import TorchBackend
from .evaluate import evaluate

log = logging.getLogger(__name__)


class ModelEMA:
    """Exponential moving average of the weights; usually 1-2 mAP better than the raw weights.
    The decay ramps up from 0 so the early, random weights are forgotten quickly."""

    def __init__(self, model: nn.Module, decay: float, tau: float = 2000.0) -> None:
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.decay, self.tau, self.updates = decay, tau, 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = self.decay * (1 - math.exp(-self.updates / self.tau))
        msd = model.state_dict()
        for k, v in self.module.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1 - d)
            else:
                v.copy_(msd[k])


def build_optimizer(model: nn.Module, lr: float, weight_decay: float) -> torch.optim.Optimizer:
    """No weight decay on biases and normalisation parameters."""
    decay, no_decay = [], []
    for p in model.parameters():
        if p.requires_grad:
            (no_decay if p.ndim <= 1 else decay).append(p)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}], lr=lr
    )


def lr_lambda(warmup: int, total: int, floor: float = 0.02):
    def f(it: int) -> float:
        if it < warmup:
            return (it + 1) / warmup
        progress = (it - warmup) / max(1, total - warmup)
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress))

    return f


def train(cfg: Config, resume: str | None = None, limit: int | None = None, stop_after: int | None = None) -> Path:
    """Train with ``cfg``; ``resume`` continues from a last.pt. ``stop_after`` ends early after that
    many epochs of this call (the schedule still spans ``train.epochs``), e.g. to split a long run."""
    tc = cfg.train
    out = Path(tc.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))
    torch.manual_seed(tc.seed)

    train_samples = [s for split in cfg.data.train_splits for s in load_split(cfg.data.root, split)][:limit]
    test_samples = load_split(cfg.data.root, cfg.data.test_split)[:limit]
    dataset = DetectionDataset(train_samples, cfg.model.input_size, cfg.model.num_classes, cfg.data, train=True)
    loader = DataLoader(
        dataset,
        batch_size=tc.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=cfg.data.num_workers,
        persistent_workers=cfg.data.num_workers > 0,
    )

    model = CenterNet(cfg.model)
    if cfg.model.pretrained and not resume:
        load_imagenet_weights(model.backbone, cfg.model.pretrained)
    model = model.to(memory_format=torch.channels_last)
    optimizer = build_optimizer(model, tc.lr, tc.weight_decay)
    total_iters = tc.epochs * len(loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda(tc.warmup_iters, total_iters))
    ema = ModelEMA(model, tc.ema_decay)

    start_epoch = 0
    if resume:
        ckpt = torch.load(resume, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["model"])
        ema.module.load_state_dict(ckpt["ema"])
        ema.updates = ckpt["ema_updates"]
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt["epoch"] + 1
        log.info("resumed from %s at epoch %d", resume, start_epoch)

    log.info(
        "train images %d, test images %d, %d iters/epoch, %d epochs",
        len(train_samples),
        len(test_samples),
        len(loader),
        tc.epochs,
    )
    metrics_path = out / "metrics.jsonl"
    end_epoch = tc.epochs if stop_after is None else min(tc.epochs, start_epoch + stop_after)
    for epoch in range(start_epoch, end_epoch):
        model.train()
        t_epoch, seen = time.perf_counter(), 0
        running: dict[str, float] = {}
        for it, (images, targets) in enumerate(loader):
            images = images.contiguous(memory_format=torch.channels_last)
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=tc.bf16):
                outputs = model(images)
            losses = centernet_loss(outputs, targets, tc.hm_weight, tc.wh_weight, tc.off_weight)
            optimizer.zero_grad(set_to_none=True)
            losses["loss"].backward()
            nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()
            scheduler.step()
            ema.update(model)

            seen += images.shape[0]
            for k, v in losses.items():
                running[k] = running.get(k, 0.0) + float(v.detach())
            if (it + 1) % 25 == 0 or it + 1 == len(loader):
                n = it + 1
                log.info(
                    "epoch %d [%d/%d] loss %.3f (hm %.3f wh %.3f off %.3f) lr %.2e %.0f img/s",
                    epoch,
                    n,
                    len(loader),
                    running["loss"] / n,
                    running["heatmap"] / n,
                    running["size"] / n,
                    running["offset"] / n,
                    scheduler.get_last_lr()[0],
                    seen / (time.perf_counter() - t_epoch),
                )

        record = {
            "epoch": epoch,
            **{k: v / len(loader) for k, v in running.items()},
            "lr": scheduler.get_last_lr()[0],
            "epoch_seconds": time.perf_counter() - t_epoch,
        }
        is_last = epoch + 1 == tc.epochs
        # The test set is only for reporting: the checkpoint is the final EMA model, never "best on test".
        # Set eval_every > 0 to watch progress during long runs.
        if (tc.eval_every and (epoch + 1) % tc.eval_every == 0) or is_last:
            backend = TorchBackend.from_module(
                DeployModel(ema.module), cfg.model.input_size, VOC_CLASSES[: cfg.model.num_classes]
            )
            result = evaluate(backend, test_samples, cfg.model.num_classes)
            record.update({k: result[k] for k in ("mAP", "mAP_07", "model_ms_per_image")})
            log.info("epoch %d: test mAP %.4f (VOC07 11-point %.4f)", epoch, result["mAP"], result["mAP_07"])

        ckpt = {
            "model": model.state_dict(),
            "ema": ema.module.state_dict(),
            "ema_updates": ema.updates,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "config": cfg.to_dict(),
        }
        torch.save(ckpt, out / "last.pt")
        if is_last:
            final = {"ema": ckpt["ema"], "config": ckpt["config"], "epoch": epoch, "mAP": record["mAP"]}
            torch.save(final, out / "final.pt")
        with metrics_path.open("a") as f:
            f.write(json.dumps(record) + "\n")
    return out
