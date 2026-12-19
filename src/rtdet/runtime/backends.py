"""Inference backends with one interface.

``infer(batch)`` takes a (B, S, S, 3) uint8 BGR batch of letterboxed images and returns
``boxes (B, K, 4)``, ``scores (B, K)``, ``classes (B, K)`` as NumPy arrays, with boxes in
network-input pixels. Decoding is part of the model graph, so backends are thin.

The ONNX backend needs only onnxruntime, so a deployment does not need PyTorch.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Protocol

import numpy as np


class Backend(Protocol):
    input_size: int
    class_names: tuple[str, ...]

    def infer(self, batch: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...


class OnnxBackend:
    def __init__(self, path: str | Path, threads: int | None = None) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = threads or os.cpu_count() or 1
        # onnxruntime's default thread spinning stays on: the video loop calls a ~6 ms model
        # back to back, and turning spinning off cut the demo video from 95 to 66 FPS.
        self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.input_size = int(inp.shape[1])
        meta = self.session.get_modelmeta().custom_metadata_map
        self.class_names = tuple(meta.get("class_names", "").split(",")) if meta.get("class_names") else ()

    def infer(self, batch: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        boxes, scores, classes = self.session.run(None, {self.input_name: batch})
        return boxes, scores, classes


class TorchBackend:
    def __init__(
        self, checkpoint: str | Path, device: str = "cpu", use_ema: bool = True, threads: int | None = None
    ) -> None:
        import torch

        if threads:
            torch.set_num_threads(threads)

        from ..config import VOC_CLASSES, ModelConfig
        from ..models.detector import CenterNet, DeployModel

        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
        cfg = ModelConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in ckpt["config"]["model"].items()})
        model = CenterNet(cfg)
        model.load_state_dict(ckpt["ema"] if use_ema and "ema" in ckpt else ckpt["model"])
        self.model = DeployModel(model).eval().to(device)
        self.device = device
        self.input_size = cfg.input_size
        self.class_names = VOC_CLASSES[: cfg.num_classes]
        self._torch = torch

    @classmethod
    def from_module(cls, deploy_model, input_size: int, class_names: tuple[str, ...]) -> TorchBackend:
        import torch

        obj = cls.__new__(cls)
        obj.model, obj.device, obj.input_size, obj.class_names, obj._torch = (
            deploy_model.eval(),
            "cpu",
            input_size,
            class_names,
            torch,
        )
        return obj

    def infer(self, batch: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        with self._torch.inference_mode():
            boxes, scores, classes = self.model(self._torch.from_numpy(batch).to(self.device))
        return boxes.cpu().numpy(), scores.cpu().numpy(), classes.cpu().numpy()


def load_backend(path: str | Path, threads: int | None = None) -> Backend:
    path = Path(path)
    if path.suffix == ".onnx":
        return OnnxBackend(path, threads)
    return TorchBackend(path, threads=threads)
