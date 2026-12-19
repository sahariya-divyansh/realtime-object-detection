"""Export a trained checkpoint to ONNX, and optionally quantise it to int8.

The exported graph is the whole :class:`~rtdet.models.detector.DeployModel`: uint8 BGR
pixels in, decoded detections out. Normalisation, the CenterNet peak extraction
(sigmoid -> 3x3 max-pool -> top-K) and box assembly all live in the graph, so a
deployment needs onnxruntime and OpenCV and nothing else. There is no NMS to
export, which is one of the practical advantages of a centre-based detector.

Every export is checked against PyTorch before it is reported as written.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

INPUT_NAME = "images"
OUTPUT_NAMES = ("boxes", "scores", "classes")


def load_deploy_model(weights: str | Path):
    """Checkpoint -> (DeployModel in eval mode, ModelConfig, extra metadata)."""
    import torch

    from .config import ModelConfig
    from .models.detector import CenterNet, DeployModel

    ckpt = torch.load(weights, map_location="cpu", weights_only=True)
    cfg = ModelConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in ckpt["config"]["model"].items()})
    cfg.pretrained = None
    model = CenterNet(cfg)
    model.load_state_dict(ckpt["ema"] if "ema" in ckpt else ckpt["model"])
    meta = {"source": Path(weights).name, "epoch": str(ckpt.get("epoch", ""))}
    if "mAP" in ckpt:
        meta["voc07_test_map50"] = f"{ckpt['mAP']:.4f}"
    return DeployModel(model).eval(), cfg, meta


def export_module(
    deploy,
    input_size: int,
    out: str | Path,
    class_names: tuple[str, ...],
    opset: int = 18,
    metadata: dict[str, str] | None = None,
) -> Path:
    """Export with the ``torch.export``-based exporter, batch dimension dynamic."""
    import onnx
    import torch

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Trace with batch 2: a size-1 example would be specialised to a constant.
    example = torch.zeros(2, input_size, input_size, 3, dtype=torch.uint8)
    torch.onnx.export(
        deploy,
        (example,),
        str(out),
        dynamo=True,
        opset_version=opset,
        verbose=False,
        input_names=[INPUT_NAME],
        output_names=list(OUTPUT_NAMES),
        dynamic_shapes=({0: torch.export.Dim.DYNAMIC},),
    )
    model = onnx.load(str(out))
    for value in (*model.graph.input, *model.graph.output):
        dim = value.type.tensor_type.shape.dim[0]
        dim.Clear()
        dim.dim_param = "batch"
    props = {
        "class_names": ",".join(class_names),
        "input_size": str(input_size),
        "input_format": "uint8 NHWC BGR, letterboxed with pad value 114",
        "outputs": "boxes (B,K,4) x1y1x2y2 in input pixels; scores (B,K); classes (B,K)",
        "architecture": "CenterNet / MobileNetV3-Large + FPN-lite, stride 4",
        **(metadata or {}),
    }
    del model.metadata_props[:]
    for key, value in props.items():
        entry = model.metadata_props.add()
        entry.key, entry.value = key, value
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, str(out))
    # the exporter may write weights to a sidecar file; they are inline now
    out.with_name(out.name + ".data").unlink(missing_ok=True)
    return out


def check_parity(
    deploy, onnx_path: str | Path, images: np.ndarray, score_floor: float = 0.05, score_tol: float = 1e-4
) -> dict[str, float]:
    """Compare ONNX Runtime with PyTorch on ``images`` (B, S, S, 3) uint8.

    Near-tied scores can legitimately come out of top-K in a different order, so the
    comparison is order-free: every PyTorch detection above ``score_floor`` (and safely
    inside ONNX's top-K) must have an ONNX detection of the same class, a score within
    ``score_tol`` and the nearest such box is measured.
    """
    import onnxruntime as ort
    import torch

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ob, os_, oc = session.run(None, {INPUT_NAME: images})
    with torch.inference_mode():
        tb, ts, tc = (t.numpy() for t in deploy(torch.from_numpy(images)))

    score_diff = float(np.abs(np.sort(os_, axis=1) - np.sort(ts, axis=1)).max())
    worst, checked = 0.0, 0
    for b in range(len(images)):
        floor = max(score_floor, float(os_[b].min()) + score_tol)
        for i in np.flatnonzero(ts[b] >= floor):
            cand = (oc[b] == tc[b, i]) & (np.abs(os_[b] - ts[b, i]) <= score_tol)
            dist = float(np.abs(ob[b][cand] - tb[b, i]).max(axis=1).min()) if cand.any() else float("inf")
            worst, checked = max(worst, dist), checked + 1
    return {"max_score_diff": score_diff, "max_box_diff_px": worst, "detections_checked": checked}


def _calibration_images(data_root: str | Path, n: int, size: int, seed: int = 0) -> np.ndarray:
    from .data.voc import load_split, read_image
    from .geometry import letterbox_matrix, warp

    samples = load_split(data_root, "train") + load_split(data_root, "valid")
    rng = np.random.default_rng(seed)
    picks = rng.choice(len(samples), size=min(n, len(samples)), replace=False)
    out = []
    for i in picks:
        img = read_image(samples[i].path)
        out.append(warp(img, letterbox_matrix(img.shape[0], img.shape[1], size), size))
    return np.stack(out)


def export_onnx(weights: str | Path, out: str | Path, opset: int = 18, data_root: str | Path | None = None) -> Path:
    from .config import VOC_CLASSES

    deploy, cfg, meta = load_deploy_model(weights)
    path = export_module(deploy, cfg.input_size, out, VOC_CLASSES[: cfg.num_classes], opset, meta)

    if data_root is not None and Path(data_root).exists():
        images = _calibration_images(data_root, 8, cfg.input_size, seed=1)
    else:
        images = np.random.default_rng(0).integers(0, 256, (4, cfg.input_size, cfg.input_size, 3), dtype=np.uint8)
    parity = check_parity(deploy, path, images)
    log.info("ONNX parity vs PyTorch: %s", parity)
    if parity["max_score_diff"] > 1e-3 or parity["max_box_diff_px"] > 0.5:
        raise RuntimeError(f"exported model disagrees with PyTorch: {parity}")
    return path


# Weights of the convolutions kept in float: the stem sees raw pixels, and the three output
# convolutions produce the heatmap logits, sizes and offsets that decoding reads directly.
FLOAT_CONVS = (
    "model.backbone.features.0.0.weight",
    "model.heatmap.1.weight",
    "model.size.1.weight",
    "model.offset.1.weight",
)


def quantize_int8(
    onnx_path: str | Path, data_root: str | Path, calib_images: int = 48, out: str | Path | None = None
) -> Path:
    """Static post-training quantisation (QDQ, per-channel int8 weights, uint8 activations).

    Only convolutions are quantised, except ``FLOAT_CONVS``. The decoder (sigmoid,
    max-pool, top-K) and the hard-swish / squeeze-excite arithmetic stay in float.
    Activation ranges come from the 99.999th percentile, not min/max: hard-swish layers
    have rare large activations that would otherwise stretch the int8 grid. This recipe
    was chosen over plain min/max and over quantising everything by the mAP drop on
    VOC07 val images (see the README). Calibration uses trainval images, never test.
    The percentile calibrator keeps histograms of every activation, so memory grows
    with ``calib_images``; 48 fits comfortably in a few GB.
    """
    import onnx
    from onnxruntime.quantization import (
        CalibrationDataReader,
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process

    onnx_path = Path(onnx_path)
    out = Path(out) if out else onnx_path.with_name(onnx_path.stem + "_int8.onnx")
    model = onnx.load(str(onnx_path))
    size = int(model.graph.input[0].type.tensor_type.shape.dim[1].dim_value)
    metadata = {p.key: p.value for p in model.metadata_props}

    images = _calibration_images(data_root, calib_images, size)
    by_weight = {n.input[1]: n.name for n in model.graph.node if n.op_type == "Conv" and len(n.input) > 1}
    keep_float = [by_weight[w] for w in FLOAT_CONVS if w in by_weight]

    class Reader(CalibrationDataReader):
        def __init__(self) -> None:
            self._it = iter(images[i : i + 1] for i in range(len(images)))

        def get_next(self):
            batch = next(self._it, None)
            return None if batch is None else {INPUT_NAME: batch}

    prepped = out.with_name(out.stem + "_prep.onnx")
    quant_pre_process(str(onnx_path), str(prepped), skip_symbolic_shape=True)
    try:
        quantize_static(
            str(prepped),
            str(out),
            Reader(),
            quant_format=QuantFormat.QDQ,
            per_channel=True,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            op_types_to_quantize=["Conv"],
            nodes_to_exclude=keep_float,
            calibrate_method=CalibrationMethod.Percentile,
            extra_options={"CalibPercentile": 99.999},
        )
    finally:
        prepped.unlink(missing_ok=True)

    quantized = onnx.load(str(out))
    del quantized.metadata_props[:]
    metadata["quantization"] = (
        f"int8 QDQ, Conv only ({len(keep_float)} kept in float), 99.999th-percentile ranges"
        f" from {len(images)} trainval images"
    )
    for key, value in metadata.items():
        entry = quantized.metadata_props.add()
        entry.key, entry.value = key, value
    onnx.save(quantized, str(out))
    return out
