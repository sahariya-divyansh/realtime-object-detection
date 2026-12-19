"""rtdet command line.

rtdet train  --config configs/voc_mbv3_320.yaml [--set train.epochs=1 ...] [--resume runs/x/last.pt]
rtdet eval   --weights runs/x/final.pt|model.onnx [--limit 500]
rtdet export --weights runs/x/final.pt --out model.onnx [--int8 --calib-images 48]
rtdet run    --weights model.onnx --source video.mp4|0 [--out out.mp4] [--no-track] [--show]
rtdet bench  --weights model.onnx [--runs 200]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import yaml

log = logging.getLogger("rtdet")


def _parse_overrides(pairs: list[str]) -> dict:
    out = {}
    for pair in pairs:
        key, _, value = pair.partition("=")
        out[key] = yaml.safe_load(value)
    return out


def cmd_train(args: argparse.Namespace) -> None:
    from .config import load_config
    from .engine.train import train

    cfg = load_config(args.config, _parse_overrides(args.set))
    out = train(cfg, resume=args.resume, limit=args.limit)
    print(f"done: {out}")


def cmd_eval(args: argparse.Namespace) -> None:
    from .data.voc import load_split
    from .engine.evaluate import evaluate
    from .runtime.backends import load_backend

    backend = load_backend(args.weights, args.threads)
    samples = load_split(args.data, args.split)[: args.limit]
    result = evaluate(backend, samples, batch_size=args.batch_size)
    names = backend.class_names or [str(i) for i in range(len(result["ap"]))]
    for name, ap in zip(names, result["ap"], strict=False):
        print(f"  {name:12s} {100 * ap:5.1f}")
    print(
        f"mAP@0.5 {100 * result['mAP']:.2f}  (VOC07 11-point {100 * result['mAP_07']:.2f}) "
        f"on {result['images']} images, model {result['model_ms_per_image']:.1f} ms/image "
        f"at batch {args.batch_size}"
    )
    if args.json:
        Path(args.json).write_text(json.dumps({"weights": str(args.weights), **result}, indent=2))


def cmd_export(args: argparse.Namespace) -> None:
    from .export import export_onnx, quantize_int8

    path = export_onnx(args.weights, args.out, opset=args.opset, data_root=args.data)
    print(f"wrote {path}")
    if args.int8:
        qpath = quantize_int8(path, args.data, args.calib_images)
        print(f"wrote {qpath}")


def cmd_run(args: argparse.Namespace) -> None:
    from .runtime.pipeline import run_pipeline

    stats = run_pipeline(
        args.weights,
        args.source,
        out=args.out,
        show=args.show,
        track=not args.no_track,
        score_threshold=args.score,
        realtime=args.realtime,
        max_frames=args.max_frames,
        threads=args.threads,
    )
    print(json.dumps(stats, indent=2))


def cmd_bench(args: argparse.Namespace) -> None:
    from .runtime.bench import benchmark

    print(json.dumps(benchmark(args.weights, runs=args.runs, threads=args.threads, batch=args.batch), indent=2))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="rtdet", description="Real-time object detection.")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("train", help="train a detector")
    sp.add_argument("--config", required=True)
    sp.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override config values")
    sp.add_argument("--resume")
    sp.add_argument("--limit", type=int, help="use only the first N images (smoke tests)")
    sp.set_defaults(func=cmd_train)

    sp = sub.add_parser("eval", help="VOC mAP of a checkpoint or ONNX model")
    sp.add_argument("--weights", required=True)
    sp.add_argument("--data", default="data/pascal_2007")
    sp.add_argument("--split", default="test")
    sp.add_argument("--limit", type=int)
    sp.add_argument("--batch-size", type=int, default=16)
    sp.add_argument("--threads", type=int)
    sp.add_argument("--json", help="write the full result here")
    sp.set_defaults(func=cmd_eval)

    sp = sub.add_parser("export", help="export to ONNX (decoder included), optionally int8")
    sp.add_argument("--weights", required=True)
    sp.add_argument("--out", default="model.onnx")
    sp.add_argument("--opset", type=int, default=18)
    sp.add_argument("--int8", action="store_true", help="also write a statically quantised int8 model")
    sp.add_argument("--data", default="data/pascal_2007", help="calibration images come from trainval")
    sp.add_argument("--calib-images", type=int, default=48)
    sp.set_defaults(func=cmd_export)

    sp = sub.add_parser("run", help="detect (and track) objects in a video or camera stream")
    sp.add_argument("--weights", required=True)
    sp.add_argument("--source", required=True, help="video file, image folder, or camera index")
    sp.add_argument("--out", help="write an annotated video")
    sp.add_argument("--show", action="store_true", help="open a window (needs a GUI build of OpenCV)")
    sp.add_argument("--no-track", action="store_true")
    sp.add_argument("--score", type=float, default=0.35)
    sp.add_argument(
        "--realtime",
        action="store_true",
        help="drop frames to stay live (default for cameras; files are processed fully)",
    )
    sp.add_argument("--max-frames", type=int)
    sp.add_argument("--threads", type=int)
    sp.set_defaults(func=cmd_run)

    sp = sub.add_parser("bench", help="latency of a model on this machine")
    sp.add_argument("--weights", required=True)
    sp.add_argument("--runs", type=int, default=200)
    sp.add_argument("--batch", type=int, default=1)
    sp.add_argument("--threads", type=int)
    sp.set_defaults(func=cmd_bench)

    args = p.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
