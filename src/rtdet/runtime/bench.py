"""Model latency on this machine, without video I/O in the way."""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np

from .backends import load_backend


def benchmark(
    weights: str | Path, runs: int = 200, threads: int | None = None, batch: int = 1, warmup: int = 20
) -> dict:
    backend = load_backend(weights, threads)
    size = backend.input_size
    rng = np.random.default_rng(0)
    x = rng.integers(0, 256, (batch, size, size, 3), dtype=np.uint8)
    for _ in range(warmup):
        backend.infer(x)
    times = np.empty(runs)
    for i in range(runs):
        t = time.perf_counter()
        backend.infer(x)
        times[i] = time.perf_counter() - t
    ms = 1000 * times
    return {
        "weights": str(weights),
        "backend": type(backend).__name__,
        "input": f"{batch}x{size}x{size}x3 uint8",
        "threads": threads or os.cpu_count(),
        "ms_mean": round(float(ms.mean()), 2),
        "ms_p50": round(float(np.percentile(ms, 50)), 2),
        "ms_p90": round(float(np.percentile(ms, 90)), 2),
        "ms_p99": round(float(np.percentile(ms, 99)), 2),
        "images_per_s": round(float(batch * 1000 / ms.mean()), 1),
        "file_mb": round(Path(weights).stat().st_size / 2**20, 2),
    }
