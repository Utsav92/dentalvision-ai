#!/usr/bin/env python3
"""Latency / memory benchmark. Each engine runs in its own process for clean cold-start numbers."""
import argparse
import json
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from backend.detector import ENGINES, Detector, postprocess  # noqa: E402
from preprocessing.image_io import load_gray  # noqa: E402


def worker(a):
    files = sorted(Path(a.images).glob("*.png"))[:20]
    grays = [load_gray(f) for f in files]
    det = Detector(a.worker, a.weights, a.mlpackage, a.imgsz)
    inputs = [det.prepare(g)[0] for g in grays]
    t = time.perf_counter()
    det.forward(inputs[0])
    cold = time.perf_counter() - t
    for i in range(a.warmup):
        det.forward(inputs[i % len(inputs)])
    fwd, e2e = [], []
    for i in range(a.runs):
        t = time.perf_counter()
        det.forward(inputs[i % len(inputs)])  # returns a host array: MPS is synchronised
        fwd.append((time.perf_counter() - t) * 1000)
    for i in range(a.runs):
        t = time.perf_counter()
        x, lb = det.prepare(grays[i % len(grays)])
        boxes, _, _ = postprocess(det.forward(x), 0.25, 0.5)
        lb.to_original(boxes)
        e2e.append((time.perf_counter() - t) * 1000)
    out = {"engine": a.worker, "load_s": det.load_seconds, "cold_first_inference_ms": cold * 1000,
           "forward_p50_ms": float(np.percentile(fwd, 50)), "forward_p95_ms": float(np.percentile(fwd, 95)),
           "end_to_end_p50_ms": float(np.percentile(e2e, 50)), "end_to_end_p95_ms": float(np.percentile(e2e, 95)),
           "throughput_img_per_s": float(1000 / np.mean(e2e)),
           "peak_process_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6}
    if a.worker == "pytorch-mps":
        import torch
        out["mps_driver_mb"] = torch.mps.driver_allocated_memory() / 1e6
    print("RESULT " + json.dumps(out))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--mlpackage", required=True)
    ap.add_argument("--images", default="datasets/processed/yolo4/images/test")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--engines", nargs="+", default=ENGINES, choices=ENGINES)
    ap.add_argument("--out", default="experiments/coreml/benchmark.json")
    ap.add_argument("--worker", choices=ENGINES, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.worker:
        return worker(a)
    results = []
    for engine in a.engines:
        cmd = [sys.executable, __file__, "--worker", engine, "--weights", a.weights, "--mlpackage", a.mlpackage,
               "--images", a.images, "--imgsz", str(a.imgsz), "--runs", str(a.runs), "--warmup", str(a.warmup)]
        p = subprocess.run(cmd, capture_output=True, text=True)
        line = next((l for l in p.stdout.splitlines() if l.startswith("RESULT ")), None)
        r = json.loads(line[7:]) if line else {"engine": engine, "error": p.stderr[-800:]}
        src = Path(a.weights) if engine.startswith("pytorch") else Path(a.mlpackage)
        r["model_file_mb"] = (src.stat().st_size if src.is_file()
                              else sum(f.stat().st_size for f in src.rglob("*") if f.is_file())) / 1e6
        r["model_file"] = src.name
        results.append(r)
        print(json.dumps(r), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"machine": platform.platform(), "imgsz": a.imgsz, "runs": a.runs,
                                       "results": results}, indent=2))


if __name__ == "__main__":
    main()
