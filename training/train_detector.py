#!/usr/bin/env python3
"""Train (or resume) a YOLO11 pathology detector, logging time and memory.

  python training/train_detector.py --name yolo11s_960
  python training/train_detector.py --name yolo11n_640 --set model=yolo11n.pt imgsz=640
  python training/train_detector.py --name yolo11s_960 --resume
"""
import argparse
import csv
import json
import os
import platform
import time
from pathlib import Path

import psutil
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs/detector.yaml"))
    ap.add_argument("--name", required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    a = ap.parse_args()

    cfg = yaml.safe_load(Path(a.config).read_text())
    cfg.update({k: yaml.safe_load(v) for k, v in (s.split("=", 1) for s in a.set)})
    run = ROOT / "experiments/detector" / a.name
    weights = cfg.pop("model")
    local = ROOT / "checkpoints/pretrained" / weights
    cfg["data"] = str((ROOT / cfg["data"]).resolve())

    from ultralytics import YOLO
    if a.resume:
        model = YOLO(str(run / "weights/last.pt"))
    else:
        local.parent.mkdir(parents=True, exist_ok=True)
        model = YOLO(str(local))

    log = ROOT / "experiments/detector" / f"{a.name}_resources.csv"
    log.parent.mkdir(parents=True, exist_ok=True)
    state = {"t": time.time(), "start": time.time()}

    def on_epoch_end(trainer):
        if state.get("epoch") == trainer.epoch:  # Ultralytics re-fires after final validation
            return
        state["epoch"] = trainer.epoch
        now = time.time()
        row = {
            "epoch": trainer.epoch + 1,
            "epoch_seconds": round(now - state["t"], 1),
            "mps_driver_gb": round(torch.mps.driver_allocated_memory() / 1e9, 2)
            if cfg["device"] == "mps" else "",
            "process_rss_gb": round(psutil.Process(os.getpid()).memory_info().rss / 1e9, 2),
            "system_used_percent": psutil.virtual_memory().percent,
            "lr": trainer.optimizer.param_groups[0]["lr"],
        }
        state["t"] = now
        new = not log.exists()
        with log.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=row)
            if new:
                w.writeheader()
            w.writerow(row)
        print("EPOCH_DONE", json.dumps(row), "mAP50", round(float(trainer.metrics.get("metrics/mAP50(B)", 0)), 4),
              flush=True)

    model.add_callback("on_fit_epoch_end", on_epoch_end)
    if a.resume:
        # Only explicit --set values override the checkpoint (e.g. batch=4 to save memory).
        model.train(resume=True, **{s.split("=", 1)[0]: cfg[s.split("=", 1)[0]] for s in a.set})
    else:
        model.train(project=str(run.parent), name=run.name, exist_ok=True, deterministic=True,
                    save_period=-1, plots=True, **cfg)

    summary = {"name": a.name, "weights": weights, "config": cfg,
               "wall_seconds_this_session": round(time.time() - state["start"], 1),
               "machine": platform.platform(), "torch": torch.__version__,
               "ram_gb": round(psutil.virtual_memory().total / 2**30)}
    (run / "run_summary.json").write_text(json.dumps(summary, indent=2))
    print("TRAINING_COMPLETE", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
