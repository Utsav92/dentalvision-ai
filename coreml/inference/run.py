#!/usr/bin/env python3
"""Run the detector on one radiograph or a folder (Core ML by default).

Writes annotated images, detections.json, predictions.csv and failures.csv.
Research model output only; it is not a diagnosis.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from backend.detector import CLASS_NAMES, ENGINES, Detector  # noqa: E402
from preprocessing.image_io import load_gray, quality_report  # noqa: E402

SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".dcm", ".dicom"}
COLORS = {"caries": (0, 215, 255), "deep_caries": (0, 120, 255),
          "periapical_lesion": (80, 80, 255), "impacted": (255, 190, 60)}


def draw(gray, detections):
    img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    t = max(2, img.shape[1] // 900)
    for d in detections:
        x1, y1, x2, y2 = (int(v) for v in d["box_xyxy"])
        color = COLORS[d["class"]]
        cv2.rectangle(img, (x1, y1), (x2, y2), color, t)
        cv2.putText(img, f"{d['class']} {d['confidence']:.2f}", (x1, max(20, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, t * 0.28, color, max(1, t - 1), cv2.LINE_AA)
    cv2.putText(img, "Research model prediction - not a diagnosis", (20, img.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX, t * 0.35, (255, 255, 255), max(1, t - 1), cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="radiograph file or folder")
    ap.add_argument("--engine", default="coreml-all", choices=ENGINES)
    ap.add_argument("--mlpackage", default="checkpoints/coreml/DentalDetector.mlpackage")
    ap.add_argument("--weights", default="checkpoints/DentalDetector.pt")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--conf", type=float, help="single threshold; default: per-class validation thresholds")
    ap.add_argument("--thresholds", default="checkpoints/thresholds.json")
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--out", default="outputs/predictions")
    a = ap.parse_args()

    src = Path(a.input)
    files = [src] if src.is_file() else sorted(p for p in src.iterdir() if p.suffix.lower() in SUFFIXES)
    if not files:
        sys.exit(f"no radiographs found at {src}")
    if a.conf is not None:
        thresholds = {c: a.conf for c in CLASS_NAMES}
    else:
        thresholds = json.loads(Path(a.thresholds).read_text())
    det = Detector(a.engine, a.weights, a.mlpackage, a.imgsz)

    out = Path(a.out)
    (out / "annotated").mkdir(parents=True, exist_ok=True)
    results, rows, failures = [], [], []
    for f in files:
        try:
            gray = load_gray(f)
            t = time.perf_counter()
            found = det.predict(gray, conf=min(thresholds.values()), iou=a.iou)
            ms = (time.perf_counter() - t) * 1000
            found = [d for d in found if d["confidence"] >= thresholds[d["class"]]]
            cv2.imwrite(str(out / "annotated" / f"{f.stem}.png"), draw(gray, found))
            results.append({"file": f.name, "latency_ms": round(ms, 2), "quality": quality_report(gray),
                            "detections": found})
            rows += [{"file": f.name, "class": d["class"], "confidence": round(d["confidence"], 4),
                      **dict(zip(["x1", "y1", "x2", "y2"], d["box_xyxy"]))} for d in found]
        except Exception as e:  # keep going; report at the end
            failures.append({"file": f.name, "error": repr(e)})

    (out / "detections.json").write_text(json.dumps(
        {"engine": a.engine, "thresholds": thresholds, "nms_iou": a.iou,
         "note": "No finding on a tooth does not mean the tooth is healthy.", "images": results}, indent=1))
    for name, data, cols in (("predictions.csv", rows, ["file", "class", "confidence", "x1", "y1", "x2", "y2"]),
                             ("failures.csv", failures, ["file", "error"])):
        with (out / name).open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(data)
    print(f"{len(results)} processed, {len(failures)} failed, {len(rows)} detections -> {out}")


if __name__ == "__main__":
    main()
