#!/usr/bin/env python3
"""Check that Core ML predictions agree with the source PyTorch model on identical pixels."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from backend.detector import Detector, postprocess  # noqa: E402
from evaluation.metrics import iou_matrix  # noqa: E402
from preprocessing.image_io import load_gray  # noqa: E402


def compare(ref, other, conf, nms_iou):
    """ref/other: raw network outputs. Matches same-class detections at IoU >= 0.5."""
    b1, s1, c1 = postprocess(ref, conf, nms_iou)
    b2, s2, c2 = postprocess(other, conf, nms_iou)
    ious = iou_matrix(b1, b2)
    used, coord, score = set(), [], []
    for i in np.argsort(-s1):
        cand = [j for j in range(len(b2)) if j not in used and c2[j] == c1[i] and ious[i, j] >= 0.5]
        if cand:
            j = max(cand, key=lambda j: ious[i, j])
            used.add(j)
            coord.append(np.abs(b1[i] - b2[j]).max())
            score.append(abs(float(s1[i] - s2[j])))
    return len(b1), len(b2), coord, score


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--mlpackage", nargs="+", required=True)
    ap.add_argument("--engines", nargs="+", default=["coreml-all", "coreml-cpu"])
    ap.add_argument("--images", default="datasets/processed/yolo4/images/test")
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--out", default="experiments/coreml/parity.json")
    a = ap.parse_args()

    files = sorted(Path(a.images).glob("*.png"))[:a.limit]
    ref = Detector("pytorch-cpu", weights=a.weights, imgsz=a.imgsz)
    refs = []
    for f in files:
        gray = load_gray(f)
        refs.append((gray, ref.forward(ref.prepare(gray)[0])))
    results = []
    for pkg in a.mlpackage:
        for engine in a.engines:
            det = Detector(engine, mlpackage=pkg, imgsz=a.imgsz)
            n1 = n2 = same = 0
            coord, score, raw_diff = [], [], []
            for gray, r in refs:
                o = det.forward(det.prepare(gray)[0])
                raw_diff.append(float(np.abs(r[0, 4:] - o[0, 4:]).max()))
                k1, k2, c, s = compare(r, o, a.conf, 0.5)
                n1, n2 = n1 + k1, n2 + k2
                same += int(k1 == k2 == len(c))
                coord += c
                score += s
            results.append({
                "mlpackage": Path(pkg).name, "engine": engine, "images": len(files), "conf": a.conf,
                "pytorch_detections": n1, "coreml_detections": n2, "matched": len(coord),
                "images_with_identical_detection_set": same,
                "box_max_coord_diff_px_input_median": float(np.median(coord)) if coord else None,
                "box_max_coord_diff_px_input_max": float(np.max(coord)) if coord else None,
                "score_diff_mean": float(np.mean(score)) if score else None,
                "score_diff_max": float(np.max(score)) if score else None,
                "raw_class_score_max_abs_diff": float(np.max(raw_diff))})
            print(json.dumps(results[-1]), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
