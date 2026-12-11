#!/usr/bin/env python3
"""Evaluate tooth segmentation, FDI numbering and pathology-to-tooth assignment.

  python evaluation/teeth.py --weights <best.pt> --split val --out experiments/teeth/val.json
  python evaluation/teeth.py --weights <best.pt> --split test \
      --conf-from experiments/teeth/val.json --out experiments/teeth/test.json

The confidence threshold is chosen on validation only. Assignment accuracy uses the
ANNOTATED pathology boxes, so it measures numbering + matching, not pathology detection.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend import charting  # noqa: E402
from backend.teeth import ToothSegmenter  # noqa: E402
from preprocessing.image_io import load_gray  # noqa: E402

CONFS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6)


def match(gt, pred, min_iou=0.5):
    """Number-agnostic greedy matching by box IoU: [(gt_index, pred_index)]."""
    pairs = sorted(((charting.box_iou(g["box_xyxy"], p["box_xyxy"]), i, j)
                    for i, g in enumerate(gt) for j, p in enumerate(pred)), reverse=True)
    used_g, used_p, out = set(), set(), []
    for v, i, j in pairs:
        if v < min_iou:
            break
        if i not in used_g and j not in used_p:
            used_g.add(i)
            used_p.add(j)
            out.append((i, j))
    return out


def mask_iou(a, b, shape, scale=0.5):
    def draw(points):
        m = np.zeros(shape, np.uint8)
        if len(points) >= 3:
            cv2.fillPoly(m, [np.round(np.array(points) * scale).astype(np.int32)], 1)
        return m.astype(bool)
    x, y = draw(a), draw(b)
    union = (x | y).sum()
    return float((x & y).sum() / union) if union else 0.0


def score(gts, preds, conf, shapes=None):
    n_gt = n_pred = n_match = n_number = 0
    ious = []
    for key, gt in gts.items():
        pred = [p for p in preds[key] if p["confidence"] >= conf]
        pairs = match(gt, pred)
        n_gt += len(gt)
        n_pred += len(pred)
        n_match += len(pairs)
        n_number += sum(gt[i]["fdi"] == pred[j]["fdi"] for i, j in pairs)
        if shapes:
            ious += [mask_iou(gt[i]["polygon"], pred[j]["polygon"], shapes[key]) for i, j in pairs]
    p, r = n_match / max(n_pred, 1), n_match / max(n_gt, 1)
    cp, cr = n_number / max(n_pred, 1), n_number / max(n_gt, 1)
    out = {"conf": conf, "n_images": len(gts), "n_teeth": n_gt,
           "detection_precision": p, "detection_recall": r,
           "numbering_accuracy_on_matched": n_number / max(n_match, 1),
           "correctly_numbered_precision": cp, "correctly_numbered_recall": cr,
           "correctly_numbered_f1": 2 * cp * cr / max(cp + cr, 1e-9)}
    if ious:
        out["mean_mask_iou_on_matched"] = float(np.mean(ious))
    return out


def tooth_ground_truth(root: Path, split: str, manifests: Path):
    ann = pd.read_csv(manifests / "annotations.csv")
    images = pd.read_csv(manifests / "images.csv")
    by_path = {str(Path(p).resolve()): i for i, p in zip(images.image_id, images.path)}
    gts, paths = {}, {}
    for line in (root / f"{split}.txt").read_text().split():
        image_id = by_path[str(Path(line).resolve())]
        rows = ann[(ann.image_id == image_id) & (ann.subset == "train_enumeration")]
        gts[image_id] = [{"fdi": int(r.fdi), "box_xyxy": [r.x1, r.y1, r.x2, r.y2],
                          "polygon": np.array(max(json.loads(r.polygon), key=len)).reshape(-1, 2).tolist()}
                         for r in rows.itertuples()]
        paths[image_id] = line
    return gts, paths


def assignment_accuracy(segmenter, conf, split, manifests: Path):
    """Fraction of annotated pathology boxes given the annotated FDI number."""
    part = json.loads((manifests / "partitions.json").read_text())
    paths = pd.read_csv(manifests / "images.csv").set_index("image_id").path
    ann = pd.read_csv(manifests / "annotations.csv")
    ann = ann[(ann.subset == "train_disease") & (ann.image_id.map(part) == split) & ann.fdi.notna()]
    ann = ann.drop_duplicates(["image_id", "fdi", "x1", "y1", "x2", "y2"])
    total = correct = unassigned = 0
    for image_id, g in ann.groupby("image_id"):
        teeth = charting.unique_teeth(segmenter.predict(load_gray(paths[image_id]), conf))
        findings = [{"box_xyxy": [r.x1, r.y1, r.x2, r.y2], "fdi_true": int(r.fdi)} for r in g.itertuples()]
        for f in charting.assign_findings(findings, teeth):
            total += 1
            unassigned += f["fdi"] is None
            correct += f["fdi"] == f["fdi_true"]
    return {"n_pathology_boxes": total, "accuracy": correct / max(total, 1),
            "unassigned_fraction": unassigned / max(total, 1),
            "note": "annotated boxes + predicted teeth"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--data", default="datasets/processed/teeth_seg")
    ap.add_argument("--manifests", default="manifests")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--conf-from")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.split == "test" and not a.conf_from:
        ap.error("test needs --conf-from <validation result>")
    man = Path(a.manifests)
    seg = ToothSegmenter(a.weights, a.device)
    gts, paths = tooth_ground_truth(Path(a.data), a.split, man)
    preds, shapes = {}, {}
    for key, path in paths.items():
        gray = load_gray(path)
        shapes[key] = (gray.shape[0] // 2, gray.shape[1] // 2)
        preds[key] = seg.predict(gray, min(CONFS))
    if a.conf_from:
        conf = json.loads(Path(a.conf_from).read_text())["conf"]
    else:
        conf = max(CONFS, key=lambda c: score(gts, preds, c)["correctly_numbered_f1"])
    res = score(gts, preds, conf, shapes)
    res.update(split=a.split, weights=a.weights,
               pathology_assignment=assignment_accuracy(seg, conf, a.split, man))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
