#!/usr/bin/env python3
"""Evaluate a detector (PyTorch or Core ML) on a partition.

Confidence thresholds are chosen on VALIDATION and then applied unchanged:
run `--split val` first, then `--split test` / `--split official_test` with
`--thresholds-from` pointing at the validation result.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.detector import CLASS_NAMES, ENGINES, Detector  # noqa: E402
from evaluation import metrics as M  # noqa: E402
from preprocessing.image_io import load_gray  # noqa: E402

NC = len(CLASS_NAMES)


def ground_truth(manifests: Path, split: str):
    part = json.loads((manifests / "partitions.json").read_text())
    ids = sorted(i for i, p in part.items() if p == split)
    ann = pd.read_csv(manifests / "annotations.csv")
    if split == "official_test":
        ann.loc[ann.pathology == "deep_caries_proxy", "pathology"] = "deep_caries"
    ann = ann[ann.image_id.isin(ids) & ann.pathology.isin(CLASS_NAMES)]
    ann = ann.drop_duplicates(["image_id", "pathology", "x1", "y1", "x2", "y2"])
    gts = {i: [] for i in ids}
    for r in ann.itertuples():
        gts[r.image_id].append({"class_id": CLASS_NAMES.index(r.pathology),
                                "box_xyxy": [r.x1, r.y1, r.x2, r.y2]})
    paths = pd.read_csv(manifests / "images.csv").set_index("image_id").path
    return gts, {i: paths[i] for i in ids}


def small_area_threshold(manifests: Path) -> float:
    """33rd percentile of TRAIN box area in original pixels."""
    part = json.loads((manifests / "partitions.json").read_text())
    ann = pd.read_csv(manifests / "annotations.csv")
    tr = ann[(ann.image_id.map(part) == "train") & ann.pathology.isin(CLASS_NAMES)]
    return float(np.percentile((tr.x2 - tr.x1) * (tr.y2 - tr.y1), 100 / 3))


def confusion(gts, preds, thresholds, iou=0.5):
    """Class-agnostic matching; last row/column is background."""
    cm = np.zeros((NC + 1, NC + 1), int)
    for i, gt in gts.items():
        pr = sorted((p for p in preds[i] if p["confidence"] >= thresholds[p["class_id"]]),
                    key=lambda p: -p["confidence"])
        ious = M.iou_matrix(np.array([p["box_xyxy"] for p in pr]).reshape(-1, 4),
                            np.array([g["box_xyxy"] for g in gt]).reshape(-1, 4))
        used = set()
        for a, p in enumerate(pr):
            cand = [b for b in range(len(gt)) if b not in used and ious[a, b] >= iou]
            if cand:
                b = max(cand, key=lambda b: (gt[b]["class_id"] == p["class_id"], ious[a, b]))
                used.add(b)
                cm[gt[b]["class_id"], p["class_id"]] += 1
            else:
                cm[NC, p["class_id"]] += 1
        for b, g in enumerate(gt):
            if b not in used:
                cm[g["class_id"], NC] += 1
    return cm


def curves(matches, ids, c):
    """PR and FROC curves at IoU 0.5 for one class."""
    s = np.concatenate([matches[i][c][0] for i in ids])
    hit = np.concatenate([matches[i][c][1] for i in ids])[:, 0]
    n = sum(matches[i][c][3] for i in ids)
    order = np.argsort(-s, kind="stable")
    tp, fp = np.cumsum(hit[order]), np.cumsum(~hit[order])
    if len(tp) == 0 or n == 0:
        return {}
    pick = np.unique(np.linspace(0, len(tp) - 1, min(300, len(tp))).astype(int))
    return {"recall": (tp / n)[pick].round(4).tolist(),
            "precision": (tp / (tp + fp))[pick].round(4).tolist(),
            "fp_per_image": (fp / len(ids))[pick].round(4).tolist()}


def evaluate(gts, preds, thresholds, small_area, n_boot):
    ids = sorted(gts)
    matches = M.collect(gts, preds, NC)
    ap = M.summarize(matches, ids, NC)
    small = M.summarize(M.collect(gts, preds, NC, small_area), ids, NC)
    if thresholds is None:
        thresholds = M.best_f1_threshold(matches, ids, NC)
    lo, hi = M.bootstrap_ci(matches, ids, NC, n_boot)
    per_class = {}
    for c, name in enumerate(CLASS_NAMES):
        per_class[name] = {"AP50": float(ap[c, 0]), "AP50_95": float(np.nanmean(ap[c])),
                           "AP50_ci95": [float(lo[c]), float(hi[c])],
                           "small_AP50": float(small[c, 0]), "threshold": thresholds[c],
                           **M.operating_point(matches, ids, c, thresholds[c])}
    mean = lambda k: float(np.nanmean([v[k] for v in per_class.values()]))
    return {
        "n_images": len(ids),
        "overall": {"mAP50": float(np.nanmean(ap[:, 0])), "mAP50_ci95": [float(lo[NC]), float(hi[NC])],
                    "mAP50_95": float(np.nanmean(ap)), "mAP50_95_ci95": [float(lo[NC + 1]), float(hi[NC + 1])],
                    "small_mAP50": float(np.nanmean(small[:, 0])), "macro_precision": mean("precision"),
                    "macro_recall": mean("recall"), "macro_f1": mean("f1"),
                    "fp_per_image": float(sum(v["fp"] for v in per_class.values()) / len(ids))},
        "per_class": per_class,
        "confusion_matrix": {"labels": CLASS_NAMES + ["background"], "rows_true_cols_pred":
                             confusion(gts, preds, thresholds).tolist()},
        "curves": {n: curves(matches, ids, c) for c, n in enumerate(CLASS_NAMES)},
        "small_area_px": small_area,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--engine", default="pytorch-mps", choices=ENGINES)
    ap.add_argument("--weights")
    ap.add_argument("--mlpackage")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--split", default="val", choices=["val", "test", "official_test"])
    ap.add_argument("--manifests", default="manifests")
    ap.add_argument("--thresholds-from")
    ap.add_argument("--nms-iou", type=float, default=0.5)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.split != "val" and not a.thresholds_from:
        ap.error("test splits need --thresholds-from <validation result>")

    man = Path(a.manifests)
    gts, paths = ground_truth(man, a.split)
    det = Detector(a.engine, a.weights, a.mlpackage, a.imgsz)
    preds = {i: det.predict(load_gray(p), conf=0.001, iou=a.nms_iou) for i, p in paths.items()}
    thresholds = None
    if a.thresholds_from:
        prior = json.loads(Path(a.thresholds_from).read_text())["per_class"]
        thresholds = [prior[n]["threshold"] for n in CLASS_NAMES]
    res = evaluate(gts, preds, thresholds, small_area_threshold(man), a.bootstrap)
    res.update(engine=a.engine, model=a.weights or a.mlpackage, imgsz=a.imgsz, split=a.split,
               nms_iou=a.nms_iou, thresholds_source=a.thresholds_from or "this validation run")
    if a.split == "official_test":
        three = [res["per_class"][n] for n in ("caries", "periapical_lesion", "impacted")]
        res["official_test_note"] = (
            "Labels are literal translations of Turkish clinical codes; deep_caries uses 'kanal' "
            "(root canal) as an unconfirmed proxy. Teeth with other codes count as background.")
        res["overall"]["mAP50_excluding_deep_caries_proxy"] = float(np.mean([v["AP50"] for v in three]))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    out.with_suffix(".predictions.json").write_text(json.dumps(preds))
    print(json.dumps(res["overall"], indent=2))
    print(pd.DataFrame(res["per_class"]).T[["AP50", "AP50_95", "small_AP50", "precision", "recall", "f1",
                                            "n_gt", "threshold"]].astype(float).round(3).to_string())


if __name__ == "__main__":
    main()
