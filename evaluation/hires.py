#!/usr/bin/env python3
"""High-resolution inference experiments for one detector.

Modes: full@SIZE, multiscale, tiles, tiles+full-nms, tiles+full-wbf.
Compare on VALIDATION; run only the chosen mode on test, with --thresholds-from.
Each mode is compared with --baseline by paired bootstrap over radiographs.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.detector import CLASS_NAMES, Detector  # noqa: E402
from evaluation import metrics as M  # noqa: E402
from evaluation.evaluate import evaluate, ground_truth, small_area_threshold  # noqa: E402
from preprocessing.image_io import load_gray  # noqa: E402
from preprocessing.tiling import merge, tile_windows, to_full  # noqa: E402

MODES = ["full@640", "full@960", "full@1280", "multiscale", "tiles", "tiles+full-nms", "tiles+full-wbf"]
NC = len(CLASS_NAMES)


def views(modes):
    need = set()
    for m in modes:
        if m.startswith("full@"):
            need.add(m)
        elif m == "multiscale":
            need |= {"full@640", "full@960", "full@1280"}
        else:
            need.add("tiles")
            if "full" in m:
                need.add("full@960")
    return need


def combine(mode, v):
    if mode.startswith("full@") or mode == "tiles":
        return merge(v[mode]) if mode == "tiles" else v[mode]
    if mode == "multiscale":
        return merge(v["full@640"] + v["full@960"] + v["full@1280"], method="wbf")
    return merge(v["tiles"] + v["full@960"], method=mode.rsplit("-", 1)[1])


def run(weights, modes, paths, tile_imgsz=960, engine="pytorch-mps"):
    need = views(modes)
    dets = {s: Detector(engine, weights=weights, imgsz=int(s.split("@")[1])) for s in need if s != "tiles"}
    if "tiles" in need:
        dets["tiles"] = Detector(engine, weights=weights, imgsz=tile_imgsz)
    preds = {m: {} for m in modes}
    seconds = {s: 0.0 for s in need}
    for image_id, path in paths.items():
        gray = load_gray(path)
        h, w = gray.shape
        v = {}
        for s, det in dets.items():
            t = time.perf_counter()
            if s == "tiles":
                v[s] = []
                for win in tile_windows(w, h):
                    x1, y1, x2, y2 = win
                    v[s] += to_full(det.predict(gray[y1:y2, x1:x2], conf=0.001), win, w, h)
            else:
                v[s] = det.predict(gray, conf=0.001)
            seconds[s] += time.perf_counter() - t
        for m in modes:
            preds[m][image_id] = combine(m, v)
    cost = {m: sum(seconds[s] for s in views([m])) / len(paths) for m in modes}
    return preds, cost


def paired_difference(gts, base, other, n_boot=1000, seed=0):
    """other - baseline for mAP50 and caries AP50, resampling radiographs."""
    a, b = M.collect(gts, base, NC), M.collect(gts, other, NC)
    ids = np.array(sorted(gts), dtype=object)
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(n_boot):
        s = ids[rng.integers(0, len(ids), len(ids))]
        x, y = M.summarize(a, s, NC)[:, 0], M.summarize(b, s, NC)[:, 0]
        deltas.append([np.nanmean(y) - np.nanmean(x), y[0] - x[0]])
    lo, hi = np.nanpercentile(deltas, [2.5, 97.5], axis=0)
    return {"mAP50_diff_ci95": [float(lo[0]), float(hi[0])], "caries_AP50_diff_ci95": [float(lo[1]), float(hi[1])]}


def error_breakdown(gts, preds, thresholds, class_id=0):
    """Where do predictions of one class at the operating threshold land?"""
    out = {"correct": 0, "poor_localisation_or_duplicate": 0, "tooth_annotated_with_other_finding": 0,
           "no_annotated_tooth": 0}
    for i, gt in gts.items():
        pr = sorted((p for p in preds[i] if p["class_id"] == class_id and p["confidence"] >= thresholds[class_id]),
                    key=lambda p: -p["confidence"])
        ious = M.iou_matrix(np.array([p["box_xyxy"] for p in pr]).reshape(-1, 4),
                            np.array([g["box_xyxy"] for g in gt]).reshape(-1, 4))
        used = set()
        for k in range(len(pr)):
            same = [j for j, g in enumerate(gt) if g["class_id"] == class_id]
            hit = [j for j in same if j not in used and ious[k, j] >= 0.5]
            if hit:
                used.add(max(hit, key=lambda j: ious[k, j]))
                out["correct"] += 1
            elif any(ious[k, j] >= 0.1 for j in same):
                out["poor_localisation_or_duplicate"] += 1
            elif any(ious[k, j] >= 0.5 for j, g in enumerate(gt) if g["class_id"] != class_id):
                out["tooth_annotated_with_other_finding"] += 1
            else:
                out["no_annotated_tooth"] += 1
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", default="checkpoints/DentalDetector.pt")
    ap.add_argument("--modes", nargs="+", default=MODES, choices=MODES)
    ap.add_argument("--split", default="val", choices=["val", "test", "official_test"])
    ap.add_argument("--thresholds-from", help="result file of the validation run (required for test)")
    ap.add_argument("--baseline", default="experiments/eval/val.predictions.json",
                    help="saved predictions to compare against ('' to skip)")
    ap.add_argument("--tile-imgsz", type=int, default=960)
    ap.add_argument("--manifests", default="manifests")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.split != "val" and not a.thresholds_from:
        ap.error("test splits need --thresholds-from")

    gts, paths = ground_truth(Path(a.manifests), a.split)
    small = small_area_threshold(Path(a.manifests))
    preds, cost = run(a.weights, a.modes, paths, a.tile_imgsz)
    prior = json.loads(Path(a.thresholds_from).read_text()) if a.thresholds_from else None
    base = json.loads(Path(a.baseline).read_text()) if a.baseline else None
    out = {}
    for m in a.modes:
        thr = [prior[m]["per_class"][n]["threshold"] for n in CLASS_NAMES] if prior else None
        r = evaluate(gts, preds[m], thr, small, n_boot=200)
        thr = [r["per_class"][n]["threshold"] for n in CLASS_NAMES]
        r["seconds_per_image"] = cost[m]
        r["caries_error_breakdown"] = error_breakdown(gts, preds[m], thr)
        if base:
            r["vs_baseline"] = paired_difference(gts, base, preds[m])
        r.pop("curves")
        out[m] = r
        o, pc = r["overall"], r["per_class"]
        print(f"{m:16s} mAP50 {o['mAP50']:.3f} mAP50-95 {o['mAP50_95']:.3f} small {o['small_mAP50']:.3f} "
              + " ".join(f"{n[:6]} {pc[n]['AP50']:.3f}" for n in CLASS_NAMES)
              + f" FP/img {o['fp_per_image']:.2f} s/img {cost[m]:.2f}"
              + (f" dmAP {r['vs_baseline']['mAP50_diff_ci95'][0]:+.3f}..{r['vs_baseline']['mAP50_diff_ci95'][1]:+.3f}"
                 f" dCaries {r['vs_baseline']['caries_AP50_diff_ci95'][0]:+.3f}..{r['vs_baseline']['caries_AP50_diff_ci95'][1]:+.3f}"
                 if base else ""), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
