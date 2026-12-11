"""Detection metrics computed from saved predictions.

gts / preds are dicts: image_id -> list of {"class_id", "box_xyxy"[, "confidence"]}.
"""
import numpy as np

IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), axis=2)
    area = lambda x: np.prod(x[:, 2:] - x[:, :2], axis=1)
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def match_image(gt, pred, class_id, small_max_area=None):
    """Greedy score-ordered matching for one image and class.

    With small_max_area set, only small ground truths count; detections matched
    to larger ground truths, and unmatched large detections, are ignored (the
    COCO area-range convention).

    Returns (scores, tp[n_pred, n_iou], ignore[n_pred, n_iou], n_gt).
    """
    g = np.array([x["box_xyxy"] for x in gt if x["class_id"] == class_id], float).reshape(-1, 4)
    pr = sorted((x for x in pred if x["class_id"] == class_id), key=lambda x: -x["confidence"])
    p = np.array([x["box_xyxy"] for x in pr], float).reshape(-1, 4)
    scores = np.array([x["confidence"] for x in pr], float)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    gt_ignore = area(g) > small_max_area if small_max_area else np.zeros(len(g), bool)
    ious = iou_matrix(p, g)
    tp = np.zeros((len(p), len(IOU_THRESHOLDS)), bool)
    ig = np.zeros_like(tp)
    for t, thr in enumerate(IOU_THRESHOLDS):
        used = np.zeros(len(g), bool)
        for i in range(len(p)):
            best = -1
            for group in (~gt_ignore, gt_ignore):  # prefer counted ground truth
                cand = np.where(group & ~used & (ious[i] >= thr))[0]
                if len(cand):
                    best = cand[np.argmax(ious[i, cand])]
                    break
            if best >= 0:
                used[best] = True
                tp[i, t] = not gt_ignore[best]
                ig[i, t] = gt_ignore[best]
            elif small_max_area:
                ig[i, t] = area(p[i:i + 1])[0] > small_max_area
    return scores, tp, ig, int((~gt_ignore).sum())


def average_precision(scores, tp, ignore, n_gt) -> np.ndarray:
    """101-point interpolated AP at each IoU threshold."""
    if n_gt == 0:
        return np.full(len(IOU_THRESHOLDS), np.nan)
    order = np.argsort(-scores, kind="stable")
    ap = np.zeros(len(IOU_THRESHOLDS))
    for t in range(len(IOU_THRESHOLDS)):
        keep = ~ignore[order, t]
        hit = tp[order, t][keep]
        if len(hit) == 0:
            continue
        ctp, cfp = np.cumsum(hit), np.cumsum(~hit)
        recall, precision = ctp / n_gt, ctp / (ctp + cfp)
        precision = np.maximum.accumulate(precision[::-1])[::-1]
        grid = np.linspace(0, 1, 101)
        idx = np.searchsorted(recall, grid, side="left")
        ap[t] = np.where(idx < len(precision), precision[np.minimum(idx, len(precision) - 1)], 0).mean()
    return ap


def collect(gts, preds, n_classes, small_max_area=None):
    """Per image, per class match results."""
    return {i: [match_image(gts[i], preds.get(i, []), c, small_max_area) for c in range(n_classes)]
            for i in gts}


def summarize(matches, image_ids, n_classes):
    """AP per class over the given images (repeats allowed, for bootstrapping)."""
    ap = np.full((n_classes, len(IOU_THRESHOLDS)), np.nan)
    for c in range(n_classes):
        s = np.concatenate([matches[i][c][0] for i in image_ids])
        tp = np.concatenate([matches[i][c][1] for i in image_ids])
        ig = np.concatenate([matches[i][c][2] for i in image_ids])
        ap[c] = average_precision(s, tp, ig, sum(matches[i][c][3] for i in image_ids))
    return ap


def operating_point(matches, image_ids, class_id, conf):
    """Precision / recall / F1 / false positives per image at IoU 0.5."""
    tp = fp = n_gt = 0
    for i in image_ids:
        s, hit, _, n = matches[i][class_id]
        sel = s >= conf
        tp += int(hit[sel, 0].sum())
        fp += int((~hit[sel, 0]).sum())
        n_gt += n
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / n_gt if n_gt else float("nan")
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp,
            "n_gt": n_gt, "fp_per_image": fp / len(image_ids)}


def best_f1_threshold(matches, image_ids, n_classes):
    """Per-class confidence threshold maximising F1. Use on VALIDATION only."""
    grid = np.arange(0.02, 0.91, 0.01)
    return [float(grid[int(np.argmax([operating_point(matches, image_ids, c, t)["f1"] for t in grid]))])
            for c in range(n_classes)]


def bootstrap_ci(matches, image_ids, n_classes, n_boot=1000, seed=0):
    """95% percentile CI of AP by resampling radiographs with replacement."""
    rng = np.random.default_rng(seed)
    ids = np.array(sorted(image_ids), dtype=object)
    stats = []
    for _ in range(n_boot):
        ap = summarize(matches, ids[rng.integers(0, len(ids), len(ids))], n_classes)
        stats.append(np.concatenate([ap[:, 0], [np.nanmean(ap[:, 0]), np.nanmean(ap)]]))
    lo, hi = np.nanpercentile(np.array(stats), [2.5, 97.5], axis=0)
    return lo, hi
