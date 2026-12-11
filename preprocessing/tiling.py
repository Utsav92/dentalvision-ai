"""Overlapping tiles in original radiograph pixels, and merging of their detections."""
import numpy as np

from evaluation.metrics import iou_matrix

TILE, OVERLAP = 1280, 0.25
EDGE = 3  # px: a box this close to an internal tile edge is probably truncated


def _starts(dim: int, tile: int, overlap: float):
    if dim <= tile * 1.15:  # avoid two nearly identical tiles
        return [0], dim
    n = int(np.ceil((dim - tile) / (tile * (1 - overlap)))) + 1
    return [int(round(v)) for v in np.linspace(0, dim - tile, n)], tile


def tile_windows(width: int, height: int, tile: int = TILE, overlap: float = OVERLAP):
    xs, tw = _starts(width, tile, overlap)
    ys, th = _starts(height, tile, overlap)
    return [(x, y, x + tw, y + th) for y in ys for x in xs]


def boxes_in_tile(boxes, window, min_visible: float = 0.6):
    """Clip full-image xyxy boxes to a window. Returns [(index, tile-local box)]."""
    x1, y1, x2, y2 = window
    out = []
    for i, b in enumerate(boxes):
        cx1, cy1, cx2, cy2 = max(b[0], x1), max(b[1], y1), min(b[2], x2), min(b[3], y2)
        area = (b[2] - b[0]) * (b[3] - b[1])
        if cx2 > cx1 and cy2 > cy1 and area > 0 and (cx2 - cx1) * (cy2 - cy1) / area >= min_visible:
            out.append((i, [cx1 - x1, cy1 - y1, cx2 - x1, cy2 - y1]))
    return out


def to_full(detections, window, width, height):
    """Map tile detections to full-image coordinates, dropping ones cut by an internal edge."""
    x1, y1, x2, y2 = window
    kept = []
    for d in detections:
        a, b, c, e = d["box_xyxy"]
        if ((x1 > 0 and a <= EDGE) or (y1 > 0 and b <= EDGE)
                or (x2 < width and c >= x2 - x1 - EDGE) or (y2 < height and e >= y2 - y1 - EDGE)):
            continue
        kept.append(dict(d, box_xyxy=[a + x1, b + y1, c + x1, e + y1]))
    return kept


def merge(detections, iou: float = 0.5, method: str = "nms", max_det: int = 300):
    """Per-class merge. 'nms' keeps the top box; 'wbf' score-weights the coordinates of
    each overlapping cluster and keeps the top score (no penalty for single-view boxes,
    since the number of tiles covering a point varies)."""
    out = []
    for c in sorted({d["class_id"] for d in detections}):
        group = sorted((d for d in detections if d["class_id"] == c), key=lambda d: -d["confidence"])
        boxes = np.array([d["box_xyxy"] for d in group], float)
        scores = np.array([d["confidence"] for d in group], float)
        ious = iou_matrix(boxes, boxes)
        free = np.ones(len(group), bool)
        for i in range(len(group)):
            if not free[i]:
                continue
            members = np.where(free & (ious[i] > iou))[0]
            members = np.union1d(members, [i]).astype(int)
            free[members] = False
            box = boxes[i] if method == "nms" else np.average(boxes[members], axis=0, weights=scores[members])
            out.append(dict(group[i], box_xyxy=[float(v) for v in box]))
    return sorted(out, key=lambda d: -d["confidence"])[:max_det]
