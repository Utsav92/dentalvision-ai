import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.detector import postprocess  # noqa: E402
from evaluation import metrics as M  # noqa: E402
from preprocessing.image_io import letterbox  # noqa: E402
from scripts.prepare_yolo import split  # noqa: E402


def test_letterbox_roundtrip():
    gray = np.zeros((1316, 2900), np.uint8)
    canvas, lb = letterbox(gray, 960)
    assert canvas.shape == (960, 960)
    box = np.array([100.0, 200.0, 800.0, 900.0])
    net = box * lb.scale + [lb.pad_x, lb.pad_y, lb.pad_x, lb.pad_y]
    assert np.allclose(lb.to_original(net)[0], box, atol=1e-3)


def test_postprocess_keeps_coexisting_findings_and_suppresses_duplicates():
    raw = np.zeros((1, 8, 3), np.float32)
    raw[0, :4, :] = np.array([[100, 101, 400], [100, 100, 400], [50, 50, 50], [50, 50, 50]])
    raw[0, 4] = [0.9, 0.8, 0.0]   # duplicate caries boxes
    raw[0, 6] = [0.7, 0.0, 0.0]   # second finding on the same box
    boxes, scores, cls = postprocess(raw, conf=0.25, iou=0.5)
    assert sorted(cls.tolist()) == [0, 2] and len(boxes) == 2


def _gt_pred(seed=0, n=40):
    rng = np.random.default_rng(seed)
    gts, preds = {}, {}
    for i in range(n):
        gts[i], preds[i] = [], []
        for _ in range(rng.integers(1, 5)):
            x, y = rng.uniform(0, 800, 2)
            w, h = rng.uniform(40, 150, 2)
            c = int(rng.integers(0, 2))
            gts[i].append({"class_id": c, "box_xyxy": [x, y, x + w, y + h]})
            if rng.random() < 0.8:
                d = rng.normal(0, 8, 4)
                preds[i].append({"class_id": c, "confidence": float(rng.random()),
                                 "box_xyxy": [x + d[0], y + d[1], x + w + d[2], y + h + d[3]]})
        preds[i].append({"class_id": 0, "confidence": float(rng.random()), "box_xyxy": [900, 900, 950, 950]})
    return gts, preds


def test_average_precision_matches_pycocotools():
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    gts, preds = _gt_pred()
    xywh = lambda b: [b[0], b[1], b[2] - b[0], b[3] - b[1]]
    coco = COCO()
    coco.dataset = {"images": [{"id": i + 1} for i in gts], "categories": [{"id": 1}, {"id": 2}],
                    "annotations": []}
    for i, v in gts.items():
        for g in v:
            b = xywh(g["box_xyxy"])
            coco.dataset["annotations"].append({"id": len(coco.dataset["annotations"]) + 1, "image_id": i + 1,
                                                "category_id": g["class_id"] + 1, "bbox": b,
                                                "area": b[2] * b[3], "iscrowd": 0})
    coco.createIndex()
    dt = coco.loadRes([{"image_id": i + 1, "category_id": p["class_id"] + 1, "bbox": xywh(p["box_xyxy"]),
                        "score": p["confidence"]} for i, v in preds.items() for p in v])
    e = COCOeval(coco, dt, "bbox")
    e.evaluate(); e.accumulate(); e.summarize()
    ap = M.summarize(M.collect(gts, preds, 2), sorted(gts), 2)
    assert abs(ap.mean() - e.stats[0]) < 0.005
    assert abs(ap[:, 0].mean() - e.stats[1]) < 0.005


def test_split_keeps_duplicates_together_and_drops_test_leaks():
    ids = [f"train_disease/{i}.png" for i in range(60)] + ["official_test/t.png"]
    images = pd.DataFrame({"image_id": ids, "subset": [i.split("/")[0] for i in ids], "ok": True})
    ann = pd.DataFrame({"image_id": ids, "pathology": ["caries"] * 61})
    pairs = [("train_disease/1.png", "train_disease/2.png"), ("train_disease/3.png", "official_test/t.png")]
    part = split(images, ann, pairs, seed=1, val_extra=10, test_frac=0.15)
    assert part["train_disease/1.png"] == part["train_disease/2.png"]
    assert "train_disease/3.png" not in part
    assert {"train", "val", "test"} <= set(part.values())


def test_tiles_cover_image_and_merge_removes_overlap_duplicates():
    from preprocessing.tiling import boxes_in_tile, merge, tile_windows, to_full

    wins = tile_windows(2900, 1316)
    assert len(wins) == 3 and wins[0][0] == 0 and wins[-1][2] == 2900
    assert all(a[2] > b[0] for a, b in zip(wins, wins[1:]))  # overlapping
    box = [1000.0, 400.0, 1200.0, 800.0]
    found = []
    for win in wins:
        for _, local in boxes_in_tile([box], win, min_visible=0.99):
            found += to_full([{"class_id": 0, "confidence": 0.9, "box_xyxy": local}], win, 2900, 1316)
    assert len(found) >= 1
    for method in ("nms", "wbf"):
        merged = merge(found * 2, method=method)
        assert len(merged) == 1 and np.allclose(merged[0]["box_xyxy"], box)


def test_tooth_partitions_follow_detector_partitions():
    from scripts.prepare_teeth import assign

    enum = ["train_enumeration/a", "train_enumeration/b", "train_enumeration/c", "train_enumeration/d"]
    partitions = {"official_test/t": "official_test", "train_disease/v": "val", "train_disease/x": "train"}
    # b reaches the official test only through a quadrant twin
    pairs = [("train_enumeration/a", "train_disease/v"), ("train_enumeration/b", "train_quadrant/q"),
             ("train_quadrant/q", "official_test/t"), ("train_enumeration/c", "train_disease/x")]
    got = assign(enum, partitions, pairs)
    assert [got[i] for i in enum] == ["val", "test", "train", "train"]


def test_fdi_charting_and_tooth_scoring():
    from backend import charting
    from evaluation.teeth import score

    tooth = lambda n, x, c=0.9: {"fdi": n, "confidence": c, "box_xyxy": [x, 0, x + 10, 30],
                                 "polygon": [[x, 0], [x + 10, 0], [x + 10, 30], [x, 30]]}
    teeth = charting.unique_teeth([tooth(11, 0), tooth(21, 12), tooth(11, 100, 0.2)])
    assert sorted(teeth) == [11, 21] and teeth[11]["box_xyxy"][0] == 0
    assert charting.order_warnings(teeth) == []
    assert charting.order_warnings({11: tooth(11, 12), 21: tooth(21, 0)})

    found = charting.assign_findings(
        [{"class": "caries", "confidence": 0.5, "box_xyxy": [0, 0, 10, 28]},
         {"class": "caries", "confidence": 0.5, "box_xyxy": [500, 0, 510, 30]}], teeth)
    assert [f["fdi"] for f in found] == [11, None]
    entries = charting.chart(teeth, found)
    assert len(entries) == 32
    assert (entries[11]["status"], entries[21]["status"], entries[48]["status"]) == \
        ("finding", "no_finding", "not_located")
    svg = charting.odontogram_svg(entries)
    assert "not confirmed healthy" in svg and svg.count("<rect") == 32

    gt = {"a": [tooth(11, 0), tooth(21, 12)]}
    res = score(gt, {"a": [tooth(11, 0), tooth(22, 12)]}, 0.5, {"a": (40, 40)})
    assert res["detection_recall"] == 1 and res["numbering_accuracy_on_matched"] == 0.5
    assert res["mean_mask_iou_on_matched"] == 1
