#!/usr/bin/env python3
"""Tile the TRAIN and VAL partitions (after splitting) into a YOLO dataset."""
import argparse
import json
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.detector import CLASS_NAMES  # noqa: E402
from evaluation.evaluate import ground_truth  # noqa: E402
from preprocessing.image_io import load_gray  # noqa: E402
from preprocessing.tiling import OVERLAP, TILE, boxes_in_tile, tile_windows  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifests", default="manifests")
    ap.add_argument("--out", default="datasets/processed/yolo4_tiles")
    ap.add_argument("--tile", type=int, default=TILE)
    ap.add_argument("--overlap", type=float, default=OVERLAP)
    ap.add_argument("--oversample", default="periapical_lesion=3,deep_caries=2")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    factors = {k: int(v) for k, v in (x.split("=") for x in a.oversample.split(",") if x)}
    summary = {"tile": a.tile, "overlap": a.overlap}
    for split in ("train", "val"):
        gts, paths = ground_truth(Path(a.manifests), split)
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        listing, n_tiles, empty = [], 0, 0
        for image_id, gt in sorted(gts.items()):
            gray = load_gray(paths[image_id])
            h, w = gray.shape
            for k, win in enumerate(tile_windows(w, h, a.tile, a.overlap)):
                x1, y1, x2, y2 = win
                stem = f"{image_id.replace('/', '__').rsplit('.', 1)[0]}__t{k}"
                img = out / "images" / split / f"{stem}.png"
                cv2.imwrite(str(img), gray[y1:y2, x1:x2])
                lines, classes = [], set()
                for i, (bx1, by1, bx2, by2) in boxes_in_tile([g["box_xyxy"] for g in gt], win):
                    tw, th = x2 - x1, y2 - y1
                    classes.add(CLASS_NAMES[gt[i]["class_id"]])
                    lines.append(f"{gt[i]['class_id']} {(bx1 + bx2) / 2 / tw:.6f} {(by1 + by2) / 2 / th:.6f} "
                                 f"{(bx2 - bx1) / tw:.6f} {(by2 - by1) / th:.6f}")
                (out / "labels" / split / f"{stem}.txt").write_text("".join(l + "\n" for l in sorted(set(lines))))
                repeat = max([factors.get(c, 1) for c in classes], default=1) if split == "train" else 1
                listing += [str(img)] * repeat
                n_tiles += 1
                empty += not lines
        (out / f"{split}.txt").write_text("".join(f + "\n" for f in listing))
        summary[split] = {"radiographs": len(gts), "tiles": n_tiles, "empty_tiles": empty,
                          "list_length": len(listing)}
    (out / "data.yaml").write_text(
        f"path: {out}\ntrain: train.txt\nval: val.txt\n"
        "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASS_NAMES)))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
