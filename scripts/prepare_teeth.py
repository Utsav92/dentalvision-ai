#!/usr/bin/env python3
"""YOLO segmentation dataset for 32 FDI tooth classes from the DENTEX enumeration subset.

Partitions follow the pathology detector's: an enumeration radiograph that duplicates a
detector val / test / official-test image gets that partition, so neither stage ever
trains on the other's evaluation data. Everything else is train.

Horizontal flip must be disabled when training on this data (it would swap FDI sides).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.prepare_yolo import clusters  # noqa: E402

FDI = [q * 10 + t for q in (1, 2, 3, 4) for t in range(1, 9)]
PRIORITY = ["official_test", "test", "val"]  # strictest first


def assign(enum_ids, partitions, pairs, official_val=()):
    """{enumeration image_id: train | val | test}."""
    group = clusters(sorted(set(enum_ids) | set(partitions) | {i for p in pairs for i in p}), pairs)
    members = {}
    for i, g in group.items():
        members.setdefault(g, set()).add(partitions.get(i) or ("val" if i in official_val else None))
    out = {}
    for i in enum_ids:
        found = next((p for p in PRIORITY if p in members[group[i]]), "train")
        out[i] = "test" if found == "official_test" else found
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifests", default="manifests")
    ap.add_argument("--out", default="datasets/processed/teeth_seg")
    a = ap.parse_args()
    man, out = Path(a.manifests), Path(a.out).resolve()
    images = pd.read_csv(man / "images.csv").set_index("image_id")
    ann = pd.read_csv(man / "annotations.csv")
    dup = pd.read_csv(man / "near_duplicates.csv")
    partitions = json.loads((man / "partitions.json").read_text())
    enum = ann[ann.subset == "train_enumeration"]
    part = assign(sorted(enum.image_id.unique()), partitions, list(zip(dup.a, dup.b)),
                  set(images[images.subset == "official_val"].index))

    listing = {"train": [], "val": [], "test": []}
    repeated = 0
    for image_id, g in enum.groupby("image_id"):
        p, m = part[image_id], images.loc[image_id]
        stem = image_id.replace("/", "__").rsplit(".", 1)[0]
        img, lab = out / "images" / p / f"{stem}.png", out / "labels" / p / f"{stem}.txt"
        img.parent.mkdir(parents=True, exist_ok=True)
        lab.parent.mkdir(parents=True, exist_ok=True)
        img.unlink(missing_ok=True)
        img.symlink_to(Path(m.path).resolve())
        repeated += int(g.fdi.duplicated().sum())
        lines = []
        for r in g.itertuples():
            poly = max(json.loads(r.polygon), key=len)  # largest part
            pts = np.clip(np.array(poly, float).reshape(-1, 2) / [m.width, m.height], 0, 1)
            lines.append(f"{FDI.index(int(r.fdi))} " + " ".join(f"{v:.6f}" for v in pts.ravel()))
        lab.write_text("".join(l + "\n" for l in lines))
        listing[p].append(str(img))

    for p, files in listing.items():
        (out / f"{p}.txt").write_text("".join(f + "\n" for f in sorted(files)))
    (out / "data.yaml").write_text(
        f"path: {out}\ntrain: train.txt\nval: val.txt\ntest: test.txt\n"
        "names:\n" + "".join(f"  {i}: '{n}'\n" for i, n in enumerate(FDI)))
    summary = {"radiographs": {p: len(v) for p, v in listing.items()},
               "teeth": int(len(enum)),
               "repeated_tooth_number_annotations_kept": repeated}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
