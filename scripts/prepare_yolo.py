#!/usr/bin/env python3
"""Leakage-controlled partitions and YOLO-format export.

Partitions (grouped by near-duplicate cluster):
  train / val / test   from the officially four-class labelled radiographs
                       (train_disease; official_val always goes to val)
  official_test        the 250 DENTEX test images, secondary evaluation only
Train images near-duplicating any evaluation image are dropped.
Oversampling of rare classes is applied to train only, after splitting.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.detector import CLASS_NAMES  # noqa: E402

RARITY = ["periapical_lesion", "deep_caries", "impacted", "caries"]


def clusters(ids, pairs):
    parent = {i: i for i in ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in pairs:
        if a in parent and b in parent:
            parent[find(a)] = find(b)
    return {i: find(i) for i in ids}


def split(images, ann, pairs, seed, val_extra, test_frac):
    """Returns {image_id: partition}."""
    annotated = set(ann[ann.pathology.isin(CLASS_NAMES)].image_id)
    usable = images[images.ok & images.image_id.isin(annotated)]
    pool = usable[usable.subset.isin(["train_disease", "official_val"])]
    official_test = images[images.ok & (images.subset == "official_test")]
    group = clusters(list(pool.image_id) + list(official_test.image_id), pairs)

    part = {i: "official_test" for i in official_test.image_id}
    taken = {group[i]: "official_test" for i in official_test.image_id}
    for i in pool[pool.subset == "official_val"].image_id:
        if taken.get(group[i]) != "official_test":
            taken[group[i]] = "val"

    # stratify free clusters by their rarest class
    labels = ann[ann.pathology.isin(CLASS_NAMES)].groupby("image_id").pathology.agg(set)
    free = {}
    for i in pool.image_id:
        if group[i] not in taken:
            free.setdefault(group[i], set()).update(labels[i])
    rng = np.random.default_rng(seed)
    n_train_disease = int((pool.subset == "train_disease").sum())
    for rare in RARITY:
        keys = sorted(g for g, s in free.items() if next(r for r in RARITY if r in s) == rare)
        rng.shuffle(keys)
        n_test = round(len(keys) * test_frac)
        n_val = round(len(keys) * val_extra / max(n_train_disease, 1))
        for k, g in enumerate(keys):
            taken[g] = "test" if k < n_test else "val" if k < n_test + n_val else "train"
    for i, row in zip(pool.image_id, pool.itertuples()):
        p = taken[group[i]]
        if p == "official_test":
            continue  # near-duplicate of the official test: drop from the pool
        if row.subset == "official_val" and p != "val":
            continue
        part[i] = p
    return part


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifests", default="manifests")
    ap.add_argument("--out", default="datasets/processed/yolo4")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-extra", type=int, default=50)
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--oversample", default="periapical_lesion=3,deep_caries=2",
                    help="train-only repeat factors, '' to disable")
    a = ap.parse_args()

    man, out = Path(a.manifests), Path(a.out).resolve()
    images = pd.read_csv(man / "images.csv")
    ann = pd.read_csv(man / "annotations.csv")
    dup = pd.read_csv(man / "near_duplicates.csv")
    part = split(images, ann, list(zip(dup.a, dup.b)), a.seed, a.val_extra, a.test_frac)

    factors = dict((k, int(v)) for k, v in (x.split("=") for x in a.oversample.split(",") if x))
    four = ann[ann.pathology.isin(CLASS_NAMES)]
    by_image = {k: g for k, g in four.groupby("image_id")}
    listing = {p: [] for p in ("train", "val", "test", "official_test")}
    meta = images.set_index("image_id")
    for image_id, p in sorted(part.items()):
        m = meta.loc[image_id]
        stem = image_id.replace("/", "__").rsplit(".", 1)[0]
        img = out / "images" / p / f"{stem}.png"
        lab = out / "labels" / p / f"{stem}.txt"
        img.parent.mkdir(parents=True, exist_ok=True)
        lab.parent.mkdir(parents=True, exist_ok=True)
        img.unlink(missing_ok=True)
        img.symlink_to(Path(m.path).resolve())
        g = by_image.get(image_id)
        lines, classes = set(), set()
        if g is not None:
            for r in g.itertuples():
                W, H = m.width, m.height
                x1, x2 = np.clip([r.x1, r.x2], 0, W)
                y1, y2 = np.clip([r.y1, r.y2], 0, H)
                if x2 <= x1 or y2 <= y1:
                    continue
                classes.add(r.pathology)
                lines.add(f"{CLASS_NAMES.index(r.pathology)} {(x1 + x2) / 2 / W:.6f} "
                          f"{(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
        lab.write_text("".join(l + "\n" for l in sorted(lines)))
        repeat = max([factors.get(c, 1) for c in classes], default=1) if p == "train" else 1
        listing[p] += [str(img)] * repeat

    for p, files in listing.items():
        (out / f"{p}.txt").write_text("".join(f + "\n" for f in files))
    (out / "data.yaml").write_text(
        f"path: {out}\ntrain: train.txt\nval: val.txt\ntest: test.txt\n"
        "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASS_NAMES)))
    (man / "partitions.json").write_text(json.dumps(part, indent=1, sort_keys=True))

    # leakage audit on the result
    cross = [(x, y) for x, y in zip(dup.a, dup.b)
             if x in part and y in part and part[x] != part[y]]
    audit = {
        "seed": a.seed, "oversample": factors,
        "radiographs": pd.Series(part).value_counts().to_dict(),
        "train_list_length_after_oversampling": len(listing["train"]),
        "near_duplicate_pairs_across_partitions": len(cross),
        "md5_shared_across_partitions": int(
            meta.loc[list(part)].assign(p=pd.Series(part)).groupby("md5").p.nunique().gt(1).sum()),
        "boxes": {p: four[four.image_id.map(part) == p].pathology.value_counts().to_dict()
                  for p in listing},
    }
    (man / "leakage_audit.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))
    if audit["near_duplicate_pairs_across_partitions"] or audit["md5_shared_across_partitions"]:
        sys.exit("leakage detected")


if __name__ == "__main__":
    main()
