"""Parsers for the DENTEX annotation formats. Originals are never modified."""
import json
import unicodedata
from pathlib import Path

LICENSE = "CC BY-NC-SA 4.0"
SUBSETS = {
    # key: (annotation file, image directory), relative to datasets/raw/dentex
    "train_disease": ("training_data/training_data/quadrant-enumeration-disease/train_quadrant_enumeration_disease.json",
                      "training_data/training_data/quadrant-enumeration-disease/xrays"),
    "train_enumeration": ("training_data/training_data/quadrant_enumeration/train_quadrant_enumeration.json",
                          "training_data/training_data/quadrant_enumeration/xrays"),
    "train_quadrant": ("training_data/training_data/quadrant/train_quadrant.json",
                       "training_data/training_data/quadrant/xrays"),
    "official_val": ("validation_triple.json",
                     "validation_data/validation_data/quadrant_enumeration_disease/xrays"),
}
TEST_IMAGES = "test_data/disease/input"
TEST_LABELS = "test_data/disease/label"

# Category *names* are used, never ids: ids differ between the DENTEX files.
DISEASE = {"Caries": "caries", "Deep Caries": "deep_caries",
           "Periapical Lesion": "periapical_lesion", "Impacted": "impacted"}
# Official test labels are Turkish clinical codes with no documented mapping.
# The first three are literal translations; "kanal" (root canal) is only a
# PROXY for deep caries and is always reported separately.
TEST_TERMS = {"çürük": "caries", "gömülü": "impacted", "lezyon": "periapical_lesion",
              "kanal": "deep_caries_proxy"}


def _row(image, subset, quadrant, tooth, pathology, raw, box, polygon, source):
    return {
        "image_id": f"{subset}/{image}", "file_name": image, "subset": subset,
        "dataset": "DENTEX", "patient_id": "", "modality": "panoramic",
        "quadrant": quadrant, "tooth_number": tooth,
        "fdi": quadrant * 10 + tooth if quadrant and tooth else "",
        "pathology": pathology, "raw_label": raw,
        "x1": box[0], "y1": box[1], "x2": box[2], "y2": box[3],
        "polygon": json.dumps(polygon), "mask": "",
        "box_semantics": "whole abnormal tooth" if pathology else "anatomy",
        "annotation_source": source, "license": LICENSE,
        "diagnostic_confirmation": "not reported",
    }


def load_coco(root: Path, subset: str):
    """Returns (image records, annotation rows) for one COCO-style subset."""
    ann_file, img_dir = SUBSETS[subset]
    d = json.loads((root / ann_file).read_text())
    names = {k: {c["id"]: c["name"] for c in d.get(k, [])}
             for k in ("categories", "categories_1", "categories_2", "categories_3")}
    images = {im["id"]: im for im in d["images"]}
    rows = []
    for a in d["annotations"]:
        im = images[a["image_id"]]
        quadrant = tooth = 0
        pathology = raw = ""
        if "category_id_1" in a:
            quadrant = int(names["categories_1"][a["category_id_1"]])
        elif "category_id" in a:
            quadrant = int(names["categories"][a["category_id"]])
        if "category_id_2" in a:
            tooth = int(names["categories_2"][a["category_id_2"]])
        if "category_id_3" in a:
            raw = names["categories_3"][a["category_id_3"]]
            pathology = DISEASE[raw]
        x, y, w, h = a["bbox"]
        seg = a.get("segmentation") or []
        polygon = [[float(v) for v in part] for part in seg] if isinstance(seg, list) else []
        rows.append(_row(im["file_name"], subset, quadrant, tooth, pathology, raw,
                         [x, y, x + w, y + h], polygon, ann_file))
    records = [{"image_id": f"{subset}/{im['file_name']}", "file_name": im["file_name"],
                "subset": subset, "path": str(root / img_dir / im["file_name"]),
                "declared_width": im["width"], "declared_height": im["height"]}
               for im in d["images"]]
    return records, rows


def load_official_test(root: Path):
    records, rows = [], []
    for f in sorted((root / TEST_LABELS).glob("*.json")):
        d = json.loads(f.read_text())
        name = f.stem + ".png"
        records.append({"image_id": f"official_test/{name}", "file_name": name,
                        "subset": "official_test", "path": str(root / TEST_IMAGES / name),
                        "declared_width": d["imageWidth"], "declared_height": d["imageHeight"]})
        for s in d["shapes"]:
            raw = unicodedata.normalize("NFC", s["label"])
            parts = raw.split("-")
            fdi = parts[-1]
            quadrant, tooth = (int(fdi[0]), int(fdi[1])) if fdi.isdigit() and len(fdi) == 2 else (0, 0)
            xs, ys = [p[0] for p in s["points"]], [p[1] for p in s["points"]]
            rows.append(_row(name, "official_test", quadrant, tooth, TEST_TERMS.get(parts[1], ""), raw,
                             [min(xs), min(ys), max(xs), max(ys)],
                             [[float(v) for p in s["points"] for v in p]], f"{TEST_LABELS}/{f.name}"))
    return records, rows


def load_all(root):
    root = Path(root)
    records, rows = [], []
    for subset in SUBSETS:
        if (root / SUBSETS[subset][0]).exists():
            r, a = load_coco(root, subset)
            records += r
            rows += a
    if (root / TEST_LABELS).exists():
        r, a = load_official_test(root)
        records += r
        rows += a
    return records, rows
