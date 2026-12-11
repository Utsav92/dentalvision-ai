#!/usr/bin/env python3
"""Export a trained detector to Core ML ML Program packages (FP32, FP16, 8-bit palette)."""
import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from backend.detector import CLASS_NAMES  # noqa: E402

VARIANTS = {"fp32": ("DentalDetector_fp32", None), "fp16": ("DentalDetector", 16),
            "pal8": ("DentalDetector_pal8", 8)}


def size_mb(path: Path) -> float:
    return round(sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e6, 2)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--out", default="checkpoints/coreml")
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    a = ap.parse_args()
    from ultralytics import YOLO

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    made = {}
    for v in a.variants:
        name, quantize = VARIANTS[v]
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / f"{name}.pt"
            shutil.copy(a.weights, src)
            produced = Path(YOLO(str(src)).export(format="coreml", imgsz=a.imgsz, nms=False,
                                                  quantize=quantize))
            dest = out / f"{name}.mlpackage"
            shutil.rmtree(dest, ignore_errors=True)
            shutil.move(produced, dest)
        made[v] = {"file": dest.name, "size_mb": size_mb(dest)}
        print(v, made[v], flush=True)

    n_anchors = sum((a.imgsz // s) ** 2 for s in (8, 16, 32))
    spec = {
        "source_weights": str(a.weights), "format": "ML Program", "variants": made,
        "input": {"name": "image", "type": "image", "size": [a.imgsz, a.imgsz], "color": "RGB "
                  "(grayscale radiograph repeated to 3 channels)", "normalisation": "pixel / 255 inside the model"},
        "preprocessing": "aspect-preserving resize, centred letterbox, pad value 114 "
                         "(preprocessing/image_io.py:letterbox)",
        "output": {"shape": [1, 4 + len(CLASS_NAMES), n_anchors],
                   "boxes": "rows 0-3: cx, cy, w, h in network-input pixels",
                   "scores": "rows 4+: per-class sigmoid scores"},
        "classes": dict(enumerate(CLASS_NAMES)),
        "postprocessing": "in Python (backend/detector.py:postprocess): confidence filter, per-class NMS "
                          "IoU 0.5, then inverse letterbox to original pixels",
        "box_semantics": "encloses the whole abnormal tooth, not the lesion",
    }
    (out / "DentalDetector.json").write_text(json.dumps(spec, indent=2))


if __name__ == "__main__":
    main()
