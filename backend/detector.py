"""Four-class pathology detector with explicit PyTorch and Core ML engines.

There is no fallback between engines: if the requested engine cannot be
loaded, an exception is raised.
"""
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.ops import batched_nms

from preprocessing.image_io import letterbox

CLASS_NAMES = ["caries", "deep_caries", "periapical_lesion", "impacted"]
COREML_UNITS = {"coreml-cpu": "CPU_ONLY", "coreml-cpu-gpu": "CPU_AND_GPU",
                "coreml-cpu-ne": "CPU_AND_NE", "coreml-all": "ALL"}
ENGINES = ["pytorch-cpu", "pytorch-mps", *COREML_UNITS]


def postprocess(raw: np.ndarray, conf: float, iou: float, max_det: int = 300):
    """raw: (1, 4+nc, anchors), boxes cxcywh in input pixels, scores 0..1.

    Per-class NMS, so one box may carry several findings.
    Returns (xyxy, scores, class_ids) in network-input pixels.
    """
    p = torch.from_numpy(np.asarray(raw, dtype=np.float32))[0]
    boxes, scores = p[:4].T, p[4:].T
    i, c = torch.nonzero(scores > conf, as_tuple=True)
    if i.numel() == 0:
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, int)
    b = boxes[i]
    xyxy = torch.cat([b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2], 1)
    s = scores[i, c]
    if s.numel() > 30000:
        top = s.argsort(descending=True)[:30000]
        xyxy, s, c = xyxy[top], s[top], c[top]
    keep = batched_nms(xyxy, s, c, iou)[:max_det]
    return xyxy[keep].numpy(), s[keep].numpy(), c[keep].numpy()


class Detector:
    def __init__(self, engine: str, weights=None, mlpackage=None, imgsz: int = 960):
        if engine not in ENGINES:
            raise ValueError(f"unknown engine {engine!r}; choose from {ENGINES}")
        self.engine, self.imgsz = engine, imgsz
        t0 = time.perf_counter()
        if engine.startswith("pytorch"):
            if not weights or not Path(weights).exists():
                raise FileNotFoundError(f"PyTorch weights not found: {weights}")
            from ultralytics import YOLO
            self.device = engine.split("-")[1]
            model = YOLO(str(weights)).model.float().fuse().eval()
            self.model = model.to(self.device)
        else:
            if not mlpackage or not Path(mlpackage).exists():
                raise FileNotFoundError(f"Core ML package not found: {mlpackage}")
            import coremltools as ct
            self.model = ct.models.MLModel(
                str(mlpackage), compute_units=getattr(ct.ComputeUnit, COREML_UNITS[engine]))
            spec = self.model.get_spec()
            self.input_name = spec.description.input[0].name
            self.output_name = spec.description.output[0].name
            side = spec.description.input[0].type.imageType.width
            if side != imgsz:
                raise ValueError(f"{mlpackage} expects {side}px input, not {imgsz}px")
        self.load_seconds = time.perf_counter() - t0

    def prepare(self, gray: np.ndarray):
        canvas, lb = letterbox(gray, self.imgsz)
        if self.engine.startswith("pytorch"):
            x = torch.from_numpy(canvas.copy()).float().div_(255)
            return x.expand(1, 3, -1, -1).contiguous(), lb
        return Image.fromarray(np.repeat(canvas[..., None], 3, axis=2)), lb

    def forward(self, x) -> np.ndarray:
        """Network forward only; returns a host array (so MPS work is synchronised)."""
        if self.engine.startswith("pytorch"):
            with torch.inference_mode():
                out = self.model(x.to(self.device))
            out = out[0] if isinstance(out, (tuple, list)) else out
            return out.cpu().numpy()
        return self.model.predict({self.input_name: x})[self.output_name]

    def predict(self, gray: np.ndarray, conf: float = 0.25, iou: float = 0.5):
        x, lb = self.prepare(gray)
        xyxy, scores, cls = postprocess(self.forward(x), conf, iou)
        boxes = lb.to_original(xyxy)
        return [{"class_id": int(k), "class": CLASS_NAMES[k], "confidence": float(s),
                 "box_xyxy": [round(float(v), 1) for v in b]}
                for b, s, k in zip(boxes, scores, cls)]
