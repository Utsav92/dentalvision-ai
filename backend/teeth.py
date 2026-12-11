"""32-class FDI tooth instance segmentation (PyTorch only; no Core ML export yet).

Never call this with test-time augmentation: a horizontal flip swaps tooth numbers.
"""
from pathlib import Path

import numpy as np

from backend.charting import FDI


class ToothSegmenter:
    def __init__(self, weights, device="mps", imgsz=960):
        if not Path(weights).exists():
            raise FileNotFoundError(f"tooth segmentation weights not found: {weights}")
        from ultralytics import YOLO
        self.model, self.device, self.imgsz = YOLO(str(weights)), device, imgsz

    def predict(self, gray: np.ndarray, conf: float = 0.25, iou: float = 0.5):
        r = self.model.predict(np.repeat(gray[..., None], 3, axis=2), imgsz=self.imgsz, conf=conf,
                               iou=iou, agnostic_nms=True, retina_masks=True, device=self.device,
                               verbose=False)[0]
        if r.masks is None:
            return []
        return [{"fdi": FDI[int(c)], "confidence": float(s),
                 "box_xyxy": [round(float(v), 1) for v in b],
                 "polygon": np.asarray(p).round(1).tolist()}
                for c, s, b, p in zip(r.boxes.cls.cpu(), r.boxes.conf.cpu(),
                                      r.boxes.xyxy.cpu(), r.masks.xy)]
