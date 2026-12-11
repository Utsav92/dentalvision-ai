"""Radiograph loading and geometry shared by training, evaluation and inference.

One implementation of letterboxing and box mapping is used everywhere, so the
PyTorch and Core ML engines see identical pixels.
"""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

PAD_VALUE = 114
DICOM_SUFFIXES = {".dcm", ".dicom"}


def _to_uint8(a: np.ndarray, lo: float, hi: float) -> np.ndarray:
    a = (a.astype(np.float32) - lo) / max(hi - lo, 1e-6)
    return (np.clip(a, 0, 1) * 255).round().astype(np.uint8)


def load_dicom(path) -> np.ndarray:
    import pydicom
    from pydicom.pixels import apply_modality_lut, apply_voi_lut

    ds = pydicom.dcmread(path)
    a = ds.pixel_array
    if a.ndim == 3 and a.shape[-1] == 3:
        a = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    if a.ndim != 2:
        raise ValueError(f"expected a single 2D radiograph, got shape {a.shape}")
    a = apply_voi_lut(apply_modality_lut(a, ds), ds).astype(np.float32)
    lo, hi = np.percentile(a, [0.5, 99.5])
    out = _to_uint8(a, lo, hi)
    if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
        out = 255 - out
    return out


def load_gray(path) -> np.ndarray:
    """PNG / JPEG / TIFF / DICOM -> uint8 grayscale, original resolution."""
    path = Path(path)
    if path.suffix.lower() in DICOM_SUFFIXES:
        return load_dicom(path)
    with Image.open(path) as im:
        if im.mode in ("I;16", "I", "F", "I;16B"):
            a = np.asarray(im, dtype=np.float32)
            lo, hi = np.percentile(a, [0.5, 99.5])
            return _to_uint8(a, lo, hi)
        return np.asarray(im.convert("L"))


def clahe(gray: np.ndarray, clip: float = 2.0, grid: int = 8) -> np.ndarray:
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid)).apply(gray)


@dataclass(frozen=True)
class Letterbox:
    scale: float
    pad_x: int
    pad_y: int
    orig_w: int
    orig_h: int

    def to_original(self, boxes: np.ndarray) -> np.ndarray:
        """xyxy in network-input pixels -> xyxy in original radiograph pixels."""
        b = np.asarray(boxes, dtype=np.float32).copy().reshape(-1, 4)
        b[:, [0, 2]] = np.clip((b[:, [0, 2]] - self.pad_x) / self.scale, 0, self.orig_w)
        b[:, [1, 3]] = np.clip((b[:, [1, 3]] - self.pad_y) / self.scale, 0, self.orig_h)
        return b


def letterbox(gray: np.ndarray, size: int):
    """Aspect-preserving resize to size x size with grey padding."""
    h, w = gray.shape[:2]
    scale = min(size / h, size / w)
    nw, nh = round(w * scale), round(h * scale)
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(gray, (nw, nh), interpolation=interp)
    pad_x, pad_y = (size - nw) // 2, (size - nh) // 2
    canvas = np.full((size, size), PAD_VALUE, np.uint8)
    canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized
    return canvas, Letterbox(scale, pad_x, pad_y, w, h)


def quality_report(gray: np.ndarray) -> dict:
    """Simple, uncalibrated image-quality indicators (not a validated QA model)."""
    small = cv2.resize(gray, (1024, max(1, round(1024 * gray.shape[0] / gray.shape[1]))),
                       interpolation=cv2.INTER_AREA)
    return {
        "width": int(gray.shape[1]),
        "height": int(gray.shape[0]),
        "mean": float(small.mean()),
        "contrast_p95_p5": float(np.percentile(small, 95) - np.percentile(small, 5)),
        "sharpness_laplacian_var": float(cv2.Laplacian(small, cv2.CV_64F).var()),
        "saturated_fraction": float((small >= 250).mean()),
        "black_fraction": float((small <= 5).mean()),
        "aspect_ratio": float(gray.shape[1] / gray.shape[0]),
    }
