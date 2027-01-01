"""自包含中央凹图像增强纯函数（拷贝自前序验证算法，无任何跨目录运行时 import）。"""
from __future__ import annotations

import math
from typing import Sequence, Tuple

import numpy as np
from PIL import Image, ImageOps

RoiBox = Tuple[int, int, int, int]


def _as_gray(img: Image.Image) -> Image.Image:
    return img if img.mode == "L" else img.convert("L")


def crop_and_upscale(img: Image.Image, roi_box: Sequence[float], factor: float = 2.5) -> Image.Image:
    f = float(factor)
    if f <= 0:
        raise ValueError("factor must be positive")
    x, y, w, h = (int(round(v)) for v in roi_box[:4])
    x, y = max(0, min(x, img.width - 1)), max(0, min(y, img.height - 1))
    w, h = max(1, min(w, img.width - x)), max(1, min(h, img.height - y))
    cropped = img.crop((x, y, x + w, y + h))
    return cropped.resize((max(1, int(round(w * f))), max(1, int(round(h * f)))),
                          Image.Resampling.LANCZOS)


def crop_geometry(img_size: Tuple[int, int], roi_box: Sequence[float],
                  out_size: Tuple[int, int]) -> Tuple[int, int, float, float]:
    x, y, w, h = (int(round(v)) for v in roi_box[:4])
    x, y = max(0, min(x, img_size[0] - 1)), max(0, min(y, img_size[1] - 1))
    w, h = max(1, min(w, img_size[0] - x)), max(1, min(h, img_size[1] - y))
    return x, y, float(out_size[0]) / float(w), float(out_size[1]) / float(h)


def auto_contrast_stretch(img: Image.Image, low_pct: float = 1.0, high_pct: float = 99.0) -> Image.Image:
    arr = np.asarray(_as_gray(img), dtype=np.float32)
    if arr.size == 0:
        return _as_gray(img)
    lo, hi = float(np.percentile(arr, low_pct)), float(np.percentile(arr, high_pct))
    if hi - lo <= 1e-6:
        return Image.fromarray(arr.astype(np.uint8), mode="L")
    return Image.fromarray(np.clip((arr - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8), mode="L")


def mean_brightness(img: Image.Image) -> float:
    arr = np.asarray(_as_gray(img), dtype=np.float32)
    return float(arr.mean()) if arr.size else 0.0


def is_dark_background(img: Image.Image, dark_thresh: float = 110.0) -> bool:
    return mean_brightness(img) < float(dark_thresh)


def adaptive_invert_if_dark(img: Image.Image, dark_thresh: float = 110.0) -> Image.Image:
    return ImageOps.invert(_as_gray(img)) if is_dark_background(img, dark_thresh) else _as_gray(img)


def otsu_threshold(arr: np.ndarray) -> int:
    gray = np.asarray(arr, dtype=np.uint8).ravel()
    if gray.size == 0:
        return 127
    hist = np.bincount(gray, minlength=256).astype(np.float64)
    total = float(hist.sum())
    if total <= 0 or np.count_nonzero(hist) <= 1:
        return 127
    levels = np.arange(256, dtype=np.float64)
    w0 = np.cumsum(hist[:-1])
    w1 = total - w0
    sum_all = float(np.dot(levels, hist))
    sum0 = np.cumsum(levels * hist)[:-1]
    valid = (w0 > 0) & (w1 > 0)
    if not np.any(valid):
        return 127
    mu0 = sum0[valid] / w0[valid]
    mu1 = (sum_all - sum0[valid]) / w1[valid]
    between = w0[valid] * w1[valid] * (mu0 - mu1) ** 2
    best_val = float(between.max())
    tied = np.flatnonzero(valid)[np.isclose(between, best_val)]
    return int(round((float(tied[0]) + float(tied[-1])) / 2.0))


def otsu_binarize(img: Image.Image) -> Image.Image:
    gray = np.asarray(_as_gray(img), dtype=np.uint8)
    t = otsu_threshold(gray)
    return Image.fromarray(np.where(gray > t, 255, 0).astype(np.uint8), mode="L")


def roi_from_point_approx(center: Sequence[float], img_size: Tuple[int, int],
                          roi_size: Tuple[int, int] = (240, 160)) -> RoiBox:
    cx, cy = float(center[0]), float(center[1])
    rw, rh = min(int(roi_size[0]), img_size[0]), min(int(roi_size[1]), img_size[1])
    return (max(0, min(int(round(cx - rw / 2.0)), img_size[0] - rw)),
            max(0, min(int(round(cy - rh / 2.0)), img_size[1] - rh)), rw, rh)


def grid_attention_points(img_size: Tuple[int, int], cols: int = 4,
                          rows: int = 3) -> list[Tuple[float, float]]:
    if cols <= 0 or rows <= 0:
        raise ValueError("cols and rows must be positive")
    w, h = img_size
    return [((c + 0.5) * w / cols, (r + 0.5) * h / rows)
            for r in range(rows) for c in range(cols)]


def map_local_bbox_to_origin(local_box: Sequence[float], roi_box: Sequence[float],
                             out_size: Tuple[int, int], img_size: Tuple[int, int]) -> RoiBox:
    ox, oy, fx, fy = crop_geometry(img_size, roi_box, out_size)
    x1, y1, x2, y2 = (float(v) for v in local_box[:4])
    ix1, iy1 = int(math.floor(ox + x1 / fx)), int(math.floor(oy + y1 / fy))
    ix2, iy2 = int(math.ceil(ox + x2 / fx)), int(math.ceil(oy + y2 / fy))
    return ix1, iy1, max(0, ix2 - ix1), max(0, iy2 - iy1)
