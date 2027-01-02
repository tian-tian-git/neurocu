from __future__ import annotations

import math
from typing import Any

import numpy as np

__all__ = ["color_mask", "measure_bar_fill", "read_bars", "diff_bar_fills"]


def _to_float(value: Any, message: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(message) from exc


def _validate_target_color(target_color: Any) -> tuple[float, float, float]:
    if isinstance(target_color, (str, bytes)):
        raise ValueError("target_color must be a length-3 numeric sequence")
    try:
        values = list(target_color)
    except TypeError as exc:
        raise ValueError("target_color must be a length-3 numeric sequence") from exc
    if len(values) != 3:
        raise ValueError("target_color must have exactly 3 channels")
    out: list[float] = []
    for v in values:
        if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
            raise ValueError("target_color channels must be numeric")
        fv = _to_float(v, "target_color channels must be numeric")
        if not math.isfinite(fv) or fv < 0.0 or fv > 255.0:
            raise ValueError("target_color channels must be in [0, 255]")
        out.append(fv)
    return (out[0], out[1], out[2])


def color_mask(roi: np.ndarray, target_color, color_tol: float = 35.0) -> np.ndarray:
    """Return a boolean (H, W) mask of pixels within Chebyshev ``color_tol`` of RGB."""
    arr = np.asarray(roi)
    if arr.ndim != 3 or arr.shape[2] not in (3, 4):
        raise ValueError("roi must have shape (H, W, 3) or (H, W, 4)")
    h, w = arr.shape[0], arr.shape[1]
    if h < 1 or w < 1:
        raise ValueError("roi height and width must be >= 1")
    if arr.dtype.kind not in ("b", "i", "u", "f"):
        raise ValueError("roi must contain real numeric pixel values")
    tc = _validate_target_color(target_color)
    tol = _to_float(color_tol, "color_tol must be finite and >= 0")
    if not math.isfinite(tol) or tol < 0.0:
        raise ValueError("color_tol must be finite and >= 0")
    diff = np.max(
        np.abs(arr[..., :3].astype(np.float64) - np.array(tc, dtype=np.float64)),
        axis=-1,
    )
    return diff <= tol


def measure_bar_fill(
    roi: np.ndarray,
    *,
    target_color,
    color_tol: float = 35.0,
    axis: str = "horizontal",
    col_row_threshold: float = 0.5,
) -> dict:
    """Measure the filled fraction of a horizontal or bottom-up vertical bar."""
    if axis not in ("horizontal", "vertical"):
        raise ValueError("axis must be 'horizontal' or 'vertical'")
    threshold = _to_float(col_row_threshold, "col_row_threshold must be in (0, 1]")
    if not (0.0 < threshold <= 1.0):
        raise ValueError("col_row_threshold must be in (0, 1]")

    mask = color_mask(roi, target_color, color_tol)
    h, w = mask.shape

    if axis == "horizontal":
        col_frac = mask.mean(axis=0)
        active_cols = col_frac >= threshold
        cnt = int(np.count_nonzero(active_cols))
        if cnt == 0:
            fill_ratio = 0.0
            active_span = (0, 0)
        else:
            fill_ratio = min(1.0, cnt / float(w))
            first = int(np.argmax(active_cols))
            last = int(w - 1 - np.argmax(active_cols[::-1])) + 1
            active_span = (first, last)
        active_count = cnt
        _ = active_span
    else:
        row_frac = mask.mean(axis=1)
        active_rows = row_frac >= threshold
        row_count = int(np.count_nonzero(active_rows))
        if row_count == 0:
            fill_ratio = 0.0
        else:
            topmost_active = int(np.argmax(active_rows))
            fill_ratio = min(1.0, (h - topmost_active) / float(h))
        active_count = row_count

    return {
        "fill_ratio": round(float(fill_ratio), 4),
        "axis": axis,
        "width": int(w),
        "height": int(h),
        "pixel_count": int(np.count_nonzero(mask)),
        "active_count": int(active_count),
    }


def read_bars(
    frame: np.ndarray,
    bars: list[dict],
    *,
    default_color=(70, 225, 95),
    color_tol: float = 35.0,
) -> list[dict]:
    """Read named bar boxes from a frame, safely clipping boxes to image bounds."""
    arr = np.asarray(frame)
    if arr.ndim != 3 or arr.shape[2] not in (3, 4):
        raise ValueError("frame must have shape (H, W, 3) or (H, W, 4)")
    if arr.dtype.kind not in ("b", "i", "u", "f"):
        raise ValueError("frame must contain real numeric pixel values")
    height, width = int(arr.shape[0]), int(arr.shape[1])
    results: list[dict] = []

    for b in bars:
        if not isinstance(b, dict):
            results.append({
                "name": "",
                "ok": False,
                "clipped": True,
                "fill_ratio": None,
                "reason": "invalid_entry",
            })
            continue
        name = b.get("name", "")
        if "box" not in b or b["box"] is None:
            results.append({
                "name": name,
                "ok": False,
                "clipped": True,
                "fill_ratio": None,
                "reason": "missing_box",
            })
            continue

        try:
            raw_x, raw_y, raw_w, raw_h = b["box"]
            bx = int(round(raw_x))
            by = int(round(raw_y))
            bw = int(round(raw_w))
            bh = int(round(raw_h))
        except Exception:
            results.append({
                "name": name,
                "ok": False,
                "clipped": True,
                "fill_ratio": None,
                "reason": "invalid_box",
            })
            continue

        if bw <= 0 or bh <= 0:
            results.append({
                "name": name,
                "ok": False,
                "clipped": True,
                "fill_ratio": None,
                "reason": "non_positive_box",
            })
            continue

        ix0 = max(0, bx)
        iy0 = max(0, by)
        ix1 = min(width, bx + bw)
        iy1 = min(height, by + bh)
        if ix1 <= ix0 or iy1 <= iy0:
            results.append({
                "name": name,
                "ok": False,
                "clipped": True,
                "fill_ratio": None,
                "box_used": (0, 0, 0, 0),
                "reason": "outside_frame",
            })
            continue

        bar_color = b.get("color")
        if bar_color is None or (not isinstance(bar_color, np.ndarray) and not bar_color):
            bar_color = default_color
        roi = arr[iy0:iy1, ix0:ix1]
        m = measure_bar_fill(
            roi,
            target_color=bar_color,
            color_tol=color_tol,
            axis=b.get("axis", "horizontal"),
        )
        results.append({
            "name": name,
            "ok": True,
            "clipped": (ix0 != bx or iy0 != by or ix1 != bx + bw or iy1 != by + bh),
            "box_used": (ix0, iy0, ix1 - ix0, iy1 - iy0),
            "fill_ratio": m["fill_ratio"],
            "active_count": m["active_count"],
        })
    return results


def diff_bar_fills(
    prev_fills: list[dict],
    next_fills: list[dict],
    *,
    threshold: float = 0.02,
) -> list[dict]:
    """Compare bar fills by name between two reads.

    Only names present in both lists with ok=True (default True when omitted) and
    non-None fill_ratio are compared. Duplicate names in ``next_fills`` resolve to
    the FIRST entry with that name; duplicate names in ``prev_fills`` are processed
    only at their FIRST occurrence. Output order follows first appearance in
    ``prev_fills``. Names unique to either side are ignored.
    """
    thresh = _to_float(threshold, "threshold must be finite and >= 0")
    if not math.isfinite(thresh) or thresh < 0.0:
        raise ValueError("threshold must be finite and >= 0")

    next_index: dict[Any, dict] = {}
    for item in next_fills:
        key = item.get("name")
        if key not in next_index:
            next_index[key] = item

    seen: set[Any] = set()
    changes: list[dict] = []
    for prev in prev_fills:
        name = prev.get("name")
        if name in seen:
            continue
        seen.add(name)
        nxt = next_index.get(name)
        if nxt is None:
            continue
        if not prev.get("ok", True) or not nxt.get("ok", True):
            continue
        before_raw = prev.get("fill_ratio")
        after_raw = nxt.get("fill_ratio")
        if before_raw is None or after_raw is None:
            continue
        before = _to_float(before_raw, "fill_ratio must be numeric")
        after = _to_float(after_raw, "fill_ratio must be numeric")
        if not math.isfinite(before) or not math.isfinite(after):
            continue
        delta = after - before
        if abs(delta) > 1e-12 and abs(delta) + 1e-12 >= thresh:
            changes.append({
                "name": name,
                "before": round(before, 4),
                "after": round(after, 4),
                "delta": round(after - before, 4),
                "direction": "up" if delta > 0 else "down",
            })
    return changes
