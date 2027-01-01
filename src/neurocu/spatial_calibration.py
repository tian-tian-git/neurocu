# -*- coding: utf-8 -*-
"""跨帧 OCR 与 UIA 像素坐标平移偏差自校准（纯函数、纯标准库、零真实输入）。

数据结构
--------
校准结果用 ``@dataclass(frozen=True)`` 表示（``OffsetTransform``），不可变且可读取字段。
坐标单位统一为**屏幕物理像素**：``uia_xy ≈ ocr_xy + (dx, dy)``。
本模块只做纯平移估计与 token 坐标副本平移，不修改任何输入对象，
也不改动 ``label_geometry_resolver`` / ``resolver`` 的任何既有逻辑。
"""
from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional

from neurocu.cognition.resolver import TargetResolution
from neurocu.contracts import TargetRef, UIElement
from neurocu.label_geometry_resolver import _extract_ocr_token, resolve_with_label_geometry


@dataclass(frozen=True)
class OffsetTransform:
    """OCR → UIA 物理像素平移变换；``applied=False`` 时严格恒等。"""

    dx: float
    dy: float
    applied: bool
    inliers: int
    total_anchors: int
    reason: str

    def to_uia_point(self, x: float, y: float) -> tuple[float, float]:
        if self.applied:
            return (x + self.dx, y + self.dy)
        return (x, y)


def _coerce_xy(raw: Any) -> Optional[tuple[float, float]]:
    if isinstance(raw, (str, bytes)) or not isinstance(raw, (tuple, list)) or len(raw) != 2:
        return None
    vals = []
    for v in raw:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return None
        fv = float(v)
        if not math.isfinite(fv):
            return None
        vals.append(fv)
    return (vals[0], vals[1])


def _coerce_anchor_item(item: Any) -> Optional[tuple[float, float]]:
    if not isinstance(item, (tuple, list)) or len(item) != 2:
        return None
    uia = _coerce_xy(item[0])
    ocr = _coerce_xy(item[1])
    if uia is None or ocr is None:
        return None
    return (uia[0] - ocr[0], uia[1] - ocr[1])


def _config_number(value: Any, name: str, *, maximum: Optional[float] = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} 必须是有限数值，当前为 {value!r}")
    fv = float(value)
    if not math.isfinite(fv) or fv < 0.0:
        raise ValueError(f"{name} 必须是有限非负数值，当前为 {value!r}")
    if maximum is not None and fv > maximum:
        raise ValueError(f"{name} 必须在 [0, {maximum}] 内，当前为 {value!r}")
    return fv


def estimate_offset_transform(
    anchor_pairs: Iterable[Any],
    *,
    min_anchors: int = 2,
    max_offset_px: float = 80.0,
    tolerance_px: float = 10.0,
    min_inlier_ratio: float = 0.5,
) -> OffsetTransform:
    """投票选候选偏移 + 内点中位数精修；不可靠校准一律回退恒等变换。"""
    if isinstance(min_anchors, bool) or not isinstance(min_anchors, int) or min_anchors < 1:
        raise ValueError(f"min_anchors 必须是 >= 1 的整数，当前为 {min_anchors!r}")
    max_off = _config_number(max_offset_px, "max_offset_px")
    tol = _config_number(tolerance_px, "tolerance_px")
    ratio_min = _config_number(min_inlier_ratio, "min_inlier_ratio", maximum=1.0)
    offsets: list[tuple[float, float]] = []
    for item in anchor_pairs or ():
        off = _coerce_anchor_item(item)
        if off is not None:
            offsets.append(off)

    n = len(offsets)
    if n < min_anchors:
        return OffsetTransform(0.0, 0.0, False, 0, n, "too_few_anchors")

    best_key: Optional[tuple[int, float, int]] = None
    best_off: Optional[tuple[float, float]] = None
    for i, (ox, oy) in enumerate(offsets):
        mag = math.hypot(ox, oy)
        if mag > max_off:
            continue
        cnt = sum(1 for dx, dy in offsets if abs(dx - ox) <= tol and abs(dy - oy) <= tol)
        key = (-cnt, mag, i)
        if best_key is None or key < best_key:
            best_key = key
            best_off = (ox, oy)

    if best_off is None:
        return OffsetTransform(0.0, 0.0, False, 0, n, "offset_exceeds_limit")

    cand_dx, cand_dy = best_off
    cluster = [(dx, dy) for dx, dy in offsets if abs(dx - cand_dx) <= tol and abs(dy - cand_dy) <= tol]
    med_dx = float(statistics.median(d for d, _ in cluster))
    med_dy = float(statistics.median(e for _, e in cluster))
    inliers = sum(1 for dx, dy in offsets if abs(dx - med_dx) <= tol and abs(dy - med_dy) <= tol)
    ratio = inliers / n
    mag = math.hypot(med_dx, med_dy)

    if mag > max_off:
        return OffsetTransform(0.0, 0.0, False, inliers, n, "offset_exceeds_limit")
    if mag < 1.0:
        return OffsetTransform(0.0, 0.0, False, inliers, n, "negligible_offset")
    if inliers < min_anchors or ratio < ratio_min:
        return OffsetTransform(0.0, 0.0, False, inliers, n, "low_inlier_ratio")
    return OffsetTransform(med_dx, med_dy, True, inliers, n, "ok")


def _norm_name(text: Any) -> str:
    return "".join(str(text or "").split()).casefold()


def collect_name_anchors(
    elements: Iterable[UIElement],
    ocr_tokens: Iterable[Any],
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """提取规范化名称在 UIA 与 OCR 两边都恰好出现 1 次且长度 >=2 的锚点。"""
    uia_counts: dict[str, int] = {}
    uia_centers: dict[str, tuple[float, float]] = {}
    for el in elements or ():
        name = getattr(el, "name", None)
        box = getattr(el, "bbox", None)
        if not name or box is None:
            continue
        norm = _norm_name(name)
        if not norm:
            continue
        uia_counts[norm] = uia_counts.get(norm, 0) + 1
        uia_centers[norm] = (float(box.cx), float(box.cy))

    ocr_counts: dict[str, int] = {}
    ocr_centers: dict[str, tuple[float, float]] = {}
    for tok in ocr_tokens or ():
        text, box = _extract_ocr_token(tok)
        if box is None or not text:
            continue
        norm = _norm_name(text)
        if not norm:
            continue
        ocr_counts[norm] = ocr_counts.get(norm, 0) + 1
        ocr_centers[norm] = (float(box.cx), float(box.cy))

    common = sorted(
        name for name, cnt in uia_counts.items()
        if cnt == 1 and ocr_counts.get(name, 0) == 1 and len(name) >= 2
    )
    return [(uia_centers[name], ocr_centers[name]) for name in common[:20]]


def auto_calibrate(elements: Iterable[UIElement], ocr_tokens: Iterable[Any], max_offset_px: float = 80.0) -> OffsetTransform:
    """单独查询当前快照的自动平移校准参数。"""
    anchors = collect_name_anchors(elements, ocr_tokens)
    return estimate_offset_transform(anchors, max_offset_px=max_offset_px)


def resolve_with_auto_calibration(
    target_text: str,
    elements: list[UIElement],
    ocr_tokens: Optional[Iterable[Any]] = None,
    *,
    max_offset_px: float = 80.0,
    max_distance_px: float = 240.0,
    allow_point_fallback: bool = False,
    existing_resolver: Optional[Callable[[TargetRef, list[UIElement]], TargetResolution]] = None,
) -> TargetResolution:
    """先自动估计 OCR→UIA 平移并生成校准 token 副本，再调 ``resolve_with_label_geometry``。"""
    tokens = list(ocr_tokens) if ocr_tokens is not None else []
    if not tokens:
        return resolve_with_label_geometry(
            target_text, elements, None,
            max_distance_px=max_distance_px,
            allow_point_fallback=allow_point_fallback,
            existing_resolver=existing_resolver,
        )

    tf = auto_calibrate(elements, tokens, max_offset_px=max_offset_px)
    calibrated: Iterable[Any] = tokens
    if tf.applied:
        shifted = []
        for tok in tokens:
            text, box = _extract_ocr_token(tok)
            if box is not None:
                shifted.append((text, [box.x + tf.dx, box.y + tf.dy, box.w, box.h]))
        calibrated = shifted

    return resolve_with_label_geometry(
        target_text, elements, calibrated,
        max_distance_px=max_distance_px,
        allow_point_fallback=allow_point_fallback,
        existing_resolver=existing_resolver,
    )
