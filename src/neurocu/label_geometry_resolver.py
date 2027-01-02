# -*- coding: utf-8 -*-
"""文本标签锚定 + 几何就近的可选目标解析回退（纯函数、纯标准库、零真实输入）。

坐标单位
--------
``UIElement.bbox`` 是 ``neurocu.contracts.BBox(x, y, w, h)``，单位为**屏幕物理像素**
（左上角 ``x, y``，宽高 ``w, h``；右边缘 ``x2 = x + w``，下边缘 ``y2 = y + h``）。
``ocr_tokens`` 的 bbox 也按同一**像素坐标系**解释（支持 ``BBox``、带 ``x/y/w/h``
属性的对象或 ``[x, y, w, h]`` 四元序列）。

向后兼容
--------
本模块不修改 ``neurocu.cognition.resolver.resolve_target_in_elements`` 的任何逻辑与签名，
也不改动任何 ``__init__.py`` 导出。路径 A 直接调用现有解析器并原样透传命中结果。
"""
from __future__ import annotations

import math
import re
from typing import Any, Callable, Iterable, Optional

from neurocu.cognition.resolver import TargetResolution, resolve_target_in_elements
from neurocu.cognition.router import INTERACTIVE_CONTROL_TYPES
from neurocu.contracts import BBox, Point, TargetRef, UIElement

#: 路径 B 命中的置信度（按空间关系档位固定，便于测试精确核对）。
REL_CONFIDENCE = {0: 0.85, 1: 0.75, 2: 0.70}
#: 路径 C 盲像素兜底的低置信度（默认关闭）。
POINT_FALLBACK_CONFIDENCE = 0.30

_WS_RE = re.compile(r"\s+")


def _norm_label(text: Any) -> str:
    """去全部空白并做大小写折叠。"""
    return _WS_RE.sub("", str(text or "")).casefold()


def _label_matches(query_norm: str, token_text: Any) -> bool:
    """规范化后相等，或互相包含且长度比 >= 0.5（排除无关长段落）。"""
    t = _norm_label(token_text)
    if not query_norm or not t:
        return False
    if t == query_norm:
        return True
    if query_norm in t or t in query_norm:
        return min(len(query_norm), len(t)) / max(len(query_norm), len(t)) >= 0.5
    return False


def _half_up_int(v: float) -> int:
    """对称四舍五入（half-up），与项目其它坐标换算口径一致。"""
    return math.floor(v + 0.5) if v >= 0 else math.ceil(v - 0.5)


def _coerce_bbox(raw: Any) -> Optional[BBox]:
    if raw is None:
        return None
    if isinstance(raw, BBox):
        raw = (raw.x, raw.y, raw.w, raw.h)
    elif all(hasattr(raw, a) for a in ("x", "y", "w", "h")):
        raw = (raw.x, raw.y, raw.w, raw.h)
    elif isinstance(raw, dict):
        if not all(k in raw for k in ("x", "y", "w", "h")):
            return None
        raw = (raw["x"], raw["y"], raw["w"], raw["h"])
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    if any(isinstance(v, (bool, str, bytes, bytearray)) for v in raw):
        return None
    try:
        x, y, w, h = (float(v) for v in raw)
    except (TypeError, ValueError, OverflowError):
        return None
    if not all(math.isfinite(v) for v in (x, y, w, h)):
        return None
    if w <= 0 or h <= 0:
        return None
    ix, iy = _half_up_int(x), _half_up_int(y)
    iw, ih = _half_up_int(w), _half_up_int(h)
    if iw <= 0 or ih <= 0:
        return None
    return BBox(ix, iy, iw, ih)


def _extract_ocr_token(token: Any) -> tuple[str, Optional[BBox]]:
    """兼容 ``(text, bbox)`` 元组、带 ``.text/.bbox`` 属性对象或 dict。"""
    if isinstance(token, dict):
        return str(token.get("text") or ""), _coerce_bbox(token.get("bbox"))
    if isinstance(token, (list, tuple)) and len(token) >= 2:
        return str(token[0] or ""), _coerce_bbox(token[1])
    text = getattr(token, "text", None)
    bbox = getattr(token, "bbox", None)
    if text is not None or bbox is not None:
        return str(text or ""), _coerce_bbox(bbox)
    return "", None


def _base_control_type(control_type: Any) -> str:
    ct = str(control_type or "").strip().lower()
    if ct.endswith("control"):
        ct = ct[:-len("control")]
    return ct


def _is_interactive_candidate(el: Any) -> bool:
    if el is None or getattr(el, "is_offscreen", False) or not getattr(el, "is_enabled", True):
        return False
    return _base_control_type(getattr(el, "control_type", "")) in INTERACTIVE_CONTROL_TYPES


def _is_valid_candidate_bbox(box: Any) -> bool:
    """候选几何框必须是有限数值且宽高为正，防止 NaN/负尺寸污染排序。"""
    if box is None:
        return False
    try:
        vals = (box.x, box.y, box.w, box.h)
    except (AttributeError, TypeError):
        return False
    if any(isinstance(v, (bool, str, bytes, bytearray)) for v in vals):
        return False
    try:
        fx, fy, fw, fh = (float(v) for v in vals)
    except (TypeError, ValueError, OverflowError):
        return False
    if not all(math.isfinite(v) for v in (fx, fy, fw, fh)):
        return False
    return fw > 0.0 and fh > 0.0


def _rel_score(label_box: BBox, cand_box: BBox) -> int:
    """空间关系优先级：0=内嵌/重叠，1=控件在标签右侧同排，2=控件在标签下方，9=其它方位。"""
    L, C = label_box, cand_box
    if L.contains(C.cx, C.cy) or C.contains(L.cx, L.cy) or L.iou(C) > 0.3:
        return 0
    if C.x >= L.x2 - 8 and abs(C.cy - L.cy) <= max(L.h, 24):
        return 1
    if abs(C.cx - L.cx) <= max(L.w, C.w, 60) and C.y >= L.y2 - 8:
        return 2
    return 9


def resolve_with_label_geometry(
    target_text: str,
    elements: list[UIElement],
    ocr_tokens: Optional[Iterable[Any]] = None,
    *,
    max_distance_px: float = 240.0,
    allow_point_fallback: bool = False,
    existing_resolver: Optional[Callable[[TargetRef, list[UIElement]], TargetResolution]] = None,
) -> TargetResolution:
    """按名称优先、标签几何兜底解析 ``target_text``。

    参数：
        target_text: 目标文本（如 ``"保存"``），非空字符串。
        elements: 当前快照 ``UIElement`` 列表，bbox 为屏幕像素。
        ocr_tokens: 可选 OCR token 列表（``(text, bbox)`` 或带 ``.text/.bbox`` 属性对象）。
        max_distance_px: 标签中心到候选中心允许的最大欧氏距离（像素）。
        allow_point_fallback: 默认 ``False``；仅显式为 ``True`` 且无 UIA 可交互候选时
            才给出标签框内右缘的低置信坐标建议（``element=None``）。
        existing_resolver: 可选自定义解析器 ``(TargetRef, list[UIElement]) -> TargetResolution``；
            未提供时使用项目现有 ``resolve_target_in_elements``。

    返回：
        与现有解析器完全一致的 ``neurocu.cognition.resolver.TargetResolution``。
        路径 B 命中时 ``reason="label_geometry"``，``element`` 为 ``elements`` 中的原对象。
    """
    if not isinstance(target_text, str) or not target_text.strip():
        return TargetResolution(found=False, reason="empty_query_rejected")

    els = list(elements or [])
    ref = TargetRef.by_name(target_text.strip())
    resolver = existing_resolver if existing_resolver is not None else resolve_target_in_elements
    direct = resolver(ref, els)
    if direct is not None and direct.found:
        return direct

    query_norm = _norm_label(target_text)
    anchors: list[BBox] = []
    for tok in ocr_tokens or []:
        text, box = _extract_ocr_token(tok)
        if box is not None and _label_matches(query_norm, text):
            anchors.append(box)

    if not anchors:
        return TargetResolution(found=False, reason="label_geometry_no_anchor")

    if isinstance(max_distance_px, bool):
        raise ValueError("max_distance_px 不能是布尔值")
    if isinstance(max_distance_px, (str, bytes, bytearray)):
        raise ValueError(f"max_distance_px 必须是有限非负数，当前为 {max_distance_px!r}")
    try:
        max_dist = float(max_distance_px)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"max_distance_px 必须是有限非负数，当前为 {max_distance_px!r}") from None
    if not math.isfinite(max_dist) or max_dist < 0.0:
        raise ValueError(f"max_distance_px 必须是有限非负数，当前为 {max_distance_px!r}")
    best: Optional[tuple[float, int, UIElement, int]] = None
    has_interactive = False
    for idx, el in enumerate(els):
        if not _is_interactive_candidate(el):
            continue
        has_interactive = True
        c_box: BBox = el.bbox
        if not _is_valid_candidate_bbox(c_box):
            continue
        for l_box in anchors:
            rel = _rel_score(l_box, c_box)
            if rel == 9:
                continue
            dist = math.hypot(c_box.cx - l_box.cx, c_box.cy - l_box.cy)
            if not math.isfinite(dist) or dist > max_dist:
                continue
            score = rel * 1000.0 + dist
            key = (score, idx)
            if best is None or key < (best[0], best[1]):
                best = (score, idx, el, rel)

    if best is not None:
        chosen = best[2]
        return TargetResolution(
            found=True, point=chosen.center(), bbox=chosen.bbox, element=chosen,
            confidence=REL_CONFIDENCE[best[3]], ambiguous=False,
            candidates=[chosen], reason="label_geometry",
        )

    if allow_point_fallback and not has_interactive:
        L = anchors[0]
        px = float(L.x2 - 4) if L.w >= 8 else float(L.cx)
        py = float(L.cy)
        return TargetResolution(
            found=True, point=Point(px, py), bbox=L, element=None,
            confidence=POINT_FALLBACK_CONFIDENCE, ambiguous=False,
            candidates=[], reason="label_geometry_point_fallback",
        )

    return TargetResolution(found=False, reason="label_geometry_no_candidate")
