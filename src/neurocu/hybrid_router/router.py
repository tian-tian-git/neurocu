"""HybridGroundingRouter：UIA 快反射 → 整屏粗 OCR → 按需中央凹细看 三级混合路由。

工程目标：
- Tier 1 UIA 命中时 **OCR 调用次数严格为 0**，毫秒级返回精确控件中心；
- Tier 2 整屏粗 OCR 高置信**唯一**精确命中直接返回（多义绝不盲点）；
- Tier 3 仅在 UIA 未命中/歧义且粗 OCR 未唯一精确命中时启动，受 budget_ms 保护。
"""
from __future__ import annotations

import io
import math
import time
from typing import Any, Optional, Sequence

import numpy as np
from PIL import Image

from .foveal_fallback import FovealFallback, resolve_strict_unique
from .ocr_provider import OcrProvider
from .types import OcrResult, Rect, normalize_for_match
from .uia_provider import UIAProvider, StaticUIAProvider, resolve_unique_uia


def _img_box_to_logical(
    box: Sequence[float],
    render_scale: float,
    screen_offset: Sequence[float],
) -> Rect:
    """原图像素 ``[x1, y1, x2, y2]`` -> 逻辑屏幕 ``Rect``（角点 floor/ceil 外包，无小框塌缩）。"""
    s = float(render_scale)
    if not math.isfinite(s) or s <= 0:
        raise ValueError("render_scale must be positive and finite")
    ox, oy = float(screen_offset[0]), float(screen_offset[1])
    x1 = int(math.floor(ox + float(box[0]) / s))
    y1 = int(math.floor(oy + float(box[1]) / s))
    x2 = int(math.ceil(ox + float(box[2]) / s))
    y2 = int(math.ceil(oy + float(box[3]) / s))
    return Rect(x1, y1, max(1, x2 - x1), max(1, y2 - y1))


def _coarse_box_verified(png_bytes: bytes, box_xyxy: Sequence[float]) -> bool:
    """用原图像素行投影验证粗扫框中心落在真实墨迹带内（零额外 OCR 调用，纯几何校验）。

    WinRT 中文引擎对部分小字/深色/低对比文本返回的 BoundingRect 会整体上下偏移 15~20px；
    这类假框中心落在真实墨迹带之外。校验框中心位于邻近前景行投影带内且与墨迹带有足够重叠，
    未通过则交给 Tier 3 局部放大细看重新定位。
    """
    try:
        img = Image.open(io.BytesIO(png_bytes)).convert("L")
        arr = np.asarray(img, dtype=np.uint8)
    except Exception:
        return False
    H, W = arr.shape
    x1, y1, x2, y2 = (int(round(float(v))) for v in box_xyxy[:4])
    w, h = max(1, x2 - x1), max(1, y2 - y1)
    pad_x = max(6, int(w * 0.15))
    pad_y = min(40, max(10, int(h * 0.8)))
    cx1, cx2 = max(0, x1 - pad_x), min(W, x2 + pad_x)
    cy1, cy2 = max(0, y1 - pad_y), min(H, y2 + pad_y)
    if cx2 <= cx1 or cy2 <= cy1:
        return False
    patch = arr[cy1:cy2, cx1:cx2].astype(np.float32)
    bg_med = float(np.median(patch))
    span = float(np.percentile(patch, 99) - np.percentile(patch, 1))
    fg = np.abs(patch - bg_med) > max(25.0, span * 0.35)
    active = np.where(fg.mean(axis=1) > 0.05)[0]
    if len(active) == 0:
        return False
    iy1, iy2 = cy1 + int(active[0]), cy1 + int(active[-1]) + 1
    cy = (y1 + y2) / 2.0
    ov = max(0, min(y2, iy2) - max(y1, iy1)) / max(1, min(h, max(1, iy2 - iy1)))
    return (iy1 <= cy <= iy2) and (ov >= 0.5)


class HybridGroundingRouter:
    """三级混合视觉定位路由器。"""

    def __init__(
        self,
        uia_provider: Optional[UIAProvider] = None,
        ocr_provider: Optional[OcrProvider] = None,
        budget_ms: float = 1500.0,
        max_rois: int = 12,
        max_variants: int = 3,
        dark_thresh: float = 110.0,
        coarse_min_confidence: float = 0.9,
        ocr_engine: Any = None,
        coarse_verify_pixels: bool = True,
    ) -> None:
        self.uia_provider = uia_provider if uia_provider is not None else StaticUIAProvider([])
        if ocr_provider is None:
            self.ocr_provider = OcrProvider(engine=ocr_engine)
            self._owns_ocr = True
        elif isinstance(ocr_provider, OcrProvider) or hasattr(ocr_provider, "recognize"):
            self.ocr_provider = ocr_provider
            self._owns_ocr = False
        else:
            # 允许直接把带 ocr_png_bytes 的 fake/真实引擎作为 ocr_provider 传入
            self.ocr_provider = OcrProvider(engine=ocr_provider)
            self._owns_ocr = True
        self.budget_ms = float(budget_ms)
        self.foveal = FovealFallback(self.ocr_provider, max_rois=max_rois,
                                     max_variants=max_variants, dark_thresh=dark_thresh)
        self.coarse_min_confidence = float(coarse_min_confidence)
        self.coarse_verify_pixels = bool(coarse_verify_pixels)
        self.stats = {
            "total_queries": 0,
            "tier_counts": {"uia": 0, "ocr_coarse": 0, "foveal": 0, "exhausted": 0},
            "tier_attempts": {"tier1_uia": 0, "tier2_ocr": 0, "tier3_foveal": 0},
            "tier_ms": {"uia": [], "ocr_coarse": [], "foveal": [], "exhausted": []},
            "tier_reasons": {"uia": {}, "ocr_coarse": {}, "foveal": {}, "exhausted": {}},
            "ocr_calls": 0,          # 各 query 真实底层引擎调用次数之和（不含缓存命中）
            "ocr_requests": 0,       # 各 query OCR recognize 请求次数之和（含缓存命中）
            "ocr_cache_hits": 0,
            "budget_stops": 0,
            "uia_errors": 0,
        }

    def _record(self, tier: str, elapsed_ms: float, reason: str,
                ocr_calls: int, ocr_requests: int, ocr_cache_hits: int) -> None:
        self.stats["total_queries"] += 1
        self.stats["tier_counts"][tier] += 1
        self.stats["tier_ms"][tier].append(elapsed_ms)
        bucket = self.stats["tier_reasons"][tier]
        bucket[reason] = bucket.get(reason, 0) + 1
        self.stats["ocr_calls"] += ocr_calls
        self.stats["ocr_requests"] += ocr_requests
        self.stats["ocr_cache_hits"] += ocr_cache_hits

    def ground(
        self,
        query: str,
        *,
        screen_png_bytes: Optional[bytes] = None,
        role_hint: Optional[str] = "Button",
        context: Optional[dict] = None,
    ) -> dict:
        t0 = time.perf_counter()
        ctx = dict(context or {})
        raw_budget = ctx.get("budget_ms")
        budget_ms = self.budget_ms if raw_budget is None else float(raw_budget)
        deadline = t0 + max(0.0, budget_ms) / 1000.0
        render_scale = float(ctx.get("render_scale", 1.0))
        if not math.isfinite(render_scale) or render_scale <= 0:
            raise ValueError("render_scale must be positive and finite")
        screen_offset = tuple(ctx.get("screen_offset", (0, 0)))
        pstats = getattr(self.ocr_provider, "stats", {})
        calls0 = pstats.get("calls", 0)
        inv0 = pstats.get("invocations", 0)
        ch0 = pstats.get("cache_hits", 0)
        self.stats["tier_attempts"]["tier1_uia"] += 1

        def _finish(found: bool, x: int, y: int, bbox: Optional[list[int]],
                    tier: str, confidence: float, reason: str,
                    method: str, matched_text: str) -> dict:
            elapsed = (time.perf_counter() - t0) * 1000.0
            oc = pstats.get("calls", 0) - calls0
            oreq = pstats.get("invocations", 0) - inv0
            och = pstats.get("cache_hits", 0) - ch0
            self._record(tier, elapsed, reason, oc, oreq, och)
            return {
                "found": found, "x": x, "y": y, "bbox": bbox,
                "tier": tier, "confidence": confidence, "reason": reason,
                "method": method, "matched_text": matched_text,
                "ocr_calls": oc, "ocr_requests": oreq, "ocr_cache_hits": och,
                "elapsed_ms": round(elapsed, 3),
            }

        if not normalize_for_match(query):
            return _finish(False, -1, -1, None, "exhausted", 0.0,
                           "empty_query", "none", "")

        # ---------------- Tier 1：UIA 主通道（毫秒级，0 OCR） ----------------
        try:
            nodes = self.uia_provider.get_controls() or []
        except Exception as exc:
            nodes = []
            uia_error = str(exc)
            self.stats["uia_errors"] += 1
        else:
            uia_error = ""
        node, status = resolve_unique_uia(nodes, query, role_hint, ctx)
        uia_reason = "uia_" + status + (("_error:" + uia_error) if uia_error else "")
        if status == "hit" and node is not None:
            valid_bbox = False
            try:
                b = node.bbox
                coords = (b.x, b.y, b.w, b.h)
                numeric = all(
                    isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
                    for v in coords
                )
                valid_bbox = bool(numeric and float(b.w) > 0 and float(b.h) > 0)
            except Exception:  # noqa: BLE001 - 损坏 bbox 不崩溃，降级后续通道
                valid_bbox = False
            if valid_bbox:
                return _finish(True, int(round(b.cx)), int(round(b.cy)), b.as_xyxy(),
                               "uia", 1.0, "uia_exact_unique", "uia", node.name)
            uia_reason = "uia_invalid_bbox"

        # ---------------- 预算与抓屏检查 ----------------
        if time.perf_counter() >= deadline:
            self.stats["budget_stops"] += 1
            return _finish(False, -1, -1, None, "exhausted", 0.0,
                           "budget_exhausted_before_ocr", "none", "")
        if screen_png_bytes is None:
            cb = ctx.get("screenshot_fn")
            if callable(cb):
                try:
                    screen_png_bytes = cb()
                except Exception:
                    screen_png_bytes = None
        if not isinstance(screen_png_bytes, (bytes, bytearray)) or not screen_png_bytes:
            return _finish(False, -1, -1, None, "exhausted", 0.0,
                           uia_reason + "|no_screen_available", "none", "")

        # near_point（逻辑屏幕坐标）换算到原图像素，供 OCR 多义消歧
        near_img = None
        near = ctx.get("near_point")
        if isinstance(near, (list, tuple)) and len(near) == 2:
            near_img = ((float(near[0]) - float(screen_offset[0])) * render_scale,
                        (float(near[1]) - float(screen_offset[1])) * render_scale)

        # ---------------- Tier 2：整屏粗 OCR 严格唯一精确匹配 ----------------
        self.stats["tier_attempts"]["tier2_ocr"] += 1
        tier2_error = ""
        try:
            coarse = self.ocr_provider.recognize(screen_png_bytes, scale=render_scale)
        except Exception as exc:
            coarse = OcrResult()
            tier2_error = str(exc)
        c_hit, c_status = resolve_strict_unique(
            query, coarse, near_point=near_img, min_confidence=self.coarse_min_confidence
        )
        if c_hit is not None and (not self.coarse_verify_pixels or
                                  _coarse_box_verified(bytes(screen_png_bytes), c_hit["bbox"])):
            rect = _img_box_to_logical(c_hit["bbox"], render_scale, screen_offset)
            reason = "ocr_strict_exact" if c_status == "unique" else "ocr_strict_exact_near_point"
            return _finish(True, int(round(rect.cx)), int(round(rect.cy)), rect.as_xyxy(),
                           "ocr_coarse", c_hit["confidence"], reason,
                           "ocr_coarse", c_hit["matched_text"])
        if c_status == "ambiguous":
            # 屏幕上存在多个同名 OCR 精确命中且无 near_point 可消歧：不盲点，直接安全失败
            return _finish(False, -1, -1, None, "exhausted", 0.0,
                           uia_reason + "|ocr_ambiguous_multiple_exact_matches", "none", "")

        # ---------------- Tier 3：中央凹细看兜底 ----------------
        if time.perf_counter() >= deadline:
            self.stats["budget_stops"] += 1
            return _finish(False, -1, -1, None, "exhausted", 0.0,
                           "budget_exhausted_before_foveal", "none", "")
        self.stats["tier_attempts"]["tier3_foveal"] += 1
        try:
            foveal_res = self.foveal.search(query, bytes(screen_png_bytes), coarse,
                                            deadline=deadline, near_point=near_img)
        except Exception as exc:  # noqa: BLE001 - 畸形截屏/解码异常不得逃逸出路由
            return _finish(False, -1, -1, None, "exhausted", 0.0,
                           uia_reason + ("|tier2_error" if tier2_error else "")
                           + f"|foveal_error:{type(exc).__name__}|建议交回慢脑VLM规划或人工",
                           "none", "")
        if foveal_res["found"]:
            rect = _img_box_to_logical(foveal_res["bbox"], render_scale, screen_offset)
            return _finish(True, int(round(rect.cx)), int(round(rect.cy)), rect.as_xyxy(),
                           "foveal", foveal_res["confidence"], "foveal_strict_exact",
                           foveal_res["method"], foveal_res["matched_text"])
        if foveal_res.get("budget_stopped"):
            self.stats["budget_stops"] += 1
            reason = "budget_exhausted_in_foveal"
        else:
            reason = uia_reason + ("|tier2_error" if tier2_error else "") + "|建议交回慢脑VLM规划或人工"
        return _finish(False, -1, -1, None, "exhausted", 0.0, reason, "none", "")

    def close(self) -> None:
        if self._owns_ocr and hasattr(self.ocr_provider, "close"):
            self.ocr_provider.close()

    def __enter__(self) -> "HybridGroundingRouter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
