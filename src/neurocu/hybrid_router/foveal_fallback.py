"""Tier 3 中央凹细看：局部严格唯一裁决 + 放大/反相/Otsu 变体 + 精确坐标逆映射。

候选 ROI 只来自整屏粗 OCR 词框邻域与均匀网格注意点，**绝不接收 ground truth bbox**。
``search`` 返回的 ``bbox`` 统一为**原图像素坐标** ``[x1, y1, x2, y2]``（xyxy 顺序）。
"""
from __future__ import annotations

import difflib
import hashlib
import io
import math
import time
from typing import Optional, Sequence

from PIL import Image

from .enhance import (
    adaptive_invert_if_dark,
    auto_contrast_stretch,
    crop_and_upscale,
    grid_attention_points,
    is_dark_background,
    map_local_bbox_to_origin,
    otsu_binarize,
    roi_from_point_approx,
)
from .ocr_provider import OcrProvider
from .types import OcrResult, Rect, normalize_for_match


def find_strict_matches(query: str, ocr_result: OcrResult) -> list[dict]:
    """返回 OCR 结果中所有「整行归一化文本与 query 完全相等」的不同位置匹配（按阅读序排序）。

    按 IoU > 0.5 合并重复行框，避免同一按钮被 OCR 重复出框时误判为多义。
    坐标为输入 ``ocr_result`` 所在的像素坐标系（``bbox`` 为 ``[x1,y1,x2,y2]``）。
    """
    q = normalize_for_match(query)
    if not q or ocr_result is None:
        return []
    out: list[dict] = []
    for line in (ocr_result.lines or []):
        words = list(line.words or [])
        if words:
            s = "".join(normalize_for_match(w.text) for w in words)
            if s != q:
                continue
            u = words[0].bbox
            for w in words[1:]:
                u = u.union(w.bbox)
            confs = [float(w.confidence or 0.0) for w in words]
            conf = max(confs) if any(c > 0 for c in confs) else 0.98
            matched_text = " ".join(w.text for w in words)
        else:
            if normalize_for_match(line.text or "") != q:
                continue
            u = line.bbox
            conf = 0.98
            matched_text = line.text
        item = {
            "bbox": u.as_xyxy(),
            "matched_text": matched_text,
            "confidence": round(min(1.0, max(0.0, conf)), 4),
        }
        u_rect = u
        if any(u_rect.iou(Rect.from_xyxy(*prev["bbox"])) > 0.5 for prev in out):
            continue
        out.append(item)
    out.sort(key=lambda m: (m["bbox"][1], m["bbox"][0]))
    return out


def resolve_strict_unique(
    query: str,
    ocr_result: OcrResult,
    near_point: Optional[Sequence[float]] = None,
    min_confidence: float = 0.0,
) -> tuple[Optional[dict], str]:
    """返回 ``(hit_or_None, status)``，status ∈ {unique, near_point, miss, ambiguous}。

    多个不同位置的精确匹配时，只有 ``near_point``（与 OCR 同坐标系）能把最近者
    与次近者显著拉开（d1*2 < d2）才返回，否则返回 ambiguous，绝不盲点第一个。
    """
    matches = [m for m in find_strict_matches(query, ocr_result)
               if m["confidence"] >= float(min_confidence)]
    if not matches:
        return None, "miss"
    if len(matches) == 1:
        return matches[0], "unique"
    if near_point is not None and len(near_point) == 2:
        px, py = float(near_point[0]), float(near_point[1])
        ranked = sorted(matches, key=lambda m: (
            ((m["bbox"][0] + m["bbox"][2]) / 2.0 - px) ** 2
            + ((m["bbox"][1] + m["bbox"][3]) / 2.0 - py) ** 2
        ))
        c0, c1 = ranked[0]["bbox"], ranked[1]["bbox"]
        d1 = ((c0[0] + c0[2]) / 2.0 - px) ** 2 + ((c0[1] + c0[3]) / 2.0 - py) ** 2
        d2 = ((c1[0] + c1[2]) / 2.0 - px) ** 2 + ((c1[1] + c1[3]) / 2.0 - py) ** 2
        if d1 * 2.0 < d2:
            return ranked[0], "near_point"
    return None, "ambiguous"


def strict_match_in_ocr(query: str, ocr_result: OcrResult) -> Optional[dict]:
    """返回阅读序第一个整行精确匹配（无匹配为 None）。

    路由器与中央凹执行器内部使用 ``resolve_strict_unique`` 保证多义不盲点；
    本函数保留给需要「是否存在精确匹配」单值查询的兼容调用。
    """
    matches = find_strict_matches(query, ocr_result)
    return matches[0] if matches else None


def _roi_iou(a: Sequence[int], b: Sequence[int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def build_roi_candidates(
    coarse_result: OcrResult,
    img_size: tuple[int, int],
    max_rois: int = 12,
    grid_cols: int = 4,
    grid_rows: int = 3,
    query: Optional[str] = None,
) -> list[tuple[int, int, int, int]]:
    """生成中央凹候选 ROI（图像像素坐标）：query 模糊候选邻域优先 → 粗扫词框邻域 → 均匀网格。

    只使用粗 OCR 文本与 query 文本的相似度排序，不读取任何 GT 坐标。
    """
    iw, ih = img_size
    rois: list[tuple[int, int, int, int]] = []
    word_centers = []

    # 模糊候选邻域：按粗 OCR 行与 query 的文本相似度排序，最像 query 的候选行/词优先凝视
    q_norm = normalize_for_match(query or "")
    if q_norm:
        scored_lines = []
        for ln in (coarse_result.lines or []):
            s = normalize_for_match(ln.text or "".join(w.text for w in (ln.words or [])))
            if not s:
                continue
            ratio = difflib.SequenceMatcher(None, s, q_norm).ratio()
            if ratio >= 0.2:
                scored_lines.append((-ratio, ln))
        scored_lines.sort(key=lambda x: x[0])
        for _neg_r, ln in scored_lines[:4]:
            b = ln.bbox
            cx, cy = b.cx, b.cy
            word_centers.append((cx, cy))
            roi = roi_from_point_approx(
                (cx, cy), (iw, ih),
                (max(220, min(520, int(round(b.w * 1.8)))), max(110, int(round(b.h * 3.5)))),
            )
            if all(_roi_iou(roi, prev) < 0.85 for prev in rois):
                rois.append(roi)
            if len(rois) >= min(4, max_rois):
                break

    for w in list(coarse_result.words or [])[:8]:
        b = w.bbox
        cx, cy = b.cx, b.cy
        word_centers.append((cx, cy))
        roi = roi_from_point_approx((cx, cy), (iw, ih),
                                    (max(150, int(round(b.w * 3.5))),
                                     max(100, int(round(b.h * 3.5)))))
        if all(_roi_iou(roi, prev) < 0.85 for prev in rois):
            rois.append(roi)
        if len(rois) >= min(4, max_rois):
            break
    cell_w, cell_h = iw / float(grid_cols), ih / float(grid_rows)
    roi_w, roi_h = max(80, int(round(cell_w * 1.16))), max(80, int(round(cell_h * 1.16)))
    grid_pts = grid_attention_points((iw, ih), grid_cols, grid_rows)
    if word_centers:
        grid_pts.sort(key=lambda p: min(math.hypot(p[0] - cx, p[1] - cy)
                                        for cx, cy in word_centers))
    for pt in grid_pts:
        if len(rois) >= max_rois:
            break
        roi = roi_from_point_approx(pt, (iw, ih), (roi_w, roi_h))
        if all(_roi_iou(roi, prev) < 0.85 for prev in rois):
            rois.append(roi)
    return rois[:max_rois]


class FovealFallback:
    """Tier 3 执行器，复用共享 OcrProvider 的 ROI 图像哈希缓存。"""

    def __init__(self, ocr_provider: OcrProvider, max_rois: int = 12,
                 max_variants: int = 3, dark_thresh: float = 110.0) -> None:
        self.ocr_provider = ocr_provider
        self.max_rois = int(max_rois)
        self.max_variants = int(max_variants)
        self.dark_thresh = float(dark_thresh)
        self._plan_cache: dict[tuple[str, str], list[tuple[int, int, int, int]]] = {}

    def _roi_plan(self, png_bytes: bytes, query: str, coarse_result: OcrResult,
                  img_size: tuple[int, int]) -> list[tuple[int, int, int, int]]:
        # 缓存键同时含图像哈希与规范化 query：不同 query 绝不串用对方的候选 ROI 计划
        key = (hashlib.sha256(png_bytes).hexdigest(), normalize_for_match(query))
        if key not in self._plan_cache:
            if len(self._plan_cache) >= 256:
                self._plan_cache.clear()
            self._plan_cache[key] = build_roi_candidates(
                coarse_result, img_size, max_rois=self.max_rois, query=query
            )
        return self._plan_cache[key]

    def search(
        self,
        query: str,
        png_bytes: bytes,
        coarse_result: OcrResult,
        deadline: Optional[float] = None,
        near_point: Optional[Sequence[float]] = None,
    ) -> dict:
        """返回 ``{"found", "bbox"(xyxy原图像素), "matched_text", "confidence", "method", "calls", "budget_stopped"}``。"""
        t0 = time.perf_counter()
        inv0 = self.ocr_provider.stats.get("invocations", 0)
        eng0 = self.ocr_provider.stats.get("calls", 0)

        def _result(found: bool, budget_stopped: bool, **kw) -> dict:
            base = {
                "found": found, "budget_stopped": budget_stopped,
                "calls": self.ocr_provider.stats.get("invocations", 0) - inv0,
                "engine_calls": self.ocr_provider.stats.get("calls", 0) - eng0,
                "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
            }
            base.update(kw)
            return base

        if not normalize_for_match(query):
            return _result(False, False)

        img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
        img_size = (img.width, img.height)
        rois = self._roi_plan(png_bytes, query, coarse_result, img_size)

        for roi in rois:
            up25 = crop_and_upscale(img, roi, 2.5)
            v_first = ("foveal_invert", auto_contrast_stretch(adaptive_invert_if_dark(up25, self.dark_thresh)), up25.size) \
                if is_dark_background(up25, self.dark_thresh) else \
                ("foveal_upscale", auto_contrast_stretch(up25), up25.size)
            v_second = ("foveal_upscale", auto_contrast_stretch(up25), up25.size) \
                if v_first[0] == "foveal_invert" else \
                ("foveal_invert", auto_contrast_stretch(adaptive_invert_if_dark(up25, self.dark_thresh)), up25.size)
            for v_idx in range(min(3, max(0, self.max_variants))):
                if v_idx == 0:
                    method, vimg, out_size = v_first
                elif v_idx == 1:
                    method, vimg, out_size = v_second
                else:
                    up30 = crop_and_upscale(img, roi, 3.0)
                    method, vimg, out_size = "foveal_otsu", otsu_binarize(auto_contrast_stretch(up30)), up30.size
                if deadline is not None and time.perf_counter() >= deadline:
                    return _result(False, True)
                buf = io.BytesIO()
                vimg.save(buf, format="PNG")
                try:
                    roi_result = self.ocr_provider.recognize(buf.getvalue())
                except Exception:
                    continue
                hit, status = resolve_strict_unique(query, roi_result, near_point=near_point)
                if hit is None or status not in ("unique", "near_point"):
                    continue
                bx, by, bw, bh = map_local_bbox_to_origin(hit["bbox"], roi, out_size, img_size)
                return _result(
                    True, False,
                    bbox=[bx, by, bx + bw, by + bh],
                    matched_text=hit["matched_text"],
                    confidence=hit["confidence"],
                    method=method,
                )
        return _result(False, False)
