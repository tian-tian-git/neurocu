"""预注意显著性快速定位（纯本地 numpy 实现，零模型，可选 cv2 加速但绝不硬依赖）。"""
from __future__ import annotations

import math
import re

import numpy as np

from neurocu.contracts import BBox, Point, UIElement

_INTERACTIVE_CT = {
    "button", "edit", "combobox", "checkbox", "menuitem", "tabitem", "listitem",
    "hyperlink", "radiobutton", "splitbutton", "treeitem", "slider", "spinner",
    "scrollbar", "progressbar", "dataitem", "custom",
}
_CONTEXT_CT = {"pane", "window", "text", "statictext", "group", "titlebar", "statusbar", "image", "header"}


def _ct_norm(ct: str) -> str:
    s = (ct or "").strip().lower()
    if s.endswith("control"):
        s = s[:-7]
    return s


def _to_gray(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 3:
        a = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    return a


def _sobel_mag(gray: np.ndarray) -> np.ndarray:
    g = np.pad(gray.astype(np.float32), 1, mode="edge")
    gx = (g[:-2, 2:] + 2.0 * g[1:-1, 2:] + g[2:, 2:]) - (g[:-2, :-2] + 2.0 * g[1:-1, :-2] + g[2:, :-2])
    gy = (g[2:, :-2] + 2.0 * g[2:, 1:-1] + g[2:, 2:]) - (g[:-2, :-2] + 2.0 * g[:-2, 1:-1] + g[:-2, 2:])
    return np.hypot(gx, gy)


def score_change_saliency(diff_mask_gray: np.ndarray, block: int = 16) -> np.ndarray:
    """返回块级显著性热度图（shape=(ceil(H/block), ceil(W/block))，值域 0..1 浮点）。"""
    block = max(1, int(block))
    diff = _to_gray(diff_mask_gray)
    h, w = diff.shape
    if h == 0 or w == 0:
        return np.zeros((0, 0), dtype=np.float32)
    grad = _sobel_mag(diff)
    edge_density = (grad > 40.0).astype(np.float32)

    nby, nbx = (h + block - 1) // block, (w + block - 1) // block
    ph, pw = nby * block, nbx * block

    def pool(arr2d: np.ndarray) -> np.ndarray:
        padded = np.zeros((ph, pw), dtype=np.float32)
        padded[:h, :w] = arr2d
        return padded.reshape(nby, block, nbx, block).mean(axis=(1, 3))

    mean_diff = pool(np.clip(diff, 0, 255)) / 255.0
    mean_edge = pool(edge_density)
    mean_grad = np.clip(pool(grad) / 128.0, 0.0, 1.0)

    raw = 0.55 * mean_edge + 0.30 * mean_grad + 0.15 * mean_diff
    mx = float(raw.max())
    if mx > 1e-8:
        raw = raw / mx
    return raw.astype(np.float32)


def top_salient_rois(
    arr_rgb: np.ndarray,
    base_rois: list[BBox],
    max_rois: int = 3,
    min_gap_ratio: float = 0.08,
) -> list[BBox]:
    """按局部显著性得分 + NMS 空间去重挑选最值得中央凹细看的 ≤max_rois 个区域。"""
    if max_rois <= 0 or not base_rois:
        return []
    gray = _to_gray(arr_rgb)
    h, w = gray.shape
    if h == 0 or w == 0:
        return list(base_rois[:max_rois])
    sal = _sobel_mag(gray)

    scored: list[tuple[float, int, BBox]] = []
    for i, b in enumerate(base_rois):
        x0, y0 = max(0, int(b.x)), max(0, int(b.y))
        x1, y1 = min(w, int(b.x2)), min(h, int(b.y2))
        if x1 <= x0 or y1 <= y0:
            continue
        patch = sal[y0:y1, x0:x1]
        score = float(patch.mean()) + 0.25 * float(np.percentile(patch, 90))
        scored.append((score, -i, b))
    scored.sort(key=lambda t: (-t[0], -t[1]))

    kept: list[BBox] = []
    ratio = max(0.0, float(min_gap_ratio))
    for _, _, b in scored:
        too_close = False
        for k in kept:
            # NMS：重叠 IoU>0.3 或小框被大面积覆盖即去重
            min_a = max(1, min(b.area, k.area))
            if b.iou(k) > 0.30 or b.intersection_area(k) / float(min_a) > 0.5:
                too_close = True
                break
            # 最小间距约束：两框外沿间距 < min_gap_ratio * 参考框尺寸时视为同一关注区域
            dx = max(0.0, max(float(b.x - k.x2), float(k.x - b.x2)))
            dy = max(0.0, max(float(b.y - k.y2), float(k.y - b.y2)))
            gap = math.hypot(dx, dy)
            ref_size = max(1.0, min(max(b.w, b.h), max(k.w, k.h)))
            if gap < ratio * ref_size:
                too_close = True
                break
        if not too_close:
            kept.append(b)
            if len(kept) >= max_rois:
                break
    return kept


def _name_pattern_key(el: UIElement) -> tuple[str, str]:
    ct = _ct_norm(el.control_type)
    nm = (el.name or "").strip().lower()
    nm = re.sub(r"\s+", " ", nm)
    if not nm.isdigit():
        nm = re.sub(r"\d+", "#", nm)
    return (ct, nm)


def _query_score(el: UIElement, query_text: str) -> float:
    q = (query_text or "").strip().lower()
    if not q:
        return 0.0
    nm = (el.name or "").lower()
    aid = (el.automation_id or "").lower()
    score = 0.0
    if q in nm:
        score += 30.0
        if nm.strip() == q:
            score += 8.0
    if q in aid:
        score += 12.0
    tokens = re.findall(r"[a-z0-9_]+|[\u4e00-\u9fff]+", q)
    for tok in tokens:
        if not tok:
            continue
        if tok in nm:
            score += 12.0 if len(tok) > 1 else 5.0
        elif tok in aid:
            score += 6.0
        if any("\u4e00" <= ch <= "\u9fff" for ch in tok) and len(tok) >= 3:
            for j in range(len(tok) - 1):
                if tok[j:j + 2] in nm:
                    score += 3.0
    return score


def rank_ui_candidates(
    elements: list[UIElement],
    query_text: str = "",
    prev_click_pt: Point | None = None,
    max_k: int = 40,
) -> list[UIElement]:
    """可交互控件优先 + 查询词加分 + 同名模式抽样（≤3）+ 上下文标签保留。"""
    if max_k <= 0:
        return []
    interactive: list[tuple[float, int, UIElement]] = []
    context: list[tuple[float, int, UIElement]] = []
    for idx, el in enumerate(elements):
        if el.is_offscreen:
            continue
        ct = _ct_norm(el.control_type)
        if ct in _INTERACTIVE_CT:
            s = 20.0
        elif ct in _CONTEXT_CT:
            s = 4.0 if (el.name or "").strip() else 1.0
        else:
            s = 12.0
        s += _query_score(el, query_text)
        if not el.is_enabled:
            s = s * 0.3 - 5.0
        if prev_click_pt is not None:
            dist = math.hypot(el.bbox.cx - prev_click_pt.x, el.bbox.cy - prev_click_pt.y)
            s += 6.0 * math.exp(-dist / 220.0)
        item = (s, -idx, el)
        if ct in _CONTEXT_CT:
            context.append(item)
        else:
            interactive.append(item)

    interactive.sort(key=lambda t: (-t[0], -t[1]))
    context.sort(key=lambda t: (-t[0], -t[1]))

    ctx_picked: list[UIElement] = []
    if context and max_k >= 2:
        ctx_budget = min(4, max(1, max_k // 8))
        ctx_counts: dict[tuple[str, str], int] = {}
        for _, _, el in context:
            key = _name_pattern_key(el)
            if ctx_counts.get(key, 0) >= 2:
                continue
            ctx_counts[key] = ctx_counts.get(key, 0) + 1
            ctx_picked.append(el)
            if len(ctx_picked) >= ctx_budget:
                break

    counts: dict[tuple[str, str], int] = {}
    picked: list[UIElement] = []
    int_budget = max_k - len(ctx_picked)
    for _, _, el in interactive:
        key = _name_pattern_key(el)
        if counts.get(key, 0) >= 3:
            continue
        counts[key] = counts.get(key, 0) + 1
        picked.append(el)
        if len(picked) >= int_budget:
            break

    picked.extend(ctx_picked)
    return picked[:max_k]
