"""局部模板火控重绑定器（Fire-time 像素级重绑）：局部窗 NCC 匹配 + 多峰歧义拒选 + 上下文过滤 + 禁区防呆。

无 cv2 时使用 FFT 互相关 + 积分图局部方差的纯 numpy NCC；有 cv2 时走 TM_CCOEFF_NORMED 加速。
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from neurocu.contracts import BBox, Point

try:  # 可选加速，绝不硬依赖
    import cv2 as _cv2
except Exception:
    _cv2 = None


@dataclass
class TemplateRebindResult:
    found: bool = False
    point: Point | None = None
    bbox: BBox | None = None
    score: float = 0.0
    ambiguous: bool = False
    candidate_boxes: list[BBox] = field(default_factory=list)
    status: str = "lost"  # "ok" | "lost" | "ambiguous" | "forbidden" | "no_template"
    elapsed_ms: float = 0.0
    reason: str = ""


def _gray_f32(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr)
    if a.ndim == 3:
        return (0.299 * a[..., 0].astype(np.float32) + 0.587 * a[..., 1].astype(np.float32) + 0.114 * a[..., 2].astype(np.float32)).astype(np.float32)
    return a.astype(np.float32)


def _fft_len(n: int) -> int:
    """返回 ≥n 的最小 2/3/5 光滑数（pocketfft 对这类长度走纯基 2/3/5 快速核）。"""
    n = max(1, int(n))
    best = 1
    while best < n:
        best <<= 1
    p2 = 1
    while p2 <= best:
        p3 = p2
        while p3 <= best:
            v = p3
            while v < n:
                v *= 5
            if v <= best:
                best = v
            p3 *= 3
        p2 <<= 1
    return best


def _integral(x: np.ndarray) -> np.ndarray:
    sat = np.zeros((x.shape[0] + 1, x.shape[1] + 1), dtype=np.float64)
    sat[1:, 1:] = np.cumsum(np.cumsum(x, dtype=np.float64, axis=0), axis=1)
    return sat


def _box_sums(sat: np.ndarray, wh: int, ww: int) -> np.ndarray:
    # 滑窗左上角 (0..H-wh, 0..W-ww) 对应的积分图矩形和
    return (
        sat[wh:, ww:]
        - sat[:-wh, ww:]
        - sat[wh:, :-ww]
        + sat[:-wh, :-ww]
    )


def _xywh_clamp_box(b: BBox, w: int, h: int) -> BBox | None:
    if b is None or b.w <= 0 or b.h <= 0:
        return None
    x0 = max(0, int(b.x))
    y0 = max(0, int(b.y))
    x1 = min(w, int(b.x2))
    y1 = min(h, int(b.y2))
    if x1 - x0 < 1 or y1 - y0 < 1:
        return None
    return BBox(x0, y0, x1 - x0, y1 - y0)


def _resize_gray(g: np.ndarray, tw: int, th: int) -> np.ndarray:
    im = Image.fromarray(np.clip(g, 0, 255).astype(np.uint8), mode="L")
    out = im.resize((tw, th), Image.Resampling.BILINEAR)
    return np.asarray(out, dtype=np.float32)


_MAX_STRUCTURAL_RESIDUAL = 0.20


def _structural_residual_nrmse(patch_gray: np.ndarray, tmpl_gray: np.ndarray) -> float | None:
    """零均值/单位方差归一化后的逐像素 NRMSE；退化零方差返回 None 跳过结构过滤。"""
    p = np.asarray(patch_gray, dtype=np.float64)
    t = np.asarray(tmpl_gray, dtype=np.float64)
    if p.shape != t.shape or p.size == 0:
        return None
    p0 = p - float(p.mean())
    t0 = t - float(t.mean())
    ps = float(np.sqrt(np.mean(p0 * p0)))
    ts = float(np.sqrt(np.mean(t0 * t0)))
    if ps < 1e-6 or ts < 1e-6:
        return None
    return float(np.sqrt(np.mean((p0 / ps - t0 / ts) ** 2)))


def _ncc_numpy(search_gray: np.ndarray, tmpl_gray: np.ndarray) -> np.ndarray:
    """纯 numpy NCC：FFT 互相关（零均值模板）+ 积分图求局部能量，O(W*H log W*H)。"""
    h, w = search_gray.shape
    th, tw = tmpl_gray.shape
    if h < th or w < tw:
        return np.zeros((0, 0), dtype=np.float32)
    t = tmpl_gray.astype(np.float64) - float(tmpl_gray.mean())
    tnorm_sq = float(np.sum(t * t))
    s = search_gray.astype(np.float64)
    sat_s = _integral(s)
    sum_s = _box_sums(sat_s, th, tw)
    s_flat_var = _box_sums(_integral(s * s), th, tw) - (sum_s ** 2) / float(th * tw)
    if tnorm_sq < 1e-6:
        # 零方差（纯色）模板退化处理：按局部均值与模板亮度差给分，避免除零
        win_mean = _box_sums(_integral(s), th, tw) / float(th * tw)
        val = np.clip(1.0 - np.abs(win_mean - float(tmpl_gray.mean())) / 128.0, 0.0, 1.0)
        return val.astype(np.float32)

    fy = _fft_len(h + th - 1)
    fx = _fft_len(w + tw - 1)
    # 相关 = 与翻转模板的卷积；卷积有效区左上角偏移 th-1, tw-1
    f_win = np.fft.rfft2(s, s=(fy, fx))
    f_t = np.fft.rfft2(t[::-1, ::-1], s=(fy, fx))
    conv = np.fft.irfft2(f_win * f_t, s=(fy, fx))
    num = conv[th - 1 : h, tw - 1 : w]
    # 尺寸保险（奇偶偏移理论严格为 h-th+1 × w-tw+1）
    out_h, out_w = h - th + 1, w - tw + 1
    num = num[:out_h, :out_w]
    var_sum = np.maximum(s_flat_var[:out_h, :out_w], 0.0)
    denom = np.sqrt(var_sum * tnorm_sq)
    ncc = np.where(denom > 1e-6, num / np.maximum(denom, 1e-6), 0.0)
    return np.clip(ncc, -1.0, 1.0).astype(np.float32)


def ncc_similarity_map(search_rgb_or_gray: np.ndarray, template_rgb_or_gray: np.ndarray, force_numpy: bool = False) -> np.ndarray:
    """公开 NCC 相似度矩阵接口（供一致性测试与调用方直接复用）。"""
    sg = np.asarray(search_rgb_or_gray)
    tg = np.asarray(template_rgb_or_gray)
    sg = _gray_f32(sg) if sg.ndim == 3 else sg.astype(np.float32)
    tg = _gray_f32(tg) if tg.ndim == 3 else tg.astype(np.float32)
    if _cv2 is not None and not force_numpy:
        return _cv2.matchTemplate(sg.astype(np.float32), tg.astype(np.float32), _cv2.TM_CCOEFF_NORMED).astype(np.float32)
    return _ncc_numpy(sg, tg)


def _extract_peaks(score_map: np.ndarray, tw: int, th: int, top_k: int = 16) -> list[tuple[float, int, int]]:
    if score_map.size == 0:
        return []
    work = score_map.astype(np.float64).copy()
    mh, mw = work.shape
    min_dx = max(1, int(round(tw * 0.5)))
    min_dy = max(1, int(round(th * 0.5)))
    peaks: list[tuple[float, int, int]] = []
    for _ in range(top_k):
        idx = int(np.argmax(work))
        r, c = divmod(idx, mw)
        val = float(work[r, c])
        if val <= -1e8:
            break
        peaks.append((val, r, c))
        y0, y1 = max(0, r - min_dy), min(mh, r + min_dy + 1)
        x0, x1 = max(0, c - min_dx), min(mw, c + min_dx + 1)
        work[y0:y1, x0:x1] = -1e9
    peaks.sort(key=lambda p: (-p[0], p[1], p[2]))
    return peaks


class LocalTemplateRebinder:
    def __init__(
        self,
        match_thresh: float = 0.86,
        ambiguity_margin: float = 0.06,
        search_pad_x: int = 160,
        search_pad_y: int = 120,
        scales: tuple[float, ...] = (1.0,),
    ) -> None:
        self.match_thresh = float(match_thresh)
        self.ambiguity_margin = float(ambiguity_margin)
        self.search_pad_x = int(search_pad_x)
        self.search_pad_y = int(search_pad_y)
        self.scales = tuple(float(s) for s in scales if float(s) > 0) or (1.0,)

    def extract_template(self, screen_arr: np.ndarray, target_bbox: BBox, core_inset_ratio: float = 0.0) -> np.ndarray:
        h, w = screen_arr.shape[:2]
        b = target_bbox
        if b is None or b.w <= 0 or b.h <= 0 or b.x < 0 or b.y < 0 or b.x2 > w or b.y2 > h:
            raise ValueError(f"invalid target_bbox {b} for image {w}x{h}")
        x0, y0 = int(b.x), int(b.y)
        cw, ch = int(b.w), int(b.h)
        if core_inset_ratio and core_inset_ratio > 0:
            ix = int(round(cw * float(core_inset_ratio)))
            iy = int(round(ch * float(core_inset_ratio)))
            ix = min(ix, (cw - 2) // 2) if cw >= 4 else 0
            iy = min(iy, (ch - 2) // 2) if ch >= 4 else 0
            x0, y0, cw, ch = x0 + ix, y0 + iy, cw - 2 * ix, ch - 2 * iy
        return np.ascontiguousarray(screen_arr[y0:y0 + ch, x0:x0 + cw]).copy()

    def rebind(
        self,
        current_arr: np.ndarray,
        prev_bbox: BBox,
        template: np.ndarray,
        forbidden_boxes: list[BBox] | None = None,
        context_filter_fn=None,
        scales: tuple[float, ...] | None = None,
    ) -> TemplateRebindResult:
        t0 = time.perf_counter()

        def finish(**kw) -> TemplateRebindResult:
            res = TemplateRebindResult(**kw)
            res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return res

        if prev_bbox is None:
            return finish(found=False, status="no_template", reason="prev_bbox 为空")
        if template is None or getattr(template, "size", 0) == 0:
            return finish(found=False, status="no_template", reason="template 为空")
        try:
            bx, by, bw, bh = (
                float(prev_bbox.x), float(prev_bbox.y),
                float(prev_bbox.w), float(prev_bbox.h),
            )
        except (TypeError, ValueError, OverflowError):
            return finish(found=False, status="lost", score=0.0, reason="prev_bbox 非数值")
        if bw <= 0 or bh <= 0:
            return finish(found=False, status="no_template", reason="prev_bbox 宽高为 0")
        x2, y2 = bx + bw, by + bh
        if not all(math.isfinite(v) for v in (bx, by, bw, bh, x2, y2)):
            return finish(found=False, status="lost", score=0.0, reason="prev_bbox 含非有限坐标")

        th0, tw0 = template.shape[:2]
        if th0 < 2 or tw0 < 2:
            return finish(found=False, status="no_template", reason="模板尺寸过小（<2px）")

        H, W = current_arr.shape[:2]
        wx0 = max(0, int(bx - self.search_pad_x))
        wy0 = max(0, int(by - self.search_pad_y))
        wx1 = min(W, int(x2 + self.search_pad_x))
        wy1 = min(H, int(y2 + self.search_pad_y))
        if wx1 - wx0 < tw0 or wy1 - wy0 < th0:
            return finish(found=False, status="lost", score=0.0, reason="局部搜索窗小于模板尺寸")

        win_arr = np.ascontiguousarray(current_arr[wy0:wy1, wx0:wx1])
        win_gray = _gray_f32(win_arr)
        tmpl_gray_base = _gray_f32(template)

        raw_scales = tuple(scales) if scales is not None else tuple(self.scales)
        raw_cands: list[tuple[float, int, int, int, int]] = []  # (score, sx, sy, tw, th)
        for raw_s in raw_scales:
            try:
                s = float(raw_s)
            except (TypeError, ValueError, OverflowError):
                continue
            if not math.isfinite(s) or s <= 0:
                continue
            fw, fh = tw0 * s, th0 * s
            if not (math.isfinite(fw) and math.isfinite(fh)):
                continue
            tw = max(2, int(round(fw)))
            th = max(2, int(round(fh)))
            if tw > win_gray.shape[1] or th > win_gray.shape[0]:
                continue
            tg = tmpl_gray_base if s == 1.0 else _resize_gray(tmpl_gray_base, tw, th)
            ncc = ncc_similarity_map(win_gray, tg, force_numpy=False)
            peaks = _extract_peaks(ncc, tw, th, top_k=16)
            for score, r, c in peaks:
                if score < -0.99:
                    continue
                raw_cands.append((score, wx0 + c, wy0 + r, tw, th))

        if not raw_cands:
            return finish(found=False, status="lost", score=0.0, reason="局部搜索窗内无可匹配候选")

        # 跨尺度/重叠峰去重：按分数降序保留间距大于模板半宽的候选
        raw_cands_sorted = sorted(raw_cands, key=lambda z: -z[0])
        candidates: list[tuple[float, BBox]] = []
        for sc, x, y, tw, th in raw_cands_sorted:
            cb = BBox(x, y, tw, th)
            dup = False
            for _, kb in candidates:
                if (abs((x + tw / 2.0) - kb.cx) < min(tw, kb.w) * 0.5
                        and abs((y + th / 2.0) - kb.cy) < min(th, kb.h) * 0.5):
                    dup = True
                    break
            if not dup:
                candidates.append((sc, cb))

        # 先做上下文过滤，再做歧义判定；回调自身异常不静默吞掉（避免掩盖上层 bug）
        if context_filter_fn is not None:
            candidates = [(sc, cb) for sc, cb in candidates if context_filter_fn(cb, current_arr)]
            if not candidates:
                return finish(
                    found=False, status="lost", score=0.0,
                    reason="候选均被 context_filter_fn 排除",
                )

        # 结构残差过滤：NCC 对共享底色/边框/布局的相似诱饵也会给出高分，
        # 进一步要求归一化灰度结构残差 NRMSE <= 阈值，才允许参与唯一匹配/歧义判定。
        rejected_by_residual = 0
        residual_filtered: list[tuple[float, BBox]] = []
        resized_cache: dict[tuple[int, int], np.ndarray] = {}
        for sc, cb in candidates:
            if cb.w == tw0 and cb.h == th0:
                tg = tmpl_gray_base
            else:
                key = (cb.w, cb.h)
                tg = resized_cache.get(key)
                if tg is None:
                    tg = _resize_gray(tmpl_gray_base, cb.w, cb.h)
                    resized_cache[key] = tg
            patch = _gray_f32(np.ascontiguousarray(current_arr[cb.y:cb.y2, cb.x:cb.x2]))
            nrmse = _structural_residual_nrmse(patch, tg)
            if nrmse is not None and nrmse > _MAX_STRUCTURAL_RESIDUAL:
                rejected_by_residual += 1
                continue
            residual_filtered.append((sc, cb))
        if not residual_filtered:
            best_rejected = candidates[0][0]
            return finish(
                found=False, point=None, bbox=None, score=best_rejected, ambiguous=False,
                candidate_boxes=[], status="lost",
                reason=(
                    f"候选结构残差 NRMSE 均超过阈值 {_MAX_STRUCTURAL_RESIDUAL:.2f}"
                    f"（拒绝 {rejected_by_residual} 个 NCC 高分诱饵候选）"
                ),
            )
        candidates = residual_filtered

        # 记录分数足够高的候选框集合（用于歧义与候选列表展示）
        strong = [(sc, cb) for sc, cb in candidates if sc >= self.match_thresh]
        pool_for_boxes = strong if strong else candidates
        cand_boxes_out = [cb for _, cb in pool_for_boxes[:8]]

        best_score, best_box = candidates[0]
        if best_score < self.match_thresh:
            return finish(
                found=False, point=None, bbox=None, score=best_score, ambiguous=False,
                candidate_boxes=cand_boxes_out[:4], status="lost",
                reason=f"最高 NCC {best_score:.3f} 低于阈值 {self.match_thresh:.2f}",
            )

        # 多匹配歧义拒选：另有中心距离 > 模板宽高 0.4 倍且得分接近高分阈值的候选
        # 按模板宽高分轴判断“中心距离 > 模板宽高的 0.4 倍”，避免宽扁按钮纵向孪生被漏判
        ambiguous_peers: list[BBox] = []
        for sc, cb in candidates:
            if cb is best_box:
                continue
            if sc >= best_score - self.ambiguity_margin and sc >= self.match_thresh:
                dx = abs(cb.cx - best_box.cx)
                dy = abs(cb.cy - best_box.cy)
                if dx > 0.4 * max(1, tw0) or dy > 0.4 * max(1, th0):
                    ambiguous_peers.append(cb)

        if ambiguous_peers:
            amb_boxes = [best_box]
            for b in ambiguous_peers:
                if b.to_list() not in [x.to_list() for x in amb_boxes]:
                    amb_boxes.append(b)
            return finish(
                found=False, point=None, bbox=None, score=best_score, ambiguous=True,
                candidate_boxes=amb_boxes, status="ambiguous",
                reason=f"存在 {len(amb_boxes)} 个分数接近（{best_score:.3f}）的孪生匹配候选，拒绝盲选",
            )

        # 按契约返回模板原宽高尺寸框（多尺度命中时围绕当前匹配中心还原宽高）
        out_box = BBox(
            int(round(best_box.cx - tw0 / 2.0)),
            int(round(best_box.cy - th0 / 2.0)),
            int(tw0),
            int(th0),
        )
        pt = out_box.center()
        for fb in (forbidden_boxes or []):
            if fb is not None and fb.contains(pt.x, pt.y):
                return finish(
                    found=False, point=pt, bbox=out_box, score=best_score, ambiguous=False,
                    candidate_boxes=cand_boxes_out, status="forbidden",
                    reason="重绑定目标中心落入禁区 forbidden_boxes，已硬拦截",
                )

        return finish(
            found=True, point=pt, bbox=out_box, score=best_score, ambiguous=False,
            candidate_boxes=cand_boxes_out, status="ok",
            reason=f"局部 NCC 唯一匹配 score={best_score:.3f}",
        )
