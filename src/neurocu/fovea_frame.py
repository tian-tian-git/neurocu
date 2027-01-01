"""中央凹视觉帧处理与全局自运动平移估计（纯 NumPy 内存数组，零屏幕依赖）。"""

from __future__ import annotations

from collections import deque

import numpy as np


def _as_float_gray(arr: np.ndarray) -> np.ndarray:
    """将 (H, W)、(H, W, 1)、(H, W, 3) 或 (H, W, 4) 数组转为 float64 灰度图。"""
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 2:
        return a
    if a.ndim == 3 and a.shape[2] == 1:
        return a[..., 0]
    if a.ndim == 3 and a.shape[2] in (3, 4):
        return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    raise ValueError(f"不支持的图像形状: {a.shape}")


def thumbnail_frame(frame: np.ndarray, max_side: int = 512) -> tuple[np.ndarray, float]:
    """等比例全局粗视缩略（规则网格最近邻取样），返回 (缩略副本, thumb_w / W)。"""
    if max_side < 1:
        raise ValueError("max_side 必须为正整数")
    if frame.ndim not in (2, 3):
        raise ValueError(f"不支持的图像形状: {frame.shape}")
    h, w = frame.shape[:2]
    if h < 1 or w < 1:
        raise ValueError("图像高宽必须为正")
    if max(h, w) <= max_side:
        return frame.copy(), 1.0

    scale = min(1.0, max_side / float(max(h, w)))
    tw = max(1, int(round(w * scale)))
    th = max(1, int(round(h * scale)))
    if w >= h:
        tw = int(max_side)
        th = max(1, int(round(h * tw / w)))
    else:
        th = int(max_side)
        tw = max(1, int(round(w * th / h)))

    ys = np.clip((np.arange(th) * (h / th)).astype(int), 0, h - 1)
    xs = np.clip((np.arange(tw) * (w / tw)).astype(int), 0, w - 1)
    return frame[ys][:, xs], float(tw) / float(w)


def fovea_crop(
    frame: np.ndarray, cx: float, cy: float, roi_w: int, roi_h: int
) -> tuple[np.ndarray, tuple[int, int]]:
    """以 (cx, cy) 为中心裁剪局部原像素块，自动平移框使其完整落在图内。"""
    if roi_w < 1 or roi_h < 1:
        raise ValueError("roi_w 与 roi_h 必须为正整数")
    h_img, w_img = frame.shape[:2]
    w = min(int(roi_w), w_img)
    h = min(int(roi_h), h_img)
    x0 = int(round(float(cx) - w / 2.0))
    y0 = int(round(float(cy) - h / 2.0))
    x0 = max(0, min(x0, w_img - w))
    y0 = max(0, min(y0, h_img - h))
    return frame[y0 : y0 + h, x0 : x0 + w].copy(), (x0, y0)


def diff_change_regions(
    prev: np.ndarray,
    next_frame: np.ndarray,
    *,
    cell: int = 16,
    threshold: float = 25.0,
    min_cells: int = 1,
) -> dict:
    """按 cell×cell 网格差分并做 4 连通区域合并，按 (y0, x0) 升序输出。"""
    if prev.shape != next_frame.shape:
        raise ValueError(f"两帧形状不一致: {prev.shape} vs {next_frame.shape}")
    if cell < 1 or min_cells < 1:
        raise ValueError("cell 与 min_cells 必须为正整数")

    g_prev = _as_float_gray(prev)
    g_next = _as_float_gray(next_frame)
    d = np.abs(g_next - g_prev)
    h_img, w_img = d.shape
    rows = (h_img + cell - 1) // cell
    cols = (w_img + cell - 1) // cell

    changed = [[False] * cols for _ in range(rows)]
    total_changed = 0
    for gy in range(rows):
        y0, y1 = gy * cell, min(h_img, (gy + 1) * cell)
        for gx in range(cols):
            x0, x1 = gx * cell, min(w_img, (gx + 1) * cell)
            mean_d = float(d[y0:y1, x0:x1].mean())
            if mean_d >= threshold:
                changed[gy][gx] = True
                total_changed += 1

    visited = [[False] * cols for _ in range(rows)]
    regions: list[dict] = []
    for gy in range(rows):
        for gx in range(cols):
            if not changed[gy][gx] or visited[gy][gx]:
                continue
            visited[gy][gx] = True
            queue = deque([(gy, gx)])
            comp: list[tuple[int, int]] = []
            while queue:
                cy_i, cx_i = queue.popleft()
                comp.append((cy_i, cx_i))
                for ny, nx in (
                    (cy_i - 1, cx_i),
                    (cy_i + 1, cx_i),
                    (cy_i, cx_i - 1),
                    (cy_i, cx_i + 1),
                ):
                    if (
                        0 <= ny < rows
                        and 0 <= nx < cols
                        and changed[ny][nx]
                        and not visited[ny][nx]
                    ):
                        visited[ny][nx] = True
                        queue.append((ny, nx))

            if len(comp) < min_cells:
                continue
            min_cx = min(c for _, c in comp)
            max_cx = max(c for _, c in comp)
            min_cy = min(r for r, _ in comp)
            max_cy = max(r for r, _ in comp)
            x0 = min_cx * cell
            x1 = min(w_img, (max_cx + 1) * cell)
            y0 = min_cy * cell
            y1 = min(h_img, (max_cy + 1) * cell)
            w = x1 - x0
            h = y1 - y0
            regions.append(
                {
                    "box": (x0, y0, w, h),
                    "changed_cells": len(comp),
                    "mean_diff": round(float(d[y0:y1, x0:x1].mean()), 2),
                    "center": (x0 + w / 2, y0 + h / 2),
                }
            )

    regions.sort(key=lambda r: (r["box"][1], r["box"][0]))
    total_cells = rows * cols
    return {
        "regions": regions,
        "changed_ratio": round(total_changed / total_cells, 4) if total_cells else 0.0,
        "grid": (cols, rows),
        "global_mean_abs_diff": round(float(d.mean()), 4) if d.size else 0.0,
    }


def estimate_global_shift(
    prev: np.ndarray,
    next_frame: np.ndarray,
    *,
    max_shift: int = 32,
    step: int = 2,
) -> dict:
    """全局自运动平移估计（伴随放电游戏视角核心）。

    方向契约：下一帧像素 (y, x) 等于原帧像素 (y - dy, x - dx)（即内容向 (dx, dy)
    方向移动，等价于 ``next_frame = np.roll(prev, (dy, dx), axis=(0, 1))``），
    此时返回 ``best_dx == dx``、``best_dy == dy``。

    平移解释度公式：``self_motion_score = 0.0``（若 ``zero_sad <= 1e-6``），
    否则 ``round(max(0.0, 1.0 - best_sad / max(zero_sad, 1e-6)), 4)``。
    """
    if prev.shape != next_frame.shape:
        raise ValueError(f"两帧形状不一致: {prev.shape} vs {next_frame.shape}")
    if max_shift < 0 or step < 1:
        raise ValueError("max_shift 必须非负且 step 必须为正整数")

    g0 = _as_float_gray(prev)
    g1 = _as_float_gray(next_frame)
    h_img, w_img = g0.shape
    m = int(max_shift)
    if h_img <= 2 * m + 8 or w_img <= 2 * m + 8:
        raise ValueError(f"图像太小，需满足 H,W > 2*max_shift+8，当前 {(h_img, w_img)}")

    ys0, ys1 = m, h_img - m
    xs0, xs1 = m, w_img - m
    target = g1[ys0:ys1, xs0:xs1]

    best_key: tuple | None = None
    best_sad_val = 0.0
    best_dx, best_dy = 0, 0
    for dy in range(-m, m + 1, step):
        for dx in range(-m, m + 1, step):
            # 仅在参考块内部重叠区域取样：候选预测值取原帧 (y - dy, x - dx)，
            # 因 |dy|, |dx| <= m，源坐标 [m-dy, h-m-dy) 恒落在 [0, H) 内，
            # 所有候选共享完全相同的样本集合，公平可比。
            pred = g0[ys0 - dy : ys1 - dy, xs0 - dx : xs1 - dx]
            sad = float(np.abs(pred - target).mean())
            key = (sad, abs(dx) + abs(dy), abs(dy), abs(dx), dy, dx)
            if best_key is None or key < best_key:
                best_key = key
                best_sad_val = sad
                best_dx, best_dy = int(dx), int(dy)

    zero_sad_val = float(np.abs(g0[ys0:ys1, xs0:xs1] - target).mean())
    if zero_sad_val <= 1e-6:
        score = 0.0
    else:
        score = round(max(0.0, 1.0 - best_sad_val / max(zero_sad_val, 1e-6)), 4)

    dominated = bool(
        (abs(best_dx) >= 2 or abs(best_dy) >= 2) and score >= 0.6
    )
    return {
        "best_dx": best_dx,
        "best_dy": best_dy,
        "best_sad": round(best_sad_val, 4),
        "zero_sad": round(zero_sad_val, 4),
        "self_motion_score": score,
        "self_motion_dominated": dominated,
    }
