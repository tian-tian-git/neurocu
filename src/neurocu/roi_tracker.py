"""带自运动先验的视觉目标追踪器（纯内存 NumPy 运算，零屏幕/外部视觉库依赖）。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from neurocu.fovea_frame import estimate_global_shift, fovea_crop


@dataclass
class TrackTemplate:
    """目标模板补丁及其可选标签。"""

    patch: np.ndarray
    label: str = ""


def _to_gray(arr: np.ndarray) -> np.ndarray:
    """将 (H,W)、(H,W,1)、(H,W,3)、(H,W,4) 转为 float64 灰度图。"""
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 2:
        return a
    if a.ndim == 3 and a.shape[2] == 1:
        return a[..., 0]
    if a.ndim == 3 and a.shape[2] in (3, 4):
        return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    raise ValueError(f"unsupported image shape: {a.shape}")


to_gray = _to_gray


def _r_int(v: float) -> int:
    """统一四舍五入（half-up），避免 Python round 银行家舍入歧义。"""
    return int(math.floor(float(v) + 0.5))


def box_center_from_top_left(tx: int, ty: int, tw: int, th: int) -> tuple[int, int]:
    """由左上角与宽高换算中心像素整数坐标（统一整除 //2 口径）。"""
    return (int(tx + tw // 2), int(ty + th // 2))


def extract_template(
    frame: np.ndarray, cx: float, cy: float, w: int, h: int
) -> TrackTemplate:
    """从 frame 的 (cx, cy) 附近提取独立副本模板，尺寸不足 4x4 抛 ValueError。"""
    if w < 4 or h < 4:
        raise ValueError("template must be at least 4x4")
    patch, _ = fovea_crop(frame, cx, cy, w, h)
    patch = patch.copy()
    if patch.shape[0] < 4 or patch.shape[1] < 4:
        raise ValueError("template must be at least 4x4")
    return TrackTemplate(patch=patch)


def track_target(
    prev_frame: np.ndarray,
    next_frame: np.ndarray,
    template: TrackTemplate | np.ndarray,
    *,
    anchor_prev_center: tuple[float, float] | None = None,
    ego_shift: tuple[int, int] | None = None,
    auto_ego: bool = True,
    search_radius: int = 32,
    step: int = 2,
    metric: str = "zncc",
    min_confidence: float = 0.5,
    ambiguity_margin_threshold: float = 0.08,
) -> dict[str, Any]:
    """在自运动先验预测的局部窗口内做模板匹配并输出置信度与歧义判定。"""
    if metric not in ("zncc", "sad"):
        raise ValueError(f"unsupported metric: {metric}")
    if step < 1:
        raise ValueError("step must be >= 1")
    if search_radius < 0:
        raise ValueError("search_radius must be >= 0")
    if not (0.0 <= min_confidence <= 1.0):
        raise ValueError("min_confidence must be in [0, 1]")

    step_i = int(step)
    radius_i = int(search_radius)

    patch = template.patch if isinstance(template, TrackTemplate) else template
    tg = _to_gray(patch)
    th, tw = int(tg.shape[0]), int(tg.shape[1])
    if th < 4 or tw < 4:
        raise ValueError("template must be at least 4x4")

    ng = _to_gray(next_frame)
    h_img, w_img = int(ng.shape[0]), int(ng.shape[1])
    if w_img < tw or h_img < th:
        raise ValueError("next_frame smaller than template")

    if anchor_prev_center is None:
        anchor = (prev_frame.shape[1] / 2.0, prev_frame.shape[0] / 2.0)
    else:
        anchor = (float(anchor_prev_center[0]), float(anchor_prev_center[1]))

    if ego_shift is not None:
        pred_c = (anchor[0] + ego_shift[0], anchor[1] + ego_shift[1])
    elif auto_ego:
        prev_shape = getattr(prev_frame, "shape", None)
        next_shape = getattr(next_frame, "shape", None)
        too_small_for_ego = (
            prev_shape is not None
            and next_shape is not None
            and len(prev_shape) >= 2
            and len(next_shape) >= 2
            and tuple(prev_shape[:2]) == tuple(next_shape[:2])
            and min(int(prev_shape[0]), int(prev_shape[1])) <= 2 * 24 + 8
        )
        if too_small_for_ego:
            pred_c = anchor
        else:
            est = estimate_global_shift(prev_frame, next_frame, max_shift=24, step=2)
            pred_c = (anchor[0] + est["best_dx"], anchor[1] + est["best_dy"])
    else:
        pred_c = anchor

    ptx = _r_int(pred_c[0] - tw / 2.0)
    pty = _r_int(pred_c[1] - th / 2.0)

    offsets = sorted(set(range(-radius_i, radius_i + 1, step_i)) | {0})
    cand_set: set[tuple[int, int]] = set()
    for dy in offsets:
        ty = min(max(pty + dy, 0), h_img - th)
        for dx in offsets:
            tx = min(max(ptx + dx, 0), w_img - tw)
            cand_set.add((int(tx), int(ty)))
    cands = sorted(cand_set, key=lambda p: (p[1], p[0]))

    t0 = tg - tg.mean()
    t_ss = float(np.sum(t0 * t0))
    t_degenerate = math.sqrt(t_ss) < 1e-9

    scored: list[tuple[int, int, float]] = []
    for tx, ty in cands:
        cg = ng[ty : ty + th, tx : tx + tw]
        if metric == "zncc":
            if t_degenerate:
                conf = 0.0
            else:
                c0 = cg - cg.mean()
                c_ss = float(np.sum(c0 * c0))
                denom = math.sqrt(t_ss * c_ss)
                if denom < 1e-9:
                    conf = 0.0
                else:
                    corr = float(np.sum(t0 * c0)) / denom
                    conf = min(1.0, max(0.0, corr))
        else:
            mad = float(np.abs(cg - tg).mean())
            conf = 1.0 / (1.0 + mad / 20.0)
        scored.append((tx, ty, conf))

    best_tx, best_ty, best_conf = scored[0]
    for tx, ty, conf in scored[1:]:
        if conf > best_conf:
            best_tx, best_ty, best_conf = tx, ty, conf

    excl_dist = max(2, max(tw, th) // 3)
    runner_up = 0.0
    for tx, ty, conf in scored:
        if max(abs(tx - best_tx), abs(ty - best_ty)) < excl_dist:
            continue
        if conf > runner_up:
            runner_up = conf

    found = bool(best_conf >= min_confidence)
    margin = round(best_conf - runner_up, 4)
    ambiguous = bool(found and margin < ambiguity_margin_threshold)

    cx = _r_int(best_tx + tw / 2.0)
    cy = _r_int(best_ty + th / 2.0)
    pcx = _r_int(ptx + tw / 2.0)
    pcy = _r_int(pty + th / 2.0)

    return {
        "found": found,
        "lost": (not found),
        "center": (int(cx), int(cy)),
        "top_left": (int(best_tx), int(best_ty)),
        "predicted_center": (int(pcx), int(pcy)),
        "confidence": round(best_conf, 4),
        "runner_up_confidence": round(runner_up, 4),
        "ambiguity_margin": margin,
        "ambiguous": ambiguous,
        "metric": metric,
        "search_radius": radius_i,
        "candidates_evaluated": int(len(cands)),
    }


def update_template(
    template_patch: np.ndarray,
    next_frame: np.ndarray,
    track_result: dict,
    *,
    alpha: float = 0.0,
) -> np.ndarray:
    """自适应更新模板：仅在高置信且非歧义命中时按 alpha 混合，否则返回旧模板副本。"""
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("alpha must be in [0, 1]")

    old = np.asarray(template_patch)
    if alpha == 0 or not track_result.get("found", False) or track_result.get("ambiguous", False):
        return old.copy()

    th, tw = int(old.shape[0]), int(old.shape[1])
    tx, ty = int(track_result["top_left"][0]), int(track_result["top_left"][1])
    nf = np.asarray(next_frame)
    if tx < 0 or ty < 0 or ty + th > nf.shape[0] or tx + tw > nf.shape[1]:
        return old.copy()
    new_patch = nf[ty : ty + th, tx : tx + tw]
    if new_patch.shape != old.shape:
        return old.copy()

    blended = (1.0 - alpha) * old.astype(np.float64) + alpha * new_patch.astype(np.float64)
    return np.clip(blended, 0, 255).astype(template_patch.dtype)


def draw_track_marker(
    frame: np.ndarray,
    track_result: dict,
    color: tuple[int, int, int] = (0, 255, 0),
) -> np.ndarray:
    """在 frame 副本上绘制 2px 追踪框（未命中固定画红色），安全处理出界坐标。"""
    out = np.asarray(frame).copy()
    if out.ndim not in (2, 3):
        raise ValueError(f"unsupported frame shape: {out.shape}")

    tx, ty = int(track_result["top_left"][0]), int(track_result["top_left"][1])
    if "size" in track_result:
        tw, th = int(track_result["size"][0]), int(track_result["size"][1])
    elif "w" in track_result and "h" in track_result:
        tw, th = int(track_result["w"]), int(track_result["h"])
    else:
        center = track_result.get("center", (tx, ty))
        tw = max(2, 2 * (int(center[0]) - tx))
        th = max(2, 2 * (int(center[1]) - ty))

    rgb = np.asarray(color, dtype=np.float64).ravel()
    if rgb.size < 3:
        rgb = np.pad(rgb, (0, 3 - rgb.size), constant_values=255.0)
    use_red = not bool(track_result.get("found", False))
    if use_red:
        rgb = np.array([255.0, 40.0, 40.0], dtype=np.float64)

    if out.ndim == 2 or (out.ndim == 3 and out.shape[2] == 1):
        gray_val = np.asarray(0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2], dtype=out.dtype)
        px_val: Any = gray_val
    elif out.ndim == 3 and out.shape[2] == 3:
        px_val = np.asarray(np.clip(rgb[:3], 0, 255), dtype=out.dtype)
    else:
        rgba = np.array([rgb[0], rgb[1], rgb[2], 255.0], dtype=np.float64)
        px_val = np.asarray(rgba[: out.shape[2]], dtype=out.dtype)

    h_img, w_img = out.shape[:2]

    def _fill(y0: int, y1: int, x0: int, x1: int) -> None:
        ya, yb = max(0, min(h_img, y0)), max(0, min(h_img, y1))
        xa, xb = max(0, min(w_img, x0)), max(0, min(w_img, x1))
        if yb > ya and xb > xa:
            out[ya:yb, xa:xb] = px_val

    _fill(ty, ty + 2, tx, tx + tw)
    _fill(ty + th - 2, ty + th, tx, tx + tw)
    _fill(ty, ty + th, tx, tx + 2)
    _fill(ty, ty + th, tx + tw - 2, tx + tw)
    return out
