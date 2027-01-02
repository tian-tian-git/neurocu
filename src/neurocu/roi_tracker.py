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


def _finite_float(value: Any, name: str) -> float:
    """校验有限数值参数（拒绝 bool/字符串/NaN/Inf/溢出），返回 float。"""
    if value is None or isinstance(value, (bool, str, bytes, bytearray)):
        raise ValueError(f"{name} must be a finite number")
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} must be a finite number") from None
    if not math.isfinite(out):
        raise ValueError(f"{name} must be a finite number")
    return out


def _pair_floats(value: Any, name: str) -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        raise ValueError(f"{name} must be a pair of finite numbers")
    return _finite_float(value[0], f"{name}[0]"), _finite_float(value[1], f"{name}[1]")


def _to_gray(arr: np.ndarray) -> np.ndarray:
    """将 (H,W)、(H,W,1)、(H,W,3)、(H,W,4) 转为 float64 灰度图。"""
    if arr is None:
        raise ValueError("image must not be None")
    try:
        raw = np.asarray(arr)
    except Exception:
        raise ValueError("image must be array-like") from None
    if np.iscomplexobj(raw):
        raise ValueError("complex image dtype is not supported")
    try:
        a = np.asarray(arr, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("image must contain numeric finite pixel values") from None
    if a.size and not bool(np.all(np.isfinite(a))):
        raise ValueError("image contains non-finite pixel values (NaN/Inf)")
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
    shape = getattr(frame, "shape", None)
    if frame is None or shape is None or len(shape) < 2:
        raise ValueError("frame must be an array with at least 2 dimensions")
    fcx = _finite_float(cx, "cx")
    fcy = _finite_float(cy, "cy")
    if isinstance(w, (bool, str, bytes, bytearray)) or isinstance(h, (bool, str, bytes, bytearray)):
        raise ValueError("template size must be finite numbers >= 4")
    try:
        iw = int(_finite_float(w, "w")) if isinstance(w, float) else int(w)
        ih = int(_finite_float(h, "h")) if isinstance(h, float) else int(h)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("template size must be finite numbers >= 4") from None
    if iw < 4 or ih < 4:
        raise ValueError("template must be at least 4x4")
    patch, _ = fovea_crop(frame, fcx, fcy, iw, ih)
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
    if not isinstance(metric, str) or metric not in ("zncc", "sad"):
        raise ValueError(f"unsupported metric: {metric}")
    step_f = _finite_float(step, "step")
    radius_f = _finite_float(search_radius, "search_radius")
    min_conf_f = _finite_float(min_confidence, "min_confidence")
    ambiguity_f = _finite_float(ambiguity_margin_threshold, "ambiguity_margin_threshold")
    if step_f < 1:
        raise ValueError("step must be >= 1")
    if radius_f < 0:
        raise ValueError("search_radius must be >= 0")
    if radius_f > 256:
        raise ValueError("search_radius too large (max 256)")
    if not (0.0 <= min_conf_f <= 1.0):
        raise ValueError("min_confidence must be in [0, 1]")
    if ambiguity_f < 0.0:
        raise ValueError("ambiguity_margin_threshold must be >= 0")

    step_i = int(step_f)
    radius_i = int(radius_f)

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
        prev_shape = getattr(prev_frame, "shape", None)
        if prev_frame is None or prev_shape is None or len(prev_shape) < 2:
            raise ValueError("prev_frame must be an array with at least 2 dimensions")
        anchor = (prev_shape[1] / 2.0, prev_shape[0] / 2.0)
    else:
        anchor = _pair_floats(anchor_prev_center, "anchor_prev_center")

    if ego_shift is not None:
        shift = _pair_floats(ego_shift, "ego_shift")
        pred_c = (anchor[0] + shift[0], anchor[1] + shift[1])
    elif auto_ego:
        prev_shape = getattr(prev_frame, "shape", None)
        next_shape = getattr(next_frame, "shape", None)
        if prev_frame is None or prev_shape is None or len(prev_shape) < 2:
            raise ValueError("prev_frame must be an array with at least 2 dimensions")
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

    if not (math.isfinite(pred_c[0]) and math.isfinite(pred_c[1])):
        raise ValueError("predicted center must be finite")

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
    t_degenerate = (not math.isfinite(t_ss)) or math.sqrt(t_ss) < 1e-9

    scored: list[tuple[int, int, float]] = []
    for tx, ty in cands:
        cg = ng[ty : ty + th, tx : tx + tw]
        if metric == "zncc":
            if t_degenerate:
                conf = 0.0
            else:
                c0 = cg - cg.mean()
                c_ss = float(np.sum(c0 * c0))
                if not math.isfinite(c_ss):
                    conf = 0.0
                else:
                    denom = math.sqrt(t_ss * c_ss)
                    if not math.isfinite(denom) or denom < 1e-9:
                        conf = 0.0
                    else:
                        corr = float(np.sum(t0 * c0)) / denom
                        conf = min(1.0, max(0.0, corr)) if math.isfinite(corr) else 0.0
        else:
            if t_degenerate:
                conf = 0.0
            else:
                mad = float(np.abs(cg - tg).mean())
                conf = 1.0 / (1.0 + mad / 20.0) if math.isfinite(mad) else 0.0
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

    found = bool((not t_degenerate) and best_conf >= min_conf_f)
    margin = round(best_conf - runner_up, 4)
    ambiguous = bool(found and margin < ambiguity_f)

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
    alpha_f = _finite_float(alpha, "alpha")
    if not (0.0 <= alpha_f <= 1.0):
        raise ValueError("alpha must be in [0, 1]")
    if not isinstance(track_result, dict):
        raise ValueError("track_result must be a dict")

    old = np.asarray(template_patch)
    if old.ndim < 2 or old.shape[0] < 1 or old.shape[1] < 1:
        raise ValueError("template_patch must be a 2-D/3-D image")
    if alpha_f == 0 or not track_result.get("found", False) or track_result.get("ambiguous", False):
        return old.copy()

    th, tw = int(old.shape[0]), int(old.shape[1])
    top_left = track_result.get("top_left")
    if not isinstance(top_left, (list, tuple)) or len(top_left) < 2:
        raise ValueError("track_result['top_left'] must be a pair of numbers")
    tx = int(_finite_float(top_left[0], "top_left[0]"))
    ty = int(_finite_float(top_left[1], "top_left[1]"))
    nf = np.asarray(next_frame)
    if nf.ndim < 2:
        raise ValueError("next_frame must be at least 2-D")
    if tx < 0 or ty < 0 or ty + th > nf.shape[0] or tx + tw > nf.shape[1]:
        return old.copy()
    new_patch = nf[ty : ty + th, tx : tx + tw]
    if new_patch.shape != old.shape:
        return old.copy()

    blended = (1.0 - alpha_f) * old.astype(np.float64) + alpha_f * new_patch.astype(np.float64)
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
    if not isinstance(track_result, dict):
        raise ValueError("track_result must be a dict")

    top_left = track_result.get("top_left")
    if not isinstance(top_left, (list, tuple)) or len(top_left) < 2:
        raise ValueError("track_result must contain a top_left pair")
    tx = int(_finite_float(top_left[0], "top_left[0]"))
    ty = int(_finite_float(top_left[1], "top_left[1]"))
    if "size" in track_result:
        size = track_result["size"]
        if not isinstance(size, (list, tuple)) or len(size) < 2:
            raise ValueError("track_result['size'] must be a pair")
        tw = int(_finite_float(size[0], "size[0]"))
        th = int(_finite_float(size[1], "size[1]"))
    elif "w" in track_result and "h" in track_result:
        tw = int(_finite_float(track_result["w"], "w"))
        th = int(_finite_float(track_result["h"], "h"))
    else:
        center = track_result.get("center", (tx, ty))
        if not isinstance(center, (list, tuple)) or len(center) < 2:
            raise ValueError("track_result['center'] must be a pair")
        cx_i = int(_finite_float(center[0], "center[0]"))
        cy_i = int(_finite_float(center[1], "center[1]"))
        tw = max(2, 2 * (cx_i - tx))
        th = max(2, 2 * (cy_i - ty))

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
