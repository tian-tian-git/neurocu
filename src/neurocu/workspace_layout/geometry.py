# -*- coding: utf-8 -*-
"""几何纯函数：交集 / 面积 / 中心 / 比例矩形 / 防越界钳制。

矩形一律 [x, y, w, h]，整数像素。全部函数无副作用、不依赖任何外部状态。
"""
from __future__ import annotations

import math


def _as_rect(r) -> tuple:
    if not isinstance(r, (list, tuple)) or len(r) != 4:
        raise ValueError(f"矩形必须为 [x, y, w, h]: {r!r}")
    vals = []
    for v in r:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"矩形分量必须为数值: {v!r}")
        if not math.isfinite(v):
            raise ValueError(f"矩形分量必须有限: {v!r}")
        vals.append(v)
    return tuple(vals)


def rect_area(r) -> int:
    """矩形面积（宽高非正时按 0 计）。"""
    x, y, w, h = _as_rect(r)
    return int(max(0, w) * max(0, h))


def intersect_area(a, b) -> int:
    """两个矩形交集面积（不相交为 0）。"""
    ax, ay, aw, ah = _as_rect(a)
    bx, by, bw, bh = _as_rect(b)
    iw = min(ax + aw, bx + bw) - max(ax, bx)
    ih = min(ay + ah, by + bh) - max(ay, by)
    if iw <= 0 or ih <= 0:
        return 0
    return int(iw * ih)


def intersect_rect(a, b):
    """交集矩形，不相交返回 None。"""
    ax, ay, aw, ah = _as_rect(a)
    bx, by, bw, bh = _as_rect(b)
    x0, y0 = max(ax, bx), max(ay, by)
    x1, y1 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    if x1 <= x0 or y1 <= y0:
        return None
    return [int(x0), int(y0), int(x1 - x0), int(y1 - y0)]


def center_of(r) -> tuple:
    """矩形中心 (cx, cy)，浮点。"""
    x, y, w, h = _as_rect(r)
    return (x + w / 2.0, y + h / 2.0)


def contains(outer, inner) -> bool:
    """inner 是否完全落在 outer 内。"""
    ox, oy, ow, oh = _as_rect(outer)
    ix, iy, iw, ih = _as_rect(inner)
    return ix >= ox and iy >= oy and ix + iw <= ox + ow and iy + ih <= oy + oh


def ratio_rect(work_area, ratio) -> list:
    """按 [rx, ry, rw, rh] 比例把 work_area 换算成像素矩形并取整。

    取整规则：x/y 四舍五入到像素，右/下边界同样取整后反推宽高，
    保证结果完全落在 work_area 内（比例和为 1 时不越界 1px）。
    负坐标副屏（如 work_area=[-1920,0,1920,1080]）同样正确。
    """
    x, y, w, h = _as_rect(work_area)
    if w <= 0 or h <= 0:
        raise ValueError(f"work_area 宽高必须为正: {work_area!r}")
    if not isinstance(ratio, (list, tuple)) or len(ratio) != 4:
        raise ValueError(f"ratio 必须为 [rx, ry, rw, rh]: {ratio!r}")
    rx, ry, rw, rh = ratio
    for v in (rx, ry, rw, rh):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"ratio 分量必须为数值: {v!r}")
    if rw <= 0 or rh <= 0:
        raise ValueError(f"ratio 宽高必须为正: {ratio!r}")
    x0 = int(round(x + rx * w))
    y0 = int(round(y + ry * h))
    x1 = int(round(x + min(rx + rw, 1.0) * w))
    y1 = int(round(y + min(ry + rh, 1.0) * h))
    x0 = max(int(x), min(x0, int(x + w) - 1))
    y0 = max(int(y), min(y0, int(y + h) - 1))
    x1 = max(x0 + 1, min(x1, int(x + w)))
    y1 = max(y0 + 1, min(y1, int(y + h)))
    return [x0, y0, x1 - x0, y1 - y0]


def clamp_to_work_area(rect, work_area, min_visible_w=160, min_visible_h=80) -> list:
    """把窗口矩形钳制到显示器工作区内，保证足够可见、可操作。

    规则（按序）：
    1. 若窗口尺寸大于 work_area，则缩到 work_area 尺寸（保持左上尽可能不动）；
    2. 若窗口与 work_area 的可见交集不足 min_visible_w × min_visible_h
       （含完全在屏幕外，如拔掉外屏后残留 x=3000 / x=-1500 的窗口），
       把窗口完整拉回 work_area：优先保持原尺寸，只平移；
    3. 部分可见但越界的，平移回 work_area 内（保持尺寸）；
    4. 已完整在内的矩形原样返回。
    """
    x, y, w, h = _as_rect(rect)
    wx, wy, ww, wh = _as_rect(work_area)
    if ww <= 0 or wh <= 0:
        raise ValueError(f"work_area 宽高必须为正: {work_area!r}")
    if w <= 0 or h <= 0:
        raise ValueError(f"rect 宽高必须为正: {rect!r}")
    x, y, w, h = int(x), int(y), int(w), int(h)
    wx, wy, ww, wh = int(wx), int(wy), int(ww), int(wh)
    # 1) 超尺寸 -> 缩到 work_area
    if w > ww:
        w = ww
    if h > wh:
        h = wh
    # 2) 可见交集是否足够
    vis = intersect_rect([x, y, w, h], [wx, wy, ww, wh])
    enough = vis is not None and vis[2] >= min(min_visible_w, w) and vis[3] >= min(min_visible_h, h)
    if not enough:
        # 完整拉回：尽量保持原 x/y（在 work_area 允许的范围内）
        x = max(wx, min(x, wx + ww - w))
        y = max(wy, min(y, wy + wh - h))
        return [x, y, w, h]
    # 3) 部分越界 -> 平移回内
    if x < wx:
        x = wx
    if y < wy:
        y = wy
    if x + w > wx + ww:
        x = wx + ww - w
    if y + h > wy + wh:
        y = wy + wh - h
    return [x, y, w, h]


def distance_between_centers(a, b) -> float:
    """两矩形中心欧氏距离（用于槽位分配的就近优先级）。"""
    ax, ay = center_of(a)
    bx, by = center_of(b)
    return math.hypot(ax - bx, ay - by)


def rects_within_tolerance(a, b, tol: int) -> bool:
    """两矩形四边误差均 <= tol（含尺寸）。"""
    if isinstance(tol, bool) or not isinstance(tol, int) or tol < 0:
        raise ValueError(f"tol 必须为非负整数: {tol!r}")
    ax, ay, aw, ah = _as_rect(a)
    bx, by, bw, bh = _as_rect(b)
    return (
        abs(ax - bx) <= tol
        and abs(ay - by) <= tol
        and abs((ax + aw) - (bx + bw)) <= tol
        and abs((ay + ah) - (by + bh)) <= tol
    )
