"""多显示器虚拟桌面坐标映射，支持负坐标与工作区裁剪。"""

from __future__ import annotations

from dataclasses import dataclass
import math

from .geometry import Rect

_MIN_DIM = 1e-9


def _require_finite(value: float, name: str) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(num):
        raise ValueError(f"{name} must be finite")
    return num


@dataclass
class Monitor:
    """显示器物理矩形与可选可用工作区上下边界。

    work_top/work_bottom 是虚拟桌面坐标系中的绝对纵坐标；缺省时分别取
    显示器物理上边界与下边界。工作区横向范围与显示器物理范围一致。
    """

    index: int
    left: int
    top: int
    width: int
    height: int
    is_primary: bool = False
    work_top: int | None = None
    work_bottom: int | None = None


def _work_vertical_bounds(mon: Monitor) -> tuple[float, float]:
    top = mon.top if mon.work_top is None else mon.work_top
    bottom = mon.top + mon.height if mon.work_bottom is None else mon.work_bottom
    return top, bottom


def _area_bounds(mon: Monitor, use_work_area: bool) -> tuple[float, float, float, float]:
    """返回 (left, top, width, height)，非法尺寸抛出 ValueError。"""
    left = _require_finite(mon.left, "monitor left")
    top = _require_finite(mon.top, "monitor top")
    width = _require_finite(mon.width, "monitor width")
    height = _require_finite(mon.height, "monitor height")
    if width <= 0.0 or height <= 0.0:
        raise ValueError("monitor width and height must be positive")
    if not use_work_area:
        return left, top, width, height
    work_top = top if mon.work_top is None else _require_finite(mon.work_top, "monitor work_top")
    work_bottom = (
        _require_finite(top + height, "monitor work_bottom")
        if mon.work_bottom is None else _require_finite(mon.work_bottom, "monitor work_bottom")
    )
    work_height = work_bottom - work_top
    if not math.isfinite(work_height) or work_height <= 0.0:
        raise ValueError("monitor work area height must be positive")
    return left, work_top, width, work_height


def find_monitor_for_point(
    monitors: list[Monitor], x: float, y: float
) -> Monitor | None:
    """严格按物理范围查找点所在显示器，未命中返回 None。

    使用半开区间 [left, left + width) × [top, top + height)，因此相邻显示器
    的公共边界只归属于以该边界为左上角的那台显示器；负坐标同样适用。
    若显示器物理范围互相重叠，返回列表中最先出现的一台。
    """
    for mon in monitors:
        if (
            mon.left <= x < mon.left + mon.width
            and mon.top <= y < mon.top + mon.height
        ):
            return mon
    return None


def screen_to_monitor_local(rect: Rect, mon: Monitor) -> Rect:
    """把虚拟桌面坐标矩形换算为相对显示器左上角的局部坐标。"""
    return Rect(rect.x - mon.left, rect.y - mon.top, rect.w, rect.h)


def monitor_local_to_screen(rect: Rect, mon: Monitor) -> Rect:
    """把相对显示器左上角的局部矩形换算回虚拟桌面坐标。"""
    return Rect(rect.x + mon.left, rect.y + mon.top, rect.w, rect.h)


def remap_rect_between_monitors(
    rect: Rect,
    src_mon: Monitor,
    dst_mon: Monitor,
    use_work_area: bool = False,
) -> Rect:
    """按源/目标显示器范围的比例线性映射矩形中心与尺寸。

    超出 0..1 的相对中心比例保持线性外推，不做夹断；映射后的宽高保证为正数。
    使用工作区时，工作区为 [left, left + width) × [work_top, work_bottom)。
    """
    _require_finite(rect.x, "rect x")
    _require_finite(rect.y, "rect y")
    _require_finite(rect.w, "rect width")
    _require_finite(rect.h, "rect height")
    src_left, src_top, src_width, src_height = _area_bounds(src_mon, use_work_area)
    dst_left, dst_top, dst_width, dst_height = _area_bounds(dst_mon, use_work_area)

    src_width_f = float(src_width)
    src_height_f = float(src_height)
    dst_width_f = float(dst_width)
    dst_height_f = float(dst_height)

    rel_cx = (float(rect.cx) - float(src_left)) / src_width_f
    rel_cy = (float(rect.cy) - float(src_top)) / src_height_f

    new_w = float(rect.w) * dst_width_f / src_width_f
    new_h = float(rect.h) * dst_height_f / src_height_f
    if new_w <= 0.0:
        new_w = _MIN_DIM
    if new_h <= 0.0:
        new_h = _MIN_DIM

    new_cx = float(dst_left) + rel_cx * dst_width_f
    new_cy = float(dst_top) + rel_cy * dst_height_f
    return Rect(new_cx - new_w / 2.0, new_cy - new_h / 2.0, new_w, new_h)


def clamp_rect_to_work_area(rect: Rect, mon: Monitor) -> Rect:
    """把窗口矩形完整夹回显示器可用工作区内。

    当窗口宽度或高度不小于工作区对应尺寸时，该轴对齐工作区左上角并保留原尺寸；
    输入负宽高会被规整为 0，返回结果不会出现负宽高。
    """
    mon_left = _require_finite(mon.left, "monitor left")
    mon_top = _require_finite(mon.top, "monitor top")
    mon_width = _require_finite(mon.width, "monitor width")
    mon_height = _require_finite(mon.height, "monitor height")
    work_left = mon_left
    work_right = mon_left + mon_width
    work_top = mon_top if mon.work_top is None else _require_finite(mon.work_top, "monitor work_top")
    if mon.work_bottom is None:
        work_bottom = _require_finite(mon_top + mon_height, "monitor work_bottom")
    else:
        work_bottom = _require_finite(mon.work_bottom, "monitor work_bottom")
    if not (
        math.isfinite(work_left) and math.isfinite(work_right)
        and math.isfinite(work_top) and math.isfinite(work_bottom)
    ):
        raise ValueError("monitor work area bounds must be finite")

    work_w = max(0.0, work_right - work_left)
    work_h = max(0.0, work_bottom - work_top)
    w = max(0.0, _require_finite(rect.w, "rect width"))
    h = max(0.0, _require_finite(rect.h, "rect height"))
    rx = _require_finite(rect.x, "rect x")
    ry = _require_finite(rect.y, "rect y")

    if w >= work_w:
        x = work_left
    else:
        x = min(max(rx, work_left), work_right - w)

    if h >= work_h:
        y = work_top
    else:
        y = min(max(ry, work_top), work_bottom - h)

    return Rect(x, y, w, h)
