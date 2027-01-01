"""跨机器统一的屏幕坐标纯数学映射契约（零系统状态依赖、零第三方依赖）。"""

from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = ["ScreenMapping", "half_up_int", "offset_mapping"]

_TOL = 1e-6


def _to_finite_float(value: float, name: str) -> float:
    """拒绝布尔值、NaN/Inf 与不可转浮点的输入，统一转为有限 float。"""
    if isinstance(value, bool):
        raise ValueError(f"{name} 不能是布尔值，当前为 {value!r}")
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} 必须是可转换的数值，当前为 {value!r}") from None
    if not math.isfinite(v):
        raise ValueError(f"{name} 必须是有限数值（拒绝 NaN/Inf），当前为 {value!r}")
    return v


def _to_positive_float(value: float, name: str) -> float:
    v = _to_finite_float(value, name)
    if v <= 0.0:
        raise ValueError(f"{name} 必须大于 0，当前为 {value!r}")
    return v


def _half_up_int(v: float) -> int:
    """对正负数对称的四舍五入：不用银行家 round。"""
    return math.floor(v + 0.5) if v >= 0 else math.ceil(v - 0.5)


def half_up_int(v: float) -> int:
    """公开的对称四舍五入函数（如 -959.6 -> -960，-0.5 -> -1）。"""
    return _half_up_int(_to_finite_float(v, "v"))


def _rect_components(rect) -> tuple[float, float, float, float]:
    """兼容 BBox（.x/.y/.w/.h）与 4 元序列，返回已校验的 (x, y, w, h)。"""
    if all(hasattr(rect, attr) for attr in ("x", "y", "w", "h")):
        raw = (rect.x, rect.y, rect.w, rect.h)
    else:
        try:
            raw = tuple(rect)
        except TypeError:
            raise ValueError(f"矩形参数必须是 (x, y, w, h) 序列或含 x/y/w/h 属性的对象，当前为 {rect!r}") from None
        if len(raw) != 4:
            raise ValueError(f"矩形序列必须恰好包含 4 个元素 (x, y, w, h)，当前为 {rect!r}")
    x = _to_finite_float(raw[0], "rect.x")
    y = _to_finite_float(raw[1], "rect.y")
    w = _to_positive_float(raw[2], "rect.w")
    h = _to_positive_float(raw[3], "rect.h")
    return x, y, w, h


@dataclass(frozen=True)
class ScreenMapping:
    """截图像素坐标与物理屏幕绝对坐标之间的不可变映射。

    capture_w/capture_h：喂给视觉算法或大模型的图像像素宽高。
    origin_x/origin_y：被截图区域左上角在物理屏幕上的绝对坐标（支持负坐标）。
    source_w/source_h：被截图区域在物理屏幕上的原始物理像素宽高。
    """

    capture_w: float
    capture_h: float
    origin_x: float
    origin_y: float
    source_w: float
    source_h: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "capture_w", _to_positive_float(self.capture_w, "capture_w"))
        object.__setattr__(self, "capture_h", _to_positive_float(self.capture_h, "capture_h"))
        object.__setattr__(self, "origin_x", _to_finite_float(self.origin_x, "origin_x"))
        object.__setattr__(self, "origin_y", _to_finite_float(self.origin_y, "origin_y"))
        object.__setattr__(self, "source_w", _to_positive_float(self.source_w, "source_w"))
        object.__setattr__(self, "source_h", _to_positive_float(self.source_h, "source_h"))

    @property
    def scale_x(self) -> float:
        return self.source_w / self.capture_w

    @property
    def scale_y(self) -> float:
        return self.source_h / self.capture_h

    @property
    def center_screen(self) -> tuple[float, float]:
        return (self.origin_x + self.source_w / 2, self.origin_y + self.source_h / 2)

    def _resolve_image_point(self, px: float, py: float, clamp: bool) -> tuple[float, float]:
        x = _to_finite_float(px, "px")
        y = _to_finite_float(py, "py")
        if clamp:
            return min(max(x, 0.0), self.capture_w), min(max(y, 0.0), self.capture_h)
        if x < 0.0 or x > self.capture_w:
            raise ValueError(f"图像 px 超出合法闭区间 [0, {self.capture_w}]：{x}")
        if y < 0.0 or y > self.capture_h:
            raise ValueError(f"图像 py 超出合法闭区间 [0, {self.capture_h}]：{y}")
        return x, y

    def image_to_screen(self, px, py, *, clamp: bool = False) -> tuple[float, float]:
        x, y = self._resolve_image_point(px, py, clamp)
        return (self.origin_x + x * self.scale_x, self.origin_y + y * self.scale_y)

    def image_to_screen_int(self, px, py, *, clamp: bool = False) -> tuple[int, int]:
        sx, sy = self.image_to_screen(px, py, clamp=clamp)
        return (_half_up_int(sx), _half_up_int(sy))

    def screen_to_image(self, sx, sy, *, clamp: bool = False) -> tuple[float, float]:
        x = _to_finite_float(sx, "sx")
        y = _to_finite_float(sy, "sy")
        max_sx = self.origin_x + self.source_w
        max_sy = self.origin_y + self.source_h
        if clamp:
            x = min(max(x, self.origin_x), max_sx)
            y = min(max(y, self.origin_y), max_sy)
        else:
            if x < self.origin_x - _TOL or x > max_sx + _TOL:
                raise ValueError(f"屏幕 sx 超出合法区间 [{self.origin_x}, {max_sx}]（容差 {_TOL}）：{x}")
            if y < self.origin_y - _TOL or y > max_sy + _TOL:
                raise ValueError(f"屏幕 sy 超出合法区间 [{self.origin_y}, {max_sy}]（容差 {_TOL}）：{y}")
        return ((x - self.origin_x) / self.scale_x, (y - self.origin_y) / self.scale_y)

    def contains_image_point(self, px, py) -> bool:
        x = _to_finite_float(px, "px")
        y = _to_finite_float(py, "py")
        return 0.0 <= x <= self.capture_w and 0.0 <= y <= self.capture_h

    def contains_screen_point(self, sx, sy) -> bool:
        x = _to_finite_float(sx, "sx")
        y = _to_finite_float(sy, "sy")
        return (
            self.origin_x - _TOL <= x <= self.origin_x + self.source_w + _TOL
            and self.origin_y - _TOL <= y <= self.origin_y + self.source_h + _TOL
        )

    def to_normalized(self, px, py) -> tuple[float, float]:
        x = _to_finite_float(px, "px")
        y = _to_finite_float(py, "py")
        return (x / self.capture_w, y / self.capture_h)

    def from_normalized(self, nx, ny, *, clamp: bool = False) -> tuple[float, float]:
        xn = _to_finite_float(nx, "nx")
        yn = _to_finite_float(ny, "ny")
        if clamp:
            xn = min(max(xn, 0.0), 1.0)
            yn = min(max(yn, 0.0), 1.0)
        return self._resolve_image_point(xn * self.capture_w, yn * self.capture_h, clamp)

    def from_vlm_point(
        self,
        vx,
        vy,
        *,
        vlm_coord_max: float = 1000.0,
        normalized: bool = False,
        clamp: bool = True,
    ) -> tuple[int, int]:
        x = _to_finite_float(vx, "vx")
        y = _to_finite_float(vy, "vy")
        if normalized:
            px, py = self.from_normalized(x, y, clamp=clamp)
        else:
            vmax = _to_positive_float(vlm_coord_max, "vlm_coord_max")
            if clamp:
                x = min(max(x, 0.0), vmax)
                y = min(max(y, 0.0), vmax)
            px = x * (self.capture_w / vmax)
            py = y * (self.capture_h / vmax)
        return self.image_to_screen_int(px, py, clamp=clamp)

    def image_to_logical(self, px, py, dpi_scale, *, clamp: bool = False) -> tuple[float, float]:
        scale = _to_positive_float(dpi_scale, "dpi_scale")
        sx, sy = self.image_to_screen(px, py, clamp=clamp)
        return (sx / scale, sy / scale)

    @staticmethod
    def logical_to_phys(lx, ly, dpi_scale) -> tuple[float, float]:
        x = _to_finite_float(lx, "lx")
        y = _to_finite_float(ly, "ly")
        scale = _to_positive_float(dpi_scale, "dpi_scale")
        return (_to_finite_float(x * scale, "lx*dpi_scale"), _to_finite_float(y * scale, "ly*dpi_scale"))

    @staticmethod
    def phys_to_logical(sx, sy, dpi_scale) -> tuple[float, float]:
        x = _to_finite_float(sx, "sx")
        y = _to_finite_float(sy, "sy")
        scale = _to_positive_float(dpi_scale, "dpi_scale")
        return (x / scale, y / scale)

    @classmethod
    def from_rect_and_image(cls, rect, image_w, image_h) -> ScreenMapping:
        x, y, w, h = _rect_components(rect)
        return cls(capture_w=image_w, capture_h=image_h, origin_x=x, origin_y=y, source_w=w, source_h=h)

    @classmethod
    def from_logical_rect(cls, logical_rect, dpi_scale, image_w, image_h) -> ScreenMapping:
        x, y, w, h = _rect_components(logical_rect)
        scale = _to_positive_float(dpi_scale, "dpi_scale")
        origin_x = _half_up_int(x * scale)
        origin_y = _half_up_int(y * scale)
        source_w = _half_up_int(w * scale)
        source_h = _half_up_int(h * scale)
        if source_w <= 0 or source_h <= 0:
            raise ValueError(f"逻辑矩形宽高经 dpi_scale={scale} 换算后必须仍大于 0，得到 ({source_w}, {source_h})")
        return cls(
            capture_w=image_w,
            capture_h=image_h,
            origin_x=origin_x,
            origin_y=origin_y,
            source_w=source_w,
            source_h=source_h,
        )

    def subregion_mapping(self, sub_box_in_image, sub_capture_w, sub_capture_h) -> ScreenMapping:
        bx, by, bw, bh = _rect_components(sub_box_in_image)
        sub_cw = _to_positive_float(sub_capture_w, "sub_capture_w")
        sub_ch = _to_positive_float(sub_capture_h, "sub_capture_h")
        if bx < 0.0 or by < 0.0 or bx + bw > self.capture_w or by + bh > self.capture_h:
            raise ValueError(
                f"子框 ({bx}, {by}, {bw}, {bh}) 超出父图范围 [0, {self.capture_w}] x [0, {self.capture_h}]"
            )
        sub_origin_x = self.origin_x + bx * self.scale_x
        sub_origin_y = self.origin_y + by * self.scale_y
        sub_source_w = bw * self.scale_x
        sub_source_h = bh * self.scale_y
        return ScreenMapping(
            capture_w=sub_cw,
            capture_h=sub_ch,
            origin_x=sub_origin_x,
            origin_y=sub_origin_y,
            source_w=sub_source_w,
            source_h=sub_source_h,
        )


def offset_mapping(mapping: ScreenMapping, dx_screen, dy_screen) -> ScreenMapping:
    """窗口在物理屏幕上整体平移时，保持尺寸不变仅平移 origin。"""
    if not isinstance(mapping, ScreenMapping):
        raise ValueError(f"mapping 必须是 ScreenMapping 实例，当前为 {type(mapping).__name__}")
    dx = _to_finite_float(dx_screen, "dx_screen")
    dy = _to_finite_float(dy_screen, "dy_screen")
    return ScreenMapping(
        capture_w=mapping.capture_w,
        capture_h=mapping.capture_h,
        origin_x=mapping.origin_x + dx,
        origin_y=mapping.origin_y + dy,
        source_w=mapping.source_w,
        source_h=mapping.source_h,
    )
