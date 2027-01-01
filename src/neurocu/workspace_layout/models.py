# -*- coding: utf-8 -*-
"""数据模型：显示器 / 窗口 / 槽位 / 布局配置。

纯标准库、纯数据。所有矩形一律为 [x, y, w, h]（虚拟屏物理像素坐标，
允许负 x / 负 y，例如副屏在主屏左侧时 rect = [-1920, 0, 1920, 1080]）。
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Optional


def _check_int(value, name: str) -> int:
    """严格整数校验：拒绝布尔、浮点、数字字符串。"""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} 必须为整数（不接受布尔/浮点/字符串）: {value!r}")
    return value


def _check_number(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} 必须为数值: {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"{name} 必须为有限数值: {value!r}")
    return float(value)


def _check_rect(rect, name: str) -> list:
    if not isinstance(rect, (list, tuple)) or len(rect) != 4:
        raise ValueError(f"{name} 必须为 [x, y, w, h] 四元组: {rect!r}")
    x, y, w, h = (_check_int(v, f"{name}[{i}]") for i, v in enumerate(rect))
    if w <= 0 or h <= 0:
        raise ValueError(f"{name} 宽高必须为正: {rect!r}")
    return [x, y, w, h]


def _check_nonempty_str(value, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} 必须为非空字符串: {value!r}")
    return value


@dataclass
class MonitorInfo:
    """一台显示器。work_area 缺省同 rect（即无任务栏扣减）。"""

    monitor_id: str
    rect: list
    work_area: Optional[list] = None
    is_primary: bool = False
    dpi_scale: float = 1.0

    def __post_init__(self):
        _check_nonempty_str(self.monitor_id, "monitor_id")
        self.rect = _check_rect(self.rect, "rect")
        if self.work_area is None:
            self.work_area = list(self.rect)
        else:
            self.work_area = _check_rect(self.work_area, "work_area")
        if not isinstance(self.is_primary, bool):
            raise ValueError(f"is_primary 必须为布尔: {self.is_primary!r}")
        self.dpi_scale = _check_number(self.dpi_scale, "dpi_scale")
        if self.dpi_scale <= 0:
            raise ValueError(f"dpi_scale 必须为正: {self.dpi_scale!r}")

    @classmethod
    def from_dict(cls, d: dict) -> "MonitorInfo":
        return cls(
            monitor_id=d["monitor_id"],
            rect=list(d["rect"]),
            work_area=list(d["work_area"]) if d.get("work_area") is not None else None,
            is_primary=d.get("is_primary", False),
            dpi_scale=d.get("dpi_scale", 1.0),
        )

    def to_dict(self) -> dict:
        return {
            "monitor_id": self.monitor_id,
            "rect": list(self.rect),
            "work_area": list(self.work_area),
            "is_primary": self.is_primary,
            "dpi_scale": self.dpi_scale,
        }


@dataclass
class WindowInfo:
    """一个顶层窗口的快照。"""

    window_id: str
    title: str
    process_name: str
    rect: list
    class_name: str = ""
    is_minimized: bool = False
    is_maximized: bool = False
    is_visible: bool = True

    def __post_init__(self):
        _check_nonempty_str(self.window_id, "window_id")
        if not isinstance(self.title, str):
            raise ValueError(f"title 必须为字符串: {self.title!r}")
        if not isinstance(self.process_name, str):
            raise ValueError(f"process_name 必须为字符串: {self.process_name!r}")
        if not isinstance(self.class_name, str):
            raise ValueError(f"class_name 必须为字符串: {self.class_name!r}")
        self.rect = _check_rect(self.rect, "rect")
        for flag in ("is_minimized", "is_maximized", "is_visible"):
            if not isinstance(getattr(self, flag), bool):
                raise ValueError(f"{flag} 必须为布尔: {getattr(self, flag)!r}")

    @classmethod
    def from_dict(cls, d: dict) -> "WindowInfo":
        return cls(
            window_id=d["window_id"],
            title=d.get("title", ""),
            process_name=d.get("process_name", ""),
            rect=list(d["rect"]),
            class_name=d.get("class_name", ""),
            is_minimized=d.get("is_minimized", False),
            is_maximized=d.get("is_maximized", False),
            is_visible=d.get("is_visible", True),
        )

    def to_dict(self) -> dict:
        return {
            "window_id": self.window_id,
            "title": self.title,
            "process_name": self.process_name,
            "class_name": self.class_name,
            "rect": list(self.rect),
            "is_minimized": self.is_minimized,
            "is_maximized": self.is_maximized,
            "is_visible": self.is_visible,
        }


_VALID_MATCH_BY = ("primary", "monitor_id", "index")


def _check_monitor_match(match) -> dict:
    if not isinstance(match, dict):
        raise ValueError(f"monitor_match 必须为 dict: {match!r}")
    by = match.get("by")
    if by not in _VALID_MATCH_BY:
        raise ValueError(f"monitor_match.by 必须为 {_VALID_MATCH_BY} 之一: {by!r}")
    if by == "monitor_id":
        _check_nonempty_str(match.get("value"), "monitor_match.value")
    if by == "index":
        v = match.get("value")
        _check_int(v, "monitor_match.value(index)")
        if v < 0:
            raise ValueError(f"monitor_match.value(index) 不能为负: {v!r}")
    return dict(match)


def _check_rect_ratio(ratio) -> list:
    if not isinstance(ratio, (list, tuple)) or len(ratio) != 4:
        raise ValueError(f"rect_ratio 必须为 [rx, ry, rw, rh] 四元组: {ratio!r}")
    vals = [_check_number(v, f"rect_ratio[{i}]") for i, v in enumerate(ratio)]
    for i, v in enumerate(vals):
        if not (0.0 <= v <= 1.0):
            raise ValueError(f"rect_ratio[{i}] 必须在 [0,1] 内: {v!r}")
    rx, ry, rw, rh = vals
    if rw <= 0 or rh <= 0:
        raise ValueError(f"rect_ratio 宽高比例必须为正: {ratio!r}")
    if rx + rw > 1.0 + 1e-9 or ry + rh > 1.0 + 1e-9:
        raise ValueError(f"rect_ratio 超出显示器范围 (rx+rw<=1, ry+rh<=1): {ratio!r}")
    return vals


def _check_app_match(app_match) -> dict:
    if not isinstance(app_match, dict):
        raise ValueError(f"app_match 必须为 dict: {app_match!r}")
    names = app_match.get("process_names")
    if not isinstance(names, (list, tuple)) or not names:
        raise ValueError(f"app_match.process_names 必须为非空列表: {names!r}")
    for n in names:
        _check_nonempty_str(n, "app_match.process_names[]")
    out = {"process_names": [str(n) for n in names]}
    regex = app_match.get("title_regex")
    if regex is not None:
        if not isinstance(regex, str):
            raise ValueError(f"app_match.title_regex 必须为字符串: {regex!r}")
        try:
            re.compile(regex)
        except re.error as exc:
            raise ValueError(f"app_match.title_regex 不是合法正则: {regex!r} ({exc})")
        out["title_regex"] = regex
    return out


@dataclass
class SlotSpec:
    """布局中的一个屏幕槽位。"""

    slot_id: str
    monitor_match: dict
    rect_ratio: list
    app_match: dict

    def __post_init__(self):
        _check_nonempty_str(self.slot_id, "slot_id")
        self.monitor_match = _check_monitor_match(self.monitor_match)
        self.rect_ratio = _check_rect_ratio(self.rect_ratio)
        self.app_match = _check_app_match(self.app_match)

    @property
    def is_fullscreen_ratio(self) -> bool:
        return self.rect_ratio == [0.0, 0.0, 1.0, 1.0]

    @classmethod
    def from_dict(cls, d: dict) -> "SlotSpec":
        return cls(
            slot_id=d["slot_id"],
            monitor_match=dict(d["monitor_match"]),
            rect_ratio=list(d["rect_ratio"]),
            app_match=dict(d["app_match"]),
        )

    def to_dict(self) -> dict:
        return {
            "slot_id": self.slot_id,
            "monitor_match": dict(self.monitor_match),
            "rect_ratio": list(self.rect_ratio),
            "app_match": dict(self.app_match),
        }


@dataclass
class LayoutProfile:
    """命名布局：一组槽位。"""

    name: str
    slots: list = field(default_factory=list)

    def __post_init__(self):
        _check_nonempty_str(self.name, "name")
        if not isinstance(self.slots, (list, tuple)):
            raise ValueError(f"slots 必须为列表: {self.slots!r}")
        self.slots = list(self.slots)
        seen = set()
        for s in self.slots:
            if not isinstance(s, SlotSpec):
                raise ValueError(f"slots 元素必须为 SlotSpec: {s!r}")
            if s.slot_id in seen:
                raise ValueError(f"slot_id 重复: {s.slot_id!r}")
            seen.add(s.slot_id)

    @classmethod
    def from_dict(cls, d: dict) -> "LayoutProfile":
        return cls(name=d["name"], slots=[SlotSpec.from_dict(s) for s in d.get("slots", [])])

    def to_dict(self) -> dict:
        return {"name": self.name, "slots": [s.to_dict() for s in self.slots]}
