# -*- coding: utf-8 -*-
"""多显示器工作区布局记忆与安全归位编排器（纯标准库、自包含）。

用法::

    from neurocu.workspace_layout import (
        MonitorInfo, WindowInfo, SlotSpec, LayoutProfile,
        WorkspaceOrchestrator, monitor_change_audit,
    )
"""
from .models import MonitorInfo, WindowInfo, SlotSpec, LayoutProfile
from .geometry import (
    intersect_area,
    intersect_rect,
    rect_area,
    center_of,
    contains,
    ratio_rect,
    clamp_to_work_area,
    distance_between_centers,
    rects_within_tolerance,
)
from .engine import WorkspaceOrchestrator, monitor_change_audit, is_tool_window

__version__ = "1.0.0"

__all__ = [
    "MonitorInfo", "WindowInfo", "SlotSpec", "LayoutProfile",
    "WorkspaceOrchestrator", "monitor_change_audit", "is_tool_window",
    "intersect_area", "intersect_rect", "rect_area", "center_of", "contains",
    "ratio_rect", "clamp_to_work_area", "distance_between_centers",
    "rects_within_tolerance",
]
