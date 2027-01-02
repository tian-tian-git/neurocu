# -*- coding: utf-8 -*-
"""NeuroCU (神枢) — 仿生多通路 Computer Use 运行时。"""
from .contracts import (
    ActionType, BBox, EvidenceLevel, MotorAction, MotorResult,
    Point, ScreenPacket, TargetRef, UIElement, from_norm1000, norm1000,
)
from .dpi import ensure_dpi_awareness
from .process_launch import clean_electron_env, launch_electron_app, launch_process

# 导入即统一物理坐标系：避免宿主后续调用 GetWindowRect 与 ImageGrab 时仍处于 DPI 虚拟化状态。
ensure_dpi_awareness()

__version__ = "0.9.46"
__all__ = [
    "ActionType", "BBox", "EvidenceLevel", "MotorAction", "MotorResult",
    "Point", "ScreenPacket", "TargetRef", "UIElement", "from_norm1000", "norm1000",
    "ensure_dpi_awareness",
    "clean_electron_env", "launch_electron_app", "launch_process",
]
