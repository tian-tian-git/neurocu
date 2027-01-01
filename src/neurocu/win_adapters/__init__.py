# -*- coding: utf-8 -*-
"""win_adapters —— Windows 常用应用「语义意图 → 可审计安全动作计划」适配器包。

设计定位（仿生前额叶抑制）：只编译计划，绝不执行——不启动任何 GUI 程序、
不动真实鼠标键盘；所有意图走白名单，不支持/危险意图一律 fail-closed
（forbidden_blocked=True 且 steps=[]）。

兼容主树 neurocu（只读 import）：元素宽松读取支持 dict / dataclass /
主树 UIElement（BBox x,y,w,h）；步骤统一用本包 PlanStep，不强依赖主树
MotorAction。
"""
from .types import ALLOWED_KINDS, ALLOWED_RISK_LEVELS, PlanBundle, PlanStep
from .base import BaseAdapter, WindowElementView, resolve_role_point
from .notepad import NotepadAdapter
from .calculator import CalculatorAdapter, safe_eval_arithmetic
from .explorer import ExplorerAdapter, is_destructive_request
from .registry import ADAPTERS, build_app_plan, get_adapter

__version__ = "0.1.0"

__all__ = [
    "ALLOWED_KINDS",
    "ALLOWED_RISK_LEVELS",
    "PlanStep",
    "PlanBundle",
    "WindowElementView",
    "BaseAdapter",
    "resolve_role_point",
    "NotepadAdapter",
    "CalculatorAdapter",
    "ExplorerAdapter",
    "safe_eval_arithmetic",
    "is_destructive_request",
    "ADAPTERS",
    "get_adapter",
    "build_app_plan",
    "__version__",
]