# -*- coding: utf-8 -*-
"""win_adapters.registry —— 统一入口与适配器注册表。

契约（写死并测试断言）：
- ``get_adapter(app_key)``：未知 app_key 抛 ``ValueError``（面向开发者的
  显式编程接口）；
- ``build_app_plan(app_key, intent, ...)``：面向上层执行器的安全入口，
  **未知 app_key 也不抛异常**，一律 fail-closed 返回
  ``forbidden_blocked=True, steps=[]`` 并记 warnings；
- 任何不支持 / 危险意图同样 fail-closed，绝不瞎拼动作。
"""
from __future__ import annotations

from typing import Optional

from .calculator import CalculatorAdapter
from .explorer import ExplorerAdapter
from .notepad import NotepadAdapter
from .types import PlanBundle

#: 应用键 -> 适配器类注册表。
ADAPTERS: dict[str, type] = {
    "notepad": NotepadAdapter,
    "calculator": CalculatorAdapter,
    "explorer": ExplorerAdapter,
}


def get_adapter(app_key: str):
    """按应用键实例化适配器；未知 app_key 抛 ValueError。"""
    cls = ADAPTERS.get(app_key)
    if cls is None:
        raise ValueError(f"unknown app_key {app_key!r}; known: {sorted(ADAPTERS)}")
    return cls()


def build_app_plan(
    app_key: str,
    intent: str,
    params: Optional[dict] = None,
    elements: Optional[list] = None,
    allow_risky: bool = False,
) -> PlanBundle:
    """统一安全入口：任何未知应用 / 不支持 / 危险意图一律 fail-closed。

    返回 PlanBundle（绝不抛异常）；被拒绝时 forbidden_blocked=True 且
    steps=[]，warnings 说明原因。
    """
    if not isinstance(app_key, str) or app_key not in ADAPTERS:
        reason = f"未知 app_key {app_key!r}，fail-closed 拒绝（已知：{sorted(ADAPTERS)}）"
        return PlanBundle(
            app_key=str(app_key), intent=str(intent),
            goal_summary=f"拒绝生成计划：{reason}",
            steps=[], warnings=[reason], forbidden_blocked=True,
            meta={"blocked_reason": reason},
        )
    adapter = get_adapter(app_key)
    return adapter.build_plan(intent, params=params, elements=elements, allow_risky=allow_risky)