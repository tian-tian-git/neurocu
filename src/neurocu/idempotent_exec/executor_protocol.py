# -*- coding: utf-8 -*-
"""执行器接口协议：观察世界状态与执行原子动作。"""
from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class ExecutorProtocol(Protocol):
    """内存 FakeExecutor 或真实 GUI 驱动需实现的只读观察 + 原子执行接口。

    ``observe()`` 返回世界状态快照，例如::

        {"active_window_title": "周报 - 编辑器",
         "focused_field_value": "hello",
         "visible_texts": ["周报", "保存成功"],
         "fields": {"title": "周报", "body": "hello"}}

    ``execute(action)`` 返回 ``{"ok": bool, "error": str|None, "outputs": dict}``。
    注意：``ok=False`` 不代表动作未生效（可能回执丢失/超时），
    因此事务执行器永远以 ``observe()`` 的幂等探针结果为准。
    """

    def observe(self) -> dict[str, Any]: ...

    def execute(self, action: dict[str, Any]) -> dict[str, Any]: ...
