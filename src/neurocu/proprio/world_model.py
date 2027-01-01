# -*- coding: utf-8 -*-
"""空间世界模型：保存当前 UIA 快照并提供 TargetRef 目标解析。"""
from __future__ import annotations

from neurocu.contracts import TargetRef, UIElement

from neurocu.proprio.resolver import TargetResolution, TargetResolver

__all__ = ["SpatialWorldModel", "TargetResolution"]


class SpatialWorldModel:
    def __init__(self) -> None:
        self.elements: list[UIElement] = []
        self.active_hwnd: int = 0
        self.timestamp_ms: float = 0.0
        self.update_count: int = 0
        self._by_index: dict[int, UIElement] = {}
        self._resolver = TargetResolver()

    def update(self, elements: list[UIElement], active_hwnd: int, timestamp_ms: float = 0) -> None:
        self.elements = list(elements or [])
        self.active_hwnd = int(active_hwnd or 0)
        self.timestamp_ms = float(timestamp_ms or 0)
        self.update_count += 1
        self._by_index = {el.index: el for el in self.elements}

    def resolve_target(
        self, target: TargetRef, elements: list[UIElement] | None = None
    ) -> TargetResolution:
        pool = self.elements if elements is None else elements
        return self._resolver.resolve(target, pool)

    def get_by_index(self, index: int) -> UIElement | None:
        try:
            idx = int(index)
        except (TypeError, ValueError):
            return None
        return self._by_index.get(idx)
