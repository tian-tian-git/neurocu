# -*- coding: utf-8 -*-
"""DryRun 驱动：默认安全第一，不移动鼠标不发键，只记录历史与返回 L1 结果。"""
from __future__ import annotations

import time

from neurocu.contracts import EvidenceLevel, MotorAction, MotorResult, Point

from neurocu.drivers.base import Driver, coerce_point


class DryRunDriver(Driver):
    def __init__(self) -> None:
        self.allow_real_input = False
        self.approval_validator = None
        self.history: list[MotorAction] = []
        self.points_history: list[tuple[float, float] | None] = []

    def execute(self, action: MotorAction, resolved_point: Point | None = None) -> MotorResult:
        t0 = time.perf_counter()
        self.history.append(action)
        self.points_history.append(coerce_point(resolved_point, action))
        guard = self._guard_approval(action, t0)
        if guard is not None:
            return guard
        return MotorResult(
            action=action,
            verdict="dry_run",
            evidence_level=EvidenceLevel.L1_DISPATCHED,
            executed_point=coerce_point(resolved_point, action),
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            detail="dry_run: no OS input dispatched",
            timestamp_ms=time.time() * 1000.0,
        )
