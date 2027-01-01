# -*- coding: utf-8 -*-
"""执行驱动基类与共享安全门控。"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Any, Optional

from neurocu.contracts import ActionType, EvidenceLevel, MotorAction, MotorResult, Point


def action_type_str(action: MotorAction) -> str:
    at = action.action_type
    if isinstance(at, ActionType):
        return at.value
    return str(at).lower()


def coerce_point(resolved_point: Any = None, action: Optional[MotorAction] = None) -> Optional[tuple[float, float]]:
    if resolved_point is not None:
        if isinstance(resolved_point, Point):
            return (float(resolved_point.x), float(resolved_point.y))
        if isinstance(resolved_point, (list, tuple)) and len(resolved_point) >= 2:
            return (float(resolved_point[0]), float(resolved_point[1]))
    if action is not None:
        ph = action.point_hint()
        if ph is not None:
            return (float(ph[0]), float(ph[1]))
    return None


def normalized_risk(action: MotorAction) -> str:
    """统一风险字符串：容忍 None/非字符串，裁剪首尾空白并转小写后再比较。"""
    return str(getattr(action, "risk", "") or "").strip().lower()


def approval_token_valid(action: MotorAction, validator: Any = None) -> bool:
    token = (action.meta or {}).get("approval_token")
    if not token or not isinstance(token, str):
        return False
    if validator is not None:
        try:
            return bool(validator(action, token))
        except Exception:
            return False
    return True


def needs_approval_result(action: MotorAction, started: float, extra_detail: str = "") -> MotorResult:
    pt = coerce_point(None, action)
    detail = "critical risk requires approval_token"
    if extra_detail:
        detail += f" ({extra_detail})"
    return MotorResult(
        action=action,
        verdict="needs_approval",
        evidence_level=EvidenceLevel.L0_NONE,
        executed_point=pt,
        elapsed_ms=(time.perf_counter() - started) * 1000.0,
        detail=detail,
        timestamp_ms=time.time() * 1000.0,
    )


class Driver(ABC):
    """所有执行驱动的统一接口。默认实现必须保持 allow_real_input=False 安全默认。"""

    allow_real_input: bool = False
    approval_validator: Any = None

    @abstractmethod
    def execute(self, action: MotorAction, resolved_point: Optional[Point] = None) -> MotorResult:
        raise NotImplementedError

    def _guard_approval(self, action: MotorAction, started: float) -> Optional[MotorResult]:
        if normalized_risk(action) == "critical" and not approval_token_valid(action, self.approval_validator):
            return needs_approval_result(action, started)
        return None
