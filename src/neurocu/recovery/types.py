# -*- coding: utf-8 -*-
"""恢复决策器的输入/输出契约（dataclass 风格与 neurocu.contracts 一致）。"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum, IntEnum
from typing import Any, Optional


class FailureKind(str, Enum):
    NO_EFFECT = "no_effect"
    ELEMENT_STALE = "element_stale"
    OCCLUDED_BY_DIALOG = "occluded_by_dialog"
    WRONG_FOCUS = "wrong_focus"
    TIMEOUT = "timeout"
    EVIDENCE_MISMATCH = "evidence_mismatch"
    FORBIDDEN_BLOCKED = "forbidden_blocked"


class RecoveryLevel(IntEnum):
    L1_LOCAL_CORRECT = 1
    L2_DIALOG_FOCUS = 2
    L3_DEEP_REBIND = 3
    L4_SLOW_REPLAN = 4
    L5_HUMAN_TAKEOVER = 5


@dataclass
class FailureObservation:
    """一次执行失败的观测快照（由 NeuroCU runtime 在核验失败时传入）。"""

    task_id: str
    step_id: str
    attempt_index: int
    action_type: str
    failure_kind: str
    evidence_level_reached: int
    expected_evidence: int
    actual_summary: str = ""
    ui_diff_ratio: float = 0.0
    elapsed_ms: float = 0.0
    is_high_risk_action: bool = False
    retry_budget_remaining: int = 10
    elapsed_total_ms: float = 0.0
    # 可选安全上下文（默认保守）
    is_sensitive_input: bool = False          # 密码/验证码等敏感输入框
    dialog_has_confirm_only: bool = False     # 弹窗只有「确定/是」等危险按钮，无安全关闭
    reversible_edit: bool = False             # 明确可逆的文本编辑场景（允许 ctrl+z）
    requires_approval: bool = False           # 动作被安全审批拒绝
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.failure_kind, FailureKind):
            self.failure_kind = self.failure_kind.value
        self.failure_kind = str(self.failure_kind or "").strip().lower()
        if self.failure_kind not in {k.value for k in FailureKind}:
            raise ValueError(f"unknown failure_kind: {self.failure_kind!r}")
        if self.attempt_index < 0:
            raise ValueError("attempt_index must be >= 0")
        if self.evidence_level_reached < 0 or self.expected_evidence < 0:
            raise ValueError("evidence levels must be >= 0")
        if self.retry_budget_remaining < 0:
            raise ValueError("retry_budget_remaining must be >= 0")
        if self.elapsed_total_ms < 0 or self.elapsed_ms < 0:
            raise ValueError("elapsed times must be >= 0")
        self.ui_diff_ratio = max(0.0, min(1.0, float(self.ui_diff_ratio)))
        self.elapsed_ms = float(self.elapsed_ms)
        self.elapsed_total_ms = float(self.elapsed_total_ms)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "FailureObservation":
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in d.items() if k in known})


@dataclass
class RecoveryPlan:
    """恢复决策结果；suggested_actions 为原子操作字典列表，可直接由内存 fake 执行器消费。"""

    level: int
    strategy: str
    suggested_actions: list[dict[str, Any]] = field(default_factory=list)
    rebind_target: bool = False
    need_slow_model: bool = False
    request_human: bool = False
    cooldown_ms: int = 0
    reason: str = ""
    terminate_action: bool = False

    def __post_init__(self) -> None:
        self.level = int(self.level)
        if self.level not in {int(x) for x in RecoveryLevel}:
            raise ValueError(f"level must be within 1..5, got {self.level}")
        self.cooldown_ms = max(0, int(self.cooldown_ms))

    def to_dict(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "strategy": self.strategy,
            "suggested_actions": [dict(a) for a in self.suggested_actions],
            "rebind_target": bool(self.rebind_target),
            "need_slow_model": bool(self.need_slow_model),
            "request_human": bool(self.request_human),
            "cooldown_ms": int(self.cooldown_ms),
            "reason": self.reason,
            "terminate_action": bool(self.terminate_action),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RecoveryPlan":
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in d.items() if k in known})
