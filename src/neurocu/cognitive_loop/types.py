# -*- coding: utf-8 -*-
"""cognitive_loop.types —— 闭环编排器核心数据类型（纯标准库 + 只读复用主树脱敏/指纹）。

设计要点
--------
- ``CognitiveConfig``：硬步数预算 + 白名单 + 禁区词 + 高风险审批 + 单步换策略重试上限。
- ``ProposedAction``：planner 提议的动作。``meta`` 保留原始键（审批令牌 ``approval_token``
  需要原文参与校验），但**任何入库/审计/摘要出口**一律先经主树 ``sanitize_meta`` 脱敏，
  password/token/api_key/secret 等敏感键整键剔除，绝不落明文。
- ``StepTrace``：单周期审计记录。``proposal_summary`` 只含动作类型/目标/文本长度/单向指纹，
  绝不包含输入文本明文。
- ``EpisodeResult``：整幕结果，``summary_dict()`` JSON 可序列化且零敏感明文。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

# 只读 import 主树已有能力（绝不重写）：脱敏思想与动作指纹纯函数。
from neurocu.working_memory import sanitize_meta
from neurocu.stagnation_guard import StepObservation, action_fingerprint, normalize_action_type

__all__ = [
    "CognitiveConfig",
    "ProposedAction",
    "StepTrace",
    "EpisodeResult",
    "GATE_EXECUTED",
    "GATE_BLOCKED_WHITELIST",
    "GATE_BLOCKED_FORBIDDEN",
    "GATE_BLOCKED_STAGNATION",
    "GATE_NEEDS_APPROVAL",
    "GATE_HALTED",
    "GATE_PLANNER_EMPTY",
    "GATE_PLANNER_ERROR",
    "GATE_PLANNER_INVALID",
    "BLOCKED_GATES",
    "proposal_digest",
    "proposal_summary",
]

GATE_EXECUTED = "executed"
GATE_BLOCKED_WHITELIST = "blocked_whitelist"
GATE_BLOCKED_FORBIDDEN = "blocked_forbidden"
GATE_BLOCKED_STAGNATION = "blocked_stagnation"
GATE_NEEDS_APPROVAL = "needs_approval"
GATE_HALTED = "halted"
GATE_PLANNER_EMPTY = "planner_empty"
GATE_PLANNER_ERROR = "planner_error"
GATE_PLANNER_INVALID = "planner_invalid"

#: 计入 blocked_count 的安全/停滞拦截决策（先审后行，拦截即 0 执行）。
BLOCKED_GATES = frozenset({
    GATE_BLOCKED_WHITELIST,
    GATE_BLOCKED_FORBIDDEN,
    GATE_BLOCKED_STAGNATION,
    GATE_NEEDS_APPROVAL,
    GATE_HALTED,
})


def _req_int(value: Any, name: str, lo: int, hi: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not (lo <= value <= hi):
        raise ValueError(f"{name} must be int in [{lo}, {hi}], got {value!r}")
    return value


def _norm_str_tuple(value: Any, name: str, allow_empty_item: bool = False) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"{name} must be a sequence of str")
    out: list[str] = []
    for item in value:
        if not isinstance(item, str) or (not allow_empty_item and not item):
            raise ValueError(f"{name} items must be non-empty str, got {item!r}")
        out.append(item)
    return tuple(out)


@dataclass(frozen=True)
class CognitiveConfig:
    """认知周期配置。max_steps 为硬预算：到顶必停，绝不无限循环。"""

    max_steps: int = 20
    allowed_action_types: tuple[str, ...] = ("click", "type_text", "press_key", "wait")
    forbidden_targets: tuple[str, ...] = ()
    require_approval_for: tuple[str, ...] = ("delete", "submit", "send")
    max_plan_retries_per_step: int = 2

    def __post_init__(self) -> None:
        _req_int(self.max_steps, "max_steps", 1, 100_000)
        _req_int(self.max_plan_retries_per_step, "max_plan_retries_per_step", 0, 100)
        allowed = _norm_str_tuple(self.allowed_action_types, "allowed_action_types")
        if not allowed:
            raise ValueError("allowed_action_types must not be empty")
        object.__setattr__(
            self, "allowed_action_types",
            tuple(normalize_action_type(a) for a in allowed),
        )
        object.__setattr__(
            self, "forbidden_targets",
            _norm_str_tuple(self.forbidden_targets, "forbidden_targets", allow_empty_item=True),
        )
        object.__setattr__(
            self, "require_approval_for",
            tuple(normalize_action_type(a) for a in
                  _norm_str_tuple(self.require_approval_for, "require_approval_for")),
        )


@dataclass
class ProposedAction:
    """planner 提议的单个动作。meta 原文仅供审批校验，出口一律脱敏。"""

    action_type: str
    target_key: str
    text: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.action_type, str) or not self.action_type.strip():
            raise ValueError("action_type must be non-empty str")
        if not isinstance(self.target_key, str):
            raise ValueError("target_key must be str")
        if not isinstance(self.text, str):
            raise ValueError("text must be str")
        if not isinstance(self.meta, dict):
            raise ValueError("meta must be dict")

    @property
    def safe_meta(self) -> dict[str, Any]:
        """脱敏后的 meta（主树 sanitize_meta：敏感键整键剔除，含嵌套）。"""
        return sanitize_meta(self.meta)


def proposal_digest(action: ProposedAction) -> str:
    """动作单向指纹（复用主树 action_fingerprint 纯函数，不触碰 StagnationGuard 状态）。"""
    obs = StepObservation(
        action_type=action.action_type, target_key=action.target_key, text=action.text,
    )
    return action_fingerprint(obs)


def proposal_summary(action: ProposedAction) -> str:
    """审计摘要：类型@目标 + 文本长度 + 指纹前 12 位；绝不包含 text 明文。"""
    at = normalize_action_type(action.action_type)
    return (
        f"{at}@{action.target_key} text_len={len(action.text)} "
        f"fp={proposal_digest(action)[:12]}"
    )


@dataclass(frozen=True)
class StepTrace:
    """单个认知周期的审计记录（全部字段均已脱敏）。"""

    step_index: int
    proposal_summary: str
    gate_decision: str
    executed: bool
    state_changed: bool
    lesson_note: str
    stagnation_level: str
    action_type: str = ""
    target_key: str = ""
    retries: int = 0
    proposal_fp: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "proposal_summary": self.proposal_summary,
            "gate_decision": self.gate_decision,
            "executed": self.executed,
            "state_changed": self.state_changed,
            "lesson_note": self.lesson_note,
            "stagnation_level": self.stagnation_level,
            "action_type": self.action_type,
            "target_key": self.target_key,
            "retries": self.retries,
            "proposal_fp": self.proposal_fp,
        }


@dataclass
class EpisodeResult:
    """一幕认知回路的最终结果。status ∈ completed/budget_exhausted/halted_for_review/planner_stopped。"""

    status: str
    steps_run: int
    executed_count: int
    blocked_count: int
    traces: list[StepTrace] = field(default_factory=list)
    goal: str = ""
    halt_reason: str = ""

    def summary_dict(self) -> dict[str, Any]:
        """JSON 可序列化摘要；traces 逐条 to_dict，全程零敏感明文。"""
        return {
            "status": self.status,
            "steps_run": self.steps_run,
            "executed_count": self.executed_count,
            "blocked_count": self.blocked_count,
            "goal": self.goal,
            "halt_reason": self.halt_reason,
            "traces": [t.to_dict() for t in self.traces],
        }