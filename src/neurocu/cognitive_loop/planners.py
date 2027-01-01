# -*- coding: utf-8 -*-
"""cognitive_loop.planners —— 确定性启发式模拟规划器（演示/测试专用）。

RuleBasedSimPlanner：纯内存规则表驱动，零外部 API、零随机、零大模型调用。
行为契约（与编排器上下文字段一一对应）：
- 当前状态摘要指纹命中 ``state_rules`` → 直接按规则提议（可被 experiences 的
  caution 教训覆盖：命中避坑经验时优先采纳经验指定的动作，模拟海马体避坑）。
- 上一周期被拦截（last_gate_decision ∈ 拦截集）或停滞建议换策略 → 依次取
  ``fallback_actions`` 中尚未用过的候选（换策略）。
- 否则按 ``default_actions`` 顺序循环提议（模拟「重复点同一个无效按钮」）。
"""
from __future__ import annotations

from typing import Any, Optional, Sequence

from .types import (
    GATE_BLOCKED_FORBIDDEN,
    GATE_BLOCKED_STAGNATION,
    GATE_BLOCKED_WHITELIST,
    GATE_NEEDS_APPROVAL,
    ProposedAction,
)

__all__ = ["RuleBasedSimPlanner"]

_BLOCKED = frozenset({
    GATE_BLOCKED_WHITELIST, GATE_BLOCKED_FORBIDDEN,
    GATE_BLOCKED_STAGNATION, GATE_NEEDS_APPROVAL,
})


def _coerce(action: Any) -> ProposedAction:
    if isinstance(action, ProposedAction):
        return action
    if isinstance(action, dict):
        return ProposedAction(
            action_type=str(action["action_type"]),
            target_key=str(action.get("target_key", "")),
            text=str(action.get("text", "")),
            meta=dict(action.get("meta", {})),
        )
    raise TypeError(f"rule action must be ProposedAction or dict, got {type(action).__name__}")


class RuleBasedSimPlanner:
    """确定性规则规划器。

    参数
    ----
    default_actions: 无规则命中时按序循环的提议列表（可重复，模拟原地踏步）。
    state_rules: ``{state_digest_fp: [action, ...]}`` 按当前状态指纹选动作序列。
    fallback_actions: 被拦截/停滞后换策略用的候选序列（每个最多用一次）。
    caution_override: 检索到 caution=True 经验时优先采纳的动作（模拟避坑）。
    approval_meta: 需要审批的动作附加的 meta（如 ``{"approval_token": ...}``）。
    """

    def __init__(
        self,
        default_actions: Sequence[Any],
        state_rules: Optional[dict[str, Sequence[Any]]] = None,
        fallback_actions: Sequence[Any] = (),
        caution_override: Optional[Any] = None,
        approval_meta: Optional[dict[str, Any]] = None,
    ) -> None:
        if not default_actions:
            raise ValueError("default_actions must not be empty")
        self._default = [_coerce(a) for a in default_actions]
        self._rules = {
            str(k): [_coerce(a) for a in v] for k, v in (state_rules or {}).items()
        }
        self._fallback = [_coerce(a) for a in fallback_actions]
        self._caution = _coerce(caution_override) if caution_override is not None else None
        self._approval_meta = dict(approval_meta or {})
        self._default_idx = 0
        self._rule_idx: dict[str, int] = {}
        self._fallback_used = 0
        self.calls = 0
        self.last_context: Optional[dict[str, Any]] = None

    def _with_approval(self, action: ProposedAction) -> ProposedAction:
        if self._approval_meta and action.action_type in ("delete", "submit", "send"):
            meta = dict(action.meta)
            meta.update(self._approval_meta)
            return ProposedAction(action.action_type, action.target_key, action.text, meta)
        return action

    def __call__(self, context: dict[str, Any]) -> ProposedAction:
        self.calls += 1
        self.last_context = context
        # 1) 海马体避坑：检索到 caution 教训且配置了覆盖动作 → 优先采纳。
        if self._caution is not None and context.get("has_caution"):
            return self._with_approval(self._caution)
        # 2) 被拦截或停滞换策略 → 取下一个未用过的 fallback。
        gate = str(context.get("last_gate_decision", ""))
        stagnant_switch = (
            context.get("stagnation_level") == "switch_strategy"
            and context.get("stagnation_stagnant")
        )
        if (gate in _BLOCKED or stagnant_switch) and self._fallback_used < len(self._fallback):
            action = self._fallback[self._fallback_used]
            self._fallback_used += 1
            return self._with_approval(action)
        # 3) 状态规则命中 → 按序取规则动作。
        fp = str(context.get("state_digest_fp", ""))
        if fp and fp in self._rules:
            seq = self._rules[fp]
            idx = self._rule_idx.get(fp, 0)
            self._rule_idx[fp] = idx + 1
            return self._with_approval(seq[idx % len(seq)])
        # 4) 默认循环。
        action = self._default[self._default_idx % len(self._default)]
        self._default_idx += 1
        return self._with_approval(action)