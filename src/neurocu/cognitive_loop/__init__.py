# -*- coding: utf-8 -*-
"""cognitive_loop —— NeuroCU R4.5 候选模块：仿生人脑闭环编排器。

把主树 working_memory（前额叶 + 海马体）、stagnation_guard（停滞监督）与
安全门控（白名单/禁区/审批 fail-closed）串成完整认知回路：
感知定向 → 联想回忆 → planner 提议 → 先审后行安全闸 → 运动执行（注入
executor，默认零真实键鼠）→ 预测编码验证与反馈学习 → 硬预算停机。

纯 Python 标准库 + 只读 import 主树真实类；零网络、零大模型 API、零真实输入；
threading.RLock 线程安全；全部审计/摘要经主树 sanitize_meta 脱敏。
"""
from __future__ import annotations

from .types import (
    BLOCKED_GATES,
    GATE_BLOCKED_FORBIDDEN,
    GATE_BLOCKED_STAGNATION,
    GATE_BLOCKED_WHITELIST,
    GATE_EXECUTED,
    GATE_HALTED,
    GATE_NEEDS_APPROVAL,
    GATE_PLANNER_EMPTY,
    GATE_PLANNER_ERROR,
    GATE_PLANNER_INVALID,
    CognitiveConfig,
    EpisodeResult,
    ProposedAction,
    StepTrace,
    proposal_digest,
    proposal_summary,
)
from .orchestrator import CognitiveDryRunExecutor, CognitiveOrchestrator
from .planners import RuleBasedSimPlanner

__all__ = [
    "CognitiveOrchestrator",
    "CognitiveDryRunExecutor",
    "CognitiveConfig",
    "ProposedAction",
    "StepTrace",
    "EpisodeResult",
    "RuleBasedSimPlanner",
    "proposal_digest",
    "proposal_summary",
    "BLOCKED_GATES",
    "GATE_EXECUTED",
    "GATE_BLOCKED_WHITELIST",
    "GATE_BLOCKED_FORBIDDEN",
    "GATE_BLOCKED_STAGNATION",
    "GATE_NEEDS_APPROVAL",
    "GATE_HALTED",
    "GATE_PLANNER_EMPTY",
    "GATE_PLANNER_ERROR",
    "GATE_PLANNER_INVALID",
]

__version__ = "0.1.0"