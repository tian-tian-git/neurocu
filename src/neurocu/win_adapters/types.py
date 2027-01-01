# -*- coding: utf-8 -*-
"""win_adapters.types —— 动作计划核心数据结构（纯标准库、确定性、可审计）。

契约要点
--------
- ``PlanStep`` 为不可变 dataclass；``kind`` / ``risk_level`` 白名单在
  ``__post_init__`` 强校验，非法值一律抛 ``ValueError``（fail-closed）。
  附加结构校验：``seq`` 必须为 >=1 的整数；``wait_ms`` 的 ``text`` 必须是非负
  整数毫秒字符串；``click_point`` 必须携带已解析 ``point``；``hotkey`` /
  ``press_key`` 必须携带非空 ``keys``。
- ``PlanBundle.to_json()`` 使用 ``json.dumps(..., ensure_ascii=False,
  sort_keys=True)``，同输入必同字节输出（确定性 100% 可复现）。
- ``redacted_dict()`` 审计导出契约：``steps[*].text`` 一律只保留长度占位
  ``f"<text len={len(t)}>"``（空串保留空串），任何输入原文绝不进入审计导出；
  ``expect_hint`` / ``warnings`` / ``goal_summary`` 中含
  password|token|secret|密码|口令 的行整行替换为 ``[已脱敏]``；
  ``meta`` 递归剔除敏感键（键与值都不外泄）。普通 ``to_dict()`` 保留
  ``text`` 原文供上层执行器使用。
- ``PlanBundle.forbidden_blocked=True`` 时强制 ``steps=[]``（构造期校验，
  违反抛 ``ValueError``），保证被拒绝的意图绝不携带任何可执行步骤。
"""
from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass, field
from typing import Any, Optional

#: PlanStep.kind 白名单（其余一律禁止构造）。
ALLOWED_KINDS: frozenset[str] = frozenset(
    {"hotkey", "click_point", "type_text", "press_key", "wait_ms", "verify_text"}
)

#: PlanStep.risk_level 白名单。
ALLOWED_RISK_LEVELS: frozenset[str] = frozenset({"low", "medium", "high"})

#: 行内敏感标记（expect_hint / warnings / goal_summary 命中整行脱敏）。
SENSITIVE_LINE_MARKERS: tuple[str, ...] = ("password", "token", "secret", "密码", "口令")

#: meta 敏感键标记（键名含任一子串即整键剔除，键与值都不外泄）。
SENSITIVE_KEY_MARKERS: tuple[str, ...] = (
    "password", "token", "secret", "api_key", "密码", "口令",
)


def _mask_sensitive_lines(text: str) -> str:
    """含敏感标记的行整行替换为 [已脱敏]，其余行原样保留（确定性）。"""
    if not text:
        return text
    out: list[str] = []
    for line in str(text).split("\n"):
        low = line.casefold()
        if any(m in low for m in SENSITIVE_LINE_MARKERS):
            out.append("[已脱敏]")
        else:
            out.append(line)
    return "\n".join(out)


def _is_sensitive_key(key: str) -> bool:
    low = str(key).casefold()
    return any(m in low for m in SENSITIVE_KEY_MARKERS)


def _redact_meta(value: Any) -> Any:
    """递归剔除 meta 中敏感键；list/tuple 逐项递归；标量原样保留。"""
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for k, v in value.items():
            if not isinstance(k, str) or _is_sensitive_key(k):
                continue
            out[k] = _redact_meta(v)
        return out
    if isinstance(value, (list, tuple)):
        return [_redact_meta(v) for v in value]
    return value


@dataclass(frozen=True)
class PlanStep:
    """单个计划步骤（不可变；只生成计划，绝不自行执行）。

    字段语义按 kind 解释：
    - hotkey:     keys 为组合键，如 ("ctrl", "f")
    - click_point: point 为已解析屏幕物理像素中心 (cx, cy)
    - type_text:  text 为待输入原文（审计导出只留长度占位）
    - press_key:  keys 为单键序列，如 ("enter",)
    - wait_ms:    text 为非负整数毫秒字符串，如 "300"
    - verify_text: expect_hint 为执行后回读期望提示
    """

    seq: int
    kind: str
    target_role: str = ""
    point: Optional[tuple[float, float]] = None
    keys: tuple[str, ...] = ()
    text: str = ""
    expect_hint: str = ""
    risk_level: str = "low"
    requires_approval: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.seq, bool) or not isinstance(self.seq, int) or self.seq < 1:
            raise ValueError(f"seq must be an int >= 1, got {self.seq!r}")
        if self.kind not in ALLOWED_KINDS:
            raise ValueError(f"illegal kind {self.kind!r}; allowed: {sorted(ALLOWED_KINDS)}")
        if self.risk_level not in ALLOWED_RISK_LEVELS:
            raise ValueError(
                f"illegal risk_level {self.risk_level!r}; allowed: {sorted(ALLOWED_RISK_LEVELS)}"
            )
        if not isinstance(self.target_role, str):
            raise ValueError("target_role must be str")
        if not isinstance(self.text, str):
            raise ValueError("text must be str")
        if not isinstance(self.expect_hint, str):
            raise ValueError("expect_hint must be str")
        if not isinstance(self.requires_approval, bool):
            raise ValueError("requires_approval must be bool")
        # keys 归一化为 tuple[str, ...]
        if isinstance(self.keys, (list, tuple)):
            keys = tuple(self.keys)
        else:
            raise ValueError("keys must be a tuple/list of str")
        if any(not isinstance(k, str) or not k for k in keys):
            raise ValueError("keys entries must be non-empty str")
        object.__setattr__(self, "keys", keys)
        # point 归一化为 tuple[float, float] 或 None
        if self.point is not None:
            if not isinstance(self.point, (list, tuple)) or len(self.point) != 2:
                raise ValueError("point must be a 2-number tuple/list or None")
            try:
                px, py = float(self.point[0]), float(self.point[1])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"point must be numeric: {self.point!r}") from exc
            if not (math.isfinite(px) and math.isfinite(py)):
                raise ValueError("point must be finite")
            object.__setattr__(self, "point", (px, py))
        # kind 相关结构校验
        if self.kind == "wait_ms":
            if not self.text.isdigit():
                raise ValueError(f"wait_ms text must be a non-negative integer string, got {self.text!r}")
        if self.kind == "click_point" and self.point is None:
            raise ValueError("click_point requires a resolved point")
        if self.kind in ("hotkey", "press_key") and not self.keys:
            raise ValueError(f"{self.kind} requires non-empty keys")

    def to_dict(self) -> dict[str, Any]:
        """纯 JSON 可序列化 dict（元组转 list；text 保留原文供执行器）。"""
        return {
            "seq": self.seq,
            "kind": self.kind,
            "target_role": self.target_role,
            "point": list(self.point) if self.point is not None else None,
            "keys": list(self.keys),
            "text": self.text,
            "expect_hint": self.expect_hint,
            "risk_level": self.risk_level,
            "requires_approval": self.requires_approval,
        }


@dataclass
class PlanBundle:
    """一个语义意图编译出的完整动作计划包。

    ``forbidden_blocked=True`` 表示意图被白名单/安全校验整包拒绝，
    此时 ``steps`` 必为空列表（构造期强制校验）。
    ``meta`` 存放结构化摘要（如计算器 expected_result），应为 JSON 安全值。
    """

    app_key: str
    intent: str
    goal_summary: str
    steps: list[PlanStep] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    forbidden_blocked: bool = False
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.forbidden_blocked and self.steps:
            raise ValueError("forbidden_blocked bundle must have steps=[]")
        if not isinstance(self.app_key, str) or not isinstance(self.intent, str):
            raise ValueError("app_key and intent must be str")
        if not isinstance(self.goal_summary, str):
            raise ValueError("goal_summary must be str")
        if not isinstance(self.warnings, list) or any(not isinstance(w, str) for w in self.warnings):
            raise ValueError("warnings must be list[str]")
        if not isinstance(self.meta, dict):
            raise ValueError("meta must be dict")

    def to_dict(self) -> dict[str, Any]:
        return {
            "app_key": self.app_key,
            "intent": self.intent,
            "goal_summary": self.goal_summary,
            "steps": [s.to_dict() for s in self.steps],
            "warnings": list(self.warnings),
            "forbidden_blocked": self.forbidden_blocked,
            "meta": copy.deepcopy(self.meta),
        }

    def to_json(self) -> str:
        """稳定可复现 JSON：ensure_ascii=False + sort_keys=True。"""
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True)

    def redacted_dict(self) -> dict[str, Any]:
        """审计安全导出：text 只留长度占位，敏感行/敏感键一律脱敏。"""
        d = self.to_dict()
        d["goal_summary"] = _mask_sensitive_lines(d["goal_summary"])
        d["warnings"] = [_mask_sensitive_lines(w) for w in d["warnings"]]
        for s in d["steps"]:
            t = s["text"]
            s["text"] = "" if t == "" else f"<text len={len(t)}>"
            s["expect_hint"] = _mask_sensitive_lines(s["expect_hint"])
        d["meta"] = _redact_meta(self.meta)
        return d