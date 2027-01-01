# -*- coding: utf-8 -*-
"""working_memory.types —— 冻结数据类型与共享纯工具（纯标准库、确定性）。

设计取舍
--------
- 所有公开数据类 ``frozen=True``：外部拿到的是不可变记录，无法就地改坏内部状态。
  ``Subgoal.meta`` 是 dict（JSON 安全值），存储层在出入口都做深拷贝，杜绝别名泄漏。
- ``EpisodicTrace.context_tags`` 入参接受 ``list[str]``，内部冻结为 ``tuple[str, ...]``，
  snapshot/JSON 导出时还原为 list，保证「冻结安全」与「JSON 可序列化」兼得。
- 排序/淘汰一律使用内部单调序号 ``seq``，``created_at`` 仅作记录与轻微时间衰减，
  因此时钟回拨（非单调时间戳）不影响淘汰顺序与可复现性。
"""
from __future__ import annotations

import json
import math
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

__all__ = [
    "Subgoal",
    "StepRecord",
    "EvictionEvent",
    "EpisodicTrace",
    "RetrievedExperience",
    "DEFAULT_SENSITIVE_MARKERS",
    "DEFAULT_SUMMARY_LIMIT",
    "is_sensitive_key",
    "sanitize_meta",
    "find_sensitive_key",
    "truncate_summary",
    "tokenize",
]

#: 默认敏感键标记：meta 键名（不区分大小写）含任一子串即整键剔除（键与值都不外泄）。
DEFAULT_SENSITIVE_MARKERS: tuple[str, ...] = ("password", "token", "api_key", "secret")

#: 动作-观察摘要与 lesson 的默认截断长度（防 token 爆炸）。
DEFAULT_SUMMARY_LIMIT = 120

_ASCII_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")


# ---------------------------------------------------------------------------
# 纯工具函数
# ---------------------------------------------------------------------------
def _normalize_key_text(key: str) -> str:
    """键名归一化：Unicode NFKC（全角/兼容字符折叠）→ 剔除 Cf 格式字符（ZWSP/BOM/RLO 等）→ lower。

    与 telemetry.recorder._secret_match_key 同口径，防止全角或不可见字符绕过敏感键脱敏。
    """
    s = unicodedata.normalize("NFKC", str(key))
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Cf")
    return s.lower()


def _compact_key(key: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", _normalize_key_text(key))


def is_sensitive_key(key: str, markers: Sequence[str] = DEFAULT_SENSITIVE_MARKERS) -> bool:
    """键名（NFKC + 去 Cf + lower / 去分隔符后）包含任一敏感标记子串即视为敏感。

    同时覆盖 camelCase、连字符、点分、全角与零宽字符变体写法：api_key 标记可命中
    apiKey、x-api-key、api.key、ａｐｉ＿ｋｅｙ、pass\u200bword 等键名。
    """
    lowered = _normalize_key_text(key)
    compact = _compact_key(lowered)
    for m in markers:
        ms = _normalize_key_text(m)
        if ms in lowered:
            return True
        mc = _compact_key(ms)
        if mc and mc in compact:
            return True
    return False


_DROP = object()


def _sanitize_json_value(value: Any, markers: Sequence[str]) -> Any:
    """递归剔除任意嵌套层级（dict / list / tuple）中带敏感标记的键。"""
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for k, v in value.items():
            if not isinstance(k, str) or is_sensitive_key(k, markers):
                continue
            sv = _sanitize_json_value(v, markers)
            if sv is not _DROP:
                out[k] = sv
        return out
    if isinstance(value, (list, tuple)):
        items: list[Any] = []
        for item in value:
            sv = _sanitize_json_value(item, markers)
            if sv is not _DROP:
                items.append(sv)
        return items
    try:
        encoded = json.dumps(value, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError):
        return _DROP
    return json.loads(encoded)


def find_sensitive_key(value: Any, markers: Sequence[str] = DEFAULT_SENSITIVE_MARKERS) -> str | None:
    """递归查找任意层级 dict 中的敏感键，命中返回键名，否则 None（restore 校验用）。"""
    if isinstance(value, Mapping):
        for k, v in value.items():
            if isinstance(k, str) and is_sensitive_key(k, markers):
                return k
            hit = find_sensitive_key(v, markers)
            if hit is not None:
                return hit
    elif isinstance(value, (list, tuple)):
        for item in value:
            hit = find_sensitive_key(item, markers)
            if hit is not None:
                return hit
    return None


def sanitize_meta(
    meta: Mapping[str, Any] | None,
    markers: Sequence[str] = DEFAULT_SENSITIVE_MARKERS,
) -> dict[str, Any]:
    """只保留 ``str -> JSON 可序列化值`` 的键值对。

    - 含敏感标记的键整键剔除（含任意嵌套层级 dict/list 中的敏感键，键与值都不进入存储/快照/上下文包）；
    - 非字符串键、不可 JSON 序列化（含 NaN/Inf）的值静默丢弃；
    - 通过 JSON 往返做深拷贝与规范化（tuple→list），杜绝外部别名修改。
    """
    out: dict[str, Any] = {}
    if not isinstance(meta, Mapping):
        return out
    for k, v in meta.items():
        if not isinstance(k, str) or is_sensitive_key(k, markers):
            continue
        sv = _sanitize_json_value(v, markers)
        if sv is _DROP:
            continue
        out[k] = sv
    return out


def truncate_summary(text: str, limit: int = DEFAULT_SUMMARY_LIMIT) -> str:
    """截断到 ``len <= limit``；超长时保留前 ``limit-1`` 字符并追加省略号 '…'。"""
    if not isinstance(text, str):
        raise TypeError("text must be str")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("limit must be a positive int")
    if len(text) <= limit:
        return text
    return text[: limit - 1] + "…"


def tokenize(text: str) -> set[str]:
    """确定性分词：ASCII 词（小写字母/数字/下划线）+ 中文连续段 bigram。

    单字中文段保留单字。无随机、无外部依赖，同输入必同输出。
    """
    if not isinstance(text, str):
        raise TypeError("text must be str")
    lowered = text.lower()
    tokens: set[str] = set(_ASCII_TOKEN_RE.findall(lowered))
    for run in _CJK_RUN_RE.findall(lowered):
        if len(run) == 1:
            tokens.add(run)
        else:
            tokens.update(run[i : i + 2] for i in range(len(run) - 1))
    return tokens


# ---------------------------------------------------------------------------
# 冻结数据类型
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Subgoal:
    """前额叶子目标栈条目。``seq`` 为全局单调压栈序号（淘汰排序键）。"""

    title: str
    meta: dict[str, Any] = field(default_factory=dict)  # 已脱敏、JSON 安全
    seq: int = 0
    pinned: bool = False
    created_at: float = 0.0


@dataclass(frozen=True)
class StepRecord:
    """最近动作-观察环形条目。``target_summary`` 入库时已截断到 summary_limit。"""

    action_type: str
    target_summary: str
    outcome: str
    state_digest: str | None
    pinned: bool
    seq: int
    created_at: float


@dataclass(frozen=True)
class EvictionEvent:
    """容量/栈深淘汰事件记录（kind: step|subgoal；reason 见 store.py）。"""

    kind: str
    reason: str
    title: str
    seq: int
    at: float
    pinned: bool = False


@dataclass(frozen=True)
class EpisodicTrace:
    """海马体式情景经验。outcome ∈ {success, failure, partial}。"""

    id: str
    context_tags: tuple[str, ...]
    ui_signature: str
    goal: str
    outcome: str
    lesson: str
    created_at: float
    success_count: int = 0
    fail_count: int = 0


@dataclass(frozen=True)
class RetrievedExperience:
    """检索命中结果：score ∈ [0,1]，caution=True 提示避坑（lesson 为教训）。"""

    trace_id: str
    score: float
    caution: bool
    lesson: str
    outcome: str
    goal: str
    context_tags: tuple[str, ...]
    ui_signature: str
    success_count: int
    fail_count: int


# ---------------------------------------------------------------------------
# restore 白名单校验共享工具（任何不合法一律 ValueError，先校验后原子替换）
# ---------------------------------------------------------------------------
def req_int(value: Any, name: str, lo: int, hi: int) -> int:
    """严格整数校验：拒绝 bool / float / 数字字符串。"""
    if isinstance(value, bool) or not isinstance(value, int) or not (lo <= value <= hi):
        raise ValueError(f"{name} must be int in [{lo}, {hi}], got {value!r}")
    return value


def req_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be bool, got {value!r}")
    return value


def req_str(value: Any, name: str, maxlen: int, allow_empty: bool = False) -> str:
    if not isinstance(value, str) or len(value) > maxlen or (not allow_empty and not value):
        raise ValueError(f"{name} must be str (len<={maxlen}, allow_empty={allow_empty})")
    return value


def req_finite(value: Any, name: str) -> float:
    """有限实数（int/float，拒绝 bool/NaN/Inf）；允许负数与非单调时间戳。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return float(value)


def req_json_value(value: Any, name: str) -> Any:
    """值必须 JSON 可序列化（禁 NaN/Inf），返回规范化深拷贝。"""
    try:
        encoded = json.dumps(value, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} is not JSON-serializable: {exc}") from exc
    return json.loads(encoded)


def norm_tags(tags: Iterable[str], name: str = "context_tags") -> tuple[str, ...]:
    """标签规范化：str 校验 → strip → lower → 去空 → 去重（保持首次出现顺序）。"""
    if isinstance(tags, (str, bytes)) or not isinstance(tags, Iterable):
        raise ValueError(f"{name} must be a list/tuple of str")
    out: list[str] = []
    seen: set[str] = set()
    for t in tags:
        if not isinstance(t, str):
            raise ValueError(f"{name} items must be str, got {t!r}")
        norm = t.strip().lower()
        if norm and norm not in seen:
            seen.add(norm)
            out.append(norm)
    return tuple(out)
