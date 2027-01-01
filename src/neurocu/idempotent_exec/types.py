# -*- coding: utf-8 -*-
"""步骤规格、事务上下文、槽位替换与幂等键辅助（纯标准库）。"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from typing import Any

SLOT_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
SLOT_PATTERN = re.compile(r"\$\{([^{}]*)\}")
CHECKPOINT_VERSION = 1


class SlotResolutionError(ValueError):
    """槽位缺失、类型不安全或路径非法时抛出，拒绝带未解析变量执行。"""


class CheckpointError(ValueError):
    """checkpoint 快照格式非法或版本不兼容时抛出。"""


def _validate_slot_value(name: str, value: Any) -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise SlotResolutionError(f"slot {name!r}: non-finite float is not JSON-safe")
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            _validate_slot_value(name, item)
        return
    if isinstance(value, dict):
        for k, v in value.items():
            if not isinstance(k, str):
                raise SlotResolutionError(f"slot {name!r}: non-string dict key")
            _validate_slot_value(name, v)
        return
    raise SlotResolutionError(f"slot {name!r}: unsupported value type {type(value).__name__}")


def resolve_slots(obj: Any, slots: dict[str, Any]) -> Any:
    """递归替换 ``${name}``；严格校验槽位名安全、存在性与标量嵌入类型。"""
    if isinstance(obj, str):
        matches = SLOT_PATTERN.findall(obj)
        if not matches:
            return obj
        out: Any = obj
        for name in matches:
            if not SLOT_NAME_RE.match(name):
                raise SlotResolutionError(f"unsafe slot name: {name!r}")
            if name not in slots:
                raise SlotResolutionError(f"missing slot: {name!r}")
            value = slots[name]
            _validate_slot_value(name, value)
            token = "${" + name + "}"
            if out == token:
                out = copy.deepcopy(value)  # 整串替换保留原始类型
            else:
                if isinstance(value, (dict, list, tuple)) or value is None:
                    raise SlotResolutionError(
                        f"slot {name!r} of type {type(value).__name__} cannot be embedded in a string"
                    )
                out = out.replace(token, str(value))
        if isinstance(out, str) and SLOT_PATTERN.search(out):
            raise SlotResolutionError("unresolved slot expression remains")
        return out
    if isinstance(obj, dict):
        resolved: dict[Any, Any] = {}
        for k, v in obj.items():
            rk = resolve_slots(k, slots)
            if rk in resolved:
                raise SlotResolutionError(f"slot substitution produced duplicate dict key: {rk!r}")
            resolved[rk] = resolve_slots(v, slots)
        return resolved
    if isinstance(obj, list):
        return [resolve_slots(v, slots) for v in obj]
    if isinstance(obj, tuple):
        return tuple(resolve_slots(v, slots) for v in obj)
    return obj


def canonical_json(obj: Any) -> str:
    """确定性规范化 JSON（键排序、无多余空白、允许非 ASCII）。"""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, default=str)


def make_idempotency_key(task_id: str, step_id: str, resolved_action: dict[str, Any]) -> str:
    """规范化 JSON 的 sha256 前 16 位；字段顺序不同的相同动作得到相同 key。"""
    payload = canonical_json({"task_id": task_id, "step_id": step_id,
                              "action": resolved_action})
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class MemoKey:
    """幂等键记录（任务 + 步骤 + 规范化动作摘要）。"""

    task_id: str
    step_id: str
    key: str

    @classmethod
    def from_action(cls, task_id: str, step_id: str, resolved_action: dict[str, Any]) -> "MemoKey":
        return cls(task_id=task_id, step_id=step_id,
                   key=make_idempotency_key(task_id, step_id, resolved_action))


@dataclass
class StepSpec:
    """一个 GUI 步骤：动作、幂等探针、可选后置校验、可选补偿与可逆性标记。

    ``precondition_probe`` 同时作为默认后置核验探针；若提供 ``postcondition``
    则后置核验优先使用 ``postcondition``；两者都为空时按动作目标字段做默认核验。
    """

    step_id: str
    action: dict[str, Any]
    precondition_probe: dict[str, Any] | None = None
    on_done_value_key: str | None = None
    max_attempts: int = 3
    compensate: dict[str, Any] | None = None
    reversible: bool = True
    postcondition: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.step_id, str) or not self.step_id.strip():
            raise ValueError("step_id must be a non-empty string")
        self.step_id = self.step_id.strip()
        if not isinstance(self.action, dict) or not isinstance(self.action.get("op"), str) or not self.action.get("op"):
            raise ValueError("action must be a dict containing non-empty string 'op'")
        for pname, pval in (("precondition_probe", self.precondition_probe),
                            ("postcondition", self.postcondition)):
            if pval is not None and (not isinstance(pval, dict) or not pval.get("kind")):
                raise ValueError(f"{pname} must be a dict with 'kind' or None")
        if self.compensate is not None:
            if not isinstance(self.compensate, dict) or not isinstance(self.compensate.get("op"), str) or not self.compensate.get("op"):
                raise ValueError("compensate must be a dict containing non-empty string 'op'")
        if isinstance(self.max_attempts, bool) or not isinstance(self.max_attempts, int) or self.max_attempts < 1:
            raise ValueError("max_attempts must be an int >= 1")
        if not isinstance(self.reversible, bool):
            raise ValueError("reversible must be a bool")
        if self.on_done_value_key is not None and (
            not isinstance(self.on_done_value_key, str) or not self.on_done_value_key
        ):
            raise ValueError("on_done_value_key must be a non-empty string or None")

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "action": copy.deepcopy(self.action),
            "precondition_probe": copy.deepcopy(self.precondition_probe),
            "on_done_value_key": self.on_done_value_key,
            "max_attempts": self.max_attempts,
            "compensate": copy.deepcopy(self.compensate),
            "reversible": self.reversible,
            "postcondition": copy.deepcopy(self.postcondition),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "StepSpec":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})  # type: ignore[attr-defined]


@dataclass
class TxContext:
    """事务上下文：槽位参数、已完成步骤集合、输出与事件审计流。"""

    slots: dict[str, Any] = field(default_factory=dict)
    completed_steps: set[str] = field(default_factory=set)
    step_outputs: dict[str, Any] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)

    def add_event(self, event: dict[str, Any]) -> None:
        self.events.append(copy.deepcopy(event))

    def to_checkpoint(self) -> dict[str, Any]:
        """生成可 JSON 序列化的崩溃恢复快照；不可序列化时拒绝生成坏快照。"""
        snap = {
            "version": CHECKPOINT_VERSION,
            "slots": copy.deepcopy(self.slots),
            "completed_steps": sorted(self.completed_steps),
            "step_outputs": copy.deepcopy(self.step_outputs),
            "events": copy.deepcopy(self.events),
        }
        try:
            json.dumps(snap, ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise CheckpointError(f"checkpoint is not JSON-serializable: {exc}") from exc
        return snap

    @classmethod
    def from_checkpoint(cls, data: dict[str, Any]) -> "TxContext":
        if not isinstance(data, dict):
            raise CheckpointError("checkpoint must be a dict")
        if data.get("version") != CHECKPOINT_VERSION:
            raise CheckpointError(f"unsupported checkpoint version: {data.get('version')!r}")
        slots = data.get("slots", {})
        outputs = data.get("step_outputs", {})
        completed = data.get("completed_steps", [])
        events = data.get("events", [])
        if not (isinstance(slots, dict) and isinstance(outputs, dict)
                and isinstance(completed, list) and isinstance(events, list)):
            raise CheckpointError("checkpoint field types invalid")
        if not all(isinstance(s, str) for s in completed):
            raise CheckpointError("completed_steps must contain strings")
        if not all(isinstance(k, str) for k in list(slots) + list(outputs)):
            raise CheckpointError("slots and step_outputs keys must be strings")
        if not all(isinstance(e, dict) for e in events):
            raise CheckpointError("events must contain dicts")
        return cls(slots=copy.deepcopy(slots), completed_steps=set(completed),
                   step_outputs=copy.deepcopy(outputs), events=copy.deepcopy(events))
