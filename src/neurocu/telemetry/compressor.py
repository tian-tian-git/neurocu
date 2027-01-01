"""TrajectoryToSkillCompressor：把一次成功录制轨迹提炼为可复用技能步骤。

核心语义化升级原则（防止技能跨会话失效）：
- **绝不用 by="index" 作为长期技能首选引用**（UI 增删一行 index 全乱）；
- 优先级：`automation_id`（非空且长度 ≤80、不像纯随机数字长串） >
  精确唯一 `name` + `context_hint`（父链前 2 个非空名称拼接） >
  `by_point` 兜底并标 ``meta["low_confidence_ref"] = True``；
- 只保留验证通过且 ``evidence_level >= min_evidence_level``（默认 L4）的步骤；
  无 verification 即便 result.ok=True 也只视为 L2，默认剔除；
- critical 动作被录制器脱敏后的 ``<REDACTED_CRITICAL_TEXT>`` 占位**绝不还原**，
  在技能步骤 ``meta["requires_text_refill"] = True`` 提示执行前人工重填。
"""
from __future__ import annotations

from typing import Any, Optional

from neurocu.contracts import ActionType, MotorAction, TargetRef

from .recorder import REDACTED, REDACTED_CRITICAL_TEXT

VALID_ACTION_TYPES = frozenset(a.value for a in ActionType)


def _is_random_numeric_aid(aid: str) -> bool:
    return aid.isdigit() and len(aid) >= 16


def _parent_hint(element: dict) -> str:
    chain = element.get("parent_chain") or []
    if isinstance(chain, str):
        parts = [p.strip() for p in chain.split(">") if p.strip()]
    elif isinstance(chain, (list, tuple)):
        parts = [str(p).strip() for p in chain if str(p).strip()]
    else:
        parts = []
    return " > ".join(parts[:2])


def _element_names(data: dict) -> list[str]:
    els = data.get("ui_elements") or []
    if not isinstance(els, (list, tuple)):
        return []
    return [str((el.get("name") or "")).strip() for el in els if isinstance(el, dict)]


class TrajectoryToSkillCompressor:
    """action_proposed / action_executed / verification 配对提炼器。"""

    def __init__(self, min_evidence_level: int = 4) -> None:
        self.min_evidence_level = int(min_evidence_level)

    @staticmethod
    def _ordered_event_pairs(events: list[dict]) -> list[tuple[int, dict]]:
        """按数值 seq（非数值排末尾）与原索引稳定排序，避免混型 seq 比较抛 TypeError。"""
        def sort_key(pair: tuple[int, dict]) -> tuple:
            raw = pair[1].get("seq")
            if isinstance(raw, bool) or not isinstance(raw, (int, float)) or raw != raw:
                rank: float | int = float("inf")
            else:
                rank = raw
            return (rank, pair[0])

        return sorted(
            ((i, e) for i, e in enumerate(events) if isinstance(e, dict)),
            key=sort_key,
        )

    @classmethod
    def _snapshot_before(cls, events: list[dict], seq: int) -> Optional[list[str]]:
        """取当前动作之前最近一次 packet_observed 的 UI 名称快照，用于唯一性判定。"""
        names: Optional[list[str]] = None
        for _, event in cls._ordered_event_pairs(events):
            ev_seq = event.get("seq")
            if isinstance(ev_seq, (int, float)) and not isinstance(ev_seq, bool):
                if not ev_seq < seq:
                    break
            elif event.get("type") == "packet_observed":
                continue
            if event.get("type") == "packet_observed":
                data = event.get("data") or {}
                if isinstance(data, dict) and "ui_elements" in data:
                    names = _element_names(data)
        return names

    @classmethod
    def _pair_events(cls, events: list[dict]) -> list[dict]:
        ordered_pairs = cls._ordered_event_pairs(events)
        records: list[dict] = []
        pending: Optional[dict] = None
        for _, event in ordered_pairs:
            etype = event.get("type")
            data = event.get("data") or {}
            if not isinstance(data, dict):
                data = {}
            if etype == "action_proposed":
                pending = event
            elif etype == "action_executed" and pending is not None:
                proposed_data = pending.get("data") or {}
                raw_action = proposed_data.get("action") if isinstance(proposed_data, dict) else None
                action = dict(raw_action) if isinstance(raw_action, dict) else {}
                if isinstance(data.get("action"), dict):
                    action.update(data["action"])
                target_element = (
                    data.get("target_element")
                    or (proposed_data.get("target_element") if isinstance(proposed_data, dict) else None)
                )
                records.append({
                    "seq": event.get("seq"),
                    "action": action,
                    "executed_data": data,
                    "target_element": target_element,
                    "verification": None,
                })
                pending = None
            elif etype == "verification" and records:
                records[-1]["verification"] = event
        return records

    def _upgrade_target(
        self,
        action: dict,
        element: Optional[dict],
        snapshot_names: Optional[list[str]],
    ) -> tuple[bool, dict]:
        """返回 (是否升级为语义引用, 需写回 action 的字段 dict)。"""
        raw_meta = action.get("meta")
        meta = dict(raw_meta) if isinstance(raw_meta, dict) else {}
        if isinstance(element, dict):
            aid = str(element.get("aid") or element.get("automation_id") or "").strip()
            if aid and len(aid) <= 80 and not _is_random_numeric_aid(aid):
                ref = TargetRef("automation_id", aid)
                return True, {"target": ref.to_dict(), "x": None, "y": None, "meta": meta}

            name = str(element.get("name") or "").strip()
            is_unique = True
            if snapshot_names is not None:
                is_unique = snapshot_names.count(name) <= 1
            if name and is_unique:
                ref = TargetRef("name", name, _parent_hint(element))
                return True, {"target": ref.to_dict(), "x": None, "y": None, "meta": meta}

        # 像素兜底：index 在长期技能中不稳定，有 x/y 则降级为 by_point 并标低置信
        target = action.get("target")
        x, y = action.get("x"), action.get("y")
        if x is not None and y is not None:
            try:
                target = TargetRef.by_point(float(x), float(y)).to_dict()
            except (TypeError, ValueError, OverflowError):
                pass
        meta["low_confidence_ref"] = True
        return False, {"target": target, "meta": meta}

    def compress_events(self, events: list[dict]) -> dict:
        """提炼技能步骤，返回含 steps / 计数统计的 dict；畸形事件安全降级/丢弃而不抛底层异常。"""
        safe_events = [e for e in (events if isinstance(events, (list, tuple)) else []) if isinstance(e, dict)]
        records = self._pair_events(safe_events)
        steps: list[dict] = []
        dropped = 0
        semantic_ref_count = 0
        pixel_fallback_count = 0

        for record in records:
            verification = record["verification"]
            vdata = (verification.get("data") or {}) if verification else {}
            if not isinstance(vdata, dict):
                vdata = {}
            rdata = record["executed_data"].get("result") or {}
            if not isinstance(rdata, dict):
                rdata = {}
            passed = vdata.get("passed")
            if verification is not None:
                ev = vdata.get("evidence_level", rdata.get("evidence_level", 0))
                try:
                    evidence_level = int(ev)
                except (TypeError, ValueError, OverflowError):
                    evidence_level = 0
            else:
                # 无 verification 但 result.ok=True 也只按 L2 计，默认不够格
                evidence_level = 2

            if verification is not None and passed is not True:
                dropped += 1
                continue
            if evidence_level < self.min_evidence_level:
                dropped += 1
                continue

            action = dict(record["action"])
            raw_type = action.get("action_type") or action.get("action") or action.get("type")
            action_type = str(raw_type or "").strip().lower()
            if action_type not in VALID_ACTION_TYPES:
                dropped += 1
                continue
            action["action_type"] = action_type

            raw_seq = record.get("seq")
            seq = (
                int(raw_seq)
                if isinstance(raw_seq, (int, float))
                and not isinstance(raw_seq, bool)
                and float("-inf") < raw_seq < float("inf")
                else 0
            )
            snapshot = self._snapshot_before(safe_events, seq)
            upgraded, updates = self._upgrade_target(action, record["target_element"], snapshot)
            action.update(updates)
            raw_meta = action.get("meta")
            meta = dict(raw_meta) if isinstance(raw_meta, dict) else {}
            if upgraded:
                meta["semantic_ref"] = True
                semantic_ref_count += 1
            else:
                pixel_fallback_count += 1

            risk = str(action.get("risk") or "normal").strip().lower()
            text = str(action.get("text") or "")
            if risk == "critical" and (
                REDACTED_CRITICAL_TEXT in text or REDACTED in text or "<REDACTED" in text
            ):
                meta["requires_text_refill"] = True
            action["meta"] = meta

            try:
                motor_action = MotorAction.from_dict(action)
            except (ValueError, KeyError, TypeError, OverflowError):
                dropped += 1
                if upgraded:
                    semantic_ref_count -= 1
                else:
                    pixel_fallback_count -= 1
                continue
            steps.append(motor_action.to_dict())

        return {
            "steps": steps,
            "kept_count": len(steps),
            "dropped_unverified_count": dropped,
            "semantic_ref_count": semantic_ref_count,
            "pixel_fallback_count": pixel_fallback_count,
        }
