"""skill_distiller.distiller — 把成功慢轨迹蒸馏成参数化技能宏。

- 只保留 success=True 的步骤（on_failure="skip" 跳过 / "error" 报错）。
- 每个目标元素生成按稳定性排序的多策略 LocatorSpec：
  automation_id > role_and_name（name 稳定时）> role_and_path（祖先消歧）
  > relative_text_anchor；裸 bbox 永远最后、且仅同分辨率兜底。
- macro_id = 内容规范化 JSON 的 sha256 前 12 位（确定性、幂等）。
- 命中敏感动作词（删除/支付/提交…）自动 requires_approval=True。
"""
from __future__ import annotations

import hashlib
import json

from .schema import (
    DEFAULT_SENSITIVE_TERMS, FALLBACK_MARKER, MAX_ANCESTORS,
    ElementSnapshot, LocatorSpec, MacroStep, SkillMacro, TraceStep,
)
from .slots import extract_slots, is_generalized_name, parameterize_postcondition, parameterize_text

# 宏级安全禁词：出现在任何绑定后的输入值中即拒绝执行（防路径穿越注入等）。
DEFAULT_FORBIDDEN_TERMS = ("..", "\x00")
DEFAULT_TIMEOUT_MS = 3000
DEFAULT_MAX_STEPS = 64


def _build_locator_spec(target: ElementSnapshot, slot_values) -> LocatorSpec:
    locators = []
    if target.automation_id:
        locators.append({"kind": "automation_id", "value": target.automation_id})
    if target.name and not is_generalized_name(target.name, slot_values):
        locators.append({"kind": "role_and_name", "role": target.role, "name": target.name})
    if target.ancestors:
        path = [dict(a) for a in target.ancestors[:MAX_ANCESTORS]]
        loc = {"kind": "role_and_path", "role": target.role, "name": target.name, "path": path}
        if target.sibling_index is not None:
            loc["sibling_index"] = target.sibling_index
        locators.append(loc)
    # 相对文本锚点：取最近的、带稳定文本的祖先作为锚（如字段标签「文件名」）。
    anchor = None
    for a in target.ancestors[:MAX_ANCESTORS]:
        if a.get("name") and not is_generalized_name(a["name"], slot_values):
            anchor = a["name"]
            break
    if anchor is not None:
        locators.append({"kind": "relative_text_anchor", "anchor": anchor,
                         "offset_dir": "below", "role": target.role})

    fallback = None
    recorded = None
    if target.bbox is not None and target.screen_size is not None:
        fallback = {"kind": "bbox", FALLBACK_MARKER: True, "bbox": list(target.bbox)}
        recorded = list(target.screen_size)
    return LocatorSpec(locators=locators, fallback=fallback, recorded_screen_size=recorded)


def _touches_sensitive(step: TraceStep, terms) -> bool:
    haystacks = []
    if step.target is not None:
        haystacks.append(step.target.name or "")
        haystacks.append(step.target.automation_id or "")
    if step.input_value:
        haystacks.append(step.input_value)
    for text in haystacks:
        low = text.lower()
        for term in terms:
            if term.lower() in low:
                return True
    return False


def canonical_json(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


class SkillDistiller:
    """轨迹 → 参数化技能宏。"""

    def __init__(self, sensitive_terms=None, forbidden_terms=None, timeout_ms=DEFAULT_TIMEOUT_MS):
        self.sensitive_terms = tuple(sensitive_terms) if sensitive_terms is not None else DEFAULT_SENSITIVE_TERMS
        self.forbidden_terms = tuple(forbidden_terms) if forbidden_terms is not None else DEFAULT_FORBIDDEN_TERMS
        self.timeout_ms = timeout_ms

    def distill(self, traces, name: str, slot_hints=None, on_failure: str = "skip") -> SkillMacro:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("宏 name 必须是非空字符串")
        if on_failure not in ("skip", "error"):
            raise ValueError("on_failure 只能是 'skip' 或 'error'")
        steps_in = [t if isinstance(t, TraceStep) else TraceStep.from_dict(t) for t in traces]
        if not steps_in:
            raise ValueError("轨迹为空，无法蒸馏")

        kept = []
        for t in steps_in:
            if t.success:
                kept.append(t)
            elif on_failure == "error":
                raise ValueError(f"轨迹第 {t.step_index} 步 success=False，拒绝蒸馏（on_failure='error'）")
        if not kept:
            raise ValueError("轨迹中没有 success=True 的步骤，无法蒸馏")

        extraction = extract_slots(kept, slot_hints)
        slots = extraction["slots"]
        value_to_slot = {v: k for k, v in extraction["values"].items()}
        slot_values = list(extraction["values"].values())

        macro_steps = []
        requires_approval = False
        for new_index, t in enumerate(kept):
            spec = _build_locator_spec(t.target, slot_values) if t.target is not None else None
            input_value = parameterize_text(t.input_value, value_to_slot) if t.input_value is not None else None
            post = parameterize_postcondition(t.postcondition, value_to_slot)
            guard = {"target_visible": True, "forbidden_terms": list(self.forbidden_terms)}
            macro_steps.append(MacroStep(
                step_index=new_index, action_type=t.action_type, locator_spec=spec,
                input_value=input_value, guard=guard, postcondition=post, timeout_ms=self.timeout_ms,
            ))
            if _touches_sensitive(t, self.sensitive_terms):
                requires_approval = True

        content = {
            "name": name, "version": 1,
            "slots": {k: dict(v) for k, v in slots.items()},
            "steps": [s.to_dict() for s in macro_steps],
            "safety": {"forbidden_terms": list(self.forbidden_terms),
                       "max_steps": DEFAULT_MAX_STEPS, "requires_approval": requires_approval},
        }
        macro_id = hashlib.sha256(canonical_json(content).encode("utf-8")).hexdigest()[:12]
        return SkillMacro(macro_id=macro_id, name=name, version=1,
                          slots=slots, steps=macro_steps, safety=content["safety"])
