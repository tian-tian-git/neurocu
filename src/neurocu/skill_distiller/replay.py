"""skill_distiller.replay — 宏执行与零模型回放状态机。

MacroRunner(executor) 注入 fake/真实执行器：
    find_controls() -> list[ElementSnapshot]
    perform(action_type, bbox_or_value, extra) -> bool
    check_postcondition(cond: dict) -> bool
可选：screen_size() -> (w, h)。

安全语义：
- 先做槽位完整性与类型校验（缺必填/int 非数字/filename 路径穿越 → invalid_slots，零动作）。
- requires_approval=True 且未批准 → needs_approval，零动作。
- 每步执行前 guard（禁词、目标可解析且可见）；执行后有限重试检查 postcondition。
- 任一步定位失败/歧义/perform=False/后置验证失败 → 立即停止后续所有步骤。
- dry_run=True 只做槽位校验 + 逐步模拟定位检查，绝不执行任何真实动作。
- 正常回放全程 llm_calls_used == 0。
"""
from __future__ import annotations

import re

from .schema import DATE_DAY_RE, DATE_MONTH_RE, DEFAULT_SENSITIVE_TERMS, SkillMacro
from .slots import bind_postcondition, bind_text, macro_slot_refs
from .resolver import resolve_locator

_INT_RE = re.compile(r"^[+-]?\d+$")
DEFAULT_POST_RETRIES = 3
# 安全基线禁词：无论宏的 guard/safety 声明是否被清空都必须生效（防篡改宏绕过路径穿越拦截）
_BASELINE_FORBIDDEN_TERMS = ("..", "\x00")


def validate_slot_values(macro: SkillMacro, slot_values):
    """返回 (resolved, errors)。类型严格：int 槽位拒绝 bool/浮点/数字字符串。"""
    if slot_values is None:
        slot_values = {}
    if not isinstance(slot_values, dict):
        return {}, ["slot_values 必须是 dict"]
    errors = []
    resolved = {}

    refs = macro_slot_refs(macro)
    for name in slot_values:
        if name not in macro.slots:
            errors.append(f"未知槽位: {name}")

    for name, spec in macro.slots.items():
        kind, required = spec["kind"], spec["required"]
        if name in slot_values:
            value = slot_values[name]
        elif required:
            errors.append(f"缺少必填槽位: {name}（required=True 必须显式提供，default 仅为录制建议值）")
            continue
        elif spec.get("default") is not None:
            value = spec["default"]
        else:
            if name in refs:
                errors.append(f"步骤引用了未提供且无默认值的槽位: {name}")
            continue

        if kind == "int":
            if isinstance(value, bool) or not isinstance(value, int):
                errors.append(f"槽位 {name} 需要 int，得到 {type(value).__name__}: {value!r}")
                continue
            resolved[name] = value
        else:
            if not isinstance(value, str):
                errors.append(f"槽位 {name} 需要 str，得到 {type(value).__name__}")
                continue
            if kind == "filename":
                if ".." in value or "\x00" in value:
                    errors.append(f"槽位 {name} 含路径穿越/非法字符（.. 或 \\0），拒绝: {value!r}")
                    continue
                if "/" in value or "\\" in value:
                    errors.append(f"槽位 {name} 是 filename，不允许包含路径分隔符: {value!r}")
                    continue
                if not value.strip():
                    errors.append(f"槽位 {name} 不能为空")
                    continue
            elif kind == "date":
                if not (DATE_MONTH_RE.match(value) or DATE_DAY_RE.match(value)):
                    errors.append(f"槽位 {name} 需要 YYYY-MM 或 YYYY-MM-DD 日期: {value!r}")
                    continue
            elif kind == "text":
                if "\x00" in value:
                    errors.append(f"槽位 {name} 含 \\0 非法字符")
                    continue
            resolved[name] = value
    return resolved, errors


class MacroRunner:
    """零模型回放状态机。executor 由调用方注入，本模块不触碰任何真实输入设备。"""

    def __init__(self, executor, postcondition_retries=DEFAULT_POST_RETRIES, clock=None):
        for method in ("find_controls", "perform", "check_postcondition"):
            if not callable(getattr(executor, method, None)):
                raise ValueError(f"executor 缺少必需方法: {method}")
        self.executor = executor
        self.postcondition_retries = max(1, int(postcondition_retries))
        self.clock = clock  # 可选注入时钟：callable() -> ms；仅用于记录，不做真实等待

    def _screen_size(self):
        getter = getattr(self.executor, "screen_size", None)
        if callable(getter):
            return tuple(getter())
        return (1920, 1080)

    def _check_forbidden(self, guard, safety, *texts):
        terms = list(_BASELINE_FORBIDDEN_TERMS)
        terms += list((guard or {}).get("forbidden_terms", []) or [])
        terms += list((safety or {}).get("forbidden_terms", []) or [])
        for text in texts:
            if not isinstance(text, str):
                continue
            for term in terms:
                if term and term in text:
                    return term
        return None

    @staticmethod
    def _macro_touches_sensitive(macro) -> bool:
        """独立重算宏是否触及敏感动作词（与蒸馏器同口径），不信任可被篡改的 safety.requires_approval 声明。"""
        haystacks: list[str] = []
        for step in macro.steps:
            if step.input_value:
                haystacks.append(str(step.input_value))
            spec = step.locator_spec
            if spec is not None:
                for loc in spec.locators:
                    if not isinstance(loc, dict):
                        continue
                    for key in ("name", "value", "anchor"):
                        v = loc.get(key)
                        if isinstance(v, str) and v:
                            haystacks.append(v)
        for text in haystacks:
            low = text.lower()
            for term in DEFAULT_SENSITIVE_TERMS:
                if str(term).lower() in low:
                    return True
        return False

    def _resolve_step(self, step, controls, screen_size):
        if step.locator_spec is None:
            return None
        return resolve_locator(step.locator_spec, controls, screen_size=screen_size)

    def run(self, macro, slot_values, dry_run=False, approved=False):
        macro = macro if isinstance(macro, SkillMacro) else SkillMacro.from_dict(macro)
        trace = []
        result = {"status": None, "completed_steps": 0, "failed_step": None,
                  "llm_calls_used": 0, "reason": "", "trace": trace,
                  "macro_id": macro.macro_id, "dry_run": bool(dry_run)}

        resolved, errors = validate_slot_values(macro, slot_values)
        if errors:
            result.update(status="invalid_slots", reason="；".join(errors))
            return result

        derived_sensitive = self._macro_touches_sensitive(macro)
        if (macro.safety.get("requires_approval") or derived_sensitive) and not approved:
            result.update(status="needs_approval", reason="宏含敏感动作（requires_approval=True），需显式 approved=True 才能执行")
            return result

        if len(macro.steps) > macro.safety.get("max_steps", 64):
            result.update(status="stopped_at_step", failed_step=0, reason="步骤数超过 safety.max_steps")
            return result

        screen_size = self._screen_size()
        controls = list(self.executor.find_controls())

        for step in macro.steps:
            idx = step.step_index
            entry = {"step_index": idx, "action_type": step.action_type, "phase": "guard"}

            # ---- guard：绑定参数 → 禁词检查 → 定位解析 ----
            try:
                bound_input = bind_text(step.input_value, resolved) if step.input_value is not None else None
                bound_cond = bind_postcondition(step.postcondition, resolved)
            except KeyError as exc:
                entry.update(ok=False, reason=f"槽位绑定失败: {exc}")
                trace.append(entry)
                result.update(status="stopped_at_step", failed_step=idx, reason=f"槽位绑定失败: {exc}")
                return result

            bad_term = self._check_forbidden(step.guard, macro.safety, bound_input,
                                             (bound_cond or {}).get("text"), (bound_cond or {}).get("expected"))
            if bad_term is not None:
                entry.update(ok=False, reason=f"guard 禁词命中: {bad_term!r}")
                trace.append(entry)
                result.update(status="stopped_at_step", failed_step=idx, reason=f"guard 禁词命中: {bad_term!r}")
                return result

            resolution = None
            bbox = None
            if step.locator_spec is not None:
                resolution = self._resolve_step(step, controls, screen_size)
                entry["resolution"] = resolution
                if not resolution["found"]:
                    reason = ("多义歧义，拒绝盲选" if resolution.get("ambiguous")
                              else "定位失败") + f"（{resolution['reason']}）"
                    entry.update(ok=False, reason=reason)
                    trace.append(entry)
                    result.update(status="stopped_at_step", failed_step=idx, reason=reason)
                    return result
                bbox = resolution["bbox"]
                if (step.guard or {}).get("target_visible", True) and bbox is None:
                    entry.update(ok=False, reason="guard：目标不可见/无坐标")
                    trace.append(entry)
                    result.update(status="stopped_at_step", failed_step=idx, reason="guard：目标不可见/无坐标")
                    return result

            if dry_run:
                entry.update(ok=True, phase="dry_run_resolve", reason="模拟定位通过，未执行动作")
                trace.append(entry)
                result["completed_steps"] += 1
                continue

            # ---- perform ----
            entry["phase"] = "perform"
            if step.action_type in ("click", "type_text", "select"):
                payload = bound_input if step.action_type in ("type_text", "select") else bbox
                extra = {"bbox": bbox, "step_index": idx,
                         "matched_by": resolution["matched_by"] if resolution else None}
            else:  # hotkey / scroll / wait
                payload = bound_input
                extra = {"step_index": idx}
            ok = bool(self.executor.perform(step.action_type, payload, extra))
            entry["perform_ok"] = ok
            if not ok:
                entry.update(ok=False, reason="executor.perform 返回 False")
                trace.append(entry)
                result.update(status="stopped_at_step", failed_step=idx, reason="动作执行失败（perform=False）")
                return result

            # ---- postcondition：有限重试 ----
            if bound_cond is not None:
                entry["phase"] = "postcondition"
                passed = False
                attempts = 0
                for attempt in range(self.postcondition_retries):
                    attempts = attempt + 1
                    if self.clock is not None:
                        self.clock()
                    if bool(self.executor.check_postcondition(bound_cond)):
                        passed = True
                        break
                entry["postcondition_attempts"] = attempts
                if not passed:
                    entry.update(ok=False, reason=f"后置条件 {attempts} 次验证失败: {bound_cond}")
                    trace.append(entry)
                    result.update(status="stopped_at_step", failed_step=idx,
                                  reason=f"后置条件验证失败（{attempts} 次重试后）: {bound_cond}")
                    return result

            entry.update(ok=True, reason="完成")
            trace.append(entry)
            result["completed_steps"] += 1
            # 动作可能改变界面：下一步前刷新控件快照。
            controls = list(self.executor.find_controls())

        if dry_run:
            result.update(status="dry_run_ok", reason="全部槽位校验与模拟定位通过，未执行任何动作")
        else:
            result.update(status="completed", reason="全部步骤完成，零模型回放")
        return result
