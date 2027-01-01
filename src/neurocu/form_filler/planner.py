"""按控件类型生成原子操作步骤 + 防错模拟执行器。

防错原则：
  * combo/picker 严禁盲目 type，必须 select_option（必要时 type_to_filter 后再选）。
  * check 用 set_check 显式目标状态，幂等：当前态==目标态时 0 次翻转。
  * edit/spin/date：focus → clear(仅当前有值) → type → verify_value。
  * 必填请求落入 unmapped、或任何值格式化失败 => 整个计划 ok=False + blockers，
    绝不执行一半表单。
  * 计划永远不包含「提交/保存/支付」按钮动作；生成末尾做白名单硬审计，
    SimulatedFormRunner 执行前再审一次（纵深防御）。
"""
from __future__ import annotations

from typing import Dict, List, Optional

from .formatter import format_value
from .models import FieldRequest, FormFieldControl

# 计划中允许出现的原子操作白名单（不含任何 click/submit/save/pay）。
ALLOWED_OPS = frozenset(
    {"focus", "clear", "type", "type_to_filter", "select_option", "set_check", "verify_value"}
)
_FORBIDDEN_OP_WORDS = ("submit", "save", "pay", "click")


def _audit_no_submit(steps: List[dict], controls_by_id: Dict[str, FormFieldControl]) -> None:
    """硬审计：出现任何提交类动作或按钮目标立即抛错（正常情况下不可能触发）。"""
    for st in steps:
        op = str(st.get("op", ""))
        if op not in ALLOWED_OPS:
            raise ValueError(f"计划包含非法操作 {op!r}（白名单之外，疑似提交/点击）")
        if any(w in op.lower() for w in _FORBIDDEN_OP_WORDS):
            raise ValueError(f"计划包含禁止操作 {op!r}")
        target = controls_by_id.get(st.get("target_id"))
        if target is not None and target.role in ("button", "text_label", "readonly"):
            raise ValueError(f"计划动作指向不可填写控件 {target.control_id}({target.role})")


def build_fill_plan(
    mapping: dict, requests: List[FieldRequest], controls: List[FormFieldControl]
) -> dict:
    """把高置信度映射转成可执行原子步骤计划；防错失败则整体拒绝。"""
    req_by_key = {r.key: r for r in requests}
    ctrl_by_id = {c.control_id: c for c in controls}
    blockers: List[dict] = []

    unmapped_reason = {u["key"]: u["reason"] for u in mapping.get("unmapped", [])}
    mapped_keys = {m["key"] for m in mapping.get("mapped", [])}
    for req in requests:
        if req.required and req.key in unmapped_reason:
            blockers.append(
                {"key": req.key, "reason": f"必填项未映射：{unmapped_reason[req.key]}"}
            )
        elif req.required and req.key not in mapped_keys:
            blockers.append(
                {"key": req.key, "reason": "必填项既未出现在 mapped 也未出现在 unmapped，映射不完整"}
            )
    seen_controls: Dict[str, str] = {}
    for m in mapping.get("mapped", []):
        cid = m["control_id"]
        if cid in seen_controls:
            blockers.append(
                {"key": m["key"],
                 "reason": f"控件 {cid} 被 {seen_controls[cid]} 与 {m['key']} 重复占用，违反一对一"}
            )
        else:
            seen_controls[cid] = m["key"]

    fields: List[dict] = []
    flat_steps: List[dict] = []
    for m in mapping.get("mapped", []):
        key, cid = m["key"], m["control_id"]
        req = req_by_key.get(key)
        ctrl = ctrl_by_id.get(cid)
        if req is None or ctrl is None:
            blockers.append({"key": key, "reason": "映射引用了不存在的请求或控件"})
            continue
        if not ctrl.is_fillable():
            blockers.append(
                {"key": key, "reason": f"控件 {cid} 不可填写（role={ctrl.role}，readonly={ctrl.is_readonly}）"}
            )
            continue
        fmt = format_value(req.value, req.format_rule, ctrl)
        if not fmt["ok"]:
            blockers.append({"key": key, "reason": f"值校验失败：{fmt['error']}"})
            continue
        value = fmt["formatted"]
        steps, strategy = _steps_for_control(key, ctrl, value)
        fields.append(
            {
                "key": key,
                "control_id": cid,
                "role": ctrl.role,
                "strategy": strategy,
                "expected": value,
                "score": m.get("score"),
                "steps": steps,
            }
        )
        flat_steps.extend(steps)

    if blockers:
        return {"ok": False, "blockers": blockers, "fields": [], "steps": []}

    _audit_no_submit(flat_steps, ctrl_by_id)
    skipped_optional = [
        {"key": u["key"], "reason": u["reason"]}
        for u in mapping.get("unmapped", [])
        if u["key"] in req_by_key and not req_by_key[u["key"]].required
    ]
    return {
        "ok": True,
        "blockers": [],
        "fields": fields,
        "steps": flat_steps,
        "skipped_optional": skipped_optional,
        "safety": {"auto_submit": False, "submit_ops": 0, "ops_whitelist": sorted(ALLOWED_OPS)},
    }


def _steps_for_control(key: str, ctrl: FormFieldControl, value) -> tuple:
    """按角色生成原子步骤。所有步骤带 key 便于失败归因。"""
    cid = ctrl.control_id

    def act(op: str, **kw) -> dict:
        return {"op": op, "target_id": cid, "key": key, **kw}

    if ctrl.role in ("combo", "picker"):
        searchable = bool(getattr(ctrl, "searchable", False))
        direct = (
            not searchable
            and ctrl.options is not None
            and value in ctrl.options
        )
        if direct:
            return (
                [act("focus"), act("select_option", option=value),
                 act("verify_value", expected=value)],
                "direct_select",
            )
        # 不可直接选：先输入过滤词再选选项，绝不把 type 当最终赋值
        return (
            [act("focus"), act("type_to_filter", text=value),
             act("select_option", option=value), act("verify_value", expected=value)],
            "search_select",
        )

    if ctrl.role == "radio":
        return (
            [act("focus"), act("select_option", option=value),
             act("verify_value", expected=value)],
            "radio_select",
        )

    if ctrl.role == "check":
        target = bool(value)
        current = ctrl.current_value
        if current == target:
            # 幂等：状态已一致，0 次 set_check，仅读回确认
            return ([act("verify_value", expected=target)], "noop_already_set")
        return (
            [act("focus"), act("set_check", checked=target),
             act("verify_value", expected=target)],
            "set_check_explicit",
        )

    # edit / spin / date：focus → clear(有值才清) → type → verify
    steps = [act("focus")]
    cur = ctrl.current_value
    if cur is not None and str(cur) != "":
        steps.append(act("clear"))
    steps.append(act("type", text=str(value)))
    steps.append(act("verify_value", expected=value))
    return steps, "clear_then_type"


class SimulatedFormRunner:
    """内存假控件世界：执行计划、逐步读回校验、失败即停。

    quirks: {control_id: {"digits_only": True}}   模拟只收数字的输入框（吞掉其它字符）
            {control_id: {"readonly_world": True}} 模拟运行时实际只读（写入被忽略）
    """

    def __init__(self, controls: List[FormFieldControl], quirks: Optional[dict] = None):
        self.controls = {c.control_id: c for c in controls}
        self.state: Dict[str, object] = {c.control_id: c.current_value for c in controls}
        self.quirks = quirks or {}
        self.focused: Optional[str] = None
        self.filter_text: Dict[str, str] = {}
        self.log: List[dict] = []

    def run(self, plan: dict) -> dict:
        if not plan.get("ok"):
            return {"ok": False, "error": "计划本身被阻断（blockers），拒绝执行",
                    "blockers": plan.get("blockers", []), "executed_steps": 0}
        steps = plan.get("steps", [])
        # 纵深防御：执行前再审计一次，任何提交类动作直接拒绝整个计划
        for st in steps:
            op = str(st.get("op", ""))
            if op not in ALLOWED_OPS or any(w in op.lower() for w in _FORBIDDEN_OP_WORDS):
                return {"ok": False, "error": f"计划含禁止操作 {op!r}，拒绝执行",
                        "executed_steps": 0}
            tgt = self.controls.get(st.get("target_id"))
            if tgt is not None and tgt.role in ("button", "text_label", "readonly"):
                return {"ok": False,
                        "error": f"计划动作指向不可填写控件 {tgt.control_id}，拒绝执行",
                        "executed_steps": 0}

        completed_fields: List[str] = []
        seen_keys: List[str] = []
        for idx, st in enumerate(steps):
            err = self._exec(st)
            self.log.append({"index": idx, **st, "error": err})
            if err is not None:
                return {
                    "ok": False,
                    "failed_key": st.get("key"),
                    "failed_control_id": st.get("target_id"),
                    "failed_step_index": idx,
                    "failed_op": st.get("op"),
                    "error": err,
                    "expected": st.get("expected"),
                    "actual": self.state.get(st.get("target_id")),
                    "executed_steps": idx + 1,
                    "remaining_steps": len(steps) - idx - 1,
                    "completed_fields": completed_fields,
                    "submit_actions": 0,
                    "final_values": dict(self.state),
                }
            if st.get("op") == "verify_value":
                k = st.get("key")
                if k not in completed_fields:
                    completed_fields.append(k)
        return {
            "ok": True,
            "executed_steps": len(steps),
            "completed_fields": completed_fields,
            "submit_actions": 0,
            "final_values": dict(self.state),
        }

    def _exec(self, st: dict) -> Optional[str]:
        op, cid = st["op"], st["target_id"]
        ctrl = self.controls.get(cid)
        if ctrl is None:
            return f"控件 {cid} 不存在"
        if not ctrl.is_visible or not ctrl.is_enabled:
            return f"控件 {cid} 不可见或不可用"
        quirk = self.quirks.get(cid, {})

        if op == "focus":
            self.focused = cid
            return None
        if op == "clear":
            if quirk.get("readonly_world"):
                return None  # 写入被世界忽略，留给 verify 抓
            self.state[cid] = "" if ctrl.role != "check" else False
            return None
        if op == "type":
            text = st["text"]
            if quirk.get("readonly_world"):
                return None
            if quirk.get("digits_only"):
                text = "".join(ch for ch in text if ch.isdigit() or ch in ".-")
            self.state[cid] = text
            return None
        if op == "type_to_filter":
            self.filter_text[cid] = st["text"]
            return None
        if op == "select_option":
            option = st["option"]
            if ctrl.options is not None and option not in ctrl.options:
                return f"选项「{option}」不在控件 {cid} 可选项 {ctrl.options} 中，拒绝瞎选"
            if quirk.get("readonly_world"):
                return None
            self.state[cid] = option
            return None
        if op == "set_check":
            if quirk.get("readonly_world"):
                return None
            self.state[cid] = bool(st["checked"])
            return None
        if op == "verify_value":
            expected, actual = st["expected"], self.state.get(cid)
            if isinstance(expected, bool) or isinstance(actual, bool):
                same = isinstance(actual, bool) and actual == expected
            else:
                same = actual == expected
            if not same:
                return (
                    f"读回校验失败：控件 {cid} 期望 {expected!r}，实际 {actual!r}"
                    "（立即停止，不再填写后续字段）"
                )
            return None
        return f"未知操作 {op!r}"