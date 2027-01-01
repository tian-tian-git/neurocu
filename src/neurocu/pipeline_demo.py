# -*- coding: utf-8 -*-
"""NeuroCU 端到端纯内存仿真闭环演示（R4）。

串接六个模块的真实 API：hybrid_router（Tier 1 UIA 0 OCR + OCR 懒加载）→ form_filler（防错映射计划）
→ idempotent_exec（丢回执/超时幂等事务，防重复输入与重复提交，附字符串非空防覆盖预检）
→ recovery（L1 重试 → L2/L3 升级恢复）→ skill_distiller（参数化宏蒸馏与窗口偏移零 LLM 回放）
→ workspace_layout（双栏内存布局编排）。

红线：全程纯内存 Fake 环境，`real_input_sent=False`，绝不触碰真实鼠标键盘，默认不拉起 OCR PowerShell。
"""
from __future__ import annotations

import copy
import json
import tempfile
import time
from pathlib import Path
from typing import Any

from neurocu.hybrid_router import HybridGroundingRouter, StaticUIAProvider, UIANode, Rect
from neurocu.form_filler import FieldRequest, FormFieldControl, build_mapping, build_fill_plan
from neurocu.text_guard import EditIntent, TextBoxState, TextEditGuard
from neurocu.idempotent_exec import IdempotentTransactionRunner, StepSpec, TxContext
from neurocu.recovery import FailureObservation, RecoveryEngine, RecoveryPlan
from neurocu.skill_distiller import ElementSnapshot, MacroRunner, SkillDistiller, TraceStep
from neurocu.workspace_layout import (
    LayoutProfile, MonitorInfo, SlotSpec, WindowInfo, WorkspaceOrchestrator,
)


# --------------------------------------------------------------------- 纯内存世界


class _ExpenseTxWorld:
    """幂等事务纯内存界面状态机：type_text 追加写入，submit 记录提交次数。"""

    def __init__(self, invoice_init: str = "") -> None:
        self.fields: dict[str, Any] = {"amount": "", "invoice_no": invoice_init, "category": ""}
        self.visible_texts: list[str] = []
        self.calls: list[dict[str, Any]] = []
        self.submit_count = 0
        self.amount_type_calls = 0
        self._amount_timeout_injected = False

    def observe(self) -> dict[str, Any]:
        return {
            "active_window_title": "月度报销单",
            "focused_field_value": None,
            "visible_texts": list(self.visible_texts),
            "fields": copy.deepcopy(self.fields),
        }

    def execute(self, action: dict[str, Any]) -> dict[str, Any]:
        self.calls.append(copy.deepcopy(action))
        op = str(action.get("op") or "")
        resp: dict[str, Any] = {"ok": True, "error": None, "outputs": {}}
        if op == "type_text":
            fld = str(action.get("field"))
            if fld == "amount":
                self.amount_type_calls += 1
            self.fields[fld] = str(self.fields.get(fld, "")) + str(action.get("value", ""))
            resp["outputs"]["value"] = self.fields[fld]
            # 模拟「第 2 步输入金额后返回超时但世界状态已改变」（只注入一次）
            if fld == "amount" and not self._amount_timeout_injected:
                self._amount_timeout_injected = True
                return {"ok": False, "error": "timeout_after_mutation", "outputs": {}}
        elif op == "set_field":
            fld = str(action.get("field"))
            self.fields[fld] = action.get("value")
            resp["outputs"]["value"] = self.fields[fld]
        elif op == "submit":
            self.submit_count += 1
            self.visible_texts.append(str(action.get("visible_text") or "报销已提交"))
            resp["outputs"]["submit_count"] = self.submit_count
        elif op == "wait":
            pass
        else:
            resp = {"ok": False, "error": f"unknown_op:{op}", "outputs": {}}
        return resp


def _text_precheck_no_overwrite(existing: str, new_text: str) -> tuple[bool, str]:
    """调用正式 neurocu.text_guard.TextEditGuard 做非空防覆盖预检：非空 replace_all 未确认返回 (False, 原值)。"""
    cur = str(existing or "")
    guard = TextEditGuard()
    state = TextBoxState(
        control_id="expense_note_precheck", role="edit", current_value=cur,
        selection_start=len(cur), selection_end=len(cur),
    )
    intent = EditIntent(mode="replace_all", text=str(new_text or ""), confirm_overwrite=False)
    plan = guard.plan(state, intent)
    if plan.get("blocked"):
        return False, cur
    return True, str(plan.get("expected_value", new_text))


class _MacroFakeExecutor:
    """skill_distiller 纯内存宏执行器。"""

    def __init__(self, controls: list[ElementSnapshot], screen: tuple[int, int]) -> None:
        self.controls = list(controls)
        self.size = list(screen)
        self.typed_inputs: list[str] = []
        self.click_steps: list[int] = []

    def find_controls(self) -> list[ElementSnapshot]:
        return list(self.controls)

    def screen_size(self) -> list[int]:
        return list(self.size)

    def perform(self, action_type: str, payload: Any, extra: dict) -> bool:
        if action_type in ("type_text", "select"):
            self.typed_inputs.append(str(payload))
        elif action_type == "click":
            self.click_steps.append(int(extra.get("step_index", -1)))
        return True

    def check_postcondition(self, cond: dict) -> bool:
        return True


def _apply_layout_actions(windows: list[WindowInfo], actions: list[dict]) -> list[WindowInfo]:
    out = copy.deepcopy(windows)
    by_id = {w.window_id: w for w in out}
    for a in actions:
        w = by_id[a["window_id"]]
        if a["op"] == "restore":
            w.is_minimized = False
        elif a["op"] == "unmaximize":
            w.is_maximized = False
        elif a["op"] == "move":
            w.rect = list(a["target_rect"])
    return out


def _rects_overlap(a: list[int], b: list[int]) -> bool:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    return not (ax1 + aw <= bx1 or bx1 + bw <= ax1 or ay1 + ah <= by1 or by1 + bh <= ay1)


# --------------------------------------------------------------------- 主闭环


def run_pipeline_demo(save_result: bool = True, amount_value: float = 1200, invoice_no: str = "BX-2027-001") -> dict[str, Any]:
    t0 = time.perf_counter()

    # 1) hybrid_router Tier 1 UIA 定位（默认懒加载 OCR client：不命中 UIA 绝不拉起 worker）
    uia_nodes = [
        UIANode(name="发票号码", role="Edit", bbox=Rect(260, 100, 260, 32), automation_id="fld_invoice"),
        UIANode(name="报销金额", role="Edit", bbox=Rect(260, 140, 260, 32), automation_id="fld_amount"),
        UIANode(name="费用类别", role="ComboBox", bbox=Rect(260, 320, 260, 32), automation_id="cmb_category"),
        UIANode(name="提交报销", role="Button", bbox=Rect(260, 400, 120, 32), automation_id="btn_exp_submit"),
    ]
    router = HybridGroundingRouter(uia_provider=StaticUIAProvider(uia_nodes))
    try:
        lazy_none_before = router.ocr_provider._engine is None
        g_invoice = router.ground("发票号码", role_hint="Edit")
        g_amount = router.ground("报销金额", role_hint="Edit")
        g_submit = router.ground("提交报销", role_hint="Button")
        lazy_none_after = router.ocr_provider._engine is None
    finally:
        router.close()
    ocr_calls_total = sum(int(g["ocr_calls"]) for g in (g_invoice, g_amount, g_submit))
    stage1 = {
        "tier1_queries": 3,
        "tier1_hits": sum(1 for g in (g_invoice, g_amount, g_submit) if g["found"]),
        "tiers": [g_invoice["tier"], g_amount["tier"], g_submit["tier"]],
        "ocr_calls_total": ocr_calls_total,
        "lazy_ocr_none_before": lazy_none_before,
        "lazy_ocr_none_after": lazy_none_after,
        "amount_point": [g_amount["x"], g_amount["y"]],
    }

    # 用 hybrid_router 定位到的几何 bbox 构建表单控件（真实传递数据到 form_filler）
    def _xywh_from_xyxy(b):
        return [int(b[0]), int(b[1]), int(b[2] - b[0]), int(b[3] - b[1])]

    amt_box = _xywh_from_xyxy(g_amount["bbox"])
    inv_box = _xywh_from_xyxy(g_invoice["bbox"])
    controls = [
        FormFieldControl("c_amount", "edit", "报销金额", "", amt_box),
        FormFieldControl("c_invoice", "edit", "发票号码", "", inv_box),
        FormFieldControl("c_category", "combo", "费用类别", "", [260, 320, 260, 32], options=["差旅交通", "办公用品", "餐饮招待"]),
        FormFieldControl("btn_submit", "button", "提交报销", "", [260, 400, 120, 32]),
    ]
    requests = [
        FieldRequest("invoice_no", "发票号码", invoice_no, required=True),
        FieldRequest("amount", "报销金额", float(amount_value), {"type": "currency", "decimals": 2, "thousands": False}, required=True),
        FieldRequest("category", "费用类别", "差旅交通", required=True),
    ]
    mapping = build_mapping(requests, controls)
    plan = build_fill_plan(mapping, requests, controls)
    mapped_ids = {m["key"]: m["control_id"] for m in mapping["mapped"]}
    submit_steps = [s for s in plan["steps"] if s.get("target_id") == "btn_submit" or s["op"] in ("submit", "click")]
    amt_field = next(f for f in plan["fields"] if f["key"] == "amount")
    amt_fmt = str(amt_field["expected"])
    stage2 = {
        "plan_ok": bool(plan["ok"]),
        "mapped_ids": mapped_ids,
        "amount_expected": amt_fmt,
        "invoice_expected": str(invoice_no),
        "total_plan_steps": len(plan["steps"]),
        "submit_or_button_steps": len(submit_steps),
    }

    # 3) idempotent_exec 事务：第 2 步金额输入超时但已生效 → 幂等探针拦截重输，提交不重复
    world = _ExpenseTxWorld()
    field_eq = lambda fld, exp: {"kind": "field_equals", "field": fld, "expected": exp}
    steps = [
        StepSpec("s1_invoice", {"op": "type_text", "field": "invoice_no", "value": "${invoice_no}"}, field_eq("invoice_no", "${invoice_no}")),
        StepSpec("s2_amount", {"op": "type_text", "field": "amount", "value": "${amount}"}, field_eq("amount", "${amount}"), max_attempts=3),
        StepSpec("s3_category", {"op": "set_field", "field": "category", "value": "${category}"}, field_eq("category", "${category}")),
        StepSpec("s4_submit", {"op": "submit", "visible_text": "报销已提交"}, {"kind": "text_present", "text": "报销已提交"}),
    ]
    tx_res = IdempotentTransactionRunner(world, task_id="expense_monthly_01").run(
        steps, TxContext(slots={"invoice_no": invoice_no, "amount": amt_fmt, "category": "差旅交通"})
    )
    precheck_would_write, precheck_val = _text_precheck_no_overwrite("已有审批备注", "覆盖新值")
    stage3 = {
        "tx_status": tx_res["status"],
        "receipt_lost_recovered": int(tx_res.get("receipt_lost_recovered", 0)),
        "amount_value_after": world.fields["amount"],
        "amount_expected": amt_fmt,
        "amount_physical_type_calls": world.amount_type_calls,
        "submit_count": world.submit_count,
        "text_precheck_blocked_overwrite": (not precheck_would_write) and precheck_val == "已有审批备注",
    }

    # 4) recovery：L1 重试无效 → L2 清理/焦点 → L3 深绑定 → 成功（脚本化恢复序列）
    engine = RecoveryEngine(seed=202)
    rec_levels: list[int] = []
    rec_strategies: list[str] = []
    rebound = {"ok": False}

    def _fake_rec_exec(plan: RecoveryPlan) -> None:
        for act in plan.suggested_actions:
            if act.get("op") == "rebind_target":
                rebound["ok"] = True

    obs_specs = [
        (1, "no_effect", 0.0, 150.0),
        (2, "no_effect", 0.0, 420.0),
        (3, "no_effect", 0.0, 900.0),
        (4, "element_stale", 0.05, 1600.0),
    ]
    for idx, kind, ratio, elapsed_tot in obs_specs:
        obs = FailureObservation(
            task_id="expense_task", step_id="expense_save", attempt_index=idx,
            action_type="click", failure_kind=kind,
            evidence_level_reached=1, expected_evidence=4,
            actual_summary=f"报销按钮第{idx}次未生效", ui_diff_ratio=ratio,
            elapsed_ms=120.0, is_high_risk_action=False,
            retry_budget_remaining=10, elapsed_total_ms=elapsed_tot,
        )
        p = engine.decide(obs)
        rec_levels.append(int(p.level))
        rec_strategies.append(str(p.strategy))
        _fake_rec_exec(p)
        engine.record_outcome("expense_task", "expense_save", p, False, obs)
    recovered_ok = rebound["ok"]
    engine.record_outcome("expense_task", "expense_save", RecoveryPlan(level=1, strategy="original_action_executed"), recovered_ok)
    stage4 = {
        "levels": rec_levels,
        "strategies": rec_strategies,
        "recovered": recovered_ok,
        "reached_l1_and_l2": (1 in rec_levels) and any(lv >= 2 for lv in rec_levels),
    }

    # 5) skill_distiller：把成功事务轨迹蒸馏成宏，换金额参数 + 窗口平移做零 LLM 回放
    def _snap(role: str, name: str, aid: str, box: list[int], dx: int = 0, dy: int = 0) -> ElementSnapshot:
        x, y, w, h = box
        return ElementSnapshot(role=role, name=name, automation_id=aid, bbox=[x + dx, y + dy, w, h], screen_size=[1920, 1080])

    c_by_id = {c.control_id: c for c in controls}
    t_invoice = TraceStep(step_index=0, action_type="type_text", target=_snap("Edit", "发票号码", "fld_invoice", c_by_id["c_invoice"].bbox), input_value=str(invoice_no), timestamp_ms=0)
    t_amount = TraceStep(step_index=1, action_type="type_text", target=_snap("Edit", "报销金额", "fld_amount", c_by_id["c_amount"].bbox), input_value=amt_fmt, timestamp_ms=1000)
    t_click = TraceStep(
        step_index=2, action_type="click", target=_snap("Button", "提交报销", "btn_exp_submit", c_by_id["btn_submit"].bbox),
        postcondition={"kind": "text_present", "text": "报销已提交"}, timestamp_ms=2200,
    )
    macro = SkillDistiller().distill(
        [t_invoice, t_amount, t_click], "月度报销单参数化填写宏",
        slot_hints={"amount_str": amt_fmt, "invoice_no": str(invoice_no)},
    )

    dx, dy = 260, 140
    new_amt_fmt = "6600.50"
    new_invoice = "BX-2027-888"
    replay_controls = [
        _snap("Edit", "发票号码", "fld_invoice", c_by_id["c_invoice"].bbox, dx, dy),
        _snap("Edit", "报销金额", "fld_amount", c_by_id["c_amount"].bbox, dx, dy),
        _snap("Button", "提交报销", "btn_exp_submit", c_by_id["btn_submit"].bbox, dx, dy),
    ]
    ex2 = _MacroFakeExecutor(replay_controls, (1920, 1080))
    rep_res = MacroRunner(ex2).run(macro, {"amount_str": new_amt_fmt, "invoice_no": new_invoice}, approved=True)
    typed_new_amount = new_amt_fmt in ex2.typed_inputs
    typed_old_amount = amt_fmt in ex2.typed_inputs
    stage5 = {
        "macro_id": macro.macro_id,
        "slot_names": sorted(macro.slots.keys()),
        "requires_approval": bool(macro.safety.get("requires_approval")),
        "status": rep_res["status"],
        "completed_steps": int(rep_res["completed_steps"]),
        "total_macro_steps": len(macro.steps),
        "llm_calls_used": int(rep_res["llm_calls_used"]),
        "window_offset": [dx, dy],
        "new_amount": new_amt_fmt,
        "typed_inputs": list(ex2.typed_inputs),
        "new_amount_typed": typed_new_amount,
        "old_amount_not_typed": not typed_old_amount,
    }

    # 6) workspace_layout：报销窗口与浏览器附件窗口排成双栏（纯内存应用）
    prof = LayoutProfile("月度报销双栏布局", [
        SlotSpec("expense", {"by": "primary"}, [0.0, 0.0, 0.5, 1.0], {"process_names": ["expense_app.exe"], "title_regex": r"月度报销单"}),
        SlotSpec("browser", {"by": "primary"}, [0.5, 0.0, 0.5, 1.0], {"process_names": ["chrome.exe"]}),
    ])
    monitors = [MonitorInfo("M_MAIN", [0, 0, 1920, 1080], work_area=[0, 0, 1920, 1040], is_primary=True, dpi_scale=1.0)]
    win_init = [
        WindowInfo("w_exp", "月度报销单 - 财务工作台", "expense_app.exe", [620, 120, 800, 600]),
        WindowInfo("w_br", "报销附件预览 - Chrome", "chrome.exe", [150, 80, 700, 500]),
    ]
    lay_plan = WorkspaceOrchestrator().plan(prof, monitors, win_init)
    win_after = _apply_layout_actions(win_init, lay_plan["actions"])
    rect_by_id = {w.window_id: list(w.rect) for w in win_after}
    ra, rb = rect_by_id["w_exp"], rect_by_id["w_br"]
    non_overlap = not _rects_overlap(ra, rb)
    inside = (ra[0] >= 0 and ra[1] >= 0 and ra[0] + ra[2] <= 1920 and ra[1] + ra[3] <= 1040
              and rb[0] >= 0 and rb[1] >= 0 and rb[0] + rb[2] <= 1920 and rb[1] + rb[3] <= 1040)
    two_col = ra[0] == 0 and rb[0] == ra[2] and ra[2] + rb[2] == 1920
    stage6 = {
        "ok": bool(lay_plan["ok"]),
        "expense_rect": ra,
        "browser_rect": rb,
        "non_overlap": non_overlap,
        "inside_work_area": inside,
        "two_column_side_by_side": two_col,
    }

    assertions = {
        "tier1_all_hit_zero_ocr": stage1["tier1_hits"] == 3 and ocr_calls_total == 0,
        "ocr_client_stays_lazy_unloaded": stage1["lazy_ocr_none_before"] and stage1["lazy_ocr_none_after"],
        "form_plan_ok_no_submit": stage2["plan_ok"] and stage2["submit_or_button_steps"] == 0,
        "amount_not_duplicated": stage3["amount_value_after"] == amt_fmt and stage3["amount_physical_type_calls"] == 1,
        "submit_not_duplicated": stage3["submit_count"] == 1,
        "receipt_lost_recovered": stage3["tx_status"] == "completed" and stage3["receipt_lost_recovered"] >= 1,
        "text_precheck_protects_existing": stage3["text_precheck_blocked_overwrite"],
        "recovery_l1_to_l2_recovered": recovered_ok and stage4["reached_l1_and_l2"],
        "macro_second_replay_zero_llm_completed": stage5["status"] == "completed" and stage5["llm_calls_used"] == 0,
        "macro_param_and_offset_effective": typed_new_amount and not typed_old_amount,
        "layout_two_col_clean": stage6["ok"] and non_overlap and inside and two_col,
    }
    completed = all(assertions.values())

    result = {
        "completed": completed,
        "real_input_sent": False,
        "task": "月度报销单：混合定位→防错填写→幂等事务→分级自愈→零模型宏回放→双栏整理",
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        "stage1_hybrid_locate": stage1,
        "stage2_form_plan": stage2,
        "stage3_idempotent_tx": stage3,
        "stage4_recovery": stage4,
        "stage5_macro_replay": stage5,
        "stage6_layout": stage6,
        "assertions": assertions,
    }
    if save_result:
        out_path = Path(tempfile.gettempdir()) / "neurocu" / "pipeline_demo_result.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="NeuroCU R4 端到端纯内存仿真闭环演示（零真实键鼠）")
    ap.add_argument("--no-save", action="store_true", help="不写 pipeline_demo_result.json")
    args = ap.parse_args(argv)
    r = run_pipeline_demo(save_result=not args.no_save)
    print(f"[1/6 混合定位] Tier1 UIA 命中 {r['stage1_hybrid_locate']['tier1_hits']}/3，OCR 调用 {r['stage1_hybrid_locate']['ocr_calls_total']}，OCR client 未拉起={r['stage1_hybrid_locate']['lazy_ocr_none_after']}")
    print(f"[2/6 防错填写计划] ok={r['stage2_form_plan']['plan_ok']}，金额格式={r['stage2_form_plan']['amount_expected']}，提交按钮动作数={r['stage2_form_plan']['submit_or_button_steps']}")
    print(f"[3/6 幂等事务] 金额丢回执恢复={r['stage3_idempotent_tx']['receipt_lost_recovered']}，物理金额输入次数={r['stage3_idempotent_tx']['amount_physical_type_calls']}，提交次数={r['stage3_idempotent_tx']['submit_count']}，状态={r['stage3_idempotent_tx']['tx_status']}")
    print(f"[4/6 分级自愈] 恢复级别序列={r['stage4_recovery']['levels']}，恢复成功={r['stage4_recovery']['recovered']}")
    print(f"[5/6 技能宏回放] 换金额({r['stage5_macro_replay']['new_amount']})+窗口偏移{r['stage5_macro_replay']['window_offset']}：状态={r['stage5_macro_replay']['status']}，llm_calls_used={r['stage5_macro_replay']['llm_calls_used']}")
    print(f"[6/6 双栏布局] 报销窗={r['stage6_layout']['expense_rect']}，浏览器窗={r['stage6_layout']['browser_rect']}，无重叠={r['stage6_layout']['non_overlap']}")
    print(json.dumps(r, ensure_ascii=False))
    return 0 if r["completed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
