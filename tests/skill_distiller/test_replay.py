"""replay 状态机专项测试：槽位校验、路径注入防护、失败即停、dry_run、零模型。"""
import os
import sys
import unittest


from neurocu.skill_distiller.schema import ElementSnapshot, LocatorSpec, MacroStep, SkillMacro, TraceStep
from neurocu.skill_distiller.distiller import SkillDistiller
from neurocu.skill_distiller.replay import MacroRunner, validate_slot_values


class FakeExecutor:
    """纯内存 fake 执行器：记录全部调用日志，供断言后续步骤未触发。"""

    def __init__(self, controls, size=(1920, 1080), post_results=None, perform_results=None):
        self.controls = list(controls)
        self.size = size
        self.calls = []            # [(method, ...)]
        self.post_results = list(post_results or [])
        self.perform_results = dict(perform_results or {})  # step_index -> bool
        self.post_checks = 0

    def find_controls(self):
        self.calls.append(("find_controls",))
        return list(self.controls)

    def screen_size(self):
        return self.size

    def perform(self, action_type, payload, extra):
        self.calls.append(("perform", action_type, payload, dict(extra)))
        return self.perform_results.get(extra.get("step_index"), True)

    def check_postcondition(self, cond):
        self.calls.append(("check_postcondition", dict(cond)))
        self.post_checks += 1
        if self.post_results:
            return self.post_results.pop(0)
        return True

    def performed_steps(self):
        return [c[3].get("step_index") for c in self.calls if c[0] == "perform"]


def ctl(role, name, aid=None, bbox=(10, 10, 80, 30), ancestors=(), **kw):
    return ElementSnapshot(role=role, name=name, automation_id=aid, bbox=list(bbox),
                           screen_size=[1920, 1080], ancestors=list(ancestors), **kw)


def build_macro(requires_approval=False):
    """三步宏：输入单号 → 查询 → 提交（敏感）。"""
    traces = [
        TraceStep(step_index=0, action_type="type_text",
                  target=ctl("Edit", "单号", "txtInvoice", (100, 200, 200, 24)),
                  input_value="INV-2027-001"),
        TraceStep(step_index=1, action_type="click",
                  target=ctl("Button", "查询", "btnQuery", (320, 200, 80, 30)),
                  postcondition={"kind": "text_present", "text": "共 1 条"}),
        TraceStep(step_index=2, action_type="click",
                  target=ctl("Button", "保存", "btnSave", (500, 400, 80, 30)),
                  postcondition={"kind": "text_present", "text": "已保存"}),
    ]
    macro = SkillDistiller().distill(traces, "台账宏", {"invoice_no": "INV-2027-001"})
    # 测试场景：查询按钮丢失 automation_id，只剩 role_and_name 策略（模拟界面微调）；
    # 「保存」保留 id + name + 同分辨率坐标兜底，用于验证兜底与歧义守卫的交互。
    query_spec = macro.steps[1].locator_spec
    query_spec.locators = [l for l in query_spec.locators if l["kind"] != "automation_id"]
    macro.safety["requires_approval"] = requires_approval
    return macro


def controls_ok():
    return [ctl("Edit", "单号", "txtInvoice", (100, 200, 200, 24)),
            ctl("Button", "查询", "btnQuery", (320, 200, 80, 30)),
            ctl("Button", "保存", "btnSave", (500, 400, 80, 30))]


SLOTS_OK = {"invoice_no": "INV-2027-777"}


class TestSlotValidation(unittest.TestCase):
    def test_missing_required_slot_rejected(self):
        macro = build_macro()
        ex = FakeExecutor(controls_ok())
        res = MacroRunner(ex).run(macro, {})
        self.assertEqual(res["status"], "invalid_slots")
        self.assertEqual(ex.performed_steps(), [])

    def test_int_slot_rejects_numeric_string(self):
        macro = build_macro()
        macro.slots["count"] = {"kind": "int", "default": None, "required": True}
        macro.steps[0].input_value = "${invoice_no}-${count}"
        _, errors = validate_slot_values(macro, {"invoice_no": "X-1-2", "count": "42"})
        self.assertTrue(any("int" in e for e in errors))

    def test_int_slot_rejects_bool_and_float(self):
        macro = build_macro()
        macro.slots["count"] = {"kind": "int", "default": None, "required": True}
        for bad in (True, 4.2):
            _, errors = validate_slot_values(macro, {"invoice_no": "X-1-2", "count": bad})
            self.assertTrue(errors, repr(bad))

    def test_int_slot_accepts_int(self):
        macro = build_macro()
        macro.slots["count"] = {"kind": "int", "default": None, "required": True}
        resolved, errors = validate_slot_values(macro, {"invoice_no": "X-1-2", "count": 42})
        self.assertEqual(errors, [])
        self.assertEqual(resolved["count"], 42)

    def test_filename_path_traversal_rejected(self):
        macro = build_macro()
        macro.slots["file"] = {"kind": "filename", "default": None, "required": True}
        for bad in ("..\\evil.pdf", "../evil.pdf", "a..b.pdf", "ok.pdf\x00.exe"):
            ex = FakeExecutor(controls_ok())
            res = MacroRunner(ex).run(macro, {"invoice_no": "X-1-2", "file": bad})
            self.assertEqual(res["status"], "invalid_slots", bad)
            self.assertEqual(ex.performed_steps(), [], bad)

    def test_filename_with_separator_rejected(self):
        macro = build_macro()
        macro.slots["file"] = {"kind": "filename", "default": None, "required": True}
        _, errors = validate_slot_values(macro, {"invoice_no": "X-1-2", "file": "dir/a.pdf"})
        self.assertTrue(errors)

    def test_filename_clean_accepted(self):
        macro = build_macro()
        macro.slots["file"] = {"kind": "filename", "default": None, "required": True}
        resolved, errors = validate_slot_values(macro, {"invoice_no": "X-1-2", "file": "报表2027.pdf"})
        self.assertEqual(errors, [])
        self.assertEqual(resolved["file"], "报表2027.pdf")

    def test_date_slot_bad_format_rejected(self):
        macro = build_macro()
        macro.slots["month"] = {"kind": "date", "default": None, "required": True}
        _, errors = validate_slot_values(macro, {"invoice_no": "X-1-2", "month": "2027-13"})
        self.assertTrue(errors)

    def test_unknown_slot_rejected(self):
        macro = build_macro()
        _, errors = validate_slot_values(macro, {"invoice_no": "X-1-2", "ghost": "v"})
        self.assertTrue(any("未知槽位" in e for e in errors))

    def test_optional_slot_default_used_when_omitted(self):
        macro = build_macro()
        macro.slots["invoice_no"]["required"] = False
        resolved, errors = validate_slot_values(macro, {})
        self.assertEqual(errors, [])
        self.assertEqual(resolved["invoice_no"], "INV-2027-001")

    def test_text_slot_nul_rejected(self):
        macro = build_macro()
        _, errors = validate_slot_values(macro, {"invoice_no": "bad\x00id"})
        self.assertTrue(errors)

    def test_bound_input_forbidden_term_stops_before_submit(self):
        """绑定后的值携带 '..' → guard 禁词在 perform 前拦截。"""
        macro = build_macro()
        ex = FakeExecutor(controls_ok())
        res = MacroRunner(ex).run(macro, {"invoice_no": "INV..2027"})
        self.assertEqual(res["status"], "stopped_at_step")
        self.assertEqual(res["failed_step"], 0)
        self.assertEqual(ex.performed_steps(), [])


class TestReplayStateMachine(unittest.TestCase):
    def test_full_replay_zero_llm_calls(self):
        macro = build_macro()
        ex = FakeExecutor(controls_ok())
        res = MacroRunner(ex).run(macro, SLOTS_OK)
        self.assertEqual(res["status"], "completed")
        self.assertEqual(res["completed_steps"], 3)
        self.assertEqual(res["llm_calls_used"], 0)
        self.assertEqual(ex.performed_steps(), [0, 1, 2])
        typed = [c for c in ex.calls if c[0] == "perform" and c[1] == "type_text"]
        self.assertEqual(typed[0][2], "INV-2027-777")

    def test_step2_failure_stops_step3_submit(self):
        """红线：第 2 步失败，第 3 步「保存」绝不执行。"""
        macro = build_macro()
        ex = FakeExecutor(controls_ok(), perform_results={1: False})
        res = MacroRunner(ex).run(macro, SLOTS_OK)
        self.assertEqual(res["status"], "stopped_at_step")
        self.assertEqual(res["failed_step"], 1)
        self.assertEqual(res["completed_steps"], 1)
        self.assertEqual(ex.performed_steps(), [0, 1])
        self.assertNotIn(2, ex.performed_steps())

    def test_postcondition_failure_stops_following(self):
        macro = build_macro()
        ex = FakeExecutor(controls_ok(), post_results=[False, False, False])
        res = MacroRunner(ex).run(macro, SLOTS_OK)
        self.assertEqual(res["status"], "stopped_at_step")
        self.assertEqual(res["failed_step"], 1)
        self.assertEqual(ex.performed_steps(), [0, 1])
        self.assertNotIn(2, ex.performed_steps())
        self.assertEqual(ex.post_checks, 3)

    def test_postcondition_retry_then_pass(self):
        macro = build_macro()
        ex = FakeExecutor(controls_ok(), post_results=[False, True])
        res = MacroRunner(ex).run(macro, SLOTS_OK)
        self.assertEqual(res["status"], "completed")
        self.assertEqual(res["trace"][1]["postcondition_attempts"], 2)

    def test_locator_failure_stops_immediately(self):
        macro = build_macro()
        # 查询/保存按钮消失；查询步（无坐标兜底）锚点失效必须立即停止，
        # 保存步的同分辨率坐标兜底属合法行为，已有专门测试覆盖。
        macro.steps[1].locator_spec.fallback = None
        controls = controls_ok()[:1]
        ex = FakeExecutor(controls)
        res = MacroRunner(ex).run(macro, SLOTS_OK)
        self.assertEqual(res["status"], "stopped_at_step")
        self.assertEqual(res["failed_step"], 1)
        self.assertEqual(ex.performed_steps(), [0])

    def test_ambiguous_target_stops_no_blind_click(self):
        """红线：回放中同名按钮歧义 → 停止，绝不用旧坐标兜底盲点。"""
        macro = build_macro()
        # 「保存」按钮 automation_id 全部丢失且出现两个同名按钮 → role_and_name 歧义，
        # 即使屏幕尺寸一致，坐标兜底也必须被歧义守卫拒绝。
        controls = controls_ok()
        controls[2] = ctl("Button", "保存", None, (500, 400, 80, 30))
        controls.append(ctl("Button", "保存", None, (500, 500, 80, 30)))
        ex = FakeExecutor(controls)
        res = MacroRunner(ex).run(macro, SLOTS_OK)
        self.assertEqual(res["status"], "stopped_at_step")
        self.assertEqual(res["failed_step"], 2)
        self.assertTrue(res["trace"][2]["resolution"]["ambiguous"])
        self.assertEqual(ex.performed_steps(), [0, 1])

    def test_needs_approval_blocks_execution(self):
        macro = build_macro(requires_approval=True)
        ex = FakeExecutor(controls_ok())
        res = MacroRunner(ex).run(macro, SLOTS_OK)
        self.assertEqual(res["status"], "needs_approval")
        self.assertEqual(ex.performed_steps(), [])

    def test_approved_sensitive_macro_runs(self):
        macro = build_macro(requires_approval=True)
        ex = FakeExecutor(controls_ok())
        res = MacroRunner(ex).run(macro, SLOTS_OK, approved=True)
        self.assertEqual(res["status"], "completed")
        self.assertEqual(res["llm_calls_used"], 0)

    def test_dry_run_no_actions(self):
        macro = build_macro()
        ex = FakeExecutor(controls_ok())
        res = MacroRunner(ex).run(macro, SLOTS_OK, dry_run=True)
        self.assertEqual(res["status"], "dry_run_ok")
        self.assertEqual(res["completed_steps"], 3)
        self.assertEqual(ex.performed_steps(), [])
        self.assertEqual(ex.post_checks, 0)
        self.assertEqual(res["llm_calls_used"], 0)

    def test_dry_run_detects_unresolvable_step(self):
        macro = build_macro()
        macro.steps[2].locator_spec.fallback = None  # 排除合法的坐标兜底，专测锚点失效
        ex = FakeExecutor(controls_ok()[:2])
        res = MacroRunner(ex).run(macro, SLOTS_OK, dry_run=True)
        self.assertEqual(res["status"], "stopped_at_step")
        self.assertEqual(res["failed_step"], 2)
        self.assertEqual(ex.performed_steps(), [])

    def test_dry_run_still_validates_slots(self):
        macro = build_macro()
        ex = FakeExecutor(controls_ok())
        res = MacroRunner(ex).run(macro, {}, dry_run=True)
        self.assertEqual(res["status"], "invalid_slots")

    def test_dry_run_sensitive_macro_still_needs_approval(self):
        """保守设计：审批门禁统一前置，敏感宏连演练都需显式批准。"""
        macro = build_macro(requires_approval=True)
        ex = FakeExecutor(controls_ok())
        res = MacroRunner(ex).run(macro, SLOTS_OK, dry_run=True)
        self.assertEqual(res["status"], "needs_approval")
        res = MacroRunner(ex).run(macro, SLOTS_OK, dry_run=True, approved=True)
        self.assertEqual(res["status"], "dry_run_ok")
        self.assertEqual(ex.performed_steps(), [])

    def test_injected_clock_called_on_retries(self):
        ticks = []
        macro = build_macro()
        ex = FakeExecutor(controls_ok(), post_results=[False, True])
        runner = MacroRunner(ex, clock=lambda: ticks.append(1))
        res = runner.run(macro, SLOTS_OK)
        self.assertEqual(res["status"], "completed")
        self.assertGreaterEqual(len(ticks), 2)

    def test_max_steps_guard(self):
        macro = build_macro()
        macro.safety["max_steps"] = 2
        ex = FakeExecutor(controls_ok())
        res = MacroRunner(ex).run(macro, SLOTS_OK)
        self.assertEqual(res["status"], "stopped_at_step")
        self.assertEqual(ex.performed_steps(), [])

    def test_executor_missing_method_rejected(self):
        class Broken:
            def find_controls(self):
                return []
        with self.assertRaises(ValueError):
            MacroRunner(Broken())

    def test_window_moved_replay_still_hits_new_bbox(self):
        """窗口平移 200px 后回放：perform 收到的是新坐标而非录制坐标。"""
        macro = build_macro()
        moved = [ctl("Edit", "单号", "txtInvoice", (300, 400, 200, 24)),
                 ctl("Button", "查询", "btnQuery", (520, 400, 80, 30)),
                 ctl("Button", "保存", "btnSave", (700, 600, 80, 30))]
        ex = FakeExecutor(moved)
        res = MacroRunner(ex).run(macro, SLOTS_OK)
        self.assertEqual(res["status"], "completed")
        clicks = [c for c in ex.calls if c[0] == "perform" and c[1] == "click"]
        self.assertEqual(clicks[-1][2], [700, 600, 80, 30])

    def test_stopped_result_structure_complete(self):
        macro = build_macro()
        ex = FakeExecutor(controls_ok(), perform_results={1: False})
        res = MacroRunner(ex).run(macro, SLOTS_OK)
        for key in ("status", "completed_steps", "failed_step", "llm_calls_used", "reason", "trace"):
            self.assertIn(key, res)
        self.assertIsInstance(res["trace"], list)
        self.assertEqual(res["trace"][-1]["step_index"], 1)


if __name__ == "__main__":
    unittest.main()
