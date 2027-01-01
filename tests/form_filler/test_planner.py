"""planner + runner 测试：类型策略、幂等、必填阻断、读回即停、零提交。"""
import unittest

from neurocu.form_filler import (
    FieldRequest,
    FormFieldControl,
    build_fill_plan,
    build_mapping,
    SimulatedFormRunner,
    ALLOWED_OPS,
)


def C(cid, role="edit", label="", **kw):
    return FormFieldControl(control_id=cid, role=role, label=label, **kw)


def plan_of(reqs, controls):
    return build_fill_plan(build_mapping(reqs, controls), reqs, controls)


def ops(plan, key=None):
    return [s["op"] for s in plan["steps"] if key is None or s.get("key") == key]


class TestTypeStrategies(unittest.TestCase):
    def test_combo_never_blind_type(self):
        controls = [C("cb", role="combo", label="发票类型", options=["普票", "专票"])]
        reqs = [FieldRequest("kind", "发票类型", "专票")]
        p = plan_of(reqs, controls)
        self.assertTrue(p["ok"])
        self.assertNotIn("type", ops(p))
        self.assertIn("select_option", ops(p))
        self.assertEqual(p["fields"][0]["strategy"], "direct_select")

    def test_combo_searchable_uses_filter_then_select(self):
        controls = [C("cb", role="combo", label="开户银行", options=["工行上海分行", "建行上海分行"], searchable=True)]
        reqs = [FieldRequest("bank", "开户银行", "工行上海分行")]
        p = plan_of(reqs, controls)
        self.assertEqual(ops(p), ["focus", "type_to_filter", "select_option", "verify_value"])
        self.assertEqual(p["fields"][0]["strategy"], "search_select")
        # type_to_filter 之后必须仍有 select_option 落值
        self.assertEqual(ops(p)[-2], "select_option")

    def test_picker_select_not_type(self):
        controls = [C("pk", role="picker", label="币种", options=["CNY", "USD"])]
        reqs = [FieldRequest("cur", "币种", "CNY")]
        p = plan_of(reqs, controls)
        self.assertNotIn("type", ops(p))
        self.assertIn("select_option", ops(p))

    def test_radio_select(self):
        controls = [C("rd", role="radio", label="纳税人类型", options=["一般纳税人", "小规模"])]
        reqs = [FieldRequest("taxpayer", "纳税人类型", "一般纳税人")]
        p = plan_of(reqs, controls)
        self.assertIn("select_option", ops(p))
        self.assertNotIn("type", ops(p))

    def test_check_true_already_true_zero_toggle(self):
        controls = [C("ck", role="check", label="同意条款", current_value=True)]
        reqs = [FieldRequest("agree", "同意条款", True)]
        p = plan_of(reqs, controls)
        self.assertNotIn("set_check", ops(p))
        self.assertNotIn("click", ops(p))
        self.assertEqual(p["fields"][0]["strategy"], "noop_already_set")
        self.assertEqual(ops(p), ["verify_value"])

    def test_check_false_already_false_zero_toggle(self):
        controls = [C("ck", role="check", label="订阅通知", current_value=False)]
        reqs = [FieldRequest("sub", "订阅通知", False)]
        p = plan_of(reqs, controls)
        self.assertNotIn("set_check", ops(p))

    def test_check_false_to_true_single_set(self):
        controls = [C("ck", role="check", label="同意条款", current_value=False)]
        reqs = [FieldRequest("agree", "同意条款", True)]
        p = plan_of(reqs, controls)
        sets = [s for s in p["steps"] if s["op"] == "set_check"]
        self.assertEqual(len(sets), 1)
        self.assertIs(sets[0]["checked"], True)
        self.assertNotIn("click", ops(p))

    def test_check_true_to_false_explicit_unset(self):
        controls = [C("ck", role="check", label="订阅通知", current_value=True)]
        reqs = [FieldRequest("sub", "订阅通知", False)]
        p = plan_of(reqs, controls)
        sets = [s for s in p["steps"] if s["op"] == "set_check"]
        self.assertEqual(len(sets), 1)
        self.assertIs(sets[0]["checked"], False)

    def test_edit_focus_clear_type_verify(self):
        controls = [C("e", label="发票抬头", current_value="旧值")]
        reqs = [FieldRequest("title", "发票抬头", "新公司")]
        p = plan_of(reqs, controls)
        self.assertEqual(ops(p), ["focus", "clear", "type", "verify_value"])

    def test_edit_empty_skips_clear(self):
        controls = [C("e", label="发票抬头", current_value="")]
        reqs = [FieldRequest("title", "发票抬头", "新公司")]
        p = plan_of(reqs, controls)
        self.assertEqual(ops(p), ["focus", "type", "verify_value"])

    def test_spin_numeric_type(self):
        controls = [C("sp", role="spin", label="数量", current_value="3")]
        reqs = [FieldRequest("qty", "数量", 5, {"type": "int_range", "min": 1, "max": 99})]
        p = plan_of(reqs, controls)
        self.assertEqual(ops(p), ["focus", "clear", "type", "verify_value"])
        typed = [s for s in p["steps"] if s["op"] == "type"][0]
        self.assertEqual(typed["text"], "5")


class TestBlockers(unittest.TestCase):
    def test_required_unmapped_blocks_everything(self):
        controls = [C("e", label="发票抬头")]
        reqs = [
            FieldRequest("title", "发票抬头", "公司A"),
            FieldRequest("taxno", "纳税人识别号", "91310000X", required=True),
        ]
        p = plan_of(reqs, controls)
        self.assertFalse(p["ok"])
        self.assertEqual(p["steps"], [])
        self.assertEqual(p["blockers"][0]["key"], "taxno")
        self.assertIn("必填项未映射", p["blockers"][0]["reason"])

    def test_optional_unmapped_skipped_not_blocked(self):
        controls = [C("e", label="发票抬头")]
        reqs = [
            FieldRequest("title", "发票抬头", "公司A"),
            FieldRequest("memo", "备注", "无"),
        ]
        p = plan_of(reqs, controls)
        self.assertTrue(p["ok"])
        self.assertEqual(p["skipped_optional"][0]["key"], "memo")

    def test_format_failure_blocks_plan(self):
        controls = [C("d", role="date", label="开票日期")]
        reqs = [FieldRequest("date", "开票日期", "2027-02-30", {"type": "date"}, required=True)]
        p = plan_of(reqs, controls)
        self.assertFalse(p["ok"])
        self.assertIn("值校验失败", p["blockers"][0]["reason"])

    def test_readonly_mapping_blocked(self):
        controls = [C("ro", role="edit", label="税额", is_readonly=True)]
        reqs = [FieldRequest("tax", "税额", 100)]
        mapping = {"mapped": [{"key": "tax", "control_id": "ro", "score": 1.0, "reason": "手工"}],
                   "unmapped": [], "unused_controls": []}
        p = build_fill_plan(mapping, reqs, controls)
        self.assertFalse(p["ok"])

    def test_duplicate_control_in_mapping_blocked(self):
        controls = [C("e", label="抬头")]
        reqs = [FieldRequest("a", "抬头", "x"), FieldRequest("b", "抬头", "y")]
        mapping = {"mapped": [
            {"key": "a", "control_id": "e", "score": 1.0, "reason": ""},
            {"key": "b", "control_id": "e", "score": 1.0, "reason": ""}],
            "unmapped": [], "unused_controls": []}
        p = build_fill_plan(mapping, reqs, controls)
        self.assertFalse(p["ok"])
        self.assertIn("一对一", p["blockers"][0]["reason"])

    def test_required_missing_from_mapping_entirely_blocked(self):
        controls = [C("e", label="抬头")]
        reqs = [FieldRequest("ghost", "幽灵字段", "x", required=True)]
        mapping = {"mapped": [], "unmapped": [], "unused_controls": ["e"]}
        p = build_fill_plan(mapping, reqs, controls)
        self.assertFalse(p["ok"])


class TestZeroSubmit(unittest.TestCase):
    def test_plan_contains_no_submit_even_with_button_present(self):
        controls = [
            C("e", label="发票抬头"),
            C("btn_submit", role="button", label="提交"),
            C("btn_save", role="button", label="保存"),
            C("btn_pay", role="button", label="支付"),
        ]
        reqs = [FieldRequest("title", "发票抬头", "公司A", required=True)]
        p = plan_of(reqs, controls)
        self.assertTrue(p["ok"])
        for s in p["steps"]:
            self.assertIn(s["op"], ALLOWED_OPS)
            self.assertNotIn("submit", s["op"])
            self.assertNotIn("click", s["op"])
            self.assertNotIn(s["target_id"], ("btn_submit", "btn_save", "btn_pay"))
        self.assertEqual(p["safety"]["submit_ops"], 0)
        self.assertFalse(p["safety"]["auto_submit"])

    def test_tampered_submit_plan_refused_by_runner(self):
        controls = [C("e", label="抬头"), C("btn", role="button", label="提交")]
        bad_plan = {"ok": True, "steps": [
            {"op": "type", "target_id": "e", "key": "t", "text": "x"},
            {"op": "click_submit", "target_id": "btn", "key": "t"}], "fields": []}
        runner = SimulatedFormRunner(controls)
        res = runner.run(bad_plan)
        self.assertFalse(res["ok"])
        self.assertEqual(res["executed_steps"], 0)  # 一步都不执行

    def test_tampered_button_target_refused(self):
        controls = [C("btn", role="button", label="保存")]
        bad_plan = {"ok": True, "steps": [
            {"op": "focus", "target_id": "btn", "key": "t"}], "fields": []}
        res = SimulatedFormRunner(controls).run(bad_plan)
        self.assertFalse(res["ok"])
        self.assertEqual(res["executed_steps"], 0)


class TestRunner(unittest.TestCase):
    def test_full_run_success(self):
        controls = [
            C("title", label="发票抬头"),
            C("kind", role="combo", label="发票类型", options=["普票", "专票"]),
            C("agree", role="check", label="同意条款", current_value=False),
            C("date", role="date", label="开票日期"),
        ]
        reqs = [
            FieldRequest("t", "发票抬头", "公司A", required=True),
            FieldRequest("k", "发票类型", "专票"),
            FieldRequest("a", "同意条款", True),
            FieldRequest("d", "开票日期", "2027年1月1日", {"type": "date"}),
        ]
        p = plan_of(reqs, controls)
        res = SimulatedFormRunner(controls).run(p)
        self.assertTrue(res["ok"])
        self.assertEqual(res["final_values"]["title"], "公司A")
        self.assertEqual(res["final_values"]["kind"], "专票")
        self.assertIs(res["final_values"]["agree"], True)
        self.assertEqual(res["final_values"]["date"], "2027-01-01")
        self.assertEqual(res["submit_actions"], 0)

    def test_verify_failure_stops_immediately(self):
        controls = [
            C("amt", label="金额"),
            C("memo", label="备注"),
            C("btn", role="button", label="提交"),
        ]
        # 金额框只收数字（digits_only 吞掉逗号）："1,234.50" 写入后变成 "1234.50"，
        # verify_value 读回不符 => 立即停止，备注绝不继续填，更无提交。
        reqs = [
            FieldRequest("amt", "金额", "1,234.50", required=True),
            FieldRequest("memo", "备注", "加急"),
        ]
        p = plan_of(reqs, controls)
        runner = SimulatedFormRunner(controls, quirks={"amt": {"digits_only": True}})
        res = runner.run(p)
        self.assertFalse(res["ok"])
        self.assertEqual(res["failed_key"], "amt")
        self.assertEqual(res["failed_control_id"], "amt")
        self.assertEqual(res["failed_op"], "verify_value")
        self.assertEqual(res["actual"], "1234.50")
        self.assertEqual(res["expected"], "1,234.50")
        # 备注未被碰过
        self.assertEqual(runner.state["memo"], controls[1].current_value)
        self.assertNotIn("memo", res["completed_fields"])
        self.assertEqual(res["submit_actions"], 0)
        self.assertGreater(res["remaining_steps"], 0)

    def test_readonly_world_stops(self):
        controls = [C("e", label="发票抬头"), C("m", label="备注")]
        reqs = [
            FieldRequest("t", "发票抬头", "公司A", required=True),
            FieldRequest("m", "备注", "x"),
        ]
        p = plan_of(reqs, controls)
        runner = SimulatedFormRunner(controls, quirks={"e": {"readonly_world": True}})
        res = runner.run(p)
        self.assertFalse(res["ok"])
        self.assertEqual(res["failed_key"], "t")
        self.assertNotIn("m", res["completed_fields"])

    def test_blocked_plan_never_executes(self):
        controls = [C("e", label="抬头")]
        reqs = [FieldRequest("need", " nowhere ", "x", required=True)]
        p = plan_of(reqs, controls)
        runner = SimulatedFormRunner(controls)
        res = runner.run(p)
        self.assertFalse(res["ok"])
        self.assertEqual(res["executed_steps"], 0)
        self.assertEqual(runner.state["e"], controls[0].current_value)

    def test_invalid_option_at_runtime_rejected(self):
        controls = [C("cb", role="combo", label="类型", options=["A", "B"])]
        reqs = [FieldRequest("k", "类型", "A")]
        p = plan_of(reqs, controls)
        # 世界变化：选项列表缩水，运行期抓错
        controls[0].options = ["B"]
        res = SimulatedFormRunner(controls).run(p)
        self.assertFalse(res["ok"])
        self.assertEqual(res["failed_op"], "select_option")

    def test_idempotent_check_run_zero_state_change(self):
        controls = [C("ck", role="check", label="同意", current_value=True)]
        reqs = [FieldRequest("a", "同意", True)]
        p = plan_of(reqs, controls)
        runner = SimulatedFormRunner(controls)
        res = runner.run(p)
        self.assertTrue(res["ok"])
        self.assertIs(runner.state["ck"], True)
        self.assertEqual([l["op"] for l in runner.log], ["verify_value"])


if __name__ == "__main__":
    unittest.main()