"""distiller 与 resolver 专项测试：蒸馏幂等、优先级、歧义拒绝、几何/分辨率防错。"""
import os
import sys
import unittest


from neurocu.skill_distiller.schema import ElementSnapshot, LocatorSpec, TraceStep
from neurocu.skill_distiller.distiller import SkillDistiller
from neurocu.skill_distiller.resolver import resolve_locator


def ctl(role, name, aid=None, bbox=(10, 10, 80, 30), ancestors=(), screen=(1920, 1080), **kw):
    return ElementSnapshot(role=role, name=name, automation_id=aid, bbox=list(bbox),
                           screen_size=list(screen), ancestors=list(ancestors), **kw)


ROW1 = {"role": "ListItem", "name": "订单 A"}
ROW2 = {"role": "ListItem", "name": "订单 B"}


def sample_traces():
    return [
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


class TestDistiller(unittest.TestCase):
    def setUp(self):
        self.distiller = SkillDistiller()

    def test_distill_id_deterministic(self):
        a = self.distiller.distill(sample_traces(), "归档宏")
        b = self.distiller.distill(sample_traces(), "归档宏")
        self.assertEqual(a.macro_id, b.macro_id)
        self.assertRegex(a.macro_id, r"^[0-9a-f]{12}$")

    def test_distill_different_content_different_id(self):
        a = self.distiller.distill(sample_traces(), "归档宏")
        b = self.distiller.distill(sample_traces(), "另一个宏")
        self.assertNotEqual(a.macro_id, b.macro_id)

    def test_failed_step_skipped(self):
        traces = sample_traces()
        traces.insert(1, TraceStep(step_index=9, action_type="click",
                                   target=ctl("Button", "误点", None), success=False))
        macro = self.distiller.distill(traces, "宏", on_failure="skip")
        self.assertEqual(len(macro.steps), 3)
        self.assertEqual([s.step_index for s in macro.steps], [0, 1, 2])

    def test_failed_step_error_mode_raises(self):
        traces = sample_traces()
        traces[1] = TraceStep(step_index=1, action_type="click",
                              target=ctl("Button", "查询", "btnQuery"), success=False)
        with self.assertRaises(ValueError):
            self.distiller.distill(traces, "宏", on_failure="error")

    def test_all_failed_raises(self):
        traces = [TraceStep(step_index=0, action_type="hotkey", input_value="ctrl+s", success=False)]
        with self.assertRaises(ValueError):
            self.distiller.distill(traces, "宏")

    def test_empty_traces_raises(self):
        with self.assertRaises(ValueError):
            self.distiller.distill([], "宏")

    def test_locator_priority_order(self):
        macro = self.distiller.distill(sample_traces(), "宏")
        spec = macro.steps[2].locator_spec
        self.assertEqual(spec.locators[0]["kind"], "automation_id")
        self.assertEqual(spec.locators[0]["value"], "btnSave")
        self.assertEqual(spec.locators[1], {"kind": "role_and_name", "role": "Button", "name": "保存"})
        self.assertEqual(spec.fallback["kind"], "bbox")
        self.assertTrue(spec.fallback["lowest_priority_fallback"])
        self.assertEqual(spec.recorded_screen_size, [1920, 1080])

    def test_input_and_postcondition_parameterized_anchor_untouched(self):
        traces = sample_traces()
        traces[1].postcondition = {"kind": "text_present", "text": "INV-2027-001 已保存"}
        macro = self.distiller.distill(traces, "宏", {"invoice_no": "INV-2027-001"})
        self.assertEqual(macro.steps[0].input_value, "${invoice_no}")
        self.assertEqual(macro.steps[1].postcondition["text"], "${invoice_no} 已保存")
        names = [loc.get("name") for s in macro.steps if s.locator_spec for loc in s.locator_spec.locators]
        self.assertIn("保存", names)
        for n in names:
            self.assertNotIn("${", n or "")

    def test_sensitive_delete_marks_approval(self):
        traces = [TraceStep(step_index=0, action_type="click",
                            target=ctl("Button", "删除", "btnDel", ancestors=[ROW1]))]
        macro = self.distiller.distill(traces, "删除宏")
        self.assertTrue(macro.safety["requires_approval"])

    def test_sensitive_pay_english_marks_approval(self):
        traces = [TraceStep(step_index=0, action_type="click",
                            target=ctl("Button", "Pay Now", "btnPay"))]
        self.assertTrue(self.distiller.distill(traces, "支付宏").safety["requires_approval"])

    def test_benign_macro_no_approval(self):
        macro = self.distiller.distill(sample_traces(), "宏")
        self.assertFalse(macro.safety["requires_approval"])

    def test_guard_and_timeout_generated(self):
        macro = self.distiller.distill(sample_traces(), "宏")
        for step in macro.steps:
            self.assertTrue(step.guard["target_visible"])
            self.assertIn("..", step.guard["forbidden_terms"])
            self.assertGreater(step.timeout_ms, 0)

    def test_generalized_target_name_not_used_as_anchor(self):
        traces = [TraceStep(step_index=0, action_type="click",
                            target=ctl("ListItem", "2027-01", "itemMonth"))]
        macro = self.distiller.distill(traces, "宏")
        kinds = [loc["kind"] for loc in macro.steps[0].locator_spec.locators]
        self.assertIn("automation_id", kinds)
        self.assertNotIn("role_and_name", kinds)

    def test_ancestors_path_locator_generated(self):
        traces = [TraceStep(step_index=0, action_type="click",
                            target=ctl("Button", "删除", None, ancestors=[ROW2], sibling_index=3))]
        macro = self.distiller.distill(traces, "宏")
        locs = macro.steps[0].locator_spec.locators
        path_locs = [l for l in locs if l["kind"] == "role_and_path"]
        self.assertEqual(len(path_locs), 1)
        self.assertEqual(path_locs[0]["path"], [dict(ROW2, automation_id=None)])
        self.assertEqual(path_locs[0]["sibling_index"], 3)


class TestResolver(unittest.TestCase):
    def test_automation_id_beats_name(self):
        spec = LocatorSpec(locators=[{"kind": "automation_id", "value": "btnSave"},
                                     {"kind": "role_and_name", "role": "Button", "name": "保存"}])
        controls = [ctl("Button", "保存", "other", (900, 900, 80, 30)),
                    ctl("Button", "别的名字", "btnSave", (100, 100, 80, 30))]
        res = resolve_locator(spec, controls)
        self.assertTrue(res["found"])
        self.assertEqual(res["matched_by"], "automation_id")
        self.assertEqual(res["bbox"], [100, 100, 80, 30])

    def test_name_changed_automation_id_still_finds(self):
        spec = LocatorSpec(locators=[{"kind": "automation_id", "value": "btnSave"},
                                     {"kind": "role_and_name", "role": "Button", "name": "保存"}])
        res = resolve_locator(spec, [ctl("Button", "Save (S)", "btnSave", (42, 84, 90, 28))])
        self.assertTrue(res["found"])
        self.assertEqual(res["matched_by"], "automation_id")

    def test_name_fallback_when_no_automation_id(self):
        spec = LocatorSpec(locators=[{"kind": "role_and_name", "role": "Button", "name": "保存"}])
        res = resolve_locator(spec, [ctl("Button", "保存", None, (7, 8, 80, 30))])
        self.assertTrue(res["found"])
        self.assertEqual(res["matched_by"], "role_and_name")

    def test_same_name_ambiguous_refuses_first(self):
        """红线：多个同名「删除」按钮，无消歧锚点时绝不盲点第一个。"""
        spec = LocatorSpec(locators=[{"kind": "role_and_name", "role": "Button", "name": "删除"}])
        controls = [ctl("Button", "删除", None, (10, 100, 60, 20)),
                    ctl("Button", "删除", None, (10, 200, 60, 20)),
                    ctl("Button", "删除", None, (10, 300, 60, 20))]
        res = resolve_locator(spec, controls)
        self.assertFalse(res["found"])
        self.assertTrue(res["ambiguous"])
        self.assertEqual(res["ambiguous_count"], 3)
        self.assertIsNone(res["bbox"])

    def test_ancestors_disambiguate_correct_row(self):
        spec = LocatorSpec(locators=[
            {"kind": "role_and_name", "role": "Button", "name": "删除"},
            {"kind": "role_and_path", "role": "Button", "name": "删除", "path": [ROW2]},
        ])
        controls = [ctl("Button", "删除", None, (10, 100, 60, 20), ancestors=[ROW1]),
                    ctl("Button", "删除", None, (10, 200, 60, 20), ancestors=[ROW2])]
        res = resolve_locator(spec, controls)
        self.assertTrue(res["found"])
        self.assertEqual(res["matched_by"], "role_and_path")
        self.assertEqual(res["bbox"], [10, 200, 60, 20])

    def test_ancestors_still_ambiguous_refuses(self):
        spec = LocatorSpec(locators=[
            {"kind": "role_and_path", "role": "Button", "name": "删除", "path": [ROW1]},
        ])
        controls = [ctl("Button", "删除", None, (10, 100, 60, 20), ancestors=[ROW1]),
                    ctl("Button", "删除", None, (10, 160, 60, 20), ancestors=[ROW1])]
        res = resolve_locator(spec, controls)
        self.assertFalse(res["found"])
        self.assertTrue(res["ambiguous"])

    def test_sibling_index_disambiguates(self):
        spec = LocatorSpec(locators=[
            {"kind": "role_and_path", "role": "Button", "name": "删除", "path": [ROW1], "sibling_index": 2},
        ])
        controls = [ctl("Button", "删除", None, (10, 100, 60, 20), ancestors=[ROW1], sibling_index=1),
                    ctl("Button", "删除", None, (10, 160, 60, 20), ancestors=[ROW1], sibling_index=2)]
        res = resolve_locator(spec, controls)
        self.assertTrue(res["found"])
        self.assertEqual(res["bbox"], [10, 160, 60, 20])

    def test_path_subsequence_tolerates_extra_dynamic_layer(self):
        spec = LocatorSpec(locators=[
            {"kind": "role_and_path", "role": "Button", "name": "删除", "path": [ROW2]},
        ])
        extra = {"role": "Pane", "name": "动态容器"}
        controls = [ctl("Button", "删除", None, (10, 200, 60, 20), ancestors=[extra, ROW2])]
        res = resolve_locator(spec, controls)
        self.assertTrue(res["found"])

    def test_window_shift_200px_anchor_still_hits(self):
        spec = LocatorSpec(locators=[{"kind": "automation_id", "value": "btnSave"}],
                           fallback={"kind": "bbox", "lowest_priority_fallback": True, "bbox": [500, 400, 80, 30]},
                           recorded_screen_size=[1920, 1080])
        shifted = ctl("Button", "保存", "btnSave", (700, 600, 80, 30))
        res = resolve_locator(spec, [shifted], screen_size=(1920, 1080))
        self.assertTrue(res["found"])
        self.assertEqual(res["matched_by"], "automation_id")
        self.assertEqual(res["bbox"], [700, 600, 80, 30])
        self.assertNotEqual(res["bbox"], [500, 400, 80, 30])

    def test_resolution_scale_change_uses_anchor_not_old_coords(self):
        spec = LocatorSpec(locators=[{"kind": "role_and_name", "role": "Button", "name": "导出"}],
                           fallback={"kind": "bbox", "lowest_priority_fallback": True, "bbox": [820, 562, 90, 30]},
                           recorded_screen_size=[1920, 1080])
        scaled = ctl("Button", "导出", None, (1230, 843, 135, 45), screen=(2880, 1620))
        res = resolve_locator(spec, [scaled], screen_size=(2880, 1620))
        self.assertTrue(res["found"])
        self.assertEqual(res["matched_by"], "role_and_name")
        self.assertEqual(res["bbox"], [1230, 843, 135, 45])

    def test_bbox_fallback_allowed_same_resolution(self):
        spec = LocatorSpec(locators=[{"kind": "automation_id", "value": "gone"}],
                           fallback={"kind": "bbox", "lowest_priority_fallback": True, "bbox": [820, 562, 90, 30]},
                           recorded_screen_size=[1920, 1080])
        res = resolve_locator(spec, [ctl("Button", "无关", "x")], screen_size=(1920, 1080))
        self.assertTrue(res["found"])
        self.assertEqual(res["matched_by"], "bbox_fallback")
        self.assertEqual(res["bbox"], [820, 562, 90, 30])
        self.assertLess(res["score"], 0.5)

    def test_bbox_fallback_rejected_different_resolution(self):
        spec = LocatorSpec(locators=[{"kind": "automation_id", "value": "gone"}],
                           fallback={"kind": "bbox", "lowest_priority_fallback": True, "bbox": [820, 562, 90, 30]},
                           recorded_screen_size=[1920, 1080])
        res = resolve_locator(spec, [ctl("Button", "无关", "x")], screen_size=(2560, 1440))
        self.assertFalse(res["found"])
        self.assertIsNone(res["bbox"])
        self.assertIn("不一致", res["reason"])
        self.assertIn("坐标兜底被拒绝", res["reason"])

    def test_invisible_controls_excluded(self):
        spec = LocatorSpec(locators=[{"kind": "automation_id", "value": "btnSave"}])
        res = resolve_locator(spec, [ctl("Button", "保存", "btnSave", visible=False)])
        self.assertFalse(res["found"])

    def test_relative_anchor_below_hits(self):
        spec = LocatorSpec(locators=[
            {"kind": "relative_text_anchor", "anchor": "文件名", "offset_dir": "below", "role": "Edit"},
        ])
        label = ctl("Text", "文件名", None, (100, 100, 60, 20))
        edit = ctl("Edit", "", "txtFile", (100, 130, 200, 24))
        far = ctl("Edit", "", "txtOther", (100, 600, 200, 24))
        res = resolve_locator(spec, [label, far, edit])
        self.assertTrue(res["found"])
        self.assertEqual(res["matched_by"], "relative_text_anchor")
        self.assertEqual(res["bbox"], [100, 130, 200, 24])

    def test_relative_anchor_ambiguous_anchor_refuses(self):
        spec = LocatorSpec(locators=[
            {"kind": "relative_text_anchor", "anchor": "文件名", "offset_dir": "below", "role": "Edit"},
        ])
        labels = [ctl("Text", "文件名", None, (100, 100, 60, 20)),
                  ctl("Text", "文件名", None, (500, 100, 60, 20))]
        edits = [ctl("Edit", "", None, (100, 130, 200, 24)),
                 ctl("Edit", "", None, (500, 130, 200, 24))]
        res = resolve_locator(spec, labels + edits)
        self.assertFalse(res["found"])
        self.assertTrue(res["ambiguous"])

    def test_empty_controls_not_found(self):
        spec = LocatorSpec(locators=[{"kind": "automation_id", "value": "btnSave"}])
        res = resolve_locator(spec, [])
        self.assertFalse(res["found"])
        self.assertEqual(res["ambiguous_count"], 0)

    def test_unicode_normalization_matches(self):
        spec = LocatorSpec(locators=[{"kind": "role_and_name", "role": "Button", "name": "保存(S)"}])
        res = resolve_locator(spec, [ctl("Button", "保存（Ｓ）", None)])
        self.assertTrue(res["found"])


if __name__ == "__main__":
    unittest.main()
