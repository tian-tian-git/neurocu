"""schema 与 slots 专项测试：槽位/锚点边界、类型推断、结构校验。"""
import os
import sys
import unittest


from neurocu.skill_distiller.schema import (
    ElementSnapshot, LocatorSpec, MacroStep, SkillMacro, TraceStep, slot_refs,
)
from neurocu.skill_distiller.slots import (
    extract_slots, infer_kind, is_generalized_name, parameterize_text,
)


def btn(name, aid=None, bbox=(10, 10, 80, 30), ancestors=(), screen=(1920, 1080), **kw):
    return ElementSnapshot(role="Button", name=name, automation_id=aid, bbox=list(bbox),
                           screen_size=list(screen), ancestors=list(ancestors), **kw)


def field(name, aid=None, bbox=(10, 60, 200, 24), ancestors=(), screen=(1920, 1080), **kw):
    return ElementSnapshot(role="Edit", name=name, automation_id=aid, bbox=list(bbox),
                           screen_size=list(screen), ancestors=list(ancestors), **kw)


def typing_step(idx, value, target=None, post=None):
    return TraceStep(step_index=idx, action_type="type_text", target=target,
                     input_value=value, postcondition=post, success=True, timestamp_ms=idx * 100.0)


class TestSchema(unittest.TestCase):
    def test_element_snapshot_ancestors_truncated_to_5(self):
        anc = [{"role": "Pane", "name": f"层{i}"} for i in range(8)]
        snap = btn("保存", ancestors=anc)
        self.assertEqual(len(snap.ancestors), 5)

    def test_element_snapshot_rejects_bad_bbox(self):
        with self.assertRaises(ValueError):
            ElementSnapshot(role="Button", name="x", bbox=[1, 2, 3])

    def test_element_snapshot_rejects_bool_sibling_index(self):
        with self.assertRaises(ValueError):
            ElementSnapshot(role="Button", name="x", sibling_index=True)

    def test_trace_step_rejects_unknown_action(self):
        with self.assertRaises(ValueError):
            TraceStep(step_index=0, action_type="teleport")

    def test_trace_step_rejects_bad_postcondition_kind(self):
        with self.assertRaises(ValueError):
            TraceStep(step_index=0, action_type="click", postcondition={"kind": "vibes"})

    def test_locator_spec_requires_fallback_marker(self):
        with self.assertRaises(ValueError):
            LocatorSpec(locators=[], fallback={"kind": "bbox", "bbox": [1, 2, 3, 4]},
                        recorded_screen_size=[1920, 1080])

    def test_locator_spec_fallback_requires_recorded_screen(self):
        with self.assertRaises(ValueError):
            LocatorSpec(locators=[], fallback={"kind": "bbox", "lowest_priority_fallback": True,
                                               "bbox": [1, 2, 3, 4]})

    def test_locator_spec_rejects_wrong_priority_order(self):
        with self.assertRaises(ValueError):
            LocatorSpec(locators=[{"kind": "role_and_name", "role": "Button", "name": "保存"},
                                  {"kind": "automation_id", "value": "btnSave"}])

    def test_macro_step_click_requires_locator(self):
        with self.assertRaises(ValueError):
            MacroStep(step_index=0, action_type="click", locator_spec=None)

    def test_skill_macro_roundtrip_keeps_id(self):
        macro = SkillMacro(macro_id="abc123abc123", name="演示",
                           slots={"f": {"kind": "filename", "default": "a.pdf", "required": True}},
                           steps=[MacroStep(step_index=0, action_type="hotkey", input_value="ctrl+s")])
        again = SkillMacro.from_dict(macro.to_dict())
        self.assertEqual(again.macro_id, macro.macro_id)
        self.assertEqual(again.to_dict(), macro.to_dict())

    def test_slot_refs_extraction(self):
        self.assertEqual(slot_refs("归档 ${file} 到 ${month}，${file}"), ["file", "month"])
        self.assertEqual(slot_refs(None), [])


class TestSlotKindInference(unittest.TestCase):
    def test_date_month(self):
        self.assertEqual(infer_kind("2027-01"), "date")

    def test_date_day(self):
        self.assertEqual(infer_kind("2027-01-15"), "date")

    def test_filename(self):
        self.assertEqual(infer_kind("报表2027.pdf"), "filename")

    def test_int(self):
        self.assertEqual(infer_kind("42"), "int")

    def test_invoice_id_is_text(self):
        self.assertEqual(infer_kind("INV-2027-001"), "text")

    def test_plain_text(self):
        self.assertEqual(infer_kind("上月订单"), "text")

    def test_generalized_name_detection(self):
        for name in ("2027-01", "42", "a.pdf", "INV-2027-001", "订单 2027-01 明细"):
            self.assertTrue(is_generalized_name(name), name)
        for name in ("保存", "另存为", "删除", "文件名"):
            self.assertFalse(is_generalized_name(name), name)


class TestSlotExtraction(unittest.TestCase):
    def test_hint_extracts_from_input_value(self):
        traces = [typing_step(0, "INV-2027-001", field("单号", "txtInvoice"))]
        out = extract_slots(traces, {"invoice_no": "INV-2027-001"})
        self.assertIn("invoice_no", out["slots"])
        self.assertEqual(out["values"]["invoice_no"], "INV-2027-001")
        self.assertEqual(out["slots"]["invoice_no"]["kind"], "text")

    def test_button_anchor_never_slotted(self):
        """红线专项：按钮名「保存」「另存为」绝不进槽位。"""
        traces = [
            typing_step(0, "INV-2027-001", field("单号", "txtInvoice")),
            TraceStep(step_index=1, action_type="click", target=btn("保存", "btnSave"),
                      postcondition={"kind": "text_present", "text": "已保存"}),
            TraceStep(step_index=2, action_type="click", target=btn("另存为", "btnSaveAs")),
        ]
        out = extract_slots(traces, {"invoice_no": "INV-2027-001"})
        self.assertEqual(set(out["values"].values()), {"INV-2027-001"})
        for v in out["values"].values():
            self.assertNotIn("保存", v)
            self.assertNotIn("另存为", v)

    def test_hint_only_in_anchor_is_rejected(self):
        """hint 值只出现在按钮名/反馈文本、不在任何 input_value → 拒绝并记录。"""
        traces = [
            TraceStep(step_index=0, action_type="click", target=btn("保存", "btnSave"),
                      postcondition={"kind": "text_present", "text": "已保存"}),
        ]
        out = extract_slots(traces, {"save_btn": "保存"})
        self.assertEqual(out["slots"], {})
        self.assertIn("save_btn", out["ignored_hints"])

    def test_hint_in_input_and_anchor_slots_input_only(self):
        """「除非同时出现在 input_value 且有明确 hint」：允许槽位化输入值本身。"""
        traces = [typing_step(0, "保存", field("备注", "txtNote"))]
        out = extract_slots(traces, {"word": "保存"})
        self.assertEqual(out["values"].get("word"), "保存")
        self.assertEqual(parameterize_text("保存", {"保存": "word"}), "${word}")

    def test_postcondition_never_creates_new_slots(self):
        traces = [TraceStep(step_index=0, action_type="click", target=btn("查询", "btnQuery"),
                            postcondition={"kind": "text_present", "text": "已保存 2027-01"})]
        out = extract_slots(traces)
        self.assertEqual(out["slots"], {})

    def test_auto_date_filename_int(self):
        traces = [typing_step(0, "2027-01", field("月份", "txtMonth")),
                  typing_step(1, "报表.pdf", field("文件名", "txtFile")),
                  typing_step(2, "42", field("数量", "txtCount"))]
        out = extract_slots(traces)
        kinds = sorted(s["kind"] for s in out["slots"].values())
        self.assertEqual(kinds, ["date", "filename", "int"])
        self.assertEqual(set(out["values"].values()), {"2027-01", "报表.pdf", "42"})

    def test_auto_id_with_chinese_context(self):
        traces = [typing_step(0, "订单INV-2027-001导出", field("关键词", "txtKw"))]
        out = extract_slots(traces)
        self.assertIn("INV-2027-001", out["values"].values())

    def test_hint_overlaps_auto_no_duplicate_slot(self):
        traces = [typing_step(0, "INV-2027-001", field("单号", "txtInvoice"))]
        out = extract_slots(traces, {"invoice_no": "INV-2027-001"})
        self.assertEqual(len(out["slots"]), 1)

    def test_hotkey_not_parameterized(self):
        traces = [TraceStep(step_index=0, action_type="hotkey", input_value="ctrl+s")]
        out = extract_slots(traces)
        self.assertEqual(out["slots"], {})

    def test_select_value_is_parameterizable(self):
        traces = [TraceStep(step_index=0, action_type="select", target=field("月份", "cmbMonth"),
                            input_value="2027-01")]
        out = extract_slots(traces)
        self.assertEqual(list(out["values"].values()), ["2027-01"])

    def test_two_distinct_ints_both_slotted(self):
        traces = [typing_step(0, "42", field("数量", "txtA")),
                  typing_step(1, "424", field("编号", "txtB"))]
        out = extract_slots(traces)
        self.assertEqual(set(out["values"].values()), {"42", "424"})

    def test_parameterize_longest_first(self):
        text = "INV-2027-001 与 2027-01"
        out = parameterize_text(text, {"INV-2027-001": "invoice_no", "2027-01": "month"})
        self.assertEqual(out, "${invoice_no} 与 ${month}")


if __name__ == "__main__":
    unittest.main()
