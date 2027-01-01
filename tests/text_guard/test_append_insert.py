"""append / append_newline / insert_at_cursor：保护原文与选区语义。"""

import os
import sys
import unittest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

from neurocu.text_guard import EditIntent, TextEditGuard, simulate  # noqa: E402
from .helpers import make_state  # noqa: E402


class AppendTests(unittest.TestCase):
    def setUp(self):
        self.guard = TextEditGuard()

    def test_append_with_middle_cursor_and_5char_selection_keeps_all(self):
        """任务书强测试：光标在中间且选中 5 个字，追加必须原文一字不少。"""
        value = "ABCDEFGHIJ" * 5  # 50 字
        state = make_state(value, selection=(7, 12))  # 选中 5 个字
        plan = self.guard.plan(state, EditIntent(mode="append", text="末尾备注"))
        self.assertTrue(plan["ok"])
        self.assertTrue(plan["simulated_value"].startswith(value))
        self.assertEqual(plan["simulated_value"], value + "末尾备注")
        self.assertEqual(len(plan["simulated_value"]), len(value) + 4)

    def test_append_first_selection_step_moves_to_end(self):
        value = "0123456789"
        state = make_state(value, selection=(2, 7))
        plan = self.guard.plan(state, EditIntent(mode="append", text="X"))
        self.assertEqual(plan["steps"][0]["op"], "focus")
        sel = plan["steps"][1]
        self.assertEqual(sel["op"], "set_selection")
        self.assertEqual(sel["value"], {"start": len(value), "end": len(value)})

    def test_append_on_empty(self):
        plan = self.guard.plan(make_state(""), EditIntent(mode="append", text="首句"))
        self.assertTrue(plan["ok"])
        self.assertEqual(plan["simulated_value"], "首句")

    def test_append_empty_text_is_noop(self):
        plan = self.guard.plan(make_state("原文", selection=(0, 2)),
                               EditIntent(mode="append", text=""))
        self.assertTrue(plan["ok"])
        self.assertEqual(plan["simulated_value"], "原文")

    def test_append_does_not_touch_original_state_object(self):
        state = make_state("原文", selection=(0, 2))
        before = state.current_value
        self.guard.plan(state, EditIntent(mode="append", text="新增"))
        self.assertEqual(state.current_value, before)
        self.assertEqual((state.selection_start, state.selection_end), (0, 2))

    def test_append_multiline_text_in_normal_edit_ok(self):
        plan = self.guard.plan(make_state("标题", role="multiline"),
                               EditIntent(mode="append", text="\n第二段\n第三段"))
        self.assertTrue(plan["ok"])
        self.assertEqual(plan["simulated_value"], "标题\n第二段\n第三段")

    def test_append_max_length_exact_fit_ok(self):
        state = make_state("12345", max_length=7)
        plan = self.guard.plan(state, EditIntent(mode="append", text="67"))
        self.assertTrue(plan["ok"])
        self.assertEqual(plan["simulated_value"], "1234567")

    def test_append_never_rewrites_whole_text(self):
        value = "长文" * 100
        plan = self.guard.plan(make_state(value), EditIntent(mode="append", text="尾"))
        sels = [s["value"] for s in plan["steps"] if s["op"] == "set_selection"]
        for sel in sels:
            self.assertFalse(sel["start"] == 0 and sel["end"] == len(value),
                             "append 不应出现全选式 set_selection(0, len)")


class AppendNewlineTests(unittest.TestCase):
    def setUp(self):
        self.guard = TextEditGuard()

    def test_append_newline_multiline_uses_enter(self):
        plan = self.guard.plan(make_state("第一段", role="multiline"),
                               EditIntent(mode="append_newline", text="第二段"))
        self.assertTrue(plan["ok"])
        self.assertEqual(plan["simulated_value"], "第一段\n第二段")
        keys = [s["value"] for s in plan["steps"] if s["op"] == "press_key"]
        self.assertIn("enter", keys)

    def test_append_newline_moves_cursor_to_end_first(self):
        value = "已有正文"
        state = make_state(value, role="multiline", selection=(0, 4))
        plan = self.guard.plan(state, EditIntent(mode="append_newline", text="补充"))
        sel = plan["steps"][1]
        self.assertEqual(sel["value"], {"start": len(value), "end": len(value)})
        self.assertEqual(plan["simulated_value"], value + "\n补充")

    def test_append_newline_empty_text_still_adds_newline(self):
        plan = self.guard.plan(make_state("行", role="multiline"),
                               EditIntent(mode="append_newline", text=""))
        self.assertTrue(plan["ok"])
        self.assertEqual(plan["simulated_value"], "行\n")

    def test_append_newline_normal_edit_ok(self):
        plan = self.guard.plan(make_state("abc"), EditIntent(mode="append_newline", text="d"))
        self.assertEqual(plan["simulated_value"], "abc\nd")


class InsertAtCursorTests(unittest.TestCase):
    def setUp(self):
        self.guard = TextEditGuard()

    def test_insert_plain_cursor_in_middle(self):
        state = make_state("你好世界", selection=(2, 2))
        plan = self.guard.plan(state, EditIntent(mode="insert_at_cursor", text="，美丽的"))
        self.assertTrue(plan["ok"])
        self.assertEqual(plan["simulated_value"], "你好，美丽的世界")

    def test_insert_with_selection_warns_and_replaces_selection(self):
        state = make_state("ABCDEFGH", selection=(2, 5))  # 选中 CDE
        plan = self.guard.plan(state, EditIntent(mode="insert_at_cursor", text="X"))
        self.assertTrue(plan["ok"])
        self.assertEqual(plan["simulated_value"], "ABXFGH")
        self.assertIn("当前存在选区，插入将替换选中文字", plan["warnings"])

    def test_insert_no_selection_no_warning(self):
        state = make_state("ABCD", selection=(2, 2))
        plan = self.guard.plan(state, EditIntent(mode="insert_at_cursor", text="X"))
        self.assertNotIn("当前存在选区，插入将替换选中文字", plan["warnings"])

    def test_insert_keeps_selection_position_not_moves_to_end(self):
        state = make_state("0123456789", selection=(3, 3))
        plan = self.guard.plan(state, EditIntent(mode="insert_at_cursor", text="X"))
        sel = plan["steps"][1]
        self.assertEqual(sel["value"], {"start": 3, "end": 3})
        self.assertEqual(plan["simulated_value"], "012X3456789")

    def test_insert_at_start_and_end_boundaries(self):
        for pos, expect in ((0, "Xabc"), (3, "abcX")):
            with self.subTest(pos=pos):
                plan = self.guard.plan(make_state("abc", selection=(pos, pos)),
                                       EditIntent(mode="insert_at_cursor", text="X"))
                self.assertEqual(plan["simulated_value"], expect)

    def test_insert_empty_text_with_selection_is_noop_not_delete(self):
        state = make_state("ABCDEFGH", selection=(2, 5))
        plan = self.guard.plan(state, EditIntent(mode="insert_at_cursor", text=""))
        self.assertTrue(plan["ok"])
        self.assertEqual(plan["simulated_value"], "ABCDEFGH")

    def test_insert_expected_contains_guard(self):
        state = make_state("关键句子在此，其余内容。", selection=(0, 6))
        plan = self.guard.plan(state, EditIntent(
            mode="insert_at_cursor", text="覆盖", expected_final_contains=["关键句子在此"]))
        self.assertTrue(plan["blocked"])
        self.assertEqual(plan["reason"], "expected_final_contains_violated")


if __name__ == "__main__":
    unittest.main()
