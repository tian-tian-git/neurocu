"""聊天框换行防误发强测试：type_text 绝不带 \\n/\\r，绝不裸 Enter。"""

import os
import sys
import unittest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

from neurocu.text_guard import EditIntent, TextEditGuard, GuardError, simulate  # noqa: E402
from .helpers import (make_state, assert_no_bare_enter,  # noqa: E402
                           assert_no_newline_in_type_text)


def chat_state(value="", **kw):
    return make_state(value, role="chat_input", enter_submits=True, **kw)


class ChatSafetyTests(unittest.TestCase):
    def setUp(self):
        self.guard = TextEditGuard()

    def test_append_multiline_downgrades_newlines_to_space(self):
        plan = self.guard.plan(chat_state("已有草稿"),
                               EditIntent(mode="append", text="第一行\n第二行\n第三行"))
        self.assertTrue(plan["ok"])
        assert_no_newline_in_type_text(self, plan)
        assert_no_bare_enter(self, plan)
        self.assertEqual(plan["simulated_value"], "已有草稿第一行 第二行 第三行")
        self.assertIn("防止提前发出半截消息", "".join(plan["warnings"]))

    def test_crlf_and_cr_also_sanitized(self):
        plan = self.guard.plan(chat_state(),
                               EditIntent(mode="append", text="A\r\nB\rC\nD"))
        assert_no_newline_in_type_text(self, plan)
        assert_no_bare_enter(self, plan)
        self.assertEqual(plan["simulated_value"], "A B C D")

    def test_append_newline_in_chat_never_presses_enter(self):
        plan = self.guard.plan(chat_state("草稿"),
                               EditIntent(mode="append_newline", text="新的一句"))
        self.assertTrue(plan["ok"])
        assert_no_bare_enter(self, plan)
        assert_no_newline_in_type_text(self, plan)
        self.assertEqual(plan["simulated_value"], "草稿 新的一句")
        self.assertIn("换行", "".join(plan["warnings"]))

    def test_append_newline_empty_text_in_chat_safe(self):
        plan = self.guard.plan(chat_state("草稿"), EditIntent(mode="append_newline"))
        self.assertTrue(plan["ok"])
        assert_no_bare_enter(self, plan)
        self.assertEqual(plan["simulated_value"], "草稿 ")

    def test_replace_all_multiline_in_chat_sanitized(self):
        plan = self.guard.plan(chat_state(),
                               EditIntent(mode="replace_all", text="line1\nline2"))
        self.assertTrue(plan["ok"])
        assert_no_newline_in_type_text(self, plan)
        self.assertEqual(plan["simulated_value"], "line1 line2")

    def test_insert_at_cursor_multiline_in_chat_sanitized(self):
        plan = self.guard.plan(chat_state("前后", selection=(1, 1)),
                               EditIntent(mode="insert_at_cursor", text="上\n下"))
        assert_no_newline_in_type_text(self, plan)
        self.assertEqual(plan["simulated_value"], "前上 下后")

    def test_replace_substring_multiline_replacement_sanitized(self):
        plan = self.guard.plan(chat_state("请插入占位符谢谢"),
                               EditIntent(mode="replace_substring", text="甲\n乙",
                                          target_substring="占位符"))
        assert_no_newline_in_type_text(self, plan)
        self.assertEqual(plan["simulated_value"], "请插入甲 乙谢谢")

    def test_shift_enter_mode_uses_hotkey_not_bare_enter(self):
        guard = TextEditGuard(allow_chat_shift_enter=True)
        plan = guard.plan(chat_state(), EditIntent(mode="append", text="第一行\n第二行"))
        self.assertTrue(plan["ok"])
        assert_no_newline_in_type_text(self, plan)
        assert_no_bare_enter(self, plan)
        hotkeys = [s["value"] for s in plan["steps"] if s["op"] == "hotkey"]
        self.assertEqual(hotkeys, ["shift+enter"])
        self.assertEqual(plan["simulated_value"], "第一行\n第二行")

    def test_shift_enter_mode_append_newline(self):
        guard = TextEditGuard(allow_chat_shift_enter=True)
        plan = guard.plan(chat_state("正文"), EditIntent(mode="append_newline", text="续"))
        assert_no_bare_enter(self, plan)
        self.assertIn({"op": "hotkey", "value": "shift+enter"}, plan["steps"])
        self.assertEqual(plan["simulated_value"], "正文\n续")

    def test_shift_enter_mode_consecutive_newlines(self):
        guard = TextEditGuard(allow_chat_shift_enter=True)
        plan = guard.plan(chat_state(), EditIntent(mode="append", text="A\n\nB"))
        assert_no_newline_in_type_text(self, plan)
        self.assertEqual(plan["simulated_value"], "A\n\nB")
        hotkeys = [s for s in plan["steps"] if s["op"] == "hotkey"]
        self.assertEqual(len(hotkeys), 2)

    def test_chat_without_newlines_unchanged_no_warning(self):
        plan = self.guard.plan(chat_state(), EditIntent(mode="append", text="普通消息"))
        self.assertEqual(plan["simulated_value"], "普通消息")
        self.assertEqual(plan["warnings"], [])

    def test_normal_edit_keeps_newlines(self):
        plan = self.guard.plan(make_state("", role="multiline"),
                               EditIntent(mode="append", text="A\nB"))
        self.assertEqual(plan["simulated_value"], "A\nB")
        self.assertIn("\n", "".join(s["value"] for s in plan["steps"]
                                    if s["op"] == "type_text"))

    def test_simulate_rejects_type_text_with_newline_in_chat(self):
        state = chat_state()
        with self.assertRaises(GuardError):
            simulate(state, [{"op": "type_text", "value": "半截\n消息"}])

    def test_simulate_rejects_bare_enter_in_chat(self):
        state = chat_state()
        with self.assertRaises(GuardError):
            simulate(state, [{"op": "press_key", "value": "enter"}])

    def test_simulate_accepts_shift_enter_in_chat(self):
        state = chat_state("A")
        out = simulate(state, [{"op": "hotkey", "value": "shift+enter"},
                               {"op": "type_text", "value": "B"}])
        self.assertEqual(out.current_value, "A\nB")

    def test_every_chat_plan_step_audit(self):
        """遍历各模式，聊天框计划逐步审计不含发送触发。"""
        cases = [
            EditIntent(mode="append", text="a\nb"),
            EditIntent(mode="append_newline", text="c\nd"),
            EditIntent(mode="insert_at_cursor", text="e\nf"),
            EditIntent(mode="replace_all", text="g\nh", confirm_overwrite=True),
        ]
        for intent in cases:
            with self.subTest(mode=intent.mode):
                plan = self.guard.plan(chat_state("旧草稿"), intent)
                self.assertTrue(plan["ok"])
                assert_no_bare_enter(self, plan)
                assert_no_newline_in_type_text(self, plan)
                for s in plan["steps"]:
                    if s["op"] == "hotkey":
                        self.assertEqual(s["value"], "shift+enter")


if __name__ == "__main__":
    unittest.main()
