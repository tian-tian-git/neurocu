"""核心闸门强测试：非空框 replace_all / clear 必须显式 confirm_overwrite。"""

import os
import sys
import unittest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

from neurocu.text_guard import EditIntent, TextEditGuard, simulate  # noqa: E402
from .helpers import make_state  # noqa: E402


class ReplaceAllGuardTests(unittest.TestCase):
    def setUp(self):
        self.guard = TextEditGuard()
        self.original = "用户已经写好的原稿：今天天气不错，适合出去散步。" * 3

    def test_nonempty_replace_all_blocked_without_confirm(self):
        state = make_state(self.original)
        plan = self.guard.plan(state, EditIntent(mode="replace_all", text="全新内容"))
        self.assertFalse(plan["ok"])
        self.assertTrue(plan["blocked"])
        self.assertEqual(plan["reason"], "overwrite_requires_confirmation")
        self.assertEqual(plan["steps"], [])

    def test_block_warning_mentions_length_and_guidance(self):
        state = make_state(self.original)
        plan = self.guard.plan(state, EditIntent(mode="replace_all", text="全新内容"))
        joined = "".join(plan["warnings"])
        self.assertIn(str(len(self.original)), joined)
        self.assertIn("confirm_overwrite=True", joined)
        self.assertIn("append", joined)
        self.assertIn("备份", joined)

    def test_nonempty_replace_all_allowed_with_confirm(self):
        state = make_state(self.original)
        plan = self.guard.plan(
            state, EditIntent(mode="replace_all", text="全新内容", confirm_overwrite=True))
        self.assertTrue(plan["ok"])
        self.assertEqual(plan["simulated_value"], "全新内容")
        ops = [s["op"] for s in plan["steps"]]
        self.assertEqual(ops, ["focus", "set_selection", "type_text"])
        self.assertEqual(plan["steps"][1]["value"], {"start": 0, "end": len(self.original)})

    def test_empty_replace_all_allowed_without_confirm(self):
        state = make_state("")
        plan = self.guard.plan(state, EditIntent(mode="replace_all", text="第一句话"))
        self.assertTrue(plan["ok"])
        self.assertEqual(plan["simulated_value"], "第一句话")

    def test_confirm_default_is_false(self):
        self.assertIs(EditIntent(mode="replace_all", text="x").confirm_overwrite, False)

    def test_replace_all_simulated_selection_at_end(self):
        state = make_state("旧文", selection=(0, 2))
        plan = self.guard.plan(
            state, EditIntent(mode="replace_all", text="新文本ABC", confirm_overwrite=True))
        self.assertEqual(plan["simulated_selection"], [6, 6])

    def test_replace_all_never_uses_ctrl_a_or_clipboard(self):
        state = make_state(self.original)
        plan = self.guard.plan(
            state, EditIntent(mode="replace_all", text="新", confirm_overwrite=True))
        for s in plan["steps"]:
            blob = str(s.get("value", "")).lower()
            self.assertNotIn("ctrl+a", blob)
            self.assertNotIn("ctrl+v", blob)
            self.assertNotIn("ctrl+c", blob)

    def test_clear_nonempty_blocked_without_confirm(self):
        state = make_state(self.original)
        plan = self.guard.plan(state, EditIntent(mode="clear"))
        self.assertTrue(plan["blocked"])
        self.assertEqual(plan["reason"], "overwrite_requires_confirmation")
        self.assertEqual(plan["steps"], [])

    def test_clear_nonempty_allowed_with_confirm(self):
        state = make_state(self.original)
        plan = self.guard.plan(state, EditIntent(mode="clear", confirm_overwrite=True))
        self.assertTrue(plan["ok"])
        self.assertEqual(plan["simulated_value"], "")
        self.assertIn("press_key", [s["op"] for s in plan["steps"]])

    def test_clear_empty_ok(self):
        plan = self.guard.plan(make_state(""), EditIntent(mode="clear"))
        self.assertTrue(plan["ok"])
        self.assertEqual(plan["simulated_value"], "")

    def test_confirm_overwrite_strict_bool(self):
        for bad in ("yes", 1, 0, "True"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    EditIntent(mode="replace_all", text="x", confirm_overwrite=bad)

    def test_replace_all_expected_contains_violation_blocked(self):
        state = make_state("重要原句必须保留，其余可改。")
        plan = self.guard.plan(state, EditIntent(
            mode="replace_all", text="全新内容", confirm_overwrite=True,
            expected_final_contains=["重要原句必须保留"]))
        self.assertTrue(plan["blocked"])
        self.assertEqual(plan["reason"], "expected_final_contains_violated")
        self.assertEqual(plan["steps"], [])

    def test_replace_all_declared_sentences_present_ok(self):
        state = make_state("重要原句必须保留，其余可改。")
        plan = self.guard.plan(state, EditIntent(
            mode="replace_all", text="全新内容。重要原句必须保留", confirm_overwrite=True,
            expected_final_contains=["重要原句必须保留"]))
        self.assertTrue(plan["ok"])

    def test_plan_accepts_dict_inputs(self):
        state = make_state("")
        plan = self.guard.plan(
            {"control_id": state.control_id, "role": "edit", "current_value": "",
             "selection_start": 0, "selection_end": 0},
            {"mode": "replace_all", "text": "你好"})
        self.assertTrue(plan["ok"])
        self.assertEqual(plan["simulated_value"], "你好")

    def test_blocked_plan_shape_and_log_safe(self):
        plan = self.guard.plan(make_state("非空"), EditIntent(mode="replace_all", text="x"))
        self.assertIn("log_safe", plan)
        self.assertEqual(plan["log_safe"]["steps"], [])
        self.assertFalse(plan["log_safe"]["ok"])
        self.assertIsNone(plan["expected_value"])

    def test_confirmed_plan_simulate_replay_matches(self):
        state = make_state(self.original, selection=(1, 9))
        plan = self.guard.plan(
            state, EditIntent(mode="replace_all", text="替换后的全文", confirm_overwrite=True))
        replay = simulate(state, plan["steps"])
        self.assertEqual(replay.current_value, plan["expected_value"])
        self.assertEqual(replay.current_value, "替换后的全文")


if __name__ == "__main__":
    unittest.main()
