"""只读/禁用、max_length、密码框保护与 log_safe 打码、预演自校验。"""

import os
import sys
import unittest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

from neurocu.text_guard import (AtomicStep, EditIntent, TextBoxState, TextEditGuard,  # noqa: E402
                        GuardError, simulate)
from .helpers import make_state  # noqa: E402


class ReadonlyDisabledTests(unittest.TestCase):
    def setUp(self):
        self.guard = TextEditGuard()

    def test_readonly_blocks_every_mode_zero_steps(self):
        for mode in ("replace_all", "append", "append_newline",
                     "insert_at_cursor", "clear"):
            with self.subTest(mode=mode):
                intent = EditIntent(mode=mode, text="x", confirm_overwrite=True)
                plan = self.guard.plan(make_state("原文", is_readonly=True), intent)
                self.assertFalse(plan["ok"])
                self.assertTrue(plan["blocked"])
                self.assertEqual(plan["reason"], "readonly_or_disabled")
                self.assertEqual(plan["steps"], [])

    def test_readonly_blocks_replace_substring(self):
        plan = self.guard.plan(
            make_state("有目标词", is_readonly=True),
            EditIntent(mode="replace_substring", text="新", target_substring="目标词"))
        self.assertEqual(plan["reason"], "readonly_or_disabled")
        self.assertEqual(plan["steps"], [])

    def test_disabled_blocks(self):
        plan = self.guard.plan(make_state("原文", is_enabled=False),
                               EditIntent(mode="append", text="x"))
        self.assertEqual(plan["reason"], "readonly_or_disabled")
        self.assertEqual(plan["steps"], [])

    def test_readonly_role_field_blocks(self):
        plan = self.guard.plan(make_state("原文", role="readonly", is_readonly=True),
                               EditIntent(mode="append", text="x"))
        self.assertTrue(plan["blocked"])

    def test_readonly_even_empty_value_blocks(self):
        plan = self.guard.plan(make_state("", is_readonly=True),
                               EditIntent(mode="replace_all", text="x"))
        self.assertEqual(plan["reason"], "readonly_or_disabled")

    def test_simulate_rejects_mutation_on_readonly(self):
        with self.assertRaises(GuardError):
            simulate(make_state("x", is_readonly=True),
                     [{"op": "type_text", "value": "y"}])


class MaxLengthTests(unittest.TestCase):
    def setUp(self):
        self.guard = TextEditGuard()

    def test_append_overflow_blocked_with_overflow_count(self):
        state = make_state("12345678", max_length=10)
        plan = self.guard.plan(state, EditIntent(mode="append", text="ABCDE"))
        self.assertTrue(plan["blocked"])
        self.assertEqual(plan["reason"], "max_length_exceeded")
        self.assertEqual(plan["steps"], [])
        self.assertIn("超长 3 字", "".join(plan["warnings"]))

    def test_replace_all_overflow_blocked_even_confirmed(self):
        state = make_state("旧", max_length=3)
        plan = self.guard.plan(state, EditIntent(
            mode="replace_all", text="一二三四五", confirm_overwrite=True))
        self.assertEqual(plan["reason"], "max_length_exceeded")

    def test_exact_fit_allowed(self):
        state = make_state("123", max_length=5)
        plan = self.guard.plan(state, EditIntent(mode="append", text="45"))
        self.assertTrue(plan["ok"])
        self.assertEqual(plan["simulated_value"], "12345")

    def test_replace_substring_growth_overflow_blocked(self):
        state = make_state("aXb", max_length=4)
        plan = self.guard.plan(state, EditIntent(
            mode="replace_substring", text="LONG", target_substring="X"))
        self.assertEqual(plan["reason"], "max_length_exceeded")

    def test_replace_substring_shrink_ok(self):
        state = make_state("aLONGb", max_length=4)
        plan = self.guard.plan(state, EditIntent(
            mode="replace_substring", text="x", target_substring="LONG"))
        self.assertTrue(plan["ok"])
        self.assertEqual(plan["simulated_value"], "axb")

    def test_insert_overflow_blocked(self):
        state = make_state("abcd", selection=(2, 2), max_length=5)
        plan = self.guard.plan(state, EditIntent(mode="insert_at_cursor", text="XYZ"))
        self.assertEqual(plan["reason"], "max_length_exceeded")

    def test_simulate_truncates_at_max_length(self):
        state = make_state("12345", max_length=7)
        out = simulate(state, [{"op": "set_selection",
                                "value": {"start": 5, "end": 5}},
                               {"op": "type_text", "value": "6789"}])
        self.assertEqual(out.current_value, "1234567")


class PasswordTests(unittest.TestCase):
    def setUp(self):
        self.guard = TextEditGuard()

    def test_append_to_nonempty_password_blocked_by_default(self):
        plan = self.guard.plan(make_state("oldpw", role="password"),
                               EditIntent(mode="append", text="123"))
        self.assertTrue(plan["blocked"])
        self.assertEqual(plan["reason"], "password_incremental_forbidden")
        self.assertEqual(plan["steps"], [])

    def test_append_to_empty_password_blocked_by_default(self):
        plan = self.guard.plan(make_state("", role="password"),
                               EditIntent(mode="append", text="pw"))
        self.assertEqual(plan["reason"], "password_incremental_forbidden")

    def test_insert_and_substring_password_blocked(self):
        for intent in (EditIntent(mode="insert_at_cursor", text="x"),
                       EditIntent(mode="replace_substring", text="y",
                                  target_substring="o"),
                       EditIntent(mode="append_newline", text="z")):
            with self.subTest(mode=intent.mode):
                plan = self.guard.plan(make_state("old", role="password"), intent)
                self.assertEqual(plan["reason"], "password_incremental_forbidden")

    def test_replace_all_empty_password_ok_with_sensitive_flag(self):
        plan = self.guard.plan(make_state("", role="password"),
                               EditIntent(mode="replace_all", text="S3cret!pw"))
        self.assertTrue(plan["ok"])
        self.assertTrue(plan["sensitive"])
        ops = [s["op"] for s in plan["steps"]]
        self.assertEqual(ops, ["focus", "set_selection", "type_text"])
        self.assertEqual(plan["steps"][1]["value"], {"start": 0, "end": 0})

    def test_replace_all_nonempty_password_needs_confirm(self):
        state = make_state("oldpw", role="password")
        blocked = self.guard.plan(state, EditIntent(mode="replace_all", text="NewPw!"))
        self.assertEqual(blocked["reason"], "overwrite_requires_confirmation")
        allowed = self.guard.plan(state, EditIntent(
            mode="replace_all", text="NewPw!", confirm_overwrite=True))
        self.assertTrue(allowed["ok"])
        self.assertEqual(allowed["steps"][1]["value"], {"start": 0, "end": 5})
        self.assertEqual(allowed["simulated_value"], "NewPw!")

    def test_log_safe_masks_password_everywhere(self):
        secret = "SuperSecret#2027"
        plan = self.guard.plan(make_state("", role="password"),
                               EditIntent(mode="replace_all", text=secret))
        safe = plan["log_safe"]
        for s in safe["steps"]:
            if s["op"] == "type_text":
                self.assertNotIn(secret, str(s["value"]))
                self.assertEqual(s["value"], "******")
        self.assertNotIn(secret, str(safe.get("expected_value")))
        self.assertNotIn(secret, str(safe.get("simulated_value")))
        self.assertNotIn(secret, str(safe.get("warnings")))
        self.assertTrue(safe["sensitive"])

    def test_log_safe_keeps_non_sensitive_plans_readable(self):
        plan = self.guard.plan(make_state(""), EditIntent(mode="append", text="普通"))
        self.assertFalse(plan["sensitive"])
        typed = [s["value"] for s in plan["log_safe"]["steps"] if s["op"] == "type_text"]
        self.assertEqual(typed, ["普通"])

    def test_allow_password_flag_enables_incremental_masked(self):
        guard = TextEditGuard(allow_password=True)
        plan = guard.plan(make_state("old", role="password"),
                          EditIntent(mode="append", text="NEW"))
        self.assertTrue(plan["ok"])
        self.assertEqual(plan["simulated_value"], "oldNEW")
        typed = [s["value"] for s in plan["log_safe"]["steps"] if s["op"] == "type_text"]
        self.assertEqual(typed, ["******"])

    def test_blocked_password_plan_log_safe_has_no_plaintext(self):
        plan = self.guard.plan(make_state("oldpw", role="password"),
                               EditIntent(mode="append", text="LeakMe"))
        self.assertNotIn("LeakMe", str(plan["log_safe"]))


class SelfCheckAndSimulateTests(unittest.TestCase):
    def setUp(self):
        self.guard = TextEditGuard()

    def test_simulate_set_selection_and_type_replaces_selection(self):
        state = make_state("ABCDE", selection=(1, 4))
        out = simulate(state, [{"op": "type_text", "value": "x"}])
        self.assertEqual(out.current_value, "AxE")
        self.assertEqual((out.selection_start, out.selection_end), (2, 2))

    def test_simulate_backspace_and_delete(self):
        state = make_state("abc", selection=(3, 3))
        out = simulate(state, [{"op": "press_key", "value": "backspace"}])
        self.assertEqual(out.current_value, "ab")
        state2 = make_state("abc", selection=(0, 0))
        out2 = simulate(state2, [{"op": "press_key", "value": "delete"}])
        self.assertEqual(out2.current_value, "bc")

    def test_simulate_selection_delete(self):
        state = make_state("abcdef", selection=(1, 4))
        out = simulate(state, [{"op": "press_key", "value": "delete"}])
        self.assertEqual(out.current_value, "aef")

    def test_simulate_enter_inserts_newline_in_normal_edit(self):
        out = simulate(make_state("a"), [{"op": "press_key", "value": "enter"}])
        self.assertEqual(out.current_value, "a\n")

    def test_simulate_rejects_out_of_range_selection(self):
        with self.assertRaises(GuardError):
            simulate(make_state("abc"),
                     [{"op": "set_selection", "value": {"start": 0, "end": 9}}])

    def test_simulate_rejects_unknown_op_and_key(self):
        with self.assertRaises(GuardError):
            simulate(make_state("abc"), [{"op": "paste_clipboard", "value": "x"}])
        with self.assertRaises(GuardError):
            simulate(make_state("abc"), [{"op": "press_key", "value": "f5"}])

    def test_simulate_does_not_mutate_input_state(self):
        state = make_state("原始", selection=(0, 2))
        simulate(state, [{"op": "type_text", "value": "新"}])
        self.assertEqual(state.current_value, "原始")

    def test_atomic_step_dataclass_accepted_by_simulate(self):
        out = simulate(make_state("ab"),
                       [AtomicStep("set_selection", {"start": 2, "end": 2}),
                        AtomicStep("type_text", "c")])
        self.assertEqual(out.current_value, "abc")

    def test_state_validation_rejects_bad_selection(self):
        with self.assertRaises(ValueError):
            make_state("abc", selection=(2, 1))
        with self.assertRaises(ValueError):
            make_state("abc", selection=(0, 9))
        with self.assertRaises(ValueError):
            make_state("abc", selection=(-1, 2))

    def test_invalid_mode_raises(self):
        with self.assertRaises(ValueError):
            EditIntent(mode="delete_everything", text="x")

    def test_expected_contains_type_validation(self):
        with self.assertRaises(ValueError):
            EditIntent(mode="append", text="x", expected_final_contains="不是列表")
        with self.assertRaises(ValueError):
            EditIntent(mode="append", text="x", expected_final_contains=[123])


if __name__ == "__main__":
    unittest.main()
