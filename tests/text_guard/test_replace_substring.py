"""replace_substring：局部精确替换，严禁为一个词重写整篇长文。"""

import os
import sys
import unittest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

from neurocu.text_guard import EditIntent, TextEditGuard, simulate  # noqa: E402
from .helpers import make_state  # noqa: E402


def _intent(target, text, occurrence="first", **kw):
    return EditIntent(mode="replace_substring", text=text,
                      target_substring=target, occurrence=occurrence, **kw)


class ReplaceSubstringTests(unittest.TestCase):
    def setUp(self):
        self.guard = TextEditGuard()
        self.long_text = "开头段落。" + "无关正文内容，" * 80 + "结尾段落。"

    def test_first_replaces_only_first_occurrence(self):
        value = "cat and cat and cat"
        plan = self.guard.plan(make_state(value), _intent("cat", "dog"))
        self.assertTrue(plan["ok"])
        self.assertEqual(plan["simulated_value"], "dog and cat and cat")

    def test_last_replaces_only_last_occurrence(self):
        value = "cat and cat and cat"
        plan = self.guard.plan(make_state(value), _intent("cat", "dog", "last"))
        self.assertEqual(plan["simulated_value"], "cat and cat and dog")

    def test_all_replaces_every_occurrence(self):
        value = "cat and cat and cat"
        plan = self.guard.plan(make_state(value), _intent("cat", "dog", "all"))
        self.assertEqual(plan["simulated_value"], "dog and dog and dog")

    def test_all_overlapping_nonoverlap_semantics(self):
        value = "aaaa"
        plan = self.guard.plan(make_state(value), _intent("aa", "b", "all"))
        self.assertEqual(plan["simulated_value"], "bb")  # str.replace 非重叠语义

    def test_not_found_blocks_with_zero_steps(self):
        plan = self.guard.plan(make_state("完全无关的内容"), _intent("不存在的词", "x"))
        self.assertFalse(plan["ok"])
        self.assertEqual(plan["reason"], "target_substring_not_found")
        self.assertEqual(plan["steps"], [])

    def test_first_does_not_rewrite_whole_long_text(self):
        value = self.long_text.replace("结尾段落。", "错别字段落。")
        plan = self.guard.plan(make_state(value), _intent("错别字", "修正词"))
        self.assertTrue(plan["ok"])
        sels = [s["value"] for s in plan["steps"] if s["op"] == "set_selection"]
        self.assertEqual(len(sels), 1)
        self.assertEqual(sels[0]["end"] - sels[0]["start"], len("错别字"))
        for sel in sels:
            self.assertFalse(sel["start"] == 0 and sel["end"] == len(value),
                             "严禁为替换一个词全选重写整篇长文")
        typed = "".join(s["value"] for s in plan["steps"] if s["op"] == "type_text")
        self.assertEqual(typed, "修正词")

    def test_all_two_occurrences_minimal_steps(self):
        """任务书故事②：一个词出现两处，逐处精确替换不重写全文。"""
        value = self.long_text.replace("开头段落。", "错词段落。").replace("结尾段落。", "错词段落。")
        plan = self.guard.plan(make_state(value), _intent("错词", "对词", "all"))
        self.assertTrue(plan["ok"])
        self.assertEqual(plan["simulated_value"].count("对词"), 2)
        self.assertNotIn("错词", plan["simulated_value"])
        sels = [s["value"] for s in plan["steps"] if s["op"] == "set_selection"]
        self.assertEqual(len(sels), 2)
        for sel in sels:
            self.assertEqual(sel["end"] - sel["start"], len("错词"))

    def test_all_with_length_change_offsets_correct(self):
        value = "aXbXcXd"
        plan = self.guard.plan(make_state(value), _intent("X", "LONG", "all"))
        self.assertEqual(plan["simulated_value"], "aLONGbLONGcLONGd")

    def test_all_with_shorter_replacement_offsets_correct(self):
        value = "aLONGbLONGc"
        plan = self.guard.plan(make_state(value), _intent("LONG", "x", "all"))
        self.assertEqual(plan["simulated_value"], "axbxc")

    def test_all_delete_occurrences_empty_text(self):
        value = "去掉【标记】这里【标记】结束"
        plan = self.guard.plan(make_state(value), _intent("【标记】", "", "all"))
        self.assertTrue(plan["ok"])
        self.assertEqual(plan["simulated_value"], "去掉这里结束")

    def test_first_delete_occurrence_empty_text(self):
        value = "A[del]B[del]C"
        plan = self.guard.plan(make_state(value), _intent("[del]", ""))
        self.assertEqual(plan["simulated_value"], "AB[del]C")

    def test_target_equals_replacement_noop(self):
        plan = self.guard.plan(make_state("abc"), _intent("b", "b"))
        self.assertTrue(plan["ok"])
        self.assertEqual(plan["steps"], [])
        self.assertEqual(plan["simulated_value"], "abc")

    def test_missing_target_substring_raises_valueerror(self):
        with self.assertRaises(ValueError):
            EditIntent(mode="replace_substring", text="x", target_substring=None)
        with self.assertRaises(ValueError):
            EditIntent(mode="replace_substring", text="x", target_substring="")

    def test_invalid_occurrence_raises_valueerror(self):
        with self.assertRaises(ValueError):
            EditIntent(mode="replace_substring", text="x", target_substring="a",
                       occurrence="second")

    def test_expected_contains_protects_other_sentences(self):
        value = "关键原句甲。错词在此。关键原句乙。"
        plan = self.guard.plan(make_state(value), _intent(
            "错词", "对词", expected_final_contains=["关键原句甲。", "关键原句乙。"]))
        self.assertTrue(plan["ok"])

    def test_expected_contains_violation_blocks(self):
        value = "关键原句在此。"
        plan = self.guard.plan(make_state(value), _intent(
            "关键原句", "别的", expected_final_contains=["关键原句在此。"]))
        self.assertTrue(plan["blocked"])
        self.assertEqual(plan["reason"], "expected_final_contains_violated")
        self.assertEqual(plan["steps"], [])

    def test_replace_substring_needs_no_overwrite_confirm(self):
        value = "非空长文里有错词一个。"
        plan = self.guard.plan(make_state(value), _intent("错词", "对词"))
        self.assertTrue(plan["ok"])  # 局部替换不受 confirm_overwrite 闸门限制

    def test_unicode_emoji_offsets_are_codepoint_based(self):
        value = "前🦝缀🦝后"
        plan = self.guard.plan(make_state(value), _intent("🦝", "浣熊", "all"))
        self.assertEqual(plan["simulated_value"], "前浣熊缀浣熊后")

    def test_simulate_replay_equals_expected(self):
        value = "x1y1z1"
        plan = self.guard.plan(make_state(value), _intent("1", "22", "all"))
        replay = simulate(make_state(value), plan["steps"])
        self.assertEqual(replay.current_value, "x22y22z22")
        self.assertEqual(replay.current_value, plan["expected_value"])


if __name__ == "__main__":
    unittest.main()
