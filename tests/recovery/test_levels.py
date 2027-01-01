# -*- coding: utf-8 -*-
"""L1–L5 各级典型触发与升级条件测试。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path


from neurocu.recovery import FailureObservation, RecoveryEngine


def obs(**kw):
    base = dict(task_id="t", step_id="s", attempt_index=0, action_type="click",
                failure_kind="no_effect", evidence_level_reached=1, expected_evidence=4,
                ui_diff_ratio=0.0, elapsed_ms=100.0, retry_budget_remaining=10,
                elapsed_total_ms=100.0)
    base.update(kw)
    return FailureObservation(**base)


def fail_n(engine: RecoveryEngine, n: int, **kw) -> list:
    """同一 step 上连续模拟 n 次失败，返回每次的决策计划。"""
    plans = []
    for i in range(1, n + 1):
        o = obs(attempt_index=i, elapsed_total_ms=100.0 * i, **kw)
        p = engine.decide(o)
        engine.record_outcome(o.task_id, o.step_id, p, False, o)
        plans.append(p)
    return plans


class TestL1(unittest.TestCase):
    def test_no_effect_first_is_l1(self):
        p = RecoveryEngine().decide(obs(failure_kind="no_effect"))
        self.assertEqual(p.level, 1)
        self.assertEqual(p.strategy, "wait_reobserve_retry")
        self.assertFalse(p.need_slow_model)
        self.assertFalse(p.request_human)
        self.assertTrue(250 <= p.cooldown_ms <= 350)

    def test_timeout_first_is_l1(self):
        p = RecoveryEngine().decide(obs(failure_kind="timeout"))
        self.assertEqual(p.level, 1)
        self.assertFalse(p.need_slow_model)

    def test_mild_element_stale_first_rebinds(self):
        p = RecoveryEngine().decide(obs(failure_kind="element_stale"))
        self.assertEqual(p.level, 1)
        self.assertTrue(p.rebind_target)
        self.assertTrue(any(a["op"] == "rebind_target" for a in p.suggested_actions))

    def test_wrong_focus_first_taps_target(self):
        p = RecoveryEngine().decide(obs(failure_kind="wrong_focus", action_type="type_text"))
        self.assertEqual(p.level, 1)
        self.assertEqual(p.strategy, "focus_tap")
        self.assertTrue(any(a["op"] == "click" for a in p.suggested_actions))

    def test_evidence_mismatch_first_reverifies_without_blind_retry(self):
        p = RecoveryEngine().decide(obs(failure_kind="evidence_mismatch"))
        self.assertEqual(p.level, 1)
        self.assertEqual(p.strategy, "evidence_reverify")
        self.assertFalse(any(a["op"] in ("click", "type_text") for a in p.suggested_actions))


class TestL2(unittest.TestCase):
    def test_occluded_by_dialog_is_l2(self):
        p = RecoveryEngine().decide(obs(failure_kind="occluded_by_dialog"))
        self.assertEqual(p.level, 2)
        self.assertEqual(p.strategy, "safe_dialog_dismiss")
        self.assertTrue(p.rebind_target)

    def test_stagnation_no_effect_twice_is_l2(self):
        plans = fail_n(RecoveryEngine(), 3, failure_kind="no_effect", ui_diff_ratio=0.0)
        self.assertEqual(plans[2].level, 2)
        self.assertEqual(plans[2].strategy, "stagnation_cleanup")

    def test_wrong_focus_repeat_is_l2_focus_reset(self):
        plans = fail_n(RecoveryEngine(), 2, failure_kind="wrong_focus", action_type="type_text")
        self.assertEqual(plans[1].level, 2)
        self.assertEqual(plans[1].strategy, "focus_reset")
        self.assertTrue(any(a.get("target") == "safe_blank" for a in plans[1].suggested_actions))


class TestL3(unittest.TestCase):
    def test_after_two_rebind_failures_goes_l3(self):
        plans = fail_n(RecoveryEngine(), 3, failure_kind="element_stale")
        self.assertEqual([p.level for p in plans[:3]], [1, 1, 3])
        ops = {a["op"] for a in plans[2].suggested_actions}
        self.assertTrue({"refresh_uia", "ocr_locate", "template_match"}.issubset(ops))
        self.assertTrue(plans[2].rebind_target)
        self.assertFalse(plans[2].need_slow_model)

    def test_repeated_evidence_mismatch_goes_l3(self):
        plans = fail_n(RecoveryEngine(), 3, failure_kind="evidence_mismatch")
        self.assertEqual(plans[2].level, 3)


class TestL4(unittest.TestCase):
    def test_local_budget_reached_goes_l4(self):
        plans = fail_n(RecoveryEngine(), 5, failure_kind="element_stale")
        self.assertEqual(plans[4].level, 4)
        self.assertTrue(plans[4].need_slow_model)
        self.assertFalse(plans[4].request_human)

    def test_large_ui_diff_goes_l4_immediately(self):
        p = RecoveryEngine().decide(obs(ui_diff_ratio=0.52))
        self.assertEqual(p.level, 4)
        self.assertTrue(p.need_slow_model)

    def test_reversible_edit_gets_ctrl_z_rollback(self):
        o = obs(ui_diff_ratio=0.6, action_type="type_text", reversible_edit=True)
        p = RecoveryEngine().decide(o)
        self.assertEqual(p.level, 4)
        self.assertIn({"op": "press_key", "key": "ctrl+z"}, p.suggested_actions)


class TestL5(unittest.TestCase):
    def test_slow_model_budget_exhausted_goes_l5(self):
        plans = fail_n(RecoveryEngine(), 8, failure_kind="element_stale")
        self.assertEqual(plans[5].level, 4)
        self.assertEqual(plans[6].level, 5)
        self.assertTrue(plans[6].request_human)

    def test_zero_retry_budget_goes_l5(self):
        p = RecoveryEngine().decide(obs(retry_budget_remaining=0))
        self.assertEqual(p.level, 5)
        self.assertTrue(p.request_human)

    def test_time_budget_exhausted_goes_l5(self):
        p = RecoveryEngine().decide(obs(elapsed_total_ms=130_000.0))
        self.assertEqual(p.level, 5)
        self.assertTrue(p.request_human)

    def test_global_failure_cap_goes_l5(self):
        plans = fail_n(RecoveryEngine(max_total_failures=4), 5, failure_kind="element_stale")
        self.assertEqual(plans[4].level, 5)


if __name__ == "__main__":
    unittest.main()
