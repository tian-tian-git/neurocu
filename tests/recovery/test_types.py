# -*- coding: utf-8 -*-
"""数据结构契约、序列化与输入校验测试。"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path


from neurocu.recovery import FailureKind, FailureObservation, RecoveryLevel, RecoveryPlan


class TestTypes(unittest.TestCase):
    def test_observation_defaults(self):
        o = FailureObservation("t", "s", 0, "click", "no_effect", 1, 4)
        self.assertEqual(o.task_id, "t")
        self.assertEqual(o.actual_summary, "")
        self.assertEqual(o.ui_diff_ratio, 0.0)
        self.assertFalse(o.is_high_risk_action)
        self.assertFalse(o.is_sensitive_input)

    def test_failure_kind_enum_normalization(self):
        o = FailureObservation("t", "s", 0, "click", FailureKind.TIMEOUT, 1, 4)
        self.assertEqual(o.failure_kind, "timeout")

    def test_invalid_failure_kind_raises(self):
        with self.assertRaises(ValueError):
            FailureObservation("t", "s", 0, "click", "unknown_kind", 1, 4)

    def test_ui_diff_ratio_clamped(self):
        self.assertEqual(FailureObservation("t", "s", 0, "click", "no_effect", 1, 4,
                                            ui_diff_ratio=9.0).ui_diff_ratio, 1.0)
        self.assertEqual(FailureObservation("t", "s", 0, "click", "no_effect", 1, 4,
                                            ui_diff_ratio=-3.0).ui_diff_ratio, 0.0)

    def test_negative_budgets_raise(self):
        base = dict(task_id="t", step_id="s", attempt_index=0, action_type="click",
                    failure_kind="no_effect", evidence_level_reached=1, expected_evidence=4)
        for kw in ({"attempt_index": -1}, {"retry_budget_remaining": -1},
                   {"elapsed_total_ms": -1}, {"elapsed_ms": -1}, {"evidence_level_reached": -1}):
            with self.assertRaises(ValueError):
                FailureObservation(**{**base, **kw})

    def test_observation_roundtrip(self):
        o = FailureObservation("t1", "s2", 3, "type_text", "wrong_focus", 2, 4,
                               actual_summary="焦点错误", ui_diff_ratio=0.12,
                               is_sensitive_input=True, extra={"field": "pwd"})
        self.assertEqual(FailureObservation.from_dict(o.to_dict()), o)

    def test_plan_roundtrip_and_json(self):
        p = RecoveryPlan(level=2, strategy="safe_dialog_dismiss",
                         suggested_actions=[{"op": "press_key", "key": "esc"}],
                         rebind_target=True, cooldown_ms=600, reason="弹窗遮挡")
        text = json.dumps(p.to_dict(), ensure_ascii=False)
        self.assertEqual(RecoveryPlan.from_dict(json.loads(text)), p)

    def test_plan_invalid_level_raises(self):
        with self.assertRaises(ValueError):
            RecoveryPlan(level=6, strategy="bad")

    def test_plan_level_enum_and_negative_cooldown_clamp(self):
        p = RecoveryPlan(level=RecoveryLevel.L5_HUMAN_TAKEOVER, strategy="stop", cooldown_ms=-10)
        self.assertEqual(p.level, 5)
        self.assertEqual(p.cooldown_ms, 0)


if __name__ == "__main__":
    unittest.main()
