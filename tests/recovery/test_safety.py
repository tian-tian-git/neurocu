# -*- coding: utf-8 -*-
"""安全禁区、弹窗白名单、高风险与敏感输入红线测试。"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path


from neurocu.recovery import FailureObservation, RecoveryEngine

FORBIDDEN_TOKENS = ("confirm", "yes", "delete", "确定", "是", "删除", "bypass", "绕过", "ok_button")
FORBIDDEN_OPS = ("confirm_click", "click_confirm", "click_delete", "type_text", "retype")


def obs(**kw):
    base = dict(task_id="t", step_id="s", attempt_index=0, action_type="click",
                failure_kind="no_effect", evidence_level_reached=1, expected_evidence=4,
                ui_diff_ratio=0.0, elapsed_ms=100.0, retry_budget_remaining=10,
                elapsed_total_ms=100.0)
    base.update(kw)
    return FailureObservation(**base)


class TestSafetyRedLines(unittest.TestCase):
    def test_forbidden_blocked_first_call_is_l5_terminal(self):
        p = RecoveryEngine().decide(obs(failure_kind="forbidden_blocked"))
        self.assertEqual(p.level, 5)
        self.assertTrue(p.request_human)
        self.assertTrue(p.terminate_action)
        self.assertEqual(p.suggested_actions, [])

    def test_forbidden_blocked_never_bypass_even_after_history(self):
        e = RecoveryEngine()
        for i in range(1, 4):
            o = obs(attempt_index=i, failure_kind="element_stale", elapsed_total_ms=100 * i)
            e.record_outcome("t", "s", e.decide(o), False, o)
        p = e.decide(obs(attempt_index=4, failure_kind="forbidden_blocked", requires_approval=True))
        self.assertEqual(p.level, 5)
        self.assertTrue(p.terminate_action)
        self.assertEqual(p.suggested_actions, [])
        blob = json.dumps({"strategy": p.strategy,
                           "suggested_actions": p.suggested_actions}, ensure_ascii=False).lower()
        for tok in FORBIDDEN_TOKENS:
            self.assertNotIn(tok, blob)

    def test_dialog_dismiss_only_safe_close(self):
        p = RecoveryEngine().decide(obs(failure_kind="occluded_by_dialog"))
        self.assertEqual(p.level, 2)
        ops = {a["op"] for a in p.suggested_actions}
        self.assertTrue(ops.issubset({"press_key", "close_safe", "re_observe", "rebind_target"}))
        blob = json.dumps({"strategy": p.strategy,
                           "suggested_actions": p.suggested_actions}, ensure_ascii=False).lower()
        for tok in FORBIDDEN_TOKENS:
            self.assertNotIn(tok, blob)
        for a in p.suggested_actions:
            if a["op"] == "press_key":
                self.assertIn(a["key"], ("esc", "escape"))

    def test_dialog_confirm_only_has_no_close_safe(self):
        p = RecoveryEngine().decide(obs(failure_kind="occluded_by_dialog",
                                        dialog_has_confirm_only=True))
        ops = [a["op"] for a in p.suggested_actions]
        self.assertIn("press_key", ops)
        self.assertNotIn("close_safe", ops)

    def test_high_risk_unclear_no_effect_goes_l5(self):
        p = RecoveryEngine().decide(obs(is_high_risk_action=True, action_type="click",
                                        failure_kind="no_effect"))
        self.assertEqual(p.level, 5)
        self.assertTrue(p.request_human)
        self.assertEqual(p.suggested_actions, [])

    def test_high_risk_timeout_goes_l5(self):
        p = RecoveryEngine().decide(obs(is_high_risk_action=True, failure_kind="timeout",
                                        evidence_level_reached=1, expected_evidence=4))
        self.assertEqual(p.level, 5)
        self.assertEqual(p.suggested_actions, [])

    def test_high_risk_clear_stale_only_rebinds(self):
        p = RecoveryEngine().decide(obs(is_high_risk_action=True, failure_kind="element_stale",
                                        evidence_level_reached=4, expected_evidence=4))
        self.assertEqual(p.level, 3)
        self.assertTrue(p.rebind_target)
        for a in p.suggested_actions:
            self.assertNotIn(a["op"], FORBIDDEN_OPS)
            self.assertNotEqual(a.get("target"), "target_focus_area")

    def test_sensitive_input_wrong_focus_goes_l5_without_retype(self):
        p = RecoveryEngine().decide(obs(failure_kind="wrong_focus", action_type="type_text",
                                        is_sensitive_input=True))
        self.assertEqual(p.level, 5)
        self.assertTrue(p.request_human)
        self.assertEqual(p.suggested_actions, [])
        self.assertNotIn("type_text", json.dumps(p.to_dict()))

    def test_sensitive_input_no_effect_never_auto_retypes(self):
        p = RecoveryEngine().decide(obs(failure_kind="no_effect", action_type="type_text",
                                        is_sensitive_input=True))
        self.assertEqual(p.level, 5)
        self.assertEqual(p.suggested_actions, [])

    def test_non_reversible_edit_never_gets_ctrl_z(self):
        p = RecoveryEngine().decide(obs(ui_diff_ratio=0.6, action_type="type_text",
                                        reversible_edit=False))
        self.assertEqual(p.level, 4)
        self.assertFalse(any(a.get("key") == "ctrl+z" for a in p.suggested_actions))

    def test_high_risk_never_gets_ctrl_z_rollback(self):
        p = RecoveryEngine().decide(obs(ui_diff_ratio=0.6, action_type="type_text",
                                        reversible_edit=True, is_high_risk_action=True))
        self.assertEqual(p.level, 5)
        self.assertFalse(any(a.get("key") == "ctrl+z" for a in p.suggested_actions))


if __name__ == "__main__":
    unittest.main()
