# -*- coding: utf-8 -*-
"""防死循环收敛、冷却退避、步骤隔离与亚毫秒决策测试。"""
from __future__ import annotations

import json
import sys
import time
import unittest
from pathlib import Path


from neurocu.recovery import FailureObservation, RecoveryEngine, RecoveryPlan


def obs(**kw):
    base = dict(task_id="t", step_id="s", attempt_index=0, action_type="click",
                failure_kind="no_effect", evidence_level_reached=1, expected_evidence=4,
                ui_diff_ratio=0.0, elapsed_ms=100.0, retry_budget_remaining=10,
                elapsed_total_ms=100.0)
    base.update(kw)
    return FailureObservation(**base)


class TestAntiDeadloop(unittest.TestCase):
    def test_50_consecutive_failures_converge_within_12(self):
        e = RecoveryEngine()
        levels = []
        first_human = None
        for i in range(1, 51):
            o = obs(attempt_index=i, elapsed_total_ms=100.0 * i,
                    retry_budget_remaining=max(0, 30 - i))
            p = e.decide(o)
            e.record_outcome(o.task_id, o.step_id, p, False, o)
            levels.append(p.level)
            if first_human is None and p.request_human:
                first_human = i
        self.assertIsNotNone(first_human)
        self.assertLessEqual(first_human, 12)
        self.assertEqual(levels[-1], 5)
        self.assertTrue(all(l == 5 for l in levels[first_human - 1:]))

    def test_after_convergence_no_auto_actions(self):
        e = RecoveryEngine()
        for i in range(1, 21):
            o = obs(attempt_index=i, elapsed_total_ms=100.0 * i)
            p = e.decide(o)
            e.record_outcome(o.task_id, o.step_id, p, False, o)
            if i >= 7:
                self.assertTrue(p.request_human)
                self.assertEqual(p.suggested_actions, [])
                self.assertEqual(p.cooldown_ms, 0)

    def test_cooldown_exponential_monotonic_and_capped(self):
        e = RecoveryEngine()
        cooldowns = []
        terminal_cd = None
        for i in range(1, 9):
            o = obs(attempt_index=i, failure_kind="element_stale", elapsed_total_ms=100.0 * i)
            p = e.decide(o)
            e.record_outcome(o.task_id, o.step_id, p, False, o)
            if p.level == 5:
                terminal_cd = p.cooldown_ms
            else:
                cooldowns.append(p.cooldown_ms)
        self.assertGreaterEqual(len(cooldowns), 4)
        self.assertGreater(cooldowns[0], 0)
        for a, b in zip(cooldowns, cooldowns[1:]):
            self.assertGreaterEqual(b, a)
        self.assertLessEqual(max(cooldowns), e.cooldown_cap_ms)
        self.assertEqual(terminal_cd, 0)

    def test_cooldown_deterministic_for_same_seed(self):
        p1 = RecoveryEngine(seed=777).decide(obs())
        p2 = RecoveryEngine(seed=777).decide(obs())
        self.assertEqual(p1.cooldown_ms, p2.cooldown_ms)

    def test_different_steps_isolated(self):
        e = RecoveryEngine()
        for i in range(1, 5):
            o = obs(step_id="A", attempt_index=i, failure_kind="element_stale",
                    elapsed_total_ms=100 * i)
            e.record_outcome(o.task_id, o.step_id, e.decide(o), False, o)
        p_b = e.decide(obs(step_id="B", failure_kind="no_effect"))
        self.assertEqual(p_b.level, 1)
        self.assertEqual(e._step_streak("t", "A"), 4)
        self.assertEqual(e._step_streak("t", "B"), 0)

    def test_success_resets_step_budget(self):
        e = RecoveryEngine()
        for i in range(1, 4):
            o = obs(attempt_index=i, failure_kind="element_stale", elapsed_total_ms=100 * i)
            e.record_outcome(o.task_id, o.step_id, e.decide(o), False, o)
        recovery = RecoveryPlan(level=3, strategy="deep_rebind", cooldown_ms=1200)
        e.record_outcome("t", "s", recovery, True)
        p = e.decide(obs(attempt_index=5, failure_kind="no_effect"))
        self.assertEqual(p.level, 1)
        self.assertEqual(e._step_streak("t", "s"), 0)

    def test_audit_records_successes_and_failures(self):
        e = RecoveryEngine()
        o = obs()
        p = e.decide(o)
        e.record_outcome("t", "s", p, False, o)
        e.record_outcome("t", "s", p, True)
        self.assertEqual(len(e.audit), 2)
        self.assertTrue(any(a["success"] for a in e.audit))
        self.assertTrue(any(not a["success"] for a in e.audit))

    def test_every_plan_json_serializable(self):
        e = RecoveryEngine()
        for i in range(1, 15):
            o = obs(attempt_index=i, failure_kind="element_stale", elapsed_total_ms=100 * i)
            p = e.decide(o)
            json.dumps(p.to_dict(), ensure_ascii=False, allow_nan=False)
            e.record_outcome(o.task_id, o.step_id, p, False, o)

    def test_decision_is_submillisecond(self):
        e = RecoveryEngine()
        o = obs(failure_kind="occluded_by_dialog")
        e.decide(o)
        t0 = time.perf_counter_ns()
        for _ in range(200):
            e.decide(o)
        per_call_ms = (time.perf_counter_ns() - t0) / 200 / 1_000_000.0
        self.assertLess(per_call_ms, 1.0, f"decision too slow: {per_call_ms:.3f}ms")


if __name__ == "__main__":
    unittest.main()
