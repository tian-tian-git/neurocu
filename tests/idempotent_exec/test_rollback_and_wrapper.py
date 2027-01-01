# -*- coding: utf-8 -*-
"""补偿回滚策略与幂等执行器包装器测试。"""
from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path


from neurocu.idempotent_exec import (
    IdempotentExecutorWrapper,
    IdempotentTransactionRunner,
    StepSpec,
    TxContext,
)

from .fake_world import FakeStatefulWorld


def field_probe(field: str, expected: str) -> dict:
    return {"kind": "field_equals", "field": field, "expected": expected}


class TestCompensation(unittest.TestCase):
    def _failing_steps(self) -> list[StepSpec]:
        return [
            StepSpec("s1", {"op": "type_text", "field": "body", "value": "draft"},
                     field_probe("body", "draft"), reversible=True,
                     compensate={"op": "clear_field", "field": "body"}),
            StepSpec("s2", {"op": "type_text", "field": "title", "value": "周报"},
                     field_probe("title", "周报"), reversible=True,
                     compensate={"op": "clear_field", "field": "title"}),
            StepSpec("s3", {"op": "submit", "visible_text": "已提交"},
                     {"kind": "text_present", "text": "已提交"}, max_attempts=2),
        ]

    def test_reversible_steps_compensated_in_reverse_order(self):
        world = FakeStatefulWorld(fields={"body": "", "title": ""})
        world.block_ops.add("submit")
        ctx = TxContext()
        res = IdempotentTransactionRunner(world).run(self._failing_steps(), ctx)
        self.assertEqual(res["status"], "failed_stopped")
        self.assertEqual(res["failed_step"], "s3")
        self.assertEqual(res["compensated_steps"], ["s2", "s1"])
        self.assertEqual(world.fields, {"body": "", "title": ""})
        self.assertFalse(res["partial_manual_review"])
        self.assertEqual(ctx.completed_steps, set())
        comp_calls = [c for c in world.calls if c["op"] == "clear_field"]
        self.assertEqual([c["field"] for c in comp_calls], ["title", "body"])

    def test_irreversible_completed_step_blocks_rollback_and_flags_manual(self):
        world = FakeStatefulWorld(fields={"body": "", "title": ""})
        world.block_ops.add("submit")
        steps = self._failing_steps()
        steps[1].reversible = False  # 标题已不可逆提交
        ctx = TxContext()
        res = IdempotentTransactionRunner(world).run(steps, ctx)
        self.assertEqual(res["compensated_steps"], ["s1"])
        self.assertTrue(res["partial_manual_review"])
        self.assertTrue(res["partial_completed_manual_review_required"])
        self.assertIn("s2", ctx.completed_steps)
        self.assertNotIn("s2", res["compensated_steps"])
        self.assertTrue(any(e["event"] == "MANUAL_REVIEW_REQUIRED" for e in res["events"]))
        self.assertEqual(world.fields["title"], "周报")
        self.assertEqual(world.fields["body"], "")

    def test_rollback_disabled_leaves_state_and_flags_manual(self):
        world = FakeStatefulWorld(fields={"body": "", "title": ""})
        world.block_ops.add("submit")
        steps = self._failing_steps()
        steps[1].reversible = False
        ctx = TxContext()
        res = IdempotentTransactionRunner(world, rollback_on_failure=False).run(steps, ctx)
        self.assertEqual(res["compensated_steps"], [])
        self.assertEqual(world.fields["body"], "draft")
        self.assertEqual(world.fields["title"], "周报")
        self.assertEqual(ctx.completed_steps, {"s1", "s2"})
        self.assertTrue(res["partial_manual_review"])

    def test_reversible_step_without_compensate_flags_manual(self):
        world = FakeStatefulWorld(fields={"body": ""})
        world.block_ops.add("submit")
        steps = [
            StepSpec("s1", {"op": "type_text", "field": "body", "value": "x"},
                     field_probe("body", "x"), reversible=True, compensate=None),
            StepSpec("s2", {"op": "submit"}, {"kind": "text_present", "text": "已提交"}),
        ]
        res = IdempotentTransactionRunner(world).run(steps, TxContext())
        self.assertEqual(res["status"], "failed_stopped")
        self.assertTrue(res["partial_manual_review"])

    def test_no_manual_review_when_only_failed_step(self):
        world = FakeStatefulWorld()
        world.block_ops.add("submit")
        res = IdempotentTransactionRunner(world).run(
            [StepSpec("s1", {"op": "submit"}, {"kind": "text_present", "text": "已提交"})],
            TxContext()
        )
        self.assertEqual(res["status"], "failed_stopped")
        self.assertFalse(res["partial_manual_review"])
        self.assertEqual(res["compensated_steps"], [])


class TestIdempotentExecutorWrapper(unittest.TestCase):
    def test_same_key_deduped_within_window(self):
        world = FakeStatefulWorld()
        wrap = IdempotentExecutorWrapper(world, dedupe_window_ms=10_000)
        action = {"op": "click", "field": "save"}
        r1 = wrap.execute(action, task_id="t", step_id="s")
        r2 = wrap.execute({"field": "save", "op": "click"}, task_id="t", step_id="s")
        self.assertEqual(world.op_counts()["click"], 1)
        self.assertEqual(wrap.dedupe_hits, 1)
        self.assertEqual(r1, r2)

    def test_different_key_not_deduped(self):
        world = FakeStatefulWorld()
        wrap = IdempotentExecutorWrapper(world)
        wrap.execute({"op": "type_text", "value": "a"}, task_id="t", step_id="s")
        wrap.execute({"op": "type_text", "value": "b"}, task_id="t", step_id="s")
        self.assertEqual(world.op_counts()["type_text"], 2)
        self.assertEqual(wrap.dedupe_hits, 0)

    def test_window_expiry_allows_new_call(self):
        world = FakeStatefulWorld()
        wrap = IdempotentExecutorWrapper(world, dedupe_window_ms=1.0)
        wrap.execute({"op": "click"}, task_id="t", step_id="s")
        time.sleep(0.005)
        wrap.execute({"op": "click"}, task_id="t", step_id="s")
        self.assertEqual(world.op_counts()["click"], 2)

    def test_explicit_key_and_key_for(self):
        world = FakeStatefulWorld()
        wrap = IdempotentExecutorWrapper(world)
        mk = wrap.key_for("t", "s", {"op": "click"})
        self.assertEqual(len(mk.key), 16)
        wrap.execute({"op": "click"}, idempotency_key=mk.key)
        wrap.execute({"op": "click"}, idempotency_key=mk.key)
        self.assertEqual(world.op_counts()["click"], 1)

    def test_observe_delegates_and_cache_copy_isolated(self):
        world = FakeStatefulWorld(fields={"body": "x"})
        wrap = IdempotentExecutorWrapper(world)
        self.assertEqual(wrap.observe()["fields"], {"body": "x"})
        r = wrap.execute({"op": "click"}, idempotency_key="k1")
        r["outputs"]["mutated"] = True
        r2 = wrap.execute({"op": "click"}, idempotency_key="k1")
        self.assertNotIn("mutated", r2["outputs"])


if __name__ == "__main__":
    unittest.main()
