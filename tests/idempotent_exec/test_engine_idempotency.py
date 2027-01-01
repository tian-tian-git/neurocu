# -*- coding: utf-8 -*-
"""事务执行器核心幂等、重试拦截、checkpoint 与 dry_run 测试。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path


from neurocu.idempotent_exec import IdempotentTransactionRunner, StepSpec, TxContext

from .fake_world import FakeStatefulWorld


def field_probe(field: str, expected: str) -> dict:
    return {"kind": "field_equals", "field": field, "expected": expected}


class TestIdempotencyEngine(unittest.TestCase):
    def test_normal_execute_and_verify(self):
        world = FakeStatefulWorld(fields={"body": ""})
        runner = IdempotentTransactionRunner(world)
        steps = [StepSpec("s1", {"op": "type_text", "field": "body", "value": "hello"},
                          field_probe("body", "hello"))]
        res = runner.run(steps, TxContext())
        self.assertEqual(res["status"], "completed")
        self.assertEqual(res["executed_count"], 1)
        self.assertEqual(world.fields["body"], "hello")
        self.assertEqual(world.op_counts()["type_text"], 1)

    def test_classic_lost_receipt_no_double_text(self):
        world = FakeStatefulWorld(fields={"title": "周报", "body": ""})

        def lose_receipt(w, action, resp):
            if action.get("op") == "type_text":
                return {"ok": False, "error": "timeout", "outputs": {}}  # 动作已生效但回执丢失
            return resp

        world.response_hook = lose_receipt
        runner = IdempotentTransactionRunner(world)
        steps = [StepSpec("s1", {"op": "type_text", "field": "body", "value": "hello"},
                          field_probe("body", "hello"))]
        res = runner.run(steps, TxContext())
        self.assertEqual(res["status"], "completed")
        self.assertEqual(world.fields["body"], "hello")  # 绝不变为 hellohello
        self.assertEqual(world.op_counts()["type_text"], 1)
        self.assertEqual(res["receipt_lost_recovered"], 1)
        self.assertTrue(any(e["event"] == "EXECUTED_RECEIPT_LOST_RECOVERED" for e in res["events"]))

    def test_slow_refresh_retry_probe_prevents_duplicate(self):
        world = FakeStatefulWorld(fields={"body": ""})
        # 第 2 次 observe（execute 后的后置核验）返回未刷新的旧状态
        world.stale_at_calls[2] = {"fields": {"body": ""}, "visible_texts": [],
                                   "active_window_title": ""}
        runner = IdempotentTransactionRunner(world)
        steps = [StepSpec("s1", {"op": "type_text", "field": "body", "value": "hello"},
                          field_probe("body", "hello"), max_attempts=3)]
        res = runner.run(steps, TxContext())
        self.assertEqual(res["status"], "completed")
        self.assertEqual(world.fields["body"], "hello")
        self.assertEqual(world.op_counts()["type_text"], 1)
        self.assertEqual(res["delayed_refresh_recovered"], 1)
        self.assertTrue(any(e["event"] == "DELAYED_REFRESH_RECOVERED" for e in res["events"]))

    def test_precondition_already_satisfied_skips_execute(self):
        world = FakeStatefulWorld(fields={"body": "hello"})
        runner = IdempotentTransactionRunner(world)
        steps = [StepSpec("s1", {"op": "type_text", "field": "body", "value": "hello"},
                          field_probe("body", "hello"))]
        res = runner.run(steps, TxContext())
        self.assertEqual(res["skipped_already_done_count"], 1)
        self.assertEqual(res["executed_count"], 0)
        self.assertEqual(world.calls, [])
        self.assertIn("s1", res["events"][-1]["step_id"])

    def test_window_and_text_probes(self):
        world = FakeStatefulWorld(active_window_title="周报 - 编辑器",
                                  visible_texts=["保存成功"])
        runner = IdempotentTransactionRunner(world)
        steps = [
            StepSpec("s1", {"op": "click", "window_title": "新窗口"},
                     {"kind": "window_exists", "title_contains": "周报"}),
            StepSpec("s2", {"op": "submit"}, {"kind": "text_present", "text": "保存成功"}),
        ]
        res = runner.run(steps, TxContext())
        self.assertEqual(res["skipped_already_done_count"], 2)
        self.assertEqual(world.submit_count, 0)
        self.assertEqual(world.calls, [])

    def test_max_attempts_respected_when_effect_never_reached(self):
        world = FakeStatefulWorld(fields={"body": ""})
        world.block_ops.add("set_field")
        runner = IdempotentTransactionRunner(world)
        steps = [StepSpec("s1", {"op": "set_field", "field": "body", "value": "x"},
                          field_probe("body", "x"), max_attempts=4)]
        res = runner.run(steps, TxContext())
        self.assertEqual(res["status"], "failed_stopped")
        self.assertEqual(res["failed_step"], "s1")
        self.assertEqual(world.op_counts()["set_field"], 4)
        self.assertEqual(res["events"][-1]["event"], "FAILED_STOPPED")

    def test_failure_blocks_subsequent_submit(self):
        world = FakeStatefulWorld(fields={"body": ""})
        world.block_ops.add("set_field")
        runner = IdempotentTransactionRunner(world)
        steps = [
            StepSpec("s1", {"op": "set_field", "field": "body", "value": "x"},
                     field_probe("body", "x"), max_attempts=2),
            StepSpec("s2", {"op": "submit", "visible_text": "订单已提交"},
                     {"kind": "text_present", "text": "订单已提交"}),
        ]
        res = runner.run(steps, TxContext())
        self.assertEqual(res["status"], "failed_stopped")
        self.assertEqual(res["failed_step"], "s1")
        self.assertEqual(world.submit_count, 0)
        self.assertNotIn("submit", world.op_counts())

    def test_checkpoint_resume_no_duplicate_execution(self):
        world = FakeStatefulWorld(fields={"title": "", "body": ""})
        saved = []
        runner = IdempotentTransactionRunner(
            world, on_step_done=lambda sid, ctx: saved.append(ctx.to_checkpoint())
        )
        steps = [
            StepSpec("s1", {"op": "type_text", "field": "title", "value": "周报"},
                     field_probe("title", "周报")),
            StepSpec("s2", {"op": "type_text", "field": "body", "value": "正文"},
                     field_probe("body", "正文")),
            StepSpec("s3", {"op": "submit", "visible_text": "已保存"},
                     {"kind": "text_present", "text": "已保存"}),
        ]
        first = runner.run(steps[:2], TxContext(slots={"title": "周报"}))
        self.assertEqual(first["status"], "completed")
        self.assertEqual(len(saved), 2)
        ctx2 = TxContext.from_checkpoint(saved[-1])
        world2 = FakeStatefulWorld(fields={"title": "周报", "body": "正文"})
        res2 = IdempotentTransactionRunner(world2).run(steps, ctx2)
        self.assertEqual(res2["status"], "completed")
        self.assertEqual(res2["skipped_checkpoint_count"], 2)
        self.assertEqual(res2["executed_count"], 1)
        self.assertEqual(world2.op_counts(), {"submit": 1})

    def test_dry_run_never_executes(self):
        world = FakeStatefulWorld(fields={"body": ""})
        runner = IdempotentTransactionRunner(world)
        steps = [StepSpec("s1", {"op": "type_text", "field": "body", "value": "hello"},
                          field_probe("body", "hello"))]
        res = runner.run(steps, TxContext(), dry_run=True)
        self.assertEqual(res["status"], "dry_run_ok")
        self.assertEqual(res["executed_count"], 0)
        self.assertEqual(world.calls, [])
        self.assertTrue(any(e["event"] == "DRY_RUN_SKIP_EXECUTE" for e in res["events"]))

    def test_on_done_value_key_feeds_next_slot(self):
        world = FakeStatefulWorld(fields={"title": "", "body": ""})
        runner = IdempotentTransactionRunner(world)
        ctx = TxContext(slots={"title": "周报"})
        steps = [
            StepSpec("s1", {"op": "set_field", "field": "title", "value": "${title}"},
                     field_probe("title", "周报"), on_done_value_key="saved_title"),
            StepSpec("s2", {"op": "type_text", "field": "body", "value": "${saved_title}"},
                     field_probe("body", "周报")),
        ]
        res = runner.run(steps, ctx)
        self.assertEqual(res["status"], "completed")
        self.assertEqual(ctx.step_outputs["saved_title"], "周报")
        self.assertEqual(world.fields["body"], "周报")

    def test_duplicate_step_id_rejected(self):
        with self.assertRaises(ValueError):
            IdempotentTransactionRunner(FakeStatefulWorld()).run(
                [StepSpec("dup", {"op": "wait"}), StepSpec("dup", {"op": "wait"})], TxContext()
            )

    def test_executor_exception_is_retried(self):
        world = FakeStatefulWorld(fields={"body": ""})
        calls = [0]

        def raise_once(w, action, resp):
            calls[0] += 1
            if calls[0] == 1:
                w.fields["body"] = ""  # 本次驱动崩溃前未真正落盘
                raise RuntimeError("transient driver crash")
            return resp

        world.response_hook = raise_once
        res = IdempotentTransactionRunner(world).run(
            [StepSpec("s1", {"op": "type_text", "field": "body", "value": "hi"},
                      field_probe("body", "hi"), max_attempts=3)], TxContext()
        )
        self.assertEqual(res["status"], "completed")
        self.assertEqual(world.op_counts()["type_text"], 2)

    def test_probe_observe_error_does_not_crash(self):
        world = FakeStatefulWorld(fields={"body": ""})
        n = [0]
        orig_observe = world.observe

        def flaky_observe():
            n[0] += 1
            if n[0] == 1:
                raise OSError("uia temporarily unavailable")
            return orig_observe()

        world.observe = flaky_observe
        res = IdempotentTransactionRunner(world).run(
            [StepSpec("s1", {"op": "type_text", "field": "body", "value": "hi"},
                      field_probe("body", "hi"))], TxContext()
        )
        self.assertEqual(res["status"], "completed")
        self.assertEqual(world.op_counts()["type_text"], 1)
        self.assertTrue(any(e["event"] == "PROBE_OBSERVE_ERROR" for e in res["events"]))


if __name__ == "__main__":
    unittest.main()
