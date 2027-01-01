# -*- coding: utf-8 -*-
"""负面自评补充测试：默认后置核验、慢刷新交互、补偿异常安全、包装器集成与序列化边界。"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path


from neurocu.idempotent_exec import (
    CheckpointError,
    ExecutorProtocol,
    IdempotentExecutorWrapper,
    IdempotentTransactionRunner,
    ProbeError,
    SlotResolutionError,
    StepSpec,
    TxContext,
    resolve_slots,
)

from .fake_world import FakeStatefulWorld


def field_probe(field: str, expected: object) -> dict:
    return {"kind": "field_equals", "field": field, "expected": expected}


class TestStrictValidationAndSlots(unittest.TestCase):
    def test_stepspec_strict_types_rejected(self):
        bad_kwargs = [
            {"step_id": 123}, {"step_id": "   "}, {"step_id": None},
            {"max_attempts": True}, {"max_attempts": 1.5}, {"max_attempts": "3"},
            {"reversible": 1}, {"reversible": "yes"},
            {"on_done_value_key": ""}, {"on_done_value_key": 7},
            {"precondition_probe": {}}, {"postcondition": {"no_kind": 1}},
            {"action": {"op": 123}},
        ]
        for kw in bad_kwargs:
            base = {"step_id": "s1", "action": {"op": "click"}}
            base.update(kw)
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                StepSpec(**base)  # type: ignore[arg-type]

    def test_postcondition_roundtrip_and_immutability(self):
        s = StepSpec("s1", {"op": "set_field", "field": "a", "value": "1"},
                     field_probe("a", "0"), postcondition=field_probe("a", "1"))
        d = s.to_dict()
        d["postcondition"]["expected"] = "tampered"
        self.assertEqual(s.postcondition["expected"], "1")  # type: ignore[index]
        self.assertEqual(StepSpec.from_dict(s.to_dict()), s)

    def test_none_and_nonfinite_float_embedded_or_whole_rejected(self):
        with self.assertRaises(SlotResolutionError):
            resolve_slots("id=${x}", {"x": None})
        for bad_num in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(SlotResolutionError):
                resolve_slots("${x}", {"x": bad_num})

    def test_slot_value_cannot_inject_unresolved_placeholder(self):
        with self.assertRaises(SlotResolutionError):
            resolve_slots("${outer}", {"outer": "${inner}", "inner": "x"})
        with self.assertRaises(SlotResolutionError):
            resolve_slots({"${k}": 1, "fixed": 2}, {"k": "fixed"})

    def test_run_missing_slot_fails_before_any_execute(self):
        world = FakeStatefulWorld(fields={"body": ""})
        step = StepSpec("s1", {"op": "type_text", "field": "body", "value": "${missing}"},
                        field_probe("body", "${missing}"))
        with self.assertRaises(SlotResolutionError):
            IdempotentTransactionRunner(world).run([step], TxContext(slots={}))
        self.assertEqual(world.calls, [])


class TestCheckpointAndResultSafety(unittest.TestCase):
    def test_non_json_serializable_checkpoint_rejected(self):
        ctx = TxContext(slots={"s": {1, 2}})
        with self.assertRaises(CheckpointError):
            ctx.to_checkpoint()
        ctx2 = TxContext(step_outputs={"o": object()})
        with self.assertRaises(CheckpointError):
            ctx2.to_checkpoint()
        ctx3 = TxContext(slots={"f": float("nan")})
        with self.assertRaises(CheckpointError):
            ctx3.to_checkpoint()

    def test_from_checkpoint_rejects_bad_member_types(self):
        for bad in (
            [], None, "x",
            {"version": 1, "events": ["not-dict"]},
            {"version": 1, "slots": {1: "x"}},
            {"version": 1, "completed_steps": [1]},
        ):
            with self.subTest(bad=bad), self.assertRaises(CheckpointError):
                TxContext.from_checkpoint(bad)  # type: ignore[arg-type]

    def test_result_and_checkpoint_are_json_serializable_and_deep_copied(self):
        world = FakeStatefulWorld(fields={"body": ""})
        ctx = TxContext()
        res = IdempotentTransactionRunner(world).run(
            [StepSpec("s1", {"op": "type_text", "field": "body", "value": "hi"},
                      field_probe("body", "hi"))], ctx
        )
        json.dumps(res, ensure_ascii=False, allow_nan=False)
        json.loads(json.dumps(ctx.to_checkpoint(), ensure_ascii=False))
        res["events"][0]["action"]["value"] = "MUTATED"
        self.assertEqual(ctx.events[0]["action"]["value"], "hi")

    def test_executor_protocol_runtime_checkable(self):
        self.assertTrue(isinstance(FakeStatefulWorld(), ExecutorProtocol))
        self.assertFalse(isinstance(object(), ExecutorProtocol))


class TestPostconditionSemantics(unittest.TestCase):
    def test_probe_field_equals_missing_field_and_empty_contains(self):
        self.assertFalse(IdempotentTransactionRunner.evaluate_probe(
            field_probe("missing", None), {"fields": {}}))
        self.assertFalse(IdempotentTransactionRunner.evaluate_probe(
            {"kind": "field_contains", "field": "body", "expected": ""},
            {"fields": {"body": "abc"}}))

    def test_explicit_postcondition_takes_precedence(self):
        world = FakeStatefulWorld(fields={"a": "0", "b": ""})
        step = StepSpec(
            "s1", {"op": "set_field", "field": "b", "value": "done"},
            field_probe("a", "started"),  # 前置不满足，且不应拿它当后置条件
            postcondition=field_probe("b", "done"), max_attempts=2,
        )
        res = IdempotentTransactionRunner(world).run([step], TxContext())
        self.assertEqual(res["status"], "completed")
        self.assertEqual(res["executed_count"], 1)

    def test_default_postcondition_does_not_trust_ok_true_when_effect_missing(self):
        world = FakeStatefulWorld(fields={"body": ""})
        world.block_ops.add("set_field")  # 不修改世界

        def lie_ok(w, action, resp):
            return {"ok": True, "error": None, "outputs": {}}  # 谎称成功但状态没变

        world.response_hook = lie_ok
        step = StepSpec("s1", {"op": "set_field", "field": "body", "value": "x"},
                        precondition_probe=None, max_attempts=3)
        res = IdempotentTransactionRunner(world).run([step], TxContext())
        self.assertEqual(res["status"], "failed_stopped")
        self.assertEqual(res["failed_step"], "s1")
        self.assertEqual(world.op_counts()["set_field"], 3)

    def test_default_postcondition_type_text_append_to_existing_text(self):
        world = FakeStatefulWorld(fields={"body": "前缀:"})
        step = StepSpec("s1", {"op": "type_text", "field": "body", "value": "正文"},
                        precondition_probe=None)
        res = IdempotentTransactionRunner(world).run([step], TxContext())
        self.assertEqual(res["status"], "completed")
        self.assertEqual(res["executed_count"], 1)
        self.assertEqual(world.fields["body"], "前缀:正文")
        self.assertEqual(world.op_counts()["type_text"], 1)

    def test_default_postcondition_multi_field_partial_application_not_misjudged(self):
        world = FakeStatefulWorld(fields={"title": "", "body": ""})

        def partial_fill(w, action, resp):
            if action.get("op") == "fill_form":
                w.fields["title"] = action["fields"]["title"]  # 只生效了 title，body 没落上
                return {"ok": True, "error": None, "outputs": {}}
            return resp

        world.response_hook = partial_fill
        step = StepSpec(
            "s1", {"op": "fill_form", "fields": {"title": "A", "body": "B"}},
            precondition_probe=None, max_attempts=2,
        )
        res = IdempotentTransactionRunner(world).run([step], TxContext())
        self.assertEqual(res["status"], "failed_stopped")  # 不能只核验一个字段就放过
        self.assertEqual(world.op_counts()["fill_form"], 2)

    def test_default_postcondition_multi_field_full_application_succeeds(self):
        world = FakeStatefulWorld(fields={"title": "", "body": ""})

        def full_fill(w, action, resp):
            if action.get("op") == "fill_form":
                w.fields.update(action["fields"])
                return {"ok": True, "error": None, "outputs": {}}
            return resp

        world.response_hook = full_fill
        step = StepSpec("s1", {"op": "fill_form", "fields": {"title": "A", "body": "B"}})
        res = IdempotentTransactionRunner(world).run([step], TxContext())
        self.assertEqual(res["status"], "completed")
        self.assertEqual(world.fields, {"title": "A", "body": "B"})

    def test_unknown_probe_kind_raises_immediately_not_swallowed_by_retry(self):
        world = FakeStatefulWorld(fields={"body": ""})
        step = StepSpec("s1", {"op": "type_text", "field": "body", "value": "x"},
                        {"kind": "not_a_real_probe"}, max_attempts=3)
        with self.assertRaises(ProbeError):
            IdempotentTransactionRunner(world).run([step], TxContext())
        self.assertEqual(world.calls, [])  # 配置错误绝不先打 3 次字再失败


class TestSlowRefreshAndRetry(unittest.TestCase):
    def test_slow_refresh_multi_beat_lag_no_duplicate_input(self):
        world = FakeStatefulWorld(fields={"body": ""})
        stale = {"fields": {"body": ""}, "visible_texts": [], "active_window_title": ""}
        # 后置核验(第2次 observe)与第一次重试探针(第3次 observe)都滞后，第4次才刷新
        world.stale_at_calls = {2: stale, 3: stale}
        step = StepSpec("s1", {"op": "type_text", "field": "body", "value": "hello"},
                        field_probe("body", "hello"), max_attempts=3)
        res = IdempotentTransactionRunner(world, retry_settle_s=0.001).run([step], TxContext())
        self.assertEqual(res["status"], "completed")
        self.assertEqual(world.fields["body"], "hello")
        self.assertEqual(world.op_counts()["type_text"], 1)
        self.assertEqual(res["delayed_refresh_recovered"], 1)

    def test_field_contains_probe_handles_non_empty_initial_field(self):
        world = FakeStatefulWorld(fields={"body": "已有: "})
        step = StepSpec("s1", {"op": "type_text", "field": "body", "value": "hello"},
                        {"kind": "field_contains", "field": "body", "expected": "hello"})
        res = IdempotentTransactionRunner(world).run([step], TxContext())
        self.assertEqual(res["status"], "completed")
        self.assertEqual(world.fields["body"], "已有: hello")
        self.assertEqual(world.op_counts()["type_text"], 1)


class TestCompensationSafety(unittest.TestCase):
    def test_probe_skipped_step_is_not_compensated_on_later_failure(self):
        world = FakeStatefulWorld(fields={"title": "外部已有标题", "body": ""})
        world.block_ops.add("set_field")
        steps = [
            StepSpec("s1_preexisting", {"op": "type_text", "field": "title", "value": "外部已有标题"},
                     field_probe("title", "外部已有标题"), reversible=True,
                     compensate={"op": "clear_field", "field": "title"}),
            StepSpec("s2_fail", {"op": "set_field", "field": "body", "value": "x"},
                     field_probe("body", "x"), max_attempts=1),
        ]
        ctx = TxContext()
        res = IdempotentTransactionRunner(world).run(steps, ctx)
        self.assertEqual(res["status"], "failed_stopped")
        self.assertEqual(res["skipped_already_done_count"], 1)
        self.assertEqual(res["compensated_steps"], [])
        self.assertEqual(world.fields["title"], "外部已有标题")  # 未被误清空
        self.assertIn("s1_preexisting", ctx.completed_steps)
        self.assertFalse(res["partial_manual_review"])

    def test_compensation_failure_flags_manual_and_preserves_completed_step(self):
        world = FakeStatefulWorld(fields={"body": "", "tag": ""})
        world.block_ops.update({"clear_field", "set_field"})
        steps = [
            StepSpec("s1", {"op": "type_text", "field": "body", "value": "draft"},
                     field_probe("body", "draft"), reversible=True,
                     compensate={"op": "clear_field", "field": "body"}),
            StepSpec("s2", {"op": "set_field", "field": "tag", "value": "t"},
                     field_probe("tag", "t"), max_attempts=1),
        ]
        ctx = TxContext()
        res = IdempotentTransactionRunner(world).run(steps, ctx)
        self.assertEqual(res["compensated_steps"], [])  # 补偿 ok=False 绝不能记成已补偿
        self.assertEqual(world.fields["body"], "draft")
        self.assertIn("s1", ctx.completed_steps)
        self.assertIn("s1", res["completed_steps"])
        self.assertTrue(res["partial_manual_review"])
        self.assertTrue(res["partial_completed_manual_review_required"])
        names = [e["event"] for e in res["events"]]
        self.assertIn("COMPENSATE_FAILED", names)
        self.assertNotIn("COMPENSATED", names)

    def test_compensation_exception_also_flags_manual_review(self):
        world = FakeStatefulWorld(fields={"body": ""})
        world.block_ops.add("set_field")

        def explode_on_clear(w, action, resp):
            if action.get("op") == "clear_field":
                raise RuntimeError("compensation driver crash")
            return resp

        world.response_hook = explode_on_clear
        steps = [
            StepSpec("s1", {"op": "type_text", "field": "body", "value": "d"},
                     field_probe("body", "d"), reversible=True,
                     compensate={"op": "clear_field", "field": "body"}),
            StepSpec("s2", {"op": "set_field", "field": "body", "value": "z"},
                     field_probe("body", "z"), max_attempts=1),
        ]
        res = IdempotentTransactionRunner(world).run(steps, TxContext())
        self.assertEqual(res["compensated_steps"], [])
        self.assertTrue(res["partial_manual_review"])
        self.assertIn("COMPENSATE_FAILED", [e["event"] for e in res["events"]])

    def test_reverse_compensation_event_order_and_completed_steps(self):
        world = FakeStatefulWorld(fields={"a": "", "b": "", "c": "", "d": ""})
        world.block_ops.add("set_field")
        steps = [
            StepSpec(sid, {"op": "type_text", "field": fld, "value": "1"},
                     field_probe(fld, "1"), reversible=True,
                     compensate={"op": "clear_field", "field": fld})
            for sid, fld in (("s1", "a"), ("s2", "b"), ("s3", "c"))
        ] + [
            StepSpec("s4_fail", {"op": "set_field", "field": "d", "value": "x"},
                     field_probe("d", "x"), max_attempts=1),
        ]
        ctx = TxContext()
        res = IdempotentTransactionRunner(world).run(steps, ctx)
        self.assertEqual(res["compensated_steps"], ["s3", "s2", "s1"])
        comp_events = [e["step_id"] for e in res["events"] if e["event"] == "COMPENSATED"]
        self.assertEqual(comp_events, ["s3", "s2", "s1"])
        self.assertEqual(ctx.completed_steps, set())
        self.assertEqual(res["completed_steps"], [])
        self.assertEqual(world.fields, {"a": "", "b": "", "c": "", "d": ""})
        self.assertFalse(res["partial_manual_review"])

    def test_on_step_done_called_for_probe_skipped_and_executed_steps(self):
        world = FakeStatefulWorld(fields={"title": "周报", "body": ""})
        seen: list[tuple[str, list[str]]] = []
        steps = [
            StepSpec("s1", {"op": "type_text", "field": "title", "value": "周报"},
                     field_probe("title", "周报")),
            StepSpec("s2", {"op": "set_field", "field": "body", "value": "x"},
                     field_probe("body", "x")),
        ]
        IdempotentTransactionRunner(
            world, on_step_done=lambda sid, c: seen.append((sid, sorted(c.completed_steps)))
        ).run(steps, TxContext())
        self.assertEqual(seen, [("s1", ["s1"]), ("s2", ["s1", "s2"])])


class TestWrapperIntegration(unittest.TestCase):
    def test_runner_with_wrapper_does_not_dedupe_across_different_steps(self):
        world = FakeStatefulWorld()

        def tag_clicks(w, action, resp):
            if action.get("op") == "click":
                n = sum(1 for c in w.calls if c.get("op") == "click")
                w.visible_texts.append("一次" if n == 1 else "二次")
            return resp

        world.response_hook = tag_clicks
        wrap = IdempotentExecutorWrapper(world)
        action = {"op": "click", "field": "btn"}  # 两步物理动作完全相同
        steps = [
            StepSpec("click_1", action, {"kind": "text_present", "text": "一次"}),
            StepSpec("click_2", action, {"kind": "text_present", "text": "二次"}),
        ]
        res = IdempotentTransactionRunner(wrap, task_id="tx").run(steps, TxContext())
        self.assertEqual(res["status"], "completed")
        self.assertEqual(world.op_counts()["click"], 2)  # 不同 step_id 不得互相去重
        self.assertEqual(wrap.dedupe_hits, 0)

    def test_wrapper_does_not_cache_failures_unless_requested(self):
        world = FakeStatefulWorld()
        world.block_ops.add("click")
        wrap = IdempotentExecutorWrapper(world, dedupe_window_ms=60_000)
        wrap.execute({"op": "click"}, task_id="t", step_id="s")
        wrap.execute({"op": "click"}, task_id="t", step_id="s")
        self.assertEqual(world.op_counts()["click"], 2)  # 失败不缓存，允许真实重试
        self.assertEqual(wrap.physical_calls, 2)

        wrap_cache_fail = IdempotentExecutorWrapper(world, cache_failures=True)
        wrap_cache_fail.execute({"op": "click"}, task_id="t", step_id="s")
        wrap_cache_fail.execute({"op": "click"}, task_id="t", step_id="s")
        self.assertEqual(wrap_cache_fail.physical_calls, 1)
        self.assertEqual(wrap_cache_fail.dedupe_hits, 1)


if __name__ == "__main__":
    unittest.main()
