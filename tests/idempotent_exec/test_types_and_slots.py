# -*- coding: utf-8 -*-
"""StepSpec / TxContext / 槽位替换 / 幂等键测试。"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path


from neurocu.idempotent_exec import (
    CheckpointError,
    MemoKey,
    SlotResolutionError,
    StepSpec,
    TxContext,
    make_idempotency_key,
    resolve_slots,
)


class TestStepSpec(unittest.TestCase):
    def test_defaults(self):
        s = StepSpec("s1", {"op": "click"})
        self.assertEqual(s.max_attempts, 3)
        self.assertTrue(s.reversible)
        self.assertIsNone(s.precondition_probe)
        self.assertIsNone(s.compensate)

    def test_invalid_specs_raise(self):
        for kw in ({"step_id": ""}, {"action": {}}, {"action": {"no_op": 1}},
                   {"max_attempts": 0}, {"compensate": {"no_op": 1}}):
            base = dict(step_id="s", action={"op": "click"})
            base.update(kw)
            with self.assertRaises(ValueError):
                StepSpec(**base)

    def test_roundtrip(self):
        s = StepSpec("s2", {"op": "type_text", "value": "${title}"},
                     {"kind": "field_equals", "field": "title", "expected": "${title}"},
                     on_done_value_key="title", max_attempts=5,
                     compensate={"op": "clear_field", "field": "title"}, reversible=True)
        self.assertEqual(StepSpec.from_dict(s.to_dict()), s)
        json.dumps(s.to_dict(), ensure_ascii=False)


class TestSlots(unittest.TestCase):
    def test_whole_string_replaces_with_typed_value(self):
        self.assertEqual(resolve_slots("${n}", {"n": 42}), 42)
        self.assertIs(resolve_slots("${flag}", {"flag": True}), True)
        self.assertEqual(resolve_slots("${items}", {"items": [1, 2]}), [1, 2])

    def test_embedded_string_substitution(self):
        self.assertEqual(resolve_slots("周报-${id}", {"id": 7}), "周报-7")

    def test_missing_slot_rejected(self):
        with self.assertRaises(SlotResolutionError):
            resolve_slots({"op": "type_text", "value": "${title}"}, {})

    def test_unsafe_slot_name_rejected(self):
        for bad in ("../secret", "a.b", "x[0]", "os/system"):
            with self.assertRaises(SlotResolutionError):
                resolve_slots("${" + bad + "}", {bad: "x"})

    def test_non_scalar_embedded_rejected(self):
        with self.assertRaises(SlotResolutionError):
            resolve_slots("prefix-${obj}", {"obj": {"a": 1}})

    def test_recursive_nested_structures(self):
        data = {"a": [{"k": "${name}"}, 2], "${key}": "${ver}"}
        out = resolve_slots(data, {"name": "周报", "key": "tag", "ver": 3})
        self.assertEqual(out, {"a": [{"k": "周报"}, 2], "tag": 3})

    def test_unsupported_slot_type_rejected(self):
        with self.assertRaises(SlotResolutionError):
            resolve_slots("${obj}", {"obj": object()})


class TestMemoKeyAndCheckpoint(unittest.TestCase):
    def test_key_order_insensitive(self):
        a = {"op": "type_text", "field": "body", "value": "hello"}
        b = {"value": "hello", "op": "type_text", "field": "body"}
        self.assertEqual(make_idempotency_key("t", "s", a), make_idempotency_key("t", "s", b))

    def test_key_content_sensitive(self):
        a = {"op": "type_text", "field": "body", "value": "hello"}
        b = {"op": "type_text", "field": "body", "value": "hellohello"}
        self.assertNotEqual(make_idempotency_key("t", "s", a), make_idempotency_key("t", "s", b))
        self.assertNotEqual(make_idempotency_key("t", "s", a), make_idempotency_key("t", "s2", a))

    def test_memo_key_from_action(self):
        mk = MemoKey.from_action("t", "s", {"op": "click"})
        self.assertEqual(mk.task_id, "t")
        self.assertEqual(mk.step_id, "s")
        self.assertEqual(len(mk.key), 16)

    def test_checkpoint_roundtrip(self):
        ctx = TxContext(slots={"title": "周报"}, completed_steps={"s1", "s2"},
                        step_outputs={"doc_id": 99})
        ctx.add_event({"event": "EXECUTED_VERIFIED", "step_id": "s1"})
        snap = ctx.to_checkpoint()
        self.assertEqual(json.loads(json.dumps(snap, ensure_ascii=False))["completed_steps"],
                         ["s1", "s2"])
        restored = TxContext.from_checkpoint(snap)
        self.assertEqual(restored.slots, ctx.slots)
        self.assertEqual(restored.completed_steps, ctx.completed_steps)
        self.assertEqual(restored.step_outputs, ctx.step_outputs)
        self.assertEqual(restored.events, ctx.events)

    def test_checkpoint_invalid_raises(self):
        with self.assertRaises(CheckpointError):
            TxContext.from_checkpoint({"version": 99})
        with self.assertRaises(CheckpointError):
            TxContext.from_checkpoint({"version": 1, "completed_steps": "not-a-list"})


if __name__ == "__main__":
    unittest.main()
