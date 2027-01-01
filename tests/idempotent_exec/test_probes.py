# -*- coding: utf-8 -*-
"""幂等探针判定测试。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path


from neurocu.idempotent_exec import IdempotentTransactionRunner, ProbeError

STATE = {
    "active_window_title": "周报 - 编辑器",
    "focused_field_value": "hello",
    "visible_texts": ["保存成功", "订单 42 已提交"],
    "fields": {"title": "周报", "body": "hello"},
    "windows": ["开始菜单", "周报 - 编辑器"],
}


class TestProbes(unittest.TestCase):
    def test_field_equals(self):
        self.assertTrue(IdempotentTransactionRunner.evaluate_probe(
            {"kind": "field_equals", "field": "body", "expected": "hello"}, STATE))
        self.assertFalse(IdempotentTransactionRunner.evaluate_probe(
            {"kind": "field_equals", "field": "body", "expected": "world"}, STATE))

    def test_field_contains(self):
        self.assertTrue(IdempotentTransactionRunner.evaluate_probe(
            {"kind": "field_contains", "field": "body", "expected": "ell"}, STATE))
        self.assertFalse(IdempotentTransactionRunner.evaluate_probe(
            {"kind": "field_contains", "field": "body", "expected": "xyz"}, STATE))

    def test_window_exists_active_and_list(self):
        self.assertTrue(IdempotentTransactionRunner.evaluate_probe(
            {"kind": "window_exists", "title_contains": "周报"}, STATE))
        self.assertTrue(IdempotentTransactionRunner.evaluate_probe(
            {"kind": "window_exists", "title_contains": "开始"}, STATE))
        self.assertFalse(IdempotentTransactionRunner.evaluate_probe(
            {"kind": "window_exists", "title_contains": "不存在的窗口"}, STATE))

    def test_text_present(self):
        self.assertTrue(IdempotentTransactionRunner.evaluate_probe(
            {"kind": "text_present", "text": "保存成功"}, STATE))
        self.assertFalse(IdempotentTransactionRunner.evaluate_probe(
            {"kind": "text_present", "text": "支付失败"}, STATE))

    def test_and_probe(self):
        p = {"kind": "and", "probes": [
            {"kind": "field_equals", "field": "title", "expected": "周报"},
            {"kind": "text_present", "text": "保存成功"},
        ]}
        self.assertTrue(IdempotentTransactionRunner.evaluate_probe(p, STATE))
        p["probes"][1]["text"] = "缺失"
        self.assertFalse(IdempotentTransactionRunner.evaluate_probe(p, STATE))

    def test_none_probe_is_false(self):
        self.assertFalse(IdempotentTransactionRunner.evaluate_probe(None, STATE))

    def test_unknown_kind_raises(self):
        with self.assertRaises(ProbeError):
            IdempotentTransactionRunner.evaluate_probe({"kind": "magic"}, STATE)


if __name__ == "__main__":
    unittest.main()
