"""TimeLedger 时间账本与 SessionRecorder 脱敏 JSONL 录制器测试（全离线）。"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path


from neurocu.telemetry import SessionRecorder, TimeLedger


class TestTimeLedger(unittest.TestCase):
    def setUp(self):
        self.ledger = TimeLedger()

    def test_empty_summary_no_division_by_zero(self):
        self.assertEqual(self.ledger.summary(), {"steps": 0, "total_wall_ms": 0.0, "stages": {}})

    def test_empty_bottleneck_is_none(self):
        self.assertIsNone(self.ledger.bottleneck_stage())

    def test_total_ms_auto_sum_excludes_llm_ttft_subset(self):
        """核心公式：llm_ttft_ms 是 llm_total_ms 的子集，绝不重复计入 total_ms。"""
        self.ledger.record_step(1, {
            "capture_ms": 10.0, "proprio_ms": 5.0, "router_ms": 2.0,
            "llm_ttft_ms": 80.0, "llm_total_ms": 120.0,
            "bind_ms": 3.0, "execute_ms": 20.0, "verify_ms": 15.0,
        })
        self.assertEqual(self.ledger.steps[0]["total_ms"], 175.0)
        self.assertNotEqual(self.ledger.steps[0]["total_ms"], 255.0)

    def test_explicit_total_ms_is_respected(self):
        self.ledger.record_step(1, {"capture_ms": 1.0, "total_ms": 999.0})
        self.assertEqual(self.ledger.steps[0]["total_ms"], 999.0)

    def test_negative_duration_raises(self):
        with self.assertRaises(ValueError):
            self.ledger.record_step(1, {"capture_ms": -0.1})

    def test_nan_and_inf_raise(self):
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.ledger.record_step(1, {"execute_ms": bad})

    def test_invalid_key_without_ms_suffix_raises(self):
        with self.assertRaises(ValueError):
            self.ledger.record_step(1, {"capture": 10.0})
        with self.assertRaises(ValueError):
            self.ledger.record_step(1, {"llm_total": 10.0})

    def test_custom_subdict_allowed_and_not_mixed_into_stages(self):
        self.ledger.record_step(1, {"capture_ms": 5.0, "custom": {"retries": 2, "tag": "ok"}})
        self.assertEqual(self.ledger.steps[0]["total_ms"], 5.0)
        self.assertNotIn("custom", self.ledger.summary()["stages"])

    def test_extra_ms_suffix_key_allowed_and_in_stages(self):
        self.ledger.record_step(1, {"capture_ms": 5.0, "render_ms": 30.0})
        self.assertIn("render_ms", self.ledger.summary()["stages"])

    def test_non_dict_durations_and_bool_value_raise(self):
        with self.assertRaises(ValueError):
            self.ledger.record_step(1, ["capture_ms"])
        with self.assertRaises(ValueError):
            self.ledger.record_step(1, {"capture_ms": True})

    def test_nearest_rank_quantiles_exact_on_ten_values(self):
        """最近秩法：样本 [1..10]，p50 = ceil(5)=5 -> 5.0，p95 = ceil(9.5)=10 -> 10.0。"""
        for i in range(1, 11):
            self.ledger.record_step(i, {"capture_ms": float(i)})
        stat = self.ledger.summary()["stages"]["capture_ms"]
        self.assertEqual(stat["mean_ms"], 5.5)
        self.assertEqual(stat["p50_ms"], 5.0)
        self.assertEqual(stat["p95_ms"], 10.0)
        self.assertEqual(stat["max_ms"], 10.0)

    def test_total_wall_ms_and_bottleneck_stage(self):
        self.ledger.record_step(1, {"capture_ms": 10.0, "llm_total_ms": 100.0, "execute_ms": 20.0})
        self.ledger.record_step(2, {"capture_ms": 30.0, "llm_total_ms": 120.0, "execute_ms": 10.0})
        summary = self.ledger.summary()
        self.assertEqual(summary["steps"], 2)
        self.assertEqual(summary["total_wall_ms"], 290.0)
        self.assertNotIn("total_ms", summary["stages"])
        self.assertEqual(self.ledger.bottleneck_stage(), "llm_total_ms")


class TestSessionRecorder(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "nested", "session.jsonl")

    def _read_events(self, path=None):
        with open(path or self.path, "r", encoding="utf-8") as fp:
            return [json.loads(line) for line in fp if line.strip()]

    def test_creates_missing_parent_directory(self):
        with SessionRecorder(self.path) as rec:
            rec.record_event("note", {"msg": "hello"})
        self.assertTrue(os.path.isdir(os.path.dirname(self.path)))
        self.assertEqual(len(self._read_events()), 1)

    def test_default_does_not_overwrite_existing_file(self):
        with SessionRecorder(self.path) as rec:
            rec.record_event("note", {"msg": "原始证据"})
        original = self._read_events()
        with self.assertRaises(FileExistsError):
            with SessionRecorder(self.path) as rec2:
                rec2.record_event("note", {"msg": "不应覆盖"})
        self.assertEqual(self._read_events(), original)

    def test_overwrite_true_rewrites_file(self):
        with SessionRecorder(self.path) as rec:
            rec.record_event("note", {"msg": "旧"})
        with SessionRecorder(self.path, overwrite=True) as rec:
            rec.record_event("note", {"msg": "新"})
        events = self._read_events()
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["data"]["msg"], "新")
        self.assertEqual(events[0]["seq"], 1)

    def test_seq_monotonic_from_one_and_session_id(self):
        with SessionRecorder(self.path, session_id="sess-fixed") as rec:
            for _ in range(3):
                rec.record_event("note", {"msg": "x"})
        events = self._read_events()
        self.assertEqual([e["seq"] for e in events], [1, 2, 3])
        self.assertTrue(all(e["session_id"] == "sess-fixed" for e in events))

    def test_unknown_event_type_rejected(self):
        with SessionRecorder(self.path) as rec:
            with self.assertRaises(ValueError):
                rec.record_event("drop_database", {})

    def test_non_dict_payload_rejected(self):
        with SessionRecorder(self.path) as rec:
            with self.assertRaises(ValueError):
                rec.record_event("note", ["bad"])

    def test_immediate_flush_before_close(self):
        rec = SessionRecorder(self.path)
        rec.record_event("note", {"msg": "崩溃也不丢"})
        self.assertEqual(len(self._read_events()), 1)
        rec.close()

    def test_all_whitelisted_event_types_accepted(self):
        types = ["step_start", "packet_observed", "action_proposed",
                 "action_executed", "verification", "note", "session_end"]
        with SessionRecorder(self.path) as rec:
            for t in types:
                rec.record_event(t, {})
        self.assertEqual([e["type"] for e in self._read_events()], types)

    def test_session_end_seals_recording(self):
        with SessionRecorder(self.path) as rec:
            rec.record_event("note", {"msg": "first"})
            rec.record_event("session_end", {})
            with self.assertRaises(RuntimeError):
                rec.record_event("note", {"msg": "dirty tail"})
        self.assertEqual(len(self._read_events()), 2)

    def test_context_manager_closes_file(self):
        with SessionRecorder(self.path) as rec:
            rec.record_event("note", {"msg": "ok"})
        self.assertTrue(rec.closed)
        self.assertIsNone(rec._fp)

    def test_secret_keys_redacted_recursively(self):
        payload = {
            "password": "p@ss",
            "nested": [{"api_key": "sk-abc", "cookie": "sid", "authorization": "Bearer x"},
                       {"user_token": "tok", "passwd": "pw", "secret": "s"}],
            "safe_name": "保存",
        }
        with SessionRecorder(self.path) as rec:
            rec.record_event("note", payload)
        data = self._read_events()[0]["data"]
        self.assertEqual(data["password"], "<REDACTED>")
        self.assertEqual(data["nested"][0]["api_key"], "<REDACTED>")
        self.assertEqual(data["nested"][0]["cookie"], "<REDACTED>")
        self.assertEqual(data["nested"][0]["authorization"], "<REDACTED>")
        self.assertEqual(data["nested"][1]["user_token"], "<REDACTED>")
        self.assertEqual(data["nested"][1]["passwd"], "<REDACTED>")
        self.assertEqual(data["nested"][1]["secret"], "<REDACTED>")
        self.assertEqual(data["safe_name"], "保存")

    def test_redact_secrets_false_keeps_values(self):
        with SessionRecorder(self.path, redact_secrets=False) as rec:
            rec.record_event("note", {"password": "plain"})
        self.assertEqual(self._read_events()[0]["data"]["password"], "plain")

    def test_critical_type_text_redacted_with_length_audit(self):
        action = {"action_type": "type_text", "text": "我的银行卡密码是123456", "risk": "critical"}
        with SessionRecorder(self.path) as rec:
            rec.record_event("action_proposed", {"action": action})
            rec.record_event("action_executed", {"action": action})
        for ev in self._read_events():
            self.assertEqual(ev["data"]["action"]["text"], "<REDACTED_CRITICAL_TEXT>")
            self.assertEqual(ev["data"]["text_length"], len("我的银行卡密码是123456"))

    def test_normal_type_text_not_redacted(self):
        action = {"action_type": "type_text", "text": "搜索关键词", "risk": "normal"}
        with SessionRecorder(self.path) as rec:
            rec.record_event("action_executed", {"action": action})
        self.assertEqual(self._read_events()[0]["data"]["action"]["text"], "搜索关键词")

    def test_bytes_becomes_sha256_marker_and_json_loadable(self):
        raw = b"\x89PNG\r\n\x1a\nbinary-payload"
        with SessionRecorder(self.path) as rec:
            rec.record_event("packet_observed", {"png_bytes": raw, "items": [raw]})
        data = self._read_events()[0]["data"]
        expected = "sha256:" + hashlib.sha256(raw).hexdigest()[:16]
        self.assertEqual(data["png_bytes"], {"_binary_sha256": expected, "bytes": len(raw)})
        self.assertEqual(data["items"][0]["_binary_sha256"], expected)

    def test_explicit_timestamp_recorded(self):
        with SessionRecorder(self.path) as rec:
            rec.record_event("note", {}, timestamp_ms=1234.5)
        self.assertEqual(self._read_events()[0]["ts_ms"], 1234.5)

    def test_auto_session_id_generated(self):
        with SessionRecorder(self.path) as rec:
            sid = rec.session_id
            rec.record_event("note", {})
        self.assertTrue(sid.startswith("sess_"))
        self.assertEqual(self._read_events()[0]["session_id"], sid)


if __name__ == "__main__":
    unittest.main()
