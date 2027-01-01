"""SessionReplayer 证据完整性/报告与 TrajectoryToSkillCompressor 技能提炼测试（全离线）。"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path


from neurocu.contracts import ActionType, MotorAction
from neurocu.telemetry import SessionRecorder, SessionReplayer, TrajectoryToSkillCompressor


def ev(seq: int, etype: str, data: dict, ts: float = 0.0) -> dict:
    return {"seq": seq, "session_id": "sess-test", "ts_ms": ts, "type": etype, "data": data}


def make_trio(
    action: dict,
    target_element=None,
    evidence=5,
    passed=True,
    include_verification=True,
    result=None,
    snapshot_names=None,
) -> list[dict]:
    events: list[dict] = []
    seq = 1
    if snapshot_names is not None:
        events.append(ev(seq, "packet_observed", {
            "ui_elements": [{"name": n} for n in snapshot_names]
        }, ts=seq * 10.0))
        seq += 1
    proposed = {"action": action}
    if target_element is not None:
        proposed["target_element"] = target_element
    events.append(ev(seq, "action_proposed", proposed, ts=seq * 10.0))
    seq += 1
    executed = {"action": action}
    if target_element is not None:
        executed["target_element"] = target_element
    if result is not None:
        executed["result"] = result
    events.append(ev(seq, "action_executed", executed, ts=seq * 10.0))
    seq += 1
    if include_verification:
        events.append(ev(seq, "verification", {
            "passed": passed, "evidence_level": evidence
        }, ts=seq * 10.0))
    return events


class TestSessionReplayer(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "replay.jsonl")

    def _sample_events(self):
        return [
            ev(1, "step_start", {}, ts=100.0),
            ev(2, "action_executed", {
                "action": {"action_type": "click", "risk": "normal"},
                "result": {"verdict": "verified"},
                "durations": {"capture_ms": 10.0, "llm_total_ms": 40.0, "execute_ms": 5.0},
            }, ts=150.0),
            ev(3, "action_executed", {
                "action": {"action_type": "type_text", "risk": "critical", "text": "<REDACTED_CRITICAL_TEXT>"},
                "result": {"verdict": "failed"},
                "durations": {"capture_ms": 20.0, "llm_total_ms": 80.0, "execute_ms": 10.0},
            }, ts=300.0),
            ev(4, "session_end", {}, ts=350.0),
        ]

    def _write_lines(self, lines):
        with open(self.path, "w", encoding="utf-8") as fp:
            fp.write("\n".join(lines) + "\n")

    def test_from_jsonl_reads_recorder_output(self):
        with SessionRecorder(self.path, overwrite=True) as rec:
            rec.record_event("note", {"msg": "a"}, timestamp_ms=1.0)
            rec.record_event("session_end", {}, timestamp_ms=2.0)
        replayer = SessionReplayer.from_jsonl(self.path)
        self.assertEqual(replayer.summary()["events_total"], 2)

    def test_from_jsonl_skips_blank_lines(self):
        lines = [json.dumps(e, ensure_ascii=False) for e in self._sample_events()]
        self._write_lines([""] + lines + ["   ", ""])
        self.assertEqual(SessionReplayer.from_jsonl(self.path).summary()["events_total"], 4)

    def test_corrupt_json_line_reports_line_number(self):
        self._write_lines([json.dumps(self._sample_events()[0]), "{broken json"])
        with self.assertRaises(ValueError) as ctx:
            SessionReplayer.from_jsonl(self.path)
        self.assertIn("line 2", str(ctx.exception))

    def test_deleted_middle_line_raises_seq_gap(self):
        lines = [json.dumps(e) for e in self._sample_events()]
        del lines[2]  # 删掉 seq=3 行
        self._write_lines(lines)
        with self.assertRaises(ValueError) as ctx:
            SessionReplayer.from_jsonl(self.path)
        self.assertIn("seq", str(ctx.exception).lower())
        self.assertIn("line 3", str(ctx.exception))

    def test_shuffled_seq_raises(self):
        events = self._sample_events()
        events[1], events[2] = events[2], events[1]
        self._write_lines([json.dumps(e) for e in events])
        with self.assertRaises(ValueError):
            SessionReplayer.from_jsonl(self.path)

    def test_duplicate_seq_raises(self):
        events = self._sample_events()
        events[2]["seq"] = 2
        self._write_lines([json.dumps(e) for e in events])
        with self.assertRaises(ValueError):
            SessionReplayer.from_jsonl(self.path)

    def test_summary_counts_and_success_rate(self):
        replayer = SessionReplayer(self._sample_events())
        s = replayer.summary()
        self.assertEqual(s["events_total"], 4)
        self.assertEqual(s["executed_actions"], 2)
        self.assertEqual(s["verdict_counts"], {"verified": 1, "failed": 1})
        self.assertEqual(s["success_rate"], 0.5)
        self.assertEqual(s["duration_ms"], 250.0)

    def test_zero_verdicts_success_rate_is_zero(self):
        s = SessionReplayer([ev(1, "note", {}, ts=10.0)]).summary()
        self.assertEqual(s["success_rate"], 0.0)

    def test_build_time_ledger_from_durations(self):
        ledger = SessionReplayer(self._sample_events()).build_time_ledger()
        self.assertEqual(ledger.summary()["steps"], 2)
        self.assertEqual(ledger.summary()["total_wall_ms"], 165.0)

    def test_markdown_report_sections_and_top3(self):
        report = SessionReplayer(self._sample_events()).to_markdown_report()
        self.assertIn("# NeuroCU 会话复盘报告", report)
        self.assertIn("动作结果分布", report)
        self.assertIn("最耗时阶段 Top3", report)
        self.assertIn("动作执行时间线（前 20 条）", report)
        self.assertIn("llm_total_ms", report)
        self.assertIn("<REDACTED_CRITICAL_TEXT>", report)

    def test_empty_replayer_summary_and_report(self):
        r = SessionReplayer([])
        self.assertEqual(r.summary()["events_total"], 0)
        self.assertEqual(r.summary()["success_rate"], 0.0)
        self.assertIn("总事件数：0", r.to_markdown_report())


class TestTrajectoryToSkillCompressor(unittest.TestCase):
    def setUp(self):
        self.compressor = TrajectoryToSkillCompressor()

    def test_automation_id_has_priority_over_name(self):
        element = {
            "index": 12, "name": "保存", "aid": "btn.save.document", "ct": "Button",
            "bbox": [10, 20, 80, 30], "parent_chain": ["主窗口", "工具栏"],
        }
        action = {"action_type": "click", "x": 50.0, "y": 35.0, "risk": "normal"}
        res = self.compressor.compress_events(make_trio(action, target_element=element))
        self.assertEqual(res["kept_count"], 1)
        step = res["steps"][0]
        self.assertEqual(step["target"]["by"], "automation_id")
        self.assertEqual(step["target"]["value"], "btn.save.document")
        self.assertIsNone(step["x"])
        self.assertIsNone(step["y"])
        self.assertTrue(step["meta"]["semantic_ref"])

    def test_long_random_numeric_aid_rejected_falls_back_to_name(self):
        element = {
            "index": 3, "name": "取消", "aid": "12345678901234567890",
            "parent_chain": ["对话框", "底部按钮栏"],
        }
        action = {"action_type": "click", "x": 10.0, "y": 10.0}
        res = self.compressor.compress_events(make_trio(action, target_element=element))
        self.assertEqual(res["steps"][0]["target"]["by"], "name")
        self.assertEqual(res["steps"][0]["target"]["value"], "取消")
        self.assertEqual(res["steps"][0]["target"]["context_hint"], "对话框 > 底部按钮栏")

    def test_unique_name_with_parent_chain_context_hint(self):
        element = {"index": 5, "name": "确定", "aid": "", "parent_chain": ["支付弹窗", "确认区", "多余"]}
        action = {"action_type": "click", "x": 20.0, "y": 30.0}
        res = self.compressor.compress_events(make_trio(action, target_element=element))
        self.assertEqual(res["steps"][0]["target"]["by"], "name")
        self.assertEqual(res["steps"][0]["target"]["context_hint"], "支付弹窗 > 确认区")

    def test_ambiguous_name_from_snapshot_falls_back_to_point(self):
        element = {"index": 5, "name": "确定", "aid": "", "parent_chain": ["弹窗"]}
        action = {"action_type": "click", "x": 20.0, "y": 30.0}
        events = make_trio(action, target_element=element, snapshot_names=["确定", "确定", "取消"])
        res = self.compressor.compress_events(events)
        self.assertEqual(res["steps"][0]["target"]["by"], "point")
        self.assertTrue(res["steps"][0]["meta"]["low_confidence_ref"])
        self.assertEqual(res["pixel_fallback_count"], 1)

    def test_pixel_fallback_without_target_element_marks_low_confidence(self):
        action = {"action_type": "click", "x": 640.0, "y": 360.0, "target": {"by": "index", "value": 7}}
        res = self.compressor.compress_events(make_trio(action))
        step = res["steps"][0]
        self.assertEqual(step["target"]["by"], "point")
        self.assertEqual(step["target"]["value"], [640.0, 360.0])
        self.assertTrue(step["meta"]["low_confidence_ref"])
        self.assertEqual(res["pixel_fallback_count"], 1)

    def test_l4_passed_kept_and_roundtrip_motor_action(self):
        action = {"action_type": "click", "target": {"by": "name", "value": "保存"}, "risk": "normal"}
        res = self.compressor.compress_events(make_trio(action, evidence=4, passed=True))
        self.assertEqual(res["kept_count"], 1)
        restored = MotorAction.from_dict(res["steps"][0])
        self.assertIsInstance(restored, MotorAction)
        self.assertEqual(restored.action_type, ActionType.CLICK)
        self.assertEqual(restored.target.by, "name")
        self.assertEqual(restored.target.value, "保存")

    def test_l3_below_threshold_dropped(self):
        action = {"action_type": "click", "x": 1.0, "y": 1.0}
        res = self.compressor.compress_events(make_trio(action, evidence=3))
        self.assertEqual(res["kept_count"], 0)
        self.assertEqual(res["dropped_unverified_count"], 1)

    def test_missing_verification_with_ok_result_treated_as_l2_dropped(self):
        action = {"action_type": "click", "x": 1.0, "y": 1.0}
        events = make_trio(action, include_verification=False, result={"ok": True, "verdict": "verified"})
        res = self.compressor.compress_events(events)
        self.assertEqual(res["kept_count"], 0)
        self.assertEqual(res["dropped_unverified_count"], 1)

    def test_passed_false_dropped_even_with_l5(self):
        action = {"action_type": "click", "x": 1.0, "y": 1.0}
        res = self.compressor.compress_events(make_trio(action, evidence=5, passed=False))
        self.assertEqual(res["kept_count"], 0)
        self.assertEqual(res["dropped_unverified_count"], 1)

    def test_configurable_min_evidence_level(self):
        compressor = TrajectoryToSkillCompressor(min_evidence_level=2)
        action = {"action_type": "click", "x": 1.0, "y": 1.0}
        events = make_trio(action, include_verification=False, result={"ok": True})
        self.assertEqual(compressor.compress_events(events)["kept_count"], 1)

    def test_kept_plus_dropped_equals_paired_actions(self):
        events = []
        seq = 1
        for evidence in (5, 3, 4, 2):
            action = {"action_type": "click", "x": float(seq), "y": 1.0}
            for e in make_trio(action, evidence=evidence):
                events.append(dict(e, seq=e["seq"] + seq - 1, ts_ms=float(e["seq"] + seq)))
            seq += 3
        res = self.compressor.compress_events(events)
        self.assertEqual(res["kept_count"] + res["dropped_unverified_count"], 4)
        self.assertEqual(res["semantic_ref_count"] + res["pixel_fallback_count"], res["kept_count"])

    def test_critical_redacted_text_not_restored_and_flagged(self):
        action = {
            "action_type": "type_text",
            "text": "<REDACTED_CRITICAL_TEXT>",
            "risk": "critical",
            "x": 1.0, "y": 1.0,
        }
        res = self.compressor.compress_events(make_trio(action))
        step = res["steps"][0]
        self.assertEqual(step["text"], "<REDACTED_CRITICAL_TEXT>")
        self.assertTrue(step["meta"]["requires_text_refill"])

    def test_never_emits_index_reference_in_skill_steps(self):
        action = {"action_type": "click", "target": {"by": "index", "value": 7}, "x": 100.0, "y": 200.0}
        res = self.compressor.compress_events(make_trio(action))
        self.assertNotEqual(res["steps"][0]["target"]["by"], "index")

    def test_events_out_of_order_sorted_by_seq(self):
        action = {"action_type": "click", "x": 1.0, "y": 1.0}
        events = make_trio(action)
        shuffled = [events[2], events[0], events[1]]
        res = self.compressor.compress_events(shuffled)
        self.assertEqual(res["kept_count"], 1)

    def test_real_recorder_to_replayer_to_compressor_pipeline(self):
        """端到端：录制 -> 回放 -> 技能提炼，all offline & JSONL 文件。"""
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "e2e.jsonl")
            element = {"index": 2, "name": "保存", "aid": "btn.save", "ct": "Button",
                       "bbox": [10, 20, 60, 30], "parent_chain": ["主窗口"]}
            action = {"action_type": "click", "x": 40.0, "y": 35.0, "risk": "normal"}
            with SessionRecorder(path, session_id="e2e", clock_fn=lambda: 1000.0) as rec:
                rec.record_event("step_start", {}, timestamp_ms=1000.0)
                rec.record_event("action_proposed", {"action": action}, timestamp_ms=1010.0)
                rec.record_event("action_executed", {
                    "action": action, "target_element": element,
                    "durations": {"capture_ms": 5.0, "llm_total_ms": 30.0},
                    "result": {"verdict": "verified"},
                }, timestamp_ms=1050.0)
                rec.record_event("verification", {"passed": True, "evidence_level": 5}, timestamp_ms=1100.0)
                rec.record_event("session_end", {}, timestamp_ms=1110.0)
            replayer = SessionReplayer.from_jsonl(path)
            self.assertEqual(replayer.summary()["events_total"], 5)
            self.assertEqual(replayer.build_time_ledger().summary()["steps"], 1)
            skill = TrajectoryToSkillCompressor().compress_events(replayer.events)
            self.assertEqual(skill["kept_count"], 1)
            step = MotorAction.from_dict(skill["steps"][0])
            self.assertEqual(step.target.by, "automation_id")
            self.assertEqual(step.target.value, "btn.save")


if __name__ == "__main__":
    unittest.main()
