"""PredictiveVerifier 测试：语义收敛 / 背景永动 / 平台期 / 保护区 / 驱动失败 / 虚拟时钟。"""
from __future__ import annotations

import unittest

import numpy as np

from _rc1_helpers import (
    VirtualClock, blank_frame, make_element, make_packet, paint,
    png_bytes_of, scripted_observer,
)
from neurocu.contracts import (
    ActionType, BBox, EvidenceLevel, MotorAction, MotorResult, TargetRef,
)
from neurocu.chunks_reflex import PredictiveVerifier, VerificationReport


def ok_result(action: MotorAction) -> MotorResult:
    return MotorResult(action=action, verdict="verified", evidence_level=EvidenceLevel.L2_OS_ACK)


def failed_result(action: MotorAction, detail: str = "element lost") -> MotorResult:
    return MotorResult(action=action, verdict="failed", evidence_level=EvidenceLevel.L1_DISPATCHED, detail=detail)


class PredictorTests(unittest.TestCase):
    def setUp(self):
        self.clock = VirtualClock()
        self.verifier = PredictiveVerifier(default_min_settle_ms=80, default_max_settle_ms=1500, poll_interval_ms=50)
        self.btn = make_element(1, "保存", (100, 100, 80, 30), automation_id="btnSave")

    def _verify(self, action, before, schedule, result=None):
        obs = scripted_observer(self.clock, schedule)
        return self.verifier.verify(
            action, result or ok_result(action), before, obs,
            clock_fn=self.clock.now, sleep_fn=self.clock.sleep,
        )

    # ---- 语义谓词 ----

    def test_text_present_converges_l4(self):
        action = MotorAction(ActionType.CLICK, target=TargetRef.by_index(1),
                             expected={"text_present": ["已保存"]})
        before = make_packet([self.btn])
        after = make_packet([self.btn, make_element(2, "已保存", (10, 10, 60, 20))])
        rep = self._verify(action, before, [(0, after)])
        self.assertTrue(rep.passed)
        self.assertEqual(rep.evidence_level, int(EvidenceLevel.L4_LOCAL_POSTCOND))
        self.assertLessEqual(rep.surprise, 0.1)
        self.assertGreaterEqual(rep.elapsed_ms, 80)

    def test_text_present_case_insensitive_substring(self):
        action = MotorAction(ActionType.CLICK, expected={"text_present": ["SAVED ok"]})
        before = make_packet([])
        after = make_packet([make_element(1, "File SAVED OK!", (0, 0, 50, 20))])
        rep = self._verify(action, before, [(0, after)])
        self.assertTrue(rep.passed)

    def test_text_present_all_required(self):
        action = MotorAction(ActionType.CLICK, expected={"text_present": ["甲", "乙"]})
        before = make_packet([])
        partial = make_packet([make_element(1, "甲出现", (0, 0, 50, 20))])
        full = make_packet([make_element(1, "甲出现", (0, 0, 50, 20)), make_element(2, "乙也出现", (0, 30, 50, 20))])
        rep = self._verify(action, before, [(0, partial), (400, full)])
        self.assertTrue(rep.passed)
        self.assertGreaterEqual(rep.elapsed_ms, 400)

    def test_text_present_from_signals_visible_texts(self):
        action = MotorAction(ActionType.CLICK, expected={"text_present": ["导出完成"]})
        before = make_packet([])
        after = make_packet([], signals={"visible_texts": ["提示：导出完成"]})
        rep = self._verify(action, before, [(0, after)])
        self.assertTrue(rep.passed)

    def test_text_gone_converges(self):
        action = MotorAction(ActionType.CLICK, expected={"text_gone": ["加载中"]})
        before = make_packet([make_element(9, "加载中…", (0, 0, 60, 20))])
        after = make_packet([self.btn])
        rep = self._verify(action, before, [(0, after)])
        self.assertTrue(rep.passed)
        self.assertEqual(rep.evidence_level, int(EvidenceLevel.L4_LOCAL_POSTCOND))

    def test_text_gone_still_present_times_out(self):
        action = MotorAction(ActionType.CLICK, expected={"text_gone": ["加载中"], "max_settle_ms": 400})
        before = make_packet([make_element(9, "加载中…", (0, 0, 60, 20))])
        rep = self._verify(action, before, [(0, before)])
        self.assertFalse(rep.passed)
        self.assertIn("text_gone", rep.reason)
        self.assertGreaterEqual(rep.elapsed_ms, 400)

    def test_uia_name_changed_to_by_index(self):
        action = MotorAction(ActionType.CLICK, target=TargetRef.by_index(1),
                             expected={"uia_name_changed_to": "已保存"})
        before = make_packet([self.btn])
        after = make_packet([make_element(1, "已保存", (100, 100, 80, 30))])
        rep = self._verify(action, before, [(0, after)])
        self.assertTrue(rep.passed)

    def test_uia_name_changed_to_by_automation_id(self):
        action = MotorAction(ActionType.CLICK, target=TargetRef.by_automation_id("btnSave"),
                             expected={"uia_name_changed_to": "已保存"})
        before = make_packet([self.btn])
        after = make_packet([make_element(7, "已保存", (120, 90, 80, 30), automation_id="btnSave")])
        rep = self._verify(action, before, [(0, after)])
        self.assertTrue(rep.passed)

    def test_uia_name_changed_to_by_name(self):
        action = MotorAction(ActionType.CLICK, target=TargetRef.by_name("保存"),
                             expected={"uia_name_changed_to": "已保存"})
        before = make_packet([self.btn])
        after = make_packet([make_element(3, "已保存", (100, 100, 80, 30))])
        rep = self._verify(action, before, [(0, after)])
        self.assertTrue(rep.passed)

    def test_target_value_from_field_values(self):
        action = MotorAction(ActionType.TYPE_TEXT, target=TargetRef.by_index(1), text="hello",
                             expected={"target_value": "hello"})
        before = make_packet([make_element(1, "", (0, 0, 100, 24), control_type="Edit")])
        after = make_packet([make_element(1, "", (0, 0, 100, 24), control_type="Edit")],
                            signals={"field_values": {"edit1": "hello world"}})
        rep = self._verify(action, before, [(0, after)])
        self.assertTrue(rep.passed)

    def test_target_value_from_element_name(self):
        action = MotorAction(ActionType.TYPE_TEXT, target=TargetRef.by_index(1),
                             expected={"target_value": "42"})
        before = make_packet([make_element(1, "0", (0, 0, 100, 24), control_type="Edit")])
        after = make_packet([make_element(1, "42", (0, 0, 100, 24), control_type="Edit")])
        rep = self._verify(action, before, [(0, after)])
        self.assertTrue(rep.passed)

    # ---- 像素谓词 ----

    def test_change_bboxes_pixel_effect_l3(self):
        box = BBox(50, 50, 60, 40)
        action = MotorAction(ActionType.CLICK, expected={"change_bboxes": [box.to_list()]})
        before = make_packet(frame=blank_frame())
        after = make_packet(frame=paint(blank_frame(), box, 0))
        rep = self._verify(action, before, [(0, after)])
        self.assertTrue(rep.passed)
        self.assertEqual(rep.evidence_level, int(EvidenceLevel.L3_PIXEL_EFFECT))

    def test_change_bboxes_no_change_timeout_with_mismatch(self):
        box = BBox(50, 50, 60, 40)
        action = MotorAction(ActionType.CLICK,
                             expected={"change_bboxes": [box.to_list()], "max_settle_ms": 300})
        frame = blank_frame()
        before = make_packet(frame=frame)
        rep = self._verify(action, before, [(0, make_packet(frame=frame))])
        self.assertFalse(rep.passed)
        self.assertGreaterEqual(rep.surprise, 0.6)
        self.assertEqual([b.to_list() for b in rep.mismatch_boxes], [box.to_list()])

    def test_stable_bbox_violation_immediate_fail(self):
        change = BBox(50, 50, 60, 40)
        protect = BBox(200, 200, 80, 40)
        action = MotorAction(ActionType.CLICK, expected={
            "change_bboxes": [change.to_list()], "stable_bboxes": [protect.to_list()],
        })
        before = make_packet(frame=blank_frame())
        after_frame = paint(paint(blank_frame(), change, 0), protect, 0)
        rep = self._verify(action, before, [(0, make_packet(frame=after_frame))])
        self.assertFalse(rep.passed)
        self.assertIn("protected_region_changed", rep.reason)
        self.assertGreater(rep.surprise, 0.9)
        self.assertLess(rep.elapsed_ms, 100)  # 立即失败，不空等

    def test_stable_bbox_small_noise_not_violation(self):
        protect = BBox(200, 200, 80, 40)
        action = MotorAction(ActionType.CLICK, expected={
            "text_present": ["完成"], "stable_bboxes": [protect.to_list()],
        })
        before = make_packet(frame=blank_frame())
        noisy = blank_frame()
        noisy[200:240, 200:280] += 10.0  # 平均差 10 < 25 阈值
        after = make_packet([make_element(1, "完成", (0, 0, 40, 20))], frame=noisy)
        rep = self._verify(action, before, [(0, after)])
        self.assertTrue(rep.passed)

    def test_background_perpetual_motion_does_not_block(self):
        """背景永动时钟区域一直在变（不在 change_bboxes 内）→ 目标后效满足照常收敛。"""
        target = BBox(50, 50, 60, 40)
        action = MotorAction(ActionType.CLICK, expected={"change_bboxes": [target.to_list()]})
        base = blank_frame()
        before = make_packet(frame=base)
        schedule = []
        rng = np.random.default_rng(20270101)  # 固定 seed 可复现
        for i, t in enumerate(range(0, 1000, 50)):
            f = paint(base, target, 0)
            f[250:290, 300:390] = rng.integers(0, 255, size=(40, 90))  # 永动时钟区
            schedule.append((t, make_packet(frame=f, frame_seq=i)))
        rep = self._verify(action, before, schedule)
        self.assertTrue(rep.passed)
        self.assertLess(rep.elapsed_ms, 1000)

    def test_fake_quiescence_does_not_early_succeed(self):
        """中途 100ms 假静止但语义谓词不满足 → 绝不提前判成功，等满超时。"""
        action = MotorAction(ActionType.CLICK,
                             expected={"text_present": ["从未出现"], "max_settle_ms": 600})
        before = make_packet([self.btn])
        rep = self._verify(action, before, [(0, before)])
        self.assertFalse(rep.passed)
        self.assertGreaterEqual(rep.elapsed_ms, 600)
        self.assertIn("text_present", rep.reason)

    def test_debounce_requires_min_settle_recheck(self):
        action = MotorAction(ActionType.CLICK, expected={"text_present": ["完成"]})
        before = make_packet([])
        after = make_packet([make_element(1, "完成", (0, 0, 40, 20))])
        rep = self._verify(action, before, [(0, after)])
        self.assertTrue(rep.passed)
        self.assertGreaterEqual(rep.elapsed_ms, 80)  # 首次满足后至少再等 min_settle 防抖

    def test_predicate_regression_resets_debounce(self):
        action = MotorAction(ActionType.CLICK, expected={"text_present": ["完成"]})
        before = make_packet([])
        ok_pkt = make_packet([make_element(1, "完成", (0, 0, 40, 20))])
        # 0ms 满足 → 50ms 回退 → 200ms 再满足：防抖计时重置，收敛 >= 280ms
        rep = self._verify(action, before, [(0, ok_pkt), (50, before), (200, ok_pkt)])
        self.assertTrue(rep.passed)
        self.assertGreaterEqual(rep.elapsed_ms, 280)

    # R10 安全纠错：模型自报 meta.business_verified=True 是 P1 伪造 L5 漏洞本身；L5 只能由验证器侧
    # 独立 business_proof_fn 回调授予（独立回调授予 L5 的正向测试见 test_redteam_r2_fixes.py）。
    def test_self_reported_business_verified_meta_does_not_give_l5(self):
        action = MotorAction(ActionType.CLICK, expected={"text_present": ["已保存"]},
                             meta={"business_verified": True})
        before = make_packet([])
        after = make_packet([make_element(1, "已保存", (0, 0, 40, 20))])
        rep = self._verify(action, before, [(0, after)])
        self.assertTrue(rep.passed)
        self.assertNotEqual(rep.evidence_level, int(EvidenceLevel.L5_BUSINESS_VERIFIED))
        self.assertEqual(rep.evidence_level, int(EvidenceLevel.L4_LOCAL_POSTCOND))

    # ---- 通用 / 失败路径 ----

    def test_empty_expected_generic_local_effect(self):
        action = MotorAction(ActionType.CLICK, expected={})
        before = make_packet(frame=blank_frame())
        after = make_packet(frame=paint(blank_frame(), BBox(10, 10, 30, 30), 0))
        rep = self._verify(action, before, [(0, after)])
        self.assertTrue(rep.passed)
        self.assertEqual(rep.reason, "generic_local_effect")
        self.assertGreaterEqual(rep.evidence_level, int(EvidenceLevel.L3_PIXEL_EFFECT))

    def test_empty_expected_element_change_counts(self):
        action = MotorAction(ActionType.CLICK, expected={})
        before = make_packet([self.btn])
        after = make_packet([self.btn, make_element(2, "新弹窗", (0, 0, 100, 60))])
        rep = self._verify(action, before, [(0, after)])
        self.assertTrue(rep.passed)

    def test_empty_expected_no_change_timeout_surprise_07(self):
        action = MotorAction(ActionType.CLICK, expected={}, )
        action.expected["max_settle_ms"] = 400
        frame = blank_frame()
        before = make_packet([self.btn], frame=frame)
        rep = self._verify(action, before, [(0, make_packet([self.btn], frame=frame))])
        self.assertFalse(rep.passed)
        self.assertAlmostEqual(rep.surprise, 0.7)

    def test_driver_failed_immediate_no_wait(self):
        action = MotorAction(ActionType.CLICK, expected={"text_present": ["x"], "max_settle_ms": 5000})
        before = make_packet([])
        rep = self._verify(action, before, [(0, before)], result=failed_result(action))
        self.assertFalse(rep.passed)
        self.assertEqual(rep.surprise, 1.0)
        self.assertTrue(rep.reason.startswith("driver_failed:"))
        self.assertLess(rep.elapsed_ms, 10)

    def test_png_bytes_frame_path_supported(self):
        box = BBox(20, 20, 50, 50)
        action = MotorAction(ActionType.CLICK, expected={"change_bboxes": [box.to_list()]})
        before = make_packet(full_res_png_bytes=png_bytes_of(blank_frame()))
        after = make_packet(full_res_png_bytes=png_bytes_of(paint(blank_frame(), box, 0)))
        rep = self._verify(action, before, [(0, after)])
        self.assertTrue(rep.passed)

    def test_report_snapshot_and_type(self):
        action = MotorAction(ActionType.CLICK, expected={"text_present": ["ok"]})
        before = make_packet([])
        after = make_packet([make_element(1, "ok", (0, 0, 20, 20))], frame_seq=42)
        rep = self._verify(action, before, [(0, after)])
        self.assertIsInstance(rep, VerificationReport)
        self.assertEqual(rep.observed_snapshot["frame_seq"], 42)
        self.assertGreaterEqual(rep.observed_snapshot["polls"], 2)

    def test_real_clock_default_path_runs(self):
        """不注入时钟时走真实 perf_counter/sleep，用小预算快速验证。"""
        v = PredictiveVerifier(default_min_settle_ms=1, default_max_settle_ms=200, poll_interval_ms=1)
        action = MotorAction(ActionType.CLICK, expected={"text_present": ["ok"]})
        before = make_packet([])
        after = make_packet([make_element(1, "ok", (0, 0, 20, 20))])
        rep = v.verify(action, ok_result(action), before, lambda: after)
        self.assertTrue(rep.passed)
        self.assertGreater(rep.elapsed_ms, 0.0)


if __name__ == "__main__":
    unittest.main()
