"""SaccadicGate 测试：扫视抑制瞬窗 / 巨型弹窗不吞 / 自运动重映射 / 中断退避熔断。"""
from __future__ import annotations

import unittest

import _rc1_helpers  # noqa: F401  先触发契约路径引导
from neurocu.contracts import BBox
from neurocu.chunks_reflex import SaccadicGate, SaccadicBinder
from neurocu.chunks_reflex.saccade import GIANT_POPUP_AREA, MotorSignal


def sig(bbox=None, t=0.0, shift=(0, 0), action_type="click") -> MotorSignal:
    return MotorSignal(action_type=action_type, bbox=bbox, timestamp_ms=t, expected_shift=shift)


class SaccadeSuppressionTests(unittest.TestCase):
    def setUp(self):
        self.gate = SaccadicGate()
        self.btn = BBox(100, 100, 80, 30)

    def test_alias_export(self):
        self.assertIs(SaccadicBinder, SaccadicGate)

    def test_no_boxes_no_interrupt(self):
        out = self.gate.classify_frame([], now_ms=100.0)
        self.assertFalse(out["should_interrupt_planner"])
        self.assertEqual(out["effective_boxes"], [])

    def test_action_region_change_suppressed_in_window(self):
        self.gate.post_motor(sig(self.btn, t=0.0))
        out = self.gate.classify_frame([BBox(110, 105, 40, 20)], now_ms=30.0)
        self.assertTrue(out["saccade_suppressed"])
        self.assertFalse(out["should_interrupt_planner"])
        self.assertEqual(out["effective_boxes"], [])

    def test_small_far_change_suppressed_in_window(self):
        self.gate.post_motor(sig(self.btn, t=0.0))
        out = self.gate.classify_frame([BBox(300, 200, 20, 20)], now_ms=30.0)
        self.assertTrue(out["saccade_suppressed"])
        self.assertFalse(out["should_interrupt_planner"])

    def test_giant_popup_not_swallowed_in_window(self):
        """瞬窗内非动作区域巨型新弹窗（>=6000px）绝不能被盲目吞掉。"""
        self.gate.post_motor(sig(self.btn, t=0.0))
        popup = BBox(500, 400, 100, 80)  # 面积 8000 >= 6000，远离按钮
        out = self.gate.classify_frame([popup], now_ms=30.0)
        self.assertTrue(out["should_interrupt_planner"])
        self.assertIn(popup, out["effective_boxes"])

    def test_giant_threshold_boundary(self):
        self.gate.post_motor(sig(self.btn, t=0.0))
        exact = BBox(500, 400, 100, 60)  # 面积恰好 6000
        self.assertEqual(exact.area, GIANT_POPUP_AREA)
        out = self.gate.classify_frame([exact], now_ms=10.0)
        self.assertTrue(out["should_interrupt_planner"])

    def test_same_change_after_window_interrupts(self):
        self.gate.post_motor(sig(self.btn, t=0.0))
        box = BBox(300, 200, 20, 20)
        early = self.gate.classify_frame([box], now_ms=30.0)
        late = self.gate.classify_frame([box], now_ms=200.0)
        self.assertFalse(early["should_interrupt_planner"])
        self.assertTrue(late["should_interrupt_planner"])  # 超瞬窗后同一变化照常触发

    def test_center_in_expand60_suppressed(self):
        self.gate.post_motor(sig(self.btn, t=0.0))
        near = BBox(185, 100, 10, 10)  # 中心在 bbox.expand(60) 内但不相交
        self.assertFalse(near.intersects(self.btn))
        out = self.gate.classify_frame([near], now_ms=20.0)
        self.assertTrue(out["saccade_suppressed"])

    def test_mixed_giant_and_small_in_window(self):
        self.gate.post_motor(sig(self.btn, t=0.0))
        small = BBox(110, 105, 30, 15)
        popup = BBox(600, 300, 120, 90)
        out = self.gate.classify_frame([small, popup], now_ms=25.0)
        self.assertTrue(out["saccade_suppressed"])
        self.assertEqual(out["effective_boxes"], [popup])
        self.assertTrue(out["should_interrupt_planner"])

    def test_no_signal_far_change_interrupts(self):
        out = self.gate.classify_frame([BBox(300, 200, 20, 20)], now_ms=100.0)
        self.assertTrue(out["should_interrupt_planner"])
        self.assertFalse(out["saccade_suppressed"])


class SelfMotionRemapTests(unittest.TestCase):
    def setUp(self):
        self.gate = SaccadicGate()
        self.statics = [BBox(100, 100, 80, 30), BBox(100, 200, 120, 40), BBox(300, 150, 60, 60)]

    def test_scroll_remap_zero_interrupt(self):
        shift = (0, 120)
        moved = [b.translate(*shift) for b in self.statics]
        out = self.gate.classify_frame(moved, now_ms=100.0,
                                       active_viewport_shift=shift, prev_static_boxes=self.statics)
        self.assertFalse(out["should_interrupt_planner"])
        self.assertIn("reafference", out["reason"])

    def test_should_interrupt_for_motion_helper(self):
        shift = (0, -80)
        moved = [b.translate(*shift) for b in self.statics]
        self.assertFalse(self.gate.should_interrupt_for_motion(moved, self.statics, shift, now_ms=50.0))
        self.assertTrue(self.gate.should_interrupt_for_motion(moved, self.statics, (0, 0), now_ms=50.0))

    def test_partial_remap_keeps_independent_popup(self):
        shift = (0, 120)
        moved = [b.translate(*shift) for b in self.statics]
        popup = BBox(700, 500, 100, 80)  # 平移后与任何静态参照不匹配
        out = self.gate.classify_frame(moved + [popup], now_ms=100.0,
                                       active_viewport_shift=shift, prev_static_boxes=self.statics)
        self.assertTrue(out["should_interrupt_planner"])
        self.assertEqual(out["effective_boxes"], [popup])

    def test_viewport_shift_since_window(self):
        self.gate.post_motor(sig(BBox(0, 0, 10, 10), t=1000.0, shift=(0, 200), action_type="scroll"))
        self.assertEqual(self.gate.viewport_shift_since(1200.0), (0, 200))
        self.assertEqual(self.gate.viewport_shift_since(1400.0), (0, 0))  # 超 post_motor_window
        self.assertEqual(SaccadicGate().viewport_shift_since(0.0), (0, 0))


class CircuitBreakerTests(unittest.TestCase):
    def test_20_ad_jumps_in_10s_first3_interrupt_then_fused(self):
        """10 秒内 20 次外界广告跳动：前 3 次中断，第 4 次起熔断放行。"""
        gate = SaccadicGate()
        ad = BBox(800, 50, 120, 90)
        verdicts = []
        for i in range(20):
            now = i * 400.0  # 0..7600ms，10 秒内 20 次，全部落在首次熔断冷却期内
            out = gate.classify_frame([ad], now_ms=now)
            verdicts.append((out["should_interrupt_planner"], out["fuse_active"], out["reason"]))
        for i in range(3):
            self.assertTrue(verdicts[i][0], f"第{i+1}次应正常中断")
        self.assertTrue(verdicts[2][1])  # 第 3 次达预算即熔断
        for i in range(3, 20):
            self.assertFalse(verdicts[i][0], f"第{i+1}次应被熔断放行")
            self.assertTrue(verdicts[i][1])
            self.assertEqual(verdicts[i][2], "circuit_breaker_open_let_planner_finish")

    def test_critical_window_change_overrides_fuse(self):
        gate = SaccadicGate()
        ad = BBox(800, 50, 120, 90)
        for i in range(3):
            gate.classify_frame([ad], now_ms=i * 400.0)
        self.assertTrue(gate.is_fuse_active(1200.0))
        out = gate.classify_frame([ad], now_ms=1500.0, critical_window_changed=True)
        self.assertTrue(out["should_interrupt_planner"])  # 高危例外：冷却期内仍立即中断
        self.assertTrue(out["fuse_active"])

    def test_fuse_auto_reset_after_cooldown(self):
        gate = SaccadicGate()
        ad = BBox(800, 50, 120, 90)
        for i in range(3):
            gate.classify_frame([ad], now_ms=i * 400.0)
        opened_at = 800.0
        self.assertTrue(gate.is_fuse_active(opened_at + 7999.0))
        self.assertFalse(gate.is_fuse_active(opened_at + 8000.0))  # 冷却结束自动复位
        out = gate.classify_frame([ad], now_ms=opened_at + 8100.0)
        self.assertTrue(out["should_interrupt_planner"])  # 恢复正常灵敏度
        self.assertFalse(out["fuse_active"])

    def test_counter_cleared_after_cooldown_no_immediate_refuse(self):
        gate = SaccadicGate()
        ad = BBox(800, 50, 120, 90)
        for i in range(3):
            gate.classify_frame([ad], now_ms=i * 400.0)
        gate.is_fuse_active(9000.0)  # 触发复位清空
        again = [gate.classify_frame([ad], now_ms=9000.0 + i * 400.0)["should_interrupt_planner"] for i in range(3)]
        self.assertEqual(again, [True, True, True])  # 计数重学：又是 3 次才再熔断

    def test_sliding_window_budget_not_cumulative_forever(self):
        gate = SaccadicGate()
        ad = BBox(800, 50, 120, 90)
        # 两次中断间隔 > 4s 滑动窗：永不累计到预算
        for i in range(6):
            out = gate.classify_frame([ad], now_ms=i * 5000.0)
            self.assertTrue(out["should_interrupt_planner"])
            self.assertFalse(out["fuse_active"])

    def test_record_interrupt_manual_api(self):
        gate = SaccadicGate(interrupt_budget=3)
        for t in (0.0, 1000.0, 2000.0):
            gate.record_interrupt(t)
        self.assertTrue(gate.is_fuse_active(2500.0))

    def test_custom_budget_and_cooldown(self):
        gate = SaccadicGate(interrupt_budget=2, cooldown_after_fuse_ms=1000)
        ad = BBox(0, 0, 50, 50)
        self.assertTrue(gate.classify_frame([ad], now_ms=0.0)["should_interrupt_planner"])
        out2 = gate.classify_frame([ad], now_ms=100.0)
        self.assertTrue(out2["should_interrupt_planner"])
        self.assertTrue(out2["fuse_active"])
        self.assertFalse(gate.classify_frame([ad], now_ms=200.0)["should_interrupt_planner"])
        self.assertTrue(gate.classify_frame([ad], now_ms=1200.0)["should_interrupt_planner"])

    def test_fused_empty_frame_reports_fuse_active(self):
        gate = SaccadicGate()
        ad = BBox(800, 50, 120, 90)
        for i in range(3):
            gate.classify_frame([ad], now_ms=i * 300.0)
        out = gate.classify_frame([], now_ms=1000.0)
        self.assertFalse(out["should_interrupt_planner"])
        self.assertTrue(out["fuse_active"])


if __name__ == "__main__":
    unittest.main()
