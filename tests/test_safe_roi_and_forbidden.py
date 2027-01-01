"""局部 ROI dHash 与禁区框（鼠标 + 键盘焦点双通道）测试。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path


from neurocu.contracts import ActionType, BBox, MotorAction, TargetRef, UIElement
from neurocu.safety import ForbiddenZoneGuard, LocalROIHasher, dhash_region, hamming_distance


def make_canvas(w=64, h=64, base=100) -> bytearray:
    return bytearray([base] * (w * h))


def paint_rect(buf: bytearray, w: int, x1: int, y1: int, x2: int, y2: int, val: int) -> None:
    for y in range(y1, y2):
        for x in range(x1, x2):
            buf[y * w + x] = val


def paint_stripes(buf: bytearray, w: int, x1: int, y1: int, x2: int, y2: int) -> None:
    """在指定区域画强对比竖条纹，制造大量水平差分翻转。"""
    for y in range(y1, y2):
        for x in range(x1, x2):
            buf[y * w + x] = 255 if ((x - x1) // 2) % 2 == 0 else 0


class TestLocalROIHash(unittest.TestCase):
    def setUp(self):
        self.w = self.h = 64
        self.roi = BBox(8, 8, 24, 24)
        self.canvas = make_canvas(self.w, self.h)
        paint_rect(self.canvas, self.w, 8, 8, 32, 32, 180)

    def test_dhash_l_auto_returns_16_hex_chars(self):
        h = dhash_region(bytes(self.canvas), self.w, self.h, self.roi)
        self.assertEqual(len(h), 16)
        self.assertEqual(h, "0" * 16)

    def test_dhash_rgb_auto_mode(self):
        rgb = bytes([100, 150, 200] * (self.w * self.h))
        h = dhash_region(rgb, self.w, self.h, self.roi)
        self.assertEqual(h, "0" * 16)

    def test_explicit_mode_l_and_rgb(self):
        self.assertEqual(dhash_region(bytes(self.canvas), self.w, self.h, self.roi, mode="L"), "0" * 16)
        rgb = bytes([100, 150, 200] * (self.w * self.h))
        self.assertEqual(dhash_region(rgb, self.w, self.h, self.roi, mode="RGB"), "0" * 16)

    def test_invalid_buffer_lengths_raise(self):
        with self.assertRaises(ValueError):
            dhash_region(b"short", self.w, self.h, self.roi)
        with self.assertRaises(ValueError):
            dhash_region(bytes(self.canvas), self.w, self.h, mode="RGB")

    def test_invalid_dimensions_and_mode_raise(self):
        with self.assertRaises(ValueError):
            dhash_region(bytes(self.canvas), 0, self.h, self.roi)
        with self.assertRaises(ValueError):
            dhash_region(bytes(self.canvas), self.w, self.h, self.roi, hash_size=0)
        with self.assertRaises(ValueError):
            dhash_region(bytes(self.canvas), self.w, self.h, self.roi, mode="YUV")

    def test_roi_clipped_to_canvas_and_empty_roi_raises(self):
        clipped = BBox(60, 60, 100, 100)
        self.assertEqual(len(dhash_region(bytes(self.canvas), self.w, self.h, clipped)), 16)
        with self.assertRaises(ValueError):
            dhash_region(bytes(self.canvas), self.w, self.h, BBox(100, 100, 10, 10))

    def test_vertical_gradient_has_zero_horizontal_difference(self):
        buf = make_canvas(self.w, self.h)
        for y in range(self.h):
            paint_rect(buf, self.w, 0, y, self.w, y + 1, y * 4)
        self.assertEqual(dhash_region(bytes(buf), self.w, self.h, self.roi), "0" * 16)

    def test_horizontal_gradient_nonzero(self):
        buf = make_canvas(self.w, self.h)
        paint_stripes(buf, self.w, 0, 0, self.w, self.h)
        self.assertNotEqual(dhash_region(bytes(buf), self.w, self.h, self.roi), "0" * 16)

    def test_remote_clock_pixel_change_leaves_roi_dhash_unchanged(self):
        """核心防整屏哈希被时钟毁掉：屏幕远端右下角改像素，ROI dHash 汉明距离 == 0。"""
        before = dhash_region(bytes(self.canvas), self.w, self.h, self.roi)
        after_buf = bytearray(self.canvas)
        paint_rect(after_buf, self.w, 56, 56, 64, 64, 255)  # 远端时钟跳字
        after = dhash_region(bytes(after_buf), self.w, self.h, self.roi)
        self.assertEqual(hamming_distance(before, after), 0)

    def test_local_roi_tamper_exceeds_max_hamming(self):
        """核心防篡改：目标 ROI 内颜色块布局被改，汉明距离 > 10/64。"""
        before = dhash_region(bytes(self.canvas), self.w, self.h, self.roi)
        tampered = bytearray(self.canvas)
        paint_stripes(tampered, self.w, 9, 9, 31, 31)
        after = dhash_region(bytes(tampered), self.w, self.h, self.roi)
        self.assertGreater(hamming_distance(before, after), 10)

    def test_hamming_distance_cases(self):
        self.assertEqual(hamming_distance("0000000000000000", "0000000000000000"), 0)
        self.assertEqual(hamming_distance("0000000000000000", "0000000000000001"), 1)
        self.assertEqual(hamming_distance("0" * 16, "f" * 16), 64)

    def test_hamming_distance_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            hamming_distance("00", "0000")

    def test_hamming_distance_invalid_hex_raises(self):
        with self.assertRaises(ValueError):
            hamming_distance("zzzz", "0000")

    def test_local_roi_hasher_facade_and_hash_size(self):
        hasher = LocalROIHasher(hash_size=4, max_hamming=2)
        h1 = hasher.hash(bytes(self.canvas), self.w, self.h, self.roi)
        self.assertEqual(len(h1), 4)
        self.assertTrue(hasher.is_same(h1, h1))
        tampered = bytearray(self.canvas)
        paint_stripes(tampered, self.w, 9, 9, 31, 31)
        self.assertFalse(hasher.is_same(h1, hasher.hash(bytes(tampered), self.w, self.h, self.roi)))


class TestForbiddenZoneGuard(unittest.TestCase):
    def setUp(self):
        self.forbidden_box = BBox(100, 100, 200, 60)  # x:100..300, y:100..160
        self.guard = ForbiddenZoneGuard(forbidden_boxes=[self.forbidden_box])

    def test_check_mouse_point_inside_and_outside(self):
        self.assertEqual(self.guard.check_mouse_point(150, 120), (False, "point_in_forbidden_box"))
        self.assertEqual(self.guard.check_mouse_point(10, 10), (True, "ok"))

    def test_check_mouse_point_boundary_inclusive(self):
        for px, py in ((100, 100), (300, 160), (100, 160), (300, 100)):
            with self.subTest(px=px, py=py):
                self.assertEqual(self.guard.check_mouse_point(px, py), (False, "point_in_forbidden_box"))

    def test_check_rect_overlap(self):
        self.assertEqual(self.guard.check_rect(BBox(280, 140, 50, 50)), (False, "rect_in_forbidden_box"))
        self.assertEqual(self.guard.check_rect(BBox(0, 0, 50, 50)), (True, "ok"))

    def test_safe_mouse_but_keyboard_focus_in_forbidden_zone_blocked(self):
        """核心补丁：鼠标在安全处 (10,10)，但当前键盘焦点位于禁区，裸 type_text 必须被拦截。"""
        action = MotorAction(ActionType.TYPE_TEXT, text="abc", x=10.0, y=10.0)
        focus = BBox(110, 110, 80, 30)
        self.assertEqual(self.guard.check_mouse_point(10, 10), (True, "ok"))
        self.assertEqual(
            self.guard.check_action(action, active_focus_rect=focus),
            (False, "focus_in_forbidden_zone"),
        )

    def test_mouse_click_safe_point_allowed_even_if_focus_in_forbidden(self):
        action = MotorAction(ActionType.CLICK, x=10.0, y=10.0)
        self.assertEqual(
            self.guard.check_action(action, active_focus_rect=BBox(110, 110, 80, 30)),
            (True, "ok"),
        )

    def test_drag_end_point_into_forbidden_box_blocked(self):
        action = MotorAction(ActionType.DRAG, x=10.0, y=10.0, to_x=150.0, to_y=120.0)
        self.assertEqual(self.guard.check_action(action), (False, "drag_end_in_forbidden_box"))

    def test_drag_start_point_in_forbidden_box_blocked(self):
        action = MotorAction(ActionType.DRAG, x=150.0, y=120.0, to_x=10.0, to_y=10.0)
        self.assertEqual(self.guard.check_action(action), (False, "point_in_forbidden_box"))

    def test_semantic_index_target_inside_forbidden_box_blocked(self):
        el = UIElement(7, "确认支付", "Button", BBox(120, 110, 60, 30))
        action = MotorAction(ActionType.CLICK, target=TargetRef.by_index(7))
        self.assertEqual(
            self.guard.check_action(action, target_elements=[el]),
            (False, "target_in_forbidden_zone"),
        )

    def test_default_password_aid_patterns_block_typing(self):
        guard = ForbiddenZoneGuard()
        el = UIElement(1, "密码", "Edit", BBox(10, 10, 100, 30), automation_id="PasswordBox1")
        action = MotorAction(ActionType.TYPE_TEXT, target=TargetRef.by_index(1), text="secret")
        self.assertEqual(
            guard.check_action(action, target_elements=[el]),
            (False, "target_forbidden_automation_id"),
        )

    def test_pininput_aid_blocked_by_default(self):
        guard = ForbiddenZoneGuard()
        el = UIElement(2, "PIN", "Edit", BBox(10, 10, 100, 30), automation_id="pininput_main")
        action = MotorAction(ActionType.TYPE_TEXT, target=TargetRef.by_index(2), text="1234")
        self.assertEqual(
            guard.check_action(action, target_elements=[el]),
            (False, "target_forbidden_automation_id"),
        )

    def test_allow_password_typing_disables_default_aid_patterns(self):
        guard = ForbiddenZoneGuard(allow_password_typing=True)
        el = UIElement(1, "密码", "Edit", BBox(10, 10, 100, 30), automation_id="PasswordBox1")
        action = MotorAction(ActionType.TYPE_TEXT, target=TargetRef.by_index(1), text="secret")
        self.assertEqual(guard.check_action(action, target_elements=[el]), (True, "ok"))

    def test_custom_forbidden_name_pattern(self):
        guard = ForbiddenZoneGuard(forbidden_name_patterns=[r"银行卡号"])
        el = UIElement(3, "银行卡号输入框", "Edit", BBox(10, 10, 150, 30))
        action = MotorAction(ActionType.TYPE_TEXT, target=TargetRef.by_index(3), text="6222")
        self.assertEqual(
            guard.check_action(action, target_elements=[el]),
            (False, "target_forbidden_name"),
        )

    def test_press_key_with_forbidden_target_blocked(self):
        guard = ForbiddenZoneGuard()
        el = UIElement(4, "PIN", "Edit", BBox(10, 10, 100, 30), automation_id="pininput")
        action = MotorAction(ActionType.PRESS_KEY, target=TargetRef.by_automation_id("pininput"), text="Enter")
        self.assertEqual(
            guard.check_action(action, target_elements=[el]),
            (False, "target_forbidden_automation_id"),
        )

    def test_bare_typing_without_focus_info_conservative_policy(self):
        """配置禁区但无焦点矩形 → 保守 needs_approval 提示（默认策略）。"""
        action = MotorAction(ActionType.TYPE_TEXT, text="abc")
        self.assertEqual(
            self.guard.check_action(action),
            (False, "focus_unknown_conservative_approval"),
        )

    def test_require_focus_when_unknown_false_allows_bare_typing(self):
        guard = ForbiddenZoneGuard(
            forbidden_boxes=[self.forbidden_box], require_focus_when_unknown=False
        )
        self.assertEqual(guard.check_action(MotorAction(ActionType.TYPE_TEXT, text="abc")), (True, "ok"))

    def test_target_by_automation_id_resolves_element(self):
        el = UIElement(9, "安全按钮", "Button", BBox(10, 10, 60, 30), automation_id="safe_btn")
        action = MotorAction(ActionType.CLICK, target=TargetRef.by_automation_id("safe_btn"))
        self.assertEqual(self.guard.check_action(action, target_elements=[el]), (True, "ok"))


if __name__ == "__main__":
    unittest.main()
