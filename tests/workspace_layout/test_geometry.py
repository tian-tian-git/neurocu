# -*- coding: utf-8 -*-
"""geometry.py 单元测试：负坐标换算、钳制防越界、容差比较。"""
import unittest

from neurocu.workspace_layout.geometry import (
    center_of,
    clamp_to_work_area,
    contains,
    distance_between_centers,
    intersect_area,
    intersect_rect,
    ratio_rect,
    rect_area,
    rects_within_tolerance,
)

PRIMARY = [0, 0, 1920, 1080]
LEFT = [-1920, 0, 1920, 1080]  # 副屏在主屏左侧（负 x）


class TestBasic(unittest.TestCase):
    def test_rect_area(self):
        self.assertEqual(rect_area([0, 0, 100, 50]), 5000)

    def test_rect_area_negative_size_zero(self):
        self.assertEqual(rect_area([0, 0, -100, 50]), 0)

    def test_intersect_area_overlap(self):
        self.assertEqual(intersect_area([0, 0, 100, 100], [50, 50, 100, 100]), 2500)

    def test_intersect_area_disjoint_zero(self):
        self.assertEqual(intersect_area([0, 0, 100, 100], [200, 200, 50, 50]), 0)

    def test_intersect_area_touching_edge_zero(self):
        self.assertEqual(intersect_area([0, 0, 100, 100], [100, 0, 100, 100]), 0)

    def test_intersect_area_negative_coords(self):
        self.assertEqual(intersect_area([-1920, 0, 1920, 1080], [-1000, 100, 800, 600]), 480000)

    def test_intersect_rect_none_when_disjoint(self):
        self.assertIsNone(intersect_rect([0, 0, 10, 10], [20, 20, 10, 10]))

    def test_center_of(self):
        self.assertEqual(center_of([100, 200, 400, 300]), (300.0, 350.0))

    def test_center_of_negative(self):
        self.assertEqual(center_of(LEFT), (-960.0, 540.0))

    def test_contains_true_false(self):
        self.assertTrue(contains(PRIMARY, [10, 10, 100, 100]))
        self.assertFalse(contains(PRIMARY, [-10, 10, 100, 100]))

    def test_distance_between_centers(self):
        self.assertAlmostEqual(distance_between_centers([0, 0, 100, 100], [300, 400, 100, 100]), 500.0)

    def test_bad_rect_rejected(self):
        with self.assertRaises(ValueError):
            rect_area([0, 0, 10])

    def test_bool_component_rejected(self):
        with self.assertRaises(ValueError):
            rect_area([0, 0, True, 10])


class TestRatioRect(unittest.TestCase):
    def test_left_half(self):
        self.assertEqual(ratio_rect(PRIMARY, [0, 0, 0.5, 1]), [0, 0, 960, 1080])

    def test_right_half(self):
        self.assertEqual(ratio_rect(PRIMARY, [0.5, 0, 0.5, 1]), [960, 0, 960, 1080])

    def test_fullscreen(self):
        self.assertEqual(ratio_rect(PRIMARY, [0, 0, 1, 1]), PRIMARY)

    def test_negative_x_left_half(self):
        self.assertEqual(ratio_rect(LEFT, [0, 0, 0.5, 1]), [-1920, 0, 960, 1080])

    def test_negative_x_right_half(self):
        self.assertEqual(ratio_rect(LEFT, [0.5, 0, 0.5, 1]), [-960, 0, 960, 1080])

    def test_center_float_window(self):
        self.assertEqual(ratio_rect(PRIMARY, [0.2, 0.15, 0.6, 0.7]), [384, 162, 1152, 756])

    def test_odd_size_rounding_stays_inside(self):
        wa = [0, 0, 1921, 1081]
        r = ratio_rect(wa, [0.5, 0, 0.5, 1])
        self.assertTrue(contains(wa, r))
        self.assertEqual(r[2] + ratio_rect(wa, [0, 0, 0.5, 1])[2], 1921)

    def test_negative_work_area_with_taskbar(self):
        wa = [-1920, 0, 1920, 1040]
        self.assertEqual(ratio_rect(wa, [0, 0, 1, 1]), wa)

    def test_ratio_out_of_bounds_rejected(self):
        with self.assertRaises(ValueError):
            ratio_rect(PRIMARY, [0, 0, 0, 1])


class TestClamp(unittest.TestCase):
    def test_already_inside_unchanged(self):
        r = [100, 100, 800, 600]
        self.assertEqual(clamp_to_work_area(r, PRIMARY), r)

    def test_fully_right_offscreen_pulled_back(self):
        # 拔掉外屏后残留 x=3000，主屏只有 1920 宽
        out = clamp_to_work_area([3000, 100, 900, 700], PRIMARY)
        self.assertTrue(contains(PRIMARY, out))
        self.assertEqual(out[2:], [900, 700])  # 保持原尺寸

    def test_fully_left_offscreen_pulled_back(self):
        # 副屏 [-1920,0,...] 移除后残留 x=-1500 的窗口
        out = clamp_to_work_area([-1500, 100, 900, 700], PRIMARY)
        self.assertTrue(contains(PRIMARY, out))
        self.assertEqual(out, [0, 100, 900, 700])

    def test_oversize_window_shrunk_to_work_area(self):
        out = clamp_to_work_area([-100, -100, 3000, 2000], PRIMARY)
        self.assertEqual(out, PRIMARY)

    def test_partial_overflow_shifted_inside(self):
        out = clamp_to_work_area([1700, 900, 800, 600], PRIMARY)
        self.assertTrue(contains(PRIMARY, out))
        self.assertEqual(out[2:], [800, 600])

    def test_negative_y_titlebar_pulled_back(self):
        out = clamp_to_work_area([100, -500, 800, 600], PRIMARY)
        self.assertTrue(contains(PRIMARY, out))
        self.assertEqual(out[1], 0)

    def test_thin_sliver_visible_pulled_fully_back(self):
        # 只露 20px 宽 < min_visible_w=160，视为不可操作，完整拉回
        out = clamp_to_work_area([1900, 100, 800, 600], PRIMARY, min_visible_w=160, min_visible_h=80)
        self.assertTrue(contains(PRIMARY, out))

    def test_clamp_into_negative_work_area(self):
        out = clamp_to_work_area([500, 100, 900, 700], LEFT)
        self.assertTrue(contains(LEFT, out))
        self.assertEqual(out, [-900, 100, 900, 700])

    def test_exact_fit_unchanged(self):
        self.assertEqual(clamp_to_work_area(PRIMARY, PRIMARY), PRIMARY)


class TestTolerance(unittest.TestCase):
    def test_within_3px_true(self):
        self.assertTrue(rects_within_tolerance([100, 100, 800, 600], [102, 103, 799, 598], 3))

    def test_beyond_3px_false(self):
        self.assertFalse(rects_within_tolerance([100, 100, 800, 600], [104, 100, 800, 600], 3))

    def test_size_diff_counts(self):
        self.assertFalse(rects_within_tolerance([0, 0, 800, 600], [0, 0, 810, 600], 3))

    def test_zero_tolerance_exact_only(self):
        self.assertTrue(rects_within_tolerance([5, 5, 10, 10], [5, 5, 10, 10], 0))
        self.assertFalse(rects_within_tolerance([5, 5, 10, 10], [6, 5, 10, 10], 0))

    def test_negative_tolerance_rejected(self):
        with self.assertRaises(ValueError):
            rects_within_tolerance([0, 0, 1, 1], [0, 0, 1, 1], -1)

    def test_bool_tolerance_rejected(self):
        with self.assertRaises(ValueError):
            rects_within_tolerance([0, 0, 1, 1], [0, 0, 1, 1], True)


if __name__ == "__main__":
    unittest.main()
