"""geometry 与 multimon 的标准库 unittest 测试。"""

import unittest
from dataclasses import FrozenInstanceError

from neurocu.tracking.geometry import Rect
from neurocu.tracking.multimon import (
    Monitor,
    clamp_rect_to_work_area,
    find_monitor_for_point,
    monitor_local_to_screen,
    remap_rect_between_monitors,
    screen_to_monitor_local,
)


class TestRect(unittest.TestCase):
    def test_properties_and_to_list(self):
        r = Rect(10, 20, 30, 40)
        self.assertEqual(r.x2, 40)
        self.assertEqual(r.y2, 60)
        self.assertEqual(r.cx, 25)
        self.assertEqual(r.cy, 40)
        self.assertEqual(r.area, 1200)
        self.assertEqual(r.to_list(), [10, 20, 40, 60])

    def test_contains_includes_edges_and_rejects_outside(self):
        r = Rect(0, 0, 10, 10)
        self.assertTrue(r.contains(0, 0))
        self.assertTrue(r.contains(10, 10))
        self.assertTrue(r.contains(5, 5))
        self.assertFalse(r.contains(-0.1, 5))
        self.assertFalse(r.contains(5, 10.1))

    def test_translate_returns_new_rect(self):
        r = Rect(10, 20, 30, 40)
        moved = r.translate(-5, 2.5)
        self.assertEqual(moved, Rect(5, 22.5, 30, 40))
        self.assertIsNot(moved, r)
        self.assertEqual(r, Rect(10, 20, 30, 40))

    def test_expand_adds_padding_on_all_sides(self):
        r = Rect(10, 20, 30, 40)
        expanded = r.expand(5)
        self.assertEqual(expanded, Rect(5, 15, 40, 50))
        self.assertEqual(r, Rect(10, 20, 30, 40))
        self.assertEqual(r.expand(0), r)

    def test_intersect_overlap_disjoint_and_touching(self):
        a = Rect(0, 0, 10, 10)
        b = Rect(5, 5, 10, 10)
        self.assertEqual(a.intersect(b), Rect(5, 5, 5, 5))
        self.assertEqual(a.intersect(Rect(20, 20, 5, 5)), Rect(0, 0, 0, 0))
        self.assertEqual(a.intersect(Rect(10, 0, 5, 5)).area, 0)

    def test_iou_known_values_and_zero_union(self):
        a = Rect(0, 0, 10, 10)
        self.assertAlmostEqual(a.iou(a), 1.0)
        b = Rect(5, 0, 10, 10)
        self.assertAlmostEqual(a.iou(b), 50.0 / 150.0)
        self.assertEqual(a.iou(Rect(20, 20, 5, 5)), 0.0)
        self.assertEqual(Rect(0, 0, 0, 0).iou(a), 0.0)

    def test_to_list_is_new_list(self):
        r = Rect(1, 2, 3, 4)
        values = r.to_list()
        values.append(999)
        self.assertEqual(r.to_list(), [1, 2, 4, 6])

    def test_rect_is_frozen(self):
        r = Rect(0, 0, 10, 10)
        with self.assertRaises(FrozenInstanceError):
            r.x = 5

    def test_float_and_zero_size_rects(self):
        r = Rect(0.5, -1.5, 2.0, 3.0)
        self.assertAlmostEqual(r.cx, 1.5)
        self.assertAlmostEqual(r.cy, 0.0)
        self.assertEqual(r.area, 6.0)
        self.assertEqual(Rect(0, 0, 0, 0).area, 0)


class TestMonitorMapping(unittest.TestCase):
    def _monitors(self):
        primary = Monitor(0, 0, 0, 1920, 1080, is_primary=True)
        left = Monitor(1, -1920, 100, 1920, 1080)
        top = Monitor(2, 0, -1200, 1920, 1200)
        return primary, left, top

    def test_find_monitor_negative_coordinates_and_gap(self):
        primary, left, top = self._monitors()
        monitors = [primary, left, top]
        self.assertIs(find_monitor_for_point(monitors, -100, 200), left)
        self.assertIsNone(find_monitor_for_point(monitors, -100, 50))
        self.assertIs(find_monitor_for_point(monitors, 500, -50), top)
        self.assertIsNone(find_monitor_for_point(monitors, 3000, 300))
        self.assertIs(find_monitor_for_point(monitors, 100, 100), primary)

    def test_find_monitor_uses_half_open_physical_bounds(self):
        left = Monitor(0, -100, 0, 100, 100)
        primary = Monitor(1, 0, 0, 100, 100, is_primary=True)
        monitors = [left, primary]
        self.assertIs(find_monitor_for_point(monitors, -100, 0), left)
        self.assertIs(find_monitor_for_point(monitors, -0.001, 0), left)
        self.assertIs(find_monitor_for_point(monitors, 0, 0), primary)
        self.assertIs(find_monitor_for_point(monitors, 99.999, 99.999), primary)
        self.assertIsNone(find_monitor_for_point(monitors, 100, 0))
        self.assertIsNone(find_monitor_for_point(monitors, 0, 100))

    def test_find_monitor_empty_and_overlap_first_wins(self):
        self.assertIsNone(find_monitor_for_point([], 0, 0))
        a = Monitor(0, 0, 0, 100, 100)
        b = Monitor(1, 50, 0, 100, 100)
        self.assertIs(find_monitor_for_point([a, b], 75, 50), a)
        self.assertIs(find_monitor_for_point([b, a], 75, 50), b)

    def test_screen_monitor_local_roundtrip_negative_monitor(self):
        mon = Monitor(1, -1920, -200, 1920, 1080)
        rect = Rect(-1800, -150, 400.5, 300.25)
        local = screen_to_monitor_local(rect, mon)
        self.assertEqual(local, Rect(120, 50, 400.5, 300.25))
        back = monitor_local_to_screen(local, mon)
        self.assertEqual(back, rect)
        self.assertEqual(
            (back.x - rect.x, back.y - rect.y, back.w - rect.w, back.h - rect.h),
            (0, 0, 0, 0),
        )

    def test_screen_monitor_local_roundtrip_positive_float_offset(self):
        mon = Monitor(2, 2560, 0, 1920, 1080)
        rect = Rect(2700.5, 100.25, 300.5, 200.25)
        local = screen_to_monitor_local(rect, mon)
        self.assertEqual(local, Rect(140.5, 100.25, 300.5, 200.25))
        self.assertEqual(monitor_local_to_screen(local, mon), rect)

    def test_monitor_local_to_screen_negative_offsets(self):
        mon = Monitor(1, -1920, -1080, 1920, 1080)
        local = Rect(100, 50, 200, 100)
        self.assertEqual(
            monitor_local_to_screen(local, mon), Rect(-1820, -1030, 200, 100)
        )

    def test_remap_full_area_preserves_relative_center_and_size(self):
        src = Monitor(0, 0, 0, 1920, 1080, is_primary=True)
        dst = Monitor(1, 1920, 0, 3840, 2160)
        rect = Rect(460, 290, 1000, 500)
        mapped = remap_rect_between_monitors(rect, src, dst)
        self.assertEqual(mapped, Rect(2840, 580, 2000, 1000))
        self.assertAlmostEqual(mapped.cx, 3840)
        self.assertAlmostEqual(mapped.cy, 1080)

    def test_remap_uses_work_area_when_requested(self):
        src = Monitor(0, 0, 0, 1000, 1000, work_top=100, work_bottom=900)
        dst = Monitor(1, 1000, 0, 500, 1000, work_top=0, work_bottom=1000)
        rect = Rect(0, 100, 200, 160)
        mapped = remap_rect_between_monitors(rect, src, dst, use_work_area=True)
        self.assertEqual(mapped, Rect(1000, 0, 100, 200))

    def test_remap_out_of_bounds_ratio_is_linear_not_clamped(self):
        src = Monitor(0, 0, 0, 1000, 1000)
        dst = Monitor(1, 2000, 0, 500, 500)
        rect = Rect(1200, -100, 200, 200)
        mapped = remap_rect_between_monitors(rect, src, dst)
        self.assertAlmostEqual(mapped.cx, 2650.0)
        self.assertAlmostEqual(mapped.cy, 0.0)
        self.assertAlmostEqual(mapped.w, 100.0)
        self.assertAlmostEqual(mapped.h, 100.0)
        self.assertAlmostEqual(mapped.x, 2600.0)
        self.assertAlmostEqual(mapped.y, -50.0)
        self.assertGreater(mapped.w, 0)
        self.assertGreater(mapped.h, 0)

    def test_remap_zero_or_negative_size_still_positive(self):
        src = Monitor(0, 0, 0, 1000, 1000)
        dst = Monitor(1, 2000, 0, 500, 500)
        for rect in (Rect(0, 0, 0, 0), Rect(-10, -10, -5, -5)):
            mapped = remap_rect_between_monitors(rect, src, dst)
            self.assertGreater(mapped.w, 0)
            self.assertGreater(mapped.h, 0)

    def test_remap_invalid_monitor_area_raises(self):
        bad = Monitor(0, 0, 0, 0, 100)
        good = Monitor(1, 0, 0, 100, 100)
        with self.assertRaises(ValueError):
            remap_rect_between_monitors(Rect(0, 0, 10, 10), bad, good)
        bad_work = Monitor(2, 0, 0, 100, 100, work_top=50, work_bottom=50)
        with self.assertRaises(ValueError):
            remap_rect_between_monitors(
                Rect(0, 0, 10, 10), good, bad_work, use_work_area=True
            )

    def test_clamp_inside_negative_work_area_is_unchanged(self):
        mon = Monitor(1, -1920, -100, 1920, 1080, work_top=-80, work_bottom=900)
        rect = Rect(-1800, 0, 400, 300)
        self.assertEqual(clamp_rect_to_work_area(rect, mon), rect)

    def test_clamp_moves_back_from_right_and_bottom(self):
        mon = Monitor(0, 0, 0, 1000, 800, work_top=40, work_bottom=760)
        rect = Rect(900, 700, 200, 150)
        self.assertEqual(clamp_rect_to_work_area(rect, mon), Rect(800, 610, 200, 150))

    def test_clamp_moves_back_from_left_and_top_negative(self):
        mon = Monitor(1, -1920, -1080, 1920, 1080, work_top=-1040, work_bottom=0)
        rect = Rect(-2000, -1200, 300, 200)
        self.assertEqual(
            clamp_rect_to_work_area(rect, mon), Rect(-1920, -1040, 300, 200)
        )

    def test_clamp_oversized_rect_aligns_top_left_and_keeps_size(self):
        mon = Monitor(0, 100, 50, 800, 600, work_top=80, work_bottom=610)
        rect = Rect(500, 300, 1000, 700)
        self.assertEqual(clamp_rect_to_work_area(rect, mon), Rect(100, 80, 1000, 700))

    def test_clamp_exact_work_area_size_aligns_top_left(self):
        mon = Monitor(0, 100, 50, 800, 600, work_top=80, work_bottom=610)
        rect = Rect(300, 300, 800, 530)
        self.assertEqual(clamp_rect_to_work_area(rect, mon), Rect(100, 80, 800, 530))

    def test_clamp_negative_input_size_never_returns_negative(self):
        mon = Monitor(0, 0, 0, 1000, 800, work_top=0, work_bottom=800)
        clamped = clamp_rect_to_work_area(Rect(50, 50, -10, -20), mon)
        self.assertGreaterEqual(clamped.w, 0)
        self.assertGreaterEqual(clamped.h, 0)
        self.assertEqual(clamped, Rect(50, 50, 0, 0))

    def test_clamp_uses_default_work_bounds_when_none(self):
        mon = Monitor(0, 0, 0, 100, 100)
        self.assertEqual(
            clamp_rect_to_work_area(Rect(95, 95, 20, 20), mon),
            Rect(80, 80, 20, 20),
        )


if __name__ == "__main__":
    unittest.main()
