# -*- coding: utf-8 -*-
"""models.py 单元测试：构造校验、严格类型、序列化往返。"""
import unittest

from neurocu.workspace_layout.models import LayoutProfile, MonitorInfo, SlotSpec, WindowInfo


def make_slot(slot_id="s1", **kw):
    base = dict(
        slot_id=slot_id,
        monitor_match={"by": "primary"},
        rect_ratio=[0, 0, 0.5, 1],
        app_match={"process_names": ["Code.exe"]},
    )
    base.update(kw)
    return SlotSpec(**base)


class TestMonitorInfo(unittest.TestCase):
    def test_defaults_work_area_equals_rect(self):
        m = MonitorInfo("DISPLAY1", [0, 0, 1920, 1080], is_primary=True)
        self.assertEqual(m.work_area, [0, 0, 1920, 1080])
        self.assertEqual(m.dpi_scale, 1.0)

    def test_negative_x_secondary_allowed(self):
        m = MonitorInfo("DELL_U2720Q", [-1920, 0, 1920, 1080])
        self.assertEqual(m.rect[0], -1920)

    def test_work_area_smaller_than_rect(self):
        m = MonitorInfo("DISPLAY1", [0, 0, 1920, 1080], work_area=[0, 0, 1920, 1040])
        self.assertEqual(m.work_area, [0, 0, 1920, 1040])

    def test_rect_wrong_length_rejected(self):
        with self.assertRaises(ValueError):
            MonitorInfo("D", [0, 0, 1920])

    def test_rect_zero_size_rejected(self):
        with self.assertRaises(ValueError):
            MonitorInfo("D", [0, 0, 0, 1080])

    def test_rect_bool_component_rejected(self):
        with self.assertRaises(ValueError):
            MonitorInfo("D", [True, 0, 1920, 1080])

    def test_rect_float_component_rejected(self):
        with self.assertRaises(ValueError):
            MonitorInfo("D", [0.5, 0, 1920, 1080])

    def test_dpi_scale_zero_rejected(self):
        with self.assertRaises(ValueError):
            MonitorInfo("D", [0, 0, 1920, 1080], dpi_scale=0)

    def test_dpi_scale_string_rejected(self):
        with self.assertRaises(ValueError):
            MonitorInfo("D", [0, 0, 1920, 1080], dpi_scale="1.25")

    def test_is_primary_non_bool_rejected(self):
        with self.assertRaises(ValueError):
            MonitorInfo("D", [0, 0, 1920, 1080], is_primary=1)

    def test_dict_roundtrip(self):
        m = MonitorInfo("DELL", [-1920, 0, 1920, 1080], work_area=[-1920, 0, 1920, 1040],
                        is_primary=False, dpi_scale=1.5)
        m2 = MonitorInfo.from_dict(m.to_dict())
        self.assertEqual(m, m2)


class TestWindowInfo(unittest.TestCase):
    def test_defaults(self):
        w = WindowInfo("w1", "main.py", "Code.exe", [100, 100, 900, 700])
        self.assertTrue(w.is_visible)
        self.assertFalse(w.is_minimized)
        self.assertFalse(w.is_maximized)
        self.assertEqual(w.class_name, "")

    def test_flag_non_bool_rejected(self):
        with self.assertRaises(ValueError):
            WindowInfo("w1", "t", "Code.exe", [0, 0, 100, 100], is_minimized="yes")

    def test_empty_window_id_rejected(self):
        with self.assertRaises(ValueError):
            WindowInfo(" ", "t", "Code.exe", [0, 0, 100, 100])

    def test_dict_roundtrip(self):
        w = WindowInfo("w1", "终端", "WindowsTerminal.exe", [-1500, 100, 900, 700],
                       class_name="CASCADIA_HOSTING_WINDOW_CLASS",
                       is_minimized=True, is_maximized=False, is_visible=True)
        self.assertEqual(w, WindowInfo.from_dict(w.to_dict()))


class TestSlotSpec(unittest.TestCase):
    def test_fullscreen_ratio_property(self):
        self.assertTrue(make_slot(rect_ratio=[0, 0, 1, 1]).is_fullscreen_ratio)
        self.assertFalse(make_slot(rect_ratio=[0, 0, 0.5, 1]).is_fullscreen_ratio)

    def test_ratio_out_of_range_rejected(self):
        with self.assertRaises(ValueError):
            make_slot(rect_ratio=[0, 0, 1.2, 1])

    def test_ratio_overflow_sum_rejected(self):
        with self.assertRaises(ValueError):
            make_slot(rect_ratio=[0.6, 0, 0.6, 1])

    def test_ratio_zero_width_rejected(self):
        with self.assertRaises(ValueError):
            make_slot(rect_ratio=[0, 0, 0, 1])

    def test_invalid_title_regex_rejected(self):
        with self.assertRaises(ValueError):
            make_slot(app_match={"process_names": ["Code.exe"], "title_regex": "([unclosed"})

    def test_empty_process_names_rejected(self):
        with self.assertRaises(ValueError):
            make_slot(app_match={"process_names": []})

    def test_monitor_match_bad_by_rejected(self):
        with self.assertRaises(ValueError):
            make_slot(monitor_match={"by": "vibes"})

    def test_monitor_match_negative_index_rejected(self):
        with self.assertRaises(ValueError):
            make_slot(monitor_match={"by": "index", "value": -1})

    def test_monitor_match_bool_index_rejected(self):
        with self.assertRaises(ValueError):
            make_slot(monitor_match={"by": "index", "value": True})

    def test_monitor_id_match_requires_value(self):
        with self.assertRaises(ValueError):
            make_slot(monitor_match={"by": "monitor_id"})


class TestLayoutProfile(unittest.TestCase):
    def test_duplicate_slot_id_rejected(self):
        with self.assertRaises(ValueError):
            LayoutProfile("dup", [make_slot("a"), make_slot("a")])

    def test_empty_name_rejected(self):
        with self.assertRaises(ValueError):
            LayoutProfile("", [])

    def test_non_slot_element_rejected(self):
        with self.assertRaises(ValueError):
            LayoutProfile("p", [{"slot_id": "x"}])

    def test_dict_roundtrip(self):
        p = LayoutProfile("写代码布局", [
            make_slot("code", monitor_match={"by": "monitor_id", "value": "DELL"},
                      rect_ratio=[0, 0, 1, 1],
                      app_match={"process_names": ["Code.exe"], "title_regex": r".*\.py.*"}),
            make_slot("term", monitor_match={"by": "index", "value": 1},
                      rect_ratio=[0.5, 0, 0.5, 1],
                      app_match={"process_names": ["WindowsTerminal.exe"]}),
        ])
        self.assertEqual(p, LayoutProfile.from_dict(p.to_dict()))


if __name__ == "__main__":
    unittest.main()
