# -*- coding: utf-8 -*-
"""engine.monitor_change_audit 失联窗口诊断专项测试。"""
import unittest

from neurocu.workspace_layout.engine import monitor_change_audit
from neurocu.workspace_layout.geometry import contains
from neurocu.workspace_layout.models import MonitorInfo, WindowInfo

PRIMARY = MonitorInfo("DISPLAY1", [0, 0, 1920, 1080], is_primary=True)
LEFT = MonitorInfo("DELL_U2720Q", [-1920, 0, 1920, 1080])


def win(wid, title, rect, proc="Code.exe", **kw):
    return WindowInfo(window_id=wid, title=title, process_name=proc, rect=rect, **kw)


class TestAudit(unittest.TestCase):
    def test_unplugged_left_secondary_window_diagnosed(self):
        # 任务书专项：副屏 [-1920,0,1920,1080] 移除后，x=-1500 窗口拉回主屏
        ws = [win("w1", "main.py", [-1500, 100, 900, 700])]
        out = monitor_change_audit([PRIMARY], ws)
        self.assertEqual(len(out), 1)
        d = out[0]
        self.assertEqual(d["window_id"], "w1")
        self.assertEqual(d["reason"], "fully_offscreen")
        self.assertEqual(d["monitor_id"], "DISPLAY1")
        self.assertTrue(contains(PRIMARY.work_area, d["suggested_rect"]))

    def test_far_right_offscreen_window_diagnosed(self):
        ws = [win("w1", "a.py", [3000, 100, 900, 700])]
        out = monitor_change_audit([PRIMARY], ws)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["reason"], "fully_offscreen")
        self.assertTrue(contains(PRIMARY.work_area, out[0]["suggested_rect"]))

    def test_negative_y_titlebar_invisible_diagnosed(self):
        # 窗口主体下缘伸进主屏（可见 40px），但标题条完全在屏幕上方外
        ws = [win("w1", "a.py", [100, -560, 800, 600])]
        out = monitor_change_audit([PRIMARY], ws)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["reason"], "titlebar_offscreen")
        self.assertTrue(contains(PRIMARY.work_area, out[0]["suggested_rect"]))

    def test_fully_above_screen_diagnosed_as_fully_offscreen(self):
        ws = [win("w1", "a.py", [100, -100, 800, 80])]
        out = monitor_change_audit([PRIMARY], ws)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["reason"], "fully_offscreen")
        self.assertTrue(contains(PRIMARY.work_area, out[0]["suggested_rect"]))

    def test_partially_visible_titlebar_ok_not_diagnosed(self):
        # 标题条一半在屏内：可以拖拽，不算失联
        ws = [win("w1", "a.py", [100, -16, 800, 600])]
        self.assertEqual(monitor_change_audit([PRIMARY], ws), [])

    def test_healthy_window_not_diagnosed(self):
        ws = [win("w1", "a.py", [100, 100, 800, 600])]
        self.assertEqual(monitor_change_audit([PRIMARY], ws), [])

    def test_window_on_secondary_not_diagnosed_while_online(self):
        ws = [win("w1", "a.py", [-1500, 100, 900, 700])]
        self.assertEqual(monitor_change_audit([PRIMARY, LEFT], ws), [])

    def test_minimized_window_skipped(self):
        ws = [win("w1", "a.py", [-32000, -32000, 160, 28], is_minimized=True)]
        self.assertEqual(monitor_change_audit([PRIMARY], ws), [])

    def test_invisible_window_skipped(self):
        ws = [win("w1", "a.py", [3000, 100, 900, 700], is_visible=False)]
        self.assertEqual(monitor_change_audit([PRIMARY], ws), [])

    def test_tool_window_skipped(self):
        ws = [win("pm", "Program Manager", [3000, 0, 1920, 1080],
                  proc="explorer.exe", class_name="Progman")]
        self.assertEqual(monitor_change_audit([PRIMARY], ws), [])

    def test_oversize_lost_window_shrunk_to_fit(self):
        ws = [win("w1", "a.py", [3000, 100, 2500, 1500])]
        out = monitor_change_audit([PRIMARY], ws)
        self.assertEqual(out[0]["suggested_rect"], [0, 0, 1920, 1080])

    def test_multiple_lost_windows_cascade_no_full_overlap(self):
        ws = [win("w1", "a.py", [3000, 100, 800, 600]),
              win("w2", "b.py", [-1500, 100, 800, 600])]
        out = monitor_change_audit([PRIMARY], ws)
        self.assertEqual(len(out), 2)
        r1, r2 = out[0]["suggested_rect"], out[1]["suggested_rect"]
        self.assertNotEqual(r1[:2], r2[:2])  # 级联偏移，不整窗重叠
        for r in (r1, r2):
            self.assertTrue(contains(PRIMARY.work_area, r))

    def test_no_monitors_all_visible_windows_lost(self):
        ws = [win("w1", "a.py", [100, 100, 800, 600])]
        out = monitor_change_audit([], ws)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["reason"], "fully_offscreen")
        self.assertIsNone(out[0]["suggested_rect"])

    def test_no_primary_flag_falls_to_topology_first(self):
        m1 = MonitorInfo("A", [0, 0, 1920, 1080])
        m2 = MonitorInfo("B", [-1920, 0, 1920, 1080])
        ws = [win("w1", "a.py", [5000, 100, 800, 600])]
        out = monitor_change_audit([m1, m2], ws)
        self.assertEqual(out[0]["monitor_id"], "B")
        self.assertTrue(contains(m2.work_area, out[0]["suggested_rect"]))

    def test_work_area_taskbar_respected(self):
        m = MonitorInfo("DISPLAY1", [0, 0, 1920, 1080], work_area=[0, 0, 1920, 1040],
                        is_primary=True)
        ws = [win("w1", "a.py", [3000, 900, 900, 700])]
        out = monitor_change_audit([m], ws)
        self.assertTrue(contains(m.work_area, out[0]["suggested_rect"]))

    def test_bad_inputs_rejected(self):
        with self.assertRaises(ValueError):
            monitor_change_audit("nope", [])
        with self.assertRaises(ValueError):
            monitor_change_audit([PRIMARY], [{"window_id": "x"}])


if __name__ == "__main__":
    unittest.main()
