# -*- coding: utf-8 -*-
"""engine.WorkspaceOrchestrator.plan 单元测试。

全部使用纯内存模拟窗口与显示器几何数据，不触碰真实系统。
"""
import unittest

from neurocu.workspace_layout.engine import WorkspaceOrchestrator, is_tool_window
from neurocu.workspace_layout.geometry import contains, intersect_area
from neurocu.workspace_layout.models import LayoutProfile, MonitorInfo, SlotSpec, WindowInfo

PRIMARY = MonitorInfo("DISPLAY1", [0, 0, 1920, 1080], is_primary=True)
SECONDARY_LEFT = MonitorInfo("DELL_U2720Q", [-1920, 0, 1920, 1080])


def slot(slot_id, monitor_match, ratio, process_names, title_regex=None):
    app = {"process_names": process_names}
    if title_regex is not None:
        app["title_regex"] = title_regex
    return SlotSpec(slot_id=slot_id, monitor_match=monitor_match,
                    rect_ratio=ratio, app_match=app)


def win(wid, title, proc, rect, **kw):
    return WindowInfo(window_id=wid, title=title, process_name=proc, rect=rect, **kw)


def moves(result):
    return [a for a in result["actions"] if a["op"] == "move"]


def ops_for(result, wid):
    return [a["op"] for a in result["actions"] if a["window_id"] == wid]


def assignment_of(result, slot_id):
    return next(a for a in result["slot_assignments"] if a["slot_id"] == slot_id)


class TestBasicPlan(unittest.TestCase):
    def setUp(self):
        self.orch = WorkspaceOrchestrator()

    def test_left_half_on_negative_secondary(self):
        p = LayoutProfile("双屏", [slot("code", {"by": "monitor_id", "value": "DELL_U2720Q"},
                                      [0, 0, 0.5, 1], ["Code.exe"])])
        r = self.orch.plan(p, [PRIMARY, SECONDARY_LEFT],
                           [win("w1", "main.py", "Code.exe", [100, 100, 900, 700])])
        self.assertTrue(r["ok"])
        a = assignment_of(r, "code")
        self.assertEqual(a["target_rect"], [-1920, 0, 960, 1080])
        self.assertEqual(a["monitor_id"], "DELL_U2720Q")
        self.assertFalse(a["fallback_monitor"])
        self.assertFalse(a["monitor_fallback"])

    def test_right_half_on_primary(self):
        p = LayoutProfile("p", [slot("term", {"by": "primary"}, [0.5, 0, 0.5, 1],
                                     ["WindowsTerminal.exe"])])
        r = self.orch.plan(p, [PRIMARY],
                           [win("w1", "终端", "WindowsTerminal.exe", [10, 10, 800, 600])])
        self.assertEqual(moves(r)[0]["target_rect"], [960, 0, 960, 1080])

    def test_move_action_shape(self):
        p = LayoutProfile("p", [slot("s", {"by": "primary"}, [0, 0, 0.5, 1], ["Code.exe"])])
        r = self.orch.plan(p, [PRIMARY], [win("w1", "a.py", "Code.exe", [500, 500, 400, 300])])
        m = moves(r)[0]
        self.assertEqual(set(m), {"op", "window_id", "target_rect", "monitor_id"})
        self.assertEqual(m["monitor_id"], "DISPLAY1")

    def test_result_schema_keys(self):
        p = LayoutProfile("p", [])
        r = self.orch.plan(p, [PRIMARY], [])
        self.assertEqual(set(r), {"ok", "actions", "slot_assignments", "unassigned_slots",
                                  "untouched_windows", "warnings"})

    def test_no_monitors_not_ok(self):
        p = LayoutProfile("p", [slot("s", {"by": "primary"}, [0, 0, 1, 1], ["Code.exe"])])
        r = self.orch.plan(p, [], [win("w1", "a", "Code.exe", [0, 0, 800, 600])])
        self.assertFalse(r["ok"])
        self.assertEqual(r["actions"], [])
        self.assertEqual(r["unassigned_slots"][0]["slot_id"], "s")

    def test_empty_profile_all_untouched(self):
        ws = [win("w1", "a", "Code.exe", [0, 0, 800, 600]),
              win("w2", "b", "chrome.exe", [100, 100, 800, 600])]
        r = self.orch.plan(LayoutProfile("empty", []), [PRIMARY], ws)
        self.assertTrue(r["ok"])
        self.assertEqual(r["actions"], [])
        self.assertEqual(r["untouched_windows"], ["w1", "w2"])

    def test_slot_without_matching_window_unassigned(self):
        p = LayoutProfile("p", [slot("s", {"by": "primary"}, [0, 0, 1, 1], ["Code.exe"])])
        r = self.orch.plan(p, [PRIMARY], [win("w1", "微信", "WeChat.exe", [0, 0, 800, 600])])
        self.assertEqual(r["unassigned_slots"], [{"slot_id": "s", "reason": "无匹配窗口"}])
        self.assertEqual(r["untouched_windows"], ["w1"])
        self.assertEqual(r["actions"], [])

    def test_deterministic_same_input_same_output(self):
        p = LayoutProfile("p", [slot("s", {"by": "primary"}, [0, 0, 0.5, 1], ["Code.exe"])])
        ws = [win("w1", "a.py", "Code.exe", [500, 500, 400, 300])]
        self.assertEqual(self.orch.plan(p, [PRIMARY], ws), self.orch.plan(p, [PRIMARY], ws))

    def test_process_name_case_insensitive(self):
        p = LayoutProfile("p", [slot("s", {"by": "primary"}, [0, 0, 0.5, 1], ["code.exe"])])
        r = self.orch.plan(p, [PRIMARY], [win("w1", "a.py", "CODE.EXE", [500, 500, 400, 300])])
        self.assertEqual(assignment_of(r, "s")["window_id"], "w1")


class TestFiltering(unittest.TestCase):
    def setUp(self):
        self.orch = WorkspaceOrchestrator()
        self.p = LayoutProfile("p", [slot("s", {"by": "primary"}, [0, 0, 0.5, 1], ["Code.exe"])])

    def test_invisible_window_filtered(self):
        ws = [win("ghost", "a.py", "Code.exe", [0, 0, 800, 600], is_visible=False),
              win("real", "b.py", "Code.exe", [500, 500, 400, 300])]
        r = self.orch.plan(self.p, [PRIMARY], ws)
        self.assertEqual(assignment_of(r, "s")["window_id"], "real")
        self.assertNotIn("ghost", r["untouched_windows"])
        self.assertTrue(any("ghost" in w for w in r["warnings"]))

    def test_program_manager_filtered(self):
        ws = [win("pm", "Program Manager", "explorer.exe", [0, 0, 1920, 1080],
                  class_name="Progman"),
              win("real", "b.py", "Code.exe", [500, 500, 400, 300])]
        r = self.orch.plan(self.p, [PRIMARY], ws)
        self.assertEqual(assignment_of(r, "s")["window_id"], "real")
        self.assertTrue(all(a["window_id"] != "pm" for a in r["actions"]))

    def test_is_tool_window_variants(self):
        self.assertTrue(is_tool_window(win("t1", "", "dwm.exe", [0, 0, 10, 10])))
        self.assertTrue(is_tool_window(win("t2", "x", "explorer.exe", [0, 0, 10, 10],
                                           class_name="Shell_TrayWnd")))
        self.assertFalse(is_tool_window(win("t3", "a.py", "Code.exe", [0, 0, 10, 10])))


class TestMonitorFallback(unittest.TestCase):
    def setUp(self):
        self.orch = WorkspaceOrchestrator()

    def test_offline_monitor_falls_back_to_primary(self):
        p = LayoutProfile("p", [slot("code", {"by": "monitor_id", "value": "DELL_U2720Q"},
                                     [0, 0, 1, 1], ["Code.exe"])])
        # 拔掉副屏后窗口残留在 x=-1500
        ws = [win("w1", "main.py", "Code.exe", [-1500, 100, 900, 700])]
        r = self.orch.plan(p, [PRIMARY], ws)
        a = assignment_of(r, "code")
        self.assertTrue(a["fallback_monitor"])
        self.assertTrue(a["monitor_fallback"])
        self.assertEqual(a["monitor_id"], "DISPLAY1")
        self.assertTrue(contains(PRIMARY.work_area, a["target_rect"]))
        self.assertTrue(any("不在线" in w for w in r["warnings"]))

    def test_index_out_of_range_falls_back(self):
        p = LayoutProfile("p", [slot("s", {"by": "index", "value": 2},
                                     [0, 0, 0.5, 1], ["Code.exe"])])
        r = self.orch.plan(p, [PRIMARY, SECONDARY_LEFT],
                           [win("w1", "a.py", "Code.exe", [10, 10, 800, 600])])
        a = assignment_of(r, "s")
        self.assertTrue(a["fallback_monitor"])
        self.assertEqual(a["monitor_id"], "DISPLAY1")

    def test_index_topology_left_to_right(self):
        p = LayoutProfile("p", [slot("s", {"by": "index", "value": 0},
                                     [0, 0, 1, 1], ["Code.exe"])])
        r = self.orch.plan(p, [PRIMARY, SECONDARY_LEFT],
                           [win("w1", "a.py", "Code.exe", [10, 10, 800, 600])])
        a = assignment_of(r, "s")
        self.assertEqual(a["monitor_id"], "DELL_U2720Q")  # 负 x 副屏拓扑排第 0
        self.assertFalse(a["fallback_monitor"])

    def test_primary_match_without_primary_flag_uses_topology(self):
        m1 = MonitorInfo("A", [0, 0, 1920, 1080])
        m2 = MonitorInfo("B", [-1920, 0, 1920, 1080])
        p = LayoutProfile("p", [slot("s", {"by": "primary"}, [0, 0, 1, 1], ["Code.exe"])])
        r = self.orch.plan(p, [m1, m2], [win("w1", "a.py", "Code.exe", [10, 10, 800, 600])])
        a = assignment_of(r, "s")
        self.assertTrue(a["fallback_monitor"])
        self.assertEqual(a["monitor_id"], "B")

    def test_online_monitor_id_no_fallback(self):
        p = LayoutProfile("p", [slot("s", {"by": "monitor_id", "value": "DELL_U2720Q"},
                                     [0, 0, 1, 1], ["Code.exe"])])
        r = self.orch.plan(p, [PRIMARY, SECONDARY_LEFT],
                           [win("w1", "a.py", "Code.exe", [10, 10, 800, 600])])
        self.assertFalse(assignment_of(r, "s")["fallback_monitor"])


class TestReflow(unittest.TestCase):
    """拔掉副屏后槽位级联收拢回主屏：不越界、不重叠。"""

    def setUp(self):
        self.orch = WorkspaceOrchestrator()

    def _unplugged_profile(self):
        return LayoutProfile("双屏写码", [
            slot("chat", {"by": "primary"}, [0, 0, 0.5, 1], ["WeChat.exe"]),
            slot("code", {"by": "monitor_id", "value": "DELL_U2720Q"}, [0, 0, 1, 1], ["Code.exe"]),
            slot("doc", {"by": "monitor_id", "value": "DELL_U2720Q"}, [0, 0, 1, 1], ["chrome.exe"]),
        ])

    def _windows(self):
        return [
            win("wechat", "微信", "WeChat.exe", [0, 0, 960, 1080]),
            win("code", "main.py", "Code.exe", [-1920, 0, 1920, 1080]),
            win("doc", "文档 - Chrome", "chrome.exe", [-1500, 100, 1200, 800]),
        ]

    def test_all_targets_inside_primary_after_unplug(self):
        r = self.orch.plan(self._unplugged_profile(), [PRIMARY], self._windows())
        self.assertTrue(r["ok"])
        for a in r["slot_assignments"]:
            self.assertTrue(contains(PRIMARY.work_area, a["target_rect"]),
                            f"{a['slot_id']} 越界: {a['target_rect']}")

    def test_no_overlap_between_targets_after_unplug(self):
        r = self.orch.plan(self._unplugged_profile(), [PRIMARY], self._windows())
        rects = [a["target_rect"] for a in r["slot_assignments"]]
        for i in range(len(rects)):
            for j in range(i + 1, len(rects)):
                self.assertEqual(intersect_area(rects[i], rects[j]), 0,
                                 f"目标重叠: {rects[i]} vs {rects[j]}")

    def test_fallback_slots_flagged_and_warned(self):
        r = self.orch.plan(self._unplugged_profile(), [PRIMARY], self._windows())
        self.assertFalse(assignment_of(r, "chat")["fallback_monitor"])
        self.assertTrue(assignment_of(r, "code")["fallback_monitor"])
        self.assertTrue(assignment_of(r, "doc")["fallback_monitor"])
        self.assertTrue(any("reflow" in w for w in r["warnings"]))

    def test_single_fallback_shrinks_into_free_half(self):
        p = LayoutProfile("p", [
            slot("chat", {"by": "primary"}, [0, 0, 0.5, 1], ["WeChat.exe"]),
            slot("code", {"by": "monitor_id", "value": "DELL_U2720Q"}, [0, 0, 1, 1], ["Code.exe"]),
        ])
        ws = [win("wechat", "微信", "WeChat.exe", [0, 0, 960, 1080]),
              win("code", "main.py", "Code.exe", [-1920, 0, 1920, 1080])]
        r = self.orch.plan(p, [PRIMARY], ws)
        self.assertEqual(assignment_of(r, "code")["target_rect"], [960, 0, 960, 1080])

    def test_non_conflicting_fallback_keeps_ratio_position(self):
        # 副屏右半屏槽回退主屏右半屏，主屏左半屏已被占：右半屏空闲则原位落位
        p = LayoutProfile("p", [
            slot("chat", {"by": "primary"}, [0, 0, 0.5, 1], ["WeChat.exe"]),
            slot("term", {"by": "monitor_id", "value": "DELL_U2720Q"}, [0.5, 0, 0.5, 1],
                 ["WindowsTerminal.exe"]),
        ])
        ws = [win("wechat", "微信", "WeChat.exe", [0, 0, 960, 1080]),
              win("term", "终端", "WindowsTerminal.exe", [-900, 100, 800, 600])]
        r = self.orch.plan(p, [PRIMARY], ws)
        a = assignment_of(r, "term")
        self.assertTrue(a["fallback_monitor"])
        self.assertEqual(a["target_rect"], [960, 0, 960, 1080])


class TestMultiInstanceMatching(unittest.TestCase):
    def setUp(self):
        self.orch = WorkspaceOrchestrator()

    def test_title_regex_routes_windows_to_correct_slots(self):
        # 2 个 VSCode 窗口：main.py 去左屏写码槽（即使它当前离右槽更近）
        p = LayoutProfile("p", [
            slot("code", {"by": "primary"}, [0, 0, 0.5, 1], ["Code.exe"], r"\.py|Python"),
            slot("term", {"by": "primary"}, [0.5, 0, 0.5, 1], ["Code.exe"], r"终端"),
        ])
        ws = [win("w_py", "main.py - VSCode", "Code.exe", [1500, 100, 400, 300]),
              win("w_term", "终端 - VSCode", "Code.exe", [100, 100, 400, 300])]
        r = self.orch.plan(p, [PRIMARY], ws)
        self.assertEqual(assignment_of(r, "code")["window_id"], "w_py")
        self.assertEqual(assignment_of(r, "term")["window_id"], "w_term")

    def test_regex_slot_beats_generic_slot_for_matching_window(self):
        # 槽 A 有正则、槽 B 无正则：标题命中的窗口优先给 A，哪怕它离 B 更近
        p = LayoutProfile("p", [
            slot("code", {"by": "primary"}, [0, 0, 0.5, 1], ["Code.exe"], r"\.py"),
            slot("misc", {"by": "primary"}, [0.5, 0, 0.5, 1], ["Code.exe"]),
        ])
        ws = [win("w_py", "main.py", "Code.exe", [1500, 100, 400, 300]),
              win("w_txt", "notes.txt", "Code.exe", [100, 100, 400, 300])]
        r = self.orch.plan(p, [PRIMARY], ws)
        self.assertEqual(assignment_of(r, "code")["window_id"], "w_py")
        self.assertEqual(assignment_of(r, "misc")["window_id"], "w_txt")

    def test_distance_breaks_tie_between_generic_slots(self):
        p = LayoutProfile("p", [
            slot("left", {"by": "primary"}, [0, 0, 0.5, 1], ["chrome.exe"]),
            slot("right", {"by": "primary"}, [0.5, 0, 0.5, 1], ["chrome.exe"]),
            slot("float", {"by": "primary"}, [0.2, 0.15, 0.6, 0.7], ["chrome.exe"]),
        ])
        ws = [win("c_right", "购物", "chrome.exe", [1500, 100, 400, 300]),
              win("c_left", "新闻", "chrome.exe", [100, 100, 400, 300]),
              win("c_mid", "文档", "chrome.exe", [700, 300, 500, 400])]
        r = self.orch.plan(p, [PRIMARY], ws)
        self.assertEqual(assignment_of(r, "left")["window_id"], "c_left")
        self.assertEqual(assignment_of(r, "right")["window_id"], "c_right")
        self.assertEqual(assignment_of(r, "float")["window_id"], "c_mid")

    def test_wechat_never_put_into_vscode_slot(self):
        p = LayoutProfile("p", [slot("code", {"by": "primary"}, [0, 0, 0.5, 1], ["Code.exe"])])
        ws = [win("wechat", "微信", "WeChat.exe", [0, 0, 960, 1080])]
        r = self.orch.plan(p, [PRIMARY], ws)
        self.assertEqual(r["slot_assignments"], [])
        self.assertEqual(r["untouched_windows"], ["wechat"])
        self.assertEqual(r["actions"], [])

    def test_unmatched_window_default_untouched_even_if_blocking(self):
        p = LayoutProfile("p", [slot("code", {"by": "primary"}, [0, 0, 0.5, 1], ["Code.exe"])])
        ws = [win("code", "main.py", "Code.exe", [1500, 100, 400, 300]),
              win("wechat", "微信", "WeChat.exe", [0, 0, 960, 1080])]  # 正好挡住目标
        r = self.orch.plan(p, [PRIMARY], ws)
        self.assertIn("wechat", r["untouched_windows"])
        self.assertTrue(all(a["window_id"] != "wechat" for a in r["actions"]))

    def test_reflow_free_space_policy_moves_blocker(self):
        p = LayoutProfile("p", [slot("code", {"by": "primary"}, [0, 0, 0.5, 1], ["Code.exe"])])
        ws = [win("code", "main.py", "Code.exe", [1500, 100, 400, 300]),
              win("wechat", "微信", "WeChat.exe", [0, 0, 960, 1080])]
        r = self.orch.plan(p, [PRIMARY], ws, unmatched_policy="reflow_free_space")
        self.assertNotIn("wechat", r["untouched_windows"])
        wechat_moves = [a for a in moves(r) if a["window_id"] == "wechat"]
        self.assertEqual(len(wechat_moves), 1)
        self.assertEqual(wechat_moves[0]["target_rect"], [960, 0, 960, 1080])
        code_target = assignment_of(r, "code")["target_rect"]
        self.assertEqual(intersect_area(wechat_moves[0]["target_rect"], code_target), 0)

    def test_one_window_not_assigned_to_two_slots(self):
        p = LayoutProfile("p", [
            slot("a", {"by": "primary"}, [0, 0, 0.5, 1], ["Code.exe"]),
            slot("b", {"by": "primary"}, [0.5, 0, 0.5, 1], ["Code.exe"]),
        ])
        r = self.orch.plan(p, [PRIMARY], [win("only", "main.py", "Code.exe", [100, 100, 400, 300])])
        assigned = [a["window_id"] for a in r["slot_assignments"]]
        self.assertEqual(len(assigned), len(set(assigned)))
        self.assertEqual(len(r["slot_assignments"]), 1)
        self.assertEqual(len(r["unassigned_slots"]), 1)


class TestActionSequencing(unittest.TestCase):
    def setUp(self):
        self.orch = WorkspaceOrchestrator()
        self.half = LayoutProfile("p", [slot("s", {"by": "primary"}, [0, 0, 0.5, 1], ["Code.exe"])])
        self.full = LayoutProfile("p", [slot("s", {"by": "primary"}, [0, 0, 1, 1], ["Code.exe"])])

    def test_maximized_to_half_slot_unmaximize_first(self):
        ws = [win("w1", "main.py", "Code.exe", [0, 0, 1920, 1080], is_maximized=True)]
        r = self.orch.plan(self.half, [PRIMARY], ws)
        self.assertEqual(ops_for(r, "w1"), ["unmaximize", "move"])

    def test_maximized_to_fullscreen_no_unmaximize(self):
        ws = [win("w1", "main.py", "Code.exe", [0, 0, 1920, 1080], is_maximized=True)]
        r = self.orch.plan(self.full, [PRIMARY], ws)
        self.assertNotIn("unmaximize", ops_for(r, "w1"))
        self.assertIn("move", ops_for(r, "w1"))

    def test_minimized_restore_first(self):
        ws = [win("w1", "main.py", "Code.exe", [-32000, -32000, 160, 28], is_minimized=True)]
        r = self.orch.plan(self.half, [PRIMARY], ws)
        self.assertEqual(ops_for(r, "w1"), ["restore", "move"])

    def test_minimized_and_maximized_restore_then_unmaximize_then_move(self):
        ws = [win("w1", "main.py", "Code.exe", [-32000, -32000, 160, 28],
                  is_minimized=True, is_maximized=True)]
        r = self.orch.plan(self.half, [PRIMARY], ws)
        self.assertEqual(ops_for(r, "w1"), ["restore", "unmaximize", "move"])

    def test_normal_window_only_move(self):
        ws = [win("w1", "main.py", "Code.exe", [500, 500, 400, 300])]
        r = self.orch.plan(self.half, [PRIMARY], ws)
        self.assertEqual(ops_for(r, "w1"), ["move"])

    def test_in_place_window_skipped(self):
        ws = [win("w1", "main.py", "Code.exe", [0, 0, 960, 1080])]
        r = self.orch.plan(self.half, [PRIMARY], ws)
        self.assertEqual(r["actions"], [])
        self.assertEqual(assignment_of(r, "s")["window_id"], "w1")
        self.assertTrue(any("跳过" in w for w in r["warnings"]))

    def test_within_3px_skipped(self):
        ws = [win("w1", "main.py", "Code.exe", [2, 3, 959, 1078])]
        r = self.orch.plan(self.half, [PRIMARY], ws, move_tolerance_px=3)
        self.assertEqual(moves(r), [])

    def test_beyond_3px_moved(self):
        ws = [win("w1", "main.py", "Code.exe", [4, 0, 960, 1080])]
        r = self.orch.plan(self.half, [PRIMARY], ws, move_tolerance_px=3)
        self.assertEqual(len(moves(r)), 1)

    def test_zero_tolerance_requires_exact(self):
        ws = [win("w1", "main.py", "Code.exe", [1, 0, 960, 1080])]
        r = self.orch.plan(self.half, [PRIMARY], ws, move_tolerance_px=0)
        self.assertEqual(len(moves(r)), 1)

    def test_minimized_in_place_still_restored(self):
        # 坐标恰好等于目标但最小化：不能跳过，必须先 restore
        ws = [win("w1", "main.py", "Code.exe", [0, 0, 960, 1080], is_minimized=True)]
        r = self.orch.plan(self.half, [PRIMARY], ws)
        self.assertEqual(ops_for(r, "w1"), ["restore", "move"])

    def test_position_only_mode_keeps_size(self):
        ws = [win("w1", "main.py", "Code.exe", [100, 100, 700, 500])]
        r = self.orch.plan(self.half, [PRIMARY], ws, move_mode="position_only")
        self.assertEqual(moves(r)[0]["target_rect"], [0, 0, 700, 500])

    def test_position_and_size_mode_default(self):
        ws = [win("w1", "main.py", "Code.exe", [100, 100, 700, 500])]
        r = self.orch.plan(self.half, [PRIMARY], ws)
        self.assertEqual(moves(r)[0]["target_rect"], [0, 0, 960, 1080])


class TestInputValidation(unittest.TestCase):
    def setUp(self):
        self.orch = WorkspaceOrchestrator()
        self.p = LayoutProfile("p", [])

    def test_bad_profile_type(self):
        with self.assertRaises(ValueError):
            self.orch.plan({"name": "x"}, [PRIMARY], [])

    def test_bad_monitor_element(self):
        with self.assertRaises(ValueError):
            self.orch.plan(self.p, [{"monitor_id": "x"}], [])

    def test_bad_window_element(self):
        with self.assertRaises(ValueError):
            self.orch.plan(self.p, [PRIMARY], [{"window_id": "x"}])

    def test_bool_tolerance_rejected(self):
        with self.assertRaises(ValueError):
            self.orch.plan(self.p, [PRIMARY], [], move_tolerance_px=True)

    def test_float_tolerance_rejected(self):
        with self.assertRaises(ValueError):
            self.orch.plan(self.p, [PRIMARY], [], move_tolerance_px=3.0)

    def test_negative_tolerance_rejected(self):
        with self.assertRaises(ValueError):
            self.orch.plan(self.p, [PRIMARY], [], move_tolerance_px=-1)

    def test_duplicate_monitor_id_rejected(self):
        with self.assertRaises(ValueError):
            self.orch.plan(self.p, [PRIMARY, PRIMARY], [])

    def test_duplicate_window_id_rejected(self):
        w = win("w1", "a", "Code.exe", [0, 0, 100, 100])
        with self.assertRaises(ValueError):
            self.orch.plan(self.p, [PRIMARY], [w, w])

    def test_bad_policy_rejected(self):
        with self.assertRaises(ValueError):
            self.orch.plan(self.p, [PRIMARY], [], unmatched_policy="yolo")

    def test_bad_move_mode_rejected(self):
        with self.assertRaises(ValueError):
            self.orch.plan(self.p, [PRIMARY], [], move_mode="teleport")


if __name__ == "__main__":
    unittest.main()
