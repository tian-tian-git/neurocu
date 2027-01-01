"""Tests for router.py (DualBrainRouter three-way routing and token estimates)."""
from __future__ import annotations

import unittest

from neurocu.contracts import ActionType, BBox, MotorAction, ScreenPacket, TargetRef, UIElement
from neurocu.cognition import DualBrainRouter, RouteDecision
from neurocu.cognition.router import (
    count_named_interactive,
    extract_target_words,
    format_candidate_table,
    non_container_ratio,
)

W, H = 1920, 1080


def el(index, name, x, y, ct="ButtonControl", w=80, h=30, off=False, enabled=True):
    return UIElement(index=index, name=name, control_type=ct, bbox=BBox(x, y, w, h), is_offscreen=off, is_enabled=enabled)


def desktop_elements():
    """A typical office window: 12 named interactive controls + 2 containers."""
    els = [
        el(1, "保存", 100, 100),
        el(2, "确定", 200, 100),
        el(3, "取消", 300, 100),
        el(4, "关闭", 400, 100),
        el(5, "新建", 500, 100),
        el(6, "打开", 600, 100),
        el(7, "导出", 700, 100),
        el(8, "打印", 800, 100),
        el(9, "设置", 900, 100),
        el(10, "帮助", 1000, 100),
        el(11, "另存为", 1100, 100),
        el(12, "保存并关闭", 1200, 100),
        el(13, "文件名:", 100, 200, ct="EditControl", w=200),
        el(14, "Q4_report.xlsx", 100, 260, ct="ListItem", w=200),
        el(90, "", 0, 0, ct="PaneControl", w=W, h=H),
        el(91, "季度报告 - 编辑器", 0, 0, ct="WindowControl", w=W, h=40),
    ]
    return els


def packet(elements, w=W, h=H, seq=1):
    return ScreenPacket(width=w, height=h, frame_seq=seq, timestamp_ms=float(seq), ui_elements=list(elements))


SIMPLE_TASKS = [
    "点击保存",
    "点击确定",
    "点取消",
    "点击关闭",
    "点新建",
    "点击打开",
    "点击导出",
    "点击打印",
    "点击设置",
    "点击帮助",
    "点一下保存",
    "单击确定",
    "点击「保存」",
    "点击“取消”",
    "点击打开按钮",
]

COMPLEX_TASKS = [
    "把当前文档另存为季度报告并覆盖旧文件",
    "检查表格里所有金额是否一致并导出汇总",
    "在设置中开启自动保存并重启应用",
    "把这段文字翻译成英文然后替换原文",
    "整理下载目录里的发票并按月份归档",
]


class TestSkillChunk(unittest.TestCase):
    def test_skill_matcher_hit_returns_skill_chunk(self):
        skill_action = MotorAction(action_type=ActionType.CLICK, target=TargetRef.by_index(1))
        router = DualBrainRouter(skill_matcher=lambda task, pkt: [skill_action])
        d = router.route("点击保存", packet(desktop_elements()))
        self.assertEqual(d.brain, "skill_chunk")
        self.assertEqual(d.reason, "skill_matcher_hit")
        self.assertEqual(d.estimated_tokens, 0)
        self.assertFalse(d.should_call_vlm)
        self.assertEqual(len(d.local_actions), 1)
        self.assertEqual(d.local_actions[0], skill_action)

    def test_skill_matcher_empty_falls_through(self):
        router = DualBrainRouter(skill_matcher=lambda task, pkt: [])
        d = router.route("点击保存", packet(desktop_elements()))
        self.assertEqual(d.brain, "local_reflex")

    def test_skill_matcher_none_falls_through(self):
        router = DualBrainRouter(skill_matcher=lambda task, pkt: None)
        d = router.route("点击保存", packet(desktop_elements()))
        self.assertEqual(d.brain, "local_reflex")

    def test_skill_matcher_exception_is_contained(self):
        def boom(task, pkt):
            raise RuntimeError("matcher broken")

        router = DualBrainRouter(skill_matcher=boom)
        d = router.route("点击保存", packet(desktop_elements()))
        self.assertEqual(d.brain, "local_reflex")
        self.assertEqual(router.stats["skill_matcher_errors"], 1)

    def test_skill_matcher_non_action_items_ignored(self):
        router = DualBrainRouter(skill_matcher=lambda task, pkt: [{"not": "an action"}])
        d = router.route("点击保存", packet(desktop_elements()))
        self.assertEqual(d.brain, "local_reflex")


class TestLocalReflex(unittest.TestCase):
    def setUp(self):
        self.els = desktop_elements()
        self.router = DualBrainRouter()

    def assertLocalReflex(self, task, elements=None, expect_index=None):
        d = self.router.route(task, packet(elements if elements is not None else self.els))
        self.assertEqual(d.brain, "local_reflex", msg=f"{task!r} -> {d.brain} ({d.reason})")
        self.assertFalse(d.should_call_vlm)
        self.assertEqual(d.estimated_tokens, 0)
        self.assertEqual(len(d.local_actions), 1)
        act = d.local_actions[0]
        self.assertEqual(act.action_type, ActionType.CLICK)
        self.assertEqual(act.target.by, "index")
        self.assertIsNone(act.x)
        self.assertIsNone(act.y)
        if expect_index is not None:
            self.assertEqual(act.target.value, expect_index)
        return d

    def test_simple_verb_target(self):
        self.assertLocalReflex("点击保存", expect_index=1)

    def test_verb_dian_cancel(self):
        self.assertLocalReflex("点取消", expect_index=3)

    def test_quoted_corner_brackets(self):
        self.assertLocalReflex("点击『导出』", expect_index=7)

    def test_curly_quotes(self):
        self.assertLocalReflex("点击“帮助”", expect_index=10)

    def test_backtick_quotes(self):
        self.assertLocalReflex("点击 `新建` 按钮", expect_index=5)

    def test_straight_quotes(self):
        self.assertLocalReflex('点击 "打印"', expect_index=8)

    def test_suffix_button_is_stripped(self):
        self.assertLocalReflex("点击打开按钮", expect_index=6)

    def test_english_click_save(self):
        els = [el(1, "Save", 100, 100), el(2, "Cancel", 200, 100), el(3, "Open", 300, 100)]
        d = self.assertLocalReflex("Click Save", elements=els, expect_index=1)
        self.assertIn("Save", d.reason)

    def test_prefix_match_still_reaches_local_reflex(self):
        els = [el(1, "保存并关闭", 100, 100), el(2, "取消", 200, 100), el(3, "确定", 300, 100)]
        self.assertLocalReflex("点击保存", elements=els, expect_index=1)

    def test_substring_match_below_threshold_falls_to_text_brain(self):
        els = [el(1, "保存并关闭", 100, 100), el(2, "取消", 200, 100), el(3, "确定", 300, 100)]
        d = self.router.route("点击关闭", packet(els))
        self.assertEqual(d.brain, "text_uia_brain")

    def test_ambiguous_twins_fall_to_text_brain(self):
        els = [el(1, "确定", 100, 100), el(2, "确定", 600, 400), el(3, "取消", 200, 100)]
        d = self.router.route("点击确定", packet(els))
        self.assertEqual(d.brain, "text_uia_brain")
        self.assertFalse(d.should_call_vlm)

    def test_target_not_in_uia_falls_to_text_brain(self):
        d = self.router.route("点击删除", packet(self.els))
        self.assertEqual(d.brain, "text_uia_brain")

    def test_no_target_word_goes_to_text_brain(self):
        d = self.router.route("把文档保存一下", packet(self.els))
        self.assertEqual(d.brain, "text_uia_brain")

    def test_local_reflex_works_even_with_small_tables(self):
        els = [el(1, "保存", 100, 100), el(2, "取消", 200, 100)]
        self.assertLocalReflex("点击保存", elements=els, expect_index=1)

    def test_local_reflex_action_has_no_dead_coordinate(self):
        d = self.router.route("点击保存", packet(self.els))
        act = d.local_actions[0]
        self.assertIsNone(act.x)
        self.assertIsNone(act.y)
        self.assertEqual(act.target.value, 1)


class TestTextBrainAndVlm(unittest.TestCase):
    def test_uia_table_ready_goes_to_text_brain(self):
        els = desktop_elements()
        d = DualBrainRouter().route("把当前文档另存为季度报告并覆盖旧文件", packet(els))
        self.assertEqual(d.brain, "text_uia_brain")
        self.assertFalse(d.should_call_vlm)
        self.assertEqual(d.local_actions, [])
        self.assertIn("named_interactive=", d.reason)

    def test_text_brain_token_estimate_matches_table(self):
        els = desktop_elements()
        task = "把当前文档另存为季度报告并覆盖旧文件"
        d = DualBrainRouter().route(task, packet(els))
        table = format_candidate_table(els)
        self.assertEqual(d.estimated_tokens, len(table) // 2 + 200)
        self.assertGreater(d.estimated_tokens, 200)

    def test_exactly_three_named_interactive_is_enough(self):
        els = [el(1, "保存", 100, 100), el(2, "取消", 200, 100), el(3, "确定", 300, 100), el(90, "", 0, 0, ct="PaneControl")]
        d = DualBrainRouter().route("把文档另存为季度报告", packet(els))
        self.assertEqual(d.brain, "text_uia_brain")

    def test_two_named_interactive_is_not_enough(self):
        els = [el(1, "保存", 100, 100), el(2, "取消", 200, 100), el(90, "", 0, 0, ct="PaneControl")]
        d = DualBrainRouter().route("把文档另存为季度报告", packet(els))
        self.assertEqual(d.brain, "vlm_foveal_brain")
        self.assertTrue(d.should_call_vlm)

    def test_empty_packet_goes_to_vlm(self):
        d = DualBrainRouter().route("点击画布上的红色方块", packet([]))
        self.assertEqual(d.brain, "vlm_foveal_brain")
        self.assertTrue(d.should_call_vlm)
        self.assertEqual(d.local_actions, [])
        self.assertEqual(d.estimated_tokens, 1200 + len("点击画布上的红色方块") // 2)

    def test_canvas_packet_with_only_panes_and_custom_goes_to_vlm(self):
        els = [el(90, "", 0, 0, ct="PaneControl", w=W, h=H), el(91, "画布", 0, 0, ct="CustomControl", w=W, h=H)]
        d = DualBrainRouter().route("把画布上的红色方块拖到右边", packet(els))
        self.assertEqual(d.brain, "vlm_foveal_brain")
        self.assertTrue(d.should_call_vlm)

    def test_unnamed_buttons_do_not_count(self):
        els = [el(i, "", 100 * i, 100) for i in range(1, 8)]
        d = DualBrainRouter().route("把窗口最大化", packet(els))
        self.assertEqual(d.brain, "vlm_foveal_brain")

    def test_offscreen_named_buttons_do_not_count(self):
        els = [el(1, "保存", 100, 100, off=True), el(2, "取消", 200, 100, off=True), el(3, "确定", 300, 100, off=True)]
        d = DualBrainRouter().route("把文档另存为季度报告", packet(els))
        self.assertEqual(d.brain, "vlm_foveal_brain")

    def test_history_items_are_accepted_and_ignored(self):
        els = desktop_elements()
        router = DualBrainRouter()
        d1 = router.route("点击保存", packet(els))
        d2 = router.route("点击保存", packet(els), history_items=[{"x": 1, "y": 2}, {"note": "previous step"}])
        self.assertEqual(d1.brain, d2.brain)
        self.assertEqual(d2.local_actions[0].target.value, d1.local_actions[0].target.value)


class TestTwentyDesktopScenarios(unittest.TestCase):
    """Key acceptance test: 20 office packets, 15 simple clicks + 5 complex tasks."""

    def test_all_twenty_avoid_vlm_and_at_least_five_are_local_reflex(self):
        router = DualBrainRouter()
        results = []
        for i in range(20):
            els = desktop_elements()
            task = SIMPLE_TASKS[i] if i < 15 else COMPLEX_TASKS[i - 15]
            d = router.route(task, packet(els, seq=i + 1))
            results.append((task, d))

        vlm_calls = [r for r in results if r[1].should_call_vlm]
        local = [r for r in results if r[1].brain == "local_reflex"]
        text = [r for r in results if r[1].brain == "text_uia_brain"]

        self.assertEqual(len(results), 20)
        self.assertEqual(len(vlm_calls), 0, msg=[(t, d.brain) for t, d in results if d.should_call_vlm])
        self.assertEqual(len(local), 15, msg=[(t, d.brain, d.reason) for t, d in results[:15]])
        self.assertEqual(len(text), 5)
        self.assertGreaterEqual(len(local), 5)

        # every simple task produced exactly one index-referenced CLICK with zero tokens
        for task, d in results[:15]:
            self.assertEqual(d.brain, "local_reflex", msg=task)
            self.assertEqual(d.estimated_tokens, 0)
            self.assertEqual(len(d.local_actions), 1)
            self.assertEqual(d.local_actions[0].target.by, "index")
        # every complex task went to the text brain with a positive token estimate
        for task, d in results[15:]:
            self.assertEqual(d.brain, "text_uia_brain", msg=task)
            self.assertGreater(d.estimated_tokens, 200)

        self.assertEqual(router.stats["local_reflex"], 15)
        self.assertEqual(router.stats["text_uia_brain"], 5)
        self.assertEqual(router.stats["vlm_foveal_brain"], 0)
        self.assertEqual(router.stats["total_decisions"], 20)
        self.assertEqual(router.stats["estimated_vlm_calls_avoided"], 20)

    def test_canvas_packets_do_call_vlm(self):
        router = DualBrainRouter()
        canvas_packets = [
            packet([]),
            packet([el(90, "", 0, 0, ct="PaneControl", w=W, h=H)]),
            packet([el(91, "画布", 0, 0, ct="CustomControl", w=W, h=H), el(92, "", 10, 10, ct="ImageControl")]),
        ]
        for pkt in canvas_packets:
            d = router.route("把红色方块拖到右边", pkt)
            self.assertTrue(d.should_call_vlm)
            self.assertEqual(d.brain, "vlm_foveal_brain")
        self.assertEqual(router.stats["vlm_foveal_brain"], 3)
        self.assertEqual(router.stats["estimated_vlm_calls_avoided"], 0)


class TestStatsAndHelpers(unittest.TestCase):
    def test_stats_accumulate_and_reset(self):
        router = DualBrainRouter()
        router.route("点击保存", packet(desktop_elements()))
        router.route("整理下载目录里的发票并按月份归档", packet(desktop_elements()))
        router.route("把红色方块拖到右边", packet([]))
        self.assertEqual(router.stats["local_reflex"], 1)
        self.assertEqual(router.stats["text_uia_brain"], 1)
        self.assertEqual(router.stats["vlm_foveal_brain"], 1)
        self.assertEqual(router.stats["total_decisions"], 3)
        self.assertEqual(router.stats["estimated_vlm_calls_avoided"], 2)
        router.reset_stats()
        self.assertEqual(router.stats["total_decisions"], 0)
        self.assertEqual(router.stats["local_reflex"], 0)

    def test_route_decision_to_dict(self):
        d = DualBrainRouter().route("点击保存", packet(desktop_elements()))
        dd = d.to_dict()
        self.assertEqual(dd["brain"], "local_reflex")
        self.assertFalse(dd["should_call_vlm"])
        self.assertEqual(dd["estimated_tokens"], 0)
        self.assertEqual(dd["local_actions"][0]["target"]["by"], "index")

    def test_extract_target_words_variants(self):
        self.assertEqual(extract_target_words("点击保存")[0], "保存")
        self.assertEqual(extract_target_words("点一下取消")[0], "取消")
        self.assertIn("保存", extract_target_words("点击『保存』按钮"))
        self.assertIn("保存", extract_target_words("点击保存按钮"))
        self.assertEqual(extract_target_words("把文档另存为季度报告"), [])
        self.assertEqual(extract_target_words(""), [])
        self.assertEqual(extract_target_words(None), [])

    def test_format_candidate_table(self):
        els = desktop_elements()
        table = format_candidate_table(els)
        self.assertIn('#1 [ButtonControl] "保存" bbox=[100,100,180,130] enabled=True', table)
        self.assertNotIn("PaneControl", table)
        short = format_candidate_table(els, max_rows=3)
        self.assertEqual(len(short.splitlines()), 3)

    def test_count_named_interactive_and_ratio(self):
        els = desktop_elements()
        self.assertEqual(count_named_interactive(els), 14)
        self.assertAlmostEqual(non_container_ratio(els), 14 / 16, places=6)
        self.assertEqual(non_container_ratio([]), 0.0)


if __name__ == "__main__":
    unittest.main()
