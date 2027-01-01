"""Tests for resolver.py (TargetRef -> TargetResolution) and binder.py (FireTimeBinder)."""
from __future__ import annotations

import unittest

from neurocu.contracts import (
    ActionType,
    BBox,
    EvidenceLevel,
    MotorAction,
    MotorResult,
    Point,
    ScreenPacket,
    TargetRef,
    UIElement,
)
from neurocu.cognition import BoundAction, FireTimeBinder, TargetResolution, resolve_target_in_elements

W, H = 1920, 1080


def make_el(index, name, x, y, w=80, h=30, ct="ButtonControl", parent=(), enabled=True, aid="", off=False, rid=()):
    return UIElement(
        index=index, name=name, control_type=ct, bbox=BBox(x, y, w, h), automation_id=aid,
        is_enabled=enabled, is_offscreen=off, parent_chain=tuple(parent), runtime_id=tuple(rid),
    )


def standard_elements():
    return [
        make_el(1, "保存", 100, 100, aid="btnSave", parent=("主窗口", "工具栏")),
        make_el(2, "取消", 200, 100, parent=("主窗口", "工具栏")),
        make_el(3, "确定", 300, 100, parent=("主窗口", "设置对话框")),
        make_el(4, "确定", 300, 300, parent=("主窗口", "删除确认框")),
        make_el(5, "保存并关闭", 400, 100, parent=("主窗口", "工具栏")),
        make_el(6, "另存为", 500, 100, parent=("主窗口", "工具栏")),
    ]


def packet(elements, w=W, h=H, seq=1):
    return ScreenPacket(width=w, height=h, frame_seq=seq, timestamp_ms=float(seq), ui_elements=list(elements))


def ok_result(action):
    return MotorResult(action=action, verdict="verified", evidence_level=EvidenceLevel.L4_LOCAL_POSTCOND)


def fail_result(action):
    return MotorResult(action=action, verdict="failed", evidence_level=EvidenceLevel.L1_DISPATCHED)


# ===========================================================================
# Resolver
# ===========================================================================
class TestResolverValidation(unittest.TestCase):
    def setUp(self):
        self.els = standard_elements()

    def test_invalid_by_injection_string_rejected(self):
        res = resolve_target_in_elements(TargetRef("__import__('os').system('calc')", 1), self.els, W, H)
        self.assertFalse(res.found)
        self.assertEqual(res.reason, "invalid_target_by")
        self.assertIsNone(res.point)

    def test_invalid_by_non_string_rejected(self):
        res = resolve_target_in_elements(TargetRef(123, "保存"), self.els, W, H)
        self.assertFalse(res.found)
        self.assertEqual(res.reason, "invalid_target_by")

    def test_non_target_objects_rejected(self):
        self.assertEqual(resolve_target_in_elements(None, self.els).reason, "invalid_target")
        self.assertEqual(resolve_target_in_elements("保存", self.els).reason, "invalid_target")
        self.assertEqual(resolve_target_in_elements({"by": "index", "value": 1}, self.els).reason, "invalid_target")

    def test_empty_name_rejected(self):
        res = resolve_target_in_elements(TargetRef.by_name(""), self.els, W, H)
        self.assertFalse(res.found)
        self.assertEqual(res.reason, "empty_query_rejected")

    def test_whitespace_name_rejected(self):
        res = resolve_target_in_elements(TargetRef.by_name("   \t "), self.els, W, H)
        self.assertEqual(res.reason, "empty_query_rejected")
        self.assertFalse(res.found)

    def test_empty_text_rejected(self):
        self.assertEqual(resolve_target_in_elements(TargetRef.by_text(""), self.els, W, H).reason, "empty_query_rejected")

    def test_empty_automation_id_rejected(self):
        res = resolve_target_in_elements(TargetRef.by_automation_id(""), self.els, W, H)
        self.assertEqual(res.reason, "empty_query_rejected")

    def test_none_value_for_name_rejected(self):
        res = resolve_target_in_elements(TargetRef("name", None), self.els, W, H)
        self.assertEqual(res.reason, "empty_query_rejected")

    def test_empty_query_never_matches_everything(self):
        # "" in name would be True for every element - must be rejected before scoring.
        res = resolve_target_in_elements(TargetRef.by_text(""), self.els, W, H)
        self.assertFalse(res.found)
        self.assertEqual(res.candidates, [])


class TestResolverIndex(unittest.TestCase):
    def setUp(self):
        self.els = standard_elements()

    def test_index_int(self):
        res = resolve_target_in_elements(TargetRef.by_index(1), self.els, W, H)
        self.assertTrue(res.found)
        self.assertEqual(res.confidence, 1.0)
        self.assertEqual(res.reason, "index_exact")
        self.assertEqual((res.point.x, res.point.y), (140.0, 115.0))
        self.assertEqual(res.bbox.to_list(), [100, 100, 180, 130])
        self.assertEqual(res.element.index, 1)
        self.assertFalse(res.ambiguous)

    def test_index_numeric_string(self):
        res = resolve_target_in_elements(TargetRef("index", "2"), self.els, W, H)
        self.assertTrue(res.found)
        self.assertEqual(res.element.name, "取消")

    def test_index_non_numeric_string_returns_not_found_without_exception(self):
        res = resolve_target_in_elements(TargetRef("index", "__import__"), self.els, W, H)
        self.assertFalse(res.found)
        self.assertEqual(res.reason, "invalid_index_value")
        self.assertIsNone(res.point)

    def test_index_bool_rejected(self):
        res = resolve_target_in_elements(TargetRef("index", True), self.els, W, H)
        self.assertFalse(res.found)
        self.assertEqual(res.reason, "invalid_index_value")

    def test_index_fractional_float_rejected(self):
        res = resolve_target_in_elements(TargetRef("index", 1.5), self.els, W, H)
        self.assertEqual(res.reason, "invalid_index_value")

    def test_index_missing(self):
        res = resolve_target_in_elements(TargetRef.by_index(99), self.els, W, H)
        self.assertFalse(res.found)
        self.assertEqual(res.reason, "index_not_found")
        self.assertIsNone(res.point)

    def test_index_offscreen_rejected(self):
        els = [make_el(8, "隐藏按钮", 0, 0, off=True)]
        res = resolve_target_in_elements(TargetRef.by_index(8), els, W, H)
        self.assertFalse(res.found)
        self.assertEqual(res.reason, "target_offscreen")

    def test_index_disabled_rejected(self):
        els = [make_el(9, "保存", 100, 100, enabled=False)]
        res = resolve_target_in_elements(TargetRef.by_index(9), els, W, H)
        self.assertFalse(res.found)
        self.assertEqual(res.reason, "target_disabled")
        self.assertIsNone(res.point)
        self.assertLessEqual(res.confidence, 0.2)


class TestResolverPointAndBbox(unittest.TestCase):
    def setUp(self):
        self.els = standard_elements()

    def test_point_valid(self):
        res = resolve_target_in_elements(TargetRef.by_point(500, 400), self.els, W, H)
        self.assertTrue(res.found)
        self.assertEqual(res.confidence, 0.9)
        self.assertEqual(res.reason, "raw_pixel_point")
        self.assertEqual((res.point.x, res.point.y), (500.0, 400.0))
        self.assertIsNone(res.element)

    def test_point_mild_overshoot_clamped(self):
        res = resolve_target_in_elements(TargetRef.by_point(1950, 1100), self.els, W, H)
        self.assertTrue(res.found)
        self.assertEqual((res.point.x, res.point.y), (1919.0, 1079.0))
        self.assertEqual(res.reason, "raw_pixel_point_clamped")

    def test_point_severe_overshoot_rejected(self):
        for pt in ((3000, 100), (-600, 100), (100, -700), (100, 2000)):
            res = resolve_target_in_elements(TargetRef.by_point(*pt), self.els, W, H)
            self.assertFalse(res.found, msg=str(pt))
            self.assertEqual(res.reason, "point_out_of_screen")

    def test_point_invalid_values(self):
        self.assertEqual(resolve_target_in_elements(TargetRef("point", ["abc", "def"]), self.els, W, H).reason, "invalid_point_value")
        self.assertEqual(resolve_target_in_elements(TargetRef("point", [1]), self.els, W, H).reason, "invalid_point_value")
        self.assertEqual(resolve_target_in_elements(TargetRef("point", "1,2"), self.els, W, H).reason, "invalid_point_value")

    def test_point_without_screen_size_is_accepted_as_is(self):
        res = resolve_target_in_elements(TargetRef.by_point(5000, 4000), self.els)
        self.assertTrue(res.found)
        self.assertEqual((res.point.x, res.point.y), (5000.0, 4000.0))

    def test_bbox_center(self):
        res = resolve_target_in_elements(TargetRef.by_bbox(100, 100, 80, 30), self.els, W, H)
        self.assertTrue(res.found)
        self.assertEqual(res.confidence, 0.8)
        self.assertEqual(res.reason, "raw_bbox_center")
        self.assertEqual((res.point.x, res.point.y), (140.0, 115.0))
        self.assertEqual(res.bbox.to_list(), [100, 100, 180, 130])

    def test_bbox_invalid(self):
        self.assertEqual(resolve_target_in_elements(TargetRef("bbox", [1, 2, 3]), self.els, W, H).reason, "invalid_bbox_value")
        self.assertEqual(resolve_target_in_elements(TargetRef("bbox", [10, 10, 0, 5]), self.els, W, H).reason, "invalid_bbox_value")
        self.assertEqual(resolve_target_in_elements(TargetRef("bbox", [10, 10, 5, -1]), self.els, W, H).reason, "invalid_bbox_value")

    def test_bbox_far_outside_screen_rejected(self):
        res = resolve_target_in_elements(TargetRef("bbox", [10000, 10000, 10, 10]), self.els, W, H)
        self.assertFalse(res.found)
        self.assertEqual(res.reason, "bbox_out_of_screen")


class TestResolverRuntimeId(unittest.TestCase):
    def test_runtime_id_match(self):
        els = [make_el(7, "保存", 100, 100, rid=(42, 7))]
        res = resolve_target_in_elements(TargetRef("runtime_id", (42, 7)), els, W, H)
        self.assertTrue(res.found)
        self.assertEqual(res.confidence, 1.0)
        self.assertEqual(res.reason, "runtime_id_exact")
        self.assertEqual(res.element.index, 7)

    def test_runtime_id_list_form_matches_tuple(self):
        els = [make_el(7, "保存", 100, 100, rid=(42, 7))]
        self.assertTrue(resolve_target_in_elements(TargetRef("runtime_id", [42, 7]), els, W, H).found)

    def test_runtime_id_missing(self):
        els = [make_el(7, "保存", 100, 100, rid=(42, 7))]
        res = resolve_target_in_elements(TargetRef("runtime_id", (1, 2)), els, W, H)
        self.assertEqual(res.reason, "runtime_id_not_found")

    def test_runtime_id_empty_rejected(self):
        els = [make_el(7, "保存", 100, 100, rid=(42, 7))]
        self.assertEqual(resolve_target_in_elements(TargetRef("runtime_id", ()), els, W, H).reason, "empty_query_rejected")
        self.assertEqual(resolve_target_in_elements(TargetRef("runtime_id", ""), els, W, H).reason, "empty_query_rejected")


class TestResolverTextMatching(unittest.TestCase):
    def setUp(self):
        self.els = standard_elements()

    def test_exact_match_case_and_whitespace_insensitive(self):
        els = [make_el(1, "  Save  ", 100, 100)]
        res = resolve_target_in_elements(TargetRef.by_text("save"), els, W, H)
        self.assertTrue(res.found)
        self.assertEqual(res.confidence, 1.0)
        self.assertEqual(res.reason, "matched_exact")

    def test_prefix_match_scores_085(self):
        els = [make_el(1, "保存并关闭", 100, 100)]
        res = resolve_target_in_elements(TargetRef.by_text("保存"), els, W, H)
        self.assertTrue(res.found)
        self.assertEqual(res.confidence, 0.85)
        self.assertEqual(res.reason, "matched_prefix")

    def test_substring_match_scores_between_078_and_085(self):
        res = resolve_target_in_elements(TargetRef.by_text("关闭"), self.els, W, H)
        self.assertTrue(res.found)
        self.assertEqual(res.element.index, 5)
        self.assertEqual(res.reason, "matched_substring")
        self.assertAlmostEqual(res.confidence, 0.808, places=3)

    def test_fuzzy_match_formula(self):
        els = [make_el(1, "保存修改", 100, 100)]
        res = resolve_target_in_elements(TargetRef.by_text("保存更改"), els, W, H)
        self.assertTrue(res.found)
        self.assertEqual(res.reason, "matched_fuzzy")
        self.assertAlmostEqual(res.confidence, round(0.5 + 0.35 * 0.75, 3), places=3)

    def test_low_similarity_not_a_candidate(self):
        els = [make_el(1, "打印", 100, 100)]
        res = resolve_target_in_elements(TargetRef.by_text("打印预览"), els, W, H)
        self.assertFalse(res.found)
        self.assertEqual(res.reason, "no_candidates")

    def test_offscreen_elements_filtered_out(self):
        els = [make_el(1, "保存", 100, 100, off=True), make_el(2, "取消", 200, 100)]
        res = resolve_target_in_elements(TargetRef.by_text("保存"), els, W, H)
        self.assertFalse(res.found)
        self.assertEqual(res.reason, "no_candidates")

    def test_offscreen_shadow_does_not_beat_visible_element(self):
        els = [make_el(1, "保存", 100, 100, off=True), make_el(2, "保存", 600, 400)]
        res = resolve_target_in_elements(TargetRef.by_text("保存"), els, W, H)
        self.assertTrue(res.found)
        self.assertEqual(res.element.index, 2)
        self.assertEqual((res.point.x, res.point.y), (640.0, 415.0))

    def test_automation_id_exact_and_prefix(self):
        els = [make_el(1, "保存", 100, 100, aid="btnSave")]
        exact = resolve_target_in_elements(TargetRef.by_automation_id("BTNSAVE"), els, W, H)
        self.assertTrue(exact.found)
        self.assertEqual(exact.confidence, 1.0)
        prefix = resolve_target_in_elements(TargetRef.by_automation_id("btn"), els, W, H)
        self.assertTrue(prefix.found)
        self.assertEqual(prefix.confidence, 0.85)

    def test_text_ignores_elements_without_name(self):
        els = [make_el(1, "", 100, 100), make_el(2, "确定", 200, 100)]
        res = resolve_target_in_elements(TargetRef.by_text("确定"), els, W, H)
        self.assertTrue(res.found)
        self.assertEqual(res.element.index, 2)


class TestResolverDisabledAndHints(unittest.TestCase):
    def test_disabled_only_candidate_rejected(self):
        els = [make_el(1, "删除", 100, 100, enabled=False)]
        res = resolve_target_in_elements(TargetRef.by_text("删除"), els, W, H)
        self.assertFalse(res.found)
        self.assertEqual(res.reason, "target_disabled")
        self.assertIsNone(res.point)
        self.assertLessEqual(res.confidence, 0.2)
        self.assertEqual(res.element.index, 1)

    def test_disabled_loses_to_enabled_twin(self):
        els = [make_el(1, "确定", 100, 100, enabled=False, parent=("主窗口", "设置对话框")),
               make_el(2, "确定", 600, 400, enabled=True, parent=("主窗口", "删除确认框"))]
        res = resolve_target_in_elements(TargetRef.by_text("确定"), els, W, H)
        self.assertTrue(res.found)
        self.assertEqual(res.element.index, 2)

    def test_twins_without_hint_are_ambiguous(self):
        els = standard_elements()
        res = resolve_target_in_elements(TargetRef.by_text("确定"), els, W, H)
        self.assertFalse(res.found)
        self.assertTrue(res.ambiguous)
        self.assertEqual(res.reason, "ambiguous_candidates")
        self.assertIsNone(res.point)
        self.assertEqual([c.index for c in res.candidates], [3, 4])
        self.assertAlmostEqual(res.confidence, 1.0, places=3)

    def test_twins_with_chinese_hint_disambiguated(self):
        els = standard_elements()
        res = resolve_target_in_elements(TargetRef.by_text("确定", context_hint="设置对话框"), els, W, H)
        self.assertTrue(res.found)
        self.assertFalse(res.ambiguous)
        self.assertEqual(res.element.index, 3)
        self.assertEqual(res.confidence, 1.0)
        self.assertEqual(res.reason, "matched_exact_hint")
        self.assertEqual((res.point.x, res.point.y), (340.0, 115.0))

    def test_twins_with_other_hint_picks_the_other_one(self):
        els = standard_elements()
        res = resolve_target_in_elements(TargetRef.by_text("确定", context_hint="删除确认框"), els, W, H)
        self.assertTrue(res.found)
        self.assertEqual(res.element.index, 4)
        self.assertEqual((res.point.x, res.point.y), (340.0, 315.0))

    def test_twins_with_unrelated_hint_stay_ambiguous(self):
        els = standard_elements()
        res = resolve_target_in_elements(TargetRef.by_text("确定", context_hint="完全无关的面板"), els, W, H)
        self.assertFalse(res.found)
        self.assertTrue(res.ambiguous)

    def test_hint_matches_automation_id_too(self):
        els = [make_el(1, "确定", 100, 100, aid="dlgSettingsOk", parent=("主窗口",)),
               make_el(2, "确定", 600, 400, aid="dlgDeleteOk", parent=("主窗口",))]
        res = resolve_target_in_elements(TargetRef.by_text("确定", context_hint="dlgSettingsOk"), els, W, H)
        self.assertTrue(res.found)
        self.assertEqual(res.element.index, 1)

    def test_english_hint_words(self):
        els = [make_el(1, "OK", 100, 100, parent=("MainWindow", "Settings Dialog")),
               make_el(2, "OK", 600, 400, parent=("MainWindow", "Delete Confirm"))]
        res = resolve_target_in_elements(TargetRef.by_text("OK", context_hint="settings dialog"), els, W, H)
        self.assertTrue(res.found)
        self.assertEqual(res.element.index, 1)

    def test_hint_cannot_rescue_low_confidence_single_candidate_into_wrong_pick(self):
        # A hinted weak match still has to pass the acceptance threshold on its own merits.
        els = [make_el(1, "设置", 100, 100, parent=("主窗口", "设置面板"))]
        res = resolve_target_in_elements(TargetRef.by_text("设置面板里的选项", context_hint="设置面板"), els, W, H)
        # fuzzy similarity below 0.6 -> no candidate at all, hint is not a substitute for text evidence
        self.assertFalse(res.found)

    def test_prev_point_gives_small_bonus_only(self):
        els = [make_el(1, "保存修改", 300, 300)]  # centre = (340, 315)
        base = resolve_target_in_elements(TargetRef.by_text("保存更改"), els, W, H)
        near = resolve_target_in_elements(TargetRef.by_text("保存更改"), els, W, H, prev_point=(340.0, 315.0))
        far = resolve_target_in_elements(TargetRef.by_text("保存更改"), els, W, H, prev_point=(5000.0, 5000.0))
        expected_base = 0.5 + 0.35 * 0.75
        self.assertAlmostEqual(base.confidence, round(expected_base, 3), places=3)
        self.assertAlmostEqual(near.confidence, round(expected_base + 0.03, 3), places=3)
        self.assertAlmostEqual(far.confidence, round(expected_base, 3), places=3)
        self.assertLessEqual(near.confidence - base.confidence, 0.031)

    def test_prev_point_never_overrides_ambiguity(self):
        els = standard_elements()
        res = resolve_target_in_elements(TargetRef.by_text("确定"), els, W, H, prev_point=(340.0, 115.0))
        self.assertFalse(res.found)
        self.assertTrue(res.ambiguous)


class TestResolverGhostDuplicates(unittest.TestCase):
    def test_overlapping_ghost_duplicates_are_merged(self):
        els = [
            make_el(3, "确定", 300, 100, parent=("主窗口", "设置对话框")),
            make_el(30, "确定", 302, 101, parent=("主窗口", "设置对话框")),  # ghost re-enumeration, IoU > 0.8
        ]
        res = resolve_target_in_elements(TargetRef.by_text("确定"), els, W, H)
        self.assertTrue(res.found)
        self.assertFalse(res.ambiguous)
        self.assertEqual(res.element.index, 3)

    def test_enabled_ghost_wins_over_disabled_copy(self):
        els = [
            make_el(3, "确定", 300, 100, enabled=False),
            make_el(30, "确定", 300, 100, enabled=True),
        ]
        res = resolve_target_in_elements(TargetRef.by_text("确定"), els, W, H)
        self.assertTrue(res.found)
        self.assertEqual(res.element.index, 30)

    def test_same_name_far_apart_is_not_deduped(self):
        els = [
            make_el(3, "确定", 300, 100),
            make_el(4, "确定", 600, 500),
        ]
        res = resolve_target_in_elements(TargetRef.by_text("确定"), els, W, H)
        self.assertFalse(res.found)
        self.assertTrue(res.ambiguous)

    def test_different_names_overlapping_are_not_merged(self):
        els = [make_el(1, "确定", 300, 100), make_el(2, "取消", 300, 100)]
        self.assertTrue(resolve_target_in_elements(TargetRef.by_text("确定"), els, W, H).found)
        self.assertTrue(resolve_target_in_elements(TargetRef.by_text("取消"), els, W, H).found)

    def test_three_twins_ambiguous_lists_top_two(self):
        els = [make_el(1, "确定", 100, 100), make_el(2, "确定", 400, 100), make_el(3, "确定", 700, 100)]
        res = resolve_target_in_elements(TargetRef.by_text("确定"), els, W, H)
        self.assertFalse(res.found)
        self.assertTrue(res.ambiguous)
        self.assertEqual(len(res.candidates), 2)


class TestResolutionContract(unittest.TestCase):
    def test_to_dict_shape(self):
        res = resolve_target_in_elements(TargetRef.by_index(1), standard_elements(), W, H)
        d = res.to_dict()
        self.assertEqual(set(d), {"found", "point", "bbox", "element", "confidence", "ambiguous", "candidates", "reason"})
        self.assertEqual(d["point"], [140.0, 115.0])
        self.assertEqual(d["bbox"], [100, 100, 180, 130])
        self.assertEqual(d["element"]["index"], 1)
        self.assertEqual(d["reason"], "index_exact")

    def test_confidence_rounded_to_three_decimals(self):
        els = [make_el(1, "保存并关闭", 100, 100)]
        res = resolve_target_in_elements(TargetRef.by_text("保存"), els, W, H)
        self.assertEqual(res.confidence, round(res.confidence, 3))

    def test_empty_elements_list(self):
        res = resolve_target_in_elements(TargetRef.by_text("保存"), [], W, H)
        self.assertFalse(res.found)
        self.assertEqual(res.reason, "no_candidates")


# ===========================================================================
# Binder
# ===========================================================================
class TestBinderCore(unittest.TestCase):
    def setUp(self):
        self.els = standard_elements()
        self.binder = FireTimeBinder()

    def test_bind_index_ok_updates_copy_not_original(self):
        action = MotorAction(action_type=ActionType.CLICK, target=TargetRef.by_index(1))
        bound = self.binder.bind(action, lambda: packet(self.els))
        self.assertEqual(bound.status, "ok")
        self.assertEqual((bound.point.x, bound.point.y), (140.0, 115.0))
        self.assertEqual(bound.resolved_bbox.to_list(), [100, 100, 180, 130])
        self.assertEqual((bound.action.x, bound.action.y), (140.0, 115.0))
        self.assertIsNone(action.x)
        self.assertIsNone(action.y)
        self.assertIsNot(bound.action, action)

    def test_bind_text_target_sets_point(self):
        action = MotorAction(action_type=ActionType.CLICK, target=TargetRef.by_text("保存"))
        bound = self.binder.bind(action, lambda: packet(self.els))
        self.assertEqual(bound.status, "ok")
        self.assertEqual((bound.action.x, bound.action.y), (140.0, 115.0))
        self.assertEqual(bound.reason, "matched_exact")

    def test_bind_clamps_mild_overshoot_inside_screen(self):
        action = MotorAction(action_type=ActionType.CLICK, target=TargetRef.by_point(1950, 1100))
        bound = self.binder.bind(action, lambda: packet(self.els))
        self.assertEqual(bound.status, "ok")
        self.assertEqual((bound.point.x, bound.point.y), (1919.0, 1079.0))

    def test_bind_rejects_severely_out_of_screen_point(self):
        action = MotorAction(action_type=ActionType.CLICK, target=TargetRef.by_point(5000, 5000))
        bound = self.binder.bind(action, lambda: packet(self.els))
        self.assertEqual(bound.status, "lost")
        self.assertEqual(bound.reason, "point_out_of_screen")
        self.assertIsNone(bound.point)

    def test_bind_point_target_ref_is_refreshed_on_copy(self):
        action = MotorAction(action_type=ActionType.CLICK, target=TargetRef.by_point(1950, 1100))
        bound = self.binder.bind(action, lambda: packet(self.els))
        self.assertEqual(bound.status, "ok")
        self.assertEqual(bound.action.target.value, [1919.0, 1079.0])
        self.assertEqual(action.target.value, [1950, 1100])

    def test_bind_uses_xy_when_no_target(self):
        action = MotorAction(action_type=ActionType.CLICK, x=300.0, y=300.0)
        bound = self.binder.bind(action, lambda: packet(self.els))
        self.assertEqual(bound.status, "ok")
        self.assertEqual((bound.point.x, bound.point.y), (300.0, 300.0))

    def test_bind_double_click_and_right_click(self):
        for at in (ActionType.DOUBLE_CLICK, ActionType.RIGHT_CLICK, ActionType.MOVE):
            action = MotorAction(action_type=at, target=TargetRef.by_index(1))
            bound = self.binder.bind(action, lambda: packet(self.els))
            self.assertEqual(bound.status, "ok", msg=at)

    def test_bind_drag_with_start_and_end(self):
        action = MotorAction(action_type=ActionType.DRAG, target=TargetRef.by_index(1), to_x=500.0, to_y=500.0)
        bound = self.binder.bind(action, lambda: packet(self.els))
        self.assertEqual(bound.status, "ok")
        self.assertEqual((bound.action.x, bound.action.y, bound.action.to_x, bound.action.to_y), (140.0, 115.0, 500.0, 500.0))

    def test_bind_snapshot_called_once_per_bind(self):
        counter = {"n": 0}

        def snap():
            counter["n"] += 1
            return packet(self.els)

        self.binder.bind(MotorAction(action_type=ActionType.CLICK, target=TargetRef.by_index(1)), snap)
        self.assertEqual(counter["n"], 1)
        self.binder.bind(MotorAction(action_type=ActionType.CLICK, target=TargetRef.by_index(1)), snap)
        self.assertEqual(counter["n"], 2)

    def test_bind_never_uses_stale_coordinates(self):
        world = {"els": standard_elements()}
        action = MotorAction(action_type=ActionType.CLICK, target=TargetRef.by_text("保存"))
        first = self.binder.bind(action, lambda: packet(world["els"]))
        self.assertEqual((first.point.x, first.point.y), (140.0, 115.0))
        # the world moves before the next bind
        world["els"] = [make_el(1, "保存", 600, 500, aid="btnSave")]
        second = self.binder.bind(action, lambda: packet(world["els"]))
        self.assertEqual((second.point.x, second.point.y), (640.0, 515.0))
        self.assertEqual((second.action.x, second.action.y), (640.0, 515.0))

    def test_bind_accepts_tuple_snapshot(self):
        action = MotorAction(action_type=ActionType.CLICK, target=TargetRef.by_index(1))
        bound = self.binder.bind(action, lambda: (self.els, W, H))
        self.assertEqual(bound.status, "ok")
        self.assertEqual((bound.point.x, bound.point.y), (140.0, 115.0))

    def test_bind_accepts_dict_snapshot(self):
        action = MotorAction(action_type=ActionType.CLICK, target=TargetRef.by_index(1))
        bound = self.binder.bind(action, lambda: {"ui_elements": self.els, "width": W, "height": H})
        self.assertEqual(bound.status, "ok")

    def test_bind_rejects_bad_snapshot_type(self):
        with self.assertRaises(TypeError):
            self.binder.bind(MotorAction(action_type=ActionType.CLICK, target=TargetRef.by_index(1)), lambda: 42)

    def test_bind_rejects_non_motor_action(self):
        with self.assertRaises(TypeError):
            self.binder.bind({"action": "click"}, lambda: packet(self.els))


class TestBinderNoCoordinateActions(unittest.TestCase):
    def setUp(self):
        self.els = standard_elements()
        self.binder = FireTimeBinder()

    def test_wait_foveate_done_fail_ask_human_need_no_coordinates(self):
        for at in (ActionType.WAIT, ActionType.FOVEATE, ActionType.DONE, ActionType.FAIL, ActionType.ASK_HUMAN):
            bound = self.binder.bind(MotorAction(action_type=at), lambda: packet(self.els))
            self.assertEqual(bound.status, "ok", msg=at)
            self.assertIsNone(bound.point)
            self.assertEqual(bound.reason, "no_coordinate_required")
            self.assertEqual(bound.confidence, 1.0)

    def test_press_key_and_type_text_without_target_need_no_coordinates(self):
        pk = self.binder.bind(MotorAction(action_type=ActionType.PRESS_KEY, text="ctrl+s"), lambda: packet(self.els))
        tt = self.binder.bind(MotorAction(action_type=ActionType.TYPE_TEXT, text="hello"), lambda: packet(self.els))
        sc = self.binder.bind(MotorAction(action_type=ActionType.SCROLL, scroll_y=3), lambda: packet(self.els))
        for b in (pk, tt, sc):
            self.assertEqual(b.status, "ok")
            self.assertIsNone(b.point)

    def test_press_key_with_target_is_resolved(self):
        action = MotorAction(action_type=ActionType.PRESS_KEY, target=TargetRef.by_index(1), text="enter")
        bound = self.binder.bind(action, lambda: packet(self.els))
        self.assertEqual(bound.status, "ok")
        self.assertEqual((bound.point.x, bound.point.y), (140.0, 115.0))

    def test_click_without_target_or_point_is_lost(self):
        bound = self.binder.bind(MotorAction(action_type=ActionType.CLICK), lambda: packet(self.els))
        self.assertEqual(bound.status, "lost")
        self.assertEqual(bound.reason, "no_target_reference")
        self.assertIsNone(bound.point)

    def test_snapshot_still_called_for_no_coordinate_actions(self):
        counter = {"n": 0}

        def snap():
            counter["n"] += 1
            return packet(self.els)

        self.binder.bind(MotorAction(action_type=ActionType.WAIT, duration_ms=100), snap)
        self.assertEqual(counter["n"], 1)


class TestBinderFailuresAndGuards(unittest.TestCase):
    def setUp(self):
        self.els = standard_elements()

    def test_ambiguous_returns_no_point(self):
        binder = FireTimeBinder()
        bound = binder.bind(MotorAction(action_type=ActionType.CLICK, target=TargetRef.by_text("确定")), lambda: packet(self.els))
        self.assertEqual(bound.status, "ambiguous")
        self.assertTrue(bound.ambiguous)
        self.assertIsNone(bound.point)
        self.assertIsNone(bound.resolved_bbox)

    def test_lost_index_returns_no_point(self):
        binder = FireTimeBinder()
        bound = binder.bind(MotorAction(action_type=ActionType.CLICK, target=TargetRef.by_index(99)), lambda: packet(self.els))
        self.assertEqual(bound.status, "lost")
        self.assertEqual(bound.reason, "index_not_found")
        self.assertIsNone(bound.point)

    def test_disabled_returns_disabled_status_and_no_point(self):
        els = [make_el(1, "保存", 100, 100, enabled=False)]
        binder = FireTimeBinder()
        bound = binder.bind(MotorAction(action_type=ActionType.CLICK, target=TargetRef.by_index(1)), lambda: packet(els))
        self.assertEqual(bound.status, "disabled")
        self.assertIsNone(bound.point)
        self.assertEqual(bound.action.x, None)

    def test_forbidden_box_blocks(self):
        binder = FireTimeBinder(forbidden_boxes=[BBox(100, 100, 80, 30)])
        bound = binder.bind(MotorAction(action_type=ActionType.CLICK, target=TargetRef.by_index(1)), lambda: packet(self.els))
        self.assertEqual(bound.status, "unsafe")
        self.assertEqual(bound.reason, "forbidden_box")
        self.assertIsNone(bound.point)

    def test_forbidden_box_elsewhere_does_not_block(self):
        binder = FireTimeBinder(forbidden_boxes=[BBox(1000, 1000, 50, 50)])
        bound = binder.bind(MotorAction(action_type=ActionType.CLICK, target=TargetRef.by_index(1)), lambda: packet(self.els))
        self.assertEqual(bound.status, "ok")

    def test_occlusion_true_is_unsafe(self):
        binder = FireTimeBinder(occlusion_check_fn=lambda x, y: True)
        bound = binder.bind(MotorAction(action_type=ActionType.CLICK, target=TargetRef.by_index(1)), lambda: packet(self.els))
        self.assertEqual(bound.status, "unsafe")
        self.assertEqual(bound.reason, "occluded_by_window")
        self.assertIsNone(bound.point)

    def test_occlusion_false_is_ok(self):
        seen = {}

        def occ(x, y):
            seen["pt"] = (x, y)
            return False

        binder = FireTimeBinder(occlusion_check_fn=occ)
        bound = binder.bind(MotorAction(action_type=ActionType.CLICK, target=TargetRef.by_index(1)), lambda: packet(self.els))
        self.assertEqual(bound.status, "ok")
        self.assertEqual(seen["pt"], (140.0, 115.0))

    def test_occlusion_exception_fails_closed(self):
        def occ(x, y):
            raise RuntimeError("probe failed")

        binder = FireTimeBinder(occlusion_check_fn=occ)
        bound = binder.bind(MotorAction(action_type=ActionType.CLICK, target=TargetRef.by_index(1)), lambda: packet(self.els))
        self.assertEqual(bound.status, "unsafe")
        self.assertIn("occlusion_check_error", bound.reason)
        self.assertIsNone(bound.point)

    def test_min_confidence_threshold(self):
        els = [make_el(1, "保存并关闭", 100, 100)]
        strict = FireTimeBinder(min_confidence=0.95)
        bound = strict.bind(MotorAction(action_type=ActionType.CLICK, target=TargetRef.by_text("保存")), lambda: packet(els))
        self.assertEqual(bound.status, "lost")
        self.assertEqual(bound.reason, "below_min_confidence")
        self.assertIsNone(bound.point)
        lenient = FireTimeBinder()
        self.assertEqual(lenient.bind(MotorAction(action_type=ActionType.CLICK, target=TargetRef.by_text("保存")), lambda: packet(els)).status, "ok")

    def test_stats_counters(self):
        binder = FireTimeBinder(forbidden_boxes=[BBox(100, 100, 80, 30)])
        binder.bind(MotorAction(action_type=ActionType.CLICK, target=TargetRef.by_index(1)), lambda: packet(self.els))  # unsafe
        binder.bind(MotorAction(action_type=ActionType.CLICK, target=TargetRef.by_index(99)), lambda: packet(self.els))  # lost
        binder.bind(MotorAction(action_type=ActionType.CLICK, target=TargetRef.by_text("确定")), lambda: packet(self.els))  # ambiguous
        binder.bind(MotorAction(action_type=ActionType.WAIT), lambda: packet(self.els))  # ok
        self.assertEqual(binder.stats["bind_calls"], 4)
        self.assertEqual(binder.stats["unsafe"], 1)
        self.assertEqual(binder.stats["lost"], 1)
        self.assertEqual(binder.stats["ambiguous"], 1)
        self.assertEqual(binder.stats["ok"], 1)

    def test_prev_point_is_carried_between_binds(self):
        els = [make_el(1, "保存修改", 300, 300)]
        binder = FireTimeBinder()
        first = binder.bind(MotorAction(action_type=ActionType.CLICK, target=TargetRef.by_index(1)), lambda: packet(els))
        self.assertEqual(first.status, "ok")
        self.assertEqual(binder._last_point, (340.0, 315.0))
        second = binder.bind(MotorAction(action_type=ActionType.CLICK, target=TargetRef.by_text("保存更改")), lambda: packet(els))
        base = 0.5 + 0.35 * 0.75
        self.assertAlmostEqual(second.confidence, round(base + 0.03, 3), places=3)

    def test_bound_action_to_dict(self):
        binder = FireTimeBinder()
        bound = binder.bind(MotorAction(action_type=ActionType.CLICK, target=TargetRef.by_index(1)), lambda: packet(self.els))
        d = bound.to_dict()
        self.assertEqual(d["status"], "ok")
        self.assertEqual(d["point"], [140.0, 115.0])
        self.assertEqual(d["resolved_bbox"], [100, 100, 180, 130])
        self.assertEqual(d["action"]["target"]["by"], "index")


class TestBindAndExecute(unittest.TestCase):
    def setUp(self):
        self.els = standard_elements()

    def test_ok_executes_immediately_with_zero_sleep(self):
        binder = FireTimeBinder()
        calls = {"exec": [], "sleep": 0, "snap": 0}
        world = {"els": standard_elements()}

        def snap():
            calls["snap"] += 1
            return packet(world["els"])

        def execute(action):
            calls["exec"].append(action)
            # world must not have moved between bind and execute
            fresh = snap()
            centre = fresh.ui_elements[0].center()
            self.assertEqual((action.x, action.y), (centre.x, centre.y))
            return ok_result(action)

        def sleep(seconds):
            calls["sleep"] += 1

        action = MotorAction(action_type=ActionType.CLICK, target=TargetRef.by_text("保存"))
        bound, result = binder.bind_and_execute(action, snap, execute, sleep_fn=sleep)
        self.assertEqual(bound.status, "ok")
        self.assertIsNotNone(result)
        self.assertEqual(result.verdict, "verified")
        self.assertEqual(len(calls["exec"]), 1)
        self.assertEqual(calls["exec"][0].x, 140.0)
        self.assertEqual(calls["exec"][0].y, 115.0)
        self.assertEqual(calls["sleep"], 0)
        self.assertEqual(calls["snap"], 2)  # one in bind + one inside execute
        self.assertEqual(binder.stats["executed"], 1)
        self.assertIsNone(action.x)  # original untouched

    def test_non_ok_never_calls_execute(self):
        binder = FireTimeBinder()
        executed = {"n": 0}

        def execute(action):
            executed["n"] += 1
            return ok_result(action)

        cases = [
            (TargetRef.by_index(99), "lost"),          # missing
            (TargetRef.by_text("确定"), "ambiguous"),  # twins
            (TargetRef.by_point(3000, 3000), "lost"),  # severe out of screen
        ]
        for target, expected_status in cases:
            action = MotorAction(action_type=ActionType.CLICK, target=target)
            bound, result = binder.bind_and_execute(action, lambda: packet(self.els), execute, sleep_fn=lambda s: None)
            self.assertEqual(bound.status, expected_status, msg=str(target))
            self.assertIsNone(result)
        self.assertEqual(executed["n"], 0)

    def test_unsafe_never_calls_execute(self):
        binder = FireTimeBinder(forbidden_boxes=[BBox(100, 100, 80, 30)])
        executed = {"n": 0}
        bound, result = binder.bind_and_execute(
            MotorAction(action_type=ActionType.CLICK, target=TargetRef.by_index(1)),
            lambda: packet(self.els),
            lambda a: executed.__setitem__("n", executed["n"] + 1) or ok_result(a),
        )
        self.assertEqual(bound.status, "unsafe")
        self.assertIsNone(result)
        self.assertEqual(executed["n"], 0)

    def test_disabled_never_calls_execute(self):
        els = [make_el(1, "保存", 100, 100, enabled=False)]
        binder = FireTimeBinder()
        executed = {"n": 0}
        bound, result = binder.bind_and_execute(
            MotorAction(action_type=ActionType.CLICK, target=TargetRef.by_index(1)),
            lambda: packet(els),
            lambda a: executed.__setitem__("n", executed["n"] + 1) or ok_result(a),
        )
        self.assertEqual(bound.status, "disabled")
        self.assertIsNone(result)
        self.assertEqual(executed["n"], 0)

    def test_second_call_after_world_moves_uses_new_position(self):
        binder = FireTimeBinder()
        world = {"els": standard_elements()}
        seen = []

        def execute(action):
            seen.append((action.x, action.y))
            return ok_result(action)

        action = MotorAction(action_type=ActionType.CLICK, target=TargetRef.by_text("保存"))
        b1, _ = binder.bind_and_execute(action, lambda: packet(world["els"]), execute)
        self.assertEqual((b1.point.x, b1.point.y), (140.0, 115.0))
        # 5 seconds later the window has moved
        world["els"] = [make_el(1, "保存", 900, 700, aid="btnSave")]
        b2, _ = binder.bind_and_execute(action, lambda: packet(world["els"]), execute)
        self.assertEqual((b2.point.x, b2.point.y), (940.0, 715.0))
        self.assertEqual(seen, [(140.0, 115.0), (940.0, 715.0)])

    def test_execute_result_propagates_failure(self):
        binder = FireTimeBinder()
        bound, result = binder.bind_and_execute(
            MotorAction(action_type=ActionType.CLICK, target=TargetRef.by_index(1)),
            lambda: packet(self.els),
            fail_result,
        )
        self.assertEqual(bound.status, "ok")
        self.assertIsNotNone(result)
        self.assertFalse(result.ok)
        self.assertEqual(result.verdict, "failed")

    def test_bind_and_execute_no_coordinate_action_runs(self):
        binder = FireTimeBinder()
        ran = {"n": 0}

        def execute(action):
            ran["n"] += 1
            return ok_result(action)

        bound, result = binder.bind_and_execute(
            MotorAction(action_type=ActionType.WAIT, duration_ms=50), lambda: packet(self.els), execute
        )
        self.assertEqual(bound.status, "ok")
        self.assertIsNotNone(result)
        self.assertEqual(ran["n"], 1)


if __name__ == "__main__":
    unittest.main()
