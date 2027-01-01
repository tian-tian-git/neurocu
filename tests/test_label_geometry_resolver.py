# -*- coding: utf-8 -*-
"""resolve_with_label_geometry 纯内存离线测试（零窗口、零外部文件、零随机）。"""
from __future__ import annotations

from dataclasses import dataclass

import pytest

from neurocu.cognition.resolver import TargetResolution, resolve_target_in_elements
from neurocu.contracts import BBox, Point, TargetRef, UIElement
from neurocu.label_geometry_resolver import resolve_with_label_geometry


@dataclass
class _FakeOcrToken:
    text: str
    bbox: BBox


def _el(index: int, name: str, x: int, y: int, w: int = 80, h: int = 28, ct: str = "Button") -> UIElement:
    return UIElement(index=index, name=name, control_type=ct, bbox=BBox(x, y, w, h))


def test_direct_name_hit_identical_to_default_resolver():
    els = [_el(1, "取消", 10, 10), _el(2, "保存", 200, 200)]
    expected = resolve_target_in_elements(TargetRef.by_name("保存"), els)
    got = resolve_with_label_geometry("保存", els, ocr_tokens=[("保存", BBox(999, 999, 40, 20))])
    assert expected.found and got == expected
    assert got.element is els[1] and got.reason.startswith("matched_")


def test_direct_name_hit_skips_fallback_even_with_better_geometry():
    named = _el(1, "保存", 800, 800)
    unnamed = _el(2, "", 120, 100)
    got = resolve_with_label_geometry("保存", [named, unnamed], ocr_tokens=[("保存", BBox(10, 100, 40, 24))])
    assert got.found and got.element is named and got.reason != "label_geometry"


def test_existing_resolver_custom_wins_and_receives_target_ref():
    els = [_el(1, "icon", 100, 100)]
    sentinel = TargetResolution(found=True, point=Point(5.0, 6.0), confidence=1.0, reason="custom")
    calls = []

    def custom(ref, elements):
        calls.append((ref, list(elements)))
        return sentinel

    got = resolve_with_label_geometry("保存", els, ocr_tokens=[("保存", BBox(90, 100, 40, 24))],
                                      existing_resolver=custom)
    assert got is sentinel and len(calls) == 1
    assert isinstance(calls[0][0], TargetRef) and calls[0][0].value == "保存"


def test_existing_resolver_miss_triggers_geometry_fallback():
    btn = _el(7, "", 160, 100)
    els = [btn]

    def miss_resolver(ref, elements):
        return resolve_target_in_elements(ref, elements)

    got = resolve_with_label_geometry("保存", els, ocr_tokens=[("保存", BBox(100, 100, 40, 24))],
                                      existing_resolver=miss_resolver)
    assert got.found and got.element is btn and got.reason == "label_geometry"


def test_button_right_of_save_label_selected():
    # 「保存」标签在左，匿名按钮紧邻其右侧同排（图标在左文字在右排布）
    btn = _el(3, "icon_btn_3", 156, 100, w=64, h=28, ct="Button")
    got = resolve_with_label_geometry("保存", [btn], ocr_tokens=[("保存", BBox(100, 102, 44, 24))])
    assert got.found and got.element is btn and got.bbox is btn.bbox
    assert got.point == btn.center() and got.confidence > 0.5


def test_button_overlapping_label_rel0_selected():
    btn = _el(4, "", 96, 96, w=96, h=32, ct="Button")
    got = resolve_with_label_geometry("导出", [btn], ocr_tokens=[("导出", BBox(104, 100, 40, 24))])
    assert got.found and got.element is btn and got.confidence == pytest.approx(0.85)


def test_edit_right_of_filename_label_selected():
    edit = _el(5, "", 180, 100, w=200, h=26, ct="Edit")
    decoy = _el(6, "其它", 600, 100, ct="Button")
    got = resolve_with_label_geometry("文件名", [decoy, edit], ocr_tokens=[("文件名", BBox(100, 102, 64, 22))])
    assert got.found and got.element is edit and got.reason == "label_geometry"


def test_edit_below_password_label_selected():
    edit = _el(8, "", 98, 150, w=180, h=26, ct="Edit")
    got = resolve_with_label_geometry("密码", [edit], ocr_tokens=[_FakeOcrToken("密码", BBox(100, 100, 40, 22))])
    assert got.found and got.element is edit


def test_control_type_case_and_control_suffix_and_non_interactive():
    pane = _el(1, "", 150, 100, ct="Pane")
    btn = _el(2, "", 150, 104, ct="buttoncontrol")
    got = resolve_with_label_geometry("保存", [pane, btn], ocr_tokens=[("保存", BBox(100, 104, 40, 22))])
    assert got.found and got.element is btn

    text_el = _el(3, "", 150, 100, ct="Text")
    got2 = resolve_with_label_geometry("保存", [text_el], ocr_tokens=[("保存", BBox(100, 104, 40, 22))])
    assert not got2.found and got2.element is None


def test_rel0_beats_closer_rel1_by_score_formula():
    l_box = BBox(100, 100, 40, 24)  # L center (120, 112)
    rel0_btn = _el(1, "", 104, 102, w=44, h=22)   # overlaps -> rel 0, center (126, 113)
    rel1_btn = _el(2, "", 140, 100, w=40, h=24)   # right same row -> rel 1, closer or similar dist
    got = resolve_with_label_geometry("保存", [rel1_btn, rel0_btn], ocr_tokens=[("保存", l_box)])
    assert got.found and got.element is rel0_btn
    # 显式核对 score 公式：rel0 score = 0*1000+dist0，rel1 score = 1000+dist1
    d0 = ((126 - 120) ** 2 + (113 - 112) ** 2) ** 0.5
    assert got.confidence == 0.85 and 0 * 1000.0 + d0 < 1 * 1000.0 + 20.0


def test_tie_break_by_original_list_index_not_ui_index():
    # 两个完全同位置同分候选：原始下标 0 胜出（即使其 UIElement.index 更大）
    a = _el(99, "", 150, 100)
    b = _el(1, "", 150, 100)
    els = [a, b]
    snap = list(els)
    got1 = resolve_with_label_geometry("保存", els, ocr_tokens=[("保存", BBox(100, 100, 40, 24))])
    got2 = resolve_with_label_geometry("保存", els, ocr_tokens=[("保存", BBox(100, 100, 40, 24))])
    assert got1.element is a and got2.element is a and els == snap


def test_max_distance_px_enforced():
    far_btn = _el(1, "", 500, 100)  # 距标签中心约 400px > 默认 240
    tok = [("保存", BBox(100, 100, 40, 24))]
    assert not resolve_with_label_geometry("保存", [far_btn], ocr_tokens=tok).found
    near_btn = _el(2, "", 160, 100)  # 中心距约 60px
    assert resolve_with_label_geometry("保存", [near_btn], ocr_tokens=tok).found
    assert not resolve_with_label_geometry("保存", [near_btn], ocr_tokens=tok, max_distance_px=10.0).found


def test_rel_score_9_abnormal_direction_not_selected():
    # 标签右上方远处：垂直中心距远超同排阈值且不相交 -> rel_score=9（dist 仍在 240 内也不选）
    weird = _el(1, "", 160, 0, w=40, h=20)
    got = resolve_with_label_geometry("保存", [weird], ocr_tokens=[("保存", BBox(100, 100, 40, 20))])
    assert not got.found and got.element is None


def test_ocr_token_tuple_xywh_and_dict_formats():
    btn = _el(1, "...", 156, 100)
    for tok in (("保存", [100, 102, 40, 22]), {"text": "保存", "bbox": BBox(100, 102, 40, 22)}):
        got = resolve_with_label_geometry("保存", [btn], ocr_tokens=[tok])
        assert got.found and got.element is btn


def test_label_matching_normalizes_case_ws_and_rejects_long_paragraph():
    btn = _el(1, "", 200, 100, ct="Button")
    # 长段落虽包含「保存」但长度比 < 0.5，不作锚点
    para = "如果你确认文件已经保存之后请不要忘记关闭窗口并通知管理员处理后续事项"
    assert not resolve_with_label_geometry("保存", [btn], ocr_tokens=[(para, BBox(100, 100, 40, 22))]).found
    # 大小写与空白规范化后相等（针对英文按钮标签）
    save_btn = _el(2, "", 200, 100)
    got = resolve_with_label_geometry("save", [save_btn], ocr_tokens=[("  SAVE ", BBox(120, 100, 50, 22))])
    assert got.found and got.element is save_btn


def test_empty_or_blank_query_rejected():
    assert not resolve_with_label_geometry("", [_el(1, "", 1, 1)], ocr_tokens=[]).found
    assert not resolve_with_label_geometry("   ", [_el(1, "保存", 1, 1)], ocr_tokens=[]).found


def test_default_no_point_fallback_returns_none_when_no_uia_candidate():
    got = resolve_with_label_geometry("保存", [], ocr_tokens=[("保存", BBox(100, 100, 40, 22))])
    assert not got.found and got.point is None and got.element is None
    # 非可交互控件在场也等同于无可交互候选
    pane = _el(1, "", 150, 100, ct="Group")
    got2 = resolve_with_label_geometry("保存", [pane], ocr_tokens=[("保存", BBox(100, 100, 40, 22))])
    assert not got2.found


def test_explicit_point_fallback_gives_low_confidence_point_inside_label():
    L = BBox(100, 100, 60, 24)
    got = resolve_with_label_geometry("保存", [], ocr_tokens=[("保存", L)],
                                      allow_point_fallback=True)
    assert got.found and got.element is None and got.bbox == L
    assert got.reason == "label_geometry_point_fallback"
    assert got.confidence < 0.5
    assert got.point is not None and L.contains(got.point.x, got.point.y)


def test_consecutive_calls_deterministic_and_inputs_untouched():
    els = [_el(1, "icon", 170, 100), _el(2, "", 156, 140)]
    ocr = [("保存", BBox(100, 100, 40, 24))]
    els_copy = list(els)
    ocr_copy = list(ocr)
    r1 = resolve_with_label_geometry("保存", els, ocr_tokens=ocr)
    r2 = resolve_with_label_geometry("保存", els, ocr_tokens=ocr)
    assert r1 == r2 and r1.to_dict() == r2.to_dict() and r1.element is r2.element
    assert els == els_copy and ocr == ocr_copy


def test_disabled_and_offscreen_controls_never_selected_by_geometry():
    disabled = _el(1, "", 156, 100)
    disabled.is_enabled = False
    offscreen = _el(2, "", 156, 100)
    offscreen.is_offscreen = True
    got = resolve_with_label_geometry("保存", [disabled, offscreen],
                                      ocr_tokens=[("保存", BBox(100, 100, 40, 24))])
    assert not got.found
