# -*- coding: utf-8 -*-
"""spatial_calibration 纯内存离线测试（零窗口、零外部文件、零真实输入）。"""
from __future__ import annotations

import copy
import itertools
from dataclasses import dataclass

import pytest

from neurocu.cognition.resolver import TargetResolution
from neurocu.contracts import BBox, Point, TargetRef, UIElement
from neurocu.label_geometry_resolver import resolve_with_label_geometry
from neurocu.spatial_calibration import (
    OffsetTransform,
    auto_calibrate,
    collect_name_anchors,
    estimate_offset_transform,
    resolve_with_auto_calibration,
)


@dataclass
class _FakeOcrToken:
    text: str
    bbox: BBox


def _el(index: int, name: str, x: int, y: int, w: int = 40, h: int = 24, ct: str = "Text") -> UIElement:
    return UIElement(index=index, name=name, control_type=ct, bbox=BBox(x, y, w, h))


def _pair(ux: float, uy: float, ox: float, oy: float) -> tuple[tuple[float, float], tuple[float, float]]:
    return ((ux, uy), (ox, oy))


def test_hand_computed_three_anchors_offset_20_minus_10():
    pairs = [_pair(120 + dx, 100 + dy, 100 + dx, 110 + dy) for dx, dy in ((0, 0), (50, 10), (90, -5))]
    tf = estimate_offset_transform(pairs)
    assert tf.applied is True and tf.reason == "ok"
    assert tf.dx == pytest.approx(20.0) and tf.dy == pytest.approx(-10.0)
    assert tf.inliers == 3 and tf.total_anchors == 3
    assert tf.to_uia_point(100, 110) == pytest.approx((120.0, 100.0))


def test_outlier_offset_500_300_rejected_by_max_limit_and_voting():
    pairs = [_pair(100 + dx, 100 + dy, 80 + dx, 110 + dy) for dx, dy in ((0, 0), (60, 0), (0, 40))]
    pairs.append(_pair(700, 500, 200, 200))
    tf = estimate_offset_transform(pairs)
    assert tf.applied and tf.inliers == 3 and tf.total_anchors == 4
    assert tf.dx == pytest.approx(20.0) and tf.dy == pytest.approx(-10.0)


def test_inlier_offset_outlier_within_max_offset_still_loses_vote():
    pairs = [_pair(120, 100, 100, 110), _pair(121, 100, 101, 110), _pair(300, 200, 250, 170)]
    tf = estimate_offset_transform(pairs)
    assert tf.applied and tf.inliers == 2 and tf.total_anchors == 3
    assert tf.dx == pytest.approx(20.0) and tf.dy == pytest.approx(-10.0)


def test_too_few_anchors_returns_identity_with_zero_inliers():
    tf = estimate_offset_transform([_pair(120, 100, 100, 100)])
    assert tf == OffsetTransform(0.0, 0.0, False, 0, 1, "too_few_anchors")
    assert tf.to_uia_point(33.0, 44.0) == (33.0, 44.0)
    tf2 = estimate_offset_transform([], min_anchors=1)
    assert not tf2.applied and tf2.reason == "too_few_anchors" and tf2.total_anchors == 0
    tf3 = estimate_offset_transform([_pair(120, 100, 100, 100), _pair(50, 50, 40, 40)], min_anchors=3)
    assert tf3.reason == "too_few_anchors" and tf3.total_anchors == 2


def test_non_numeric_and_non_finite_pairs_skipped():
    pairs = [
        _pair(120, 100, 100, 100), _pair(121, 100, 101, 100),
        ("bad", (1, 2)), ((1, 2), None), (1, 2, 3),
        ((float("nan"), 1), (2, 2)), ((3, float("inf")), (2, 2)),
        ((True, 2), (1, 2)), None,
    ]
    tf = estimate_offset_transform(pairs)
    assert tf.applied and tf.total_anchors == 2 and tf.inliers == 2
    assert tf.dx == pytest.approx(20.0)


def test_all_offsets_exceed_max_offset_returns_identity():
    pairs = [_pair(200, 100, 100, 100), _pair(201, 100, 101, 100)]
    tf = estimate_offset_transform(pairs, max_offset_px=80.0)
    assert not tf.applied and tf.dx == 0.0 and tf.dy == 0.0
    assert tf.reason == "offset_exceeds_limit" and tf.to_uia_point(10, 20) == (10, 20)


def test_refined_median_offset_rechecked_against_max_offset():
    pairs = [_pair(148, 0, 100, 0), _pair(165, 0, 100, 0)]
    tf = estimate_offset_transform(pairs, max_offset_px=50.0, tolerance_px=20.0)
    assert not tf.applied and tf.reason == "offset_exceeds_limit"
    assert tf.dx == 0.0 and tf.dy == 0.0


def test_low_inlier_ratio_returns_identity():
    pairs = [_pair(110, 0, 100, 0), _pair(85, 0, 100, 0), _pair(122, 0, 100, 0)]
    tf = estimate_offset_transform(pairs)
    assert not tf.applied and tf.dx == 0.0 and tf.dy == 0.0
    assert tf.reason == "low_inlier_ratio" and tf.total_anchors == 3
    assert tf.to_uia_point(7.0, 8.0) == (7.0, 8.0)


def test_inlier_count_below_custom_min_anchors_rejected():
    pairs = [_pair(120, 100, 100, 100), _pair(120, 100, 100, 100),
             _pair(155, 100, 100, 100), _pair(75, 100, 100, 100)]
    tf = estimate_offset_transform(pairs, min_anchors=3)
    assert not tf.applied and tf.reason == "low_inlier_ratio" and tf.inliers == 2


def test_negligible_offset_under_1px_not_applied():
    pairs = [_pair(100.3, 100.1, 100.0, 100.0), _pair(200.2, 200.1, 200.0, 200.0)]
    tf = estimate_offset_transform(pairs)
    assert not tf.applied and tf.reason == "negligible_offset"
    assert tf.dx == 0.0 and tf.dy == 0.0 and tf.to_uia_point(1.5, 2.5) == (1.5, 2.5)


def test_offset_exactly_1px_is_applied():
    pairs = [_pair(101.0, 100.0, 100.0, 100.0), _pair(201.0, 200.0, 200.0, 200.0)]
    tf = estimate_offset_transform(pairs)
    assert tf.applied and tf.dx == pytest.approx(1.0) and tf.dy == pytest.approx(0.0)


def test_tie_break_prefers_smaller_hypot_when_counts_equal():
    pairs = [_pair(130, 100, 100, 100), _pair(130.5, 100, 100.5, 100),
             _pair(110, 100, 100, 100), _pair(110.5, 100, 100.5, 100)]
    tf = estimate_offset_transform(pairs, tolerance_px=1.0, min_inlier_ratio=0.5)
    assert tf.applied and tf.dx == pytest.approx(10.0)


def test_median_refinement_and_inclusive_tolerance_boundary():
    pairs = [
        ((118.0, 91.0), (100.0, 100.0)),
        ((120.0, 90.0), (100.0, 100.0)),
        ((122.0, 89.0), (100.0, 100.0)),
        ((130.0, 95.0), (100.0, 100.0)),
    ]
    tf = estimate_offset_transform(pairs, tolerance_px=10.0, min_inlier_ratio=0.5)
    assert tf.applied and tf.dx == pytest.approx(21.0) and tf.dy == pytest.approx(-9.5)
    assert tf.inliers == 4 and tf.total_anchors == 4

    edge = estimate_offset_transform([_pair(120, 0, 100, 0), _pair(130, 0, 100, 0)], tolerance_px=10.0)
    assert edge.inliers == 2 and edge.applied


def test_shuffle_invariance_under_fixed_tie_rules():
    base = [
        _pair(120, 100, 100, 110), _pair(122, 99, 101, 110),
        _pair(119, 101, 100, 111), _pair(160, 100, 100, 100),
        _pair(100, 160, 100, 100),
    ]
    expected = estimate_offset_transform(base, tolerance_px=3.0)
    assert expected.applied and expected.inliers == 3
    for perm in itertools.permutations(base):
        assert estimate_offset_transform(perm, tolerance_px=3.0) == expected


def test_collect_name_anchors_unique_both_sides_len2_sorted_and_normalized():
    els = [
        _el(1, " 密码 ", 300, 300), _el(2, "账号", 300, 200),
        _el(3, "Save", 500, 500), _el(4, "", 0, 0), _el(5, "1", 10, 10),
        _el(6, "确定", 10, 400), _el(7, "确定", 60, 400),
    ]
    ocr = [
        (" 密 码 ", [265, 328, 40, 24]), _FakeOcrToken(" 账号", BBox(265, 228, 40, 24)),
        {"text": "save", "bbox": [465, 528, 40, 24]}, ("确定", [0, 430, 30, 20]),
        ("1", [5, 20, 10, 10]), ("只OCR有", [1, 2, 10, 10]),
    ]
    anchors = collect_name_anchors(els, ocr)
    names_order = ["save", "密码", "账号"]
    expected_centers = {
        "save": ((520.0, 512.0), (485.0, 540.0)),
        "密码": ((320.0, 312.0), (285.0, 340.0)),
        "账号": ((320.0, 212.0), (285.0, 240.0)),
    }
    assert anchors == [expected_centers[k] for k in names_order]


def test_collect_name_anchors_excludes_ocr_duplicates_and_counts_normalization_collisions():
    els = [_el(1, "确定", 10, 10), _el(2, "Open", 50, 50), _el(3, "open", 90, 50)]
    ocr = [("确定", [0, 0, 20, 20]), (" 确 定 ", [30, 0, 20, 20]), ("open", [50, 50, 20, 20])]
    assert collect_name_anchors(els, ocr) == []


def test_collect_name_anchors_skips_missing_bbox_and_caps_at_20_sorted():
    els = [_el(i, f"n{i:02d}", i * 50, 0) for i in range(30)]
    els.append(UIElement(index=99, name="坏框", control_type="Text", bbox=None))  # type: ignore[arg-type]
    ocr = [(f"N{i:02d}", [i * 50 - 5, -2, 40, 24]) for i in range(30)]
    ocr.append(("坏框", [1, 2]))  # invalid bbox width/height
    anchors = collect_name_anchors(els, ocr)
    assert len(anchors) == 20
    assert anchors[0] == ((20.0, 12.0), (15.0, 10.0))


def _login_fixture():
    label_user = _el(1, "账号", 300, 200, 40, 24, ct="Text")
    edit_user = _el(2, "", 360, 198, 160, 28, ct="Edit")
    label_pwd = _el(3, "密码", 300, 300, 40, 24, ct="Text")
    edit_pwd = _el(4, "", 360, 298, 160, 28, ct="Edit")
    elements = [label_user, edit_user, label_pwd, edit_pwd]
    # OCR 整体平移 (-35, +28)：OCR = UIA + (-35, +28)，期望校准 dx=+35, dy=-28
    ocr = [
        ("账号", BBox(265, 228, 40, 24)),
        _FakeOcrToken("密码", BBox(265, 328, 40, 24)),
        ("无关噪声", [900, 900, 50, 20]),
    ]
    return elements, edit_user, edit_pwd, ocr


def test_auto_calibrate_estimates_inverse_shift():
    elements, _, _, ocr = _login_fixture()
    tf = auto_calibrate(elements, ocr)
    assert tf.applied and tf.dx == pytest.approx(35.0) and tf.dy == pytest.approx(-28.0)
    assert tf.inliers == 2 and tf.total_anchors == 2


def test_uncalibrated_mispicks_wrong_edit_vs_auto_calibrated_hits_target_edit():
    elements, edit_user, edit_pwd, ocr = _login_fixture()
    raw = resolve_with_label_geometry("账号输入", elements, ocr_tokens=ocr)
    assert raw.found and raw.element is edit_pwd and raw.element is not edit_user

    got = resolve_with_auto_calibration("账号输入", elements, ocr_tokens=ocr)
    assert got.found and got.element is edit_user and got.reason == "label_geometry"


def test_auto_calibration_pure_no_input_mutation_and_repeatable():
    elements, edit_user, _, ocr = _login_fixture()
    els_snap = copy.deepcopy(elements)
    ocr_snap = copy.deepcopy(ocr)
    r1 = resolve_with_auto_calibration("账号输入", elements, ocr_tokens=ocr)
    r2 = resolve_with_auto_calibration("账号输入", elements, ocr_tokens=ocr)
    assert r1.element is edit_user and r2.element is edit_user
    assert r1 == r2 and r1.to_dict() == r2.to_dict()
    assert elements == els_snap and ocr == ocr_snap
    assert repr(ocr) == repr(ocr_snap) and repr(elements) == repr(els_snap)


def test_empty_or_none_ocr_tokens_passthrough_unchanged():
    elements, _, _, _ = _login_fixture()
    for empty in (None, []):
        expected = resolve_with_label_geometry("账号输入", elements, None)
        got = resolve_with_auto_calibration("账号输入", elements, ocr_tokens=empty)
        assert got == expected and not got.found and got.reason == "label_geometry_no_anchor"


def test_generator_ocr_tokens_supported():
    elements, edit_user, _, ocr = _login_fixture()
    got = resolve_with_auto_calibration("账号输入", elements, ocr_tokens=(t for t in ocr))
    assert got.found and got.element is edit_user


def test_existing_resolver_direct_hit_bypasses_geometry_and_calibration():
    elements, _, _, ocr = _login_fixture()
    sentinel = TargetResolution(found=True, point=Point(1.0, 2.0), confidence=1.0, reason="custom_hit")
    calls = []

    def custom(ref: TargetRef, els):
        calls.append((ref.value, len(els)))
        return sentinel

    got = resolve_with_auto_calibration("账号输入", elements, ocr_tokens=ocr, existing_resolver=custom)
    assert got is sentinel and calls == [("账号输入", len(elements))]


def test_max_offset_and_max_distance_and_point_fallback_forwarded():
    elements, _, edit_pwd, ocr = _login_fixture()
    capped = resolve_with_auto_calibration("账号输入", elements, ocr_tokens=ocr, max_offset_px=20.0)
    raw = resolve_with_label_geometry("账号输入", elements, ocr_tokens=ocr)
    assert capped == raw and capped.element is edit_pwd

    too_strict_dist = resolve_with_auto_calibration("账号输入", elements, ocr_tokens=ocr, max_distance_px=50.0)
    assert not too_strict_dist.found

    labels_only = [elements[0], elements[2]]
    pt = resolve_with_auto_calibration("账号输入", labels_only, ocr_tokens=ocr, allow_point_fallback=True)
    assert pt.found and pt.element is None and pt.reason == "label_geometry_point_fallback"
    assert BBox(300, 200, 40, 24).contains(pt.point.x, pt.point.y)


def test_insufficient_unique_anchors_falls_back_to_uncalibrated_tokens():
    label_user = _el(1, "账号", 300, 200, 40, 24, ct="Text")
    edit_user = _el(2, "", 360, 198, 160, 28, ct="Edit")
    ocr = [("账号", BBox(265, 228, 40, 24))]
    tf = auto_calibrate([label_user, edit_user], ocr)
    assert not tf.applied and tf.reason == "too_few_anchors"
    got = resolve_with_auto_calibration("账号输入", [label_user, edit_user], ocr_tokens=ocr)
    raw = resolve_with_label_geometry("账号输入", [label_user, edit_user], ocr_tokens=ocr)
    assert got == raw and not got.found


def test_auto_calibrate_accepts_positional_or_keyword_max_offset():
    elements, _, _, ocr = _login_fixture()
    assert not auto_calibrate(elements, ocr, 10.0).applied
    assert auto_calibrate(elements, ocr, max_offset_px=80.0).applied
