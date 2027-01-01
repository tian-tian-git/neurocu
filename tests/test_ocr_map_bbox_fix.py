# -*- coding: utf-8 -*-
"""R3 任务一：map_bbox_to_screen 高 DPI 小框不塌缩且角点外包覆盖回归测试。"""
from __future__ import annotations

import pytest

from neurocu.contracts import BBox
from neurocu.ocr import map_bbox_to_screen
from neurocu.ocr.types_def import OcrLineBox, OcrResult, OcrWordBox
from neurocu.ocr.grounding import map_ocr_result_to_screen


@pytest.mark.parametrize("scale", [1.25, 1.5, 2.0])
@pytest.mark.parametrize("img_box", [BBox(1, 1, 1, 1), BBox(3, 7, 1, 10), BBox(9, 4, 10, 1), BBox(11, 13, 1, 1)])
def test_small_box_never_collapses_and_covers_corners(scale, img_box):
    origin = BBox(137, 83, 500, 400)  # 非整原点偏移，放大微小框错位风险
    m = map_bbox_to_screen(img_box, origin, scale=scale)
    assert m.w >= 1 and m.h >= 1
    fx1 = origin.x + img_box.x / scale
    fx2 = origin.x + img_box.x2 / scale
    fy1 = origin.y + img_box.y / scale
    fy2 = origin.y + img_box.y2 / scale
    # 映射后的外包框必须完整覆盖原始浮点映射区间（外包含义），且坐标无半像素错配
    assert m.x <= fx1 + 1e-9 and m.x2 >= fx2 - 1e-9
    assert m.y <= fy1 + 1e-9 and m.y2 >= fy2 - 1e-9


def test_explicit_examples_from_r3_brief():
    assert map_bbox_to_screen(BBox(1, 1, 1, 1), BBox(0, 0, 0, 0), 2.0) == BBox(0, 0, 1, 1)
    assert map_bbox_to_screen(BBox(3, 3, 1, 1), BBox(0, 0, 0, 0), 2.0) == BBox(1, 1, 1, 1)


def test_origin_none_and_to_screen_false_and_invalid_scale():
    m = map_bbox_to_screen(BBox(1, 1, 1, 1), None, scale=1.25)
    assert m.w >= 1 and m.h >= 1
    orig = BBox(3, 5, 1, 1)
    assert map_bbox_to_screen(orig, BBox(10, 10, 20, 20), 2.0, False) is orig
    with pytest.raises(ValueError):
        map_bbox_to_screen(orig, None, scale=-1)


def test_grounding_map_ocr_result_small_words_no_collapse_no_double_scale():
    words = [OcrWordBox("保", BBox(1, 1, 1, 10)), OcrWordBox("存", BBox(4, 1, 1, 1))]
    ln = OcrLineBox("保存", BBox(1, 1, 4, 10), words)
    r = OcrResult("保存", lines=[ln], scale=2.0, origin_bbox=BBox(211, 97, 400, 200), to_screen_coords=False)
    m = map_ocr_result_to_screen(r)
    assert all(w.bbox.w >= 1 and w.bbox.h >= 1 for w in m.words)
    assert all(mw.bbox.w >= 1 for mw in m.words) and m.to_screen_coords is True
    m2 = map_ocr_result_to_screen(m)
    assert [w.bbox.to_list() for w in m2.words] == [w.bbox.to_list() for w in m.words]
