"""离线 matcher 单测：跨词拼接、字符级索引回溯、干扰词优先级、anchor、scale/origin。"""
import unittest

from neurocu.contracts import BBox
from neurocu.ocr.types_def import OcrLineBox, OcrResult, OcrWordBox
from neurocu.ocr.grounding import (
    map_ocr_result_to_screen, match_text_in_ocr, normalize_for_match, resolve_click_point,
)


def make_ocr_result(lines_spec, text=None, scale=1.0, origin_bbox=None, to_screen_coords=False, engine_lang="zh-Hans-CN"):
    lines = []
    flat = []
    for words in lines_spec:
        wboxes = [OcrWordBox(t, BBox(*box)) for t, box in words]
        flat.extend(wboxes)
        if wboxes:
            u = wboxes[0].bbox
            for w in wboxes[1:]:
                u = u.union(w.bbox)
        else:
            u = BBox(0, 0, 0, 0)
        lines.append(OcrLineBox(text=" ".join(w.text for w in wboxes), bbox=u, words=wboxes))
    return OcrResult(text=" ".join(w.text for w in flat) if text is None else text,
                     lines=lines, engine_lang=engine_lang, scale=scale, origin_bbox=origin_bbox,
                     to_screen_coords=to_screen_coords)



class TestNormalize(unittest.TestCase):
    def test_fullwidth_to_halfwidth_and_lower(self):
        self.assertEqual(normalize_for_match("：Ａｐｐｒｏｖｅ ４２"), ":approve42")

    def test_all_whitespace_removed(self):
        self.assertEqual(normalize_for_match("保\t存 \n Save\u3000"), "保存save")

    def test_punctuation_unified(self):
        self.assertEqual(normalize_for_match("¥1，299．00"), "¥1,299.00")
        self.assertEqual(normalize_for_match("提交订单！"), "提交订单!")

    def test_empty_and_none(self):
        self.assertEqual(normalize_for_match(""), "")
        self.assertEqual(normalize_for_match(None), "")


class TestExactAndBacktracking(unittest.TestCase):
    def test_cross_word_union_not_first_word(self):
        r = make_ocr_result([[("Approve", (100, 50, 60, 20)), ("42", (166, 50, 22, 20))]])
        c = match_text_in_ocr("Approve 42", r, mode="exact")
        self.assertEqual(len(c), 1)
        self.assertEqual(c[0].bbox, BBox(100, 50, 88, 20))
        self.assertEqual(c[0].token_indices, [0, 1])
        self.assertTrue(c[0].exact)

    def test_digit_split_1_1_matches_11(self):
        r = make_ocr_result([[("Alpha", (10, 10, 40, 16)), ("1", (55, 10, 8, 16)), ("1", (68, 10, 8, 16))]])
        c = match_text_in_ocr("11", r, mode="exact")
        self.assertEqual(len(c), 1)
        self.assertEqual(c[0].bbox, BBox(55, 10, 21, 16))
        self.assertEqual(c[0].token_indices, [1, 2])

    def test_cross_line_compact_span(self):
        r = make_ocr_result([[("保", (20, 30, 20, 20))], [("存", (20, 60, 20, 20))]])
        c = match_text_in_ocr("保存", r, mode="exact")
        self.assertEqual(len(c), 1)
        self.assertEqual(c[0].bbox, BBox(20, 30, 20, 50))

    def test_compact_text_with_spaces_and_fullwidth(self):
        r = make_ocr_result([[("提", (10, 10, 20, 20)), ("交", (40, 10, 20, 20))]],
                            text="提 交")
        self.assertEqual(len(match_text_in_ocr("提交", r, mode="exact")), 1)

    def test_chinese_punctuation_ocr_variant(self):
        r = make_ocr_result([[("¥", (10, 10, 12, 20)), ("1", (24, 10, 8, 20)),
                              ("，", (34, 10, 6, 20)), ("299", (42, 10, 30, 20)),
                              ("．", (74, 10, 4, 20)), ("00", (80, 10, 20, 20))]])
        c = match_text_in_ocr("¥1,299.00", r, mode="exact")
        self.assertEqual(len(c), 1)
        self.assertEqual(c[0].bbox, BBox(10, 10, 90, 20))

    def test_word_boundary_alignment_ranks_standalone_first(self):
        r = make_ocr_result([
            [("保存", (10, 10, 40, 20))],
            [("另存为", (10, 60, 60, 20))],
            [("保存并关闭", (10, 110, 100, 20))],
        ])
        cands = match_text_in_ocr("保存", r, mode="exact")
        self.assertGreaterEqual(len(cands), 2)
        self.assertEqual(cands[0].bbox, BBox(10, 10, 40, 20))
        self.assertTrue(cands[0].word_boundary_aligned)
        self.assertFalse(any(c.bbox == BBox(10, 60, 60, 20) for c in cands))

    def test_distractor_delete_vs_confirm_delete(self):
        r = make_ocr_result([
            [("确认删除", (10, 20, 80, 20))],
            [("删除", (10, 80, 40, 20))],
            [("删除文件", (10, 140, 80, 20))],
        ])
        res = resolve_click_point("删除", r)
        self.assertTrue(res["found"])
        self.assertEqual(res["bbox_screen"], [10, 80, 40, 20])

    def test_area_reasonableness_demotes_multiline_span(self):
        r = make_ocr_result([
            [("保", (10, 10, 20, 20))],
            [("存", (10, 200, 20, 20))],
            [("保", (10, 300, 20, 20)), ("存", (40, 300, 20, 20))],
        ])
        c = match_text_in_ocr("保存", r, mode="exact")
        self.assertEqual(len(c), 2)
        # 同行紧邻的并集面积远小于跨 190px 两行的并集，应排在首位
        self.assertEqual(c[0].token_indices, [2, 3])
        self.assertLess(c[0].area_penalty, c[1].area_penalty)

    def test_empty_query_and_no_match(self):
        r = make_ocr_result([[("保存", (10, 10, 40, 20))]])
        self.assertEqual(match_text_in_ocr("", r), [])
        self.assertEqual(match_text_in_ocr(None, r), [])
        self.assertFalse(resolve_click_point("取消", r)["found"])
        self.assertEqual(resolve_click_point("", r)["reason"], "empty_query")

    def test_line_only_fallback_when_no_words(self):
        r = make_ocr_result([])
        r.text = "确定 OK"
        from neurocu.ocr.types_def import OcrLineBox
        r.lines = [OcrLineBox(text="确定 OK", bbox=BBox(30, 40, 90, 25), words=[])]
        res = resolve_click_point("确定OK", r)
        self.assertTrue(res["found"])
        self.assertEqual(res["bbox_screen"], [30, 40, 90, 25])


class TestFuzzy(unittest.TestCase):
    def test_edit_distance_one_ok_to_0k(self):
        r = make_ocr_result([[("确", (10, 10, 20, 20)), ("定", (32, 10, 20, 20)), ("0K", (56, 10, 30, 20))]])
        c = match_text_in_ocr("确定 OK", r, mode="auto")
        self.assertTrue(c)
        self.assertEqual(c[0].edit_distance, 1)
        self.assertFalse(c[0].exact)
        self.assertGreater(c[0].confidence, 0.6)
        self.assertLess(c[0].confidence, 0.9)

    def test_exact_beats_fuzzy(self):
        r = make_ocr_result([[("保存", (10, 10, 40, 20))], [("保村", (10, 60, 40, 20))]])
        c = match_text_in_ocr("保存", r, mode="auto")
        self.assertTrue(c[0].exact)
        self.assertEqual(c[0].bbox, BBox(10, 10, 40, 20))
        self.assertTrue(any((not x.exact) and x.bbox == BBox(10, 60, 40, 20) for x in c))

    def test_no_fuzzy_for_edit_distance_two(self):
        from neurocu.ocr.grounding import _levenshtein_le1
        self.assertIsNone(_levenshtein_le1("保存", "另存为"))
        self.assertEqual(_levenshtein_le1("保存", "保村"), 1)
        self.assertIsNone(_levenshtein_le1("保存", "取消按钮"))

    def test_mode_exact_excludes_fuzzy(self):
        r = make_ocr_result([[("0K", (10, 10, 30, 20))]])
        self.assertEqual(match_text_in_ocr("OK", r, mode="exact"), [])
        cands = match_text_in_ocr("OK", r, mode="fuzzy")
        self.assertTrue(cands)
        self.assertTrue(any(c.matched_text == "0K" and c.edit_distance == 1 for c in cands))

    def test_invalid_mode_raises(self):
        with self.assertRaises(ValueError):
            match_text_in_ocr("保存", make_ocr_result([[("保存", (0, 0, 10, 10))]]), mode="unknown")


class TestCoordinates(unittest.TestCase):
    def test_screen_offset_and_anchor(self):
        r = make_ocr_result([[("保存", (10, 20, 60, 30))]])
        c = resolve_click_point("保存", r, screen_offset=(100, 50), anchor="center")
        self.assertEqual(c["bbox_screen"], [110, 70, 60, 30])
        self.assertEqual((c["x"], c["y"]), (140, 85))
        left = resolve_click_point("保存", r, screen_offset=(100, 50), anchor="left")
        right = resolve_click_point("保存", r, screen_offset=(100, 50), anchor="right")
        self.assertLess(left["x"], c["x"])
        self.assertGreater(right["x"], c["x"])
        self.assertEqual(left["y"], right["y"])
        for res in (c, left, right):
            bb = res["bbox_screen"]
            self.assertTrue(bb[0] <= res["x"] < bb[0] + bb[2])
            self.assertTrue(bb[1] <= res["y"] < bb[1] + bb[3])

    def test_invalid_anchor_raises(self):
        r = make_ocr_result([[("保存", (10, 20, 60, 30))]])
        with self.assertRaises(ValueError):
            resolve_click_point("保存", r, anchor="top")

    def test_scale_inverse_mapping_high_dpi(self):
        r = make_ocr_result([[("保存", (160, 300, 120, 40))]], scale=2.0)
        res = resolve_click_point("保存", r, scale=2.0)
        self.assertEqual(res["bbox_screen"], [80, 150, 60, 20])
        self.assertEqual((res["x"], res["y"]), (110, 160))

    def test_origin_bbox_plus_screen_offset(self):
        r = make_ocr_result([[("保存", (20, 30, 60, 20))]],
                            origin_bbox=BBox(100, 200, 0, 0), scale=2.0)
        res = resolve_click_point("保存", r, screen_offset=(5, 7), scale=2.0)
        self.assertEqual(res["bbox_screen"], [115, 222, 30, 10])

    def test_already_mapped_sideband_result_not_double_scaled(self):
        # OcrSideband 输出：框已除以 scale 且 to_screen_coords=True
        r = make_ocr_result([[("保存", (80, 150, 60, 20))]], scale=2.0,
                            origin_bbox=BBox(0, 0, 0, 0), to_screen_coords=True)
        res = resolve_click_point("保存", r, scale=2.0)
        self.assertEqual(res["bbox_screen"], [80, 150, 60, 20])

    def test_result_dict_contract(self):
        r = make_ocr_result([[("保存", (10, 20, 60, 30))]])
        res = resolve_click_point("保存", r)
        self.assertEqual(set(["found", "x", "y", "bbox_screen", "confidence", "matched_text", "reason"]),
                         set(res.keys()) & set(["found", "x", "y", "bbox_screen", "confidence", "matched_text", "reason"]))
        self.assertIsInstance(res["x"], int)
        self.assertIsInstance(res["y"], int)
        self.assertEqual(res["reason"], "exact")
        self.assertEqual(res["matched_text"], "保存")


if __name__ == "__main__":
    unittest.main()

class TestSaveDistractorsAndResultMap(unittest.TestCase):
    def test_query_save_not_misclick_save_as_or_save_and_close(self):
        r = make_ocr_result([[
            ("另存为", (50, 60, 70, 24)),
            ("保存", (200, 60, 50, 24)),
            ("保存并关闭", (310, 60, 120, 24)),
        ]])
        pt = resolve_click_point("保存", r)
        self.assertTrue(pt["found"])
        # 必须命中中间独立「保存」按钮框 [200,60,250,84]，而不是「另存为」或「保存并关闭」
        self.assertEqual(pt["bbox_screen"], [200, 60, 50, 24])
        self.assertTrue(200 <= pt["x"] <= 250)
        self.assertEqual(pt["reason"], "exact")

    def test_cross_word_char_index_backtrack_and_map_ocr_result_to_screen(self):
        r = make_ocr_result(
            [[("Approve", (100, 40, 70, 20)), ("42", (176, 40, 24, 20))]],
            scale=2.0,
            origin_bbox=BBox(1000, 500, 800, 600),
        )
        cands = match_text_in_ocr("Approve 42", r)
        self.assertTrue(cands)
        # 跨两个 word 回溯后 bbox 必须并集两个词框 [100,40,174,60]
        self.assertEqual(cands[0].bbox.to_list(), [100, 40, 200, 60])
        mapped = map_ocr_result_to_screen(r)
        self.assertTrue(mapped.to_screen_coords)
        # 宽 74/scale2=37、高 20/scale2=10，映射后左下角原点在 (1000+100/2, 500+40/2)=(1050,520)
        self.assertEqual(mapped.lines[0].bbox.to_list(), [1050, 520, 1100, 530])
        # 已映射结果再次 map 不得二次除 scale
        pt = resolve_click_point("Approve 42", mapped)
        self.assertTrue(pt["found"])
        self.assertTrue(1050 <= pt["x"] <= 1100 and 520 <= pt["y"] <= 530)

