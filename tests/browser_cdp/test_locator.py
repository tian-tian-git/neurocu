"""离线单元测试：文本匹配打分、遮挡降权排序、坐标换算（不重复乘 dpr / 往返 ≤1px）。"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path


from neurocu.browser_cdp.locator import (  # noqa: E402
    DomCandidate, match_score, normalize_text, query_dom_targets, to_screen_point,
    css_viewport_to_screen_phys, screen_phys_to_css_viewport,
    screenshot_phys_to_css_viewport, css_viewport_to_screenshot_phys,
    css_page_to_viewport, css_viewport_to_page, COORDINATE_SPACE,
)


def make_candidate(**over) -> DomCandidate:
    base = dict(selector="#save", text="保存", role="button", tag="button",
                rect_css=[100.0, 200.0, 80.0, 40.0],
                rect_css_page=[100.0, 200.0, 80.0, 40.0],
                visible=True, enabled=True, device_pixel_ratio=1.0,
                scroll_x=0.0, scroll_y=0.0)
    base.update(over)
    return DomCandidate(**base)


class FakeCdp:
    def __init__(self, payload):
        self.payload = payload
        self.last_expression = None

    def evaluate(self, expression):
        self.last_expression = expression
        return self.payload


def js_payload(candidates, dpr=1.0, sx=0.0, sy=0.0):
    return {"dpr": dpr, "scroll_x": sx, "scroll_y": sy,
            "scanned": len(candidates), "total_nodes": len(candidates),
            "candidates": candidates}


def js_candidate(**over):
    base = dict(selector="#x", text="保存", role="button", tag="button",
                rect_css=[10.0, 20.0, 80.0, 40.0],
                rect_css_page=[10.0, 20.0, 80.0, 40.0],
                visible=True, enabled=True, occluded=False, in_viewport=True,
                score=1.0, matched_field="innerText")
    base.update(over)
    return base


class TestTextMatching(unittest.TestCase):
    def test_normalize_whitespace_case(self):
        self.assertEqual(normalize_text("  Save   As \n"), "save as")
        self.assertEqual(normalize_text(None), "")

    def test_exact_match_score_1(self):
        self.assertEqual(match_score("保存", "保存"), 1.0)
        self.assertEqual(match_score("Save", "  save "), 1.0)

    def test_cjk_word_boundary_prefix_07(self):
        self.assertEqual(match_score("保存", "保存并关闭"), 0.7)

    def test_substring_04(self):
        self.assertEqual(match_score("保存", "自动保存"), 0.4)

    def test_lingcunwei_not_matched(self):
        # 「另存为」不含「保存」子串 → 0 分，天然不误中
        self.assertEqual(match_score("保存", "另存为"), 0.0)

    def test_exact_vs_prefix_gap_ge_03(self):
        gap = match_score("保存", "保存") - match_score("保存", "保存并关闭")
        self.assertGreaterEqual(gap, 0.3)

    def test_prefix_vs_substring_gap_ge_03(self):
        gap = match_score("保存", "保存并关闭") - match_score("保存", "自动保存")
        # 0.7-0.4 的浮点表示为 0.29999999999999993，加 1e-9 容差（规则分差恰为 0.3）
        self.assertGreaterEqual(gap, 0.3 - 1e-9)

    def test_english_saved_not_word_boundary(self):
        self.assertEqual(match_score("save", "saved"), 0.4)
        self.assertEqual(match_score("save", "save as"), 0.7)
        self.assertEqual(match_score("save", "autosave"), 0.4)

    def test_empty_query_or_text_zero(self):
        self.assertEqual(match_score("", "保存"), 0.0)
        self.assertEqual(match_score("保存", ""), 0.0)


class TestQueryDomTargets(unittest.TestCase):
    def test_sort_exact_first_and_fields(self):
        payload = js_payload([
            js_candidate(selector="#save-close", text="保存并关闭", score=0.7),
            js_candidate(selector="#save", text="保存", score=1.0),
            js_candidate(selector="#auto", text="自动保存", score=0.4),
        ], dpr=1.5, sx=10.0, sy=800.0)
        fake = FakeCdp(payload)
        result = query_dom_targets(fake, "保存")
        self.assertEqual([c.selector for c in result], ["#save", "#save-close", "#auto"])
        top = result[0]
        self.assertEqual(top.device_pixel_ratio, 1.5)
        self.assertEqual((top.scroll_x, top.scroll_y), (10.0, 800.0))
        self.assertEqual(top.coordinate_space, COORDINATE_SPACE)

    def test_query_safely_embedded_in_js(self):
        fake = FakeCdp(js_payload([]))
        query = '保存"); alert(1); ("'
        query_dom_targets(fake, query)
        self.assertIn(json.dumps(query), fake.last_expression)
        self.assertIn("elementFromPoint", fake.last_expression)
        self.assertIn("8000", fake.last_expression)  # 遍历上限

    def test_role_filter_embedded(self):
        fake = FakeCdp(js_payload([]))
        query_dom_targets(fake, "保存", role_filter="button")
        self.assertIn('"button"', fake.last_expression)

    def test_occluded_downweighted_below_visible_prefix(self):
        payload = js_payload([
            js_candidate(selector="#occluded-exact", text="保存", score=1.0, occluded=True),
            js_candidate(selector="#visible-prefix", text="保存并关闭", score=0.7),
        ])
        result = query_dom_targets(FakeCdp(payload), "保存")
        self.assertEqual(result[0].selector, "#visible-prefix")
        self.assertTrue(result[1].occluded)
        self.assertAlmostEqual(result[1].rank_score, 0.5)

    def test_max_results_truncates(self):
        cands = [js_candidate(selector=f"#b{i}", score=1.0) for i in range(30)]
        result = query_dom_targets(FakeCdp(js_payload(cands)), "保存", max_results=5)
        self.assertEqual(len(result), 5)

    def test_center_css_property(self):
        c = make_candidate()
        self.assertEqual(c.center_css, (140.0, 220.0))

    def test_empty_query_raises(self):
        with self.assertRaises(ValueError):
            query_dom_targets(FakeCdp(js_payload([])), "   ")

    def test_bad_payload_raises(self):
        with self.assertRaises(RuntimeError):
            query_dom_targets(FakeCdp(None), "保存")


class TestCoordinateConversion(unittest.TestCase):
    def test_to_screen_point_dpr15(self):
        c = make_candidate(device_pixel_ratio=1.5)   # center css = (140, 220)
        self.assertEqual(to_screen_point(c, (100, 200)), (310, 530))

    def test_to_screen_point_dpr2_origin(self):
        c = make_candidate(device_pixel_ratio=2.0)
        self.assertEqual(to_screen_point(c, (0, 0)), (280, 440))

    def test_scale_factor_replaces_dpr_no_double_multiply(self):
        c = make_candidate(device_pixel_ratio=2.0)
        # scale_factor=1.5 替代 dpr：140*1.5+10=220；若错误地 dpr*scale 会得到 430
        self.assertEqual(to_screen_point(c, (10, 20), scale_factor=1.5), (220, 350))
        self.assertEqual(to_screen_point(c, (0, 0), scale_factor=1.0), (140, 220))

    def test_roundtrip_error_le_1px(self):
        origin, dpr = (137.0, 259.0), 1.5
        for css in [(10.3, 20.7), (1279.9, 899.1), (0.0, 0.0), (640.25, 360.5)]:
            px, py = css_viewport_to_screen_phys(css[0], css[1], origin, dpr)
            ix, iy = int(round(px)), int(round(py))     # 模拟对外整数化
            bx, by = screen_phys_to_css_viewport(ix, iy, origin, dpr)
            self.assertLessEqual(abs(bx - css[0]), 1.0)
            self.assertLessEqual(abs(by - css[1]), 1.0)

    def test_screenshot_inverse_functions(self):
        origin, dpr = (50.0, 80.0), 2.0
        sx, sy = css_viewport_to_screenshot_phys(300.0, 400.0, origin, dpr)
        self.assertEqual((sx, sy), (650.0, 880.0))
        cx, cy = screenshot_phys_to_css_viewport(sx, sy, origin, dpr)
        self.assertEqual((cx, cy), (300.0, 400.0))

    def test_page_viewport_scroll_helpers(self):
        self.assertEqual(css_page_to_viewport(100.0, 900.0, 0.0, 800.0), (100.0, 100.0))
        self.assertEqual(css_viewport_to_page(100.0, 100.0, 0.0, 800.0), (100.0, 900.0))

    def test_invalid_ratio_raises(self):
        c = make_candidate()
        with self.assertRaises(ValueError):
            to_screen_point(c, (0, 0), scale_factor=0)
        with self.assertRaises(ValueError):
            css_viewport_to_screen_phys(1, 1, (0, 0), -1.5)

    def test_to_screen_point_roundtrip_via_inverse(self):
        c = make_candidate(device_pixel_ratio=1.5)
        origin = (33.0, 77.0)
        sx, sy = to_screen_point(c, origin)
        bx, by = screen_phys_to_css_viewport(sx, sy, origin, 1.5)
        cx, cy = c.center_css
        self.assertLessEqual(abs(bx - cx), 1.0)
        self.assertLessEqual(abs(by - cy), 1.0)


if __name__ == "__main__":
    unittest.main()
