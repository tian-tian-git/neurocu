"""Tier 1 UIA 匹配/消歧/可见性过滤与文本归一化单测（纯离线）。"""
from __future__ import annotations

import unittest

from .helpers import FakeOcrEngine, ROOT, make_png, make_png_with_bars, ocr_line
import sys

from neurocu.hybrid_router import (
    HybridGroundingRouter, OcrProvider, Rect, StaticUIAProvider, UIANode,
    match_uia_nodes, normalize_for_match, resolve_unique_uia,
)


class TestNormalizeAndTypes(unittest.TestCase):
    def test_normalize_fullwidth_punct_space_case(self):
        self.assertEqual(normalize_for_match("保存：Save"), normalize_for_match("保存:save"))
        self.assertEqual(normalize_for_match("１２３"), "123")
        self.assertEqual(normalize_for_match(" 提 交\n订 单 "), "提交订单")

    def test_uianode_visibility_requires_onscreen_enabled_nonblank(self):
        self.assertTrue(UIANode("保存").visible)
        self.assertFalse(UIANode("保存", is_offscreen=True).visible)
        self.assertFalse(UIANode("保存", is_enabled=False).visible)
        self.assertFalse(UIANode("   ").visible)

    def test_match_uia_nodes_rejects_substring(self):
        nodes = [UIANode("另存为", bbox=Rect(0, 0, 50, 20)),
                 UIANode("保存", bbox=Rect(60, 0, 50, 20)),
                 UIANode("保存并关闭", bbox=Rect(120, 0, 80, 20))]
        hits = match_uia_nodes(nodes, "保存")
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].bbox.x, 60)


class TestResolveUniqueUIA(unittest.TestCase):
    def test_single_unique_hit(self):
        node = UIANode("确定", bbox=Rect(10, 20, 60, 30))
        found, status = resolve_unique_uia([node], "确定")
        self.assertEqual(status, "hit")
        self.assertIs(found, node)

    def test_role_hint_disambiguates_button_over_menuitem(self):
        b = UIANode("保存", role="Button", bbox=Rect(10, 10, 50, 20), automation_id="b")
        m = UIANode("保存", role="MenuItem", bbox=Rect(100, 100, 50, 20), automation_id="m")
        found, status = resolve_unique_uia([m, b], "保存", role_hint="Button")
        self.assertEqual((status, found.automation_id), ("hit", "b"))
        found2, status2 = resolve_unique_uia([m, b], "保存", role_hint="MenuItem")
        self.assertEqual((status2, found2.automation_id), ("hit", "m"))

    def test_role_hint_none_ambiguous_then_context_id_or_role(self):
        b1 = UIANode("删除", role="Button", bbox=Rect(0, 0, 40, 20), automation_id="a")
        b2 = UIANode("删除", role="Button", bbox=Rect(200, 0, 40, 20), automation_id="b")
        _, st = resolve_unique_uia([b1, b2], "删除", role_hint=None)
        self.assertEqual(st, "ambiguous")
        f, st = resolve_unique_uia([b1, b2], "删除", role_hint="Button", context={"automation_id": "b"})
        self.assertEqual((st, f.automation_id), ("hit", "b"))
        m1 = UIANode("删除", role="MenuItem", bbox=Rect(500, 0, 40, 20), automation_id="m1")
        f2, st2 = resolve_unique_uia([b1, b2, m1], "删除", context={"prefer_role": "MenuItem"})
        self.assertEqual((st2, f2.automation_id), ("hit", "m1"))

    def test_near_point_requires_clearly_closer(self):
        b1 = UIANode("确定", role="Button", bbox=Rect(100, 100, 20, 20), automation_id="a")
        b2 = UIANode("确定", role="Button", bbox=Rect(300, 100, 20, 20), automation_id="b")
        f, st = resolve_unique_uia([b1, b2], "确定", context={"near_point": (112, 112)})
        self.assertEqual((st, f.automation_id), ("hit", "a"))
        # 两框等距时绝不盲点
        _, st2 = resolve_unique_uia([b1, b2], "确定", context={"near_point": (210, 110)})
        self.assertEqual(st2, "ambiguous")

    def test_same_position_duplicates_are_not_false_ambiguity(self):
        b1 = UIANode("刷新", role="Button", bbox=Rect(10, 10, 40, 20), automation_id="w1")
        b2 = UIANode("刷新", role="Button", bbox=Rect(10, 10, 40, 20), automation_id="w2")
        f, st = resolve_unique_uia([b1, b2], "刷新")
        self.assertEqual(st, "hit")
        self.assertEqual((f.bbox.cx, f.bbox.cy), (30.0, 20.0))

    def test_empty_role_does_not_get_partial_role_hint_score(self):
        e = UIANode("刷新", role="", bbox=Rect(10, 10, 40, 20), automation_id="empty")
        b = UIANode("刷新", role="Button", bbox=Rect(200, 10, 40, 20), automation_id="btn")
        f, st = resolve_unique_uia([e, b], "刷新", role_hint="Button")
        self.assertEqual((st, f.automation_id), ("hit", "btn"))


class TestRouterTier1(unittest.TestCase):
    def setUp(self):
        self.png = make_png()

    def test_tier1_hit_strictly_zero_ocr_even_with_screen(self):
        fake = FakeOcrEngine(responder=lambda b, i: (_ for _ in ()).throw(AssertionError("OCR must not be called")))
        ocr = OcrProvider(engine=fake)
        node = UIANode("保存 Save", role="Button", bbox=Rect(80, 50, 120, 32))
        router = HybridGroundingRouter(StaticUIAProvider([node]), ocr_provider=ocr)
        res = router.ground("保存 Save", screen_png_bytes=self.png)
        self.assertTrue(res["found"])
        self.assertEqual(res["tier"], "uia")
        self.assertEqual(res["confidence"], 1.0)
        self.assertEqual((res["x"], res["y"]), (140, 66))
        self.assertEqual(res["bbox"], [80, 50, 200, 82])
        self.assertEqual(res["ocr_calls"], 0)
        self.assertEqual(len(fake.calls), 0)
        self.assertEqual(ocr.stats["invocations"], 0)

    def test_tier1_does_not_call_screenshot_fn_and_ignores_offscreen_disabled(self):
        called = []
        def shot():
            called.append(1)
            return make_png_with_bars([(30, 30, 40, 18)])
        off = UIANode("保存", is_offscreen=True, bbox=Rect(0, 0, 50, 20))
        fake = FakeOcrEngine(default_result=_one_line_ocr("保存", 30, 30, 40, 18))
        router = HybridGroundingRouter(StaticUIAProvider([off]),
                                       ocr_provider=OcrProvider(engine=fake))
        # offscreen 节点不可走 Tier 1，落入 OCR；screenshot_fn 被调用一次
        res = router.ground("保存", context={"screenshot_fn": shot})
        self.assertEqual(res["tier"], "ocr_coarse")
        self.assertEqual(called, [1])
        # 可见节点命中 Tier 1 时 screenshot_fn 绝不被调用
        vis = UIANode("保存", bbox=Rect(10, 10, 40, 20))
        router.uia_provider = StaticUIAProvider([vis])
        before = len(called)
        r2 = router.ground("保存", context={"screenshot_fn": shot})
        self.assertEqual(r2["tier"], "uia")
        self.assertEqual(len(called), before)

    def test_tier1_disabled_node_not_clicked(self):
        dis = UIANode("确定", is_enabled=False, bbox=Rect(0, 0, 40, 20))
        fake = FakeOcrEngine(default_result=_one_line_ocr("确定", 200, 100, 50, 20))
        router = HybridGroundingRouter(StaticUIAProvider([dis]), ocr_provider=OcrProvider(engine=fake))
        res = router.ground("确定", screen_png_bytes=make_png_with_bars([(200, 100, 50, 20)]))
        self.assertNotEqual(res["tier"], "uia")
        self.assertTrue(res["found"])
        self.assertEqual(res["x"], 225)

    def test_tier1_ambiguous_same_role_not_blind_first_uia(self):
        b1 = UIANode("导出", role="Button", bbox=Rect(10, 10, 50, 20), automation_id="1")
        b2 = UIANode("导出", role="Button", bbox=Rect(200, 10, 50, 20), automation_id="2")
        fake = FakeOcrEngine(default_result=_one_line_ocr("导出", 200, 150, 60, 20))
        router = HybridGroundingRouter(StaticUIAProvider([b1, b2]), ocr_provider=OcrProvider(engine=fake))
        res = router.ground("导出", screen_png_bytes=make_png_with_bars([(200, 150, 60, 20)]))
        self.assertNotEqual(res["tier"], "uia")
        self.assertTrue(res["found"])
        self.assertNotIn((res["x"], res["y"]), ((35, 20), (225, 20)))
        self.assertEqual(res["tier"], "ocr_coarse")

    def test_tier1_ambiguous_with_near_point_context_hits_uia_zero_ocr(self):
        b1 = UIANode("导出", role="Button", bbox=Rect(10, 10, 50, 20))
        b2 = UIANode("导出", role="Button", bbox=Rect(300, 10, 50, 20))
        fake = FakeOcrEngine()
        router = HybridGroundingRouter(StaticUIAProvider([b1, b2]), ocr_provider=OcrProvider(engine=fake))
        res = router.ground("导出", screen_png_bytes=self.png, context={"near_point": (320, 20)})
        self.assertEqual(res["tier"], "uia")
        self.assertEqual(res["x"], 325)
        self.assertEqual(len(fake.calls), 0)

    def test_uia_provider_exception_falls_back_safely(self):
        class BadUIA(StaticUIAProvider):
            def get_controls(self):
                raise RuntimeError("uia boom")
        fake = FakeOcrEngine(default_result=_one_line_ocr("OK", 20, 30, 40, 20))
        router = HybridGroundingRouter(BadUIA(), ocr_provider=OcrProvider(engine=fake))
        res = router.ground("OK", screen_png_bytes=make_png_with_bars([(20, 30, 40, 20)]))
        self.assertTrue(res["found"])
        self.assertEqual(res["tier"], "ocr_coarse")
        self.assertEqual(router.stats["uia_errors"], 1)


def _one_line_ocr(text: str, x: float, y: float, w: float, h: float) -> "OcrResult":
    from neurocu.hybrid_router import OcrResult
    return OcrResult(text=text, lines=[ocr_line(text, x, y, w, h)])


if __name__ == "__main__":
    unittest.main()
