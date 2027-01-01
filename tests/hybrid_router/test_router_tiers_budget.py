"""Tier 2/3 路由裁决、坐标逆映射、缓存隔离、budget_ms 止损与统计一致性单测（离线 fake OCR）。"""
from __future__ import annotations

import io
import time
import unittest

from PIL import Image

from .helpers import FakeOcrEngine, ROOT, make_png, make_png_with_bars, ocr_line
import sys

from neurocu.hybrid_router import (
    HybridGroundingRouter, OcrLineBox, OcrProvider, OcrResult, OcrWordBox, Rect,
    StaticUIAProvider, UIANode, _img_box_to_logical, build_roi_candidates,
    crop_and_upscale, find_strict_matches, grid_attention_points,
    map_local_bbox_to_origin, otsu_threshold, resolve_strict_unique, strict_match_in_ocr,
)


def _res_of(lines) -> OcrResult:
    return OcrResult(text=" ".join(l.text for l in lines), lines=list(lines))


class TestStrictOcrMatch(unittest.TestCase):
    def test_strict_line_equality_rejects_substring_and_partial(self):
        r = _res_of([ocr_line("Save As", 10, 10, 100, 20),
                     ocr_line("保存并关闭", 10, 50, 120, 20)])
        self.assertIsNone(strict_match_in_ocr("Save", r))
        self.assertIsNone(strict_match_in_ocr("保存", r))
        self.assertIsNotNone(strict_match_in_ocr("save as", r))
        self.assertIsNotNone(strict_match_in_ocr("保存并关闭", r))

    def test_multiword_union_and_normalization(self):
        line = OcrLineBox("忽略", Rect(0, 0, 0, 0), [
            OcrWordBox("１１", Rect(10, 20, 15, 20)),
            OcrWordBox(",", Rect(25, 20, 5, 20)),
        ])
        r = _res_of([line])
        hit = strict_match_in_ocr("11，", r)
        self.assertIsNotNone(hit)
        self.assertEqual(hit["bbox"], [10, 20, 30, 40])

    def test_unique_resolution_flags_ambiguous_and_near_point(self):
        r = _res_of([ocr_line("OK", 10, 10, 30, 15), ocr_line("OK", 200, 10, 30, 15)])
        self.assertEqual(resolve_strict_unique("OK", r)[1], "ambiguous")
        hit, st = resolve_strict_unique("OK", r, near_point=(15, 15))
        self.assertEqual(st, "near_point")
        self.assertEqual(hit["bbox"][0], 10)

    def test_overlapping_duplicate_lines_deduped_to_unique(self):
        r = _res_of([ocr_line("OK", 10, 10, 30, 15), ocr_line("OK", 11, 11, 30, 15)])
        self.assertEqual(len(find_strict_matches("OK", r)), 1)
        self.assertEqual(resolve_strict_unique("OK", r)[1], "unique")


class TestOcrProviderCache(unittest.TestCase):
    def test_cache_keyed_by_image_content_not_query(self):
        r = _res_of([ocr_line("保存", 10, 20, 40, 18), ocr_line("确定", 200, 20, 40, 18)])
        fake = FakeOcrEngine(default_result=r)
        ocr = OcrProvider(engine=fake, max_cache=8)
        png = make_png_with_bars([(10, 20, 40, 18), (200, 20, 40, 18)], (400, 300))
        router = HybridGroundingRouter(StaticUIAProvider([]), ocr_provider=ocr)
        r1 = router.ground("保存", screen_png_bytes=png)
        r2 = router.ground("确定", screen_png_bytes=png)
        r3 = router.ground("保存", screen_png_bytes=png)
        self.assertEqual((r1["x"], r1["y"]), (30, 29))
        self.assertEqual((r2["x"], r2["y"]), (220, 29))
        self.assertEqual((r3["x"], r3["y"]), (30, 29))
        self.assertEqual(r1["ocr_calls"], 1)
        self.assertEqual(r2["ocr_calls"], 0)  # 命中 LRU 缓存，未调底层引擎
        self.assertEqual(r2["ocr_requests"], 1)
        self.assertEqual(ocr.stats["calls"], 1)
        self.assertEqual(ocr.stats["cache_hits"], 2)

    def test_lru_eviction_and_clear_cache(self):
        fake = FakeOcrEngine(default_result=OcrResult())
        ocr = OcrProvider(engine=fake, max_cache=2)
        p1, p2, p3 = make_png((20, 20)), make_png((30, 20)), make_png((40, 20))
        for p in (p1, p2, p3):
            ocr.recognize(p)
        self.assertEqual(ocr.stats["calls"], 3)  # p1 被 max_cache=2 淘汰
        ocr.recognize(p3)
        self.assertEqual(ocr.stats["cache_hits"], 1)
        self.assertEqual(ocr.stats["calls"], 3)
        ocr.clear_cache()
        ocr.recognize(p3)
        self.assertEqual(ocr.stats["calls"], 4)

    def test_close_semantics_with_injected_engine(self):
        fake = FakeOcrEngine()
        ocr = OcrProvider(engine=fake)
        ocr.close()
        self.assertFalse(fake.closed)  # 注入的引擎归调用方所有，不被连带关闭
        with self.assertRaises(RuntimeError):
            ocr.recognize(make_png())
        # 第二次 close 幂等不抛错
        ocr.close()

    def test_lazy_winrt_engine_not_created_until_needed(self):
        ocr = OcrProvider()
        self.assertIsNone(ocr._engine)
        self.assertIsNone(ocr._engine)  # 未调用 recognize 前不启动 PowerShell
        ocr.close()
        with self.assertRaises(RuntimeError):
            ocr.recognize(make_png())


class TestTier2Tier3Routing(unittest.TestCase):
    def setUp(self):
        self.png = make_png((400, 300))

    def test_tier2_unique_high_conf_skips_tier3(self):
        fake = FakeOcrEngine(default_result=_res_of([ocr_line("Apply", 100, 50, 60, 22)]))
        ocr = OcrProvider(engine=fake)
        router = HybridGroundingRouter(StaticUIAProvider([]), ocr_provider=ocr)
        res = router.ground("Apply", screen_png_bytes=make_png_with_bars([(100, 50, 60, 22)]))
        self.assertTrue(res["found"])
        self.assertEqual(res["tier"], "ocr_coarse")
        self.assertEqual(res["method"], "ocr_coarse")
        self.assertEqual((res["x"], res["y"]), (130, 61))
        self.assertEqual(router.stats["tier_attempts"]["tier3_foveal"], 0)
        self.assertEqual(len(fake.calls), 1)

    def test_tier2_pixel_verification_rejects_displaced_coarse_box(self):
        # 假粗扫框在 y=250，但真实墨迹在 y=30：像素墨迹带校验拦截，绝不盲点偏移框
        fake = FakeOcrEngine(default_result=_res_of([ocr_line("保存", 10, 250, 40, 18)]))
        router = HybridGroundingRouter(StaticUIAProvider([]), ocr_provider=OcrProvider(engine=fake),
                                       max_rois=1, max_variants=1)
        png = make_png_with_bars([(10, 30, 40, 18)])
        res = router.ground("保存", screen_png_bytes=png)
        self.assertNotEqual(res["tier"], "ocr_coarse")
        self.assertEqual(router.stats["tier_attempts"]["tier3_foveal"], 1)

    def test_tier2_low_confidence_escalates_to_tier3(self):
        fake = FakeOcrEngine(default_result=_res_of([ocr_line("Apply", 100, 50, 60, 22, conf=0.4)]))
        ocr = OcrProvider(engine=fake)
        router = HybridGroundingRouter(StaticUIAProvider([]), ocr_provider=ocr,
                                       max_rois=1, max_variants=1)
        res = router.ground("Apply", screen_png_bytes=self.png)
        # Tier 2 因置信度 0.4 < 0.9 拒绝直接返回，升级到 Tier 3 中央凹（局部阈值 0）才接受
        self.assertEqual(res["tier"], "foveal")
        self.assertEqual(router.stats["tier_attempts"]["tier3_foveal"], 1)

    def test_tier2_multiple_exact_matches_never_blind_first(self):
        fake = FakeOcrEngine(default_result=_res_of([
            ocr_line("删除", 10, 20, 40, 20), ocr_line("删除", 300, 20, 40, 20)]))
        router = HybridGroundingRouter(StaticUIAProvider([]), ocr_provider=OcrProvider(engine=fake),
                                       max_rois=1, max_variants=1)
        res = router.ground("删除", screen_png_bytes=self.png)
        self.assertFalse(res["found"])
        self.assertEqual(res["tier"], "exhausted")
        self.assertIn("ocr_ambiguous", res["reason"])
        self.assertEqual(router.stats["tier_attempts"]["tier3_foveal"], 0)

    def test_tier2_multiple_exact_disambiguated_by_near_point(self):
        fake = FakeOcrEngine(default_result=_res_of([
            ocr_line("删除", 10, 20, 40, 20), ocr_line("删除", 300, 20, 40, 20)]))
        router = HybridGroundingRouter(StaticUIAProvider([]), ocr_provider=OcrProvider(engine=fake))
        res = router.ground("删除", screen_png_bytes=make_png_with_bars([(10, 20, 40, 20), (300, 20, 40, 20)]),
                            context={"near_point": (320, 30)})
        self.assertTrue(res["found"])
        self.assertEqual(res["tier"], "ocr_coarse")
        self.assertEqual(res["x"], 320)

    def test_tier3_foveal_hit_coordinate_roundtrip_scale_and_offset(self):
        # 原图 800x600，render_scale=2.0 → 逻辑尺寸 400x300；目标在图像像素 (300, 200, 80, 24)
        target_img = (300, 200, 80, 24)
        # 非纯色纹理底图，保证不同 ROI 裁出的变体 PNG 内容哈希互不相同（模拟真实界面纹理）
        import numpy as np
        arr = np.zeros((600, 800, 3), dtype=np.uint8)
        arr[:, :, 0] = (np.arange(800) * 7) % 256
        arr[:, :, 1] = (np.arange(600)[:, None] * 13) % 256
        arr[:, :, 2] = 200
        _buf = io.BytesIO()
        Image.fromarray(arr, mode="RGB").save(_buf, format="PNG")
        full_png = _buf.getvalue()
        from neurocu.hybrid_router.foveal_fallback import build_roi_candidates as brc
        rois = brc(OcrResult(), (800, 600), max_rois=4)
        table = {}
        from neurocu.hybrid_router.enhance import (auto_contrast_stretch, adaptive_invert_if_dark,
                                          crop_geometry, otsu_binarize)
        img = Image.open(io.BytesIO(full_png)).convert("RGB")
        for roi in rois:
            rx, ry, rw, rh = roi
            # 只让覆盖目标中心的 ROI 在局部返回命中
            cx, cy = target_img[0] + 40, target_img[1] + 12
            covers = (rx <= cx <= rx + rw and ry <= cy <= ry + rh)
            up25 = crop_and_upscale(img, roi, 2.5)
            variants = [("foveal_upscale", auto_contrast_stretch(up25), up25.size),
                        ("foveal_invert", auto_contrast_stretch(adaptive_invert_if_dark(up25)), up25.size)]
            up30 = crop_and_upscale(img, roi, 3.0)
            variants.append(("foveal_otsu", otsu_binarize(auto_contrast_stretch(up30)), up30.size))
            for method, vimg, out_size in variants:
                buf = io.BytesIO()
                vimg.save(buf, format="PNG")
                if covers:
                    ox, oy, fx, fy = crop_geometry((800, 600), roi, out_size)
                    lx1 = (target_img[0] - ox) * fx
                    ly1 = (target_img[1] - oy) * fy
                    lx2 = (target_img[0] + target_img[2] - ox) * fx
                    ly2 = (target_img[1] + target_img[3] - oy) * fy
                    table[buf.getvalue()] = _res_of([
                        OcrLineBox("详情", Rect(int(lx1), int(ly1), int(lx2 - lx1), int(ly2 - ly1)),
                                   [OcrWordBox("详情", Rect(int(lx1), int(ly1), int(lx2 - lx1), int(ly2 - ly1)))])
                    ])
                else:
                    table[buf.getvalue()] = OcrResult()

        fake = FakeOcrEngine(responder=lambda b, i: OcrResult() if b == full_png else table.get(b, OcrResult()))
        router = HybridGroundingRouter(StaticUIAProvider([]), ocr_provider=OcrProvider(engine=fake),
                                       max_rois=4, max_variants=3)
        res = router.ground("详情", screen_png_bytes=full_png,
                            context={"render_scale": 2.0, "screen_offset": (10, 20)})
        self.assertTrue(res["found"])
        self.assertEqual(res["tier"], "foveal")
        # 目标逻辑 bbox：x1=(300)/2+10=160, y1=100+20=120, cx=(340)/2+10=180, cy=212/2+20=126
        bx1, by1, bx2, by2 = target_img[0] / 2 + 10, target_img[1] / 2 + 20, (target_img[0] + 80) / 2 + 10, (target_img[1] + 24) / 2 + 20
        self.assertTrue(bx1 - 2 <= res["x"] <= bx2 + 2, f"x={res['x']} not near [{bx1},{bx2}]")
        self.assertTrue(by1 - 2 <= res["y"] <= by2 + 2, f"y={res['y']} not near [{by1},{by2}]")
        self.assertLess(abs(res["x"] - 180), 3)
        self.assertLess(abs(res["y"] - 126), 3)

    def test_tier3_exhausted_returns_safe_result_and_stats(self):
        fake = FakeOcrEngine(default_result=OcrResult())
        router = HybridGroundingRouter(StaticUIAProvider([UIANode("不存在", bbox=Rect(1, 1, 10, 10))]),
                                       ocr_provider=OcrProvider(engine=fake), max_rois=2, max_variants=1)
        # query 与 UIA 节点不同名，触发完整 OCR 流程
        res = router.ground("找不到的按钮", screen_png_bytes=self.png)
        self.assertFalse(res["found"])
        self.assertEqual(res["tier"], "exhausted")
        self.assertEqual((res["x"], res["y"], res["bbox"]), (-1, -1, None))
        self.assertIn("建议交回慢脑VLM规划或人工", res["reason"])
        self.assertGreater(res["ocr_calls"], 0)

    def test_no_screen_returns_exhausted_without_ocr(self):
        fake = FakeOcrEngine()
        router = HybridGroundingRouter(StaticUIAProvider([]), ocr_provider=OcrProvider(engine=fake))
        res = router.ground("确定", screen_png_bytes=None)
        self.assertFalse(res["found"])
        self.assertIn("no_screen_available", res["reason"])
        self.assertEqual(len(fake.calls), 0)


class TestBudgetProtection(unittest.TestCase):
    def test_zero_budget_allows_tier1_but_stops_ocr(self):
        fake = FakeOcrEngine(default_result=_res_of([ocr_line("确定", 50, 50, 40, 20)]))
        uia = StaticUIAProvider([UIANode("确定", bbox=Rect(10, 10, 40, 20))])
        ocr = OcrProvider(engine=fake)
        router = HybridGroundingRouter(uia, ocr_provider=ocr, budget_ms=0.0)
        r1 = router.ground("确定", screen_png_bytes=make_png())
        self.assertEqual(r1["tier"], "uia")
        r2 = router.ground("取消", screen_png_bytes=make_png())
        self.assertFalse(r2["found"])
        self.assertEqual(r2["reason"], "budget_exhausted_before_ocr")
        self.assertEqual(r2["ocr_calls"], 0)
        self.assertEqual(len(fake.calls), 0)
        self.assertGreaterEqual(router.stats["budget_stops"], 1)

    def test_budget_stops_mid_foveal_before_spending_36_calls(self):
        fake = FakeOcrEngine(default_result=OcrResult(), delay_ms=35.0)
        router = HybridGroundingRouter(StaticUIAProvider([]), ocr_provider=OcrProvider(engine=fake),
                                       budget_ms=80.0, max_rois=12, max_variants=3)
        t0 = time.perf_counter()
        res = router.ground("超时目标", screen_png_bytes=make_png())
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertFalse(res["found"])
        self.assertIn("budget_exhausted", res["reason"])
        # 粗扫 1 次 + 细查数次即止损，远低于无预算的 1+36 次
        self.assertLessEqual(len(fake.calls), 5)
        self.assertLess(elapsed_ms, 1500.0)
        self.assertGreaterEqual(router.stats["budget_stops"], 1)

    def test_budget_expires_during_coarse_skips_foveal(self):
        fake = FakeOcrEngine(default_result=OcrResult(), delay_ms=70.0)
        router = HybridGroundingRouter(StaticUIAProvider([]), ocr_provider=OcrProvider(engine=fake),
                                       budget_ms=40.0, max_rois=4, max_variants=3)
        res = router.ground("慢粗扫", screen_png_bytes=make_png())
        self.assertFalse(res["found"])
        self.assertEqual(res["reason"], "budget_exhausted_before_foveal")
        self.assertEqual(len(fake.calls), 1)  # 只做了整屏粗扫，没跑任何 ROI

    def test_context_budget_ms_overrides_default(self):
        fake = FakeOcrEngine(default_result=_res_of([ocr_line("OK", 10, 10, 30, 15)]))
        router = HybridGroundingRouter(StaticUIAProvider([]), ocr_provider=OcrProvider(engine=fake),
                                       budget_ms=999999.0)
        res = router.ground("OK", screen_png_bytes=make_png(), context={"budget_ms": 0.0})
        self.assertFalse(res["found"])
        self.assertEqual(res["reason"], "budget_exhausted_before_ocr")

    def test_context_budget_none_falls_back_to_router_default(self):
        fake = FakeOcrEngine(default_result=_res_of([ocr_line("OK", 10, 10, 30, 15)]))
        router = HybridGroundingRouter(StaticUIAProvider([]), ocr_provider=OcrProvider(engine=fake),
                                       budget_ms=5000.0)
        png = make_png_with_bars([(10, 10, 30, 15)])
        res = router.ground("OK", screen_png_bytes=png, context={"budget_ms": None})
        self.assertTrue(res["found"])
        self.assertEqual(res["tier"], "ocr_coarse")


class TestStatsAndMisc(unittest.TestCase):
    def test_stats_consistency_across_mixed_tiers(self):
        r = _res_of([ocr_line("粗扫", 10, 10, 40, 20)])
        fake = FakeOcrEngine(default_result=r)
        uia = StaticUIAProvider([UIANode("UIA按钮", bbox=Rect(5, 5, 20, 10))])
        router = HybridGroundingRouter(uia, ocr_provider=OcrProvider(engine=fake),
                                       budget_ms=500.0, max_rois=1, max_variants=1)
        a = router.ground("UIA按钮", screen_png_bytes=make_png())        # tier uia
        b = router.ground("粗扫", screen_png_bytes=make_png_with_bars([(10, 10, 40, 20)]))  # tier ocr_coarse
        c = router.ground("未命中", screen_png_bytes=make_png(), context={"budget_ms": 0})  # exhausted budget
        self.assertEqual((a["tier"], b["tier"], c["tier"]), ("uia", "ocr_coarse", "exhausted"))
        st = router.stats
        self.assertEqual(st["total_queries"], 3)
        self.assertEqual(sum(st["tier_counts"].values()), 3)
        for t, cnt in st["tier_counts"].items():
            self.assertEqual(len(st["tier_ms"][t]), cnt)
        self.assertEqual(st["tier_attempts"]["tier1_uia"], 3)
        self.assertEqual(st["tier_attempts"]["tier2_ocr"], 1)
        self.assertEqual(st["tier_attempts"]["tier3_foveal"], 0)
        self.assertEqual(st["ocr_calls"], sum(x["ocr_calls"] for x in (a, b, c)))

    def test_img_box_to_logical_no_collapse_and_validation(self):
        rect = _img_box_to_logical([10, 10, 11, 11], 2.0, (5, 7))
        self.assertGreaterEqual(rect.w, 1)
        self.assertGreaterEqual(rect.h, 1)
        self.assertEqual((rect.x, rect.y), (10, 12))
        with self.assertRaises(ValueError):
            _img_box_to_logical([0, 0, 10, 10], 0.0, (0, 0))
        fake = FakeOcrEngine()
        router = HybridGroundingRouter(StaticUIAProvider([]), ocr_provider=OcrProvider(engine=fake))
        with self.assertRaises(ValueError):
            router.ground("x", screen_png_bytes=make_png(), context={"render_scale": 0})
        self.assertEqual(len(fake.calls), 0)

    def test_empty_query_skips_ocr(self):
        fake = FakeOcrEngine()
        router = HybridGroundingRouter(StaticUIAProvider([UIANode("确定")]), ocr_provider=OcrProvider(engine=fake))
        res = router.ground("   ", screen_png_bytes=make_png())
        self.assertFalse(res["found"])
        self.assertEqual(res["reason"], "empty_query")
        self.assertEqual(len(fake.calls), 0)

    def test_enhance_pure_functions_and_invariants(self):
        self.assertEqual(grid_attention_points((400, 300), 4, 3)[0], (50.0, 50.0))
        with self.assertRaises(ValueError):
            grid_attention_points((400, 300), 0, 3)
        with self.assertRaises(ValueError):
            crop_and_upscale(Image.new("RGB", (10, 10)), (0, 0, 5, 5), factor=0)
        # 双峰直方图 Otsu 阈值落在两峰之间
        import numpy as np
        arr = np.array([10] * 50 + [240] * 50, dtype=np.uint8)
        t = otsu_threshold(arr)
        self.assertTrue(10 <= t <= 240)
        # map_local_bbox_to_origin 精确逆映射（x,y,w,h 输出）
        x, y, w, h = map_local_bbox_to_origin([25, 25, 125, 50], (100, 200, 200, 100), (500, 250), (800, 600))
        self.assertEqual((x, y, w, h), (110, 210, 40, 10))

    def test_roi_plan_cache_separates_different_queries_on_same_image(self):
        from neurocu.hybrid_router.foveal_fallback import FovealFallback
        fake = FakeOcrEngine()
        prov = OcrProvider(engine=fake)
        fov = FovealFallback(prov, max_rois=4)
        coarse = _res_of([ocr_line("Alpha", 10, 10, 60, 20), ocr_line("Beta", 250, 200, 60, 20)])
        png = make_png((400, 300), color=(240, 240, 240))
        r1 = fov._roi_plan(png, "Alpha", coarse, (400, 300))
        r2 = fov._roi_plan(png, "Beta", coarse, (400, 300))
        self.assertNotEqual(r1[0], r2[0])  # 不同 query 首选模糊候选 ROI 各自靠近各自候选，不串缓存

    def test_build_roi_candidates_respects_max_and_bounds(self):
        r = _res_of([ocr_line("词", 5, 5, 20, 10)])
        rois = build_roi_candidates(r, (640, 360), max_rois=7)
        self.assertLessEqual(len(rois), 7)
        for x, y, w, h in rois:
            self.assertTrue(0 <= x and 0 <= y and x + w <= 640 and y + h <= 360 and w > 0 and h > 0)


if __name__ == "__main__":
    unittest.main()
