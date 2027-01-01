"""KC2 R2 测试：局部模板火控重绑定 + Z-order/像素遮挡核验 + 变化-UIA 锚定（纯标准库 unittest）。"""
from __future__ import annotations

import ctypes
import json
import math
import os
from pathlib import Path
import tempfile
import queue
import signal
import subprocess
import sys
import threading
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

TMP_DIR = Path(tempfile.gettempdir()) / "neurocu_pytest" / "kc2_r2"
HELPER_SCRIPT_PATH = TMP_DIR / "tk_occlusion_helper.py"

import numpy as np
from PIL import Image, ImageDraw

from neurocu.contracts import BBox, Point, UIElement
import neurocu.vision.template_rebind as tr_mod
from neurocu.vision.template_rebind import LocalTemplateRebinder, TemplateRebindResult, ncc_similarity_map
from neurocu.vision.fusion import (
    AnchoredChange,
    CrossModalAnchor,
    WindowOcclusionChecker,
    build_occlusion_aware_text_table,
)


def _set_pm_v2() -> None:
    if sys.platform == "win32":
        u32 = ctypes.windll.user32
        u32.SetProcessDpiAwarenessContext.argtypes = [ctypes.c_void_p]
        u32.SetProcessDpiAwarenessContext.restype = ctypes.c_bool
        try:
            u32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
        except Exception:
            pass


def setUpModule():
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    _set_pm_v2()


def _make_button_patch(w: int = 64, h: int = 40, label: str = "OK") -> np.ndarray:
    im = Image.new("RGB", (w, h), (35, 110, 190))
    d = ImageDraw.Draw(im)
    d.rectangle((2, 2, w - 3, h - 3), outline=(240, 220, 40), width=2)
    # 非对称特征：左侧红条、右下斜角，避免镜像/平移歧义
    d.rectangle((6, 6, 11, h - 7), fill=(220, 40, 40))
    d.polygon([(w - 14, 8), (w - 6, 8), (w - 6, 16)], fill=(30, 240, 120))
    d.text((17, h // 2 - 6), label, fill=(255, 255, 255))
    return np.asarray(im, dtype=np.uint8)


def _make_canvas(w: int = 960, h: int = 640) -> np.ndarray:
    rng = np.random.default_rng(2027)
    arr = rng.integers(18, 48, size=(h, w, 3), dtype=np.uint8)
    return np.ascontiguousarray(arr)


def _paste_self(patch: np.ndarray) -> np.ndarray:
    return patch


def _paste(dst: np.ndarray, patch: np.ndarray, x: int, y: int) -> None:
    ph, pw = patch.shape[:2]
    dst[y:y + ph, x:x + pw] = patch


def _el(index: int, name: str, ct: str = "Button", bbox: BBox | None = None, hwnd: int = 0, **kw) -> UIElement:
    return UIElement(index=index, name=name, control_type=ct, bbox=bbox or BBox(0, 0, 80, 30), hwnd=hwnd, **kw)


class TestTemplateRebinder(unittest.TestCase):
    def setUp(self):
        self.reb = LocalTemplateRebinder()
        self.base = _make_canvas()
        self.patch = _make_button_patch(64, 40)
        self.orig_box = BBox(120, 100, 64, 40)
        _paste(self.base, self.patch, self.orig_box.x, self.orig_box.y)
        self.tmpl = self.reb.extract_template(self.base, self.orig_box)

    def test_extract_template_shape(self):
        t = self.reb.extract_template(self.base, self.orig_box)
        self.assertEqual(t.shape, (40, 64, 3))
        self.assertTrue(t.flags["C_CONTIGUOUS"])
        np.testing.assert_array_equal(t, self.patch)

    def test_extract_template_core_inset(self):
        t = self.reb.extract_template(self.base, self.orig_box, core_inset_ratio=0.2)
        ix, iy = int(round(64 * 0.2)), int(round(40 * 0.2))
        self.assertEqual(t.shape, (40 - 2 * iy, 64 - 2 * ix, 3))
        np.testing.assert_array_equal(t, self.patch[iy:40 - iy, ix:64 - ix])

    def test_extract_template_invalid_raises_valueerror(self):
        for bad in [
            BBox(10, 10, 0, 20), BBox(10, 10, 20, 0), BBox(-1, 10, 20, 20),
            BBox(10, -3, 20, 20), BBox(950, 10, 20, 20), BBox(10, 630, 20, 20),
        ]:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    self.reb.extract_template(self.base, bad)

    def test_ncc_pure_numpy_matches_bruteforce(self):
        rng = np.random.default_rng(9)
        sg = rng.normal(size=(50, 60)).astype(np.float32)
        tg = rng.normal(size=(15, 18)).astype(np.float32)
        m = ncc_similarity_map(sg, tg, force_numpy=True)
        self.assertEqual(m.shape, (36, 43))
        t0 = tg - tg.mean()
        errs = []
        for r, c in [(0, 0), (10, 12), (35, 42), (20, 30)]:
            p = sg[r:r + 15, c:c + 18] - sg[r:r + 15, c:c + 18].mean()
            expected = float((p * t0).sum() / (np.sqrt((p * p).sum() * (t0 * t0).sum()) + 1e-9))
            errs.append(abs(expected - float(m[r, c])))
        self.assertLess(max(errs), 1e-4)

    def test_ncc_cv2_and_numpy_consistency_and_speed(self):
        win = self.base[20:300, 30:390]
        t0 = time.perf_counter()
        m_np = ncc_similarity_map(win, self.tmpl, force_numpy=True)
        np_ms = (time.perf_counter() - t0) * 1000.0
        self.assertLess(np_ms, 80.0)
        self.assertGreater(float(m_np.max()), 0.98)
        if tr_mod._cv2 is not None:
            m_cv = ncc_similarity_map(win, self.tmpl, force_numpy=False)
            self.assertEqual(m_np.shape, m_cv.shape)
            self.assertLess(float(np.abs(m_np - m_cv).max()), 1e-3)
            self.assertEqual(np.unravel_index(int(np.argmax(m_np)), m_np.shape), np.unravel_index(int(np.argmax(m_cv)), m_cv.shape))

    def test_rebind_moved_target_accuracy_and_speed(self):
        cur = self.base.copy()
        _paste(cur, self.patch, 120, 100)  # 原位保留，仅叠加一个移动到 (+60,-35) 的副本？不行会歧义——清除原位
        # 清除原位并放置到 (+60,-35)
        cur[100:140, 120:184] = self.base[140:180, 600:664]
        nx, ny = 120 + 60, 100 - 35
        _paste(cur, self.patch, nx, ny)
        reb = LocalTemplateRebinder(match_thresh=0.9)
        # 预热一次排除首次 numpy FFT 冷启动抖动
        reb.rebind(cur, self.orig_box, self.tmpl)
        res = reb.rebind(cur, self.orig_box, self.tmpl)
        self.assertTrue(res.found, res.reason)
        self.assertEqual(res.status, "ok")
        self.assertFalse(res.ambiguous)
        expected_cx, expected_cy = nx + 32.0, ny + 20.0
        self.assertIsNotNone(res.point)
        self.assertLessEqual(abs(res.point.x - expected_cx), 2.0)
        self.assertLessEqual(abs(res.point.y - expected_cy), 2.0)
        self.assertLess(res.elapsed_ms, 80.0)
        self.assertEqual((res.bbox.w, res.bbox.h), (64, 40))
        self.assertAlmostEqual(res.bbox.cx, res.point.x, delta=1e-6)

    def test_rebind_brightness_contrast_change_invariant(self):
        cur = self.base.copy()
        cur = np.clip(cur.astype(np.float32) * 0.85 + 30, 0, 255).astype(np.uint8)
        res = self.reb.rebind(cur, self.orig_box, self.tmpl)
        self.assertTrue(res.found)
        self.assertLessEqual(abs(res.point.x - self.orig_box.cx), 2.0)
        self.assertLessEqual(abs(res.point.y - self.orig_box.cy), 2.0)

    def test_rebind_lost_when_removed(self):
        cur = self.base.copy()
        # 把目标区域换成平滑无特征色块（消除原按钮及邻域强特征）
        cur[40:200, 40:280] = (28, 32, 38)
        res = self.reb.rebind(cur, self.orig_box, self.tmpl)
        self.assertFalse(res.found)
        self.assertEqual(res.status, "lost")
        self.assertFalse(res.ambiguous)
        self.assertIsNone(res.point)
        self.assertLess(res.score, self.reb.match_thresh)

    def test_rebind_local_search_not_global_scan(self):
        # 唯一匹配位于 far_away（远离 prev_bbox + 搜索 pad），局部窗内只有干扰背景 -> 必须 lost
        cur = self.base.copy()
        cur[60:180, 60:240] = (26, 30, 36)
        _paste(cur, self.patch, 800, 540)
        res = self.reb.rebind(cur, self.orig_box, self.tmpl)
        self.assertFalse(res.found)
        self.assertEqual(res.status, "lost")

    def test_rebind_ambiguous_twins_rejected(self):
        cur = _make_canvas()
        _paste(cur, self.patch, 150, 200)
        _paste(cur, self.patch, 340, 200)  # 两个孪生，中心相距 190px
        prev = BBox(245, 200, 64, 40)  # prev 位于中间，两个孪生都在搜索窗内
        reb = LocalTemplateRebinder(search_pad_x=220, search_pad_y=120)
        res = reb.rebind(cur, prev, self.tmpl)
        self.assertFalse(res.found)
        self.assertTrue(res.ambiguous)
        self.assertEqual(res.status, "ambiguous")
        self.assertGreaterEqual(len(res.candidate_boxes), 2)
        centers_x = sorted(round(b.cx) for b in res.candidate_boxes)
        self.assertTrue(any(abs(c - (150 + 32)) <= 3 for c in centers_x))
        self.assertTrue(any(abs(c - (340 + 32)) <= 3 for c in centers_x))

    def test_rebind_context_filter_resolves_twins(self):
        cur = _make_canvas()
        _paste(cur, self.patch, 150, 200)
        _paste(cur, self.patch, 340, 200)
        prev = BBox(245, 200, 64, 40)
        reb = LocalTemplateRebinder(search_pad_x=220, search_pad_y=120)

        # 未加过滤时 ambiguous；传入过滤排除右边孪生后唯一定位左边
        r0 = reb.rebind(cur, prev, self.tmpl)
        self.assertEqual(r0.status, "ambiguous")
        r1 = reb.rebind(cur, prev, self.tmpl, context_filter_fn=lambda cb, arr: cb.cx < 270)
        self.assertTrue(r1.found, r1.reason)
        self.assertFalse(r1.ambiguous)
        self.assertEqual(r1.status, "ok")
        self.assertLessEqual(abs(r1.point.x - (150 + 32)), 2.0)
        self.assertLessEqual(abs(r1.point.y - (200 + 20)), 2.0)

        r_none = reb.rebind(cur, prev, self.tmpl, context_filter_fn=lambda cb, arr: False)
        self.assertFalse(r_none.found)
        self.assertEqual(r_none.status, "lost")

    def test_rebind_forbidden_boxes(self):
        cur = _make_canvas()
        target = BBox(300, 240, 64, 40)
        _paste(cur, self.patch, target.x, target.y)
        prev = BBox(250, 210, 64, 40)
        r_bad = self.reb.rebind(cur, prev, self.tmpl, forbidden_boxes=[BBox(280, 220, 120, 80)])
        self.assertFalse(r_bad.found)
        self.assertEqual(r_bad.status, "forbidden")
        r_ok = self.reb.rebind(cur, prev, self.tmpl, forbidden_boxes=[BBox(0, 0, 50, 50)])
        self.assertTrue(r_ok.found)
        self.assertEqual(r_ok.status, "ok")

    def test_rebind_no_template_cases(self):
        for prev in [BBox(0, 0, 0, 10), BBox(0, 0, 10, 0)]:
            res = self.reb.rebind(self.base, prev, self.tmpl)
            self.assertFalse(res.found)
            self.assertEqual(res.status, "no_template")
        res2 = self.reb.rebind(self.base, self.orig_box, np.empty((0, 0, 3), dtype=np.uint8))
        self.assertEqual(res2.status, "no_template")

    def test_rebind_near_image_corner_clamped(self):
        cur = _make_canvas()
        _paste(cur, self.patch, 0, 0)
        prev = BBox(0, 0, 64, 40)
        res = self.reb.rebind(cur, prev, self.tmpl)
        self.assertTrue(res.found)
        self.assertAlmostEqual(res.point.x, 32.0, delta=2.0)
        self.assertAlmostEqual(res.point.y, 20.0, delta=2.0)

    def test_rebind_multiscale_tolerance(self):
        base_btn = _make_button_patch(80, 50, "Run")
        seed_canvas = _make_canvas()
        _paste(seed_canvas, base_btn, 50, 50)
        reb = LocalTemplateRebinder(match_thresh=0.78, scales=(0.9, 0.95, 1.0, 1.05, 1.1))
        tmpl = reb.extract_template(seed_canvas, BBox(50, 50, 80, 50))
        for s in (0.95, 1.05):
            im_s = Image.fromarray(base_btn).resize((int(round(80 * s)), int(round(50 * s))), Image.Resampling.BILINEAR)
            patch_s = np.asarray(im_s)
            cur = _make_canvas()
            tx, ty = 420, 260
            _paste(cur, patch_s, tx, ty)
            res = reb.rebind(cur, BBox(405, 245, 80, 50), tmpl)
            self.assertTrue(res.found, f"scale={s}: {res.reason} score={res.score}")
            self.assertEqual((res.bbox.w, res.bbox.h), (80, 50))
            self.assertLessEqual(abs(res.point.x - (tx + patch_s.shape[1] / 2.0)), 5.0)
            self.assertLessEqual(abs(res.point.y - (ty + patch_s.shape[0] / 2.0)), 5.0)

    def test_rebind_forced_pure_numpy_matches_cv2_path(self):
        cur = self.base.copy()
        cur[100:140, 120:184] = (25, 30, 35)
        _paste(cur, self.patch, 240, 180)
        r_default = self.reb.rebind(cur, self.orig_box, self.tmpl)
        saved_cv2 = tr_mod._cv2
        try:
            tr_mod._cv2 = None
            r_np = self.reb.rebind(cur, self.orig_box, self.tmpl)
        finally:
            tr_mod._cv2 = saved_cv2
        self.assertTrue(r_np.found)
        self.assertEqual(r_default.status, r_np.status)
        self.assertLessEqual(abs(r_np.point.x - r_default.point.x), 1.5)
        self.assertLessEqual(abs(r_np.point.y - r_default.point.y), 1.5)

    def test_rebind_wide_aspect_vertical_twins_ambiguous(self):
        wide = _make_button_patch(180, 24, "Wide")
        tmpl = self.reb.extract_template(_paste_self(wide), BBox(0, 0, 180, 24))
        cur = _make_canvas()
        _paste(cur, wide, 100, 100)
        _paste(cur, wide, 100, 185)  # 垂直相距 85px（>3.5 倍模板高）且两框完全不重叠
        reb = LocalTemplateRebinder(search_pad_x=160, search_pad_y=180)
        res = reb.rebind(cur, BBox(100, 130, 180, 24), tmpl)
        self.assertEqual(res.status, "ambiguous")
        self.assertTrue(res.ambiguous)
        self.assertFalse(res.found)
        self.assertGreaterEqual(len(res.candidate_boxes), 2)

    def test_context_filter_error_and_empty_score_semantics(self):
        cur = self.base.copy()
        r_zero = self.reb.rebind(cur, self.orig_box, self.tmpl, context_filter_fn=lambda cb, arr: False)
        self.assertEqual(r_zero.status, "lost")
        self.assertEqual(r_zero.score, 0.0)
        with self.assertRaises(ValueError):
            self.reb.rebind(cur, self.orig_box, self.tmpl, context_filter_fn=lambda cb, arr: (_ for _ in ()).throw(ValueError("cb bug")))

    def test_template_rebind_result_fields(self):
        fields = list(TemplateRebindResult.__dataclass_fields__.keys())
        self.assertEqual(fields, [
            "found", "point", "bbox", "score", "ambiguous",
            "candidate_boxes", "status", "elapsed_ms", "reason",
        ])

    def test_rebind_repeated_perf_and_local_safety(self):
        # 960x640 多位置连续 20 次重绑定，要求每次结果正确且每次耗时均 <80ms
        times = []
        cur = None
        for i in range(20):
            tx, ty = 120 + 40 + (i % 5) * 15, 100 - 35 - (i % 4) * 15  # 位移均在 pad=(160,120) 内
            cur = self.base.copy()
            cur[60:180, 60:240] = (25, 30, 36)
            _paste(cur, self.patch, tx, ty)
            res = self.reb.rebind(cur, self.orig_box, self.tmpl)
            self.assertTrue(res.found, f"({tx},{ty}) {res.reason}")
            self.assertLess(res.elapsed_ms, 80.0)
            self.assertLessEqual(abs(res.point.x - (tx + 32)), 2.0)
            self.assertLessEqual(abs(res.point.y - (ty + 20)), 2.0)
            times.append(res.elapsed_ms)
        self.assertLess(float(np.median(times)), 40.0)
        self.assertGreater(float(ncc_similarity_map(cur[0:340, 0:420], self.tmpl, force_numpy=True).max()), 0.99)


class TestCrossModalAnchorAndTable(unittest.TestCase):
    def test_anchored_change_fields(self):
        self.assertEqual(list(AnchoredChange.__dataclass_fields__.keys()), [
            "change_bbox", "matched_elements", "confidence", "has_uia_match",
        ])

    def test_match_changes_binds_correct_uia(self):
        btn_save = _el(10, "保存", "Button", BBox(200, 100, 120, 36))
        btn_other = _el(11, "取消", "Button", BBox(500, 100, 120, 36))
        text_el = _el(12, "标题", "Text", BBox(200, 20, 200, 24))
        changes = [BBox(210, 104, 100, 30), BBox(510, 105, 90, 26)]
        out = CrossModalAnchor().match_changes_to_uia(changes, [text_el, btn_other, btn_save])
        self.assertEqual(len(out), 2)
        self.assertTrue(out[0].has_uia_match)
        self.assertEqual(out[0].matched_elements[0].index, 10)
        self.assertTrue(out[1].has_uia_match)
        self.assertEqual(out[1].matched_elements[0].index, 11)
        self.assertGreater(out[0].confidence, 0.5)

    def test_match_changes_topk_limit_and_offscreen_filter(self):
        e1 = _el(1, "主按钮", "Button", BBox(100, 100, 100, 30))
        e2 = _el(2, "重叠按钮", "Button", BBox(105, 102, 96, 28))
        e3_off = _el(3, "屏幕外按钮", "Button", BBox(100, 100, 100, 30), is_offscreen=True)
        out = CrossModalAnchor.match_changes_to_uia([BBox(100, 100, 100, 30)], [e1, e2, e3_off], max_matches_per_change=1)
        self.assertEqual(len(out[0].matched_elements), 1)
        self.assertNotIn(3, [e.index for e in out[0].matched_elements])

    def test_match_changes_pure_pixel_without_uia(self):
        far_el = _el(5, "很远按钮", "Button", BBox(900, 700, 80, 30))
        cb = BBox(40, 40, 60, 40)
        out = CrossModalAnchor.match_changes_to_uia([cb], [far_el])
        self.assertFalse(out[0].has_uia_match)
        self.assertEqual(out[0].matched_elements, [])
        self.assertEqual(out[0].change_bbox.to_list(), cb.to_list())

    def test_occlusion_table_mock_marks_only_occluded(self):
        occluded = _el(7, "被盖按钮", "Button", BBox(100, 100, 120, 36), hwnd=111)
        normal = _el(8, "正常按钮", "Button", BBox(400, 100, 120, 36), hwnd=222)

        class MockChecker:
            def is_point_occluded(self, hwnd, px, py, screen_arr=None):
                return (hwnd == 111, 999)

        txt = build_occlusion_aware_text_table([occluded, normal], occlusion_checker=MockChecker())
        lines = txt.splitlines()
        l_occ = next(l for l in lines if l.startswith("#7 "))
        l_ok = next(l for l in lines if l.startswith("#8 "))
        self.assertIn("OCCLUDED_BY_OTHER_WINDOW", l_occ)
        self.assertIn("不可直点", l_occ)
        self.assertIn("关弹窗", l_occ)
        self.assertIn("bbox=[100,100,220,136]", l_occ)
        self.assertNotIn("OCCLUDED", l_ok)
        self.assertIn("bbox=[400,100,520,136]", l_ok)

    def test_occlusion_table_check_top_n_budget(self):
        elems = [_el(i, f"B{i}", "Button", BBox(i * 50, 10, 40, 20), hwnd=1000 + i) for i in range(25)]
        elems += [_el(100 + i, f"T{i}", "Text", BBox(i * 50, 100, 40, 20)) for i in range(10)]

        class CountingChecker:
            def __init__(self):
                self.calls = []

            def is_point_occluded(self, hwnd, px, py, screen_arr=None):
                self.calls.append(hwnd)
                return (hwnd == 1000, 42)

        mc = CountingChecker()
        txt = build_occlusion_aware_text_table(elems, occlusion_checker=mc, max_rows=40, check_top_n=6)
        self.assertEqual(len(mc.calls), 6)
        self.assertEqual(txt.count("OCCLUDED_BY_OTHER_WINDOW"), 1)

    def test_occlusion_table_offscreen_not_checked(self):
        off_el = _el(3, "离屏按钮", "Button", BBox(10, 10, 80, 30), hwnd=333, is_offscreen=True)

        class ShouldNotBeCalled:
            def is_point_occluded(self, *a, **kw):
                raise AssertionError("offscreen element must not be checked")

        txt = build_occlusion_aware_text_table([off_el], occlusion_checker=ShouldNotBeCalled())
        self.assertIn("#3 [Button]", txt)
        self.assertNotIn("OCCLUDED", txt)

    def test_occlusion_table_skips_bad_rows_and_disabled_budget(self):
        bad_el = _el(9, "坏行", "Button", BBox(10, 10, 50, 20), hwnd=901)
        bad_el.bbox = None  # type: ignore[assignment]
        disabled = _el(1, "禁用按钮", "Button", BBox(100, 100, 80, 30), hwnd=100, is_enabled=False)
        normal = _el(2, "可用按钮", "Button", BBox(300, 100, 80, 30), hwnd=200)

        class MockC:
            def __init__(self):
                self.calls = []

            def is_point_occluded(self, hwnd, px, py, screen_arr=None):
                self.calls.append(hwnd)
                return (True, 1)

        mc = MockC()
        txt = build_occlusion_aware_text_table([bad_el, disabled, normal], occlusion_checker=mc)
        self.assertNotIn("#9 ", txt)
        self.assertEqual(mc.calls, [200])  # 只有启用的可交互按钮占用检查配额
        l_dis = next(l for l in txt.splitlines() if l.startswith("#1 "))
        l_ok = next(l for l in txt.splitlines() if l.startswith("#2 "))
        self.assertNotIn("OCCLUDED", l_dis)
        self.assertIn("OCCLUDED", l_ok)

    def test_occlusion_table_exception_safe(self):
        el = _el(1, "按钮", "Button", BBox(10, 10, 50, 20), hwnd=55)

        class BrokenChecker:
            def is_point_occluded(self, *a, **kw):
                raise RuntimeError("boom")

        txt = build_occlusion_aware_text_table([el], occlusion_checker=BrokenChecker())
        self.assertIn("#1 [Button]", txt)
        self.assertNotIn("OCCLUDED", txt)


_TK_HELPER_CODE = r"""
import ctypes
import json
import os
import sys
import time
import tkinter as tk

u32 = ctypes.windll.user32
u32.SetProcessDpiAwarenessContext.argtypes = [ctypes.c_void_p]
u32.SetProcessDpiAwarenessContext.restype = ctypes.c_bool
u32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
u32.SetWindowLongPtrW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
u32.SetWindowLongPtrW.restype = ctypes.c_void_p

class RECT(ctypes.Structure):
    _fields_ = [("l", ctypes.c_long), ("t", ctypes.c_long), ("r", ctypes.c_long), ("b", ctypes.c_long)]

def win_rect(hwnd):
    rc = RECT()
    u32.GetWindowRect(int(hwnd), ctypes.byref(rc))
    return [int(rc.l), int(rc.t), int(rc.r), int(rc.b)]

root = tk.Tk()
root.title("KC2R2_OcclTest_Main")
root.geometry("640x460+240+240")
root.attributes("-topmost", True)
btn1 = tk.Button(root, text="Target Button")
btn1.place(x=40, y=70, width=200, height=60)
btn2 = tk.Button(root, text="Safe Button")
btn2.place(x=370, y=70, width=200, height=60)
root.update()

main_hwnd = int(root.wm_frame(), 16) if isinstance(root.wm_frame(), str) else int(root.wm_frame())
occ = None

def state():
    r1 = win_rect(btn1.winfo_id())
    r2 = win_rect(btn2.winfo_id())
    b1h = int(btn1.winfo_id())
    return {
        "ok": True,
        "pid": os.getpid(),
        "main_hwnd": main_hwnd,
        "b1_hwnd": b1h,
        "b1_rect": r1,
        "b1_center": [(r1[0] + r1[2]) // 2, (r1[1] + r1[3]) // 2],
        "b1_root_owner": int(u32.GetAncestor(b1h, 3) or 0),
        "b2_hwnd": int(btn2.winfo_id()),
        "b2_center": [(r2[0] + r2[2]) // 2, (r2[1] + r2[3]) // 2],
        "occ_hwnd": int(occ.winfo_id()) if occ is not None else 0,
    }

def show_occ(mode):
    global occ
    if occ is not None:
        try:
            occ.destroy()
        except Exception:
            pass
        occ = None
    occ = tk.Toplevel(root)
    occ.title("KC2R2_OcclTest_Occluder")
    occ.attributes("-topmost", True)
    occ.configure(bg="#2B2B2B")
    if mode == "owned":
        # Tk 原生 transient 建立 owner 关系 -> GetAncestor(occ, GA_ROOTOWNER) == 主窗口根句柄
        occ.transient(root)
    r1 = win_rect(btn1.winfo_id())
    w, h = r1[2] - r1[0], r1[3] - r1[1]
    occ.geometry(f"{w}x{h}+{r1[0]}+{r1[1]}")
    root.update()
    occ.update()
    time.sleep(0.2)
    occ_h = int(occ.wm_frame(), 16)
    u32.SetWindowPos(occ_h, -1, r1[0], r1[1], w, h, 0x0040)
    time.sleep(0.15)
    st = state()
    st["occ_hwnd"] = occ_h
    st["occ_root_owner"] = int(u32.GetAncestor(occ_h, 3) or 0)
    st["ga_rootowner_equal"] = bool(st["occ_root_owner"] == st["b1_root_owner"])
    st["occ_mode"] = mode
    return st

def hide_occ():
    global occ
    if occ is not None:
        try:
            occ.destroy()
        except Exception:
            pass
        occ = None
    root.update()
    time.sleep(0.15)
    return state()

print(json.dumps(state()), flush=True)
for line in sys.stdin:
    try:
        req = json.loads(line)
        c = req.get("cmd")
        if c == "SHOW_OCC":
            resp = show_occ(req.get("mode", "plain"))
        elif c == "HIDE_OCC":
            resp = hide_occ()
        elif c == "STATE":
            resp = state()
        elif c == "QUIT":
            print(json.dumps({"ok": True}), flush=True)
            break
        else:
            resp = {"ok": False, "err": "unknown cmd"}
        print(json.dumps(resp), flush=True)
    except Exception as e:
        print(json.dumps({"ok": False, "err": repr(e)}), flush=True)

try:
    root.destroy()
except Exception:
    pass
"""


class _TkHelper:
    def __init__(self):
        TMP_DIR.mkdir(parents=True, exist_ok=True)
        HELPER_SCRIPT_PATH.write_text(_TK_HELPER_CODE, encoding="utf-8")
        self.proc = subprocess.Popen(
            [sys.executable, "-B", "-u", str(HELPER_SCRIPT_PATH)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace", bufsize=1, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self.q: queue.Queue = queue.Queue()
        self.reader_err = ""
        self._thread = threading.Thread(target=self._pump, daemon=True)
        self._thread.start()
        self.child_pid = 0
        self.main_hwnd = 0
        self.init_state = self._get(timeout=20.0)
        self.child_pid = int(self.init_state["pid"])
        self.main_hwnd = int(self.init_state["main_hwnd"])

    def _pump(self):
        try:
            for line in self.proc.stdout:
                line = line.strip()
                if line:
                    self.q.put(line)
        except Exception as e:
            self.reader_err = repr(e)

    def _get(self, timeout: float = 15.0):
        line = self.q.get(timeout=timeout)
        return json.loads(line)

    def cmd(self, payload: dict, timeout: float = 15.0) -> dict:
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()
        return self._get(timeout=timeout)

    def close(self):
        try:
            self.proc.stdin.write(json.dumps({"cmd": "QUIT"}) + "\n")
            self.proc.stdin.flush()
            try:
                self._get(timeout=2.0)
            except Exception:
                pass
        except Exception:
            pass
        # 兜底：只关闭本测试记录过的自建窗口与 PID
        u32 = ctypes.windll.user32
        if self.main_hwnd and u32.IsWindow(self.main_hwnd):
            u32.PostMessageW(self.main_hwnd, 0x0010, 0, 0)  # WM_CLOSE
        if self.child_pid and self.child_pid != os.getpid() and self.main_hwnd and u32.IsWindow(self.main_hwnd):
            try:
                os.kill(self.child_pid, signal.SIGTERM)
            except Exception:
                pass
        try:
            self.proc.terminate()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=6)
        except subprocess.TimeoutExpired:
            try:
                self.proc.kill()
                self.proc.wait(timeout=5)
            except Exception:
                pass
        for f in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
            try:
                f.close()
            except Exception:
                pass


class TestWindowOcclusionReal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if sys.platform != "win32":
            raise unittest.SkipTest("Windows only")
        _set_pm_v2()
        cls.h = _TkHelper()
        cls.chk = WindowOcclusionChecker()

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "h"):
            cls.h.close()

    def tearDown(self):
        # 每个用例结束确保遮挡层已撤下，互不污染
        try:
            st = self.h.cmd({"cmd": "STATE"}, timeout=5.0)
            if st.get("occ_hwnd"):
                self.h.cmd({"cmd": "HIDE_OCC"}, timeout=5.0)
        except Exception:
            pass

    def test_point_owner_root_hwnd_nonzero_100_100(self):
        root_hwnd = self.main_root_hwnd = self.chk.point_owner_root_hwnd(100, 100)
        self.assertNotEqual(root_hwnd, 0)
        self.assertTrue(ctypes.windll.user32.IsWindow(root_hwnd))

    def test_window_from_point_hits_expected_button_unoccluded(self):
        st = self.h.cmd({"cmd": "STATE"})
        cx, cy = st["b1_center"]
        occ, top_root = self.chk.is_point_occluded(st["b1_hwnd"], cx, cy)
        self.assertFalse(occ)
        self.assertNotEqual(top_root, 0)
        self.assertEqual(top_root, self.chk.point_owner_root_hwnd(cx, cy))
        self.assertEqual(top_root, st["b1_root_owner"])
        # b2 也未遮挡
        occ2, _ = self.chk.is_point_occluded(st["b2_hwnd"], *st["b2_center"])
        self.assertFalse(occ2)

    def test_toplevel_cover_occludes_and_restore(self):
        st0 = self.h.cmd({"cmd": "SHOW_OCC", "mode": "plain"})
        self.assertGreater(st0["occ_hwnd"], 0)
        b1_occ, b1_top = self.chk.is_point_occluded(st0["b1_hwnd"], *st0["b1_center"])
        self.assertTrue(b1_occ, "Toplevel 盖住按钮中心时必须判为遮挡")
        self.assertEqual(b1_top, st0["occ_root_owner"])
        # 远离遮挡位置的 b2 不被误伤
        b2_occ, _ = self.chk.is_point_occluded(st0["b2_hwnd"], *st0["b2_center"])
        self.assertFalse(b2_occ)
        # 撤掉遮挡恢复
        st1 = self.h.cmd({"cmd": "HIDE_OCC"})
        b1_restored, _ = self.chk.is_point_occluded(st1["b1_hwnd"], *st1["b1_center"])
        self.assertFalse(b1_restored)

    def test_ga_rootowner_trap_still_detects_occlusion(self):
        st = self.h.cmd({"cmd": "SHOW_OCC", "mode": "owned"})
        try:
            self.assertTrue(st["ga_rootowner_equal"], f"测试前提要求 GA_ROOTOWNER 相等: {st}")
            # GA_ROOTOWNER 与按钮完全相同的情况下仍必须判定遮挡 True！
            occ, top_root = self.chk.is_point_occluded(st["b1_hwnd"], *st["b1_center"])
            self.assertTrue(occ, "GA_ROOTOWNER 相同但 Toplevel 覆盖按钮时必须判遮挡")
            self.assertGreater(top_root, 0)
            occ2, _ = self.chk.is_point_occluded(st["b2_hwnd"], *st["b2_center"])
            self.assertFalse(occ2)
        finally:
            self.h.cmd({"cmd": "HIDE_OCC"})

    def test_zero_target_hwnd_no_false_positive(self):
        st = self.h.cmd({"cmd": "STATE"})
        cx, cy = st["b1_center"]
        occ, top_root = self.chk.is_point_occluded(0, cx, cy)
        self.assertFalse(occ)
        self.assertNotEqual(top_root, 0)

    def test_invalid_target_hwnd_not_false_occlusion(self):
        st = self.h.cmd({"cmd": "STATE"})
        cx, cy = st["b1_center"]
        occ, top_root = self.chk.is_point_occluded(0x7FFFFFFF, cx, cy)
        self.assertFalse(occ)
        self.assertGreaterEqual(top_root, 0)

    def test_occlusion_weird_inputs_exception_safe(self):
        for args in [(-999999, -50000, -50000), (0, -10000.5, 999999), (-12345, 10, 10)]:
            r = self.chk.is_point_occluded(*args)
            self.assertIsInstance(r, tuple)
            self.assertIsInstance(r[0], bool)
            self.assertIsInstance(r[1], int)

    def test_real_occlusion_aware_text_table(self):
        st0 = self.h.cmd({"cmd": "SHOW_OCC", "mode": "owned"})
        try:
            cx1, cy1 = st0["b1_center"]
            cx2, cy2 = st0["b2_center"]
            els = [
                _el(1, "被盖目标按钮", "Button", BBox(cx1 - 100, cy1 - 30, 200, 60), hwnd=st0["b1_hwnd"]),
                _el(2, "安全正常按钮", "Button", BBox(cx2 - 100, cy2 - 30, 200, 60), hwnd=st0["b2_hwnd"]),
            ]
            txt = build_occlusion_aware_text_table(els, occlusion_checker=self.chk, max_rows=10, check_top_n=10)
            l1 = next(l for l in txt.splitlines() if l.startswith("#1 "))
            l2 = next(l for l in txt.splitlines() if l.startswith("#2 "))
            self.assertIn("OCCLUDED_BY_OTHER_WINDOW", l1)
            self.assertIn("不可直点", l1)
            self.assertNotIn("OCCLUDED", l2)
        finally:
            st1 = self.h.cmd({"cmd": "HIDE_OCC"})
        cx1, cy1 = st1["b1_center"]
        els_after = [_el(1, "被盖目标按钮", "Button", BBox(cx1 - 100, cy1 - 30, 200, 60), hwnd=st1["b1_hwnd"])]
        txt_after = build_occlusion_aware_text_table(els_after, occlusion_checker=self.chk)
        self.assertNotIn("OCCLUDED", txt_after)


if __name__ == "__main__":
    unittest.main(verbosity=2)
