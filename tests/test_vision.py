"""KC2 vision 模块测试：标准库 unittest 编写，兼容有/无 cv2 的 Python 环境。"""
from __future__ import annotations

import ctypes
import hashlib
import io
import json
import os
import tempfile
from pathlib import Path
import queue
import re
import subprocess
import sys
import threading
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np
from PIL import Image

from neurocu.contracts import BBox, Point, ScreenPacket, UIElement
from neurocu.vision.screen_capture import WinScreenCapture, crop_rgb, to_png_bytes
from neurocu.vision.saliency import (
    rank_ui_candidates,
    score_change_saliency,
    top_salient_rois,
)
from neurocu.vision.fovea_pack import (
    FovealPacker,
    build_text_only_packet,
    crop_norm1000_to_screen,
    crop_point_to_screen,
    format_elements_table,
    to_prompt_bundle,
)
from neurocu.vision.delta_atlas import ChangeAtlasTracker

TMP_DIR = Path(tempfile.gettempdir()) / "neurocu_pytest" / "kc2"


def setUpModule():
    TMP_DIR.mkdir(parents=True, exist_ok=True)


def _ui(index: int, name: str, ct: str = "Button", bbox: BBox | None = None, **kw) -> UIElement:
    return UIElement(index=index, name=name, control_type=ct, bbox=bbox or BBox(index * 40, 100, 100, 28), **kw)


def _base_screen(w: int = 1920, h: int = 1080, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = np.full((h, w, 3), (48, 56, 72), dtype=np.uint8)
    base += rng.integers(0, 18, size=(h, w, 3), dtype=np.uint8)
    for y in range(0, h, 60):
        base[y:y + 2, :] = (90, 100, 120)
    return base


class TestCaptureHelpers(unittest.TestCase):
    def test_crop_rgb_basic_and_bounds(self):
        arr = np.arange(100 * 120 * 3, dtype=np.uint8).reshape(100, 120, 3)
        out = crop_rgb(arr, BBox(10, 20, 30, 25))
        self.assertEqual(out.shape, (25, 30, 3))
        np.testing.assert_array_equal(out, arr[20:45, 10:40])
        out2 = WinScreenCapture.crop_rgb(arr, BBox(-5, 90, 50, 30))
        self.assertEqual(out2.shape, (10, 45, 3))

    def test_to_png_bytes_png_and_jpeg_max_side(self):
        arr = np.zeros((300, 500, 3), dtype=np.uint8)
        arr[:, ::2] = (200, 120, 30)
        b_png, w1, h1 = to_png_bytes(arr, fmt="PNG")
        self.assertEqual((w1, h1), (500, 300))
        im1 = Image.open(io.BytesIO(b_png))
        self.assertEqual(im1.size, (500, 300))
        b_jpg, w2, h2 = to_png_bytes(Image.fromarray(arr), fmt="JPEG", quality=80, max_side=200)
        self.assertEqual(max(w2, h2), 200)
        self.assertAlmostEqual(w2 / h2, 500 / 300, delta=0.02)
        im2 = Image.open(io.BytesIO(b_jpg))
        self.assertEqual(im2.format, "JPEG")


class TestFoveaPack(unittest.TestCase):
    def setUp(self):
        self.packer = FovealPacker(grid_step_pct=10)
        self.screen = _base_screen(1920, 1080)

    def test_overview_grid_and_width_ratio(self):
        pkt = self.packer.build_packet([], screen_arr=self.screen)
        self.assertEqual((pkt.width, pkt.height), (1920, 1080))
        im = Image.open(io.BytesIO(pkt.png_bytes))
        self.assertEqual(im.format, "PNG")
        ow, oh = im.size
        self.assertLessEqual(ow, 960)
        self.assertAlmostEqual(ow / oh, 1920 / 1080, places=2)
        self.assertEqual(ow, 960)
        self.assertEqual(oh, 540)
        arr_ov = np.asarray(im)
        # 网格竖线 x=96 (对应10%) 在避开顶部标签的内部区域存在蓝色网格线像素
        line_px = arr_ov[200, 96]
        plain_px = arr_ov[200, 95]
        self.assertNotEqual(tuple(line_px), tuple(plain_px))
        self.assertEqual(pkt.vision_nonce, hashlib.sha256(pkt.png_bytes).hexdigest()[:16])
        self.assertEqual(len(pkt.vision_nonce), 16)

    def test_fovea_crops_native_and_metadata(self):
        rois = [BBox(100, 120, 300, 200), BBox(600, 300, 400, 260)]
        pkt = self.packer.build_packet([], screen_arr=self.screen, focus_rois=rois, max_crops=3)
        self.assertEqual(len(pkt.foveal_crops), 2)
        for meta, r in zip(pkt.foveal_crops, rois):
            self.assertIsInstance(meta["bbox"], BBox)
            self.assertEqual(meta["bbox"].to_list(), r.to_list())
            self.assertEqual(meta["origin_xy"], [r.x, r.y])
            self.assertEqual(meta["scale"], 1.0)
            self.assertEqual(meta["name"].startswith("fovea_"), True)
            im_c = Image.open(io.BytesIO(meta["png_bytes"]))
            self.assertEqual(im_c.size, (r.w, r.h))
        # 底图上应出现彩色方框标注 F1/F2（纯方框描边不填内部）
        ov = np.asarray(Image.open(io.BytesIO(pkt.png_bytes)))
        self.assertTrue(((ov[:, :, 0] > 200) & (ov[:, :, 1] < 100)).any())

    def test_large_roi_downscale_records_scale(self):
        roi = BBox(200, 100, 1400, 950)
        pkt = self.packer.build_packet([], screen_arr=self.screen, focus_rois=[roi])
        meta = pkt.foveal_crops[0]
        im_c = Image.open(io.BytesIO(meta["png_bytes"]))
        self.assertLessEqual(max(im_c.size), 800)
        self.assertLess(meta["scale"], 1.0)
        self.assertAlmostEqual(im_c.size[0], meta["width"])

    def test_crop_point_mapping_roundtrip_multiple_scales(self):
        for scale in (0.5, 1.0, 2.0):
            meta = {
                "origin_xy": [320, -45],
                "scale": scale,
                "bbox": BBox(320, -45, int(400 * scale), int(300 * scale)),
                "width": int(400 * scale),
                "height": int(300 * scale),
            }
            for lx, ly in [(0.0, 0.0), (57.3, 88.6), (200.0, 150.0)]:
                sx, sy = crop_point_to_screen(lx, ly, meta)
                self.assertAlmostEqual(sx, 320 + lx / scale, delta=1e-6)
                self.assertAlmostEqual(sy, -45 + ly / scale, delta=1e-6)
                lx_back = (sx - meta["origin_xy"][0]) * scale
                ly_back = (sy - meta["origin_xy"][1]) * scale
                self.assertLess(abs(lx_back - lx), 0.5)
                self.assertLess(abs(ly_back - ly), 0.5)

    def test_real_crop_pixel_mapping_roundtrip(self):
        pkt = self.packer.build_packet(
            [], screen_arr=self.screen,
            focus_rois=[BBox(120, 140, 1500, 900), BBox(700, 500, 260, 180)],
        )
        for meta in pkt.foveal_crops:
            b: BBox = meta["bbox"]
            for px, py in [(b.x + 3.4, b.y + 5.1), (b.x + b.w * 0.37, b.y + b.h * 0.63), (b.cx, b.cy)]:
                lx = (px - meta["origin_xy"][0]) * meta["scale_x"]
                ly = (py - meta["origin_xy"][1]) * meta["scale_y"]
                sx, sy = crop_point_to_screen(lx, ly, meta)
                self.assertLess(abs(sx - px), 0.5)
                self.assertLess(abs(sy - py), 0.5)
                sx2, sy2 = pkt.crop_point_to_screen(lx, ly, meta)
                self.assertAlmostEqual(sx2, sx, places=6)

    def test_crop_norm1000_mapping_roundtrip(self):
        for scale in (0.5, 1.0, 2.0):
            meta = {
                "origin_xy": [100, 200], "scale": scale, "bbox": BBox(100, 200, 400, 300),
                "width": 400 * scale, "height": 300 * scale,
            }
            nx, ny = 375.0, 625.0
            sx, sy = crop_norm1000_to_screen(nx, ny, meta)
            self.assertLess(abs(sx - (100 + 0.375 * 400)), 1e-6)
            self.assertLess(abs(sy - (200 + 0.625 * 300)), 1e-6)
            nx_back = (sx - 100) / 400 * 1000
            ny_back = (sy - 200) / 300 * 1000
            self.assertLess(abs(nx_back - nx), 0.5)
            self.assertLess(abs(ny_back - ny), 0.5)
        pkt = self.packer.build_packet([], screen_arr=self.screen, focus_rois=[BBox(50, 60, 1400, 700)])
        m = pkt.foveal_crops[0]
        sx, sy = pkt.crop_norm1000_to_screen(500, 500, m)
        self.assertLess(abs(sx - m["bbox"].cx), 0.5)
        self.assertLess(abs(sy - m["bbox"].cy), 0.5)

    def test_to_prompt_bundle_and_crops_box_overlay(self):
        pkt = self.packer.build_packet([_ui(5, "确定")], screen_arr=self.screen, focus_rois=[BBox(10, 10, 300, 200)])
        bundle = pkt.to_prompt_bundle()
        self.assertEqual(set(bundle.keys()), {"image_png", "crops", "ui_text_table"})
        self.assertEqual(bundle["image_png"], pkt.png_bytes)
        self.assertEqual(len(bundle["crops"]), 1)
        self.assertEqual(bundle, to_prompt_bundle(pkt))
        self.assertIsInstance(pkt, ScreenPacket)

    def test_default_rois_from_elements_and_no_overlap(self):
        elems = [
            _ui(1, "保存", "Button", BBox(100, 100, 120, 36)),
            _ui(2, "取消", "Button", BBox(110, 104, 120, 36)),
            _ui(3, "搜索", "Edit", BBox(1200, 700, 260, 40)),
        ]
        pkt = self.packer.build_packet(elems, screen_arr=self.screen, max_crops=3)
        self.assertGreaterEqual(len(pkt.foveal_crops), 1)
        self.assertLessEqual(len(pkt.foveal_crops), 3)
        boxes = [c["bbox"] for c in pkt.foveal_crops]
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                self.assertLess(boxes[i].iou(boxes[j]), 0.4)
        # 网格刻度数字绘制在顶部与左侧边缘，中央未被网格标签遮挡
        ov = np.asarray(Image.open(io.BytesIO(pkt.png_bytes)))
        self.assertEqual(ov.shape[1], 960)

    def test_text_only_packet_and_table_format(self):
        elems = [_ui(12, "保存", "Button", BBox(10, 20, 80, 24)), _ui(99, "输入", "Edit", BBox(10, 60, 120, 24))]
        pkt = build_text_only_packet(elems, query_text="保存", foreground_title="记事本", cursor_pos=(33, 44), frame_seq=9)
        self.assertIsNone(pkt.png_bytes)
        self.assertEqual(pkt.foveal_crops, [])
        self.assertEqual(pkt.foreground_title, "记事本")
        self.assertEqual(pkt.cursor_pos, (33, 44))
        self.assertEqual(pkt.frame_seq, 9)
        lines = pkt.atlas_map_text.splitlines()
        self.assertEqual(lines[0], '#12 [Button] "保存" bbox=[10,20,90,44] enabled=True')
        self.assertIn('bbox=[10,60,130,84]', pkt.atlas_map_text)

    def test_format_elements_table_no_history_and_limit(self):
        elems = [_ui(i, f"按钮{i}", "Button", BBox(i, i * 2, 50, 20)) for i in range(60)]
        elems[0].name = "很长" * 40
        table = format_elements_table(elems, max_rows=40)
        lines = table.splitlines()
        self.assertEqual(len(lines), 40)
        pat = re.compile(r'^#\d+ \[[^\]]+\] "[^"]*" bbox=\[-?\d+,-?\d+,-?\d+,-?\d+\] enabled=(True|False)$')
        for ln in lines:
            self.assertRegex(ln, pat)
        self.assertNotIn("history", table.lower())
        self.assertNotIn("历史", table)
        self.assertIn("…", lines[0])


class TestSaliencyAndRank(unittest.TestCase):
    def test_score_change_saliency_range_and_edge_preference(self):
        diff = np.zeros((128, 128), dtype=np.float32)
        diff[8:120, 8:120] = 120.0  # 大块纯色闪烁（内部无边缘）
        diff[16:112:6, 16:60] = 255.0  # 密集文字状横条纹边缘
        sal = score_change_saliency(diff, block=16)
        self.assertEqual(sal.shape, (8, 8))
        self.assertTrue(sal.dtype in (np.float32, np.float64))
        self.assertGreaterEqual(float(sal.min()), 0.0)
        self.assertLessEqual(float(sal.max()), 1.0)
        self.assertGreater(float(sal[1, 1]), float(sal[1, 6]))
        zero = score_change_saliency(np.zeros((30, 30)), block=16)
        self.assertEqual(zero.shape, (2, 2))
        self.assertTrue(np.all(zero == 0))

    def test_top_salient_rois_nms(self):
        arr = np.full((400, 600, 3), 128, dtype=np.uint8)
        # 在 (50,50) 区域画棋盘格高对比纹理，(400,200) 附近平坦
        for y in range(40, 100, 4):
            for x in range(40, 120, 4):
                arr[y:y + 4, x:x + 4] = 255 if ((x + y) // 4) % 2 == 0 else 0
        cands = [BBox(30, 30, 120, 100), BBox(35, 35, 110, 95), BBox(380, 180, 140, 100)]
        picked = top_salient_rois(arr, cands, max_rois=2)
        self.assertEqual(len(picked), 2)
        self.assertTrue(any(p.iou(cands[0]) > 0.5 for p in picked))
        self.assertLess(picked[0].iou(picked[1]), 0.4)

    def test_rank_100_menu_items_dedup_keep_buttons(self):
        btn_names = ["保存", "取消", "确定", "打开", "关闭", "新建", "删除", "刷新", "导入", "导出",
                     "打印", "预览", "提交", "撤回", "审核", "通过", "驳回", "搜索", "筛选", "设置"]
        elems = [_ui(i, f"菜单项 {i}", "MenuItem", BBox(0, i * 20, 160, 18)) for i in range(100)]
        elems += [_ui(100 + i, btn_names[i], "Button", BBox(200 + (i % 5) * 120, 100 + (i // 5) * 60, 100, 32)) for i in range(20)]
        ranked = rank_ui_candidates(elems, max_k=40)
        self.assertLessEqual(len(ranked), 40)
        menu_picked = [e for e in ranked if e.control_type == "MenuItem"]
        btn_picked = [e for e in ranked if e.control_type == "Button"]
        self.assertLessEqual(len(menu_picked), 3)
        self.assertGreaterEqual(len(btn_picked), 17)

    def test_rank_exact_same_name_cap_3(self):
        elems = [_ui(i, "Item", "ListItem") for i in range(50)] + [_ui(100, "OK", "Button")]
        ranked = rank_ui_candidates(elems, max_k=40)
        self.assertLessEqual(len([e for e in ranked if e.name == "Item"]), 3)
        self.assertTrue(any(e.name == "OK" for e in ranked))

    def test_rank_query_enabled_offscreen_and_original_index(self):
        elems = [
            _ui(7, "取消", "Button", BBox(0, 0, 80, 30)),
            _ui(42, "保存", "Button", BBox(100, 0, 80, 30)),
            _ui(88, "保存副本", "Button", BBox(200, 0, 100, 30), is_enabled=False),
            _ui(99, "保存隐藏的", "Button", BBox(300, 0, 100, 30), is_offscreen=True),
        ]
        ranked = rank_ui_candidates(elems, query_text="保存", max_k=10)
        self.assertNotIn(99, [e.index for e in ranked])
        self.assertEqual(ranked[0].index, 42)
        self.assertLess([e.index for e in ranked].index(42), [e.index for e in ranked].index(88))
        self.assertIn(7, [e.index for e in ranked])  # 原 index 保留不重排

    def test_rank_context_labels_preserved(self):
        elems = [_ui(i, f"Btn{chr(65 + i // 26)}{chr(65 + i % 26)}", "Button", BBox(i * 50, 0, 40, 20)) for i in range(50)]
        elems += [_ui(500, "设置面板说明", "Text", BBox(10, 300, 300, 20)), _ui(501, "主面板", "Pane", BBox(0, 0, 800, 600))]
        ranked = rank_ui_candidates(elems, max_k=20)
        cts = [e.control_type for e in ranked]
        self.assertIn("Text", cts)
        self.assertLessEqual(cts.count("Text") + cts.count("Pane"), 4)
        self.assertGreaterEqual(cts.count("Button"), 16)

    def test_rank_prev_click_proximity(self):
        elems = [
            _ui(1, "选项", "Button", BBox(50, 50, 80, 26)),
            _ui(2, "选项A", "Button", BBox(1500, 900, 80, 26)),
        ]
        ranked = rank_ui_candidates(elems, prev_click_pt=Point(80, 60))
        self.assertEqual(ranked[0].index, 1)

    def test_rank_button_digit_pattern_cap_3(self):
        elems = [_ui(i, f"Item {i}", "Button") for i in range(20)]
        ranked = rank_ui_candidates(elems, max_k=40)
        self.assertLessEqual(len(ranked), 3)

    def test_top_salient_rois_min_gap_semantics(self):
        arr = np.full((300, 400, 3), 120, dtype=np.uint8)
        b1, b2 = BBox(100, 100, 100, 100), BBox(205, 100, 100, 100)  # 边缘间距 5px
        picked = top_salient_rois(arr, [b1, b2], max_rois=3, min_gap_ratio=0.2)
        self.assertEqual(len(picked), 1)
        far = top_salient_rois(arr, [b1, BBox(280, 100, 100, 100)], max_rois=3, min_gap_ratio=0.2)
        self.assertEqual(len(far), 2)

    def test_crop_point_meta_fallbacks(self):
        m1 = {"bbox": BBox(100, 200, 400, 300), "scale": 2.0}
        self.assertEqual(crop_point_to_screen(100, 50, m1), (150.0, 225.0))
        m2 = {"bbox": BBox(100, 200, 400, 300)}
        self.assertEqual(crop_point_to_screen(10, 20, m2), (110.0, 220.0))
        m3 = {"origin_xy": [100, 200], "scale": 0.5, "bbox": [100, 200, 500, 500]}
        self.assertEqual(crop_norm1000_to_screen(500, 500, m3), (300.0, 350.0))

    def test_build_packet_none_arr_hwnd_and_cursor(self):
        pkt = FovealPacker().build_packet(
            [], screen_arr=None, foreground_hwnd=12345, foreground_title="T", cursor_pos=(0, 0)
        )
        self.assertEqual(pkt.foreground_hwnd, 12345)
        self.assertEqual(pkt.foreground_title, "T")
        self.assertEqual(pkt.cursor_pos, (0, 0))
        if sys.platform == "win32":
            w = ctypes.windll.user32.GetSystemMetrics(0)
            self.assertEqual(pkt.width, w)


class TestChangeAtlas(unittest.TestCase):
    def test_static_background_zero_false_positive(self):
        tr = ChangeAtlasTracker()
        bg = _base_screen(640, 480)
        for _ in range(8):
            self.assertEqual(tr.push(bg), [])

    def test_small_text_change_detected(self):
        tr = ChangeAtlasTracker(tile_size=32, threshold=18.0)
        bg = _base_screen(640, 480)
        tr.push(bg)
        fr = bg.copy()
        im = Image.fromarray(fr)
        from PIL import ImageDraw
        d = ImageDraw.Draw(im)
        d.text((105, 103), "Hello World 123", fill=(255, 255, 255))
        # 加几个细像素笔画模拟小字结构
        arr = np.array(im)
        for y in range(120, 140, 3):
            arr[y:y + 1, 200:260] = 250
        boxes = tr.push(arr)
        self.assertTrue(len(boxes) >= 1, "small text change must be detected")
        target = BBox(100, 98, 170, 50)
        self.assertTrue(any(b.intersects(target) for b in boxes))

    def test_external_jitter_habituation_weight_drops(self):
        tr = ChangeAtlasTracker(tile_size=32, threshold=18.0)
        bg = _base_screen(640, 480)
        tr.push(bg)
        alt = bg.copy()
        alt[64:160, 64:160] = (alt[64:160, 64:160].astype(np.int16) * -1 + 255).astype(np.uint8)
        boxes_early = len(tr.push(alt))
        counts_late = []
        for i in range(35):
            frame = alt if i % 2 == 0 else bg
            bs = tr.push(frame)
            if i >= 30:
                counts_late.append(len(bs))
        hw = tr.habit_weights
        region_weights = hw[2:5, 2:5]
        self.assertLess(float(region_weights.min()), 0.5)
        self.assertTrue(sum(counts_late) < boxes_early * 2 + 6)

    def test_atlas_grid_padding_and_header_non_overlap(self):
        tr = ChangeAtlasTracker()
        cur = _base_screen(1200, 800)
        boxes = [
            BBox(50, 60, 80, 40), BBox(420, 90, 120, 50), BBox(800, 80, 60, 60),
            BBox(150, 420, 150, 80), BBox(620, 450, 90, 40),
        ]
        for i, b in enumerate(boxes):
            cur[b.y:b.y2, b.x:b.x2] = (30 + i * 40, 120, 200)
        png, txt, meta = tr.build_atlas(cur, boxes, padding=10, header_h=36, cell_w=320, cell_h=200)
        self.assertIsNotNone(png)
        self.assertGreaterEqual(meta["padding"], 24)
        im = np.asarray(Image.open(io.BytesIO(png)))
        self.assertEqual(im.shape[2], 3)
        pad = meta["padding"]
        hh = meta["header_h"]
        cw, ch = meta["cell_w"], meta["cell_h"]
        # 1) 列间白边与左右外边距 ≥24px 且全为纯白 (255,255,255)
        col_gap_x0 = pad + cw
        col_gap = im[:, col_gap_x0:col_gap_x0 + pad]
        self.assertTrue(np.all(col_gap == 255))
        self.assertTrue(np.all(im[:, :pad] == 255))
        # 2) 行间白边纯白
        row_gap_y0 = pad + hh + ch
        self.assertTrue(np.all(im[row_gap_y0:row_gap_y0 + pad, :] == 255))
        # 3) 编号外置在标题栏，标题栏文字像素绝不落入下方图块区域
        for lbl, info in meta["cells"].items():
            tr_x0, tr_y0, tr_x1, tr_y1 = info["title_rect"]
            self.assertEqual(tr_y1 - tr_y0, hh)
            title_region = im[tr_y0:tr_y1, tr_x0:tr_x1]
            self.assertTrue((title_region < 100).any(), f"{lbl} label missing")
            ix, iy = info["ix"], info["iy"]
            self.assertEqual(iy, tr_y1)  # 图块紧接标题栏下方，零重叠
            self.assertGreaterEqual(ix, pad)
            self.assertLessEqual(iy + info["ph"], im.shape[0] - pad)
            self.assertLessEqual(ix + info["pw"], im.shape[1] - pad)
            # 底部保留白边：图块在 cell 内等比缩放后多余区域留白
            if info["ph"] < ch:
                white_tail = im[iy + info["ph"]:tr_y0 + hh + ch, ix:ix + info["pw"]]
                self.assertTrue(np.all(white_tail == 255))

    def test_atlas_uia_association_text(self):
        tr = ChangeAtlasTracker()
        cur = _base_screen(800, 600)
        b = BBox(100, 100, 120, 44)
        cur[b.y:b.y2, b.x:b.x2] = (10, 180, 90)
        uia = [_ui(3, "确定", "Button", BBox(100, 100, 120, 44))]
        _, txt, _ = tr.build_atlas(cur, [b], uia_elements=uia)
        self.assertIn("关联控件「确定」(Button)", txt)

    def test_atlas_point_to_screen_roundtrip(self):
        tr = ChangeAtlasTracker()
        cur = _base_screen(1400, 900)
        boxes = [BBox(123, 87, 210, 90), BBox(700, 420, 500, 360), BBox(50, 650, 64, 30)]
        for b in boxes:
            cur[b.y:b.y2, b.x:b.x2] = (240, 80, 40)
        png, _, meta = tr.build_atlas(cur, boxes)
        im = np.asarray(Image.open(io.BytesIO(png)))
        self.assertEqual(im.shape[1], meta["atlas_w"])
        self.assertEqual(im.shape[0], meta["atlas_h"])
        self.assertGreater(len(meta["cells"]), 0)
        for label, info in meta["cells"].items():
            bx, by = info["bbox"][0], info["bbox"][1]
            # 测试若干落在放置图块内部的像素点 -> 屏幕坐标 -> 逆推误差 <0.5px
            for fx, fy in [(0.1, 0.2), (0.5, 0.5), (0.83, 0.77)]:
                ax = info["ix"] + fx * (info["pw"] - 1)
                ay = info["iy"] + fy * (info["ph"] - 1)
                sx, sy = ChangeAtlasTracker.atlas_pixel_to_screen(ax, ay, label, meta)
                self.assertTrue(info["bbox"][0] <= sx <= info["bbox"][2])
                self.assertTrue(info["bbox"][1] <= sy <= info["bbox"][3])
                # 逆推回 atlas 像素检查一致性
                ax_back = info["ix"] + (sx - bx) * info["scale_x"]
                ay_back = info["iy"] + (sy - by) * info["scale_y"]
                self.assertLess(abs(ax_back - ax), 0.5)
                self.assertLess(abs(ay_back - ay), 0.5)
                # norm1000 版本一致性
                nx = ax * 1000.0 / meta["atlas_w"]
                ny = ay * 1000.0 / meta["atlas_h"]
                sx2, sy2 = ChangeAtlasTracker.atlas_point_to_screen(
                    nx, ny, label, meta, meta["atlas_w"], meta["atlas_h"]
                )
                self.assertLess(abs(sx2 - sx), 1.0)
                self.assertLess(abs(sy2 - sy), 1.0)

    def test_atlas_empty_returns_none(self):
        tr = ChangeAtlasTracker()
        png, txt, meta = tr.build_atlas(_base_screen(320, 240), [])
        self.assertIsNone(png)
        self.assertEqual(txt, "")
        self.assertIsInstance(meta, dict)

    def test_popup_freeze_retention(self):
        rng = np.random.default_rng(11)
        bg = rng.integers(30, 80, size=(600, 900, 3), dtype=np.uint8)
        popup_box = BBox(300, 200, 260, 180)
        f1 = bg.copy()
        # 红底弹窗 + 白色文字笔画
        f1[200:380, 300:560] = (230, 20, 20)
        for y in range(240, 340, 18):
            f1[y:y + 5, 330:530] = (250, 250, 250)

        tr = ChangeAtlasTracker()
        tr.push(bg)
        boxes1 = tr.push(f1)
        self.assertTrue(len(boxes1) >= 1)
        tr.commit_change_snapshot(popup_box, f1)
        self.assertTrue(any(len(v[0]) > 0 for v in tr.last_active_crops.values()))

        # t2 弹窗消失，回到背景
        f2 = bg.copy()
        boxes2 = tr.push(f2)
        png, txt, meta = tr.build_atlas(f2, boxes2)
        self.assertIsNotNone(png)
        self.assertIn("已关闭残留记录", txt)
        self.assertIn("不可点击", txt)
        self.assertIn("勿点", txt)

        # last_active_crops 快照像素保留红色底与白色文字
        snaps = [v[0] for v in tr.last_active_crops.values()]
        self.assertTrue(any(
            ((s[:, :, 0] > 200) & (s[:, :, 1] < 70)).any() and (s.min(axis=2) > 230).any()
            for s in snaps
        ))
        # Atlas 画布上闭窗格内也真实画出了红底白字快照像素，且被标记 closed
        closed_cells = [c for c in meta["cells"].values() if c["closed"]]
        self.assertTrue(len(closed_cells) >= 1)
        canvas = np.asarray(Image.open(io.BytesIO(png)))
        found_red = False
        for c in closed_cells:
            x0, y0, x1, y1 = c["image_rect"]
            cell = canvas[y0:y1, x0:x1]
            if ((cell[:, :, 0] > 200) & (cell[:, :, 1] < 70)).any() and (cell.min(axis=2) > 230).any():
                found_red = True
        self.assertTrue(found_red)

        # TTL 过期后清理，不再残留
        tr.ttl_ms = 1.0
        time.sleep(0.01)
        tr.push(bg)
        self.assertEqual(len(tr.last_active_crops), 0)
        self.assertEqual(sum(1 for v in tr._crop_closed.values() if v), 0)

    def test_static_open_popup_never_marked_closed(self):
        rng = np.random.default_rng(21)
        bg = rng.integers(30, 70, size=(400, 600, 3), dtype=np.uint8)
        pop = bg.copy()
        pop[100:280, 100:380] = (220, 30, 30)
        for y in range(130, 250, 20):
            pop[y:y + 5, 120:360] = (250, 250, 250)
        tr = ChangeAtlasTracker()
        tr.push(bg)
        last_boxes = []
        for _ in range(20):
            last_boxes = tr.push(pop)
        # 弹窗仍静止显示在屏幕上：绝不标记为已关闭，也不写“不可点击”误导模型
        self.assertFalse(any(tr._crop_closed.values()))
        _, txt, meta = tr.build_atlas(pop, last_boxes)
        self.assertFalse(any(c["closed"] for c in meta["cells"].values()))
        self.assertNotIn("不可点击", txt)
        # 真正消失后才标记 closed 并保留防误点提示
        tr.push(bg)
        self.assertTrue(any(tr._crop_closed.values()))
        _, txt2, _ = tr.build_atlas(bg, [])
        self.assertIn("不可点击", txt2)

    def test_close_detection_ignores_unrelated_edge_change(self):
        bg = np.full((400, 600, 3), 50, dtype=np.uint8)
        pop = bg.copy()
        pop[100:280, 100:380] = (230, 20, 20)
        tr = ChangeAtlasTracker()
        tr.push(bg)
        tr.push(pop)
        tr.commit_change_snapshot(BBox(100, 100, 280, 180), pop)
        # 弹窗消失回背景；框外下方出现一小块无关变化，不影响该快照判定关闭与防误点标注
        kb = next(v[1] for k, v in tr.last_active_crops.items() if not tr._crop_closed[k])
        gone_frame = bg.copy()
        strip_y = min(bg.shape[0] - 10, kb.y2 + 6)
        gone_frame[strip_y:strip_y + 4, 140:260] = (0, 255, 0)
        tr.push(gone_frame)
        self.assertTrue(any(tr._crop_closed.values()))
        _, txt, _ = tr.build_atlas(gone_frame, [BBox(140, strip_y, 120, 4)])
        self.assertIn("不可点击", txt)

    def test_multi_popup_only_closed_one_marked(self):
        rng = np.random.default_rng(31)
        bg = rng.integers(30, 60, size=(500, 900, 3), dtype=np.uint8)
        pop_a, pop_b = BBox(80, 80, 220, 160), BBox(520, 90, 220, 160)
        both = bg.copy()
        for bx, col in [(pop_a, (230, 25, 25)), (pop_b, (20, 90, 235))]:
            both[bx.y:bx.y2, bx.x:bx.x2] = col
            both[bx.y + 30:bx.y2 - 30:20, bx.x + 20:bx.x2 - 20] = 255
        only_b = both.copy()
        only_b[pop_a.y:pop_a.y2, pop_a.x:pop_a.x2] = bg[pop_a.y:pop_a.y2, pop_a.x:pop_a.x2]

        tr = ChangeAtlasTracker()
        tr.push(bg)
        last_boxes = []
        for _ in range(25):
            last_boxes = tr.push(both)
        bs_after_a = tr.push(only_b)
        closed_keys = {k for k, c in tr._crop_closed.items() if c}
        self.assertEqual(len(closed_keys), 1)
        ck = next(iter(closed_keys))
        snap_arr, _, _ = tr.last_active_crops[ck]
        # 留下的关联快照必须是 A 的红色像素而非 B 的蓝色或背景
        self.assertTrue(((snap_arr[:, :, 0] > 200) & (snap_arr[:, :, 1] < 60)).mean() > 0.5)
        _, txt, meta = tr.build_atlas(only_b, bs_after_a)
        closed_flags = [c["closed"] for c in meta["cells"].values()]
        self.assertIn(True, closed_flags)
        self.assertIn(False, closed_flags)
        self.assertIn("不可点击", txt)

    def test_sparse_text_popup_long_still_then_close(self):
        rng = np.random.default_rng(33)
        bg = rng.integers(30, 65, size=(400, 600, 3), dtype=np.uint8)
        pop = bg.copy()
        # 纯文字笔画变化（不铺底色矩形）：稀疏笔画占比约 10%
        for y in range(115, 205, 12):
            for x in range(110, 290, 18):
                pop[y:y + 4, x:x + 7] = (245, 245, 245)
        tr = ChangeAtlasTracker()
        tr.push(bg)
        for _ in range(20):
            tr.push(pop)
        self.assertFalse(any(tr._crop_closed.values()))
        tr.push(bg)
        self.assertTrue(any(tr._crop_closed.values()))
        png, txt, meta = tr.build_atlas(bg, [])
        self.assertIsNotNone(png)
        self.assertIn("不可点击", txt)

    def test_numeric_keypad_buttons_not_collapsed(self):
        elems = [_ui(i + 1, str(i + 1), "Button") for i in range(9)]
        ranked = rank_ui_candidates(elems, max_k=40)
        self.assertEqual(len(ranked), 9)

    def test_adjacent_merged_popups_partial_close_not_marked_whole(self):
        bg = np.full((500, 900, 3), 50, dtype=np.uint8)
        ax, ay, aw, ah = 100, 100, 120, 100
        bx, by, bw, bh = 228, 100, 120, 100
        both = bg.copy()
        both[ay:ay + ah, ax:ax + aw] = (230, 20, 20)
        both[by:by + bh, bx:bx + bw] = (20, 90, 230)
        only_b = both.copy()
        only_b[ay:ay + ah, ax:ax + aw] = bg[ay:ay + ah, ax:ax + aw]
        tr = ChangeAtlasTracker()
        tr.push(bg)
        last = tr.push(both)
        self.assertEqual(len(tr.last_active_crops), 1)  # 合并成一个大快照
        tr.push(only_b)
        # B 仍存活于合并区域内部 -> 合并快照不得被整片误标 closed
        self.assertFalse(any(tr._crop_closed.values()))
        # 全部消失后合并快照正常关闭并保留像素
        tr.push(bg)
        self.assertTrue(any(tr._crop_closed.values()))
        _, txt, _ = tr.build_atlas(bg, [])
        self.assertIn("不可点击", txt)

    def test_manual_commit_background_does_not_overwrite_snapshot(self):
        bg = np.full((300, 300, 3), 40, dtype=np.uint8)
        pop = bg.copy()
        pop[50:120, 50:120] = (220, 30, 30)
        tr = ChangeAtlasTracker()
        tr.push(bg)
        tr.push(pop)
        tr.commit_change_snapshot(BBox(50, 50, 70, 70), pop)
        key = next(iter(tr.last_active_crops))
        before = tr.last_active_crops[key][0].copy()
        tr.commit_change_snapshot(BBox(50, 50, 70, 70), bg)
        np.testing.assert_array_equal(tr.last_active_crops[key][0], before)

    def test_atlas_module_level_and_pixel_mode_mapping(self):
        from neurocu.vision.delta_atlas import atlas_point_to_screen as mod_fn
        tr = ChangeAtlasTracker()
        cur = _base_screen(800, 600)
        b = BBox(100, 120, 240, 120)
        cur[b.y:b.y2, b.x:b.x2] = (200, 50, 50)
        png, _, meta = tr.build_atlas(cur, [b])
        label = next(iter(meta["cells"]))
        info = meta["cells"][label]
        ax, ay = info["ix"] + 20.0, info["iy"] + 10.0
        s1 = mod_fn(ax, ay, label, meta, meta["atlas_w"], meta["atlas_h"], coord_mode="pixels")
        s2 = ChangeAtlasTracker.atlas_point_to_screen(ax, ay, label, meta, meta["atlas_w"], meta["atlas_h"], coord_mode="pixels")
        self.assertEqual(s1, s2)
        nx, ny = ax * 1000.0 / meta["atlas_w"], ay * 1000.0 / meta["atlas_h"]
        s3 = mod_fn(nx, ny, label, meta, meta["atlas_w"], meta["atlas_h"])
        self.assertLess(abs(s1[0] - s3[0]), 1.0)
        self.assertLess(abs(s1[1] - s3[1]), 1.0)


_TK_SCRIPT = r"""
import ctypes, json, os, sys, time
ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
import tkinter as tk

root = tk.Tk()
root.title("KC2_PrintWindow_SelfTest")
root.geometry("480x320+60+60")
root.attributes("-topmost", True)
cv = tk.Canvas(root, width=480, height=320, bg="#202040", highlightthickness=0, bd=0)
cv.pack(fill="both", expand=True)
for y in range(0, 320, 20):
    for x in range(0, 240, 20):
        c1 = "#00EE44" if (x // 20 + y // 20) % 2 == 0 else "#00B833"
        c2 = "#FF8A10" if (x // 20 + y // 20) % 2 == 0 else "#D828A0"
        cv.create_rectangle(x, y, x + 18, y + 18, fill=c1, outline="")
        cv.create_rectangle(x + 240, y, x + 260, y + 18, fill=c2, outline="")
root.update()
rx, ry = root.winfo_rootx(), root.winfo_rooty()
occ = tk.Toplevel(root)
occ.title("KC2_Occluder_SelfTest")
occ.attributes("-topmost", True)
occ.geometry(f"235x305+{rx + 3}+{ry + 28}")
occ.configure(bg="#3C3C3C")
occ.update()
root.update()
u32 = ctypes.windll.user32
hwnd = int(u32.GetAncestor(root.winfo_id(), 2)) or int(root.winfo_id())
print(json.dumps({"hwnd": hwnd, "pid": os.getpid(), "rx": root.winfo_rootx(), "ry": root.winfo_rooty()}), flush=True)
while True:
    try:
        root.update()
        time.sleep(0.03)
    except Exception:
        break
"""


class TestRealWin32Capture(unittest.TestCase):
    def test_real_gdi_capture_screen(self):
        if sys.platform != "win32":
            self.skipTest("Windows only")
        cap = WinScreenCapture()
        arr, box = cap.capture_screen(0)
        w = ctypes.windll.user32.GetSystemMetrics(0)
        h = ctypes.windll.user32.GetSystemMetrics(1)
        self.assertEqual(arr.dtype, np.uint8)
        self.assertEqual(arr.shape, (h, w, 3))
        self.assertEqual((box.w, box.h), (w, h))
        self.assertEqual((box.x, box.y), (0, 0))
        self.assertGreater(float(arr.mean()), 5.0, "screen must not be all black")
        self.assertGreater(float(arr.std()), 5.0, "screen must not be single uniform color")

        t0 = time.perf_counter()
        n_iter = 10
        for _ in range(n_iter):
            cap.capture_screen(0)
        avg_ms = (time.perf_counter() - t0) * 1000.0 / n_iter

        png, pw, ph = WinScreenCapture.to_png_bytes(arr, fmt="PNG", max_side=1280)
        self.assertEqual(max(pw, ph), 1280)
        self.assertEqual(Image.open(io.BytesIO(png)).size, (pw, ph))
        bench_file = TMP_DIR / "capture_bench.json"
        old = json.loads(bench_file.read_text("utf-8")) if bench_file.exists() else {}
        old[sys.version.split()[0]] = round(avg_ms, 2)
        bench_file.write_text(json.dumps(old, indent=2), encoding="utf-8")

    def test_capture_window_printwindow_occlusion(self):
        if sys.platform != "win32":
            self.skipTest("Windows only")
        proc = subprocess.Popen(
            [sys.executable, "-B", "-c", _TK_SCRIPT],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        hwnd, child_pid = 0, 0
        try:
            q: queue.Queue = queue.Queue()

            def _reader():
                try:
                    q.put(proc.stdout.readline())
                except Exception as e:
                    q.put(e)

            t = threading.Thread(target=_reader, daemon=True)
            t.start()
            line = q.get(timeout=20.0)
            self.assertTrue(line.strip(), f"tk child no output, poll={proc.poll()}")
            info = json.loads(line)
            hwnd, child_pid = int(info["hwnd"]), int(info["pid"])
            self.assertGreater(child_pid, 0)
            self.assertNotEqual(child_pid, os.getpid())

            cap = WinScreenCapture()
            time.sleep(0.25)
            res = cap.capture_window(hwnd, use_print_window=True)
            self.assertIsNotNone(res)
            arr, box = res
            self.assertEqual(arr.ndim, 3)
            self.assertEqual(arr.shape[2], 3)
            self.assertGreater(box.w, 400)
            self.assertGreater(box.h, 280)
            # PrintWindow 应穿透遮挡拿到左半边亮绿色棋盘格（遮挡物是纯灰 #3C3C3C）
            sub = arr[40:min(arr.shape[0], 280), 30:200]
            green = ((sub[:, :, 1] > 160) & (sub[:, :, 0] < 60) & (sub[:, :, 2] < 100)).sum()
            orange = ((sub[:, :, 0] > 200) & (sub[:, :, 1] > 100) & (sub[:, :, 1] < 180)).sum()
            self.assertGreater(int(green), 800, f"PrintWindow failed to bypass occluder, green={green}")
            # 右半边未被遮挡区域橙色/品红块也在
            sub_r = arr[40:min(arr.shape[0], 280), max(240, box.w - 230):box.w - 20]
            if sub_r.size:
                orange_r = ((sub_r[:, :, 0] > 180) & ((sub_r[:, :, 1] > 80) | (sub_r[:, :, 2] > 120))).sum()
                self.assertGreater(int(orange_r), 400)

            # BitBlt 回退路径也能抓图；同一块左半区域在 BitBlt 下被遮挡物盖住，绿像素显著少于 PrintWindow
            res2 = cap.capture_window(hwnd, use_print_window=False)
            self.assertIsNotNone(res2)
            arr2, box2 = res2
            self.assertEqual(arr2.shape, arr.shape)
            sub2 = arr2[40:min(arr2.shape[0], 280), 30:200]
            green2 = ((sub2[:, :, 1] > 160) & (sub2[:, :, 0] < 60) & (sub2[:, :, 2] < 100)).sum()
            self.assertLess(int(green2), int(green) * 0.4)

            png, w, h = to_png_bytes(arr, fmt="PNG", max_side=640)
            self.assertGreater(len(png), 100)
        finally:
            # 只关闭本测试自己 spawn 并记录过 PID/HWND 的测试窗口（兼容 .venv 启动器再派生子进程的情况）
            try:
                ctypes.windll.user32.PostMessageW(hwnd, 0x0010, 0, 0)  # WM_CLOSE 仅发给自建测试 HWND
            except Exception:
                pass
            if child_pid:
                try:
                    import signal
                    os.kill(child_pid, signal.SIGTERM)
                except Exception:
                    pass
            try:
                proc.terminate()
            except Exception:
                pass
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
            if proc.stdout:
                proc.stdout.close()
            if proc.stderr:
                proc.stderr.close()

    def test_capture_window_invalid_handle(self):
        cap = WinScreenCapture()
        self.assertIsNone(cap.capture_window(0))


class TestNoCv2Dependency(unittest.TestCase):
    def test_python313_without_cv2_runs_core_pipeline(self):
        py313 = Path(r"C:\Python313\python.exe")
        if not py313.exists():
            self.skipTest("C:/Python313/python.exe not present")
        code = (
            "import sys; sys.path.insert(0, r'%s');"
            "import numpy as np;"
            "import neurocu.vision as v;"
            "from neurocu.contracts import BBox;"
            "a = np.zeros((240, 320, 3), dtype=np.uint8);"
            "p = v.FovealPacker().build_packet([], screen_arr=a, focus_rois=[BBox(10,10,80,60)]);"
            "t = v.ChangeAtlasTracker(); t.push(a);"
            "at, txt, meta = t.build_atlas(a, [BBox(20,20,60,40)]);"
            "assert p.png_bytes and p.foveal_crops and at is not None;"
            "assert 'cv2' not in sys.modules, 'cv2 must not be imported';"
            "print('OK313')"
        ) % str(SRC)
        out = subprocess.run(
            [str(py313), "-B", "-c", code],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60,
        )
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("OK313", out.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
