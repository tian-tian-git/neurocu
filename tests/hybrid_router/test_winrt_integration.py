"""真实 WinRT OCR 集成测试（离线本机 Windows.Media.Ocr 长驻 worker，不联网、不动鼠标键盘）。

断言针对微软雅黑高对比清晰中文文本（WinRT 中文引擎框与像素框一致），避免脆弱字体假设；共 6 个集成测试。
"""
from __future__ import annotations

import io
import os
import tempfile
import shutil
import unittest

from PIL import Image, ImageDraw, ImageFont

from .helpers import ROOT, render_text_png
import sys

from neurocu.hybrid_router import (
    HybridGroundingRouter, OcrProvider, Rect, StaticUIAProvider, UIANode, WinRtOcrClient,
)

WORK_DIR = tempfile.mkdtemp(prefix="neurocu_hr_ocr_it_")
MSYH = r"C:\Windows\Fonts\msyh.ttc"


class TestWinRtIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if os.path.exists(WORK_DIR):
            shutil.rmtree(WORK_DIR, ignore_errors=True)
        os.makedirs(WORK_DIR, exist_ok=True)
        cls.client = WinRtOcrClient()
        cls.ocr = OcrProvider(engine=cls.client, work_dir=WORK_DIR, max_cache=512)

    @classmethod
    def tearDownClass(cls):
        cls.ocr.close()
        cls.client.close()
        shutil.rmtree(WORK_DIR, ignore_errors=True)

    def test_1_client_ping_and_real_ocr_png_bytes_cleanup(self):
        self.assertTrue(self.client.is_alive())
        self.assertTrue(bool(self.client.engine_lang))
        png, gt = render_text_png("保存", pos=(120, 150), font_size=48, font_path=MSYH)
        res = self.client.ocr_png_bytes(png, work_dir=WORK_DIR)
        self.assertIn("保存", (res.text or "").replace(" ", ""))
        self.assertGreaterEqual(len(res.lines), 1)
        for line in res.lines:
            self.assertGreater(line.bbox.w, 0)
            self.assertGreater(line.bbox.h, 0)
        self.assertEqual([f for f in os.listdir(WORK_DIR) if f.endswith(".png")], [])

    def test_2_tier1_hit_zero_real_winrt_calls(self):
        before_calls = self.ocr.stats["calls"]
        png, gt = render_text_png("取消", pos=(200, 200), font_size=44, font_path=MSYH)
        uia = StaticUIAProvider([UIANode("取消", role="Button", bbox=Rect.from_xyxy(*gt))])
        router = HybridGroundingRouter(uia, ocr_provider=self.ocr)
        res = router.ground("取消", screen_png_bytes=png)
        self.assertTrue(res["found"])
        self.assertEqual(res["tier"], "uia")
        self.assertEqual(res["ocr_calls"], 0)
        self.assertEqual(self.ocr.stats["calls"], before_calls)
        self.assertTrue(gt[0] <= res["x"] < gt[2] and gt[1] <= res["y"] < gt[3])

    def test_3_tier2_coarse_or_foveal_grounds_clear_button_in_gt(self):
        self.ocr.clear_cache()
        png, gt = render_text_png("确定", pos=(180, 140), font_size=48, font_path=MSYH)
        router = HybridGroundingRouter(StaticUIAProvider([]), ocr_provider=self.ocr,
                                       max_rois=6, max_variants=3)
        res = router.ground("确定", screen_png_bytes=png)
        self.assertTrue(res["found"], f"res={res}")
        self.assertIn(res["tier"], ("ocr_coarse", "foveal"))
        self.assertTrue(gt[0] <= res["x"] < gt[2] and gt[1] <= res["y"] < gt[3],
                        f"click=({res['x']},{res['y']}) not in gt={gt}")
        self.assertGreaterEqual(res["ocr_calls"], 1)

    def test_4_multi_query_on_same_real_image_cache_no_crosstalk(self):
        self.ocr.clear_cache()
        img = Image.new("RGB", (900, 500), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        font = ImageFont.truetype(MSYH, 44)
        draw.text((80, 100), "保存", font=font, fill=(0, 0, 0))
        draw.text((560, 320), "取消", font=font, fill=(0, 0, 0))
        b1 = draw.textbbox((80, 100), "保存", font=font)
        b2 = draw.textbbox((560, 320), "取消", font=font)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        png = buf.getvalue()

        router = HybridGroundingRouter(StaticUIAProvider([]), ocr_provider=self.ocr,
                                       max_rois=4, max_variants=2, budget_ms=8000.0)
        ra = router.ground("保存", screen_png_bytes=png)
        rb = router.ground("取消", screen_png_bytes=png)
        self.assertTrue(ra["found"] and rb["found"])
        self.assertTrue(b1[0] <= ra["x"] < b1[2] and b1[1] <= ra["y"] < b1[3], f"ra={ra} gt={b1}")
        self.assertTrue(b2[0] <= rb["x"] < b2[2] and b2[1] <= rb["y"] < b2[3], f"rb={rb} gt={b2}")
        self.assertEqual(ra["tier"], "ocr_coarse")
        self.assertEqual(rb["tier"], "ocr_coarse")
        self.assertEqual(rb["ocr_cache_hits"] >= 1, True)  # 同图第二次查询复用粗扫缓存
        # 不存在的文本：max_rois=4/max_variants=2 小规模确认不崩溃、返回 found=False
        rm = router.ground("不存在文本XYZ987", screen_png_bytes=png)
        self.assertFalse(rm["found"])
        self.assertEqual(rm["tier"], "exhausted")

    def test_5_dark_background_white_text_grounding_pipeline(self):
        self.ocr.clear_cache()
        png, gt = render_text_png("提交", pos=(150, 180), font_size=52,
                                  bg=(18, 24, 38), fg=(245, 245, 245), font_path=MSYH)
        before_calls = self.ocr.stats["calls"]
        router = HybridGroundingRouter(StaticUIAProvider([]), ocr_provider=self.ocr,
                                       max_rois=8, max_variants=3, budget_ms=10000.0)
        res = router.ground("提交", screen_png_bytes=png)
        self.assertIn(res["tier"], ("ocr_coarse", "foveal", "exhausted"))
        self.assertIsInstance(res["found"], bool)
        self.assertEqual(res["ocr_calls"], self.ocr.stats["calls"] - before_calls)
        if res["found"]:
            self.assertTrue(gt[0] - 4 <= res["x"] <= gt[2] + 4)
            self.assertTrue(gt[1] - 4 <= res["y"] <= gt[3] + 4)

    def test_6_provider_ownership_and_shared_client_lifecycle(self):
        png, _ = render_text_png("保存", pos=(100, 100), font_size=40, font_path=MSYH)
        temp_prov = OcrProvider(engine=self.client, work_dir=WORK_DIR)
        out = temp_prov.recognize(png)
        out2 = temp_prov.recognize(png)  # 同内容第二次命中缓存，不再调底层引擎
        self.assertIsNotNone(out)
        self.assertEqual(temp_prov.stats["calls"], 1)
        self.assertEqual(temp_prov.stats["cache_hits"], 1)
        temp_prov.close()
        self.assertTrue(self.client.is_alive())
        lazy = OcrProvider(work_dir=WORK_DIR)
        self.assertIsNone(lazy._engine)
        lazy.recognize(png)
        self.assertIsNotNone(lazy._engine)
        self.assertIsInstance(lazy._engine, WinRtOcrClient)
        eng = lazy._engine
        lazy.close()
        self.assertIsNone(lazy._engine)
        self.assertFalse(eng.is_alive())


if __name__ == "__main__":
    unittest.main()
