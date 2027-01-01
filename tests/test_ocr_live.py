# -*- coding: utf-8 -*-
"""真实 Windows.Media.Ocr WinRT 离线图片识别实测（纯图像输入，零键鼠操作；引擎不可用则如实跳过）。"""
from __future__ import annotations

import io
import time
import unittest
from neurocu.ocr import OcrSideband, WinRtOcrClient


def make_text_png(text: str, font_path: str, size: int) -> bytes:
    from PIL import Image, ImageDraw, ImageFont
    img = Image.new("RGB", (800, 200), "white")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype(font_path, size)
    except OSError:
        font = ImageFont.load_default()
    draw.text((30, 50), text, fill="black", font=font)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class TestWinRtLive(unittest.TestCase):
    client = None

    engine_lang = ""

    skip_reason = ""

    @classmethod
    def setUpClass(cls):
        try:
            cls.client = WinRtOcrClient(startup_timeout_s=25.0, timeout_s=15.0)
            cls.engine_lang = cls.client.engine_lang
        except Exception as exc:
            tail = " | ".join(list(cls.client.stderr_tail)[-5:]) if cls.client is not None else ""
            cls.skip_reason = f"本机 WinRT OCR 不可用，已如实跳过并记录原因: {exc} {tail}"
            cls.client = None

    @classmethod
    def tearDownClass(cls):
        if cls.client is not None:
            cls.client.close()
            cls.client = None

    def setUp(self):
        if self.client is None:
            self.skipTest(self.skip_reason)

    def test_live_chinese_recognition(self):
        png = make_text_png("保存成功", r"C:\Windows\Fonts\msyh.ttc", 48)
        sb = OcrSideband(engine=self.client)
        result = sb.recognize(png)
        print(f"\n[LIVE-ZH] engine_lang={result.engine_lang} text={result.text!r} elapsed_ms={result.elapsed_ms:.1f}")
        self.assertTrue(result.text.strip())
        self.assertTrue(any(ch in result.text for ch in "保存成功"), f"unexpected OCR text: {result.text!r}")
        self.assertTrue(any(w.bbox.w > 0 and w.bbox.h > 0 for w in result.words))

    def test_live_english_recognition(self):
        png = make_text_png("Approve 42", r"C:\Windows\Fonts\arial.ttf", 60)
        sb = OcrSideband(engine=self.client)
        result = sb.recognize(png)
        print(f"\n[LIVE-EN] engine_lang={result.engine_lang} text={result.text!r} elapsed_ms={result.elapsed_ms:.1f}")
        self.assertIn("42", result.text)
        self.assertTrue(any(w.bbox.w > 0 and w.bbox.h > 0 for w in result.words))

    def test_live_persistent_cache_and_timing(self):
        png = make_text_png("Approve 42", r"C:\Windows\Fonts\arial.ttf", 60)
        sb = OcrSideband(engine=self.client)
        timings = []
        for _ in range(5):
            t0 = time.perf_counter()
            sb.recognize(png)
            timings.append((time.perf_counter() - t0) * 1000.0)
        self.assertEqual(sb.stats["engine_calls"], 1)
        self.assertEqual(sb.stats["cache_hits"], 4)
        print(
            f"\n[LIVE-TIMING] engine_lang={self.engine_lang} first={timings[0]:.1f}ms "
            f"cache_hit_avg={sum(timings[1:]) / 4:.2f}ms"
        )
        self.assertGreater(timings[0], 0.0)
