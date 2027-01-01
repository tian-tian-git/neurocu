"""测试公共辅助：内存 PNG 生成、fake OCR 引擎与 OCR 行构造。"""
from __future__ import annotations

import io
import os
import sys
from typing import Callable, Optional

from PIL import Image, ImageDraw, ImageFont

from pathlib import Path
ROOT = str(Path(__file__).resolve().parents[2])

from neurocu.hybrid_router import OcrLineBox, OcrResult, OcrWordBox, Rect


def make_png(size=(400, 300), color=(255, 255, 255)) -> bytes:
    img = Image.new("RGB", size, color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def make_png_with_bars(boxes_xywh, size=(400, 300)) -> bytes:
    """生成带深色矩形墨迹条的测试图，供假 OCR bbox 与像素位置一致的场景使用。"""
    img = Image.new("RGB", size, (255, 255, 255))
    draw = ImageDraw.Draw(img)
    for x, y, w, h in boxes_xywh:
        draw.rectangle([int(x), int(y), int(x + w), int(y + h)], fill=(17, 24, 39))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def render_text_png(text: str, size=(800, 400), pos=(80, 160), font_size=44,
                    bg=(255, 255, 255), fg=(15, 23, 42), font_path=None) -> tuple[bytes, list[int]]:
    """渲染清晰文字图片，返回 (png_bytes, 文字像素bbox [x1,y1,x2,y2])。"""
    img = Image.new("RGB", size, bg)
    draw = ImageDraw.Draw(img)
    fp = font_path or r"C:\Windows\Fonts\arial.ttf"
    font = ImageFont.truetype(fp, font_size)
    draw.text(pos, text, font=font, fill=fg)
    bbox = draw.textbbox(pos, text, font=font)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue(), [int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])]


def ocr_line(text: str, x: float, y: float, w: float, h: float,
             conf: float = 0.0, split_words: bool = True) -> OcrLineBox:
    parts = text.split(" ") if split_words and " " in text else [text]
    words = []
    total_chars = sum(len(p) for p in parts) or 1
    cx = x
    for p in parts:
        pw = w * len(p) / total_chars
        words.append(OcrWordBox(text=p, bbox=Rect(int(round(cx)), int(round(y)),
                                                  max(1, int(round(pw))), int(round(h))),
                                confidence=conf))
        cx += pw + (w / total_chars) * 0.5 if len(parts) > 1 else 0
    if len(parts) > 1:
        # 均匀重排，保证并集恰好为 (x, y, w, h)
        step = w / len(parts)
        words = [OcrWordBox(text=p, bbox=Rect(int(round(x + i * step)), int(round(y)),
                                              max(1, int(round(step * 0.85))), int(round(h))),
                            confidence=conf)
                 for i, p in enumerate(parts)]
    return OcrLineBox(text=text, bbox=Rect(int(round(x)), int(round(y)), int(round(w)), int(round(h))),
                      words=words)


class FakeOcrEngine:
    """可编程 fake OCR 引擎：记录真实调用次数与收到的 PNG，返回预设或回调结果。"""

    def __init__(self, responder: Optional[Callable] = None, default_result: Optional[OcrResult] = None,
                 delay_ms: float = 0.0) -> None:
        self.responder = responder
        self.default_result = default_result if default_result is not None else OcrResult()
        self.delay_ms = delay_ms
        self.calls: list[bytes] = []
        self.closed = False

    def ocr_png_bytes(self, png_bytes: bytes, work_dir: Optional[str] = None):
        if self.closed:
            raise RuntimeError("fake engine used after close")
        if self.delay_ms > 0:
            import time
            time.sleep(self.delay_ms / 1000.0)
        idx = len(self.calls)
        self.calls.append(png_bytes)
        if self.responder is not None:
            out = self.responder(png_bytes, idx)
            if out is not None:
                return out
        return self.default_result

    def close(self) -> None:
        self.closed = True
