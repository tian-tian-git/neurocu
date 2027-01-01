"""OCR 结果数据类型（与 neurocu.contracts.BBox 统一物理像素宽高约定）。

WinRT 的 ``OcrWord.BoundingRect`` 返回 ``[X, Y, Width, Height]``，
本模块 ``from_raw`` 统一转成契约 ``BBox(x, y, w, h)``（宽高原语），
绝不把右下坐标与宽高混用。OCR 词/行 ``to_dict()["bbox"]`` 与 ``from_dict``
统一使用 ``[x, y, w, h]``（WinRT 原生顺序，保证往返一致）；
``OcrResult.to_dict()["origin_bbox"]`` 遵循契约 ``BBox.to_list()`` 输出 ``[x1, y1, x2, y2]``。
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Optional

from neurocu.contracts import BBox


def to_bbox(raw: Any) -> BBox:
    """把 [x,y,w,h]（WinRT 原生）或已有 BBox / [x1,y1,x2,y2] 字典转成契约 BBox。"""
    if isinstance(raw, BBox):
        return raw
    if isinstance(raw, dict):
        if {"x", "y", "w", "h"}.issubset(raw.keys()):
            return BBox(int(round(float(raw["x"]))), int(round(float(raw["y"]))),
                        int(round(float(raw["w"]))), int(round(float(raw["h"]))))
        if {"x1", "y1", "x2", "y2"}.issubset(raw.keys()):
            return BBox.from_xyxy(float(raw["x1"]), float(raw["y1"]),
                                  float(raw["x2"]), float(raw["y2"]))
        raise ValueError("bbox dict must contain x/y/w/h or x1/y1/x2/y2")
    if isinstance(raw, (list, tuple)) and len(raw) == 4:
        x, y, w, h = (float(v) for v in raw)
        return BBox(int(round(x)), int(round(y)), int(round(w)), int(round(h)))
    raise ValueError("bbox must be a 4-number sequence or dict")


def map_bbox_to_screen(
    bbox: BBox,
    origin_bbox: Optional[BBox],
    scale: float = 1.0,
    to_screen_coords: bool = True,
) -> BBox:
    """把裁剪图内 bbox 映射回屏幕物理像素。

    ``origin_bbox`` 提供裁剪区域在屏幕上的物理像素原点 (x0, y0)；
    ``scale`` 是图片相对物理屏幕的放大倍数（例如 2.0 表示放大 2 倍截取）：
        screen_x = origin_x + img_x / scale
        screen_y = origin_y + img_y / scale
        screen_w = ceil(screen_x2) - floor(screen_x1)（角点外包差）
        screen_h = ceil(screen_y2) - floor(screen_y1)（角点外包差）
    """
    if not to_screen_coords:
        return bbox
    s = float(scale)
    if not math.isfinite(s) or s <= 0:
        raise ValueError("scale must be positive and finite")
    ox = float(origin_bbox.x) if origin_bbox is not None else 0.0
    oy = float(origin_bbox.y) if origin_bbox is not None else 0.0
    # 修复小框塌缩：先映射左上 (x1,y1) 与右下 (x2,y2) 两个角点，起点 floor、终点 ceil
    # 求外包矩形，宽高取两角点差；任何非零宽/高输入缩放后都 >=1px，不再因 x 与 w 分别 round 而变 0。
    ix1 = int(math.floor(ox + bbox.x / s))
    iy1 = int(math.floor(oy + bbox.y / s))
    ix2 = int(math.ceil(ox + bbox.x2 / s))
    iy2 = int(math.ceil(oy + bbox.y2 / s))
    return BBox(ix1, iy1, max(0, ix2 - ix1), max(0, iy2 - iy1))


@dataclass
class OcrWordBox:
    """单词/汉字识别结果 + 物理像素包围盒。"""

    text: str
    bbox: BBox
    confidence: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {"text": self.text, "bbox": [self.bbox.x, self.bbox.y, self.bbox.w, self.bbox.h],
                "confidence": self.confidence}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "OcrWordBox":
        return cls(
            text=str(d.get("text") or ""),
            bbox=to_bbox(d.get("bbox")),
            confidence=float(d.get("confidence") or 0.0),
        )

    @classmethod
    def from_raw(cls, raw: dict[str, Any]) -> "OcrWordBox":
        """WinRT worker 原始词 dict：``bbox`` 为 ``[X, Y, Width, Height]``。"""
        return cls.from_dict(raw)


@dataclass
class OcrLineBox:
    """OCR 行结果：行文本、行外接框、行内词列表。"""

    text: str
    bbox: BBox
    words: list[OcrWordBox] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "bbox": [self.bbox.x, self.bbox.y, self.bbox.w, self.bbox.h],
            "words": [w.to_dict() for w in self.words],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "OcrLineBox":
        words = [OcrWordBox.from_raw(w) for w in (d.get("words") or []) if isinstance(w, dict)]
        return cls(text=str(d.get("text") or ""), bbox=to_bbox(d.get("bbox")), words=words)

    @classmethod
    def from_raw(cls, raw: dict[str, Any]) -> "OcrLineBox":
        words = [OcrWordBox.from_raw(w) for w in (raw.get("words") or []) if isinstance(w, dict)]
        if words:
            x1 = min(w.bbox.x for w in words)
            y1 = min(w.bbox.y for w in words)
            x2 = max(w.bbox.x2 for w in words)
            y2 = max(w.bbox.y2 for w in words)
            bbox = BBox.from_xyxy(x1, y1, x2, y2)
        else:
            bbox = to_bbox(raw.get("bbox") or [0, 0, 0, 0])
        text = raw.get("text")
        if text is None:
            text = " ".join(w.text for w in words)
        return cls(text=str(text), bbox=bbox, words=words)


@dataclass
class OcrResult:
    """一次 OCR 的完整结果，含帧/图像映射元信息。"""

    text: str = ""
    lines: list[OcrLineBox] = field(default_factory=list)
    engine_lang: str = ""
    frame_seq: int = 0
    image_id: str = ""
    scale: float = 1.0
    origin_bbox: Optional[BBox] = None
    elapsed_ms: float = 0.0
    to_screen_coords: bool = True

    @property
    def words(self) -> list[OcrWordBox]:
        return [w for line in self.lines for w in line.words]

    @property
    def compact_text(self) -> str:
        """去掉所有空白字符后的文本，便于下游 text_present 后效匹配不受 OCR 数字空格分词干扰。"""
        return re.sub(r"\s+", "", self.text)

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "lines": [line.to_dict() for line in self.lines],
            "engine_lang": self.engine_lang,
            "frame_seq": self.frame_seq,
            "image_id": self.image_id,
            "scale": self.scale,
            "origin_bbox": self.origin_bbox.to_list() if self.origin_bbox is not None else None,
            "elapsed_ms": self.elapsed_ms,
            "to_screen_coords": self.to_screen_coords,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "OcrResult":
        raw_lines = d.get("lines") or []
        lines = [
            OcrLineBox.from_raw(item) if isinstance(item, dict) and "words" in item
            else OcrLineBox(text=str(item.get("text") or ""), bbox=to_bbox(item.get("bbox") or [0, 0, 0, 0]))
            for item in raw_lines if isinstance(item, dict)
        ]
        origin = d.get("origin_bbox")
        if isinstance(origin, (list, tuple)) and len(origin) == 4:
            # to_list() 按契约是 [x1,y1,x2,y2]
            origin_bbox = BBox.from_xyxy(*(float(v) for v in origin))
        else:
            origin_bbox = to_bbox(origin) if origin is not None else None
        return cls(
            text=str(d.get("text") or ""),
            lines=lines,
            engine_lang=str(d.get("engine_lang") or ""),
            frame_seq=int(d.get("frame_seq") or 0),
            image_id=str(d.get("image_id") or ""),
            scale=float(d.get("scale") or 1.0),
            origin_bbox=origin_bbox,
            elapsed_ms=float(d.get("elapsed_ms") or 0.0),
            to_screen_coords=bool(d.get("to_screen_coords", True)),
        )

    @classmethod
    def from_raw(cls, raw: dict[str, Any]) -> "OcrResult":
        """解析 worker 单行 JSON 响应。"""
        lines = [
            OcrLineBox.from_raw(item)
            for item in (raw.get("lines") or []) if isinstance(item, dict)
        ]
        return cls(
            text=str(raw.get("text") or ""),
            lines=lines,
            engine_lang=str(raw.get("engine_lang") or ""),
        )
