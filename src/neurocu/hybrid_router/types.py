"""自包含数据类型与文本归一化（不依赖任何其它任务包或主树代码）。"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Optional

_PUNCT_MAP = {
    "：": ":", "，": ",", "、": ",", "。": ".", "！": "!", "？": "?",
    "（": "(", "）": ")", "【": "[", "】": "]", "《": "<", "》": ">",
    "“": '"', "”": '"', "‘": "'", "’": "'",
    "–": "-", "—": "-", "－": "-", "・": ".", "·": ".",
    "；": ";",
}


def normalize_for_match(s: str) -> str:
    """逐字符 NFKC + 标点归一 + 去空白 + 小写，保留词边界供严格裁决使用。"""
    out: list[str] = []
    for ch in (s or ""):
        for sub in unicodedata.normalize("NFKC", ch):
            c = _PUNCT_MAP.get(sub, sub).lower()
            if c.isspace():
                continue
            out.append(c)
    return "".join(out)


@dataclass(frozen=True)
class Rect:
    """[x, y, w, h] 宽高原语，与 WinRT / 契约 BBox 一致。"""

    x: int
    y: int
    w: int
    h: int

    @property
    def x2(self) -> int:
        return self.x + self.w

    @property
    def y2(self) -> int:
        return self.y + self.h

    @property
    def cx(self) -> float:
        return self.x + self.w / 2.0

    @property
    def cy(self) -> float:
        return self.y + self.h / 2.0

    @classmethod
    def from_xyxy(cls, x1: float, y1: float, x2: float, y2: float) -> "Rect":
        return cls(int(round(x1)), int(round(y1)),
                   max(0, int(round(x2 - x1))), max(0, int(round(y2 - y1))))

    def as_xyxy(self) -> list[int]:
        return [self.x, self.y, self.x2, self.y2]

    def union(self, other: "Rect") -> "Rect":
        return Rect.from_xyxy(min(self.x, other.x), min(self.y, other.y),
                              max(self.x2, other.x2), max(self.y2, other.y2))

    def iou(self, other: "Rect") -> float:
        ix = max(0, min(self.x2, other.x2) - max(self.x, other.x))
        iy = max(0, min(self.y2, other.y2) - max(self.y, other.y))
        inter = ix * iy
        union = self.w * self.h + other.w * other.h - inter
        return inter / union if union > 0 else 0.0


@dataclass
class UIANode:
    """无障碍树节点（内存假数据或真实 UIA 适配后填入）。"""

    name: str
    role: str = "Button"
    bbox: Rect = Rect(0, 0, 0, 0)
    automation_id: str = ""
    is_offscreen: bool = False
    is_enabled: bool = True

    @property
    def visible(self) -> bool:
        return (not self.is_offscreen) and self.is_enabled and bool(normalize_for_match(self.name))


@dataclass
class OcrWordBox:
    text: str
    bbox: Rect
    confidence: float = 0.0


@dataclass
class OcrLineBox:
    text: str
    bbox: Rect
    words: list[OcrWordBox] = field(default_factory=list)


@dataclass
class OcrResult:
    text: str = ""
    lines: list[OcrLineBox] = field(default_factory=list)
    engine_lang: str = ""
    elapsed_ms: float = 0.0

    @property
    def words(self) -> list[OcrWordBox]:
        return [w for line in self.lines for w in line.words]

    @property
    def compact_text(self) -> str:
        return re.sub(r"\s+", "", self.text)

    @classmethod
    def from_raw(cls, raw: dict) -> "OcrResult":
        """解析 WinRT worker 单行 JSON 响应（bbox 为 [x, y, w, h]）。"""
        lines = []
        for item in (raw.get("lines") or []):
            if not isinstance(item, dict):
                continue
            words = [
                OcrWordBox(
                    text=str(w.get("text") or ""),
                    bbox=_rect_from_any(w.get("bbox") or [0, 0, 0, 0]),
                    confidence=float(w.get("confidence") or 0.0),
                )
                for w in (item.get("words") or []) if isinstance(w, dict)
            ]
            if words:
                u = words[0].bbox
                for w in words[1:]:
                    u = u.union(w.bbox)
            else:
                u = _rect_from_any(item.get("bbox") or [0, 0, 0, 0])
            text = item.get("text")
            lines.append(OcrLineBox(
                text=str(text if text is not None else " ".join(w.text for w in words)),
                bbox=u, words=words,
            ))
        return cls(text=str(raw.get("text") or ""), lines=lines,
                   engine_lang=str(raw.get("engine_lang") or ""))


def _rect_from_any(b) -> Rect:
    """从 Rect / [x,y,w,h] 序列 / 带 x,y,w,h 属性对象构造 Rect（宽高原语）。"""
    if isinstance(b, Rect):
        return b
    if isinstance(b, (list, tuple)) and len(b) >= 4:
        return Rect(int(round(float(b[0]))), int(round(float(b[1]))),
                    max(0, int(round(float(b[2])))), max(0, int(round(float(b[3])))))
    return Rect(int(round(float(getattr(b, "x", 0) or 0))),
                int(round(float(getattr(b, "y", 0) or 0))),
                max(0, int(round(float(getattr(b, "w", 0) or 0)))),
                max(0, int(round(float(getattr(b, "h", 0) or 0)))))


def _get(obj, key: str, default=None):
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def adapt_native_ocr(raw) -> OcrResult:
    """把原生 WinRT 结果、dict 或鸭子类型对象统一适配为自包含 OcrResult。

    其中 bbox 一律为 ``[x, y, w, h]`` 宽高原语（与 WinRT 原生 BoundingRect 一致）。
    """
    if isinstance(raw, OcrResult):
        return raw
    if raw is None:
        return OcrResult()
    lines = []
    for line in (_get(raw, "lines", None) or []):
        words = []
        for w in (_get(line, "words", None) or []):
            b = _rect_from_any(_get(w, "bbox", [0, 0, 0, 0]))
            words.append(OcrWordBox(text=str(_get(w, "text", "") or ""), bbox=b,
                                    confidence=float(_get(w, "confidence", 0.0) or 0.0)))
        if words:
            u = words[0].bbox
            for w in words[1:]:
                u = u.union(w.bbox)
        else:
            u = _rect_from_any(_get(line, "bbox", [0, 0, 0, 0]))
        text = _get(line, "text", None)
        lines.append(OcrLineBox(text=str(text if text is not None else " ".join(w.text for w in words)),
                                bbox=u, words=words))
    return OcrResult(text=str(_get(raw, "text", "") or ""), lines=lines,
                     engine_lang=str(_get(raw, "engine_lang", "") or ""),
                     elapsed_ms=float(_get(raw, "elapsed_ms", 0.0) or 0.0))
