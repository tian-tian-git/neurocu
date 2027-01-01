# -*- coding: utf-8 -*-
"""OCR 文字匹配 Grounding 与坐标映射修正层（主树自包含实现，import 主树 neurocu.ocr 类型）。

合并：
- 角点 floor/ceil 外包映射与 OCR 结果坐标映射（避免二次缩放与小框塌缩）；
- 文字匹配解析器：NFKC/全半角/空白归一 + 精确与编辑距离 ≤1 匹配 + 跨词字符索引回溯 bbox。
"""
from __future__ import annotations

import math
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence, Tuple

from neurocu.contracts import BBox
from neurocu.ocr.types_def import OcrResult, to_bbox

def is_screen_mapped(ocr_result: Any) -> bool:
    """判断 ``OcrResult`` 的 word/line 框是否已经被映射到屏幕物理像素。

    - ``OcrSideband.recognize(..., scale=s, origin_bbox=...)`` 会把结果映射并
      设置 ``to_screen_coords=True`` 且 ``scale=s`` 或 ``origin_bbox`` 非空；
    - 裸 ``WinRtOcrClient.ocr_png_bytes`` 的 ``OcrResult.from_raw`` 把
      ``scale=1.0``、``origin_bbox=None``，框仍是图像像素坐标（调用方要自行除以
      高 DPI 放大倍数）；此时返回 False。
    """
    scale = float(getattr(ocr_result, "scale", 1.0) or 1.0)
    origin = getattr(ocr_result, "origin_bbox", None)
    to_screen = bool(getattr(ocr_result, "to_screen_coords", False))
    if not to_screen:
        return False
    return origin is not None or abs(scale - 1.0) > 1e-9


def effective_scale(ocr_result: Any, scale: Optional[float] = None) -> float:
    """求图像像素 -> 屏幕逻辑像素的逆缩放分母。

    显式传入的 ``scale`` 优先（含显式 1.0，默认 None 表示未传）；
    否则沿用 ``ocr_result.scale``（须为正有限数，NaN/Inf 一律 ValueError）。
    """
    if scale is not None:
        s = float(scale)
        if not math.isfinite(s) or s <= 0:
            raise ValueError("scale must be positive and finite")
        return s
    rs = float(getattr(ocr_result, "scale", 1.0) or 1.0)
    if not math.isfinite(rs) or rs <= 0:
        raise ValueError("ocr_result.scale must be positive and finite")
    return rs


def map_bbox_to_screen_coords(
    bbox: Any,
    origin_bbox: Optional[Any] = None,
    scale: float = 1.0,
    screen_offset: Sequence[float] = (0, 0),
) -> BBox:
    """角点映射：先换算左上/右下角点并取整，再由角点差求宽高（无塌缩、无边缘漂移）。

    公式：``screen = origin + screen_offset + img / scale``。
    """
    b = to_bbox(bbox)
    s = float(scale)
    if not math.isfinite(s) or s <= 0:
        raise ValueError("scale must be positive and finite")
    ox = float(origin_bbox.x) if origin_bbox is not None else 0.0
    oy = float(origin_bbox.y) if origin_bbox is not None else 0.0
    dx, dy = float(screen_offset[0]), float(screen_offset[1])
    # 角点取整用 floor(x1)/ceil(x2) 保守外包，保证任何非零宽框缩放后仍 >= 1px，
    # 不受 Python round() 的银行家舍入影响。
    ix1 = int(math.floor(ox + dx + b.x / s))
    iy1 = int(math.floor(oy + dy + b.y / s))
    ix2 = int(math.ceil(ox + dx + b.x2 / s))
    iy2 = int(math.ceil(oy + dy + b.y2 / s))
    return BBox(ix1, iy1, max(0, ix2 - ix1), max(0, iy2 - iy1))


def map_ocr_bbox_for_click(
    bbox: Any,
    ocr_result: Any,
    scale: Optional[float] = None,
    screen_offset: Sequence[float] = (0, 0),
) -> BBox:
    """按 ``ocr_result`` 元信息和显式参数把单个 OCR 框换算到最终点击坐标系。

    已映射结果（sideband 输出）只叠加 ``screen_offset``，绝不二次除以 scale；
    未映射结果按 ``origin_bbox + screen_offset`` 与 ``effective_scale`` 换算。
    """
    if is_screen_mapped(ocr_result):
        if scale is not None:
            effective_scale(ocr_result, scale)  # 仅校验显式 scale 合法，已映射框不再二次缩放
        return map_bbox_to_screen_coords(
            bbox,
            origin_bbox=None,
            scale=1.0,
            screen_offset=screen_offset,
        )
    return map_bbox_to_screen_coords(
        bbox,
        origin_bbox=getattr(ocr_result, "origin_bbox", None),
        scale=effective_scale(ocr_result, scale),
        screen_offset=screen_offset,
    )


def map_ocr_result_to_screen(
    ocr_result: OcrResult,
    scale: Optional[float] = None,
    screen_offset: Sequence[float] = (0, 0),
) -> OcrResult:
    """返回一份所有 word/line 框都已映射到屏幕坐标的新 ``OcrResult``，不改原对象。"""
    out = OcrResult.from_dict(ocr_result.to_dict())
    for line in out.lines:
        for word in line.words:
            word.bbox = map_ocr_bbox_for_click(word.bbox, ocr_result, scale, screen_offset)
        line.bbox = map_ocr_bbox_for_click(line.bbox, ocr_result, scale, screen_offset)
    out.to_screen_coords = True
    out.scale = effective_scale(ocr_result, scale) if not is_screen_mapped(ocr_result) else 1.0
    out.origin_bbox = None
    return out


def point_from_bbox(bbox: BBox, anchor: str = "center") -> Tuple[int, int]:
    """按 anchor 从 bbox 取落在框内的点击点（center / left / right）。"""
    a = str(anchor or "center").lower()
    if a == "center":
        return int(round(bbox.cx)), int(round(bbox.cy))
    if a == "left":
        inset = max(1.0, min(bbox.w * 0.15, 8.0))
        return int(round(bbox.x + min(inset, max(0.0, bbox.w - 1.0)))), int(round(bbox.cy))
    if a == "right":
        inset = max(1.0, min(bbox.w * 0.15, 8.0))
        return int(round(bbox.x2 - min(inset, max(0.0, bbox.w - 1.0)))), int(round(bbox.cy))
    raise ValueError(f"unsupported anchor: {anchor!r}")


_PUNCT_MAP = {
    "：": ":", "，": ",", "、": ",", "。": ".", "！": "!", "？": "?",
    "（": "(", "）": ")", "【": "[", "】": "]", "《": "<", "》": ">",
    "“": '"', "”": '"', "‘": "'", "’": "'",
    "–": "-", "—": "-", "－": "-", "・": ".", "·": ".",
    "；": ";", "　": " ",
}


def normalize_for_match(s: str) -> str:
    """归一化文本：去所有空白、全角转半角、英文统一小写、常见标点统一。

    逐字符 NFKC，保证「保存：Save」与「保存:save」等价，且空白插入不影响匹配
    （例如 WinRT 中文引擎把 ``11`` 识别成 ``1 1``）。
    """
    return _normalize_with_map(s or "")[0]


def _normalize_with_map(s: str) -> tuple[str, list[int]]:
    """返回 (归一化串, 每个归一化字符对应的原文字符下标)。"""
    chars: list[str] = []
    src_idx: list[int] = []
    for i, ch in enumerate(s or ""):
        nfc = unicodedata.normalize("NFKC", ch)
        for sub in nfc:
            c = _PUNCT_MAP.get(sub, sub)
            c = c.lower()
            if c.isspace():
                continue
            for single in c:
                if single.isspace():
                    continue
                chars.append(single)
                src_idx.append(i)
    return "".join(chars), src_idx


@dataclass
class MatchCandidate:
    """一个文字命中候选及其由字符级回溯得到的 word bbox 并集。"""

    query: str
    matched_text: str
    normalized_text: str
    bbox: BBox
    start_char: int
    end_char: int
    exact: bool
    word_boundary_aligned: bool
    confidence: float
    edit_distance: int
    token_indices: list[int] = field(default_factory=list)
    area_penalty: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "matched_text": self.matched_text,
            "normalized_text": self.normalized_text,
            "bbox": [self.bbox.x, self.bbox.y, self.bbox.w, self.bbox.h],
            "start_char": self.start_char,
            "end_char": self.end_char,
            "exact": self.exact,
            "word_boundary_aligned": self.word_boundary_aligned,
            "confidence": round(self.confidence, 4),
            "edit_distance": self.edit_distance,
            "token_indices": list(self.token_indices),
        }


@dataclass
class _Token:
    text: str
    bbox: Optional[BBox]


def _build_token_stream(ocr_result: Any) -> list[_Token]:
    """把 OcrResult 展开为按阅读顺序排列的 token 流（优先 word，退化到 line/text）。"""
    tokens: list[_Token] = []
    lines = getattr(ocr_result, "lines", None) or []
    if lines:
        ordered = sorted(
            lines,
            key=lambda ln: (
                int(round(getattr(getattr(ln, "bbox", None), "y", 0) / 12.0)),
                getattr(getattr(ln, "bbox", None), "x", 0),
            ),
        )
        for line in ordered:
            words = getattr(line, "words", None) or []
            if words:
                for word in sorted(words, key=lambda w: getattr(getattr(w, "bbox", None), "x", 0)):
                    tokens.append(_Token(text=str(getattr(word, "text", "") or ""),
                                         bbox=getattr(word, "bbox", None)))
            else:
                tokens.append(_Token(text=str(getattr(line, "text", "") or ""),
                                     bbox=getattr(line, "bbox", None)))
    else:
        text = str(getattr(ocr_result, "text", "") or "")
        if text:
            tokens.append(_Token(text=text, bbox=None))
    return [t for t in tokens if t.text]


def _levenshtein_le1(a: str, b: str) -> Optional[int]:
    """仅计算编辑距离是否 <= 1；返回距离或 None。"""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return None
    if la == lb:
        diff = 0
        for x, y in zip(a, b):
            if x != y:
                diff += 1
                if diff > 1:
                    return None
        return 1
    # 长度差 1：允许一次插入/删除
    short, long_ = (a, b) if la < lb else (b, a)
    i = j = 0
    skipped = False
    while i < len(short) and j < len(long_):
        if short[i] == long_[j]:
            i += 1
            j += 1
        elif not skipped:
            skipped = True
            j += 1
        else:
            return None
    return 1


def _union_bbox(tokens: list[_Token], indices: list[int]) -> Optional[BBox]:
    boxes = [tokens[k].bbox for k in indices if tokens[k].bbox is not None]
    if not boxes:
        return None
    out = boxes[0]
    for b in boxes[1:]:
        out = out.union(b)
    return out


def match_text_in_ocr(query: str, ocr_result: Any, mode: str = "auto") -> list[MatchCandidate]:
    """在 OCR 结果中定位 query，返回按优先级排序的候选列表。

    mode:
      - ``auto``：精确 compact 匹配 + 编辑距离 ≤1 的模糊包含匹配；
      - ``exact``：只返回精确 compact 匹配；
      - ``fuzzy``：只返回编辑距离 ≤1 的模糊匹配（不含精确匹配）。
    """
    m = str(mode or "auto").lower()
    if m not in ("auto", "exact", "fuzzy"):
        raise ValueError(f"unsupported mode: {mode!r}")
    q = normalize_for_match(query)
    if not q:
        return []
    tokens = _build_token_stream(ocr_result)
    if not tokens:
        return []

    # 逐 token 归一化并构建「归一化字符 -> token 序号」映射
    stream_chars: list[str] = []
    char_to_token: list[int] = []
    token_starts: set[int] = set()
    token_ends: set[int] = set()
    for tidx, token in enumerate(tokens):
        norm, _ = _normalize_with_map(token.text)
        if not norm:
            continue
        token_starts.add(len(stream_chars))
        for ch in norm:
            stream_chars.append(ch)
            char_to_token.append(tidx)
        token_ends.add(len(stream_chars))
    stream = "".join(stream_chars)
    if not stream:
        return []

    avg_char_area = (
        sum(float(t.bbox.area) for t in tokens if t.bbox is not None) / max(1, len(stream))
    )

    def _make_candidate(start: int, end: int, exact: bool, dist: int) -> Optional[MatchCandidate]:
        tids = sorted(set(char_to_token[start:end]))
        bbox = _union_bbox(tokens, tids)
        if bbox is None:
            return None
        left_ok = start in token_starts
        right_ok = end in token_ends
        aligned = left_ok and right_ok
        unaligned = (0 if left_ok else 1) + (0 if right_ok else 1)
        if exact:
            conf = 1.0 - 0.05 * unaligned
        else:
            denom = max(1, len(q), end - start)
            conf = 0.55 + 0.25 * (1.0 - dist / denom) - 0.05 * unaligned
            conf = max(0.0, min(0.85, conf))
        expected = max(1.0, avg_char_area * (end - start))
        area_penalty = abs(float(bbox.area) - expected) / expected
        return MatchCandidate(
            query=str(query),
            matched_text=" ".join(tokens[k].text for k in tids),
            normalized_text=stream[start:end],
            bbox=bbox,
            start_char=start,
            end_char=end,
            exact=exact,
            word_boundary_aligned=aligned,
            confidence=conf,
            edit_distance=dist,
            token_indices=tids,
            area_penalty=area_penalty,
        )

    candidates: list[MatchCandidate] = []
    exact_spans: set[tuple[int, int]] = set()

    if m in ("auto", "exact"):
        pos = 0
        while True:
            idx = stream.find(q, pos)
            if idx < 0:
                break
            end = idx + len(q)
            cand = _make_candidate(idx, end, True, 0)
            if cand is not None:
                candidates.append(cand)
                exact_spans.add((idx, end))
            pos = idx + 1  # 允许重叠命中，保证「保存 / 保存并关闭」都被枚举

    if m in ("auto", "fuzzy") and len(q) >= 2:
        seen: set[tuple[int, int]] = set()
        for win in (len(q) - 1, len(q), len(q) + 1):
            if win < 1:
                continue
            for start in range(0, max(0, len(stream) - win + 1)):
                end = start + win
                if (start, end) in exact_spans or (start, end) in seen:
                    continue
                dist = _levenshtein_le1(q, stream[start:end])
                if dist is None or dist < 1:
                    continue
                seen.add((start, end))
                cand = _make_candidate(start, end, False, dist)
                if cand is not None:
                    candidates.append(cand)

    candidates.sort(key=lambda c: (
        0 if c.exact else 1,
        0 if c.word_boundary_aligned else 1,
        -c.confidence,
        c.area_penalty,
        c.start_char,
        c.end_char,
    ))
    return candidates


def resolve_click_point(
    query: str,
    ocr_result: Any,
    screen_offset: Sequence[float] = (0, 0),
    scale: Optional[float] = None,
    anchor: str = "center",
) -> dict[str, Any]:
    """把目标文字查询解析成屏幕真实像素点击点。

    返回 ``{"found", "x", "y", "bbox_screen", "confidence", "matched_text", "reason"}``。
    """
    def _miss(reason: str, ocr_text: str = "") -> dict[str, Any]:
        return {
            "found": False, "x": -1, "y": -1, "bbox_screen": None,
            "confidence": 0.0, "matched_text": "", "reason": reason,
            "candidate_count": 0, "ocr_text": ocr_text,
        }

    q = normalize_for_match(query)
    if not q:
        return _miss("empty_query")
    cands = match_text_in_ocr(query, ocr_result, mode="auto")
    if not cands:
        return _miss("no_match", str(getattr(ocr_result, "compact_text", "")))
    top = cands[0]
    bbox_screen = map_ocr_bbox_for_click(
        top.bbox, ocr_result, scale=scale, screen_offset=screen_offset
    )
    x, y = point_from_bbox(bbox_screen, anchor)
    return {
        "found": True,
        "x": int(x),
        "y": int(y),
        "bbox_screen": [int(bbox_screen.x), int(bbox_screen.y), int(bbox_screen.w), int(bbox_screen.h)],
        "confidence": round(float(top.confidence), 4),
        "matched_text": top.matched_text,
        "reason": "exact" if top.exact else "fuzzy",
        "candidate_count": len(cands),
        "ocr_text": str(getattr(ocr_result, "compact_text", "")),
    }


__all__ = [
    "is_screen_mapped", "effective_scale", "map_bbox_to_screen_coords",
    "map_ocr_bbox_for_click", "map_ocr_result_to_screen", "point_from_bbox",
    "MatchCandidate", "normalize_for_match", "match_text_in_ocr", "resolve_click_point",
]
