"""OcrSideband：LRU 内容哈希缓存 + 统计 + ROI 坐标映射 + UIA 匹配提示。

- 缓存键：``sha256(png_bytes).hexdigest() + "|scale={scale:.4f}"``；
  命中时 ``OrderedDict.move_to_end``，超过 max_cache 淘汰最久未用项；
  ``engine_calls`` 只在真正调用底层 engine 时 +1，命中仅加 ``cache_hits``。
- 坐标映射：缓存保存图内坐标基线，每次请求按当前 ``origin_bbox`` 与 ``scale``
  复制并换算所有 word/line bbox 回屏幕物理像素（默认 ``to_screen_coords=True``）：
  ``screen_x = origin_x + img_x / scale``。
- 临时 PNG 文件只落在指定 ``work_dir``（默认交付目录下的 ocr_tmp），绝不碰系统 Temp。
"""
from __future__ import annotations

import hashlib
import io
import os
import tempfile
from pathlib import Path
import threading
from collections import OrderedDict
from typing import Any, Optional, Protocol

from neurocu.contracts import BBox, UIElement

from .client import WinRtOcrClient
from .types_def import OcrResult, map_bbox_to_screen


class OcrEngineProtocol(Protocol):
    def ocr_png_bytes(self, png_bytes: bytes, work_dir: Optional[str] = None) -> Any: ...
    def close(self) -> None: ...


class OcrSideband:
    """带 LRU 缓存与坐标映射的 OCR 旁路。"""

    def __init__(
        self,
        engine: Optional[OcrEngineProtocol] = None,
        max_cache: int = 64,
        work_dir: Optional[str] = None,
        client_kwargs: Optional[dict] = None,
    ) -> None:
        self._engine = engine
        self._owns_engine = engine is None
        self._client_kwargs = dict(client_kwargs or {})
        self.max_cache = int(max_cache)
        if self.max_cache <= 0:
            raise ValueError("max_cache must be positive")
        self.work_dir = work_dir or str(Path(tempfile.gettempdir()) / "neurocu" / "ocr_tmp")
        self._cache: "OrderedDict[str, OcrResult]" = OrderedDict()
        self.stats = {"cache_hits": 0, "cache_misses": 0, "engine_calls": 0}
        self._lock = threading.RLock()

    def _get_engine(self) -> OcrEngineProtocol:
        if self._engine is None:
            self._engine = WinRtOcrClient(**self._client_kwargs)
            self._owns_engine = True
        return self._engine

    @staticmethod
    def _as_ocr_result(raw: Any) -> OcrResult:
        if isinstance(raw, OcrResult):
            return OcrResult.from_dict(raw.to_dict())
        if isinstance(raw, dict):
            return OcrResult.from_dict(raw)
        raise ValueError("engine returned unsupported OCR result type")

    @staticmethod
    def _cache_key(png_bytes: bytes, scale: float) -> str:
        return hashlib.sha256(png_bytes).hexdigest() + f"|scale={float(scale):.4f}"

    @staticmethod
    def _map_result(
        base: OcrResult,
        origin_bbox: Optional[BBox],
        scale: float,
        to_screen_coords: bool,
        frame_seq: int,
        image_id: str,
    ) -> OcrResult:
        out = OcrResult.from_dict(base.to_dict())
        out.origin_bbox = origin_bbox
        out.scale = float(scale)
        out.to_screen_coords = bool(to_screen_coords)
        out.frame_seq = int(frame_seq)
        out.image_id = image_id
        for line in out.lines:
            for word in line.words:
                word.bbox = map_bbox_to_screen(word.bbox, origin_bbox, scale, to_screen_coords)
            line.bbox = map_bbox_to_screen(line.bbox, origin_bbox, scale, to_screen_coords)
        return out

    def recognize(
        self,
        png_bytes: bytes,
        origin_bbox: Optional[BBox] = None,
        scale: float = 1.0,
        frame_seq: int = 0,
        image_id: str = "",
        to_screen_coords: bool = True,
    ) -> OcrResult:
        """识别 PNG bytes；命中 LRU 缓存不重算，返回物理像素框（默认）。"""
        s = float(scale)
        if s <= 0:
            raise ValueError("scale must be positive")
        if not isinstance(png_bytes, (bytes, bytearray)) or not png_bytes:
            return OcrResult(frame_seq=frame_seq, image_id=image_id, scale=s,
                             origin_bbox=origin_bbox, to_screen_coords=to_screen_coords)
        data = bytes(png_bytes)
        digest = hashlib.sha256(data).hexdigest()
        key = self._cache_key(data, s)
        resolved_id = image_id or digest[:16]

        with self._lock:
            if key in self._cache:
                self.stats["cache_hits"] += 1
                base = self._cache[key]
                self._cache.move_to_end(key)
            else:
                self.stats["cache_misses"] += 1
                engine = self._get_engine()
                raw = engine.ocr_png_bytes(data, work_dir=self.work_dir)
                base = self._as_ocr_result(raw)
                base.scale = s
                base.origin_bbox = None
                base.to_screen_coords = False
                base.frame_seq = frame_seq
                base.image_id = resolved_id
                self.stats["engine_calls"] += 1
                self._cache[key] = base
                while len(self._cache) > self.max_cache:
                    self._cache.popitem(last=False)
            return self._map_result(base, origin_bbox, s, to_screen_coords, frame_seq, resolved_id)

    def recognize_rgb_array(self, arr: Any, origin_bbox: Optional[BBox] = None,
                            scale: float = 1.0, **kwargs) -> OcrResult:
        """PIL RGB ndarray -> 内存 PNG bytes（不落盘）-> recognize。"""
        try:
            from PIL import Image
        except ImportError as exc:
            raise RuntimeError("PIL is required for recognize_rgb_array") from exc
        img = arr if isinstance(arr, Image.Image) else Image.fromarray(arr)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return self.recognize(buf.getvalue(), origin_bbox=origin_bbox, scale=scale, **kwargs)

    @staticmethod
    def match_uia_elements(
        result: OcrResult,
        ui_elements: list[UIElement],
        min_iou: float = 0.05,
    ) -> list[dict]:
        """把 OCR 词框与当前 UIA 控件 bbox 做 IoU 匹配，给出 TargetRef 提示。"""
        matches: list[dict] = []
        for word in result.words:
            best_el = None
            best_iou = 0.0
            for el in ui_elements:
                iou = float(word.bbox.iou(el.bbox))
                if iou > best_iou:
                    best_iou = iou
                    best_el = el
            if best_el is not None and best_iou >= min_iou:
                matches.append({
                    "text": word.text,
                    "word_bbox": word.bbox.to_list(),
                    "index": best_el.index,
                    "automation_id": best_el.automation_id,
                    "name": best_el.name,
                    "iou": round(best_iou, 3),
                })
        matches.sort(key=lambda m: m["iou"], reverse=True)
        return matches

    def close(self) -> None:
        with self._lock:
            engine = self._engine
            self._engine = None
            if self._owns_engine and engine is not None and hasattr(engine, "close"):
                engine.close()
