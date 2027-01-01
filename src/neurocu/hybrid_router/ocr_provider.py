"""可选 OCR 通道：封装长驻 WinRtOcrClient（内化）+ LRU 缓存 + 可注入 fake 引擎。"""
from __future__ import annotations

import hashlib
import os
import tempfile
import threading
import time
from collections import OrderedDict
from typing import Any, Optional, Protocol

from .types import OcrResult, adapt_native_ocr
from .winrt_backend import WinRtOcrClient


class OcrEngineProtocol(Protocol):
    def ocr_png_bytes(self, png_bytes: bytes, work_dir: Optional[str] = None) -> Any: ...
    def close(self) -> None: ...


class OcrProvider:
    """Tier 2/3 共用的 OCR 引擎封装（仅在 UIA 未命中时被调用）。

    - 默认延迟创建内化 ``WinRtOcrClient`` 长驻实例（首次 recognize 才拉起 worker）；
    - 也可注入 ``engine``（任何实现 ``ocr_png_bytes(png_bytes, work_dir=...)`` 的 fake/真实引擎）；
    - 缓存键为 PNG 内容 sha256 + scale，**只缓存 OCR 原始识别结果，绝不缓存 query 命中答案**；
      query 匹配在每次请求时对返回的 OcrResult 重新执行，杜绝跨 query 串答案；
    - ``stats["calls"]`` 为真实底层引擎调用次数；``stats["invocations"]`` 为 recognize 请求次数。
    """

    def __init__(
        self,
        engine: Optional[OcrEngineProtocol] = None,
        work_dir: Optional[str] = None,
        max_cache: int = 2048,
    ) -> None:
        self._engine = engine
        self._owns_engine = engine is None
        self._closed = False
        self._lock = threading.RLock()
        self.work_dir = os.path.normpath(
            work_dir or os.path.join(tempfile.gettempdir(), "neurocu_hybrid_router", "ocr_tmp")
        )
        self.max_cache = int(max_cache)
        if self.max_cache <= 0:
            raise ValueError("max_cache must be positive")
        self._cache: "OrderedDict[tuple[str, float], OcrResult]" = OrderedDict()
        self.stats = {"invocations": 0, "calls": 0, "cache_hits": 0,
                      "cache_misses": 0, "engine_ms": 0.0}

    def _get_engine(self) -> OcrEngineProtocol:
        if self._closed:
            raise RuntimeError("OcrProvider is closed")
        if self._engine is None:
            self._engine = WinRtOcrClient()
            self._owns_engine = True
        return self._engine

    def recognize(self, png_bytes: bytes, scale: float = 1.0) -> OcrResult:
        if self._closed:
            raise RuntimeError("OcrProvider is closed")
        if not isinstance(png_bytes, (bytes, bytearray)) or not png_bytes:
            return OcrResult()
        data = bytes(png_bytes)
        key = (hashlib.sha256(data).hexdigest(), round(float(scale), 4))
        with self._lock:
            self.stats["invocations"] += 1
            if key in self._cache:
                self.stats["cache_hits"] += 1
                self._cache.move_to_end(key)
                return self._cache[key]
            self.stats["cache_misses"] += 1
            t0 = time.perf_counter()
            raw = self._get_engine().ocr_png_bytes(data, work_dir=self.work_dir)
            self.stats["engine_ms"] += (time.perf_counter() - t0) * 1000.0
            self.stats["calls"] += 1
            result = adapt_native_ocr(raw)
            self._cache[key] = result
            while len(self._cache) > self.max_cache:
                self._cache.popitem(last=False)
            return result

    def clear_cache(self) -> None:
        with self._lock:
            self._cache.clear()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            engine = self._engine
            self._engine = None
            self._cache.clear()
            if self._owns_engine and engine is not None and hasattr(engine, "close"):
                engine.close()

    def __enter__(self) -> "OcrProvider":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
