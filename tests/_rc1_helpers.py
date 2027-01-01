"""测试公共工具：虚拟时钟、内存屏幕包/帧工厂、沙箱目录。全部纯内存，不动真实键鼠。"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
from typing import Any, Callable, Optional


import numpy as np  # noqa: E402

from neurocu.contracts import BBox, ScreenPacket, UIElement  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
_SANDBOX_BASE = os.path.join(tempfile.gettempdir(), "neurocu_pytest", "chunks_sandbox")


class VirtualClock:
    """虚拟毫秒时钟：sleep 直接推进时间，测试毫秒级跑完不等真实时间。"""

    def __init__(self, start_ms: float = 0.0):
        self.t = float(start_ms)

    def now(self) -> float:
        return self.t

    def sleep(self, ms: float) -> None:
        self.t += float(ms)


def make_element(index: int, name: str, bbox: tuple[int, int, int, int],
                 automation_id: str = "", control_type: str = "Button") -> UIElement:
    x, y, w, h = bbox
    return UIElement(index=index, name=name, control_type=control_type,
                     bbox=BBox(x, y, w, h), automation_id=automation_id)


def make_packet(elements: Optional[list[UIElement]] = None,
                frame: Optional[np.ndarray] = None,
                signals: Optional[dict] = None,
                width: int = 400, height: int = 300,
                frame_seq: int = 0, timestamp_ms: float = 0.0,
                foreground_hwnd: int = 1, foreground_title: str = "TestApp",
                png_bytes: Optional[bytes] = None,
                full_res_png_bytes: Optional[bytes] = None) -> ScreenPacket:
    sig = dict(signals or {})
    if frame is not None:
        sig["frame_gray"] = frame
    return ScreenPacket(
        width=width, height=height, frame_seq=frame_seq, timestamp_ms=timestamp_ms,
        ui_elements=list(elements or []), foreground_hwnd=foreground_hwnd,
        foreground_title=foreground_title, signals=sig,
        png_bytes=png_bytes, full_res_png_bytes=full_res_png_bytes,
    )


def blank_frame(width: int = 400, height: int = 300, value: int = 255) -> np.ndarray:
    return np.full((height, width), float(value), dtype=np.float64)


def paint(frame: np.ndarray, box: BBox, value: float) -> np.ndarray:
    out = frame.copy()
    x1, y1 = max(0, box.x), max(0, box.y)
    x2, y2 = min(frame.shape[1], box.x2), min(frame.shape[0], box.y2)
    out[y1:y2, x1:x2] = float(value)
    return out


def scripted_observer(clock: VirtualClock, schedule: list[tuple[float, ScreenPacket]]) -> Callable[[], ScreenPacket]:
    """按虚拟时间返回最近一个生效的屏幕包（schedule 按时间升序）。"""
    def observe() -> ScreenPacket:
        chosen = schedule[0][1]
        for t, pkt in schedule:
            if clock.now() >= t:
                chosen = pkt
            else:
                break
        return chosen
    return observe


def fresh_sandbox() -> str:
    os.makedirs(_SANDBOX_BASE, exist_ok=True)
    return tempfile.mkdtemp(prefix="case_", dir=_SANDBOX_BASE)


def cleanup_sandbox(path: str) -> None:
    if path and os.path.isdir(path) and os.path.abspath(path).startswith(os.path.abspath(_SANDBOX_BASE)):
        shutil.rmtree(path, ignore_errors=True)


def png_bytes_of(frame: np.ndarray) -> bytes:
    import io
    from PIL import Image
    arr = np.clip(frame, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="L").save(buf, format="PNG")
    return buf.getvalue()
