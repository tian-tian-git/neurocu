"""纯 ctypes Win32 GDI 极速抓屏（零 mss/pyautogui 依赖，cv2 非必需）。"""
from __future__ import annotations

import ctypes
import io
import math
import sys
from ctypes import wintypes

import numpy as np
from PIL import Image

try:  # 可选加速：无 cv2 时自动使用纯 numpy 通道重排
    import cv2 as _cv2
except Exception:
    _cv2 = None

from neurocu.contracts import BBox
from neurocu.dpi import ensure_dpi_awareness, physical_window_rect

SRCCOPY = 0x00CC0020
CAPTUREBLT = 0x40000000
SRCCOPY_CAPTUREBLT = SRCCOPY | CAPTUREBLT
PW_RENDERFULLCONTENT = 0x00000002
BI_RGB = 0
DIB_RGB_COLORS = 0


class RECT(ctypes.Structure):
    _fields_ = [
        ("left", wintypes.LONG),
        ("top", wintypes.LONG),
        ("right", wintypes.LONG),
        ("bottom", wintypes.LONG),
    ]


class POINT(ctypes.Structure):
    _fields_ = [("x", wintypes.LONG), ("y", wintypes.LONG)]


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", wintypes.LONG),
        ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", wintypes.LONG),
        ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


class BITMAPINFO(ctypes.Structure):
    _fields_ = [("bmiHeader", BITMAPINFOHEADER), ("bmiColors", wintypes.DWORD * 3)]


class MONITORINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("rcMonitor", RECT),
        ("rcWork", RECT),
        ("dwFlags", wintypes.DWORD),
    ]


def _load_user32():
    if sys.platform != "win32":
        return None, None
    u32 = ctypes.WinDLL("user32", use_last_error=True)
    g32 = ctypes.WinDLL("gdi32", use_last_error=True)

    u32.GetDC.argtypes = [wintypes.HWND]
    u32.GetDC.restype = wintypes.HDC
    u32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
    u32.ReleaseDC.restype = ctypes.c_int
    u32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(RECT)]
    u32.GetWindowRect.restype = wintypes.BOOL
    u32.GetSystemMetrics.argtypes = [ctypes.c_int]
    u32.GetSystemMetrics.restype = ctypes.c_int
    u32.GetCursorPos.argtypes = [ctypes.POINTER(POINT)]
    u32.GetCursorPos.restype = wintypes.BOOL
    u32.GetForegroundWindow.argtypes = []
    u32.GetForegroundWindow.restype = wintypes.HWND
    u32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    u32.GetWindowTextW.restype = ctypes.c_int
    u32.PrintWindow.argtypes = [wintypes.HWND, wintypes.HDC, wintypes.UINT]
    u32.PrintWindow.restype = wintypes.BOOL
    u32.IsWindow.argtypes = [wintypes.HWND]
    u32.IsWindow.restype = wintypes.BOOL
    u32.IsIconic.argtypes = [wintypes.HWND]
    u32.IsIconic.restype = wintypes.BOOL
    u32.GetMonitorInfoW.argtypes = [wintypes.HMONITOR, ctypes.POINTER(MONITORINFO)]
    u32.GetMonitorInfoW.restype = wintypes.BOOL

    monitor_cb_type = ctypes.WINFUNCTYPE(
        ctypes.c_int, wintypes.HMONITOR, wintypes.HDC, ctypes.POINTER(RECT), wintypes.LPARAM
    )
    u32.EnumDisplayMonitors.argtypes = [
        wintypes.HDC, ctypes.c_void_p, monitor_cb_type, wintypes.LPARAM
    ]
    u32.EnumDisplayMonitors.restype = wintypes.BOOL

    g32.CreateCompatibleDC.argtypes = [wintypes.HDC]
    g32.CreateCompatibleDC.restype = wintypes.HDC
    g32.CreateCompatibleBitmap.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int]
    g32.CreateCompatibleBitmap.restype = wintypes.HBITMAP
    g32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
    g32.SelectObject.restype = wintypes.HGDIOBJ
    g32.BitBlt.argtypes = [
        wintypes.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        wintypes.HDC, ctypes.c_int, ctypes.c_int, wintypes.DWORD,
    ]
    g32.BitBlt.restype = wintypes.BOOL
    g32.GetDIBits.argtypes = [
        wintypes.HDC, wintypes.HBITMAP, wintypes.UINT, wintypes.UINT,
        ctypes.c_void_p, ctypes.c_void_p, wintypes.UINT,
    ]
    g32.GetDIBits.restype = wintypes.UINT
    g32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
    g32.DeleteObject.restype = wintypes.BOOL
    g32.DeleteDC.argtypes = [wintypes.HDC]
    g32.DeleteDC.restype = wintypes.BOOL

    return (u32, g32), monitor_cb_type


(u32, g32), _MONITOR_CB = _load_user32()


def set_dpi_awareness() -> None:
    """开启 Per-Monitor DPI awareness（统一委托 neurocu.dpi.ensure_dpi_awareness）。"""
    ensure_dpi_awareness()


def get_cursor_pos() -> tuple[int, int]:
    if sys.platform != "win32" or u32 is None:
        return (0, 0)
    pt = POINT()
    if u32.GetCursorPos(ctypes.byref(pt)):
        return (int(pt.x), int(pt.y))
    return (0, 0)


def get_foreground_info() -> tuple[int, str]:
    if sys.platform != "win32" or u32 is None:
        return (0, "")
    hwnd = int(u32.GetForegroundWindow() or 0)
    title = ""
    if hwnd:
        buf = ctypes.create_unicode_buffer(512)
        n = u32.GetWindowTextW(hwnd, buf, 512)
        if n > 0:
            title = buf.value
    return (hwnd, title)


def get_window_title(hwnd: int) -> str:
    if sys.platform != "win32" or u32 is None or not hwnd:
        return ""
    buf = ctypes.create_unicode_buffer(512)
    n = u32.GetWindowTextW(int(hwnd), buf, 512)
    return buf.value if n > 0 else ""


def _list_monitors() -> list[BBox]:
    if sys.platform != "win32" or u32 is None:
        return []
    found: list[tuple[BBox, bool]] = []

    def _cb(hmon, hdc, lprc, lparam):
        mi = MONITORINFO()
        mi.cbSize = ctypes.sizeof(MONITORINFO)
        if u32.GetMonitorInfoW(hmon, ctypes.byref(mi)):
            r = mi.rcMonitor
            b = BBox(int(r.left), int(r.top), int(r.right - r.left), int(r.bottom - r.top))
            found.append((b, bool(mi.dwFlags & 1)))
        return 1

    cb = _MONITOR_CB(_cb)
    if u32.EnumDisplayMonitors(None, None, cb, 0) and found:
        found.sort(key=lambda item: (not item[1], item[0].x, item[0].y))
        return [b for b, _ in found]
    w = int(u32.GetSystemMetrics(0))
    h = int(u32.GetSystemMetrics(1))
    return [BBox(0, 0, w, h)] if w > 0 and h > 0 else []


def _grab_bits(mem_dc, bmp, w: int, h: int) -> np.ndarray | None:
    bmi = BITMAPINFO()
    bmi.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
    bmi.bmiHeader.biWidth = w
    bmi.bmiHeader.biHeight = -h
    bmi.bmiHeader.biPlanes = 1
    bmi.bmiHeader.biBitCount = 32
    bmi.bmiHeader.biCompression = BI_RGB
    buf = np.empty((h, w, 4), dtype=np.uint8)
    rows = g32.GetDIBits(mem_dc, bmp, 0, h, buf.ctypes.data, ctypes.byref(bmi), DIB_RGB_COLORS)
    if rows != h:
        return None
    if _cv2 is not None:
        return _cv2.cvtColor(buf, _cv2.COLOR_BGRA2RGB)
    out = np.empty((h, w, 3), dtype=np.uint8)
    out[:, :, 0] = buf[:, :, 2]
    out[:, :, 1] = buf[:, :, 1]
    out[:, :, 2] = buf[:, :, 0]
    return out


def _blit_from_screen(src_x: int, src_y: int, w: int, h: int, dc_x: int = 0, dc_y: int = 0, src_dc=None, flags=SRCCOPY_CAPTUREBLT):
    """内部通用 GDI 抓块：严格 try/finally 释放所有 GDI 句柄。"""
    screen_dc = src_dc if src_dc is not None else u32.GetDC(None)
    mem_dc = None
    bmp = None
    old_obj = None
    try:
        mem_dc = g32.CreateCompatibleDC(screen_dc)
        if not mem_dc:
            return None
        bmp = g32.CreateCompatibleBitmap(screen_dc, w, h)
        if not bmp:
            return None
        old_obj = g32.SelectObject(mem_dc, bmp)
        ok = g32.BitBlt(mem_dc, dc_x, dc_y, w, h, screen_dc, src_x, src_y, flags)
        if not ok:
            return None
        return _grab_bits(mem_dc, bmp, w, h)
    finally:
        if mem_dc:
            if old_obj:
                g32.SelectObject(mem_dc, old_obj)
            if bmp:
                g32.DeleteObject(bmp)
            g32.DeleteDC(mem_dc)
        if src_dc is None and screen_dc:
            u32.ReleaseDC(None, screen_dc)


def crop_rgb(arr: np.ndarray, box: BBox) -> np.ndarray:
    """从 RGB 图中裁剪 BBox 区域（数组内越界部分自动截断；非有限 BBox 返回空裁剪）。"""
    h, w = arr.shape[:2]
    try:
        bx, by, bw, bh = float(box.x), float(box.y), float(box.w), float(box.h)
        x2, y2 = bx + bw, by + bh
    except (TypeError, ValueError, OverflowError, AttributeError):
        return np.ascontiguousarray(arr[0:0, 0:0])
    if not all(math.isfinite(v) for v in (bx, by, bw, bh, x2, y2)):
        return np.ascontiguousarray(arr[0:0, 0:0])
    x0 = max(0, min(int(bx), w))
    y0 = max(0, min(int(by), h))
    x1 = max(x0, min(int(x2), w))
    y1 = max(y0, min(int(y2), h))
    return np.ascontiguousarray(arr[y0:y1, x0:x1])


def to_png_bytes(arr_or_pil, fmt: str = "PNG", quality: int = 85, max_side: int | None = None) -> tuple[bytes, int, int]:
    """编码 ndarray/PIL 为 PNG/JPEG bytes，返回 (bytes, width, height)。

    零宽/零高图像无法构成合法 PNG/JPEG，编码为 1x1 空白占位图并返回其真实尺寸 (1, 1)。
    """
    im = arr_or_pil if isinstance(arr_or_pil, Image.Image) else Image.fromarray(np.asarray(arr_or_pil))
    w, h = im.size
    if w <= 0 or h <= 0:
        im = Image.new("RGB", (1, 1), (0, 0, 0))
        w, h = im.size
    if max_side is not None and max_side > 0 and max(w, h) > max_side:
        ratio = float(max_side) / float(max(w, h))
        nw, nh = max(1, int(round(w * ratio))), max(1, int(round(h * ratio)))
        im = im.resize((nw, nh), Image.Resampling.LANCZOS)
        w, h = im.size
    fmt_u = str(fmt or "PNG").upper()
    if fmt_u == "JPG":
        fmt_u = "JPEG"
    if fmt_u == "JPEG" and im.mode not in ("RGB", "L"):
        im = im.convert("RGB")
    buf = io.BytesIO()
    if fmt_u == "JPEG":
        im.save(buf, format=fmt_u, quality=int(quality))
    else:
        im.save(buf, format=fmt_u)
    return buf.getvalue(), int(w), int(h)


class WinScreenCapture:
    """纯 ctypes GDI 屏幕与窗口抓屏器。"""

    def __init__(self, set_dpi: bool = True) -> None:
        self._set_dpi = bool(set_dpi)
        if set_dpi:
            set_dpi_awareness()

    def capture_screen(self, monitor_index: int = 0) -> tuple[np.ndarray, BBox]:
        if sys.platform != "win32" or u32 is None:
            raise RuntimeError("capture_screen is only supported on Windows")
        if self._set_dpi:
            set_dpi_awareness()
        monitors = _list_monitors()
        if not monitors:
            raise RuntimeError("no display monitor found")
        if monitor_index < 0 or monitor_index >= len(monitors):
            raise ValueError(f"monitor_index {monitor_index} out of range ({len(monitors)})")
        box = monitors[monitor_index]
        arr = None
        for attempt in range(2):
            arr = _blit_from_screen(box.x, box.y, box.w, box.h, 0, 0, None, SRCCOPY_CAPTUREBLT)
            if arr is not None:
                break
        if arr is None:
            arr = _blit_from_screen(box.x, box.y, box.w, box.h, 0, 0, None, SRCCOPY)
        if arr is None:
            raise RuntimeError(f"GDI BitBlt failed for monitor {monitor_index}")
        return arr, BBox(box.x, box.y, box.w, box.h)

    def capture_window(self, hwnd: int, use_print_window: bool = True) -> tuple[np.ndarray, BBox] | None:
        if sys.platform != "win32" or u32 is None:
            return None
        hwnd = int(hwnd)
        if not hwnd or not u32.IsWindow(hwnd):
            return None
        rect_xyxy = physical_window_rect(hwnd, user32=u32) if self._set_dpi else None
        if rect_xyxy is not None:
            x, y = rect_xyxy[0], rect_xyxy[1]
            w, h = rect_xyxy[2] - rect_xyxy[0], rect_xyxy[3] - rect_xyxy[1]
        else:
            rc = RECT()
            if not u32.GetWindowRect(hwnd, ctypes.byref(rc)):
                return None
            x, y = int(rc.left), int(rc.top)
            w, h = int(rc.right - rc.left), int(rc.bottom - rc.top)
        if w <= 0 or h <= 0:
            return None

        arr = None
        if use_print_window:
            screen_dc = u32.GetDC(None)
            mem_dc = None
            bmp = None
            old_obj = None
            try:
                mem_dc = g32.CreateCompatibleDC(screen_dc)
                bmp = g32.CreateCompatibleBitmap(screen_dc, w, h)
                if mem_dc and bmp:
                    old_obj = g32.SelectObject(mem_dc, bmp)
                    ok = u32.PrintWindow(hwnd, mem_dc, PW_RENDERFULLCONTENT)
                    if not ok:
                        ok = u32.PrintWindow(hwnd, mem_dc, 0)
                    if ok:
                        arr = _grab_bits(mem_dc, bmp, w, h)
            finally:
                if mem_dc:
                    if old_obj:
                        g32.SelectObject(mem_dc, old_obj)
                    if bmp:
                        g32.DeleteObject(bmp)
                    g32.DeleteDC(mem_dc)
                if screen_dc:
                    u32.ReleaseDC(None, screen_dc)

        if arr is not None and not arr.any() and not u32.IsIconic(hwnd):
            # PrintWindow 声称成功但返回全黑（部分自绘/GPU 窗口）：回退 BitBlt
            fallback = _blit_from_screen(x, y, w, h, 0, 0, None, SRCCOPY)
            if fallback is not None and fallback.any():
                arr = fallback
        if arr is None:
            arr = _blit_from_screen(x, y, w, h, 0, 0, None, SRCCOPY)
        if arr is None:
            return None
        return arr, BBox(x, y, w, h)

    @staticmethod
    def crop_rgb(arr: np.ndarray, box: BBox) -> np.ndarray:
        return crop_rgb(arr, box)

    @staticmethod
    def to_png_bytes(arr_or_pil, fmt: str = "PNG", quality: int = 85, max_side: int | None = None) -> tuple[bytes, int, int]:
        return to_png_bytes(arr_or_pil, fmt, quality, max_side)
