"""统一的 Windows DPI 感知与物理窗口坐标辅助。

背景：未开启 Per-Monitor DPI Aware 时，GetWindowRect 返回 DPI 虚拟化后的逻辑坐标，
而 ImageGrab / 屏幕 GDI 抓屏返回物理像素坐标（如 200% 缩放下相差 2 倍），导致点偏。
本模块在任何 GUI/截图/坐标读取前统一开启 Per-Monitor 感知，并提供物理坐标读取接口。
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import sys

__all__ = [
    "PER_MONITOR_AWARE_V2",
    "PROCESS_PER_MONITOR_DPI_AWARE",
    "ensure_dpi_awareness",
    "_ensure_dpi_awareness",
    "get_dpi_awareness_level",
    "physical_window_rect",
]

PER_MONITOR_AWARE_V2 = -4
PROCESS_PER_MONITOR_DPI_AWARE = 2
_E_ACCESSDENIED = 0x80070005

_DPI_READY = False


class _RECT(ctypes.Structure):
    _fields_ = [("left", wt.LONG), ("top", wt.LONG), ("right", wt.LONG), ("bottom", wt.LONG)]


def _is_windows() -> bool:
    return sys.platform == "win32"


def _load_dlls():
    u32 = ctypes.WinDLL("user32", use_last_error=True)
    try:
        shcore = ctypes.WinDLL("shcore", use_last_error=True)
    except Exception:
        shcore = None
    return u32, shcore


def get_dpi_awareness_level() -> int | None:
    """返回当前线程 DPI awareness 等级（0=unaware, 1=system, 2=per-monitor），读取失败返回 None。"""
    if not _is_windows():
        return None
    try:
        u32 = ctypes.WinDLL("user32", use_last_error=True)
        u32.GetThreadDpiAwarenessContext.argtypes = []
        u32.GetThreadDpiAwarenessContext.restype = ctypes.c_void_p
        u32.GetAwarenessFromDpiAwarenessContext.argtypes = [ctypes.c_void_p]
        u32.GetAwarenessFromDpiAwarenessContext.restype = ctypes.c_int
        ctx = u32.GetThreadDpiAwarenessContext()
        if not ctx:
            return None
        return int(u32.GetAwarenessFromDpiAwarenessContext(ctypes.c_void_p(ctx)))
    except Exception:
        return None


def ensure_dpi_awareness() -> bool:
    """确保进程启用 Per-Monitor DPI awareness（幂等，跨平台安全）。

    顺序：SetProcessDpiAwarenessContext(-4) → shcore.SetProcessDpiAwareness(2)
    → user32.SetProcessDPIAware()。若进程已被 manifest/宿主设为 aware（E_ACCESSDENIED），
    核实 awareness level 后视为成功，不抛异常。
    """
    global _DPI_READY
    if not _is_windows():
        return False
    if _DPI_READY:
        return True
    try:
        u32, shcore = _load_dlls()
    except Exception:
        return False

    try:
        fn = u32.SetProcessDpiAwarenessContext
        fn.argtypes = [ctypes.c_void_p]
        fn.restype = wt.BOOL
        if fn(ctypes.c_void_p(PER_MONITOR_AWARE_V2)):
            _DPI_READY = True
            return True
    except Exception:
        pass

    if shcore is not None:
        try:
            fn = shcore.SetProcessDpiAwareness
            fn.argtypes = [ctypes.c_int]
            fn.restype = ctypes.c_long
            hr = int(fn(PROCESS_PER_MONITOR_DPI_AWARE)) & 0xFFFFFFFF
            if hr == 0 or hr == _E_ACCESSDENIED:
                _DPI_READY = True
                return True
        except Exception:
            pass

    try:
        fn = u32.SetProcessDPIAware
        fn.argtypes = []
        fn.restype = wt.BOOL
        if fn():
            _DPI_READY = True
            return True
    except Exception:
        pass

    lvl = get_dpi_awareness_level()
    if lvl is not None and lvl >= 1:
        _DPI_READY = True
        return True
    return False


_ensure_dpi_awareness = ensure_dpi_awareness


def physical_window_rect(hwnd: int, user32=None) -> tuple[int, int, int, int] | None:
    """读取窗口物理像素矩形 (left, top, right, bottom)。

    调用前开启进程 DPI awareness，并临时将当前线程上下文切为 Per-Monitor V2，
    确保与 GDI/ImageGrab 抓屏坐标系一致。
    """
    if not hwnd or not _is_windows():
        return None
    ensure_dpi_awareness()
    u32 = user32
    if u32 is None:
        try:
            u32 = ctypes.WinDLL("user32", use_last_error=True)
        except Exception:
            return None
    old_ctx = None
    has_thread_ctx = False
    try:
        u32.SetThreadDpiAwarenessContext.argtypes = [ctypes.c_void_p]
        u32.SetThreadDpiAwarenessContext.restype = ctypes.c_void_p
        old_ctx = u32.SetThreadDpiAwarenessContext(ctypes.c_void_p(PER_MONITOR_AWARE_V2))
        has_thread_ctx = True
    except Exception:
        has_thread_ctx = False

    try:
        u32.GetWindowRect.argtypes = [wt.HWND, ctypes.POINTER(_RECT)]
        u32.GetWindowRect.restype = wt.BOOL
        rc = _RECT()
        if not u32.GetWindowRect(wt.HWND(int(hwnd)), ctypes.byref(rc)):
            return None
        return (int(rc.left), int(rc.top), int(rc.right), int(rc.bottom))
    except Exception:
        return None
    finally:
        if has_thread_ctx:
            try:
                u32.SetThreadDpiAwarenessContext(ctypes.c_void_p(old_ctx or 0))
            except Exception:
                pass
