"""NeuroCU 神枢 — 真半透明、鼠标穿透、不抢焦点的「视网膜光环」工作叠层。

仅依赖 Python 标准库（ctypes）、numpy 与 Pillow（不使用 PyQt / tkinter）。

Windows 实现要点：
- 内部两个轻量小分层窗口：状态胶囊窗（440×68）与视网膜聚焦环窗（(2r+48)²）；
- 窗口扩展样式：``WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE | WS_EX_TOPMOST | WS_EX_TOOLWINDOW``，
  窗口样式 ``WS_POPUP`` —— 鼠标点击直接穿透、永不抢键盘/前台焦点、不出现在任务栏；
- 像素通过 ``UpdateLayeredWindow(ULW_ALPHA)`` 呈现 32bpp **预乘 Alpha BGRA (PARGB)** 位图，
  字节序转换由 :func:`to_premultiplied_bgra_bytes` / :func:`rgba_to_premultiplied_bgra_bytes` 完成；
- 第一帧像素先写入分层窗口再 ``SetWindowPos(..., SWP_NOACTIVATE | SWP_SHOWWINDOW)`` 显示，杜绝白闪；
- 严禁调用任何设置前台窗口、键盘焦点或激活窗口的 Win32 API；
- 非 Windows、``dry_run=True`` 或创建窗口失败时自动安全降级为纯内存模式，绝不影响宿主自动化任务。
"""

from __future__ import annotations

import atexit
import ctypes
import math
import sys
import threading
import time
import weakref
from ctypes import wintypes
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from neurocu.hud_logo import draw_logo_rgba

__all__ = [
    "HudOverlayConfig",
    "HudOverlay",
    "render_status_pill_rgba",
    "render_reticle_rgba",
    "to_premultiplied_bgra_bytes",
    "rgba_to_premultiplied_bgra_bytes",
    "verify_no_focus_steal_styles",
    "STATUS_PILL_SIZE",
    "RETICLE_MARGIN",
]

# ---------------------------------------------------------------------------
# Win32 常量
# ---------------------------------------------------------------------------
WS_POPUP = 0x80000000
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020
WS_EX_NOACTIVATE = 0x08000000
WS_EX_TOPMOST = 0x00000008
WS_EX_TOOLWINDOW = 0x00000080

GWL_EXSTYLE = -20
SW_HIDE = 0
SW_SHOWNOACTIVATE = 4

HWND_TOPMOST = -1
SWP_NOACTIVATE = 0x0010
SWP_SHOWWINDOW = 0x0040
SWP_HIDEWINDOW = 0x0080

ULW_ALPHA = 0x00000002
AC_SRC_OVER = 0x00
AC_SRC_ALPHA = 0x01
BI_RGB = 0
DIB_RGB_COLORS = 0
WM_CLOSE = 0x0010
WM_QUIT = 0x0012
PM_REMOVE = 0x0001
ERROR_CLASS_ALREADY_EXISTS = 1410

STATUS_PILL_SIZE = (440, 68)
RETICLE_MARGIN = 24  # 半径 r 的聚焦环窗边长 = 2*r + 2*RETICLE_MARGIN = 2*r + 48

_ALLOWED_POSITIONS = ("top_center", "top_right")
# 非零脉冲周期下限与节拍等待下限：防止极小正数导致 interval 下溢为 0 的 CPU 忙转
_MIN_POSITIVE_PULSE_PERIOD_S = 0.05
_MIN_TICK_INTERVAL_S = 0.02


# ---------------------------------------------------------------------------
# ctypes 结构体（跨平台定义无副作用，仅 Windows 实际使用）
# ---------------------------------------------------------------------------
class _POINT(ctypes.Structure):
    _fields_ = [("x", wintypes.LONG), ("y", wintypes.LONG)]


class _SIZE(ctypes.Structure):
    _fields_ = [("cx", wintypes.LONG), ("cy", wintypes.LONG)]


class _BLENDFUNCTION(ctypes.Structure):
    _fields_ = [
        ("BlendOp", ctypes.c_ubyte),
        ("BlendFlags", ctypes.c_ubyte),
        ("SourceConstantAlpha", ctypes.c_ubyte),
        ("AlphaFormat", ctypes.c_ubyte),
    ]


class _BITMAPINFOHEADER(ctypes.Structure):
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


class _BITMAPINFO(ctypes.Structure):
    _fields_ = [("bmiHeader", _BITMAPINFOHEADER), ("bmiColors", wintypes.DWORD * 3)]


class _MSG(ctypes.Structure):
    _fields_ = [
        ("hwnd", wintypes.HWND),
        ("message", wintypes.UINT),
        ("wParam", wintypes.WPARAM),
        ("lParam", wintypes.LPARAM),
        ("time", wintypes.DWORD),
        ("pt", _POINT),
    ]


class _WNDCLASSW(ctypes.Structure):
    _fields_ = [
        ("style", wintypes.UINT),
        ("lpfnWndProc", ctypes.c_void_p),
        ("cbClsExtra", ctypes.c_int),
        ("cbWndExtra", ctypes.c_int),
        ("hInstance", ctypes.c_void_p),
        ("hIcon", ctypes.c_void_p),
        ("hCursor", ctypes.c_void_p),
        ("hbrBackground", ctypes.c_void_p),
        ("lpszMenuName", wintypes.LPCWSTR),
        ("lpszClassName", wintypes.LPCWSTR),
    ]


_WIN32_BACKEND: Optional["_Win32Backend"] = None
_WNDPROC_KEEPALIVE: list = []


class _Win32Backend:
    """集中管理 user32/gdi32 函数签名，避免 64 位句柄/指针截断。"""

    CLASS_NAME = "NeuroCUHudOverlayLayeredWnd"

    def __init__(self) -> None:
        self.user32 = ctypes.WinDLL("user32", use_last_error=True)
        self.gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
        self.kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        u, g, k = self.user32, self.gdi32, self.kernel32

        u.DefWindowProcW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
        u.DefWindowProcW.restype = ctypes.c_ssize_t
        u.RegisterClassW.argtypes = [ctypes.POINTER(_WNDCLASSW)]
        u.RegisterClassW.restype = wintypes.ATOM
        u.CreateWindowExW.argtypes = [
            wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            wintypes.HWND, wintypes.HMENU, ctypes.c_void_p, ctypes.c_void_p,
        ]
        u.CreateWindowExW.restype = wintypes.HWND
        u.DestroyWindow.argtypes = [wintypes.HWND]
        u.DestroyWindow.restype = wintypes.BOOL
        u.IsWindow.argtypes = [wintypes.HWND]
        u.IsWindow.restype = wintypes.BOOL
        u.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
        u.ShowWindow.restype = wintypes.BOOL
        u.SetWindowPos.argtypes = [
            wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.UINT,
        ]
        u.SetWindowPos.restype = wintypes.BOOL
        u.UpdateLayeredWindow.argtypes = [
            wintypes.HWND, wintypes.HDC, ctypes.POINTER(_POINT), ctypes.POINTER(_SIZE),
            wintypes.HDC, ctypes.POINTER(_POINT), wintypes.DWORD,
            ctypes.POINTER(_BLENDFUNCTION), wintypes.DWORD,
        ]
        u.UpdateLayeredWindow.restype = wintypes.BOOL
        u.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
        u.GetWindowLongW.restype = ctypes.c_long
        u.GetDC.argtypes = [wintypes.HWND]
        u.GetDC.restype = wintypes.HDC
        u.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
        u.ReleaseDC.restype = ctypes.c_int
        u.GetForegroundWindow.argtypes = []
        u.GetForegroundWindow.restype = wintypes.HWND
        u.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
        u.PostMessageW.restype = wintypes.BOOL
        u.PeekMessageW.argtypes = [ctypes.POINTER(_MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT, wintypes.UINT]
        u.PeekMessageW.restype = wintypes.BOOL
        u.TranslateMessage.argtypes = [ctypes.POINTER(_MSG)]
        u.TranslateMessage.restype = wintypes.BOOL
        u.DispatchMessageW.argtypes = [ctypes.POINTER(_MSG)]
        u.DispatchMessageW.restype = ctypes.c_ssize_t
        u.LoadCursorW.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        u.LoadCursorW.restype = ctypes.c_void_p

        g.CreateCompatibleDC.argtypes = [wintypes.HDC]
        g.CreateCompatibleDC.restype = wintypes.HDC
        g.CreateDIBSection.argtypes = [
            wintypes.HDC, ctypes.POINTER(_BITMAPINFO), wintypes.UINT,
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, wintypes.DWORD,
        ]
        g.CreateDIBSection.restype = wintypes.HBITMAP
        g.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
        g.SelectObject.restype = wintypes.HGDIOBJ
        g.DeleteObject.argtypes = [wintypes.HGDIOBJ]
        g.DeleteObject.restype = wintypes.BOOL
        g.DeleteDC.argtypes = [wintypes.HDC]
        g.DeleteDC.restype = wintypes.BOOL

        k.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
        k.GetModuleHandleW.restype = ctypes.c_void_p

        self._wndproc_type = ctypes.WINFUNCTYPE(
            ctypes.c_ssize_t, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM
        )

        def _wnd_proc(hwnd, msg, wparam, lparam):
            return u.DefWindowProcW(hwnd, msg, wparam, lparam)

        self._wnd_proc_cb = self._wndproc_type(_wnd_proc)
        _WNDPROC_KEEPALIVE.append(self._wnd_proc_cb)
        self._class_registered = False

    def ensure_class(self) -> None:
        if self._class_registered:
            return
        hinst = self.kernel32.GetModuleHandleW(None)
        wc = _WNDCLASSW()
        wc.style = 0
        wc.lpfnWndProc = ctypes.cast(self._wnd_proc_cb, ctypes.c_void_p).value
        wc.hInstance = hinst
        wc.hCursor = self.user32.LoadCursorW(None, ctypes.c_void_p(32512))  # IDC_ARROW
        wc.lpszClassName = self.CLASS_NAME
        atom = self.user32.RegisterClassW(ctypes.byref(wc))
        if atom == 0:
            err = ctypes.get_last_error()
            if err != ERROR_CLASS_ALREADY_EXISTS:
                raise OSError(f"RegisterClassW failed, GetLastError={err}")
        self._class_registered = True

    def create_layered_window(self, width: int, height: int) -> int:
        self.ensure_class()
        hinst = self.kernel32.GetModuleHandleW(None)
        exstyle = (
            WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE
            | WS_EX_TOPMOST | WS_EX_TOOLWINDOW
        )
        hwnd = self.user32.CreateWindowExW(
            exstyle, self.CLASS_NAME, "NeuroCU HUD", WS_POPUP,
            0, 0, int(width), int(height),
            None, None, hinst, None,
        )
        if not hwnd:
            err = ctypes.get_last_error()
            raise OSError(f"CreateWindowExW failed, GetLastError={err}")
        return int(hwnd)

    def present_rgba(
        self, hwnd: int, x: int, y: int, rgba: np.ndarray, show: bool = True, move: bool = True
    ) -> None:
        """把直 Alpha RGBA 转预乘 BGRA 后通过 UpdateLayeredWindow 推送。

        ``move=True``（调用方主线程）用 ``SetWindowPos(SWP_NOACTIVATE|...)`` 移动并显示；
        ``move=False``（后台脉冲线程）仅由 ``UpdateLayeredWindow(pptDst)`` 同步位置刷新位图，
        避免跨线程 ``SetWindowPos`` 向未泵消息的主线程发送同步窗口消息而死锁。
        """
        h, w = int(rgba.shape[0]), int(rgba.shape[1])
        bgra = to_premultiplied_bgra_bytes(rgba)

        hdc_screen = self.user32.GetDC(None)
        if not hdc_screen:
            raise OSError("GetDC failed")
        hdc_mem = None
        hbm = None
        old_obj = None
        try:
            hdc_mem = self.gdi32.CreateCompatibleDC(hdc_screen)
            if not hdc_mem:
                raise OSError("CreateCompatibleDC failed")
            bmi = _BITMAPINFO()
            bmi.bmiHeader.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
            bmi.bmiHeader.biWidth = w
            bmi.bmiHeader.biHeight = -h  # 负高度：自上而下位图
            bmi.bmiHeader.biPlanes = 1
            bmi.bmiHeader.biBitCount = 32
            bmi.bmiHeader.biCompression = BI_RGB
            bmi.bmiHeader.biSizeImage = w * h * 4
            bits_ptr = ctypes.c_void_p()
            hbm = self.gdi32.CreateDIBSection(hdc_mem, ctypes.byref(bmi), DIB_RGB_COLORS, ctypes.byref(bits_ptr), None, 0)
            if not hbm or not bits_ptr.value:
                raise OSError("CreateDIBSection failed")
            old_obj = self.gdi32.SelectObject(hdc_mem, hbm)
            ctypes.memmove(bits_ptr.value, bgra, len(bgra))

            blend = _BLENDFUNCTION(AC_SRC_OVER, 0, 255, AC_SRC_ALPHA)
            sz = _SIZE(w, h)
            src_pt = _POINT(0, 0)
            dst_ptr = None if move else ctypes.byref(_POINT(int(x), int(y)))
            ok = self.user32.UpdateLayeredWindow(
                hwnd, hdc_screen, dst_ptr, ctypes.byref(sz), hdc_mem, ctypes.byref(src_pt),
                0, ctypes.byref(blend), ULW_ALPHA,
            )
            if not ok:
                raise OSError(f"UpdateLayeredWindow failed, GetLastError={ctypes.get_last_error()}")

            if move:
                flags = SWP_NOACTIVATE | (SWP_SHOWWINDOW if show else SWP_HIDEWINDOW)
                hwnd_topmost = wintypes.HWND(ctypes.c_void_p(HWND_TOPMOST).value)
                ok_pos = self.user32.SetWindowPos(hwnd, hwnd_topmost, int(x), int(y), w, h, flags)
                if not ok_pos:
                    raise OSError(f"SetWindowPos failed, GetLastError={ctypes.get_last_error()}")
        finally:
            if old_obj and hdc_mem:
                self.gdi32.SelectObject(hdc_mem, old_obj)
            if hbm:
                self.gdi32.DeleteObject(hbm)
            if hdc_mem:
                self.gdi32.DeleteDC(hdc_mem)
            self.user32.ReleaseDC(None, hdc_screen)

    def hide_window(self, hwnd: int) -> None:
        if hwnd and self.user32.IsWindow(hwnd):
            # SW_HIDE（0），绝不激活
            self.user32.ShowWindow(wintypes.HWND(hwnd), SW_HIDE)

    def pump_messages(self) -> None:
        """在当前 UI 线程排空本线程窗口消息，保持响应、杜绝 DWM Ghost 未响应窗口。"""
        msg = _MSG()
        while self.user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, PM_REMOVE):
            if msg.message == WM_QUIT:
                continue
            self.user32.TranslateMessage(ctypes.byref(msg))
            self.user32.DispatchMessageW(ctypes.byref(msg))

    def destroy_window(self, hwnd: int) -> None:
        if not hwnd:
            return
        hw = wintypes.HWND(hwnd)
        if self.user32.IsWindow(hw):
            self.user32.ShowWindow(hw, SW_HIDE)
            self.user32.DestroyWindow(hw)
        if self.user32.IsWindow(hw):
            self.user32.PostMessageW(hw, WM_CLOSE, 0, 0)


def _get_backend() -> "_Win32Backend":
    global _WIN32_BACKEND
    if _WIN32_BACKEND is None:
        _WIN32_BACKEND = _Win32Backend()
    return _WIN32_BACKEND


_ACTIVE_OVERLAYS: "weakref.WeakSet[HudOverlay]" = weakref.WeakSet()


def _cleanup_all_overlays() -> None:
    """atexit 兜底：解释器正常退出时销毁所有仍在运行的叠层窗口，绝不留黑框。"""
    for ov in list(_ACTIVE_OVERLAYS):
        try:
            ov.stop()
        except Exception:
            pass


atexit.register(_cleanup_all_overlays)


# ---------------------------------------------------------------------------
# 校验与像素格式转换
# ---------------------------------------------------------------------------
def _is_real_number(v: Any) -> bool:
    return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_))


def _is_strict_int(v: Any) -> bool:
    return isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_))


def _check_finite_float(v: Any, name: str) -> float:
    if not _is_real_number(v):
        raise ValueError(f"{name} must be a real number (not bool), got {v!r}")
    fv = float(v)
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite, got {v!r}")
    return fv


def _validate_progress(progress: Optional[float]) -> Optional[float]:
    if progress is None:
        return None
    fv = _check_finite_float(progress, "progress")
    if not (0.0 <= fv <= 1.0):
        raise ValueError(f"progress must be in [0, 1], got {progress!r}")
    return fv


def _validate_render_size(size: tuple[int, int]) -> tuple[int, int]:
    if not isinstance(size, (tuple, list)) or len(size) != 2:
        raise ValueError(f"size must be a (width, height) pair, got {size!r}")
    w, h = size
    if not _is_strict_int(w) or not _is_strict_int(h) or w <= 0 or h <= 0:
        raise ValueError(f"size elements must be positive ints, got {size!r}")
    return int(w), int(h)


def to_premultiplied_bgra_bytes(rgba: np.ndarray) -> bytes:
    """把 ``(H, W, 4) uint8`` 直 Alpha RGBA 转为预乘 Alpha 的 BGRA 字节流（供 UpdateLayeredWindow）。

    每个像素输出 ``[B', G', R', A]``，其中 ``B' = round(B * A / 255)``，
    用整数式 ``(c * a + 127) // 255`` 做精确四舍五入。注意计算前先提升到 uint32 防 uint8 溢出。
    """
    arr = np.asarray(rgba)
    if arr.ndim != 3 or arr.shape[2] != 4:
        raise ValueError(f"rgba must have shape (H, W, 4), got {arr.shape}")
    if arr.dtype != np.uint8:
        raise ValueError(f"rgba dtype must be uint8, got {arr.dtype}")
    if not arr.flags.c_contiguous:
        arr = np.ascontiguousarray(arr)

    u32 = arr.astype(np.uint32)
    a = u32[:, :, 3]
    r = (u32[:, :, 0] * a + 127) // 255
    g = (u32[:, :, 1] * a + 127) // 255
    b = (u32[:, :, 2] * a + 127) // 255
    out = np.empty((arr.shape[0], arr.shape[1], 4), dtype=np.uint8)
    out[:, :, 0] = b
    out[:, :, 1] = g
    out[:, :, 2] = r
    out[:, :, 3] = a
    return out.tobytes()


def rgba_to_premultiplied_bgra_bytes(rgba: np.ndarray) -> bytes:
    """``to_premultiplied_bgra_bytes`` 的等价命名别名（模块级公开转换函数）。"""
    return to_premultiplied_bgra_bytes(rgba)


def verify_no_focus_steal_styles(hwnd: int) -> dict:
    """读取窗口 GWL_EXSTYLE 实测验证穿透/分层/不激活/置顶样式。"""
    result = {
        "is_layered": False,
        "click_through": False,
        "no_activate": False,
        "topmost": False,
        "ok": False,
    }
    if sys.platform != "win32" or not _is_strict_int(hwnd) or hwnd <= 0:
        return result
    backend = _get_backend()
    hw = wintypes.HWND(int(hwnd))
    if not backend.user32.IsWindow(hw):
        return result
    ex = int(backend.user32.GetWindowLongW(hw, GWL_EXSTYLE)) & 0xFFFFFFFF
    result["is_layered"] = bool(ex & WS_EX_LAYERED)
    result["click_through"] = bool(ex & WS_EX_TRANSPARENT)
    result["no_activate"] = bool(ex & WS_EX_NOACTIVATE)
    result["topmost"] = bool(ex & WS_EX_TOPMOST)
    result["ok"] = all(
        result[k] for k in ("is_layered", "click_through", "no_activate", "topmost")
    )
    return result


@dataclass(frozen=True)
class HudOverlayConfig:
    opacity: float = 0.78
    ring_radius_px: int = 36
    corner_guides: bool = False
    position: str = "top_center"
    monitor_origin: tuple[int, int] = (0, 0)
    monitor_size: tuple[int, int] = (1920, 1080)
    color_rgb: tuple[int, int, int] = (34, 211, 238)
    pulse_period_s: float = 2.2
    dry_run: bool = False

    def validate(self) -> None:
        op = _check_finite_float(self.opacity, "opacity")
        if not (0.15 <= op <= 0.95):
            raise ValueError(f"opacity must be within [0.15, 0.95], got {self.opacity!r}")

        if not _is_strict_int(self.ring_radius_px) or not (20 <= int(self.ring_radius_px) <= 160):
            raise ValueError(f"ring_radius_px must be an int in 20..160, got {self.ring_radius_px!r}")

        if not isinstance(self.corner_guides, bool):
            raise ValueError(f"corner_guides must be a bool, got {self.corner_guides!r}")

        if not isinstance(self.position, str) or self.position not in _ALLOWED_POSITIONS:
            raise ValueError(f"position must be one of {_ALLOWED_POSITIONS}, got {self.position!r}")

        mo = self.monitor_origin
        if (
            not isinstance(mo, (tuple, list)) or len(mo) != 2
            or not _is_strict_int(mo[0]) or not _is_strict_int(mo[1])
        ):
            raise ValueError(f"monitor_origin must be a pair of ints, got {mo!r}")

        ms = self.monitor_size
        if (
            not isinstance(ms, (tuple, list)) or len(ms) != 2
            or not _is_strict_int(ms[0]) or not _is_strict_int(ms[1])
            or int(ms[0]) <= 0 or int(ms[1]) <= 0
        ):
            raise ValueError(f"monitor_size must be positive int pair, got {ms!r}")

        cr = self.color_rgb
        if (
            not isinstance(cr, (tuple, list)) or len(cr) != 3
            or any(not _is_strict_int(c) or not (0 <= int(c) <= 255) for c in cr)
        ):
            raise ValueError(f"color_rgb must be 3 ints in 0..255, got {cr!r}")

        period = _check_finite_float(self.pulse_period_s, "pulse_period_s")
        if not (0.0 <= period <= 10.0):
            raise ValueError(f"pulse_period_s must be within [0.0, 10.0], got {self.pulse_period_s!r}")
        if 0.0 < period < _MIN_POSITIVE_PULSE_PERIOD_S:
            raise ValueError(
                f"pulse_period_s must be 0.0 (static) or within [{_MIN_POSITIVE_PULSE_PERIOD_S}, 10.0], "
                f"got {self.pulse_period_s!r}"
            )

        if not isinstance(self.dry_run, bool):
            raise ValueError(f"dry_run must be a bool, got {self.dry_run!r}")


# ---------------------------------------------------------------------------
# 纯 Pillow / numpy 渲染函数
# ---------------------------------------------------------------------------
_SS = 4  # 超采样倍率


@lru_cache(maxsize=24)
def _font(size_px: int, bold: bool = False):
    candidates = (
        [r"C:\Windows\Fonts\msyhbd.ttc", r"C:\Windows\Fonts\segoeuib.ttf"]
        if bold else
        [r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\segoeui.ttf"]
    )
    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size_px)
        except Exception:
            continue
    return ImageFont.load_default()


def _fit_text(draw: ImageDraw.ImageDraw, text: str, font, max_w: float) -> str:
    if max_w <= 0:
        return ""
    if draw.textlength(text, font=font) <= max_w:
        return text
    ell = "…"
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if draw.textlength(text[:mid] + ell, font=font) <= max_w:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo] + ell


def _apply_opacity_alpha(arr: np.ndarray, opacity: float) -> np.ndarray:
    if opacity != 1.0:
        alpha = arr[:, :, 3].astype(np.float32) * float(opacity)
        arr[:, :, 3] = np.clip(np.floor(alpha + 0.5), 0, 255).astype(np.uint8)
    return arr


def _draw_round_arc_rgba(draw: ImageDraw.ImageDraw, cx: float, cy: float, r: float, w: float,
                         a0: float, a1: float, rgba: tuple[int, int, int, int]) -> None:
    if a1 <= a0:
        return
    # Pillow arc 线宽向内延伸，bbox 半径加 w/2 使弧线中心落在 r 上
    half = w / 2.0
    rb = r + half
    width_px = max(1, int(round(w)))
    draw.arc([cx - rb, cy - rb, cx + rb, cy + rb], start=a0, end=a1, fill=rgba, width=width_px)
    cap_r = width_px / 2.0
    for deg in (a0, a1):
        rad = math.radians(deg)
        px = cx + r * math.cos(rad)
        py = cy + r * math.sin(rad)
        draw.ellipse([px - cap_r, py - cap_r, px + cap_r, py + cap_r], fill=rgba)


@lru_cache(maxsize=16)
def _pill_static_base(size: tuple[int, int], color_rgb: tuple[int, int, int]) -> Image.Image:
    """胶囊底图（圆角半透明深底 + 细描边 + 左侧 Logo），可跨帧缓存复用。"""
    w, h = size
    s = _SS
    img = Image.new("RGBA", (w * s, h * s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img, "RGBA")
    rad = int(h * s // 2)
    d.rounded_rectangle(
        [1 * s, 1 * s, w * s - 1 * s - 1, h * s - 1 * s - 1],
        radius=rad,
        fill=(11, 21, 38, 168),
        outline=(color_rgb[0], color_rgb[1], color_rgb[2], 92),
        width=max(s, int(1.25 * s)),
    )
    # 顶部极淡高光细线，提升玻璃质感
    d.line([(int(h * s * 0.5), 2 * s), (w * s - int(h * s * 0.5), 2 * s)],
           fill=(186, 247, 255, 34), width=max(1, s // 2))

    logo_sz = max(16, min(44, h - 20))
    logo = draw_logo_rgba(logo_sz, bg_rounded=False)
    logo_big = logo.resize((logo_sz * s, logo_sz * s), Image.LANCZOS)
    lx = int(12 * s)
    ly = (h * s - logo_sz * s) // 2
    img.alpha_composite(logo_big, (lx, ly))
    return img


def render_status_pill_rgba(
    size: tuple[int, int],
    stage: str,
    label: str,
    progress: Optional[float],
    cfg: HudOverlayConfig,
    logo_img=None,
) -> np.ndarray:
    """渲染状态胶囊直 Alpha RGBA 图像，返回 ``(H, W, 4) uint8``。

    背景胶囊基底色 alpha=168（叠加 ``cfg.opacity`` 后约 130 左右，保持通透可透视下层窗口）。
    """
    w, h = _validate_render_size(size)
    if not isinstance(stage, str):
        raise ValueError(f"stage must be str, got {type(stage).__name__}")
    if not isinstance(label, str):
        raise ValueError(f"label must be str, got {type(label).__name__}")
    prog = _validate_progress(progress)
    if cfg is None:
        cfg = HudOverlayConfig()
    cfg.validate()
    color_rgb = tuple(int(c) for c in cfg.color_rgb)

    if logo_img is None:
        base = _pill_static_base((w, h), color_rgb).copy()
        logo_sz = max(16, min(44, h - 20))
        logo_px = (int(12 * _SS), (h * _SS - logo_sz * _SS) // 2)
    else:
        if isinstance(logo_img, np.ndarray):
            logo_pil = Image.fromarray(logo_img).convert("RGBA")
        elif isinstance(logo_img, Image.Image):
            logo_pil = logo_img.convert("RGBA")
        else:
            raise ValueError("logo_img must be PIL.Image or numpy array")
        base = Image.new("RGBA", (w * _SS, h * _SS), (0, 0, 0, 0))
        d0 = ImageDraw.Draw(base, "RGBA")
        d0.rounded_rectangle(
            [_SS, _SS, w * _SS - _SS - 1, h * _SS - _SS - 1],
            radius=int(h * _SS // 2), fill=(11, 21, 38, 168),
            outline=color_rgb + (92,), width=max(_SS, int(1.25 * _SS)),
        )
        logo_sz = max(16, min(44, h - 20))
        logo_big = logo_pil.resize((logo_sz * _SS, logo_sz * _SS), Image.LANCZOS)
        logo_px = (int(12 * _SS), (h * _SS - logo_sz * _SS) // 2)
        base.alpha_composite(logo_big, logo_px)

    d = ImageDraw.Draw(base, "RGBA")
    x_text = int((12 + logo_sz + 12) * _SS)
    right_zone = 136 if prog is not None else 56
    max_text_w = max(20, w - (x_text / _SS) - right_zone - 8) * _SS

    f1_sz = max(10, int(round(h * 0.26)))
    f2_sz = max(9, int(round(h * 0.19)))
    font1 = _font(f1_sz * _SS, bold=True)
    font2 = _font(f2_sz * _SS, bold=False)
    font_pct = _font(max(10, int(round(h * 0.21))) * _SS, bold=True)

    lbl = _fit_text(d, label, font1, max_text_w)
    stg = _fit_text(d, stage, font2, max_text_w)

    d.text((x_text, int(h * 0.12) * _SS), lbl, font=font1, fill=(238, 251, 255, 255))
    d.text((x_text, int(h * 0.54) * _SS), stg, font=font2, fill=(139, 224, 240, 255))

    if prog is not None:
        bx0 = (w - 128) * _SS
        bx1 = (w - 26) * _SS
        bar_y = int(h * 0.63) * _SS
        bar_h = 5 * _SS
        pct_text = f"{int(round(prog * 100))}%"
        d.text((bx0, int(h * 0.20) * _SS), pct_text, font=font_pct, fill=color_rgb + (255,))
        # 进度条底槽与填充
        d.rounded_rectangle([bx0, bar_y, bx1, bar_y + bar_h], radius=bar_h // 2,
                            fill=(148, 210, 224, 58))
        if prog > 0:
            fill_x1 = bx0 + max(bar_h, (bx1 - bx0) * prog)
            fill_x1 = min(bx1, fill_x1)
            d.rounded_rectangle([bx0, bar_y, fill_x1, bar_y + bar_h], radius=bar_h // 2,
                                fill=color_rgb + (245,))
    else:
        # 无进度时的状态指示灯
        cx_d = (w - 32) * _SS
        cy_d = (h // 2) * _SS
        rr = 5 * _SS
        d.ellipse([cx_d - rr * 2, cy_d - rr * 2, cx_d + rr * 2, cy_d + rr * 2], fill=color_rgb + (42,))
        d.ellipse([cx_d - rr, cy_d - rr, cx_d + rr, cy_d + rr], fill=color_rgb + (235,))

    small = base.resize((w, h), Image.LANCZOS)
    arr = np.array(small, dtype=np.uint8, copy=True)
    return _apply_opacity_alpha(arr, float(cfg.opacity))


def render_reticle_rgba(
    size: tuple[int, int],
    radius_px: int,
    phase: float,
    progress: Optional[float],
    cfg: HudOverlayConfig,
    click_age_s: Optional[float] = None,
) -> np.ndarray:
    """渲染视网膜聚焦环直 Alpha RGBA 图像（中心区域严格留空 Alpha=0，不挡目标视线）。

    :param size: 窗口尺寸 ``(W, H)``。
    :param radius_px: 主弧环半径（像素）。
    :param phase: 呼吸相位（0..1 为一个周期，任意有限实数自动取模）。
    :param progress: 可选 0..1 外圈彩色圆弧进度。
    :param cfg: 叠层配置。
    :param click_age_s: 可选点击确认光环已过去秒数（``0 <= click_age_s < 0.9`` 时绘制扩散确认环）。
    """
    w, h = _validate_render_size(size)
    if not _is_strict_int(radius_px) or int(radius_px) <= 0:
        raise ValueError(f"radius_px must be a positive int, got {radius_px!r}")
    ph = _check_finite_float(phase, "phase") % 1.0
    prog = _validate_progress(progress)
    if click_age_s is not None:
        click_age_s = _check_finite_float(click_age_s, "click_age_s")
    if cfg is None:
        cfg = HudOverlayConfig()
    cfg.validate()

    r_px = int(radius_px)
    s = _SS
    sw, sh = w * s, h * s
    cx, cy = sw / 2.0, sh / 2.0
    r = r_px * s
    cr, cg, cb = (int(v) for v in cfg.color_rgb)

    canvas = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))

    # 1) 可选取景框角线（画在聚焦环窗四角，极淡，不新增窗口）
    if cfg.corner_guides:
        layer_cg = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
        dc = ImageDraw.Draw(layer_cg, "RGBA")
        inset = 8 * s
        arm = 14 * s
        lw = max(2, int(1.4 * s))
        for x0, y0, sx, sy in (
            (inset, inset, 1, 1), (sw - inset, inset, -1, 1),
            (inset, sh - inset, 1, -1), (sw - inset, sh - inset, -1, -1),
        ):
            dc.line([(x0, y0 + sy * arm), (x0, y0), (x0 + sx * arm, y0)],
                    fill=(cr, cg, cb, 62), width=lw)
        canvas = Image.alpha_composite(canvas, layer_cg)

    # 2) 呼吸脉冲外扩圆环（正弦相位控制半径与 alpha）
    t_wave = (1.0 - math.cos(2.0 * math.pi * ph)) / 2.0  # 0->1->0
    layer_pulse = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
    dp = ImageDraw.Draw(layer_pulse, "RGBA")
    pulse_r = r * (1.15 + 0.26 * t_wave)
    pulse_alpha = int(round(155.0 * (1.0 - t_wave) + 30.0))
    _draw_round_arc_rgba(
        dp, cx, cy, pulse_r, 2.4 * s, 0, 360,
        (cr, cg, cb, min(255, pulse_alpha)),
    )
    canvas = Image.alpha_composite(canvas, layer_pulse)

    # 3) 主外圈刻度/分段弧环（外虚线/刻度弧环）
    layer_ring = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
    dr = ImageDraw.Draw(layer_ring, "RGBA")
    # 4 段断口弧环，段间留出旋转刻度位
    for start_deg in (-90, 0, 90, 180):
        _draw_round_arc_rgba(dr, cx, cy, r, 2.4 * s, start_deg + 8, start_deg + 82,
                             (cr, cg, cb, 215))
    # 细密刻度短线
    for i in range(24):
        deg = math.radians(i * 15.0)
        long_tick = (i % 3 == 0)
        r_in = r + (6.0 if long_tick else 7.5) * s
        r_out = r + (12.5 if long_tick else 10.5) * s
        dr.line(
            [(cx + r_in * math.cos(deg), cy + r_in * math.sin(deg)),
             (cx + r_out * math.cos(deg), cy + r_out * math.sin(deg))],
            fill=(cr, cg, cb, 185 if long_tick else 120),
            width=max(1, int(1.6 * s)),
        )
    # 中心留空：4 根极细短瞄准刻度线放在 0.52r..0.64r 处，中心 0.5r 半径内完全透明
    tick_in = r * 0.54
    tick_out = r * 0.65
    tw = max(2, int(round(1.5 * s)))
    for deg in (0, 90, 180, 270):
        rad = math.radians(deg)
        dr.line(
            [(cx + tick_in * math.cos(rad), cy + tick_in * math.sin(rad)),
             (cx + tick_out * math.cos(rad), cy + tick_out * math.sin(rad))],
            fill=(186, 247, 255, 220), width=tw,
        )
    canvas = Image.alpha_composite(canvas, layer_ring)

    # 4) 外圈彩色圆弧进度（翡翠绿 #34D399 或品牌色）
    if prog is not None:
        layer_prog = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
        dg = ImageDraw.Draw(layer_prog, "RGBA")
        pr = r + 18 * s
        dg.ellipse([cx - pr, cy - pr, cx + pr, cy + pr], outline=(52, 211, 153, 42),
                   width=max(2, int(3.2 * s)))
        if prog > 0:
            _draw_round_arc_rgba(dg, cx, cy, pr, 3.6 * s, -90, -90 + 360.0 * prog,
                                 (52, 211, 153, 240))
        canvas = Image.alpha_composite(canvas, layer_prog)

    # 5) 点击确认光环反馈
    if click_age_s is not None and 0.0 <= click_age_s < 0.9:
        u = click_age_s / 0.9
        layer_ck = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
        dk = ImageDraw.Draw(layer_ck, "RGBA")
        ck_r = r * (0.62 + 0.95 * u)
        ck_w = max(1.5 * s, (4.2 - 2.8 * u) * s)
        ck_alpha = int(round(245.0 * ((1.0 - u) ** 1.2)))
        _draw_round_arc_rgba(dk, cx, cy, ck_r, ck_w, 0, 360, (186, 247, 255, ck_alpha))
        canvas = Image.alpha_composite(canvas, layer_ck)

    small = canvas.resize((w, h), Image.LANCZOS)
    arr = np.array(small, dtype=np.uint8, copy=True)
    return _apply_opacity_alpha(arr, float(cfg.opacity))


# ---------------------------------------------------------------------------
# HudOverlay 逻辑对象
# ---------------------------------------------------------------------------
class HudOverlay:
    """NeuroCU 半透明鼠标穿透工作叠层（两个内部小窗口，对外一个逻辑对象）。"""

    def __init__(self, config: Optional[HudOverlayConfig] = None) -> None:
        if config is None:
            config = HudOverlayConfig()
        if not isinstance(config, HudOverlayConfig):
            raise ValueError(f"config must be HudOverlayConfig or None, got {type(config).__name__}")
        config.validate()
        self.config = config
        self._lock = threading.RLock()
        self._running = False
        self._degraded = False
        self._last_error: Optional[str] = None

        self._stage = "感知准备"
        self._label = "NeuroCU 工作中"
        self._progress: Optional[float] = None
        self._target_xy: Optional[tuple[float, float]] = None
        self._last_click_xy: Optional[tuple[float, float]] = None
        self._last_click_time: float = 0.0
        self._phase = 0.0

        self._hwnd_pill = 0
        self._hwnd_ring = 0
        self._handles: tuple[int, ...] = ()
        self._backend: Optional[_Win32Backend] = None
        self._thread: Optional[threading.Thread] = None
        self._ui_thread: Optional[threading.Thread] = None
        self._ui_ready: Optional[threading.Event] = None
        self._ui_gen: int = 0  # UI 线程代际：防止旧代线程清理/销毁新代窗口
        self._ui_dirty: bool = True
        self._force_ring_show: bool = False
        self._stop_event = threading.Event()
        _ACTIVE_OVERLAYS.add(self)

        # dry_run / 降级模式也维护最新像素帧，便于检查与调试
        self._pill_rgba = render_status_pill_rgba(
            STATUS_PILL_SIZE, self._stage, self._label, self._progress, self.config
        )
        ring_win_sz = (2 * self.config.ring_radius_px + 2 * RETICLE_MARGIN,) * 2
        self._reticle_rgba = render_reticle_rgba(
            ring_win_sz, self.config.ring_radius_px, 0.0, self._progress, self.config
        )

    # -- 只读属性 ----------------------------------------------------------
    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running

    @property
    def last_error(self) -> Optional[str]:
        with self._lock:
            return self._last_error

    @property
    def last_click_xy(self) -> Optional[tuple[float, float]]:
        with self._lock:
            return self._last_click_xy

    @property
    def last_click_time(self) -> float:
        with self._lock:
            return self._last_click_time

    @property
    def pill_rgba(self) -> np.ndarray:
        with self._lock:
            return self._pill_rgba.copy()

    @property
    def reticle_rgba(self) -> np.ndarray:
        with self._lock:
            return self._reticle_rgba.copy()

    def window_handles(self) -> tuple[int, ...]:
        """公开只读窗口句柄元组；dry_run、纯内存降级或停止状态返回 ``()``。"""
        with self._lock:
            if self.config.dry_run or self._degraded or not self._running:
                return ()
            return tuple(h for h in self._handles if h)

    # -- 几何计算 ----------------------------------------------------------
    def _pill_position(self) -> tuple[int, int]:
        w, h = STATUS_PILL_SIZE
        ox, oy = int(self.config.monitor_origin[0]), int(self.config.monitor_origin[1])
        mw, mh = int(self.config.monitor_size[0]), int(self.config.monitor_size[1])
        top_gap = 20
        if self.config.position == "top_right":
            margin_right = 28
            return (ox + mw - w - margin_right, oy + top_gap)
        return (ox + (mw - w) // 2, oy + top_gap)

    def _ring_size(self) -> tuple[int, int]:
        side = 2 * int(self.config.ring_radius_px) + 2 * RETICLE_MARGIN
        return side, side

    def _ring_position(self, center_xy: tuple[float, float]) -> tuple[int, int]:
        sw, sh = self._ring_size()
        return (int(round(center_xy[0])) - sw // 2, int(round(center_xy[1])) - sh // 2)

    def _click_age(self, now: Optional[float] = None) -> Optional[float]:
        if self._last_click_xy is None or self._last_click_time <= 0.0:
            return None
        age = (time.perf_counter() if now is None else now) - self._last_click_time
        if 0.0 <= age < 0.9:
            return age
        return None

    # -- 内部渲染与上屏 ----------------------------------------------------
    def _render_frames_locked(self) -> None:
        now = time.perf_counter()
        click_age = self._click_age(now)
        self._pill_rgba = render_status_pill_rgba(
            STATUS_PILL_SIZE, self._stage, self._label, self._progress, self.config
        )
        rw, rh = self._ring_size()
        # 即使 target_xy=None，在点击反馈未消散时也保留一帧用于确认环呈现
        self._reticle_rgba = render_reticle_rgba(
            (rw, rh), self.config.ring_radius_px, self._phase,
            self._progress, self.config, click_age_s=click_age,
        )

    def _present_locked(self, force_ring_show: bool = False) -> None:
        self._render_frames_locked()
        self._ui_dirty = False
        if self.config.dry_run or sys.platform != "win32" or self._degraded:
            return
        backend = self._backend
        if backend is None:
            return
        try:
            px, py = self._pill_position()
            backend.present_rgba(self._hwnd_pill, px, py, self._pill_rgba, show=True)

            ring_center = self._target_xy
            if ring_center is None and force_ring_show and self._last_click_xy is not None:
                ring_center = self._last_click_xy
            if ring_center is not None:
                rx, ry = self._ring_position(ring_center)
                backend.present_rgba(self._hwnd_ring, rx, ry, self._reticle_rgba, show=True)
            else:
                backend.hide_window(self._hwnd_ring)
        except Exception as exc:  # 叠层上屏异常绝不打断宿主任务
            self._last_error = f"HUD present error: {exc}"
            self._enter_degraded_locked()

    def _present_tick_locked(self) -> None:
        """脉冲节拍轻量重绘（仅聚焦环/确认环，避免每帧重绘状态胶囊）。必须在 UI 线程持锁调用。"""
        now = time.perf_counter()
        click_age = self._click_age(now)
        rw, rh = self._ring_size()
        self._reticle_rgba = render_reticle_rgba(
            (rw, rh), self.config.ring_radius_px, self._phase,
            self._progress, self.config, click_age_s=click_age,
        )
        if self.config.dry_run or sys.platform != "win32" or self._degraded:
            return
        backend = self._backend
        if backend is None:
            return
        ring_center = self._target_xy
        if ring_center is None and self._click_age() is not None and self._last_click_xy is not None:
            ring_center = self._last_click_xy
        try:
            if ring_center is not None:
                rx, ry = self._ring_position(ring_center)
                backend.present_rgba(self._hwnd_ring, rx, ry, self._reticle_rgba, show=True)
            else:
                backend.hide_window(self._hwnd_ring)
        except Exception as exc:
            self._last_error = f"HUD pulse present error: {exc}"
            self._enter_degraded_locked()

    def _enter_degraded_locked(self) -> None:
        backend = self._backend
        for h in (self._hwnd_pill, self._hwnd_ring):
            if h and backend is not None:
                try:
                    backend.destroy_window(h)
                except Exception:
                    pass
        self._hwnd_pill = 0
        self._hwnd_ring = 0
        self._handles = ()
        self._degraded = True
        if self._thread is not None and self._thread.is_alive() and threading.current_thread() is not self._thread:
            # 后台线程跑在内存模式下可自然空转或退出；让停止事件不触发（保持 is_running 语义），
            # 线程循环检查 _degraded 直接退出，无需 join 在此阻塞。
            pass

    # -- 生命周期 ----------------------------------------------------------
    def _use_win32_ui_thread(self) -> bool:
        return (not self.config.dry_run) and sys.platform == "win32"

    def _ui_main(
        self,
        gen: Optional[int] = None,
        ready_ev: Optional[threading.Event] = None,
        stop_ev: Optional[threading.Event] = None,
    ) -> None:
        """专用 UI 线程主函数：在本线程创建窗口、泵消息、上屏绘制并销毁窗口（全部同线程）。

        ``gen`` / ``ready_ev`` / ``stop_ev`` 为本次启动的代际令牌与专属事件：
        旧代线程的 ``finally`` 只销毁自己创建的句柄，绝不清零/销毁新一代的窗口状态。
        """
        if gen is None:
            with self._lock:
                gen = self._ui_gen
        if ready_ev is None:
            ready_ev = self._ui_ready
        if stop_ev is None:
            stop_ev = self._stop_event
        backend: Optional[_Win32Backend] = None
        my_pill = 0
        my_ring = 0
        try:
            backend = _get_backend()
            with self._lock:
                if self._ui_gen != gen:
                    return
                self._backend = backend
                if stop_ev.is_set() or not self._running:
                    return
                pw, ph = STATUS_PILL_SIZE
                rw, rh = self._ring_size()
                hwnd_pill = backend.create_layered_window(pw, ph)
                hwnd_ring = 0
                try:
                    hwnd_ring = backend.create_layered_window(rw, rh)
                except Exception:
                    backend.destroy_window(hwnd_pill)
                    raise
                my_pill, my_ring = hwnd_pill, hwnd_ring
                self._hwnd_pill = hwnd_pill
                self._hwnd_ring = hwnd_ring
                self._handles = (hwnd_pill, hwnd_ring)
                # 首帧先写像素再由 present_rgba 内 SetWindowPos(SWP_NOACTIVATE|SWP_SHOWWINDOW) 显示
                self._present_locked()

            if ready_ev is not None:
                ready_ev.set()

            period = float(self.config.pulse_period_s)
            if period > 0:
                interval = min(0.05, max(_MIN_TICK_INTERVAL_S, period / 20.0))
            else:
                interval = 0.03
            if not math.isfinite(interval) or interval <= 0.0:
                interval = 0.03

            while not stop_ev.is_set():
                pump = getattr(backend, "pump_messages", None)
                if callable(pump):
                    try:
                        pump()
                    except Exception:
                        pass
                if stop_ev.is_set():
                    break

                with self._lock:
                    if (
                        self._ui_gen != gen
                        or not self._running
                        or self._degraded
                        or self._hwnd_ring == 0
                    ):
                        break
                    force_show = self._force_ring_show
                    self._force_ring_show = False
                    if self._ui_dirty or force_show:
                        self._present_locked(force_ring_show=force_show)
                    elif period > 0 or self._click_age() is not None:
                        if period > 0:
                            inc = interval / period
                            if not math.isfinite(inc):
                                inc = 1.0
                            inc = min(1.0, max(0.0, inc))
                            new_phase = (self._phase + inc) % 1.0
                            self._phase = new_phase if math.isfinite(new_phase) else 0.0
                        self._present_tick_locked()
                    if self._degraded:
                        break

                stop_ev.wait(interval)
        except Exception as exc:
            with self._lock:
                if self._ui_gen == gen:
                    self._last_error = f"HUD window creation failed, degraded to memory-only: {exc}"
                    self._enter_degraded_locked()
        finally:
            if ready_ev is not None:
                ready_ev.set()
            # 窗口拥有者线程亲自销毁：零跨线程 DestroyWindow 阻塞、零残留黑框。
            # 只销毁本代自己创建的句柄；仅当本代仍是当前代时才清理共享状态字段。
            with self._lock:
                b = self._backend if self._backend is not None else backend
                own_handles = [h for h in (my_pill, my_ring) if h]
                if self._ui_gen == gen:
                    own_handles.extend(
                        h for h in (self._hwnd_pill, self._hwnd_ring)
                        if h and h not in own_handles
                    )
                    self._hwnd_pill = 0
                    self._hwnd_ring = 0
                    self._handles = ()
                if b is not None:
                    for h in own_handles:
                        try:
                            b.destroy_window(h)
                        except Exception:
                            pass

    def start(self, label: str = "NeuroCU 工作中") -> None:
        """幂等启动；窗口由专用 UI 线程创建、消息泵驱动与销毁，不抢前台焦点。"""
        if not isinstance(label, str):
            raise ValueError(f"label must be str, got {type(label).__name__}")
        self.config.validate()
        ui_thread_to_wait: Optional[threading.Thread] = None
        ui_ready_ev: Optional[threading.Event] = None
        with self._lock:
            self._label = label
            if self._running:
                self._ui_dirty = True
                if self._ui_thread is None:
                    self._present_locked()
                return

            self._ui_gen += 1
            gen = self._ui_gen
            # 每代独立停止事件：旧代线程不会被新代 start 清掉停止信号
            self._stop_event = threading.Event()
            stop_ev = self._stop_event
            self._degraded = False
            self._running = True
            self._hwnd_pill = 0
            self._hwnd_ring = 0
            self._handles = ()
            self._backend = None
            self._ui_dirty = True
            self._force_ring_show = False
            self._thread = None
            self._ui_thread = None

            if not self._use_win32_ui_thread():
                self._render_frames_locked()
                self._ui_dirty = False
                return

            self._ui_ready = threading.Event()
            ui_ready_ev = self._ui_ready
            ui_thread = threading.Thread(
                target=self._ui_main,
                args=(gen, ui_ready_ev, stop_ev),
                name="NeuroCU-HUD-UI",
                daemon=True,
            )
            self._ui_thread = ui_thread
            self._thread = ui_thread
            ui_thread_to_wait = ui_thread
            ui_thread.start()

        # 锁外等待 UI 线程完成首帧上屏（或安全降级）
        if ui_ready_ev is not None:
            ui_ready_ev.wait(timeout=5.0)

    def update_status(
        self,
        stage: str,
        target_xy: Optional[tuple[float, float]] = None,
        label: Optional[str] = None,
        progress: Optional[float] = None,
    ) -> None:
        """更新阶段文字、焦点中心（``target_xy=None`` 隐藏聚焦环）、标签与进度并触发重绘。"""
        if not isinstance(stage, str):
            raise ValueError(f"stage must be str, got {type(stage).__name__}")
        if label is not None and not isinstance(label, str):
            raise ValueError(f"label must be str or None, got {type(label).__name__}")
        prog = _validate_progress(progress)
        tx: Optional[tuple[float, float]] = None
        if target_xy is not None:
            if not isinstance(target_xy, (tuple, list)) or len(target_xy) != 2:
                raise ValueError(f"target_xy must be a pair of finite numbers, got {target_xy!r}")
            tx = (
                _check_finite_float(target_xy[0], "target_xy[0]"),
                _check_finite_float(target_xy[1], "target_xy[1]"),
            )

        with self._lock:
            self._stage = stage
            self._target_xy = tx
            if label is not None:
                self._label = label
            self._progress = prog
            self._ui_dirty = True
            if self._running and self._ui_thread is None:
                self._present_locked()

    def pulse_click(self, x: float, y: float, kind: str = "click") -> None:
        """在屏幕 ``(x, y)`` 触发点击确认光环；即使静态模式（period=0）也立即绘制一帧确认环。"""
        cx = _check_finite_float(x, "x")
        cy = _check_finite_float(y, "y")
        if not isinstance(kind, str):
            raise ValueError(f"kind must be str, got {type(kind).__name__}")

        with self._lock:
            self._last_click_xy = (cx, cy)
            self._last_click_time = time.perf_counter()
            self._force_ring_show = True
            self._ui_dirty = True
            if self._running and self._ui_thread is None:
                self._present_locked(force_ring_show=True)
                self._force_ring_show = False

    def stop(self) -> None:
        """停止 UI 线程并销毁全部窗口；join 带超时上限，幂等且绝不抛错。"""
        with self._lock:
            gen = self._ui_gen
            if not self._running and not self._handles and self._ui_thread is None:
                self._stop_event.set()
                return
            self._running = False
            self._stop_event.set()
            ui_thread = self._ui_thread
            self._ui_thread = None
            self._thread = None

        # 锁外 join（上限 2s）：UI 线程在 _ui_main finally 中亲自销毁自己的窗口
        alive = False
        if ui_thread is not None and ui_thread is not threading.current_thread():
            try:
                if ui_thread.is_alive():
                    ui_thread.join(timeout=2.0)
                alive = ui_thread.is_alive()
            except Exception:
                alive = False

        with self._lock:
            if self._ui_gen != gen:
                # 等待 join 期间已有新一代 start()：绝不清零/销毁新代的窗口状态
                return
            backend = self._backend
            handles = [self._hwnd_pill, self._hwnd_ring]
            if not alive:
                self._hwnd_pill = 0
                self._hwnd_ring = 0
                self._handles = ()
            elif backend is not None:
                # 极端兜底：仅异步 PostMessage WM_CLOSE，绝不跨线程同步 DestroyWindow 卡死
                u32 = getattr(backend, "user32", None)
                if u32 is not None:
                    for h in handles:
                        if h:
                            try:
                                u32.PostMessageW(h, WM_CLOSE, 0, 0)
                            except Exception:
                                pass

    # -- 上下文管理器 ------------------------------------------------------
    def __enter__(self) -> "HudOverlay":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()
