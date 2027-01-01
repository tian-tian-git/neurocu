# -*- coding: utf-8 -*-
"""KC1 隔离自测专用 tkinter 测试窗口（仅由测试进程 spawn 并记录其 PID）。

窗口内包含：
- 标签文本（原生 Win32 STATIC，UIA 报告 Text 且 Name 随文本更新）
- 输入框（原生 Win32 EDIT，UIA 报告 Edit 且支持 ValuePattern）
- 「保存」按钮（tkinter Button，挂接 WM_GETTEXT 让 UIA 读取名称；点击把标签改为 SAVED:<输入框文本>）
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import sys
import tkinter as tk

_u32 = ctypes.windll.user32
_u32.CreateWindowExW.argtypes = [
    wt.DWORD, wt.LPCWSTR, wt.LPCWSTR, wt.DWORD,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    wt.HWND, wt.HMENU, wt.HINSTANCE, ctypes.c_void_p,
]
_u32.CreateWindowExW.restype = wt.HWND
_u32.SetWindowTextW.argtypes = [wt.HWND, wt.LPCWSTR]
_u32.SetWindowTextW.restype = wt.BOOL
_u32.GetWindowTextW.argtypes = [wt.HWND, wt.LPCWSTR, ctypes.c_int]
_u32.GetWindowTextW.restype = ctypes.c_int
_u32.GetWindowLongPtrW.argtypes = [wt.HWND, ctypes.c_int]
_u32.GetWindowLongPtrW.restype = ctypes.c_void_p
_u32.SetWindowLongPtrW.argtypes = [wt.HWND, ctypes.c_int, ctypes.c_void_p]
_u32.SetWindowLongPtrW.restype = ctypes.c_void_p
_u32.CallWindowProcW.argtypes = [ctypes.c_void_p, wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM]
_u32.CallWindowProcW.restype = wt.LPARAM

WS_CHILD = 0x40000000
WS_VISIBLE = 0x10000000
WS_TABSTOP = 0x00010000
SS_LEFT = 0x00000000
ES_AUTOHSCROLL = 0x00000080
GWLP_WNDPROC = -4
WM_GETTEXT = 0x000D
WM_GETTEXTLENGTH = 0x000E
BM_CLICK = 0x00F5

_WNDPROC = ctypes.WINFUNCTYPE(ctypes.c_ssize_t, wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM)
_KEEPALIVE: list = []


def _hook_text(hwnd: int, text_fn, on_click=None) -> None:
    old = _u32.GetWindowLongPtrW(wt.HWND(hwnd), GWLP_WNDPROC)

    def proc(h, msg, wparam, lparam):
        try:
            if msg == WM_GETTEXT:
                s = str(text_fn() or "")
                wbuf = ctypes.create_unicode_buffer(s)
                max_chars = max(0, int(wparam))
                if max_chars > 0 and lparam:
                    copy_chars = min(len(s), max_chars - 1)
                    ctypes.memmove(lparam, wbuf, (copy_chars + 1) * 2)
                return copy_chars
            if msg == WM_GETTEXTLENGTH:
                return len(str(text_fn() or ""))
            if msg == BM_CLICK and on_click is not None:
                on_click()
                return 0
        except Exception:
            pass
        return _u32.CallWindowProcW(old, h, msg, wparam, lparam)

    cb = _WNDPROC(proc)
    _KEEPALIVE.append(cb)
    _u32.SetWindowLongPtrW(wt.HWND(hwnd), GWLP_WNDPROC, ctypes.cast(cb, ctypes.c_void_p))


def main() -> None:
    try:
        _u32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except Exception:
        _u32.SetProcessDPIAware()

    title = sys.argv[1] if len(sys.argv) > 1 else "NeuroCUSelfTest"
    root = tk.Tk()
    root.title(title)
    root.geometry("440x280+150+150")
    root.resizable(False, False)
    root.update()

    parent_hwnd = int(root.winfo_id())
    ctypes.windll.kernel32.GetModuleHandleW.argtypes = [wt.LPCWSTR]
    ctypes.windll.kernel32.GetModuleHandleW.restype = wt.HINSTANCE
    hinst = ctypes.windll.kernel32.GetModuleHandleW(None)

    static_hwnd = int(_u32.CreateWindowExW(
        0, "STATIC", "READY", WS_CHILD | WS_VISIBLE | SS_LEFT,
        24, 24, 370, 32, parent_hwnd, 101, hinst, None,
    ) or 0)
    edit_hwnd = int(_u32.CreateWindowExW(
        0, "EDIT", "", WS_CHILD | WS_VISIBLE | WS_TABSTOP | ES_AUTOHSCROLL,
        24, 90, 320, 30, parent_hwnd, 102, hinst, None,
    ) or 0)

    def on_save() -> None:
        buf = ctypes.create_unicode_buffer(1024)
        _u32.GetWindowTextW(wt.HWND(edit_hwnd), buf, 1024)
        _u32.SetWindowTextW(wt.HWND(static_hwnd), "SAVED:" + buf.value)

    btn = tk.Button(root, text="保存", font=("Microsoft YaHei UI", 10), command=on_save)
    btn.place(x=24, y=170, width=110, height=40)
    btn.update()
    _hook_text(btn.winfo_id(), lambda: "保存", on_save)

    btn2 = tk.Button(root, text="确定", font=("Microsoft YaHei UI", 10), command=on_save)
    btn2.place(x=170, y=170, width=110, height=40)
    btn2.update()
    _hook_text(btn2.winfo_id(), lambda: "确定", on_save)

    root.update()
    root.mainloop()


if __name__ == "__main__":
    main()
