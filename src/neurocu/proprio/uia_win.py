# -*- coding: utf-8 -*-
"""UIA 本体感觉扫描器（纯标准库 ctypes 直连 UIAutomationCore COM vtable，不依赖 uiautomation 包）。

所有 UIA COM 对象都在专属 STA worker 线程内创建与调用，调用方通过队列提交任务并等待，
从而实现硬超时保护；超时后隔离旧 worker 并自动换新 worker，后续扫描不被拖死。
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import os
import queue
import threading
import time
import uuid
from typing import Any, Callable, Optional

from neurocu.contracts import BBox, UIElement
from neurocu.dpi import ensure_dpi_awareness

_user32 = ctypes.windll.user32
_ole32 = ctypes.windll.ole32
_oleaut32 = ctypes.windll.oleaut32

# ----------------------------- Win32 函数签名 -----------------------------

_user32.SetProcessDpiAwarenessContext.argtypes = [ctypes.c_void_p]
_user32.SetProcessDpiAwarenessContext.restype = wt.BOOL
_user32.GetForegroundWindow.argtypes = []
_user32.GetForegroundWindow.restype = wt.HWND
_user32.GetWindowTextW.argtypes = [wt.HWND, ctypes.c_wchar_p, ctypes.c_int]
_user32.GetWindowTextW.restype = ctypes.c_int
_user32.GetClassNameW.argtypes = [wt.HWND, ctypes.c_wchar_p, ctypes.c_int]
_user32.GetClassNameW.restype = ctypes.c_int
_user32.GetWindowRect.argtypes = [wt.HWND, ctypes.c_void_p]
_user32.GetWindowRect.restype = wt.BOOL
_user32.GetCursorPos.argtypes = [ctypes.POINTER(wt.POINT)]
_user32.GetCursorPos.restype = wt.BOOL
_user32.GetWindowThreadProcessId.argtypes = [wt.HWND, ctypes.POINTER(wt.DWORD)]
_user32.GetWindowThreadProcessId.restype = wt.DWORD
_user32.IsWindow.argtypes = [wt.HWND]
_user32.IsWindow.restype = wt.BOOL
_user32.IsWindowVisible.argtypes = [wt.HWND]
_user32.IsWindowVisible.restype = wt.BOOL
_user32.GetAncestor.argtypes = [wt.HWND, wt.UINT]
_user32.GetAncestor.restype = wt.HWND
_user32.EnumWindows.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
_user32.EnumWindows.restype = wt.BOOL
_user32.GetDpiForWindow.argtypes = [wt.HWND]
_user32.GetDpiForWindow.restype = wt.UINT
_user32.GetDpiForSystem.argtypes = []
_user32.GetDpiForSystem.restype = wt.UINT

_ole32.CoInitializeEx.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
_ole32.CoInitializeEx.restype = ctypes.c_long
_ole32.CoUninitialize.argtypes = []
_ole32.CoUninitialize.restype = None
_ole32.CoCreateInstance.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, wt.DWORD, ctypes.c_void_p, ctypes.c_void_p
]
_ole32.CoCreateInstance.restype = ctypes.c_long

_oleaut32.SysFreeString.argtypes = [ctypes.c_void_p]
_oleaut32.SysFreeString.restype = None
_oleaut32.SysAllocString.argtypes = [ctypes.c_wchar_p]
_oleaut32.SysAllocString.restype = ctypes.c_void_p
_oleaut32.SysStringLen.argtypes = [ctypes.c_void_p]
_oleaut32.SysStringLen.restype = wt.UINT
_oleaut32.VariantClear.argtypes = [ctypes.c_void_p]
_oleaut32.VariantClear.restype = ctypes.c_long
_oleaut32.SafeArrayGetLBound.argtypes = [ctypes.c_void_p, wt.UINT, ctypes.POINTER(ctypes.c_long)]
_oleaut32.SafeArrayGetLBound.restype = ctypes.c_long
_oleaut32.SafeArrayGetUBound.argtypes = [ctypes.c_void_p, wt.UINT, ctypes.POINTER(ctypes.c_long)]
_oleaut32.SafeArrayGetUBound.restype = ctypes.c_long
_oleaut32.SafeArrayAccessData.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
_oleaut32.SafeArrayAccessData.restype = ctypes.c_long
_oleaut32.SafeArrayUnaccessData.argtypes = [ctypes.c_void_p]
_oleaut32.SafeArrayUnaccessData.restype = ctypes.c_long
_oleaut32.SafeArrayDestroy.argtypes = [ctypes.c_void_p]
_oleaut32.SafeArrayDestroy.restype = ctypes.c_long


# ----------------------------- COM 结构 -----------------------------

class GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", ctypes.c_ulong),
        ("Data2", ctypes.c_ushort),
        ("Data3", ctypes.c_ushort),
        ("Data4", ctypes.c_ubyte * 8),
    ]

    @classmethod
    def from_str(cls, text: str) -> "GUID":
        u = uuid.UUID(text.strip("{}"))
        return cls(u.fields[0], u.fields[1], u.fields[2], (ctypes.c_ubyte * 8)(*u.bytes[8:]))


class VARIANT(ctypes.Structure):
    _fields_ = [
        ("vt", ctypes.c_ushort),
        ("wReserved1", ctypes.c_ushort),
        ("wReserved2", ctypes.c_ushort),
        ("wReserved3", ctypes.c_ushort),
        ("data", ctypes.c_ulonglong),
    ]


class RECT(ctypes.Structure):
    _fields_ = [
        ("left", ctypes.c_long),
        ("top", ctypes.c_long),
        ("right", ctypes.c_long),
        ("bottom", ctypes.c_long),
    ]


CLSID_CUIAutomation = GUID.from_str("{FF48DBA4-60EF-4201-AA87-54103EEF594E}")
IID_IUIAutomation = GUID.from_str("{30CBE57D-D9D0-452A-AB13-7AC5AC4825EE}")
IID_IUIAutomationInvokePattern = GUID.from_str("{FB377FBE-8EA6-46D5-9C73-6499642D3059}")
IID_IUIAutomationValuePattern = GUID.from_str("{A94CD8B1-0844-4CD6-9D2D-640537AB39E9}")
IID_IUIAutomationSelectionItemPattern = GUID.from_str("{A8EFA66A-0FDA-421A-9194-38021F3578EA}")
IID_IUIAutomationTogglePattern = GUID.from_str("{94CF8058-9B8D-4AB9-8BFD-4CD0A33C8C70}")

PROP_BOUNDING_RECTANGLE = 30001
PROP_NAME = 30005
PROP_CONTROL_TYPE = 30003
PROP_AUTOMATION_ID = 30011
PROP_CLASS_NAME = 30012
PROP_IS_ENABLED = 30010
PROP_IS_OFFSCREEN = 30022
PROP_NATIVE_WINDOW_HANDLE = 30020
PROP_IS_INVOKE_PATTERN_AVAILABLE = 30031
PROP_IS_VALUE_PATTERN_AVAILABLE = 30043
PROP_IS_TOGGLE_PATTERN_AVAILABLE = 30041
PROP_IS_SELECTION_ITEM_PATTERN_AVAILABLE = 30036

PATTERN_INVOKE_ID = 10000
PATTERN_VALUE_ID = 10002
PATTERN_SELECTION_ITEM_ID = 10010
PATTERN_TOGGLE_ID = 10015

PATTERN_AVAILABLE_PROPS: tuple[tuple[int, str], ...] = (
    (PROP_IS_INVOKE_PATTERN_AVAILABLE, "Invoke"),
    (PROP_IS_VALUE_PATTERN_AVAILABLE, "Value"),
    (PROP_IS_TOGGLE_PATTERN_AVAILABLE, "Toggle"),
    (PROP_IS_SELECTION_ITEM_PATTERN_AVAILABLE, "SelectionItem"),
)

CONTROL_TYPE_MAP: dict[int, str] = {
    50000: "Button", 50001: "Calendar", 50002: "CheckBox", 50003: "ComboBox",
    50004: "Edit", 50005: "Hyperlink", 50006: "Image", 50007: "ListItem",
    50008: "List", 50009: "Menu", 50010: "MenuBar", 50011: "MenuItem",
    50012: "ProgressBar", 50013: "RadioButton", 50014: "ScrollBar", 50015: "Slider",
    50016: "Spinner", 50017: "StatusBar", 50018: "Tab", 50019: "TabItem",
    50020: "Text", 50021: "ToolBar", 50022: "ToolTip", 50023: "Tree",
    50024: "TreeItem", 50025: "Custom", 50026: "Group", 50027: "Thumb",
    50028: "DataGrid", 50029: "DataItem", 50030: "Document", 50031: "SplitButton",
    50032: "Window", 50033: "Pane", 50034: "Header", 50035: "HeaderItem",
    50036: "Table", 50037: "TitleBar", 50038: "Separator", 50039: "SemanticZoom",
    50040: "AppBar",
}

# IUIAutomation vtable（SDK UIAutomationClient.h 逐行核对）
S_ELEMENT_FROM_POINT = 7
S_GET_FOCUSED_ELEMENT = 8
S_ELEMENT_FROM_HANDLE_BUILD_CACHE = 10
S_GET_CONTROL_VIEW_CONDITION = 18
S_CREATE_CACHE_REQUEST = 20

# IUIAutomationElement vtable
E_GET_RUNTIME_ID = 4
E_GET_CACHED_PROPERTY_VALUE = 12
E_GET_CURRENT_PATTERN_AS = 14
E_GET_CACHED_CHILDREN = 19
E_CURRENT_NAME = 23
E_CACHED_CONTROL_TYPE = 53
E_CACHED_NAME = 55
E_CACHED_IS_ENABLED = 60
E_CACHED_AUTOMATION_ID = 61
E_CACHED_CLASS_NAME = 62
E_CACHED_NATIVE_WINDOW_HANDLE = 68
E_CACHED_IS_OFFSCREEN = 70
E_CACHED_BOUNDING_RECTANGLE = 75

CR_ADD_PROPERTY = 3
CR_PUT_TREE_SCOPE = 7
CR_PUT_TREE_FILTER = 9
CR_PUT_AUTOMATION_ELEMENT_MODE = 11

GA_ROOT = 2
TREE_SCOPE_SUBTREE = 7
AUTOMATION_ELEMENT_MODE_FULL = 1
COINIT_APARTMENTTHREADED = 0x2
CLSCTX_INPROC_SERVER = 0x1

_TIMEOUT = object()


def _ensure_dpi_awareness() -> None:
    ensure_dpi_awareness()


def _vtable_method(obj_addr: int, slot: int, restype: Any, *argtypes: Any) -> Any:
    vtbl = ctypes.cast(ctypes.c_void_p(obj_addr), ctypes.POINTER(ctypes.c_void_p))[0]
    fn_addr = ctypes.cast(vtbl, ctypes.POINTER(ctypes.c_void_p))[slot]
    return ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)(fn_addr)


def _release(obj_addr: int | None) -> None:
    if obj_addr:
        try:
            _vtable_method(obj_addr, 2, ctypes.c_ulong)(obj_addr)
        except Exception:
            pass


def _window_text(hwnd: int) -> str:
    if not hwnd:
        return ""
    buf = ctypes.create_unicode_buffer(512)
    n = _user32.GetWindowTextW(hwnd, buf, 512)
    return buf[:n] if n > 0 else ""


def _class_name(hwnd: int) -> str:
    if not hwnd:
        return ""
    buf = ctypes.create_unicode_buffer(256)
    n = _user32.GetClassNameW(hwnd, buf, 256)
    return buf[:n] if n > 0 else ""


def _read_bstr_prop(el_addr: int, slot: int) -> str:
    out = ctypes.c_void_p()
    hr = _vtable_method(el_addr, slot, ctypes.c_long, ctypes.POINTER(ctypes.c_void_p))(
        el_addr, ctypes.byref(out)
    )
    try:
        if hr == 0 and out.value:
            n = _oleaut32.SysStringLen(out.value)
            return ctypes.wstring_at(out.value, n) if n else ""
        return ""
    finally:
        if out.value:
            _oleaut32.SysFreeString(out.value)


def _read_cached_int(el_addr: int, slot: int) -> int:
    val = ctypes.c_int(0)
    hr = _vtable_method(el_addr, slot, ctypes.c_long, ctypes.POINTER(ctypes.c_int))(
        el_addr, ctypes.byref(val)
    )
    return int(val.value) if hr == 0 else 0


def _read_cached_bool(el_addr: int, slot: int) -> bool:
    val = wt.BOOL(False)
    hr = _vtable_method(el_addr, slot, ctypes.c_long, ctypes.POINTER(wt.BOOL))(
        el_addr, ctypes.byref(val)
    )
    return bool(val.value) if hr == 0 else False


def _read_cached_hwnd(el_addr: int) -> int:
    val = ctypes.c_void_p()
    hr = _vtable_method(el_addr, E_CACHED_NATIVE_WINDOW_HANDLE, ctypes.c_long, ctypes.POINTER(ctypes.c_void_p))(
        el_addr, ctypes.byref(val)
    )
    return int(val.value or 0) if hr == 0 else 0


def _read_cached_rect(el_addr: int) -> BBox:
    rc = RECT()
    hr = _vtable_method(el_addr, E_CACHED_BOUNDING_RECTANGLE, ctypes.c_long, ctypes.POINTER(RECT))(
        el_addr, ctypes.byref(rc)
    )
    if hr != 0:
        return BBox(0, 0, 0, 0)
    return BBox.from_xyxy(rc.left, rc.top, rc.right, rc.bottom)


def _read_cached_variant_bool(el_addr: int, prop_id: int) -> bool:
    v = VARIANT()
    hr = _vtable_method(
        el_addr, E_GET_CACHED_PROPERTY_VALUE, ctypes.c_long, ctypes.c_int, ctypes.POINTER(VARIANT)
    )(el_addr, prop_id, ctypes.byref(v))
    if hr != 0:
        return False
    try:
        return ((v.data & 0xFFFF) != 0) if v.vt == 11 else bool(v.data)
    finally:
        _oleaut32.VariantClear(ctypes.byref(v))


def _read_runtime_id(el_addr: int) -> tuple[int, ...]:
    psa = ctypes.c_void_p()
    hr = _vtable_method(el_addr, E_GET_RUNTIME_ID, ctypes.c_long, ctypes.POINTER(ctypes.c_void_p))(
        el_addr, ctypes.byref(psa)
    )
    if hr != 0 or not psa.value:
        return ()
    try:
        lb = ctypes.c_long(0)
        ub = ctypes.c_long(-1)
        if _oleaut32.SafeArrayGetLBound(psa.value, 1, ctypes.byref(lb)) != 0:
            return ()
        if _oleaut32.SafeArrayGetUBound(psa.value, 1, ctypes.byref(ub)) != 0:
            return ()
        if ub.value < lb.value or (ub.value - lb.value + 1) > 4096:
            return ()
        data = ctypes.c_void_p()
        if _oleaut32.SafeArrayAccessData(psa.value, ctypes.byref(data)) != 0 or not data.value:
            return ()
        try:
            arr = ctypes.cast(data, ctypes.POINTER(ctypes.c_int))
            return tuple(int(arr[i]) for i in range(ub.value - lb.value + 1))
        finally:
            _oleaut32.SafeArrayUnaccessData(psa.value)
    finally:
        _oleaut32.SafeArrayDestroy(psa.value)


def _enum_visible_top_windows() -> list[int]:
    results: list[int] = []
    CB = ctypes.WINFUNCTYPE(ctypes.c_bool, wt.HWND, wt.LPARAM)

    def _cb(hwnd, _lparam):
        if _user32.IsWindowVisible(hwnd):
            results.append(int(hwnd))
        return True

    cb_ref = CB(_cb)
    _user32.EnumWindows(ctypes.cast(cb_ref, ctypes.c_void_p), None)
    return results


def _resolve_scan_hwnd(hwnd: int | None) -> tuple[int, bool]:
    my_pid = os.getpid()
    if hwnd is not None:
        h = int(hwnd)
        if not h or not _user32.IsWindow(h):
            return 0, False
        pid = wt.DWORD(0)
        _user32.GetWindowThreadProcessId(h, ctypes.byref(pid))
        if pid.value == my_pid and not _user32.IsWindowVisible(h):
            return h, False
        return h, True

    fg = int(_user32.GetForegroundWindow() or 0)
    candidate = fg
    if not candidate or _class_name(candidate) in ("Progman", "WorkerW"):
        candidate = 0
        for top_h in _enum_visible_top_windows():
            if _class_name(top_h) in ("Progman", "WorkerW"):
                continue
            pid = wt.DWORD(0)
            _user32.GetWindowThreadProcessId(top_h, ctypes.byref(pid))
            if pid.value == my_pid:
                continue
            candidate = top_h
            break
    if not candidate:
        return fg, False
    return candidate, True


class _UiaSession:
    """仅存在于 UIA worker 线程内的 COM 会话。"""

    def __init__(self) -> None:
        _user32.SetThreadDpiAwarenessContext.argtypes = [ctypes.c_void_p]
        _user32.SetThreadDpiAwarenessContext.restype = ctypes.c_void_p
        _user32.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))
        coinit_hr = _ole32.CoInitializeEx(None, COINIT_APARTMENTTHREADED)
        if coinit_hr < 0:
            raise RuntimeError(f"CoInitializeEx(STA) failed: 0x{coinit_hr & 0xFFFFFFFF:08X}")
        uia = ctypes.c_void_p()
        hr = _ole32.CoCreateInstance(
            ctypes.byref(CLSID_CUIAutomation), None, CLSCTX_INPROC_SERVER,
            ctypes.byref(IID_IUIAutomation), ctypes.byref(uia),
        )
        if hr != 0 or not uia.value:
            raise RuntimeError(f"CoCreateInstance CUIAutomation failed: 0x{hr & 0xFFFFFFFF:08X}")
        self.uia = int(uia.value)
        self.cache_req = 0
        self.cond_cv = 0
        try:
            self._init_cache_and_condition()
        except Exception:
            _release(self.uia)
            self.uia = 0
            _ole32.CoUninitialize()
            raise

    def _init_cache_and_condition(self) -> None:
        cr = ctypes.c_void_p()
        hr = _vtable_method(self.uia, S_CREATE_CACHE_REQUEST, ctypes.c_long, ctypes.POINTER(ctypes.c_void_p))(
            self.uia, ctypes.byref(cr)
        )
        if hr != 0 or not cr.value:
            raise RuntimeError("CreateCacheRequest failed")
        self.cache_req = int(cr.value)
        add_prop = _vtable_method(self.cache_req, CR_ADD_PROPERTY, ctypes.c_long, ctypes.c_int)
        for pid in (
            PROP_BOUNDING_RECTANGLE, PROP_NAME, PROP_CONTROL_TYPE, PROP_AUTOMATION_ID,
            PROP_CLASS_NAME, PROP_IS_ENABLED, PROP_IS_OFFSCREEN, PROP_NATIVE_WINDOW_HANDLE,
        ) + tuple(p for p, _ in PATTERN_AVAILABLE_PROPS):
            add_prop(self.cache_req, int(pid))
        _vtable_method(self.cache_req, CR_PUT_TREE_SCOPE, ctypes.c_long, ctypes.c_int)(
            self.cache_req, TREE_SCOPE_SUBTREE
        )
        _vtable_method(self.cache_req, CR_PUT_AUTOMATION_ELEMENT_MODE, ctypes.c_long, ctypes.c_int)(
            self.cache_req, AUTOMATION_ELEMENT_MODE_FULL
        )
        cond = ctypes.c_void_p()
        hr_c = _vtable_method(
            self.uia, S_GET_CONTROL_VIEW_CONDITION, ctypes.c_long, ctypes.POINTER(ctypes.c_void_p)
        )(self.uia, ctypes.byref(cond))
        if hr_c == 0 and cond.value:
            self.cond_cv = int(cond.value)
            _vtable_method(self.cache_req, CR_PUT_TREE_FILTER, ctypes.c_long, ctypes.c_void_p)(
                self.cache_req, self.cond_cv
            )

    def _cached_children(self, el_addr: int) -> list[int]:
        arr = ctypes.c_void_p()
        hr = _vtable_method(el_addr, E_GET_CACHED_CHILDREN, ctypes.c_long, ctypes.POINTER(ctypes.c_void_p))(
            el_addr, ctypes.byref(arr)
        )
        if hr != 0 or not arr.value:
            return []
        try:
            arr_addr = int(arr.value)
            ln = ctypes.c_int(0)
            _vtable_method(arr_addr, 3, ctypes.c_long, ctypes.POINTER(ctypes.c_int))(arr_addr, ctypes.byref(ln))
            get_el = _vtable_method(arr_addr, 4, ctypes.c_long, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p))
            out: list[int] = []
            for i in range(min(max(0, ln.value), 5000)):
                ce = ctypes.c_void_p()
                if get_el(arr_addr, i, ctypes.byref(ce)) == 0 and ce.value:
                    out.append(int(ce.value))
            return out
        finally:
            _release(int(arr.value))

    def _element_from_hwnd_cached(self, hwnd: int) -> int:
        root = ctypes.c_void_p()
        hr = _vtable_method(
            self.uia, S_ELEMENT_FROM_HANDLE_BUILD_CACHE, ctypes.c_long,
            wt.HWND, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
        )(self.uia, int(hwnd), self.cache_req, ctypes.byref(root))
        if hr != 0 or not root.value:
            return 0
        return int(root.value)

    def scan(self, hwnd: int, max_nodes: int, max_depth: int, timeout_s: float) -> list[UIElement]:
        root_addr = self._element_from_hwnd_cached(hwnd)
        if not root_addr:
            return []
        t_start = time.perf_counter()
        budget_s = max(0.05, float(timeout_s) * 0.85)
        max_nodes = max(1, int(max_nodes))
        max_depth = max(0, int(max_depth))
        results: list[UIElement] = []
        stack: list[tuple[int, int, tuple[str, ...]]] = [(root_addr, 0, ())]
        try:
            while stack:
                if len(results) >= max_nodes:
                    break
                if time.perf_counter() - t_start > budget_s:
                    break
                ep, depth, chain = stack.pop()
                try:
                    if depth > max_depth:
                        continue
                    bbox = _read_cached_rect(ep)
                    name = _read_bstr_prop(ep, E_CACHED_NAME)
                    aid = _read_bstr_prop(ep, E_CACHED_AUTOMATION_ID)
                    if bbox.w > 0 and bbox.h > 0:
                        ct_id = _read_cached_int(ep, E_CACHED_CONTROL_TYPE)
                        is_en = _read_cached_bool(ep, E_CACHED_IS_ENABLED)
                        is_off = _read_cached_bool(ep, E_CACHED_IS_OFFSCREEN)
                        el_hwnd = _read_cached_hwnd(ep)
                        cls = _read_bstr_prop(ep, E_CACHED_CLASS_NAME)
                        pats = tuple(pn for pp, pn in PATTERN_AVAILABLE_PROPS if _read_cached_variant_bool(ep, pp))
                        rid = _read_runtime_id(ep)
                        results.append(
                            UIElement(
                                index=len(results) + 1,
                                name=name or "",
                                control_type=CONTROL_TYPE_MAP.get(ct_id, str(ct_id)),
                                bbox=bbox,
                                automation_id=aid or "",
                                class_name=cls or "",
                                is_enabled=is_en,
                                is_offscreen=is_off,
                                hwnd=int(el_hwnd or (hwnd if depth == 0 else 0)),
                                runtime_id=rid,
                                parent_chain=tuple(chain),
                                patterns=pats,
                            )
                        )
                    label = (name or "").strip() or (aid or "").strip()
                    next_chain = (chain + (label,))[-4:] if label else chain
                    if depth < max_depth:
                        children = self._cached_children(ep)
                        for cp in reversed(children):
                            stack.append((cp, depth + 1, next_chain))
                finally:
                    _release(ep)
        finally:
            while stack:
                _release(stack.pop()[0])
        return results

    def focused_name(self) -> str:
        foc = ctypes.c_void_p()
        hr = _vtable_method(self.uia, S_GET_FOCUSED_ELEMENT, ctypes.c_long, ctypes.POINTER(ctypes.c_void_p))(
            self.uia, ctypes.byref(foc)
        )
        if hr == 0 and foc.value:
            try:
                return _read_bstr_prop(int(foc.value), E_CURRENT_NAME)
            finally:
                _release(int(foc.value))
        return ""

    def find_live_element(self, target: UIElement, hwnd_hint: int = 0, timeout_s: float = 2.0) -> int:
        t_start = time.perf_counter()
        anchor = int(target.hwnd or hwnd_hint or 0)
        root_hwnd = (int(_user32.GetAncestor(anchor, GA_ROOT) or 0) or anchor) if anchor else 0
        if not root_hwnd:
            return 0
        root_addr = self._element_from_hwnd_cached(root_hwnd)
        if not root_addr:
            return 0
        want_rtid = tuple(target.runtime_id or ())
        want_aid = (target.automation_id or "").strip()
        want_name = (target.name or "").strip()
        want_box = target.bbox

        best_score = 0.0
        best_ptr = 0
        stack: list[int] = [root_addr]
        try:
            while stack and time.perf_counter() - t_start < max(0.05, timeout_s * 0.7):
                ep = stack.pop()
                try:
                    box = _read_cached_rect(ep)
                    score = 0.0
                    matched_rtid = False
                    if want_rtid:
                        rid = _read_runtime_id(ep)
                        if rid and rid == want_rtid:
                            score += 200.0
                            matched_rtid = True
                    aid = _read_bstr_prop(ep, E_CACHED_AUTOMATION_ID).strip()
                    nm = _read_bstr_prop(ep, E_CACHED_NAME).strip()
                    if want_aid and aid == want_aid:
                        score += 60.0
                    if want_name and nm == want_name:
                        score += 25.0
                    iou = box.iou(want_box) if box.w > 0 and box.h > 0 else 0.0
                    if iou > 0.5:
                        score += 40.0 + 20.0 * iou
                    elif box.contains(want_box.cx, want_box.cy):
                        score += 30.0

                    has_identity = (
                        matched_rtid
                        or bool(want_aid and aid == want_aid and (iou > 0.2 or box.contains(want_box.cx, want_box.cy)))
                        or (bool(want_name) and nm == want_name and iou > 0.5)
                        or (not want_aid and not want_name and iou > 0.65)
                    )
                    if score > best_score and has_identity and box.w > 0:
                        if best_ptr:
                            _release(best_ptr)
                        best_ptr = ep
                        best_score = score
                        ep = 0

                    for cp in reversed(self._cached_children(ep)) if ep else []:
                        stack.append(cp)
                finally:
                    _release(ep)
        except Exception:
            if best_ptr:
                _release(best_ptr)
            best_ptr = 0
            raise
        finally:
            while stack:
                _release(stack.pop())
        return best_ptr

    def _get_pattern(self, el_addr: int, pattern_id: int, iid: GUID) -> int:
        pat = ctypes.c_void_p()
        hr = _vtable_method(
            el_addr, E_GET_CURRENT_PATTERN_AS, ctypes.c_long,
            ctypes.c_int, ctypes.POINTER(GUID), ctypes.POINTER(ctypes.c_void_p),
        )(el_addr, int(pattern_id), ctypes.byref(iid), ctypes.byref(pat))
        if hr != 0 or not pat.value:
            return 0
        return int(pat.value)

    def read_value(self, target: UIElement, hwnd_hint: int = 0, timeout_s: float = 2.0) -> Optional[str]:
        """在 worker 线程内读取目标元素 ValuePattern.CurrentValue 文本，失败返回 None。"""
        el_addr = self.find_live_element(target, hwnd_hint, min(timeout_s * 0.6, 1.8))
        if not el_addr:
            return None
        try:
            pat_addr = self._get_pattern(el_addr, PATTERN_VALUE_ID, IID_IUIAutomationValuePattern)
            if not pat_addr:
                return None
            try:
                bstr = ctypes.c_void_p()
                hr = _vtable_method(pat_addr, 4, ctypes.c_long, ctypes.POINTER(ctypes.c_void_p))(
                    pat_addr, ctypes.byref(bstr)
                )
                if hr != 0:
                    return None
                if not bstr.value:
                    return ""
                try:
                    n = _oleaut32.SysStringLen(bstr.value)
                    return ctypes.wstring_at(bstr.value, n) if n else ""
                finally:
                    _oleaut32.SysFreeString(bstr.value)
            finally:
                _release(pat_addr)
        finally:
            _release(el_addr)

    def invoke_or_set(
        self, target: UIElement, use_value: bool, text: str, hwnd_hint: int = 0, timeout_s: float = 2.5
    ) -> tuple[bool, bool, str]:
        el_addr = self.find_live_element(target, hwnd_hint, min(timeout_s * 0.6, 1.8))
        if not el_addr:
            return False, False, "element_not_found (strict identity match required)"

        try:
            if use_value:
                pat_addr = self._get_pattern(el_addr, PATTERN_VALUE_ID, IID_IUIAutomationValuePattern)
                if not pat_addr:
                    return False, False, "found_pattern=False ValuePattern unsupported"
                try:
                    readonly = wt.BOOL(False)
                    hr_ro = _vtable_method(pat_addr, 5, ctypes.c_long, ctypes.POINTER(wt.BOOL))(
                        pat_addr, ctypes.byref(readonly)
                    )
                    if hr_ro == 0 and readonly.value:
                        return False, True, "ValuePattern is read-only"
                    bstr = _oleaut32.SysAllocString(str(text or ""))
                    if not bstr:
                        return False, True, "SysAllocString failed"
                    try:
                        hr_s = _vtable_method(pat_addr, 3, ctypes.c_long, ctypes.c_void_p)(pat_addr, bstr)
                    finally:
                        _oleaut32.SysFreeString(bstr)
                    if hr_s != 0:
                        return False, True, f"SetValue hr=0x{hr_s & 0xFFFFFFFF:08X}"
                    return True, True, "ValuePattern.SetValue ok"
                finally:
                    _release(pat_addr)
            else:
                # 动作模式级联：Invoke（按钮）→ SelectionItem.Select（TabItem/列表项）→ Toggle（开关/复选框）
                # 解决 Electron/Chromium 侧边栏 TabItem 仅暴露 SelectionItemPattern 时无法激活的问题。
                pat_addr = self._get_pattern(el_addr, PATTERN_INVOKE_ID, IID_IUIAutomationInvokePattern)
                if pat_addr:
                    try:
                        hr_i = _vtable_method(pat_addr, 3, ctypes.c_long)(pat_addr)
                        if hr_i != 0:
                            return False, True, f"Invoke hr=0x{hr_i & 0xFFFFFFFF:08X}"
                        return True, True, "InvokePattern.Invoke ok"
                    finally:
                        _release(pat_addr)
                pat_sel = self._get_pattern(el_addr, PATTERN_SELECTION_ITEM_ID, IID_IUIAutomationSelectionItemPattern)
                if pat_sel:
                    try:
                        hr_s = _vtable_method(pat_sel, 3, ctypes.c_long)(pat_sel)
                        if hr_s != 0:
                            return False, True, f"SelectionItem.Select hr=0x{hr_s & 0xFFFFFFFF:08X}"
                        return True, True, "SelectionItemPattern.Select ok"
                    finally:
                        _release(pat_sel)
                pat_tg = self._get_pattern(el_addr, PATTERN_TOGGLE_ID, IID_IUIAutomationTogglePattern)
                if pat_tg:
                    try:
                        hr_t = _vtable_method(pat_tg, 3, ctypes.c_long)(pat_tg)
                        if hr_t != 0:
                            return False, True, f"Toggle hr=0x{hr_t & 0xFFFFFFFF:08X}"
                        return True, True, "TogglePattern.Toggle ok"
                    finally:
                        _release(pat_tg)
                return False, False, "found_pattern=False (Invoke/SelectionItem/Toggle all unsupported)"
        finally:
            _release(el_addr)


class _UiaWorker:
    """专属 STA 线程 + 串行任务队列。超时退役后跳过所有未执行队列任务并退出清理。"""

    def __init__(self) -> None:
        self.tasks: queue.Queue = queue.Queue()
        self.init_error: BaseException | None = None
        self.retired = False
        self.thread = threading.Thread(target=self._run, name="neurocu-uia-worker", daemon=True)
        self.thread.start()

    def retire(self) -> None:
        self.retired = True
        self.tasks.put(None)

    def _run(self) -> None:
        session: _UiaSession | None = None
        try:
            try:
                session = _UiaSession()
            except BaseException as exc:  # noqa: BLE001
                self.init_error = exc

            while True:
                item = self.tasks.get()
                if item is None:
                    break
                if self.retired:
                    continue  # 已超时退役：绝不执行迟到任务，防止超时后副作用
                fn, res_q = item
                if session is None:
                    res_q.put((False, RuntimeError(f"UIA session init failed: {self.init_error}")))
                    continue
                try:
                    val = fn(session)
                    res_q.put((True, val))
                except BaseException as exc:  # noqa: BLE001
                    res_q.put((False, exc))
        finally:
            if session is not None:
                if session.cache_req:
                    _release(session.cache_req)
                if session.cond_cv:
                    _release(session.cond_cv)
                _release(session.uia)
            _ole32.CoUninitialize()


class UIAProprioceptor:
    """UIA 本体感觉扫描器（默认纯 ctypes COM + 独立 STA 线程 + 硬超时）。"""

    def __init__(
        self,
        *,
        model_select_failure_threshold: int = 3,
        restart_callback: Optional[Callable[[int], Any]] = None,
        allow_client_restart: bool = False,
    ) -> None:
        _ensure_dpi_awareness()
        self._worker_lock = threading.Lock()
        self._worker: _UiaWorker | None = None
        self.active_hwnd = 0
        self.last_scan_ms = 0.0
        self.last_timed_out = False
        self.last_error = ""
        # 模型选择/标签回读连续失败计数：达到阈值后通过回调（或显式 allow_client_restart）重启对应客户端。
        self.model_select_failure_threshold = max(1, int(model_select_failure_threshold))
        self.restart_callback = restart_callback
        self.allow_client_restart = bool(allow_client_restart)
        self.consecutive_model_failures = 0
        self.last_model_select: dict[str, Any] = {}

    def _ensure_worker_locked(self) -> _UiaWorker:
        if self._worker is None:
            self._worker = _UiaWorker()
        return self._worker

    def _submit(self, fn: Callable[[_UiaSession], Any], timeout_s: float) -> Any:
        res_q: queue.Queue = queue.Queue(maxsize=1)
        with self._worker_lock:
            w = self._ensure_worker_locked()
            w.tasks.put((fn, res_q))
        try:
            ok, payload = res_q.get(timeout=max(0.05, float(timeout_s)))
        except queue.Empty:
            with self._worker_lock:
                w.retired = True
                if self._worker is w:
                    self._worker = None
            w.retire()
            raise TimeoutError("UIA worker hard timeout")
        if not ok:
            if w.init_error is not None:
                with self._worker_lock:
                    w.retired = True
                    if self._worker is w:
                        self._worker = None
                w.retire()
            raise payload
        return payload

    def scan(
        self,
        hwnd: int | None = None,
        max_nodes: int = 1000,
        max_depth: int = 12,
        timeout_s: float = 4.0,
    ) -> tuple[list[UIElement], int]:
        t0 = time.perf_counter()
        target_hwnd, ok = _resolve_scan_hwnd(hwnd)
        self.active_hwnd = target_hwnd
        if not ok or not target_hwnd:
            self.last_scan_ms = (time.perf_counter() - t0) * 1000.0
            self.last_timed_out = False
            return [], target_hwnd
        try:
            elements = self._submit(
                lambda s: s.scan(target_hwnd, int(max_nodes), int(max_depth), float(timeout_s)),
                timeout_s=float(timeout_s),
            )
            self.last_timed_out = False
            self.last_error = ""
            return elements, target_hwnd
        except TimeoutError:
            self.last_timed_out = True
            self.last_error = "scan_hard_timeout"
            return [], target_hwnd
        except Exception as exc:  # noqa: BLE001
            self.last_error = f"{type(exc).__name__}: {exc}"
            return [], target_hwnd
        finally:
            self.last_scan_ms = (time.perf_counter() - t0) * 1000.0

    def foreground_info(self) -> dict[str, Any]:
        fg = int(_user32.GetForegroundWindow() or 0)
        title = _window_text(fg)
        pid = wt.DWORD(0)
        _user32.GetWindowThreadProcessId(fg, ctypes.byref(pid)) if fg else None
        rc = RECT()
        if fg:
            _user32.GetWindowRect(fg, ctypes.byref(rc))
        bbox = BBox.from_xyxy(rc.left, rc.top, rc.right, rc.bottom) if fg else BBox(0, 0, 0, 0)
        _user32.SetThreadDpiAwarenessContext.argtypes = [ctypes.c_void_p]
        _user32.SetThreadDpiAwarenessContext.restype = ctypes.c_void_p
        old_ctx = _user32.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))
        try:
            pt = wt.POINT()
            _user32.GetCursorPos(ctypes.byref(pt))
        finally:
            _user32.SetThreadDpiAwarenessContext(ctypes.c_void_p(old_ctx))
        dpi = 0
        try:
            dpi = int(_user32.GetDpiForWindow(fg)) if fg else 0
            if not dpi:
                dpi = int(_user32.GetDpiForSystem())
        except Exception:
            dpi = 96
        focused_name = ""
        try:
            focused_name = str(self._submit(lambda s: s.focused_name(), timeout_s=1.5) or "")
        except Exception:
            focused_name = ""
        return {
            "hwnd": fg,
            "title": title,
            "pid": int(pid.value),
            "rect": bbox.to_list(),
            "cursor": (int(pt.x), int(pt.y)),
            "focused_name": focused_name,
            "dpi_scale": float(dpi) / 96.0 if dpi else 1.0,
        }

    def invoke_control(
        self,
        target: UIElement,
        use_value: bool = False,
        text: str = "",
        hwnd_hint: int = 0,
        timeout_s: float = 3.0,
    ) -> tuple[bool, bool, str]:
        try:
            return self._submit(
                lambda s: s.invoke_or_set(target, bool(use_value), str(text), int(hwnd_hint or 0), float(timeout_s)),
                timeout_s=float(timeout_s),
            )
        except TimeoutError:
            return False, True, "uia_invoke_timeout"
        except Exception as exc:  # noqa: BLE001
            return False, False, f"{type(exc).__name__}: {exc}"

    def read_value(self, target: UIElement, hwnd_hint: int = 0, timeout_s: float = 2.5) -> Optional[str]:
        """读取目标 UIA 元素当前 ValuePattern.CurrentValue（用于追加前读原值与写后回读校验）。"""
        try:
            return self._submit(
                lambda s: s.read_value(target, int(hwnd_hint or 0), float(timeout_s)),
                timeout_s=float(timeout_s) + 0.5,
            )
        except Exception:  # noqa: BLE001
            return None

    # ---------------------------------------------------------------- 模型选择 / 标签回读闭环

    @staticmethod
    def find_label(
        elements: Any,
        label: str,
        *,
        control_types: Optional[tuple[str, ...]] = None,
    ) -> Optional[UIElement]:
        """在 UIA 元素列表中定位可见且可用的标签/自动化 ID（大小写与空白归一化）。"""
        want = " ".join(str(label or "").split()).casefold()
        if not want:
            return None
        fallback: Optional[UIElement] = None
        for el in elements or []:
            if el is None:
                continue
            if control_types and str(getattr(el, "control_type", "") or "") not in control_types:
                continue
            vals = (
                " ".join(str(getattr(el, "name", "") or "").split()).casefold(),
                " ".join(str(getattr(el, "automation_id", "") or "").split()).casefold(),
            )
            matched = False
            for v in vals:
                if not v:
                    continue
                if v == want:
                    matched = True
                    break
                if v.startswith(want) and len(v) > len(want) and not v[len(want)].isalnum():
                    matched = True
                    break
            if not matched:
                continue
            if bool(getattr(el, "is_enabled", True)) and not bool(getattr(el, "is_offscreen", False)):
                return el
            if fallback is None:
                fallback = el
        return fallback

    def verify_label(
        self,
        label: str,
        hwnd: Optional[int] = None,
        *,
        timeout_s: float = 2.0,
        control_types: Optional[tuple[str, ...]] = None,
    ) -> bool:
        """带硬超时保护的 UIA 标签回读校验（用于选择模型前后确认标签真实存在）。"""
        try:
            els, target_hwnd = self.scan(hwnd=hwnd, max_nodes=2000, timeout_s=float(timeout_s))
        except Exception:  # noqa: BLE001
            return False
        if self.last_timed_out:
            return False
        el = self.find_label(els, label, control_types=control_types)
        if el is None:
            return False
        if "Value" in tuple(getattr(el, "patterns", ()) or ()):
            val = self.read_value(el, hwnd_hint=int(target_hwnd or 0), timeout_s=min(float(timeout_s), 1.5))
            if isinstance(val, str) and val:
                want = " ".join(str(label).split()).casefold()
                got = " ".join(val.split()).casefold()
                return want in got
        return True

    def _activate_label_element(
        self, el: UIElement, target_hwnd: int, timeout_s: float, click_fn: Optional[Callable[[Any], Any]]
    ) -> tuple[bool, str]:
        if click_fn is not None:
            try:
                res = click_fn(el)
                return bool(res is not False), "click_fn"
            except Exception as exc:  # noqa: BLE001
                return False, f"click_fn:{type(exc).__name__}: {exc}"
        ok, found, msg = self.invoke_control(
            el, use_value=False, hwnd_hint=int(target_hwnd or 0), timeout_s=float(timeout_s)
        )
        return bool(ok and found), str(msg)

    def select_model(
        self,
        model_label: str,
        hwnd: Optional[int] = None,
        *,
        selector_label: str = "Select model",
        timeout_s: float = 3.0,
        readback_timeout_s: float = 3.0,
        click_fn: Optional[Callable[[Any], Any]] = None,
        restart_callback: Optional[Callable[[int], Any]] = None,
    ) -> dict[str, Any]:
        """选择模型并强制 UIA 回读标签校验；扫描带硬超时，连续失败达阈值重启对应客户端。

        流程：
        1. 超时保护扫描 UIA 树，定位 selector_label（如 "Select model"）并激活下拉；
        2. 限时轮询定位 model_label 选项并激活；
        3. 激活后必须重新扫描 UIA 树（绝不复用点击前快照）确认 model_label 标签存在；
        4. 任一步失败累计 consecutive_model_failures，达到阈值后调用 restart_callback(hwnd)
           （或显式 allow_client_restart=True 时内置按 PID 重启），重启成功后计数清零。
        """
        want_model = str(model_label or "").strip()
        if not want_model:
            raise ValueError("model_label must be non-empty")
        want_selector = str(selector_label or "").strip()
        t0 = time.perf_counter()
        attempts: list[dict[str, Any]] = []
        target_hwnd = int(hwnd or 0)

        def _finish(ok: bool, reason: str, *, verified: bool = False) -> dict[str, Any]:
            restarted = False
            restart_attempted = False
            if ok:
                self.consecutive_model_failures = 0
            else:
                self.consecutive_model_failures += 1
                if self.consecutive_model_failures >= self.model_select_failure_threshold:
                    restart_attempted = True
                    cb = restart_callback or self.restart_callback
                    try:
                        if cb is not None:
                            restarted = cb(int(target_hwnd or 0)) is not False
                        elif self.allow_client_restart and target_hwnd:
                            from neurocu.process_launch import restart_client_for_hwnd
                            restarted = bool(restart_client_for_hwnd(int(target_hwnd)))
                    except Exception:  # noqa: BLE001
                        restarted = False
                    if restarted:
                        self.consecutive_model_failures = 0
            out = {
                "ok": bool(ok),
                "verified": bool(verified),
                "model": want_model,
                "reason": reason,
                "info": reason,
                "restarted": bool(restarted),
                "restart_attempted": bool(restart_attempted),
                "consecutive_failures": int(self.consecutive_model_failures),
                "attempts": attempts,
                "hwnd": int(target_hwnd or 0),
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }
            self.last_model_select = out
            return out

        try:
            els, scanned_hwnd = self.scan(hwnd=hwnd, max_nodes=2000, timeout_s=float(timeout_s))
            target_hwnd = int(scanned_hwnd or target_hwnd or 0)
        except Exception as exc:  # noqa: BLE001
            attempts.append({"step": "initial_scan", "error": f"{type(exc).__name__}: {exc}"})
            return _finish(False, "uia_scan_exception")
        attempts.append({"step": "initial_scan", "count": len(els or []), "timed_out": bool(self.last_timed_out)})
        if self.last_timed_out:
            return _finish(False, "uia_scan_timeout")

        selector = self.find_label(els, want_selector) if want_selector else None
        if selector is not None:
            ok_sel, msg_sel = self._activate_label_element(
                selector, target_hwnd, float(timeout_s), click_fn
            )
            attempts.append({"step": "open_selector", "dispatched": ok_sel, "detail": msg_sel[:120]})
            if not ok_sel:
                return _finish(False, "selector_invoke_failed")

            option = None
            deadline = time.perf_counter() + max(0.05, float(timeout_s))
            while True:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    break
                els_opt, scanned_hwnd = self.scan(
                    hwnd=int(target_hwnd or 0) or None,
                    max_nodes=2000,
                    timeout_s=max(0.05, min(float(timeout_s), remaining)),
                )
                if scanned_hwnd:
                    target_hwnd = int(scanned_hwnd)
                if not self.last_timed_out:
                    option = self.find_label(els_opt, want_model)
                    if option is not None:
                        break
                time.sleep(min(0.05, max(0.0, deadline - time.perf_counter())))
            attempts.append({"step": "find_model_option", "found": option is not None})
            if option is None:
                return _finish(False, "model_option_not_found")

            ok_opt, msg_opt = self._activate_label_element(
                option, target_hwnd, float(timeout_s), click_fn
            )
            attempts.append({"step": "invoke_model_option", "dispatched": ok_opt, "detail": msg_opt[:120]})
            if not ok_opt:
                return _finish(False, "model_option_invoke_failed")
        else:
            # 无下拉触发器但已出现目标模型标签：仍必须做一次独立的新扫描回读确认，绝不盲报成功。
            if self.find_label(els, want_model) is None:
                return _finish(
                    False, "selector_not_found" if want_selector else "model_label_not_found"
                )
            if self.verify_label(
                want_model, hwnd=int(target_hwnd or 0) or hwnd, timeout_s=float(readback_timeout_s)
            ):
                attempts.append({"step": "already_selected_readback", "verified": True})
                return _finish(True, "already_selected_verified", verified=True)
            return _finish(False, "model_label_readback_failed")

        # 强制新鲜 UIA 回读校验（绝不使用点击前快照）
        read_deadline = time.perf_counter() + max(0.05, float(readback_timeout_s))
        while True:
            remaining = read_deadline - time.perf_counter()
            if remaining <= 0:
                break
            els_rb, scanned_hwnd = self.scan(
                hwnd=int(target_hwnd or 0) or None,
                max_nodes=2000,
                timeout_s=max(0.05, min(float(timeout_s), remaining)),
            )
            if scanned_hwnd:
                target_hwnd = int(scanned_hwnd)
            found_rb = False if self.last_timed_out else (self.find_label(els_rb, want_model) is not None)
            attempts.append({"step": "readback_scan", "found": bool(found_rb)})
            if found_rb:
                return _finish(True, "model_label_readback_verified", verified=True)
            time.sleep(min(0.05, max(0.0, read_deadline - time.perf_counter())))
        return _finish(False, "model_label_readback_timeout")
