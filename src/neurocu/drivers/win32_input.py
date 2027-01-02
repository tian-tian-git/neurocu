# -*- coding: utf-8 -*-
"""Windows 原生键鼠执行驱动（纯 ctypes SendInput，x64 INPUT 大小 40，默认 DryRun 安全）。"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import time

from neurocu.contracts import ActionType, BBox, EvidenceLevel, MotorAction, MotorResult, Point

from neurocu.drivers.base import Driver, action_type_str, coerce_point

_user32 = ctypes.windll.user32
_kernel32 = ctypes.windll.kernel32

_user32.SendInput.argtypes = [wt.UINT, ctypes.c_void_p, ctypes.c_int]
_user32.SendInput.restype = wt.UINT
_user32.MapVirtualKeyW.argtypes = [wt.UINT, wt.UINT]
_user32.MapVirtualKeyW.restype = wt.UINT
_user32.GetSystemMetrics.argtypes = [ctypes.c_int]
_user32.GetSystemMetrics.restype = ctypes.c_int
_user32.GetCursorPos.argtypes = [ctypes.POINTER(wt.POINT)]
_user32.GetCursorPos.restype = wt.BOOL
_user32.WindowFromPoint.argtypes = [wt.POINT]
_user32.WindowFromPoint.restype = wt.HWND
_user32.GetClassNameW.argtypes = [wt.HWND, ctypes.c_wchar_p, ctypes.c_int]
_user32.GetClassNameW.restype = ctypes.c_int
_user32.IsWindow.argtypes = [wt.HWND]
_user32.IsWindow.restype = wt.BOOL
_user32.GetForegroundWindow.argtypes = []
_user32.GetForegroundWindow.restype = wt.HWND
_user32.GetWindowThreadProcessId.argtypes = [wt.HWND, ctypes.POINTER(wt.DWORD)]
_user32.GetWindowThreadProcessId.restype = wt.DWORD
_user32.AttachThreadInput.argtypes = [wt.DWORD, wt.DWORD, wt.BOOL]
_user32.AttachThreadInput.restype = wt.BOOL
_user32.SetForegroundWindow.argtypes = [wt.HWND]
_user32.SetForegroundWindow.restype = wt.BOOL
_user32.BringWindowToTop.argtypes = [wt.HWND]
_user32.BringWindowToTop.restype = wt.BOOL
_user32.SetActiveWindow.argtypes = [wt.HWND]
_user32.SetActiveWindow.restype = wt.HWND
_user32.ShowWindow.argtypes = [wt.HWND, ctypes.c_int]
_user32.ShowWindow.restype = wt.BOOL
_user32.GetAncestor.argtypes = [wt.HWND, wt.UINT]
_user32.GetAncestor.restype = wt.HWND
_kernel32.GetCurrentThreadId.argtypes = []
_kernel32.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
_kernel32.OpenProcess.restype = wt.HANDLE
_kernel32.QueryFullProcessImageNameW.argtypes = [wt.HANDLE, wt.DWORD, wt.LPCWSTR, ctypes.POINTER(wt.DWORD)]
_kernel32.QueryFullProcessImageNameW.restype = wt.BOOL
_kernel32.CloseHandle.argtypes = [wt.HANDLE]
_kernel32.CloseHandle.restype = wt.BOOL
_kernel32.GetCurrentThreadId.restype = wt.DWORD

INPUT_MOUSE = 0
INPUT_KEYBOARD = 1

MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_WHEEL = 0x0800
MOUSEEVENTF_HWHEEL = 0x0100
MOUSEEVENTF_ABSOLUTE = 0x8000
MOUSEEVENTF_VIRTUALDESK = 0x4000

_user32.SetThreadDpiAwarenessContext.argtypes = [ctypes.c_void_p]
_user32.SetThreadDpiAwarenessContext.restype = ctypes.c_void_p

KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_UNICODE = 0x0004
KEYEVENTF_SCANCODE = 0x0008

WHEEL_DELTA = 120
SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79
SW_RESTORE = 9


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wt.LONG),
        ("dy", wt.LONG),
        ("mouseData", wt.DWORD),
        ("dwFlags", wt.DWORD),
        ("time", wt.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wt.WORD),
        ("wScan", wt.WORD),
        ("dwFlags", wt.DWORD),
        ("time", wt.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _INPUTUNION(ctypes.Union):
    _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT)]


class INPUT(ctypes.Structure):
    _fields_ = [("type", wt.DWORD), ("u", _INPUTUNION)]


assert ctypes.sizeof(MOUSEINPUT) == 32, ctypes.sizeof(MOUSEINPUT)
assert ctypes.sizeof(KEYBDINPUT) == 24, ctypes.sizeof(KEYBDINPUT)
assert ctypes.sizeof(INPUT) == 40, ctypes.sizeof(INPUT)


VK_MAP: dict[str, int] = {
    "ctrl": 0x11, "control": 0x11, "lctrl": 0xA2, "rctrl": 0xA3,
    "shift": 0x10, "lshift": 0xA0, "rshift": 0xA1,
    "alt": 0x12, "menu": 0x12, "lalt": 0xA4, "ralt": 0xA5,
    "win": 0x5B, "meta": 0x5B, "super": 0x5B, "cmd": 0x5B, "lwin": 0x5B, "rwin": 0x5C,
    "enter": 0x0D, "return": 0x0D, "esc": 0x1B, "escape": 0x1B,
    "tab": 0x09, "space": 0x20, "backspace": 0x08, "back": 0x08,
    "delete": 0x2E, "del": 0x2E, "insert": 0x2D, "ins": 0x2D,
    "home": 0x24, "end": 0x23, "pageup": 0x21, "pgup": 0x21,
    "pagedown": 0x22, "pgdn": 0x22,
    "up": 0x26, "arrowup": 0x26, "down": 0x28, "arrowdown": 0x28,
    "left": 0x25, "arrowleft": 0x25, "right": 0x27, "arrowright": 0x27,
    "capslock": 0x14, "numlock": 0x90, "scrolllock": 0x91, "printscreen": 0x2C, "pause": 0x13,
    "-": 0xBD, "=": 0xBB, "[": 0xDB, "]": 0xDD, ";": 0xBA,
    "'": 0xDE, ",": 0xBC, ".": 0xBE, "/": 0xBF, "\\": 0xDC, "`": 0xC0,
}
for _i in range(26):
    VK_MAP[chr(ord("a") + _i)] = 0x41 + _i
for _i in range(10):
    VK_MAP[str(_i)] = 0x30 + _i
for _i in range(24):
    VK_MAP[f"f{_i + 1}"] = 0x70 + _i

EXTENDED_VKS = frozenset({
    0x21, 0x22, 0x23, 0x24, 0x2D, 0x2E, 0x25, 0x26, 0x27, 0x28,
    0x2C, 0xA3, 0xA5, 0x5B, 0x5C,
})

PROTECTED_WINDOW_CLASSES = frozenset({
    "WindowsScreenSaver", "LogonUIWindow", "LockScreenClass", "LockScreen",
    "LockAppDesktop", "ConsoleWindowClass", "CASCADIA_HOSTING_WINDOW_CLASS",
})
PROTECTED_PROCESS_NAMES = frozenset({"lockapp.exe", "logonui.exe"})


class FailSafeException(RuntimeError):
    """PyAutoGUI 风格安全角中断异常。"""


def resolve_vk(key_name: str) -> int:
    k = str(key_name or "").strip().lower()
    if k in VK_MAP:
        return VK_MAP[k]
    raise ValueError(f"unknown_key:{key_name}")


def parse_key_sequence(combo: str) -> list[int]:
    raw = str(combo or "").strip()
    if not raw:
        return []
    if raw == "+":
        return [VK_MAP["shift"], VK_MAP["="]]
    parts = [t.strip() for t in raw.split("+")]
    if any(not t for t in parts):
        raise ValueError(f"invalid_key_combo:{combo}")
    return [resolve_vk(t) for t in parts]


def wheel_delta_for(scroll_y: int) -> int:
    return -int(scroll_y) * WHEEL_DELTA


def activate_window(hwnd: int, timeout_s: float = 1.5) -> bool:
    """尽力将指定窗口激活到前台（调用方负责只传自有测试窗口句柄）。"""
    if not hwnd or not _user32.IsWindow(hwnd):
        return False
    hwnd = int(hwnd)
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < max(0.05, timeout_s):
        cur_tid = int(_kernel32.GetCurrentThreadId())
        fg_hwnd = int(_user32.GetForegroundWindow() or 0)
        fg_tid = int(_user32.GetWindowThreadProcessId(fg_hwnd, None)) if fg_hwnd else 0
        tgt_tid = int(_user32.GetWindowThreadProcessId(hwnd, None))
        attached = []
        for other_tid in {fg_tid, tgt_tid} - {0, cur_tid}:
            if _user32.AttachThreadInput(cur_tid, other_tid, True):
                attached.append(other_tid)
        try:
            _user32.ShowWindow(hwnd, SW_RESTORE)
            _user32.BringWindowToTop(hwnd)
            _user32.SetForegroundWindow(hwnd)
            _user32.SetActiveWindow(hwnd)
        finally:
            for tid in attached:
                _user32.AttachThreadInput(cur_tid, tid, False)
        if int(_user32.GetForegroundWindow() or 0) == hwnd:
            return True
        time.sleep(0.06)
    return int(_user32.GetForegroundWindow() or 0) == hwnd


def _mouse_input(dx: int, dy: int, mouse_data: int, flags: int) -> INPUT:
    inp = INPUT()
    inp.type = INPUT_MOUSE
    inp.u.mi = MOUSEINPUT(dx=int(dx), dy=int(dy), mouseData=int(mouse_data) & 0xFFFFFFFF, dwFlags=int(flags), time=0, dwExtraInfo=0)
    return inp


def _key_input(flags: int, wvk: int = 0, wscan: int = 0) -> INPUT:
    inp = INPUT()
    inp.type = INPUT_KEYBOARD
    inp.u.ki = KEYBDINPUT(wVk=int(wvk) & 0xFFFF, wScan=int(wscan) & 0xFFFF, dwFlags=int(flags), time=0, dwExtraInfo=0)
    return inp


class Win32InputDriver(Driver):
    def __init__(
        self,
        allow_real_input: bool = False,
        min_action_gap_ms: int = 120,
        fail_safe_corner: bool = True,
    ) -> None:
        self.allow_real_input = bool(allow_real_input)
        self.min_action_gap_ms = max(0, int(min_action_gap_ms))
        self.fail_safe_corner = bool(fail_safe_corner)
        self.approval_validator = None
        self.history: list[MotorAction] = []
        self._last_real_ms: float = 0.0
        try:
            from neurocu.dpi import ensure_dpi_awareness
            ensure_dpi_awareness()
        except Exception:
            pass

    # ------- 可替换探测/发送辅助（便于无侵入单测与安全审查） -------

    def _get_cursor_pos(self) -> tuple[int, int]:
        old_ctx = _user32.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))
        try:
            pt = wt.POINT()
            _user32.GetCursorPos(ctypes.byref(pt))
            return int(pt.x), int(pt.y)
        finally:
            _user32.SetThreadDpiAwarenessContext(ctypes.c_void_p(old_ctx))

    def _window_from_point(self, x: float, y: float) -> int:
        pt = wt.POINT(int(x), int(y))
        return int(_user32.WindowFromPoint(pt) or 0)

    def _root_hwnd(self, hwnd: int) -> int:
        if not hwnd:
            return 0
        return int(_user32.GetAncestor(wt.HWND(hwnd), 2) or 0) or int(hwnd)

    def _process_basename(self, hwnd: int) -> str:
        if not hwnd:
            return ""
        pid = wt.DWORD(0)
        _user32.GetWindowThreadProcessId(wt.HWND(hwnd), ctypes.byref(pid))
        if not pid.value:
            return ""
        hproc = _kernel32.OpenProcess(0x1000, False, int(pid.value))
        if not hproc:
            return ""
        try:
            buf = ctypes.create_unicode_buffer(1024)
            n = wt.DWORD(1024)
            if _kernel32.QueryFullProcessImageNameW(hproc, 0, buf, ctypes.byref(n)):
                return buf[: n.value].replace("/", "\\").rsplit("\\", 1)[-1].lower()
            return ""
        finally:
            _kernel32.CloseHandle(hproc)

    def _window_class_name(self, hwnd: int) -> str:
        if not hwnd:
            return ""
        buf = ctypes.create_unicode_buffer(256)
        n = _user32.GetClassNameW(hwnd, buf, 256)
        return buf[:n] if n > 0 else ""

    def _send_inputs(self, inputs: list[INPUT]) -> int:
        n = len(inputs)
        if n == 0:
            return 0
        arr = (INPUT * n)(*inputs)
        sent_total = 0
        chunk = 48
        for i in range(0, n, chunk):
            sub = (INPUT * min(chunk, n - i))(*inputs[i : i + chunk])
            sent = int(_user32.SendInput(len(sub), ctypes.cast(sub, ctypes.c_void_p), ctypes.sizeof(INPUT)))
            sent_total += sent
            if sent != len(sub):
                break
            if i + chunk < n:
                time.sleep(0.001)
        return sent_total

    # ------- 安全检查 -------

    def check_click_target(self, x: float, y: float) -> tuple[bool, str]:
        wfp = self._window_from_point(x, y)
        if not wfp:
            return False, "window_from_point_null"
        root_wfp = self._root_hwnd(wfp)
        cls = self._window_class_name(wfp)
        root_cls = self._window_class_name(root_wfp)
        bad_cls = cls if cls in PROTECTED_WINDOW_CLASSES else (root_cls if root_cls in PROTECTED_WINDOW_CLASSES else "")
        if bad_cls:
            return False, f"protected_window_class:{bad_cls}"
        pnames = {self._process_basename(wfp), self._process_basename(root_wfp)}
        if pnames & PROTECTED_PROCESS_NAMES:
            return False, f"protected_process:{sorted(pnames & PROTECTED_PROCESS_NAMES)[0]}"
        return True, "ok"

    def _check_failsafe(self, point: tuple[float, float] | None) -> None:
        if not self.fail_safe_corner:
            return
        if self._get_cursor_pos() == (0, 0):
            raise FailSafeException("fail-safe corner: current cursor at (0,0)")
        if point is not None and int(round(point[0])) == 0 and int(round(point[1])) == 0:
            raise FailSafeException("fail-safe corner: target point at (0,0)")

    def _throttle(self) -> None:
        if self.min_action_gap_ms <= 0:
            return
        now = time.perf_counter() * 1000.0
        gap = now - self._last_real_ms
        if self._last_real_ms > 0 and gap < self.min_action_gap_ms:
            time.sleep((self.min_action_gap_ms - gap) / 1000.0)

    def _absolute_move(self, x: float, y: float) -> bool:
        old_ctx = _user32.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))
        try:
            vx = _user32.GetSystemMetrics(SM_XVIRTUALSCREEN)
            vy = _user32.GetSystemMetrics(SM_YVIRTUALSCREEN)
            vw = max(2, _user32.GetSystemMetrics(SM_CXVIRTUALSCREEN))
            vh = max(2, _user32.GetSystemMetrics(SM_CYVIRTUALSCREEN))
            nx = int(round((float(x) - vx) * 65535.0 / (vw - 1)))
            ny = int(round((float(y) - vy) * 65535.0 / (vh - 1)))
            nx = max(0, min(65535, nx))
            ny = max(0, min(65535, ny))
            flags = MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK
            return self._send_inputs([_mouse_input(nx, ny, 0, flags)]) >= 1
        finally:
            _user32.SetThreadDpiAwarenessContext(ctypes.c_void_p(old_ctx))

    def _mouse_click_batch(self, x: float, y: float, button: str, times: int) -> list[INPUT]:
        down_f, up_f = (MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP) if button == "left" else (MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP)
        batch: list[INPUT] = []
        for i in range(times):
            batch.append(_mouse_input(0, 0, 0, down_f))
            batch.append(_mouse_input(0, 0, 0, up_f))
        return batch

    def _vk_inputs(self, vk: int, keyup: bool = False) -> list[INPUT]:
        scan = int(_user32.MapVirtualKeyW(int(vk), 0))
        flags = KEYEVENTF_KEYUP if keyup else 0
        if scan:
            flags |= KEYEVENTF_SCANCODE
            if vk in EXTENDED_VKS:
                flags |= KEYEVENTF_EXTENDEDKEY
            return [_key_input(flags, wvk=0, wscan=scan)]
        # 扫描码不可得（如 VK_PAUSE）：回退纯虚拟键码发送
        return [_key_input(flags, wvk=int(vk), wscan=0)]

    def _build_press_key_events(self, combo: str) -> tuple[list[int], list[INPUT], list[INPUT]]:
        vks = parse_key_sequence(combo)
        downs: list[INPUT] = []
        ups: list[INPUT] = []
        for vk in vks:
            downs.extend(self._vk_inputs(vk, keyup=False))
        for vk in reversed(vks):
            ups.extend(self._vk_inputs(vk, keyup=True))
        return vks, downs, ups

    def _unicode_inputs(self, text: str) -> list[INPUT]:
        out: list[INPUT] = []
        for ch in str(text or ""):
            code = ord(ch)
            if code > 0xFFFF:
                code -= 0x10000
                hi = 0xD800 + (code >> 10)
                lo = 0xDC00 + (code & 0x3FF)
                for u in (hi, lo):
                    out.append(_key_input(KEYEVENTF_UNICODE, wvk=0, wscan=u))
                    out.append(_key_input(KEYEVENTF_UNICODE | KEYEVENTF_KEYUP, wvk=0, wscan=u))
                continue
            if ch == "\n":
                code = 0x0D
            out.append(_key_input(KEYEVENTF_UNICODE, wvk=0, wscan=code))
            out.append(_key_input(KEYEVENTF_UNICODE | KEYEVENTF_KEYUP, wvk=0, wscan=code))
        return out

    def panic_release(self) -> None:
        """仅供显式调用的手动应急释放 API；正常异常路径绝不自动乱发修饰键 keyup。"""
        try:
            batch: list[INPUT] = []
            for vk in (0x11, 0x10, 0x12, 0x5B):
                batch.extend(self._vk_inputs(vk, keyup=True))
            batch.append(_mouse_input(0, 0, 0, MOUSEEVENTF_LEFTUP))
            batch.append(_mouse_input(0, 0, 0, MOUSEEVENTF_RIGHTUP))
            self._send_inputs(batch)
        except Exception:
            pass

    # ------- 主执行入口 -------

    def execute(self, action: MotorAction, resolved_point: Point | None = None) -> MotorResult:
        t0 = time.perf_counter()
        self.history.append(action)

        guard = self._guard_approval(action, t0)
        if guard is not None:
            return guard

        pt = coerce_point(resolved_point, action)
        at = action_type_str(action)
        elapsed = lambda: (time.perf_counter() - t0) * 1000.0

        if not self.allow_real_input:
            return MotorResult(
                action=action,
                verdict="dry_run",
                evidence_level=EvidenceLevel.L1_DISPATCHED,
                executed_point=pt,
                elapsed_ms=elapsed(),
                detail="dry_run: win32 input not dispatched",
                timestamp_ms=time.time() * 1000.0,
            )

        try:
            self._throttle()

            if at in ("click", "double_click", "right_click"):
                if pt is None:
                    return self._failed(action, pt, elapsed(), "missing_point")
                self._check_failsafe(pt)
                ok_pt, msg = self.check_click_target(pt[0], pt[1])
                if not ok_pt:
                    return self._guarded(action, pt, elapsed(), msg)
                if not self._absolute_move(pt[0], pt[1]):
                    return self._failed(action, pt, elapsed(), "mouse_move_SendInput_failed")
                time.sleep(0.015)
                cur_pos = self._get_cursor_pos()
                if abs(cur_pos[0] - pt[0]) > 5 or abs(cur_pos[1] - pt[1]) > 5:
                    return self._guarded(action, pt, elapsed(), "cursor_not_at_target_after_move")
                ok_pt2, msg2 = self.check_click_target(pt[0], pt[1])
                if not ok_pt2:
                    return self._guarded(action, pt, elapsed(), msg2)
                button = "right" if at == "right_click" else "left"
                times = 2 if at == "double_click" else 1
                n_sent = 0
                up_flag = MOUSEEVENTF_LEFTUP if button == "left" else MOUSEEVENTF_RIGHTUP
                for _ in range(times):
                    batch = self._mouse_click_batch(pt[0], pt[1], button, 1)
                    released = False
                    try:
                        sent_one = self._send_inputs(batch)
                        n_sent += sent_one
                        if sent_one == 2:
                            released = True
                    finally:
                        if not released:
                            try:
                                self._send_inputs([_mouse_input(0, 0, 0, up_flag)])
                            except Exception:
                                pass
                    if times > 1:
                        time.sleep(0.04)
                self._last_real_ms = time.perf_counter() * 1000.0
                expected = 2 * times
                if n_sent < expected:
                    return self._failed(action, pt, elapsed(), f"SendInput partial {n_sent}/{expected}")
                return self._executed(action, pt, elapsed(), f"{at} dispatched L2")

            if at == "move":
                if pt is None:
                    return self._failed(action, None, elapsed(), "missing_point")
                self._check_failsafe(pt)
                if not self._absolute_move(pt[0], pt[1]):
                    return self._failed(action, pt, elapsed(), "mouse_move_SendInput_failed")
                self._last_real_ms = time.perf_counter() * 1000.0
                return self._executed(action, pt, elapsed(), "move dispatched")

            if at == "type_text":
                if not action.text:
                    return self._executed(action, pt, elapsed(), "type_text empty string")
                ev = self._unicode_inputs(action.text)
                sent = self._send_inputs(ev)
                self._last_real_ms = time.perf_counter() * 1000.0
                if sent < len(ev):
                    if sent % 2 == 1 and sent < len(ev):
                        # 奇数插入意味着最后一个字符只按未抬：补发该字符对应 keyup
                        try:
                            self._send_inputs([ev[sent]])
                        except Exception:
                            pass
                    return self._failed(action, pt, elapsed(), f"type_text partial {sent}/{len(ev)}")
                return self._executed(action, pt, elapsed(), f"type_text {len(action.text)} chars")

            if at == "press_key":
                combo = action.text or str(action.meta.get("key") or "")
                try:
                    vks = parse_key_sequence(combo)
                except ValueError as exc:
                    return self._failed(action, pt, elapsed(), str(exc))
                if not vks:
                    return self._failed(action, pt, elapsed(), "empty_key_combo")
                held: list[int] = []
                try:
                    for vk in vks:
                        if self._send_inputs(self._vk_inputs(vk, keyup=False)) < 1:
                            raise RuntimeError(f"key down SendInput failed vk={vk}")
                        held.append(vk)
                    hold_ms = max(0, min(5000, int(action.duration_ms or 10)))
                    time.sleep(hold_ms / 1000.0)
                    ups = [u for vk in reversed(held) for u in self._vk_inputs(vk, keyup=True)]
                    if self._send_inputs(ups) < len(ups):
                        raise RuntimeError(f"key up partial {len(held)}")
                    held.clear()
                finally:
                    if held:
                        rem = [u for vk in reversed(held) for u in self._vk_inputs(vk, keyup=True)]
                        try:
                            self._send_inputs(rem)
                        except Exception:
                            pass
                        held.clear()
                self._last_real_ms = time.perf_counter() * 1000.0
                return self._executed(action, pt, elapsed(), f"press_key {combo!r}")

            if at == "scroll":
                if pt is not None:
                    if not self._absolute_move(pt[0], pt[1]):
                        return self._failed(action, pt, elapsed(), "mouse_move_SendInput_failed")
                    time.sleep(0.01)
                batch: list[INPUT] = []
                if action.scroll_y:
                    batch.append(_mouse_input(0, 0, wheel_delta_for(action.scroll_y), MOUSEEVENTF_WHEEL))
                if action.scroll_x:
                    batch.append(_mouse_input(0, 0, int(action.scroll_x) * WHEEL_DELTA, MOUSEEVENTF_HWHEEL))
                if batch:
                    sent = self._send_inputs(batch)
                    if sent < len(batch):
                        return self._failed(action, pt, elapsed(), "scroll SendInput partial")
                self._last_real_ms = time.perf_counter() * 1000.0
                return self._executed(action, pt, elapsed(), "scroll dispatched")

            if at == "drag":
                if pt is None or action.to_x is None or action.to_y is None:
                    return self._failed(action, pt, elapsed(), "missing_drag_points")
                end_pt = (float(action.to_x), float(action.to_y))
                self._check_failsafe(pt)
                self._check_failsafe(end_pt)
                ok_pt, msg = self.check_click_target(pt[0], pt[1])
                if not ok_pt:
                    return self._guarded(action, pt, elapsed(), msg)
                ok_end, msg_end = self.check_click_target(end_pt[0], end_pt[1])
                if not ok_end:
                    return self._guarded(action, pt, elapsed(), f"drag_end:{msg_end}")
                steps = max(10, min(20, int((action.duration_ms or 150) / 10) or 15))
                total_s = max(0.02, (action.duration_ms or 150) / 1000.0)
                if not self._absolute_move(pt[0], pt[1]):
                    return self._failed(action, pt, elapsed(), "drag_start_move_failed")
                time.sleep(0.01)
                if self._send_inputs([_mouse_input(0, 0, 0, MOUSEEVENTF_LEFTDOWN)]) < 1:
                    return self._failed(action, pt, elapsed(), "drag_leftdown_SendInput_failed")
                up_ok = False
                try:
                    for i in range(1, steps + 1):
                        f = i / float(steps)
                        nx = pt[0] + (end_pt[0] - pt[0]) * f
                        ny = pt[1] + (end_pt[1] - pt[1]) * f
                        if not self._absolute_move(nx, ny):
                            raise RuntimeError("drag_move_SendInput_failed")
                        time.sleep(total_s / steps)
                finally:
                    for _attempt in range(2):
                        try:
                            if self._send_inputs([_mouse_input(0, 0, 0, MOUSEEVENTF_LEFTUP)]) >= 1:
                                up_ok = True
                                break
                        except Exception:
                            pass
                self._last_real_ms = time.perf_counter() * 1000.0
                if not up_ok:
                    return self._failed(action, end_pt, elapsed(), "drag_leftup_SendInput_failed")
                return self._executed(action, end_pt, elapsed(), f"drag {steps} steps")

            if at == "wait":
                req_ms = int(action.duration_ms) if action.duration_ms > 0 else 100
                ms = max(0, min(int(action.timeout_ms or 5000), req_ms))
                time.sleep(ms / 1000.0)
                return MotorResult(
                    action=action, verdict="reflex_executed", evidence_level=EvidenceLevel.L1_DISPATCHED,
                    executed_point=pt, elapsed_ms=elapsed(), detail=f"wait {ms}ms",
                    timestamp_ms=time.time() * 1000.0,
                )

            return self._failed(action, pt, elapsed(), f"unsupported_action_type:{at}")
        except FailSafeException:
            raise
        except Exception as exc:  # noqa: BLE001
            return self._failed(action, pt, elapsed(), f"{type(exc).__name__}: {exc}")

    @staticmethod
    def _executed(action: MotorAction, pt, elapsed_ms: float, detail: str) -> MotorResult:
        return MotorResult(
            action=action, verdict="reflex_executed", evidence_level=EvidenceLevel.L2_OS_ACK,
            executed_point=pt, elapsed_ms=round(elapsed_ms, 3), detail=detail,
            timestamp_ms=time.time() * 1000.0,
        )

    @staticmethod
    def _failed(action: MotorAction, pt, elapsed_ms: float, detail: str) -> MotorResult:
        return MotorResult(
            action=action, verdict="failed", evidence_level=EvidenceLevel.L0_NONE,
            executed_point=pt, elapsed_ms=round(elapsed_ms, 3), detail=detail,
            timestamp_ms=time.time() * 1000.0,
        )

    @staticmethod
    def _guarded(action: MotorAction, pt, elapsed_ms: float, detail: str) -> MotorResult:
        return MotorResult(
            action=action, verdict="blocked_by_guard", evidence_level=EvidenceLevel.L0_NONE,
            executed_point=pt, elapsed_ms=round(elapsed_ms, 3), detail=detail,
            timestamp_ms=time.time() * 1000.0,
        )
