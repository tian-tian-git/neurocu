# -*- coding: utf-8 -*-
"""AdaptiveInputDriver：多通道自适应文本写入与点击驱动（写后验证、失败自动降级）。

背景结论（监工真机实测）：
1. UIA ValuePattern.SetValue 在记事本等原生/支持 Value 的控件上速度快且稳定（须回读验证）；
2. 点击后盲打 type_text 可能把光标放在文首导致「追加变前缀插入」——追加必须精确末尾语义；
3. Electron contenteditable / UIA Value 不适用且硬件键盘被环境吞掉时，向目标渲染 HWND 逐字
   PostMessage WM_CHAR 可可靠输入（必须聚焦 + 先 set_selection 到目标选区，且过滤换行防误发送）；
4. 硬件 SendInput 不同环境差异大（默认 enable_hardware_fallback=False 关闭），所有通道必须
   执行后验证，绝不把未验证的盲发标为成功。

安全默认：
- allow_real_input=False（DryRun 只返回动作计划，零真实调用）；
- 真发必须 allow_real_input=True 且 main_hwnd 窗口标题匹配 allowed_title_prefixes 白名单，
  否则抛 PermissionError（FailSafe 零动作）；
- 非空文本 replace 必须经 text_guard 检查且 confirm_overwrite=True，否则被 text_guard 拦截 0 动作。
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import json
import math
import time
from typing import Any, Callable, Optional

from neurocu.contracts import ActionType, EvidenceLevel, MotorAction, MotorResult, Point
from neurocu.drivers.base import Driver, coerce_point
from neurocu.drivers.win32_input import Win32InputDriver
from neurocu.proprio.uia_win import UIAProprioceptor
from neurocu.text_guard import EditIntent, TextBoxState, TextEditGuard

_u32 = ctypes.windll.user32

WM_KEYDOWN = 0x0100
WM_KEYUP = 0x0101
WM_CHAR = 0x0102
WM_MOUSEMOVE = 0x0200
WM_LBUTTONDOWN = 0x0201
WM_LBUTTONUP = 0x0202
MK_LBUTTON = 0x0001
BM_CLICK = 0x00F5
EM_SETSEL = 0x00B1
WM_GETTEXT = 0x000D
WM_GETTEXTLENGTH = 0x000E
VK_RETURN = 0x0D
VK_CONTROL = 0x11
VK_BACK = 0x08
VK_A = 0x41

_PLACEHOLDER_HINTS = (
    "今天帮你做些什么",
    "添加上下文",
    "请输入",
    "在这里输入",
    "输入消息",
    "有什么可以帮",
    "ask anything",
    "type a message",
)

_u32.GetWindowTextW.argtypes = [wt.HWND, wt.LPCWSTR, ctypes.c_int]
_u32.GetWindowTextW.restype = ctypes.c_int
_u32.GetClassNameW.argtypes = [wt.HWND, wt.LPCWSTR, ctypes.c_int]
_u32.GetClassNameW.restype = ctypes.c_int
_u32.IsWindow.argtypes = [wt.HWND]
_u32.IsWindow.restype = wt.BOOL
_u32.PostMessageW.argtypes = [wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM]
_u32.PostMessageW.restype = wt.BOOL
_u32.SendMessageW.argtypes = [wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM]
_u32.SendMessageW.restype = wt.LPARAM
_u32.ClientToScreen.argtypes = [wt.HWND, ctypes.c_void_p]
_u32.ClientToScreen.restype = wt.BOOL
_u32.ScreenToClient.argtypes = [wt.HWND, ctypes.c_void_p]
_u32.ScreenToClient.restype = wt.BOOL
_u32.GetClientRect.argtypes = [wt.HWND, ctypes.c_void_p]
_u32.GetClientRect.restype = wt.BOOL
_u32.AttachThreadInput.argtypes = [wt.DWORD, wt.DWORD, wt.BOOL]
_u32.AttachThreadInput.restype = wt.BOOL
_u32.SetFocus.argtypes = [wt.HWND]
_u32.SetFocus.restype = wt.HWND
_u32.GetWindowThreadProcessId.argtypes = [wt.HWND, ctypes.POINTER(wt.DWORD)]
_u32.GetWindowThreadProcessId.restype = wt.DWORD
_u32.GetAncestor.argtypes = [wt.HWND, wt.UINT]
_u32.GetAncestor.restype = wt.HWND
_u32.ShowWindow.argtypes = [wt.HWND, ctypes.c_int]
_u32.SetForegroundWindow.argtypes = [wt.HWND]
_u32.SetActiveWindow.argtypes = [wt.HWND]
_u32.IsWindowVisible.argtypes = [wt.HWND]
_u32.GetWindowRect.argtypes = [wt.HWND, ctypes.c_void_p]


def _norm_lines(s: str) -> str:
    # Chromium/Electron contenteditable 常在正文两侧注入 BOM(ZWNBSP)/零宽空格，回读比对需剥离。
    return (
        str(s or "").replace("\r\n", "\n").replace("\r", "\n")
        .replace("\ufeff", "").replace("\u200b", "")
    )


def _collapse_ws(s: str) -> str:
    return " ".join(_norm_lines(s).split())


def _text_matches_prompt(cur: Optional[str], expected: str) -> bool:
    if cur is None:
        return False
    if _norm_lines(cur) == _norm_lines(expected):
        return True
    # chat_mode 下 text_guard 会把换行替换为空格，允许空白折叠后相等
    return _collapse_ws(cur) == _collapse_ws(expected)


def _is_placeholder_text(text: Optional[str]) -> bool:
    """识别 Electron contenteditable 把占位符通过 UIA Value 暴露出来的伪信号（如 '\\ufeff\\n今天帮你做些什么...'）。"""
    if not text or not isinstance(text, str):
        return False
    t = text.strip("\x00")
    low = t.lower()
    has_bom = t.startswith("\ufeff")
    has_hint = any(h.lower() in low for h in _PLACEHOLDER_HINTS)
    # 双重条件（BOM 前缀 + 提示语特征）防误判真实用户输入
    return bool(has_bom and has_hint)


def make_client_lparam(x: int, y: int) -> int:
    """标准 Win32 MAKELPARAM(x, y)（16 位有符号坐标低 16 位有效位）。"""
    return ((int(y) & 0xFFFF) << 16) | (int(x) & 0xFFFF)


def _finite_xy(x: Any, y: Any) -> bool:
    """坐标是否可转有限浮点（防 NaN/Inf/非数字进入 int(round(...)) 抛出未捕获异常）。"""
    try:
        return math.isfinite(float(x)) and math.isfinite(float(y))
    except (TypeError, ValueError):
        return False


class _PinnedHwndTarget:
    """把目标控件的 hwnd 固定在守卫核验时刻的只读代理（防守卫后属性被翻转的 TOCTOU）。

    其余属性（automation_id/name/bbox/patterns/runtime_id...）全部透传原对象，
    保证 proprio.invoke_control / read_value 等调用方看到的仍是同一控件。
    """

    __slots__ = ("_target", "_hwnd")

    def __init__(self, target: Any, hwnd: int) -> None:
        object.__setattr__(self, "_target", target)
        object.__setattr__(self, "_hwnd", int(hwnd))

    @property
    def hwnd(self) -> int:
        return self._hwnd

    def __getattr__(self, name: str) -> Any:
        return getattr(self._target, name)


class AdaptiveInputDriver(Driver):
    """多通道自适应文本/点击驱动：UIA → WM_CHAR/Win32 消息 →（可选关闭的）硬件 SendInput。"""

    def __init__(
        self,
        allow_real_input: bool = False,
        allowed_title_prefixes: tuple[str, ...] | list[str] = (),
        enable_hardware_fallback: bool = False,
        proprioceptor: Optional[UIAProprioceptor] = None,
        text_guard: Optional[TextEditGuard] = None,
        uia_timeout_s: float = 3.0,
        char_delay_s: float = 0.004,
        verify_timeout_s: float = 0.0,
        readback_timeout_s: float = 0.35,
        readback_poll_interval_s: float = 0.05,
    ) -> None:
        self.allow_real_input = bool(allow_real_input)
        self.allowed_title_prefixes = tuple(str(p) for p in (allowed_title_prefixes or ()) if str(p))
        self.enable_hardware_fallback = bool(enable_hardware_fallback)
        self._proprio = proprioceptor
        self.text_guard = text_guard if text_guard is not None else TextEditGuard()
        self.uia_timeout_s = float(uia_timeout_s)
        self.char_delay_s = max(0.0, float(char_delay_s))
        # 内置回读有界轮询窗口：Electron 渲染进程异步消费 SetValue/WM_CHAR 需要短暂落盘时间，
        # 单次立即回读容易把「正在写入」误判为失败并触发多余通道叠加。
        self.readback_timeout_s = max(0.0, float(readback_timeout_s))
        self.readback_poll_interval_s = max(0.005, float(readback_poll_interval_s))
        # 动作后反馈潜伏期窗口（秒）：>0 时在窗口内轮询 verify_fn，避免 Electron React 异步渲染未完成就提前降级导致二次点击/重复输入；
        # 默认 0.0 保持即时单发语义（完全向后兼容）。
        self.verify_timeout_s = max(0.0, float(verify_timeout_s))
        self.approval_validator = None
        self.history: list[MotorAction] = []
        self._hw_driver: Optional[Win32InputDriver] = None

    @property
    def proprio(self) -> UIAProprioceptor:
        if self._proprio is None:
            self._proprio = UIAProprioceptor()
        return self._proprio

    # ------------------------------------------------------------------ 可 mock Win32 封装层

    def _window_title(self, hwnd: int) -> str:
        if not hwnd:
            return ""
        buf = ctypes.create_unicode_buffer(512)
        n = _u32.GetWindowTextW(wt.HWND(hwnd), buf, 512)
        return buf[:n] if n > 0 else ""

    def _class_name(self, hwnd: int) -> str:
        if not hwnd:
            return ""
        buf = ctypes.create_unicode_buffer(256)
        n = _u32.GetClassNameW(wt.HWND(hwnd), buf, 256)
        return buf[:n] if n > 0 else ""

    def _is_window(self, hwnd: int) -> bool:
        return bool(hwnd) and bool(_u32.IsWindow(wt.HWND(hwnd)))

    def _post_msg(self, hwnd: int, msg: int, wparam: int, lparam: int) -> bool:
        return bool(_u32.PostMessageW(wt.HWND(hwnd), int(msg), int(wparam), int(lparam)))

    def _send_msg(self, hwnd: int, msg: int, wparam: int, lparam: int) -> int:
        return int(_u32.SendMessageW(wt.HWND(hwnd), int(msg), int(wparam), int(lparam)))

    def _get_ancestor(self, hwnd: int, flags: int) -> int:
        """读取祖先窗口句柄的薄封装（便于离线 mock，不发送任何输入）。"""
        try:
            return int(_u32.GetAncestor(wt.HWND(int(hwnd)), int(flags)) or 0)
        except Exception:
            return 0

    def _focus_hwnd(self, hwnd: int) -> None:
        """聚焦目标窗口并激活顶层窗口（Electron 需 AttachThreadInput + SetForegroundWindow/SetActiveWindow 才会接收 WM_CHAR）。"""
        if not hwnd:
            return
        cur_tid = int(ctypes.windll.kernel32.GetCurrentThreadId())
        tgt_tid = int(_u32.GetWindowThreadProcessId(wt.HWND(hwnd), None) or 0)
        root = int(self._get_ancestor(hwnd, 1) or hwnd)  # GA_ROOT = 1
        attached = False
        try:
            if tgt_tid and tgt_tid != int(cur_tid):
                attached = bool(_u32.AttachThreadInput(int(cur_tid), tgt_tid, True))
            try:
                _u32.ShowWindow(wt.HWND(root), 9)  # SW_RESTORE
            except Exception:
                pass
            _u32.SetForegroundWindow(wt.HWND(root))
            _u32.SetActiveWindow(wt.HWND(root))
            _u32.SetFocus(wt.HWND(hwnd))
        finally:
            if attached:
                _u32.AttachThreadInput(int(cur_tid), tgt_tid, False)

    def _find_render_hwnd(self, main_hwnd: int) -> int:
        """查找 Electron/Chromium 最大的可见 Chrome_RenderWidgetHostHWND 渲染子窗口（找不到返回 0）。"""
        found: list[tuple[int, int]] = []
        try:
            CB = ctypes.WINFUNCTYPE(ctypes.c_bool, wt.HWND, wt.LPARAM)

            def _cb(h, _lp):
                h_int = int(h)
                if self._class_name(h_int) == "Chrome_RenderWidgetHostHWND" and _u32.IsWindowVisible(wt.HWND(h_int)):
                    rc = wt.RECT()
                    if _u32.GetWindowRect(wt.HWND(h_int), ctypes.byref(rc)):
                        found.append((int((rc.right - rc.left) * (rc.bottom - rc.top)), h_int))
                return True

            _u32.EnumChildWindows(wt.HWND(int(main_hwnd)), CB(_cb), 0)
        except Exception:
            return 0
        found.sort(reverse=True)
        return found[0][1] if found else 0

    def _client_to_screen(self, hwnd: int, x: int, y: int) -> tuple[int, int]:
        pt = wt.POINT(int(x), int(y))
        _u32.ClientToScreen(wt.HWND(hwnd), ctypes.byref(pt))
        return int(pt.x), int(pt.y)

    def _screen_to_client(self, hwnd: int, x: int, y: int) -> tuple[int, int]:
        pt = wt.POINT(int(x), int(y))
        _u32.ScreenToClient(wt.HWND(hwnd), ctypes.byref(pt))
        return int(pt.x), int(pt.y)

    def _client_center(self, hwnd: int) -> tuple[int, int]:
        rc = wt.RECT()
        if hwnd and _u32.GetClientRect(wt.HWND(hwnd), ctypes.byref(rc)):
            return (int((rc.left + rc.right) // 2), int((rc.top + rc.bottom) // 2))
        return (0, 0)

    def _find_target_hwnd_for_wm(self, main_hwnd: int, target_el: Optional[Any], edit_hwnd: Optional[int]) -> int:
        if edit_hwnd:
            return int(edit_hwnd)
        if target_el is not None and getattr(target_el, "hwnd", 0):
            # 优先目标子控件 HWND；若为顶层主句柄仍可尝试（消息直达）
            return int(target_el.hwnd)
        # 兜底：在窗口后代中找渲染窗口或原生 Edit 子窗口
        found: list[int] = []
        try:
            import ctypes.wintypes as _w
            CB = ctypes.WINFUNCTYPE(ctypes.c_bool, wt.HWND, wt.LPARAM)
            wanted = {"Chrome_RenderWidgetHostHWND", "Edit", "RichEditD2DPT", "RICHEDIT50W"}

            def _cb(h, _lp):
                cn = self._class_name(int(h))
                if cn in wanted:
                    found.append(int(h))
                return True

            _u32.EnumChildWindows.argtypes = [wt.HWND, ctypes.c_void_p, wt.LPARAM]
            _u32.EnumChildWindows(wt.HWND(int(main_hwnd)), CB(_cb), 0)
        except Exception:
            pass
        if found:
            return found[0]
        try:
            return int(self._find_render_hwnd(main_hwnd) or 0)
        except Exception:
            return 0

    # ------------------------------------------------------------------ 安全与文本读写辅助

    def _title_allowed(self, title: str) -> bool:
        if not self.allowed_title_prefixes:
            return False
        t = str(title or "")
        tc = t.lstrip("*●• ").lstrip()
        for p in self.allowed_title_prefixes:
            if t.startswith(p) or tc.startswith(p):
                return True
            if t.lower().startswith(p.lower()) or tc.lower().startswith(p.lower()):
                return True
        return False

    def _guard_real(self, main_hwnd: int) -> str:
        """真发前置 FailSafe：标题白名单不匹配抛 PermissionError（零输入动作）。"""
        if not self.allow_real_input:
            raise RuntimeError("internal guard misuse: dry-run must not call _guard_real")
        if not main_hwnd:
            raise PermissionError("adaptive_input refused: main_hwnd is empty (whitelist fail-closed)")
        title = self._window_title(int(main_hwnd))
        if not self._title_allowed(title):
            raise PermissionError(
                f"adaptive_input PermissionError: window title {title!r} not in allowed_title_prefixes={self.allowed_title_prefixes!r}"
            )
        return title

    def _top_hwnd(self, hwnd: int) -> int:
        """返回所属顶层窗口句柄（GA_ROOT=2）；查询失败回退自身。"""
        if not hwnd:
            return 0
        return int(self._get_ancestor(int(hwnd), 2) or int(hwnd))

    def _dest_allowed(self, hwnd: int) -> bool:
        """目标窗口/控件是否属于白名单窗口家族（自身标题或所属顶层窗口标题命中白名单）。"""
        if not hwnd:
            return False
        seen: list[int] = []
        for h in (int(hwnd), self._top_hwnd(hwnd)):
            if not h or h in seen:
                continue
            seen.append(h)
            try:
                title = self._window_title(h)
            except Exception:
                title = ""
            if title and self._title_allowed(title):
                return True
        return False

    def _guard_dest(self, hwnd: int, role: str = "target_hwnd") -> None:
        """真发前置 FailSafe：任何承载输入/焦点/消息的目标句柄都必须属于白名单窗口家族，
        防以白名单 main_hwnd 夹带非白名单 edit_hwnd / target_hwnd / target_el.hwnd 向敏感窗口写入。"""
        if not self._dest_allowed(hwnd):
            raise PermissionError(
                f"adaptive_input refused: {role} hwnd={int(hwnd or 0)} is not within any whitelisted window title"
            )

    @staticmethod
    def _coerce_hwnd(raw: Any, role: str) -> int:
        """把 hwnd 归一化为非负整数：None/False/空串视为 0（无句柄）；
        bool/非数值/NaN/Inf/非整浮点/负数一律 fail-closed 抛 PermissionError（零动作）。"""
        if raw is None or raw is False or raw == "":
            return 0
        if isinstance(raw, bool):
            raise PermissionError(
                f"adaptive_input refused: {role} hwnd={raw!r} is not a valid integer handle"
            )
        try:
            f = float(raw)
        except (TypeError, ValueError, OverflowError):
            raise PermissionError(
                f"adaptive_input refused: {role} hwnd={raw!r} is not a valid integer handle"
            ) from None
        if not math.isfinite(f) or f != int(f) or f < 0 or f > 0xFFFFFFFFFFFFFFFF:
            raise PermissionError(
                f"adaptive_input refused: {role} hwnd={raw!r} is not a valid integer handle"
            )
        return int(f)

    @classmethod
    def _read_hwnd(cls, obj: Any, role: str) -> int:
        """读取并归一化 obj.hwnd；属性读取异常同样归一为 PermissionError（fail-closed）。"""
        if obj is None:
            return 0
        try:
            raw = getattr(obj, "hwnd", 0)
        except Exception as exc:  # noqa: BLE001
            raise PermissionError(
                f"adaptive_input refused: {role} hwnd read failed: {type(exc).__name__}"
            ) from None
        return cls._coerce_hwnd(raw, role)

    @staticmethod
    def _pin_target(target: Optional[Any], hwnd: int) -> Optional[Any]:
        """为非 None 目标套上 hwnd 固定代理，后续所有读取都只用守卫时核验过的句柄。"""
        if target is None or isinstance(target, _PinnedHwndTarget):
            return target
        return _PinnedHwndTarget(target, int(hwnd))

    def _resolve_target(self, main_hwnd: int, target_el: Optional[Any], edit_hwnd: Optional[int]) -> Optional[Any]:
        if target_el is not None:
            return target_el
        try:
            els, _ = self.proprio.scan(hwnd=int(edit_hwnd or main_hwnd))
        except Exception:
            return None
        cands = [
            e for e in (els or [])
            if (e.control_type in ("Edit", "Document") or "Value" in tuple(getattr(e, "patterns", ()) or ()))
            and bool(getattr(e, "is_enabled", True))
            and not bool(getattr(e, "is_offscreen", False))
        ]
        if not cands:
            return None
        # 优先 Edit 类型或含 Value 的大面积控件（记事本编辑器为 Document '文本编辑器'）
        cands.sort(key=lambda e: (0 if e.control_type == "Edit" else 1, -e.bbox.area))
        return cands[0]

    def _read_wm_text(self, hwnd: int) -> tuple[str, Optional[str]]:
        """通过 WM_GETTEXTLENGTH/WM_GETTEXT 读取控件文本。

        返回 (state, text)，state ∈ {"ok", "empty", "chrome_blind", "fail"}：
        - fail 表示长度与读取结果不一致/调用异常，调用方必须按「未知」处理，绝不当作空串；
        - chrome_blind 表示 Chromium 渲染窗口对 WM_GETTEXT 恒返回空串的感受器盲区。
        """
        if not hwnd:
            return "fail", None
        try:
            n = int(self._send_msg(hwnd, WM_GETTEXTLENGTH, 0, 0))
            if not (0 <= n <= 2_000_000):
                return "fail", None
            buf = ctypes.create_unicode_buffer(n + 2)
            got = int(self._send_msg(hwnd, WM_GETTEXT, n + 1, ctypes.addressof(buf)))
            if got < 0 or got > n + 1:
                return "fail", None
            txt = buf[:got]
            if not txt:
                if self._class_name(hwnd) == "Chrome_RenderWidgetHostHWND":
                    return "chrome_blind", None
                if n > 0:
                    return "fail", None  # 长度声称非空却未读到文本：读值不一致，保守按未知处理
                return "empty", ""
            return "ok", txt
        except Exception:
            return "fail", None

    def _read_text_best(self, target_el: Optional[Any], edit_hwnd: Optional[int], main_hwnd: int) -> Optional[str]:
        if target_el is not None:
            val: Any = None
            try:
                val = self.proprio.read_value(target_el, hwnd_hint=int(edit_hwnd or main_hwnd or 0))
            except Exception:
                val = None
            if isinstance(val, str):
                if _is_placeholder_text(val):
                    return ""  # 占位符伪信号视为空输入框，防止把提示语拼进正文或误拦覆盖
                if val != "":
                    return val
                # 感受器返回空串：用控件原生 WM 文本交叉校验，防止「真实框非空但 read_value 返回空串」
                # 被当作空框放行未确认覆盖（防覆盖核心闸门）
                hwnd_guard = int(edit_hwnd or getattr(target_el, "hwnd", 0) or 0)
                if hwnd_guard:
                    state, txt = self._read_wm_text(hwnd_guard)
                    if state == "ok" and txt:
                        if _is_placeholder_text(txt):
                            return ""
                        return txt
                    if state == "fail":
                        return None
                return ""
        hwnd = int(edit_hwnd or (getattr(target_el, "hwnd", 0) if target_el else 0) or 0)
        if hwnd:
            state, txt = self._read_wm_text(hwnd)
            if state in ("ok", "empty"):
                if txt and _is_placeholder_text(txt):
                    return ""
                return txt
            return None  # chrome_blind / fail：感受器盲区或读取不一致，绝不当作空串
        return None

    def _verify_text(self, expected: str, old_base: Optional[str], eff_new: str, mode: str,
                     target: Optional[Any], edit_hwnd: Optional[int], main_hwnd: int,
                     verify_fn: Optional[Callable[[str], bool]]) -> bool:
        if verify_fn is not None:
            try:
                return bool(verify_fn(expected))
            except Exception:
                return False
        cur = self._read_text_best(target, edit_hwnd, main_hwnd)
        if cur is None:
            return False
        exp = expected
        return _norm_lines(cur) == _norm_lines(exp)

    # ------------------------------------------------------------------ 底层通道实现（可被测试单独 mock）

    def _channel_a_uia_setvalue(self, target: Any, hwnd_hint: int, text: str) -> tuple[bool, str]:
        if target is None:
            return False, "no_target_uielement"
        try:
            res = self.proprio.invoke_control(
                target, use_value=True, text=str(text), hwnd_hint=int(hwnd_hint or 0), timeout_s=self.uia_timeout_s
            )
            if isinstance(res, tuple):
                ok, found, msg = bool(res[0]), bool(res[1]), str(res[2])
            elif isinstance(res, MotorResult):
                ok, found, msg = res.ok, True, res.detail
            else:
                ok, found, msg = bool(res), True, str(res)
            if not found:
                return False, f"pattern_not_supported:{msg}"
            return ok, msg
        except Exception as exc:  # noqa: BLE001
            return False, f"{type(exc).__name__}:{exc}"

    def _channel_b_wm_char(self, hwnd: int, typed_text: str, mode: str, base_old: Optional[str],
                           target_focus_xy: Optional[tuple[float, float]] = None) -> tuple[bool, dict]:
        if not hwnd:
            return False, {"reason": "no_target_hwnd"}
        self._focus_hwnd(hwnd)
        dom_focus_click = False
        # Electron/Chromium 关键点：WM_CHAR 只投递给当前 DOM 焦点元素，SetFocus(HWND) 不等于输入框 DOM 聚焦；
        # 若未先在输入框内点击聚焦，Ctrl+A 会选全页、WM_CHAR 会落空。先向输入框区域发一次鼠标点击建立 DOM 焦点。
        if self._class_name(hwnd) == "Chrome_RenderWidgetHostHWND" and target_focus_xy is not None:
            try:
                sx, sy = int(target_focus_xy[0]), int(target_focus_xy[1])
                tx, ty = self._screen_to_client(hwnd, sx, sy)
                flp = make_client_lparam(int(round(tx)), int(round(ty)))
                self._post_msg(hwnd, WM_MOUSEMOVE, 0, flp)
                time.sleep(0.02)
                self._post_msg(hwnd, WM_LBUTTONDOWN, MK_LBUTTON, flp)
                time.sleep(0.04)
                self._post_msg(hwnd, WM_LBUTTONUP, 0, flp)
                time.sleep(0.12)
                self._focus_hwnd(hwnd)
                dom_focus_click = True
            except Exception:
                pass
        cur_len = len(base_old) if base_old is not None else 0
        if mode == "append":
            self._send_msg(hwnd, EM_SETSEL, cur_len, cur_len)
        else:
            self._send_msg(hwnd, EM_SETSEL, 0, cur_len)

        # Electron/Chromium 不响应 EM_SETSEL：replace 模式补发真实 Ctrl+A + Backspace 键盘消息序列清空 DOM 选区
        ctrl_a_backspace_sent = False
        if mode == "replace" and self._class_name(hwnd) == "Chrome_RenderWidgetHostHWND":
            self._post_msg(hwnd, WM_KEYDOWN, VK_CONTROL, (0x1D << 16) | 1)
            time.sleep(0.02)
            self._post_msg(hwnd, WM_KEYDOWN, VK_A, (0x1E << 16) | 1)
            self._post_msg(hwnd, WM_CHAR, 1, (0x1E << 16) | 1)
            self._post_msg(hwnd, WM_KEYUP, VK_A, 0xC0000000 | (0x1E << 16))
            self._post_msg(hwnd, WM_KEYUP, VK_CONTROL, 0xC0000000 | (0x1D << 16))
            time.sleep(0.05)
            self._post_msg(hwnd, WM_KEYDOWN, VK_BACK, (0x0E << 16) | 1)
            self._post_msg(hwnd, WM_KEYUP, VK_BACK, 0xC0000000 | (0x0E << 16))
            time.sleep(0.06)
            ctrl_a_backspace_sent = True

        # 过滤换行符绝不作为 WM_CHAR 发出（防聊天框/表单误发送）；非 BMP 字符拆 UTF-16 代理对逐字 WM_CHAR
        clean = str(typed_text).replace("\r", "").replace("\n", "")
        newline_skipped = len(str(typed_text)) - len(clean)
        units: list[int] = []
        for ch in clean:
            code = ord(ch)
            if code <= 0xFFFF:
                units.append(code)
            else:
                raw = ch.encode("utf-16-le")
                units.append(raw[0] | (raw[1] << 8))
                units.append(raw[2] | (raw[3] << 8))

        posted_ok = True
        posted_n = 0
        for u in units:
            ok = self._post_msg(hwnd, WM_CHAR, int(u), 1)
            posted_n += 1
            if not ok:
                posted_ok = False
            if self.char_delay_s > 0:
                time.sleep(self.char_delay_s)
        # 即使个别 PostMessage 返回 False，也交给读回验证裁决；此处如实上报 posted_ok
        return posted_ok, {
            "target_hwnd": int(hwnd), "wm_char_posted": posted_n,
            "newline_skipped": newline_skipped, "eff_typed_chars": len(units),
            "caret_set_em_setsel": True, "ctrl_a_backspace_sent": ctrl_a_backspace_sent,
            "dom_focus_click": dom_focus_click,
        }

    def _channel_c_hardware_type(self, main_hwnd: int, edit_hwnd: Optional[int], mode: str, eff_new: str) -> tuple[bool, str]:
        if not self.enable_hardware_fallback:
            return False, "hardware_fallback_disabled"
        if self._hw_driver is None:
            self._hw_driver = Win32InputDriver(allow_real_input=True, min_action_gap_ms=30)
        try:
            if mode == "replace":
                self._hw_driver.execute(MotorAction(ActionType.PRESS_KEY, text="ctrl+a", x=0, y=0, meta={"note": "focus_select_all"}))
            r = self._hw_driver.execute(MotorAction(ActionType.TYPE_TEXT, text=str(eff_new)))
            return bool(r.ok), f"win32_driver verdict={r.verdict}"
        except Exception as exc:  # noqa: BLE001
            return False, f"{type(exc).__name__}:{exc}"

    def _channel_uia_invoke(self, target_el: Any, main_hwnd: int) -> tuple[bool, str]:
        try:
            res = self.proprio.invoke_control(target_el, use_value=False, hwnd_hint=int(main_hwnd or 0), timeout_s=self.uia_timeout_s)
            if isinstance(res, tuple):
                return bool(res[0]) and bool(res[1]), str(res[2])
            if isinstance(res, MotorResult):
                return res.ok, res.detail
            return bool(res), str(res)
        except Exception as exc:  # noqa: BLE001
            return False, f"{type(exc).__name__}:{exc}"

    # ------------------------------------------------------------------ 结果封装

    @staticmethod
    def _build_result(action: MotorAction, verdict: str, status: str, started: float, summary: str,
                      attempts: list[dict[str, Any]], verified: bool, point: Optional[tuple[float, float]] = None,
                      extra_meta: Optional[dict] = None, evidence: Optional[EvidenceLevel] = None) -> MotorResult:
        level = evidence if evidence is not None else (
            EvidenceLevel.L4_LOCAL_POSTCOND if verified else EvidenceLevel.L1_DISPATCHED
        )
        attempts_str = json.dumps(attempts, ensure_ascii=False)
        detail = f"{summary} | attempts={attempts_str}" if attempts else summary
        r = MotorResult(
            action=action, verdict=verdict, evidence_level=level,
            executed_point=point, elapsed_ms=round((time.perf_counter() - started) * 1000.0, 3),
            detail=detail, timestamp_ms=time.time() * 1000.0,
        )
        r.status = status  # type: ignore[attr-defined]
        r.attempts = attempts  # type: ignore[attr-defined]
        r.verified = bool(verified)  # type: ignore[attr-defined]
        r.meta = {  # type: ignore[attr-defined]
            "real_input_sent": verdict not in ("dry_run", "blocked_by_guard") and status not in ("failed", "needs_approval") and verdict != "dry_run",
            "attempts": attempts,
            "verified": bool(verified),
            **(extra_meta or {}),
        }
        return r

    # ------------------------------------------------------------------ 文本接口

    def press_enter(self, main_hwnd: int, target_hwnd: Optional[int] = None) -> MotorResult:
        """向目标窗口/渲染窗口投递一次标准 Enter（WM_KEYDOWN/WM_KEYUP VK_RETURN，扫描码 0x1C），受标题白名单约束。"""
        started = time.perf_counter()
        dest = int(target_hwnd or self._find_target_hwnd_for_wm(int(main_hwnd), None, None) or main_hwnd)
        act = MotorAction(action_type=ActionType.PRESS_KEY, text="enter", meta={"main_hwnd": int(main_hwnd), "target_hwnd": dest})
        self.history.append(act)
        if not self.allow_real_input:
            return self._build_result(act, "dry_run", "dry_run", started, "dry_run press_enter VK_RETURN", [], False, evidence=EvidenceLevel.L1_DISPATCHED)
        self._guard_real(main_hwnd)
        self._guard_dest(dest, "target_hwnd")
        self._focus_hwnd(dest)
        ok_d = self._post_msg(dest, WM_KEYDOWN, VK_RETURN, (0x1C << 16) | 1)
        time.sleep(0.04)
        ok_u = self._post_msg(dest, WM_KEYUP, VK_RETURN, 0xC0000000 | (0x1C << 16))
        ok = bool(ok_d and ok_u)
        return self._build_result(act, "dispatched" if ok else "failed", "dispatched" if ok else "failed", started,
                                  f"press_enter post_down={ok_d} post_up={ok_u} hwnd={dest}",
                                  [{"channel": "PostMessage_VK_RETURN", "dispatched": ok}], False,
                                  evidence=EvidenceLevel.L1_DISPATCHED, extra_meta={"dispatch_ok": ok})

    def set_text(
        self,
        main_hwnd: int,
        text: str,
        mode: str = "replace",
        target_el: Optional[Any] = None,
        edit_hwnd: Optional[int] = None,
        confirm_overwrite: bool = False,
        verify_fn: Optional[Callable[[str], bool]] = None,
        chat_mode: bool = False,
        submit: bool = False,
        prefer_wm_char: bool = False,
    ) -> MotorResult:
        mode = str(mode or "replace").strip().lower()
        if mode not in ("append", "replace"):
            raise ValueError(f"unsupported mode {mode!r}: expected 'replace' or 'append'")
        started = time.perf_counter()
        text = str(text or "")
        act = MotorAction(action_type=ActionType.TYPE_TEXT, text=text, meta={"main_hwnd": int(main_hwnd or 0), "mode": mode})
        self.history.append(act)

        if not self.allow_real_input:
            hw_note = "+Win32_Hardware" if self.enable_hardware_fallback else "(hardware_fallback_off)"
            return self._build_result(
                act, "dry_run", "dry_run", started,
                f"dry_run_plan channels=UIA_Value_SetValue->WM_CHAR{hw_note} mode={mode} len={len(text)}",
                [], False, evidence=EvidenceLevel.L1_DISPATCHED,
                extra_meta={"dry_run_plan": ["text_guard", "UIA_Value_SetValue", "WM_CHAR"] + (["Win32_Hardware"] if self.enable_hardware_fallback else []), "real_input_sent": False},
            )

        self._guard_real(main_hwnd)  # 白名单不符直接抛 PermissionError（零动作）

        # 目标/编辑子句柄必须属于白名单窗口家族：防用白名单 main_hwnd 夹带非白名单 edit_hwnd/target_el 写入敏感窗口。
        # 先一次性归一化并核验（NaN/Inf/非法类型统一 PermissionError），再固定目标 hwnd 快照，防守卫后属性翻转 TOCTOU。
        edit_hwnd_val = self._coerce_hwnd(edit_hwnd, "edit_hwnd") if edit_hwnd is not None else 0
        if edit_hwnd_val:
            self._guard_dest(edit_hwnd_val, "edit_hwnd")
        el_hwnd_val = self._read_hwnd(target_el, "target_el.hwnd") if target_el is not None else 0
        if el_hwnd_val:
            self._guard_dest(el_hwnd_val, "target_el.hwnd")
        edit_hwnd = edit_hwnd_val or None
        pinned_target_el = self._pin_target(target_el, el_hwnd_val) if target_el is not None else None
        target = self._resolve_target(main_hwnd, pinned_target_el, edit_hwnd)
        if target is not None:
            if isinstance(target, _PinnedHwndTarget):
                target_hwnd_val = target.hwnd
            else:
                target_hwnd_val = self._read_hwnd(target, "target.hwnd")
            if target_hwnd_val and not edit_hwnd:
                self._guard_dest(target_hwnd_val, "target.hwnd")
            target = self._pin_target(target, target_hwnd_val)
        else:
            target_hwnd_val = 0
        hwnd_hint = int(edit_hwnd or target_hwnd_val or main_hwnd or 0)
        old_text = self._read_text_best(target, edit_hwnd, main_hwnd)
        attempts: list[dict[str, Any]] = []

        # 未知旧值 replace 未确认：保守按非空处理交 text_guard 拦截
        cur_for_guard = old_text if old_text is not None else ""
        if mode == "replace" and old_text is None and not confirm_overwrite:
            attempts.append({"channel": "text_guard", "verified": False, "reason": "unknown_old_text_overwrite_unconfirmed", "elapsed_ms": 0.0})
            return self._build_result(act, "blocked_by_guard", "blocked", started,
                                      "text_guard:unknown_old_text_overwrite_unconfirmed", attempts, False)

        state = TextBoxState(
            control_id=str(getattr(target, "automation_id", "") or "adaptive_edit"),
            role="chat_input" if chat_mode else "edit",
            current_value=str(cur_for_guard),
            selection_start=len(cur_for_guard),
            selection_end=len(cur_for_guard),
            is_readonly=bool(getattr(target, "is_readonly", False)),
            is_enabled=bool(getattr(target, "is_enabled", True)),
            enter_submits=bool(chat_mode),
        )
        intent = EditIntent(
            mode="append" if mode == "append" else "replace_all",
            text=text,
            confirm_overwrite=bool(confirm_overwrite),
        )
        t_g0 = time.perf_counter()
        gplan = self.text_guard.plan(state, intent)
        g_ms = round((time.perf_counter() - t_g0) * 1000.0, 3)
        if gplan.get("blocked"):
            reason = str(gplan.get("reason") or "blocked")
            attempts.append({"channel": "text_guard", "verified": False, "blocked": True, "reason": reason, "elapsed_ms": g_ms})
            return self._build_result(act, "blocked_by_guard", "blocked", started,
                                      f"text_guard:{reason}", attempts, False,
                                      extra_meta={"guard_reason": reason, "guard_warnings": gplan.get("warnings", [])})
        attempts.append({"channel": "text_guard", "verified": True, "blocked": False, "reason": "guard_passed", "elapsed_ms": g_ms})

        eff_new = str(gplan.get("expected_value") if gplan.get("expected_value") is not None else text)
        if mode == "append" and old_text is not None:
            plan_exp = gplan.get("expected_value")
            if isinstance(plan_exp, str) and plan_exp.startswith(old_text):
                eff_new = plan_exp[len(old_text):]
        expected_full = (old_text + eff_new) if (mode == "append" and old_text is not None) else eff_new
        if mode == "replace":
            expected_full = eff_new

        def _attempt_verify(exp_for_call: str, expected_local: Optional[str]) -> bool:
            if verify_fn is not None:
                deadline = time.perf_counter() + self.verify_timeout_s
                while True:
                    try:
                        if bool(verify_fn(exp_for_call)):
                            return True
                    except Exception:
                        pass
                    if time.perf_counter() >= deadline:
                        return False
                    time.sleep(min(0.1, max(0.0, deadline - time.perf_counter())))
            if expected_local is None:
                return False
            exp = expected_local
            deadline = time.perf_counter() + self.readback_timeout_s
            while True:
                cur = self._read_text_best(target, edit_hwnd, main_hwnd)
                if cur is not None and _norm_lines(cur) == _norm_lines(exp):
                    return True
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    return False
                time.sleep(min(self.readback_poll_interval_s, remaining))

        wm_hwnd = self._find_target_hwnd_for_wm(int(main_hwnd), target, edit_hwnd)
        effective_prefer_wm_char = bool(prefer_wm_char)
        if not effective_prefer_wm_char and chat_mode and wm_hwnd:
            try:
                effective_prefer_wm_char = (
                    self._class_name(wm_hwnd) == "Chrome_RenderWidgetHostHWND"
                )
            except Exception:
                pass

        # 通道 A：UIA ValuePattern.SetValue（append 必须已知 old 才能算 old+new，未知则跳过 A 交 B；
        # prefer_wm_char=True 用于 React/Vue 受控聊天输入框：SetValue 只改 DOM 不触发 input/change 事件会导致发送按钮状态不同步）
        if effective_prefer_wm_char:
            attempts.append({"channel": "UIA_Value_SetValue", "skipped": True, "dispatched": False, "verified": False,
                             "reason": "prefer_wm_char_for_framework_state_sync", "elapsed_ms": 0.0})
        elif target is not None and not (mode == "append" and old_text is None):
            t0 = time.perf_counter()
            dispatch_ok, msg = self._channel_a_uia_setvalue(target, hwnd_hint, expected_full)
            ver_ok = bool(dispatch_ok) and _attempt_verify(expected_full, expected_full)
            attempts.append({
                "channel": "UIA_Value_SetValue", "dispatched": bool(dispatch_ok),
                "verified": bool(ver_ok), "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                "detail": str(msg)[:160],
            })
            if ver_ok:
                r = self._build_result(act, "verified", "verified", started,
                                       "channel=UIA_Value_SetValue verified=True", attempts, True)
                if submit:
                    wm_for_sub = self._find_target_hwnd_for_wm(int(main_hwnd), target, edit_hwnd)
                    se = self.press_enter(int(main_hwnd), target_hwnd=wm_for_sub)
                    r.meta["submit_enter"] = {"dispatch_ok": bool(se.meta.get("dispatch_ok")), "detail": se.detail[:140]}
                    r.detail += f" | submit_enter={se.meta.get('dispatch_ok')}"
                return r

        elif target is not None and mode == "append" and old_text is None:
            attempts.append({"channel": "UIA_Value_SetValue", "skipped": True, "dispatched": False, "verified": False,
                             "reason": "append_old_unreadable_use_wm_char_end_selection", "elapsed_ms": 0.0})

        # 通道 B：WM_CHAR（聚焦 + EM_SETSEL 到末尾/选区后逐字 WM_CHAR，换行过滤）
        if wm_hwnd:
            self._guard_dest(int(wm_hwnd), "wm_target_hwnd")
            t0 = time.perf_counter()
            # 以通道 B 前的最新读值作为追加基线（防通道 A 部分写入后重复拼接）
            base_b = self._read_text_best(target, edit_hwnd, main_hwnd) if mode == "append" else old_text
            if mode == "append" and base_b is not None:
                if expected_full.startswith(base_b) and len(base_b) > len(old_text or ""):
                    # 通道 A 部分写入且未过验证：只补未写入的后缀，避免整段重打造成重复文本
                    eff_b = expected_full[len(base_b):]
                else:
                    eff_b = eff_new
            elif mode == "append" and base_b is None:
                eff_b = eff_new
            else:
                eff_b = eff_new
            # WM_CHAR 安全剥离本次键入文本中的换行防误发：内置回读期望也必须同步剔除这部分换行，
            # 否则多行非 chat prompt 会 100% 回读不符并落入 all_channels_failed_verified。
            if mode == "append" and base_b is not None:
                exp_local_b: Optional[str] = base_b + str(eff_b).replace("\r", "").replace("\n", "")
            elif mode == "append":
                exp_local_b = None  # 未知基线且未提供 verify_fn 时不盲报成功
            else:
                exp_local_b = str(eff_b).replace("\r", "").replace("\n", "")
            focus_xy = None
            if target is not None and getattr(target, "bbox", None) is not None:
                bb = target.bbox
                if ((getattr(bb, "w", 0) or 0) > 0 and (getattr(bb, "h", 0) or 0) > 0
                        and _finite_xy(getattr(bb, "cx", None), getattr(bb, "cy", None))):
                    focus_xy = (float(bb.cx), float(bb.cy))
            dispatch_ok, binfo = self._channel_b_wm_char(int(wm_hwnd), eff_b, mode, base_b, target_focus_xy=focus_xy)
            ver_ok = _attempt_verify(expected_full if verify_fn is not None else (exp_local_b or ""), exp_local_b)
            attempts.append({
                "channel": "WM_CHAR", "dispatched": bool(dispatch_ok), "verified": bool(ver_ok),
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3), **binfo,
            })
            if ver_ok:
                r = self._build_result(act, "verified", "verified", started,
                                       "channel=WM_CHAR verified=True", attempts, True)
                if submit:
                    se = self.press_enter(int(main_hwnd), target_hwnd=int(wm_hwnd))
                    r.meta["submit_enter"] = {"dispatch_ok": bool(se.meta.get("dispatch_ok")), "detail": se.detail[:140]}
                    r.detail += f" | submit_enter={se.meta.get('dispatch_ok')}"
                return r
        else:
            attempts.append({"channel": "WM_CHAR", "skipped": True, "dispatched": False, "verified": False,
                             "reason": "no_target_hwnd", "elapsed_ms": 0.0})

        # 通道 C：硬件 SendInput（仅 enable_hardware_fallback=True 才开启，默认 False）
        if self.enable_hardware_fallback:
            t0 = time.perf_counter()
            dispatch_ok, msg = self._channel_c_hardware_type(main_hwnd, edit_hwnd, mode, eff_new)
            ver_ok = dispatch_ok and _attempt_verify(expected_full, expected_full)
            attempts.append({
                "channel": "Win32_Hardware", "dispatched": bool(dispatch_ok), "verified": bool(ver_ok),
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3), "detail": str(msg)[:160],
            })
            if ver_ok:
                return self._build_result(act, "verified", "verified", started,
                                          "channel=Win32_Hardware verified=True", attempts, True)

        return self._build_result(act, "failed", "failed", started,
                                  "all_channels_failed_verified", attempts, False,
                                  evidence=EvidenceLevel.L1_DISPATCHED)

    def send_prompt(
        self,
        main_hwnd: int,
        text: str,
        *,
        target_el: Optional[Any] = None,
        edit_hwnd: Optional[int] = None,
        client: Optional[str] = None,
        model: Optional[str] = None,
        mode: str = "replace",
        chat_mode: bool = True,
        prefer_wm_char: bool = True,
        confirm_overwrite: bool = False,
        submit: bool = True,
        verify_submit: bool = True,
        submit_timeout_s: float = 3.0,
        submit_verify_fn: Optional[Callable[[], bool]] = None,
    ) -> dict[str, Any]:
        """面向聊天客户端的 prompt 写入→发送前回读→提交→发送后核验闭环。

        针对多通道写入后 `prompt_not_in_box_after_channels` 或 React 未同步导致的假成功：
        - 默认 prefer_wm_char=True（Electron/React 受控输入框优先走能触发真实 DOM 输入的通道）；
        - 回车前强制再次确认 prompt 仍在输入框内（防 React 异步回滚后立即盲发 Enter）；
        - 回车后验证输入框已清空/提交状态变更；只有核验通过才返回 sent=True。
        非白名单窗口标题仍由底层守卫抛 PermissionError（fail-closed）。
        """
        text = str(text or "")
        base: dict[str, Any] = {
            "client": client, "model": model, "sent": False,
            "verified": False, "info": "", "text_len": len(text),
        }
        r = self.set_text(
            main_hwnd, text, mode=mode, target_el=target_el, edit_hwnd=edit_hwnd,
            confirm_overwrite=confirm_overwrite, chat_mode=chat_mode,
            prefer_wm_char=prefer_wm_char,
        )
        base["verdict"] = r.verdict
        base["detail"] = r.detail[:600]
        base["attempts"] = list(getattr(r, "attempts", []) or [])
        if r.verdict == "dry_run":
            base["info"] = "dry_run"
            return base
        if not bool(getattr(r, "verified", False)):
            # 若文本实际已在框内（例如外部并发写入）也只在严格匹配时承认，否则如实报未写入
            base["info"] = "prompt_not_in_box_after_channels"
            return base

        read_target = (
            target_el if target_el is not None
            else self._resolve_target(int(main_hwnd), None, int(edit_hwnd or 0) or None)
        )
        wm_target = int(edit_hwnd or 0) or self._find_target_hwnd_for_wm(
            int(main_hwnd), read_target, edit_hwnd
        )
        pre_deadline = time.perf_counter() + self.readback_timeout_s
        while True:
            cur = self._read_text_best(read_target, int(edit_hwnd or 0) or None, int(main_hwnd))
            if _text_matches_prompt(cur, text):
                break
            remaining = pre_deadline - time.perf_counter()
            if remaining <= 0:
                base["info"] = "prompt_not_in_box_before_submit"
                return base
            time.sleep(min(self.readback_poll_interval_s, remaining))

        if not submit:
            base.update({"sent": True, "verified": True, "info": "prompt_in_box_verified"})
            return base

        se = self.press_enter(
            int(main_hwnd), target_hwnd=int(wm_target or 0) or None
        )
        base["submit_enter"] = {"dispatch_ok": bool(se.meta.get("dispatch_ok"))}
        if not se.meta.get("dispatch_ok"):
            base["info"] = "submit_enter_dispatch_failed"
            return base

        if not verify_submit:
            base.update({"sent": True, "verified": True, "info": "submitted_dispatch_only"})
            return base

        sub_deadline = time.perf_counter() + max(0.05, float(submit_timeout_s))
        last_cur: Optional[str] = ""
        while True:
            if submit_verify_fn is not None:
                try:
                    if bool(submit_verify_fn()):
                        base.update({"sent": True, "verified": True, "info": "prompt_sent_verified_by_callback"})
                        return base
                except Exception:
                    pass
            else:
                last_cur = self._read_text_best(
                    read_target, int(edit_hwnd or 0) or None, int(main_hwnd)
                )
                # 必须确认框已清空（而非仅内容变化）才认定发送成功；部分残留按未核验处理。
                if last_cur is not None and _collapse_ws(last_cur) == "":
                    base.update({"sent": True, "verified": True, "info": "prompt_sent_and_box_cleared"})
                    return base
            remaining = sub_deadline - time.perf_counter()
            if remaining <= 0:
                break
            time.sleep(min(self.readback_poll_interval_s, remaining))

        base["info"] = (
            "prompt_still_in_box_after_submit"
            if (last_cur is not None and _text_matches_prompt(last_cur, text))
            else "prompt_submit_unverified"
        )
        return base

    dispatch_prompt = send_prompt

    # ------------------------------------------------------------------ 点击接口

    def _verify_click(self, verify_fn: Optional[Callable], dest_hwnd: int) -> tuple[bool, str]:
        if verify_fn is not None:
            deadline = time.perf_counter() + self.verify_timeout_s
            while True:
                try:
                    ok = bool(verify_fn())
                    if ok:
                        return True, "verify_fn"
                except TypeError:
                    try:
                        if bool(verify_fn(dest_hwnd)):
                            return True, "verify_fn_arg"
                    except Exception:
                        pass
                except Exception:
                    pass
                if time.perf_counter() >= deadline:
                    return False, "verify_fn"
                time.sleep(min(0.1, max(0.0, deadline - time.perf_counter())))
        # 未提供 verify_fn 时默认校验窗口句柄存在与消息投递状态，并在审计中明确标注默认检查方式
        return (self._is_window(dest_hwnd) if dest_hwnd else False), "default_hwnd_check"

    def _channel_hw_click(self, main_hwnd: int, dest_hwnd: int, client_xy: Optional[tuple]) -> bool:
        if not self.enable_hardware_fallback:
            return False
        if self._hw_driver is None:
            self._hw_driver = Win32InputDriver(allow_real_input=True, min_action_gap_ms=30)
        x, y = client_xy if client_xy else self._client_center(dest_hwnd)
        r = self._hw_driver.execute(MotorAction(ActionType.CLICK), resolved_point=Point(float(x), float(y)))
        return bool(r.ok)

    def click(
        self,
        main_hwnd: int,
        target_hwnd: Optional[int] = None,
        client_xy: Optional[tuple[float, float]] = None,
        target_el: Optional[Any] = None,
        verify_fn: Optional[Callable] = None,
    ) -> MotorResult:
        started = time.perf_counter()
        explicit_dest = self._coerce_hwnd(target_hwnd, "target_hwnd") if target_hwnd is not None else 0
        el_hwnd_val = self._read_hwnd(target_el, "target_el.hwnd") if target_el is not None else 0
        dest_hwnd = int(explicit_dest or el_hwnd_val or main_hwnd or 0)
        act = MotorAction(ActionType.CLICK, meta={"main_hwnd": int(main_hwnd or 0), "target_hwnd": dest_hwnd})
        self.history.append(act)

        if not self.allow_real_input:
            return self._build_result(
                act, "dry_run", "dry_run", started,
                "dry_run_plan click channels=UIA_Invoke->Win32_BM_CLICK->PostMessage_MouseClick",
                [], False, extra_meta={"dry_run_plan": ["UIA_Invoke", "Win32_BM_CLICK", "PostMessage_MouseClick"], "real_input_sent": False},
            )

        self._guard_real(main_hwnd)
        if el_hwnd_val:
            self._guard_dest(el_hwnd_val, "target_el.hwnd")
        if dest_hwnd:
            self._guard_dest(int(dest_hwnd), "dest_hwnd")
        if target_el is not None:
            target_el = self._pin_target(target_el, el_hwnd_val)
        attempts: list[dict[str, Any]] = []

        # 1) UIA Invoke（给了 target_el 时）
        if target_el is not None:
            t0 = time.perf_counter()
            dispatch_ok, msg = self._channel_uia_invoke(target_el, int(main_hwnd))
            ver_ok, vmode = (self._verify_click(verify_fn, dest_hwnd) if dispatch_ok else (False, "not_dispatched"))
            attempts.append({"channel": "UIA_Invoke", "dispatched": bool(dispatch_ok), "verified": bool(ver_ok),
                             "verify_mode": vmode, "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3), "detail": msg[:160]})
            if dispatch_ok and ver_ok:
                return self._build_result(act, "verified", "verified", started, "channel=UIA_Invoke verified=True", attempts, True, point=((float(target_el.bbox.cx), float(target_el.bbox.cy)) if getattr(target_el, "bbox", None) else None))

        # 2) 标准 Win32 Button 类窗口 BM_CLICK
        cls_name = self._class_name(dest_hwnd) if dest_hwnd else ""
        if dest_hwnd and cls_name.lower() == "button":
            t0 = time.perf_counter()
            dispatch_ok = self._post_msg(dest_hwnd, BM_CLICK, 0, 0)
            ver_ok, vmode = (self._verify_click(verify_fn, dest_hwnd) if dispatch_ok else (False, "not_dispatched"))
            attempts.append({"channel": "Win32_BM_CLICK", "dispatched": bool(dispatch_ok), "verified": bool(ver_ok),
                             "verify_mode": vmode, "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3)})
            if dispatch_ok and ver_ok:
                return self._build_result(act, "verified", "verified", started, "channel=Win32_BM_CLICK verified=True", attempts, True)

        # 3) PostMessage 鼠标脉冲：WM_MOUSEMOVE 悬停 → WM_LBUTTONDOWN → 停顿 → WM_LBUTTONUP
        #    Electron UIA 子控件 hwnd=0 时自动定位 Chrome_RenderWidgetHostHWND，并用 target_el.bbox 屏幕中心换算
        post_hwnd = dest_hwnd
        bbox = getattr(target_el, "bbox", None) if target_el is not None else None
        if target_hwnd is None and target_el is not None:
            rh = self._find_render_hwnd(int(main_hwnd))
            if rh:
                post_hwnd = int(rh)
        if post_hwnd:
            self._guard_dest(int(post_hwnd), "post_hwnd")
            t0 = time.perf_counter()
            if client_xy is not None:
                mx, my = float(client_xy[0]), float(client_xy[1])
                if _finite_xy(mx, my):
                    sx, sy = self._client_to_screen(int(main_hwnd), mx, my)
                    tx, ty = self._screen_to_client(post_hwnd, sx, sy)
                else:
                    tx, ty = self._client_center(post_hwnd)
            elif (bbox is not None and (getattr(bbox, "w", 0) or 0) > 0 and (getattr(bbox, "h", 0) or 0) > 0
                    and _finite_xy(getattr(bbox, "cx", None), getattr(bbox, "cy", None))):
                # target_el.bbox 为屏幕物理像素坐标（BBox.x/y/w/h，cx/cy 为中心屏幕坐标）
                cx_scr = float(bbox.cx)
                cy_scr = float(bbox.cy)
                tx, ty = self._screen_to_client(post_hwnd, int(round(cx_scr)), int(round(cy_scr)))
            else:
                tx, ty = self._client_center(post_hwnd)
            if not _finite_xy(tx, ty):
                tx, ty = self._client_center(post_hwnd)
            lp = make_client_lparam(int(round(tx)), int(round(ty)))
            self._focus_hwnd(post_hwnd)
            self._post_msg(post_hwnd, WM_MOUSEMOVE, 0, lp)
            time.sleep(0.03)
            ok_d = self._post_msg(post_hwnd, WM_LBUTTONDOWN, MK_LBUTTON, lp)
            time.sleep(0.04)
            ok_u = self._post_msg(post_hwnd, WM_LBUTTONUP, 0, lp)
            dispatch_ok = bool(ok_d and ok_u)
            ver_ok, vmode = (self._verify_click(verify_fn, dest_hwnd) if dispatch_ok else (False, "not_dispatched"))
            attempts.append({
                "channel": "PostMessage_MouseClick", "dispatched": bool(dispatch_ok), "verified": bool(ver_ok),
                "verify_mode": vmode, "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                "target_hwnd": int(post_hwnd), "client_xy_in_target": [int(round(tx)), int(round(ty))], "lparam": int(lp),
            })
            if dispatch_ok and ver_ok:
                pt = (float(client_xy[0]), float(client_xy[1])) if client_xy is not None else None
                return self._build_result(act, "verified", "verified", started,
                                          "channel=PostMessage_MouseClick verified=True", attempts, True, point=pt)

        # 4) 硬件兜底（默认 enable_hardware_fallback=False 关闭）
        if self.enable_hardware_fallback:
            t0 = time.perf_counter()
            dispatch_ok = self._channel_hw_click(int(main_hwnd), dest_hwnd, client_xy)
            ver_ok, vmode = (self._verify_click(verify_fn, dest_hwnd) if dispatch_ok else (False, "not_dispatched"))
            attempts.append({"channel": "Win32_Hardware_Click", "dispatched": bool(dispatch_ok), "verified": bool(ver_ok),
                             "verify_mode": vmode, "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3)})
            if dispatch_ok and ver_ok:
                return self._build_result(act, "verified", "verified", started, "channel=Win32_Hardware_Click verified=True", attempts, True)

        return self._build_result(act, "failed", "failed", started,
                                  "all_channels_failed_verified", attempts, False, evidence=EvidenceLevel.L1_DISPATCHED)

    # ------------------------------------------------------------------ Driver 基类接口

    def execute(self, action: MotorAction, resolved_point: Optional[Point] = None) -> MotorResult:
        at = action.action_type.value if isinstance(action.action_type, ActionType) else str(action.action_type).lower()
        meta = action.meta or {}
        main_hwnd = int(meta.get("main_hwnd") or meta.get("hwnd") or 0)
        if at == "type_text":
            return self.set_text(
                main_hwnd, action.text, mode=str(meta.get("mode") or "replace"),
                target_el=meta.get("target_el"),
                edit_hwnd=meta.get("edit_hwnd"), confirm_overwrite=bool(meta.get("confirm_overwrite", False)),
                verify_fn=meta.get("verify_fn"), chat_mode=bool(meta.get("chat_mode", False)),
            )
        if at == "click":
            pt = coerce_point(resolved_point, action)
            cxy = meta.get("client_xy")
            if cxy is None and pt is not None:
                cxy = (pt[0], pt[1])
            return self.click(main_hwnd, target_hwnd=meta.get("target_hwnd"), client_xy=cxy,
                              target_el=meta.get("target_el"), verify_fn=meta.get("verify_fn"))
        return self._build_result(action, "failed", "failed", time.perf_counter(),
                                  f"unsupported_action:{at} for AdaptiveInputDriver", [], False)


__all__ = ["AdaptiveInputDriver", "make_client_lparam"]
