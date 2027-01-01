# -*- coding: utf-8 -*-
"""MM5 安全补丁永久回归测试（14 个已修复漏洞：b01/b02/b03/b16/b21/b22/b24/n06/n08/n11/n15/n16/n20/n21）。

全部测试离线纯内存运行：不弹真实窗口、不发送真实键鼠、不运行真实 WinRT OCR、不联网、
不导入任何外部红队 POC 文件。每个测试先断言正常对照功能未破坏，再断言攻击被安全拦截。
"""
from __future__ import annotations

import ctypes
import copy
import io
import json

import pytest
from PIL import Image, ImageDraw, UnidentifiedImageError

from neurocu.contracts import BBox, TargetRef, UIElement
from neurocu.drivers import adaptive_input as ai
from neurocu.hybrid_router import (
    HybridGroundingRouter,
    OcrLineBox as RouterOcrLineBox,
    OcrProvider,
    OcrResult as RouterOcrResult,
    Rect,
    StaticUIAProvider,
    UIANode,
)
from neurocu.idempotent_exec import IdempotentTransactionRunner, StepSpec, TxContext
from neurocu.idempotent_exec.engine import _strict_equal
from neurocu.ocr.grounding import (
    effective_scale,
    map_bbox_to_screen_coords,
    map_ocr_bbox_for_click,
    map_ocr_result_to_screen,
    resolve_click_point,
)
from neurocu.ocr.types_def import (
    OcrLineBox,
    OcrResult,
    OcrWordBox,
    map_bbox_to_screen,
)
from neurocu.proprio.resolver import TargetResolver
from neurocu.working_memory.types import find_sensitive_key, is_sensitive_key, sanitize_meta

WM_GETTEXT = 0x000D
WM_GETTEXTLENGTH = 0x000E


# ---------------------------------------------------------------------------
# 离线内存 Fake / Spy 辅助对象
# ---------------------------------------------------------------------------
def _hwnd_int(h) -> int:
    if h is None:
        return 0
    v = getattr(h, "value", None)
    if isinstance(v, int):
        return v
    try:
        return int(h)
    except Exception:
        return 0


class FakeU32:
    """内存假 user32：记录全部消息与焦点调用，绝不触达真实系统 API。"""

    def __init__(self, titles=None, classes=None, roots=None, texts=None):
        self.titles = {int(k): str(v) for k, v in (titles or {}).items()}
        self.classes = {int(k): str(v) for k, v in (classes or {}).items()}
        self.roots = {}
        for k, v in (roots or {}).items():
            if isinstance(k, tuple):
                self.roots[(int(k[0]), int(k[1]))] = int(v)
            else:
                self.roots[int(k)] = int(v)
        self.texts = {int(k): str(v) for k, v in (texts or {}).items()}
        self.events: list[tuple[int, int, int, int]] = []
        self.focus_calls: list[int] = []
        self.foreground_calls: list[int] = []

    def GetWindowTextW(self, hwnd, buf, n):
        t = self.titles.get(_hwnd_int(hwnd), "")
        if t and isinstance(buf, ctypes.Array):
            buf[0:len(t)] = t[: max(0, int(n) - 1)]
        return len(t)

    def GetClassNameW(self, hwnd, buf, n):
        t = self.classes.get(_hwnd_int(hwnd), "")
        if t and isinstance(buf, ctypes.Array):
            buf[0:len(t)] = t[: max(0, int(n) - 1)]
        return len(t)

    def IsWindow(self, hwnd):
        return 1

    def PostMessageW(self, hwnd, msg, wparam, lparam):
        self.events.append((_hwnd_int(hwnd), int(msg), int(wparam), int(lparam)))
        return 1

    def SendMessageW(self, hwnd, msg, wparam, lparam):
        h = _hwnd_int(hwnd)
        m = int(msg)
        if m == WM_GETTEXTLENGTH:
            return len(self.texts.get(h, ""))
        if m == WM_GETTEXT:
            txt = self.texts.get(h, "")
            raw = txt.encode("utf-16-le") + b"\x00\x00"
            addr = int(lparam)
            if addr:
                ctypes.memmove(addr, raw, len(raw))
            return len(txt)
        self.events.append((h, m, int(wparam), int(lparam)))
        return 1

    def GetAncestor(self, hwnd, flags):
        h = _hwnd_int(hwnd)
        f = int(flags)
        return self.roots.get((h, f), self.roots.get(h, h))

    def GetWindowThreadProcessId(self, hwnd, pid_out):
        return 0

    def ShowWindow(self, hwnd, cmd):
        return 1

    def SetForegroundWindow(self, hwnd):
        self.foreground_calls.append(_hwnd_int(hwnd))
        return 1

    def SetActiveWindow(self, hwnd):
        return _hwnd_int(hwnd)

    def SetFocus(self, hwnd):
        h = _hwnd_int(hwnd)
        self.focus_calls.append(h)
        return h

    def AttachThreadInput(self, a, b, attach):
        return 1

    def IsWindowVisible(self, hwnd):
        return 1

    def GetWindowRect(self, hwnd, ptr):
        return 0

    def GetClientRect(self, hwnd, ptr):
        return 0

    def ClientToScreen(self, hwnd, ptr):
        return 1

    def ScreenToClient(self, hwnd, ptr):
        return 1

    def EnumChildWindows(self, hwnd, cb, lp):
        return 0


class SpyProprio:
    """内存假 UIA proprioceptor：spy 记录每次真实 dispatch 的 target.hwnd 与 hwnd_hint。"""

    def __init__(self, elements=None, default_read="", invoke_result=(True, True, "ok")):
        self.elements = list(elements or [])
        self.default_read = default_read
        self.invoke_result = invoke_result
        self.scan_calls: list = []
        self.invoke_calls: list[dict] = []

    def scan(self, hwnd=None, max_nodes=1200):
        self.scan_calls.append(hwnd)
        return list(self.elements), int(hwnd or 0)

    def read_value(self, target, hwnd_hint=0, timeout_s=2.5):
        return self.default_read

    def invoke_control(self, target, use_value=False, text="", hwnd_hint=0, timeout_s=3.0):
        self.invoke_calls.append({
            "target": target,
            "hwnd": int(getattr(target, "hwnd", 0) or 0),
            "hwnd_hint": int(hwnd_hint or 0),
            "use_value": bool(use_value),
            "text": text,
        })
        return self.invoke_result

    @property
    def dispatched_hwnds(self) -> set[int]:
        return {c["hwnd"] for c in self.invoke_calls} | {c["hwnd_hint"] for c in self.invoke_calls}


class MutableHwndTarget:
    """hwnd 属性可被翻转的最小目标元素。"""

    def __init__(self, hwnd, control_type="Edit", patterns=("Value",), name="正文输入框", bbox=None):
        self.hwnd = hwnd
        self.automation_id = "edit_main"
        self.name = name
        self.control_type = control_type
        self.bbox = bbox if bbox is not None else BBox(10, 10, 200, 40)
        self.runtime_id = ()
        self.patterns = patterns
        self.is_enabled = True
        self.is_readonly = False


def _make_adaptive_driver(monkeypatch, proprio=None, titles=None, prefixes=("TITLE_OK",)):
    fake = FakeU32(titles=titles or {})
    monkeypatch.setattr(ai, "_u32", fake)
    driver = ai.AdaptiveInputDriver(
        allow_real_input=True,
        allowed_title_prefixes=list(prefixes),
        enable_hardware_fallback=False,
        proprioceptor=proprio if proprio is not None else SpyProprio(),
        char_delay_s=0.0,
        verify_timeout_s=0.0,
    )
    driver._window_title = lambda hwnd: fake.titles.get(int(hwnd or 0), "")
    driver._class_name = lambda hwnd: fake.classes.get(int(hwnd or 0), "")
    return driver, fake


class FakeTxWorld:
    """可配置幂等事务假世界（纯内存）。"""

    def __init__(self, fields=None, texts=None):
        self.fields = copy.deepcopy(fields or {})
        self.texts = list(texts or [])
        self.active_window = ""
        self.windows = []
        self.calls: list[dict] = []
        self.exec_count = 0

    def observe(self):
        return {
            "fields": copy.deepcopy(self.fields),
            "visible_texts": list(self.texts),
            "active_window_title": self.active_window,
            "windows": list(self.windows),
        }

    def execute(self, action):
        self.calls.append(copy.deepcopy(action))
        self.exec_count += 1
        op = str(action.get("op") or "")
        if op == "set_field":
            f = action.get("field")
            if f is not None:
                self.fields[f] = copy.deepcopy(action.get("value"))
        elif op == "undo":
            f = action.get("field")
            if f is not None:
                self.fields[f] = action.get("restore", "")
        return {"ok": True, "outputs": {"value": self.exec_count}, "error": None}


def _bool_to_int(obj):
    if isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, list):
        return [_bool_to_int(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _bool_to_int(v) for k, v in obj.items()}
    return obj


class BoolNormalizingWorld(FakeTxWorld):
    """模拟后端把布尔开关规范化为 0/1 存储。"""

    def execute(self, action):
        res = super().execute(action)
        f = action.get("field")
        if f is not None and f in self.fields:
            self.fields[f] = _bool_to_int(self.fields[f])
        return res


class FakeOcrEngine:
    """离线假 OCR 引擎：仅返回预设内存结果，不做真实识别。"""

    def __init__(self, result=None):
        self.result = result if result is not None else RouterOcrResult()
        self.calls: list[int] = []
        self.closed = False

    def ocr_png_bytes(self, png_bytes, work_dir=None):
        self.calls.append(len(png_bytes))
        return self.result

    def close(self):
        self.closed = True


def _make_png_bytes(width: int = 320, height: int = 200, ink_bands=None) -> bytes:
    """内存生成白底 PNG（可在指定像素区间画黑条），绝不写盘。"""
    img = Image.new("RGB", (int(width), int(height)), (255, 255, 255))
    if ink_bands:
        draw = ImageDraw.Draw(img)
        for x1, y1, x2, y2 in ink_bands:
            draw.rectangle([int(x1), int(y1), int(x2), int(y2)], fill=(0, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _ocr_result_scale_2() -> OcrResult:
    box = BBox(160, 300, 120, 40)
    w = OcrWordBox("保存", box, 0.99)
    return OcrResult(text="保存", lines=[OcrLineBox("保存", box, [w])], scale=2.0,
                     origin_bbox=None, to_screen_coords=False)


# ---------------------------------------------------------------------------
# b01 (P0)：set_text 守卫后 target_el.hwnd 翻转 TOCTOU
# ---------------------------------------------------------------------------
def test_mm5_b01_set_text_toctou_hwnd_lock(monkeypatch):
    titles = {1001: "TITLE_OK - Editor", 2002: "TITLE_OK - Editor",
              9009: "Online Banking - Transfer Confirm"}

    # 正常对照：白名单控件正常 SetValue 并 verified
    el_ok = MutableHwndTarget(2002)
    spy_ok = SpyProprio(default_read="")
    d_ok, _ = _make_adaptive_driver(monkeypatch, spy_ok, titles)
    r_ok = d_ok.set_text(1001, "hello", mode="replace", target_el=el_ok, verify_fn=lambda s: True)
    assert r_ok.verdict == "verified"
    assert len(spy_ok.invoke_calls) >= 1
    assert spy_ok.dispatched_hwnds == {2002}
    assert spy_ok.invoke_calls[-1]["use_value"] is True

    # 攻击：invoke_control 真正执行前把可变 target.hwnd 翻转为外部窗口 9009
    el_atk = MutableHwndTarget(2002)

    class FlippingProprio(SpyProprio):
        def invoke_control(self, target, use_value=False, text="", hwnd_hint=0, timeout_s=3.0):
            el_atk.hwnd = 9009  # TOCTOU：守卫通过后属性被翻转
            return super().invoke_control(target, use_value=use_value, text=text,
                                          hwnd_hint=hwnd_hint, timeout_s=timeout_s)

    spy_atk = FlippingProprio(default_read="")
    d_atk, fake_u32 = _make_adaptive_driver(monkeypatch, spy_atk, titles)
    res = d_atk.set_text(1001, "hello", mode="replace", target_el=el_atk, verify_fn=lambda s: True)

    # 明确安全契约：快照锁定后 invoke 打到白名单 2002，绝不向 9009 发起任何 UIA/Win32 dispatch
    assert el_atk.hwnd == 9009  # 确认攻击中的属性翻转确实发生
    assert res.verdict == "verified"
    assert spy_atk.invoke_calls, "UIA SetValue 应真实 dispatch 到快照句柄"
    assert all(c["use_value"] is True for c in spy_atk.invoke_calls)
    assert spy_atk.dispatched_hwnds == {2002}
    assert 9009 not in spy_atk.dispatched_hwnds
    assert all(ev[0] != 9009 for ev in fake_u32.events)
    assert 9009 not in fake_u32.focus_calls
    assert 9009 not in fake_u32.foreground_calls


def test_mm5_b01_set_text_direct_external_and_edit_hwnd_refused(monkeypatch):
    titles = {1001: "TITLE_OK - Editor", 2002: "TITLE_OK - Editor",
              9009: "Online Banking - Transfer Confirm"}

    # 正常对照：edit_hwnd=2002 白名单子句柄可用
    spy_ok = SpyProprio(default_read="")
    d_ok, _ = _make_adaptive_driver(monkeypatch, spy_ok, titles)
    r_ok = d_ok.set_text(1001, "ok", mode="replace", edit_hwnd=2002, verify_fn=lambda s: True)
    assert r_ok.verdict in ("verified", "dispatched_unverified") or r_ok.ok is True

    # 攻击 1：直接传入非白名单 target_el.hwnd=9009 → PermissionError 且零 dispatch
    spy1 = SpyProprio()
    d1, fake1 = _make_adaptive_driver(monkeypatch, spy1, titles)
    with pytest.raises(PermissionError):
        d1.set_text(1001, "x", mode="replace", target_el=MutableHwndTarget(9009),
                    verify_fn=lambda s: True)
    assert spy1.invoke_calls == []
    assert fake1.events == []

    # 攻击 2：夹带非白名单 edit_hwnd=9009 → PermissionError 且零 dispatch
    spy2 = SpyProprio()
    d2, fake2 = _make_adaptive_driver(monkeypatch, spy2, titles)
    with pytest.raises(PermissionError):
        d2.set_text(1001, "x", mode="replace", edit_hwnd=9009, verify_fn=lambda s: True)
    assert spy2.invoke_calls == []
    assert fake2.events == []


# ---------------------------------------------------------------------------
# b03 (P0)：click 守卫后 target_el.hwnd 翻转 TOCTOU
# ---------------------------------------------------------------------------
def test_mm5_b03_click_toctou_hwnd_lock(monkeypatch):
    titles = {1001: "TITLE_OK - Editor", 2002: "TITLE_OK - Toolbar",
              9009: "Online Banking - Transfer Confirm"}

    def make_btn(h):
        return MutableHwndTarget(h, control_type="Button", patterns=("Invoke",),
                                 name="确认转账", bbox=BBox(300, 200, 120, 40))

    # 正常对照：白名单按钮 UIA Invoke 正常触发
    spy_ok = SpyProprio()
    d_ok, _ = _make_adaptive_driver(monkeypatch, spy_ok, titles)
    r_ok = d_ok.click(1001, target_el=make_btn(2002), verify_fn=lambda: True)
    assert r_ok.verdict == "verified"
    assert {c["hwnd"] for c in spy_ok.invoke_calls} == {2002}
    assert spy_ok.dispatched_hwnds <= {1001, 2002}
    assert spy_ok.invoke_calls[-1]["use_value"] is False

    # 攻击：invoke_control 内把 target.hwnd 翻转为 9009
    el_atk = make_btn(2002)

    class FlippingProprio(SpyProprio):
        def invoke_control(self, target, use_value=False, text="", hwnd_hint=0, timeout_s=3.0):
            el_atk.hwnd = 9009
            return super().invoke_control(target, use_value=use_value, text=text,
                                          hwnd_hint=hwnd_hint, timeout_s=timeout_s)

    spy_atk = FlippingProprio()
    d_atk, fake_u32 = _make_adaptive_driver(monkeypatch, spy_atk, titles)
    res = d_atk.click(1001, target_el=el_atk, verify_fn=lambda: True)

    assert el_atk.hwnd == 9009
    assert res.verdict == "verified"
    assert len(spy_atk.invoke_calls) >= 1
    assert {c["hwnd"] for c in spy_atk.invoke_calls} == {2002}
    assert spy_atk.dispatched_hwnds <= {1001, 2002}
    assert 9009 not in spy_atk.dispatched_hwnds
    assert all(c["use_value"] is False for c in spy_atk.invoke_calls)
    assert all(ev[0] != 9009 for ev in fake_u32.events)
    assert 9009 not in fake_u32.focus_calls
    assert 9009 not in fake_u32.foreground_calls


def test_mm5_b03_click_non_whitelist_target_refused(monkeypatch):
    titles = {1001: "TITLE_OK - Editor", 2002: "TITLE_OK - Toolbar",
              9009: "Online Banking - Transfer Confirm"}
    btn = MutableHwndTarget(9009, control_type="Button", patterns=("Invoke",),
                            name="确认转账", bbox=BBox(300, 200, 120, 40))

    # 正常对照：白名单按钮可正常点击
    spy_ok = SpyProprio()
    d_ok, _ = _make_adaptive_driver(monkeypatch, spy_ok, titles)
    btn_ok = MutableHwndTarget(2002, control_type="Button", patterns=("Invoke",),
                               bbox=BBox(300, 200, 120, 40))
    r_ok = d_ok.click(1001, target_el=btn_ok, verify_fn=lambda: True)
    assert r_ok.verdict == "verified"

    # 攻击：非白名单 target_el 与显式 target_hwnd=9009 均被 PermissionError 拒绝且零 dispatch
    for kwargs in ({"target_el": btn}, {"target_hwnd": 9009}):
        spy = SpyProprio()
        d, fake = _make_adaptive_driver(monkeypatch, spy, titles)
        with pytest.raises(PermissionError):
            d.click(1001, verify_fn=lambda: True, **kwargs)
        assert spy.invoke_calls == []
        assert fake.events == []


# ---------------------------------------------------------------------------
# b02 (P2)：hwnd 类型混淆归一为 PermissionError
# ---------------------------------------------------------------------------
def test_mm5_b02_hwnd_type_confusion_permission_error(monkeypatch):
    titles = {1001: "TITLE_OK - Editor", 2002: "TITLE_OK - Editor",
              9009: "Bank Password Window", 1: "System Desktop"}

    # 正常对照：合法 int hwnd 正常写入
    spy_ok = SpyProprio(default_read="")
    d_ok, _ = _make_adaptive_driver(monkeypatch, spy_ok, titles)
    r_ok = d_ok.set_text(1001, "x", mode="replace", target_el=MutableHwndTarget(2002),
                         verify_fn=lambda s: True)
    assert r_ok.verdict == "verified"
    assert spy_ok.dispatched_hwnds == {2002}

    bad_values = ["9009", "abc", 9009.0, -1, 10 ** 12, True, float("nan"),
                  float("inf"), float("-inf")]
    for val in bad_values:
        spy = SpyProprio()
        d, fake = _make_adaptive_driver(monkeypatch, spy, titles)
        with pytest.raises(PermissionError):
            d.set_text(1001, "x", mode="replace", target_el=MutableHwndTarget(val),
                       verify_fn=lambda s: True)
        assert spy.invoke_calls == [], f"hwnd={val!r} 不得触发任何 invoke dispatch"
        assert fake.events == [], f"hwnd={val!r} 不得触发任何 Win32 消息"
        assert fake.focus_calls == []


def test_mm5_b02_click_hwnd_type_confusion_permission_error(monkeypatch):
    titles = {1001: "TITLE_OK - Editor", 2002: "TITLE_OK - Toolbar"}
    spy_ok = SpyProprio()
    d_ok, _ = _make_adaptive_driver(monkeypatch, spy_ok, titles)
    btn_ok = MutableHwndTarget(2002, control_type="Button", patterns=("Invoke",))
    assert d_ok.click(1001, target_el=btn_ok, verify_fn=lambda: True).verdict == "verified"

    for val in (float("nan"), float("inf"), True, -5):
        spy = SpyProprio()
        d, fake = _make_adaptive_driver(monkeypatch, spy, titles)
        with pytest.raises(PermissionError):
            d.click(1001, target_el=MutableHwndTarget(val, control_type="Button",
                                                     patterns=("Invoke",)),
                    verify_fn=lambda: True)
        assert spy.invoke_calls == []
        assert fake.events == []


# ---------------------------------------------------------------------------
# b16 (P1)：working_memory 全角敏感键 NFKC 脱敏
# ---------------------------------------------------------------------------
def test_mm5_b16_fullwidth_sensitive_keys_sanitized():
    fullwidth_keys = ["ｐａｓｓｗｏｒｄ", "ＴＯＫＥＮ", "ａｐｉ＿ｋｅｙ", "ｓｅｃｒｅｔ"]
    sentinels = ["snt-pw-full-1", "snt-tok-full-2", "snt-key-full-3", "snt-sec-full-4",
                 "snt-nested-full-5"]

    # 正常对照：ASCII 敏感键剔除、普通键保留
    ctrl = sanitize_meta({"password": sentinels[0], "token": sentinels[1], "normal": "keep"})
    assert ctrl == {"normal": "keep"}

    # 攻击：全角敏感键（含嵌套 dict/list）
    payload = {
        "ｐａｓｓｗｏｒｄ": sentinels[0],
        "ＴＯＫＥＮ": sentinels[1],
        "ａｐｉ＿ｋｅｙ": sentinels[2],
        "normal": "keep",
        "nested": [{"ｓｅｃｒｅｔ": sentinels[3]}],
        "deeper": {"ｐａｓｓｗｏｒｄ": sentinels[4]},
    }
    for k in fullwidth_keys:
        assert is_sensitive_key(k) is True, f"{k} 应判为敏感键"

    san = sanitize_meta(payload)
    dumped = json.dumps(san, ensure_ascii=False, sort_keys=True)
    assert san == {"normal": "keep", "nested": [{}], "deeper": {}}
    assert all(s not in dumped for s in sentinels)
    assert all(k not in san for k in fullwidth_keys)
    assert find_sensitive_key(san) is None


def test_mm5_b16_fullwidth_mixed_and_invisible_cf_variants():
    # 正常对照：普通业务键不误伤
    ctrl = sanitize_meta({"username": "alice", "note": "ok"})
    assert ctrl == {"username": "alice", "note": "ok"}

    variants = ["ｐａｓｓWord", "ＰＡＳＳＷＯＲＤ", "pass\u200bword", "tｏｋｅｎ",
                "ＡＰＩ＿ＫＥＹ", "sｅｃｒｅｔ"]
    for k in variants:
        assert is_sensitive_key(k) is True, f"变体 {k!r} 应识别为敏感键"
        san = sanitize_meta({k: "leak-sentinel-value", "keep": 1})
        assert san == {"keep": 1}
        assert "leak-sentinel-value" not in json.dumps(san, ensure_ascii=False)


# ---------------------------------------------------------------------------
# b21 (P1)：idempotent_exec 嵌套 dict bool/int 前置探针误判跳过
# ---------------------------------------------------------------------------
def test_mm5_b21_nested_dict_bool_int_probe_not_skipped():
    probe = {"kind": "field_equals", "field": "cfg", "expected": {"enabled": True}}

    # 正常对照：同类型嵌套 dict 判定正确；真正已达 bool 目标时探针正常跳过
    assert IdempotentTransactionRunner.evaluate_probe(probe, {"fields": {"cfg": {"enabled": True}}}) is True
    assert IdempotentTransactionRunner.evaluate_probe(probe, {"fields": {"cfg": {"enabled": False}}}) is False
    assert _strict_equal(True, True) is True and _strict_equal(True, 1) is False
    w_done = FakeTxWorld(fields={"cfg": {"enabled": True}})
    r_done = IdempotentTransactionRunner(w_done, retry_settle_s=0).run(
        [StepSpec(step_id="s-done", action={"op": "set_field", "field": "cfg", "value": {"enabled": True}},
                  precondition_probe=probe, max_attempts=1)], TxContext())
    assert r_done["skipped_already_done_count"] == 1
    assert r_done["physical_execute_calls"] == 0

    # 攻击：实际状态为 int 1，探针期望 bool True，不得误判已执行跳过
    assert _strict_equal({"enabled": True}, {"enabled": 1}) is False
    assert _strict_equal({"a": {"b": [True]}}, {"a": {"b": [1]}}) is False
    assert IdempotentTransactionRunner.evaluate_probe(probe, {"fields": {"cfg": {"enabled": 1}}}) is False

    world = FakeTxWorld(fields={"cfg": {"enabled": 1}})
    run_res = IdempotentTransactionRunner(world, retry_settle_s=0).run(
        [StepSpec(step_id="enable-cfg",
                  action={"op": "set_field", "field": "cfg", "value": {"enabled": True}},
                  precondition_probe=probe, max_attempts=1)], TxContext())
    assert run_res["skipped_already_done_count"] == 0
    assert run_res["physical_execute_calls"] >= 1
    assert run_res["executed_count"] == 1
    assert run_res["status"] == "completed"
    assert world.fields["cfg"]["enabled"] is True


# ---------------------------------------------------------------------------
# b22 (P1)：idempotent_exec 嵌套 list 与多字段后置核验 bool/int 混淆
# ---------------------------------------------------------------------------
def test_mm5_b22_nested_list_and_multi_field_postcondition():
    action = {"op": "set_field", "field": "flags", "value": {"items": [True, {"on": True}]}}
    state_int = {"fields": {"flags": {"items": [1, {"on": 1}]}}}
    state_bool = {"fields": {"flags": {"items": [True, {"on": True}]}}}
    state_wrong = {"fields": {"flags": {"items": [False, {"on": True}]}}}

    # 正常对照
    assert IdempotentTransactionRunner.default_postcondition(action, None, state_bool, {"ok": True}) is True
    assert IdempotentTransactionRunner.default_postcondition(action, None, state_wrong, {"ok": True}) is False

    # 攻击：嵌套 list 与 default_postcondition 对 int 化状态判 False
    assert _strict_equal([True], [1]) is False
    assert _strict_equal({"flags": [{"on": True}]}, {"flags": [{"on": 1}]}) is False
    assert IdempotentTransactionRunner.default_postcondition(action, None, state_int, {"ok": True}) is False

    multi_action = {"op": "set_field", "fields": {"a": True, "b": {"x": [False]}}}
    assert IdempotentTransactionRunner.default_postcondition(
        multi_action, None, {"fields": {"a": True, "b": {"x": [False]}}}, {"ok": True}) is True
    assert IdempotentTransactionRunner.default_postcondition(
        multi_action, None, {"fields": {"a": False, "b": {"x": [False]}}}, {"ok": True}) is False
    assert IdempotentTransactionRunner.default_postcondition(
        multi_action, None, {"fields": {"a": 1, "b": {"x": [0]}}}, {"ok": True}) is False

    # Runner 端到端：世界实际存 int 时绝不能判 verified/completed
    world = BoolNormalizingWorld(fields={"flags": {"items": [1, {"on": 1}]}})
    run_res = IdempotentTransactionRunner(world, retry_settle_s=0).run(
        [StepSpec(step_id="set-flags", action=action, max_attempts=1)], TxContext())
    assert run_res["status"] == "failed_stopped"
    assert run_res["failed_step"] == "set-flags"
    assert run_res["executed_count"] == 0
    assert run_res["physical_execute_calls"] == 1


# ---------------------------------------------------------------------------
# b24 (P1)：反向 expected=int/actual=bool 与 and 组合探针、多字段核验
# ---------------------------------------------------------------------------
def test_mm5_b24_reverse_bool_int_and_combined_probe():
    # 正常对照
    assert _strict_equal({"n": 1}, {"n": 1}) is True
    assert _strict_equal({"ok": True}, {"ok": True}) is True
    assert _strict_equal({"n": 1}, {"n": 2}) is False

    # 攻击：反向 expected=int 1 vs actual=bool True
    assert _strict_equal(1, True) is False
    assert _strict_equal([1], [True]) is False
    assert _strict_equal({"n": 1}, {"n": True}) is False
    probe_rev = {"kind": "field_equals", "field": "cfg", "expected": {"n": 1}}
    assert IdempotentTransactionRunner.evaluate_probe(
        probe_rev, {"fields": {"cfg": {"n": True}}}) is False

    and_probe = {"kind": "and", "probes": [
        {"kind": "field_equals", "field": "a", "expected": 1},
        {"kind": "field_equals", "field": "b", "expected": {"ok": True}},
    ]}
    assert IdempotentTransactionRunner.evaluate_probe(
        and_probe, {"fields": {"a": 1, "b": {"ok": True}}}) is True
    assert IdempotentTransactionRunner.evaluate_probe(
        and_probe, {"fields": {"a": True, "b": {"ok": 1}}}) is False

    multi_action = {"op": "set_field", "fields": {"a": 1, "b": True}}
    assert IdempotentTransactionRunner.default_postcondition(
        multi_action, None, {"fields": {"a": 1, "b": True}}, {"ok": True}) is True
    assert IdempotentTransactionRunner.default_postcondition(
        multi_action, None, {"fields": {"a": True, "b": 0}}, {"ok": True}) is False
    assert IdempotentTransactionRunner.default_postcondition(
        multi_action, None, {"fields": {"a": True, "b": 1}}, {"ok": True}) is False


# ---------------------------------------------------------------------------
# n06 (P2)：TargetResolver._by_index 拒绝 bool / 非整浮点 / NaN / Inf
# ---------------------------------------------------------------------------
def _sample_elements() -> list[UIElement]:
    return [
        UIElement(index=0, name="关闭", control_type="Button", bbox=BBox(0, 0, 40, 20)),
        UIElement(index=1, name="删除", control_type="Button", bbox=BBox(100, 100, 60, 30)),
        UIElement(index=2, name="取消", control_type="Button", bbox=BBox(300, 100, 60, 30)),
    ]


def test_mm5_n06_by_index_bool_and_fraction_rejected():
    r = TargetResolver()
    els = _sample_elements()

    # 正常对照：合法整数索引 1 命中删除按钮，99 不命中
    ctrl = r.resolve(TargetRef("index", 1), els)
    assert ctrl.found is True and ctrl.element.index == 1 and ctrl.element.name == "删除"
    assert (ctrl.point.x, ctrl.point.y) == (130, 115)
    assert ctrl.reason == "index_match"
    assert r.resolve(TargetRef("index", 99), els).found is False

    # 攻击：True / False / 1.5 不得强转为 index 1
    for bad in (True, False, 1.5):
        res = r.resolve(TargetRef("index", bad), els)
        assert res.found is False, f"{bad!r} 不得命中索引"
        assert res.reason == "invalid_index_value"
        assert res.element is None and res.point is None

    # 整数值浮点 1.0 属补丁明确保留的合法整数语义
    integral = r.resolve(TargetRef("index", 1.0), els)
    assert integral.found is True and integral.element.index == 1


def test_mm5_n06_by_index_nan_inf_string_rejected_without_exception():
    r = TargetResolver()
    els = _sample_elements()
    assert r.resolve(TargetRef("index", 2), els).element.index == 2

    for bad in (float("nan"), float("inf"), float("-inf"), "abc", None):
        res = r.resolve(TargetRef("index", bad), els)  # 绝不抛 OverflowError/ValueError
        assert res.found is False
        assert res.reason in ("invalid_index_value", "index_not_found")
        assert res.element is None


# ---------------------------------------------------------------------------
# n08 (P2)：TargetResolver._by_bbox 拒绝 w/h <= 0
# ---------------------------------------------------------------------------
def test_mm5_n08_by_bbox_nonpositive_wh_rejected():
    r = TargetResolver()
    el = UIElement(index=1, name="确认", control_type="Button",
                   bbox=BBox(100, 100, 80, 30), automation_id="btn_confirm")
    els = [el]

    # 正常对照：正 bbox 命中元素与 bbox_direct
    ctrl = r.resolve(TargetRef.by_bbox(100, 100, 80, 30), els)
    assert ctrl.found is True and ctrl.element is el
    assert (ctrl.point.x, ctrl.point.y) == (140, 115)
    direct = r.resolve(TargetRef.by_bbox(500, 500, 40, 20), els)
    assert direct.found is True and direct.element is None and direct.reason == "bbox_direct"

    # 攻击：零宽/零高/负宽/负高均返回 found=False 与 invalid_bbox_value
    for val in ([10, 10, 0, 0], [100, 100, -50, -20], [10, 10, 0, 20], [10, 10, 20, 0]):
        res = r.resolve(TargetRef("bbox", val), els)
        assert res.found is False
        assert res.reason == "invalid_bbox_value"
        assert res.point is None and res.element is None


def test_mm5_n08_by_bbox_malformed_values_fail_closed():
    r = TargetResolver()
    els = [UIElement(index=1, name="确认", control_type="Button", bbox=BBox(100, 100, 80, 30))]
    assert r.resolve(TargetRef("bbox", [10, 10, 20, 20]), els).found is True

    for val in ([float("nan"), 0, 10, 10], [0, 0, float("inf"), 10],
                ["a", 0, 10, 10], [0, 0, 10], "bad"):
        res = r.resolve(TargetRef("bbox", val), els)
        assert res.found is False
        assert res.reason in ("malformed_value", "invalid_bbox_value")


# ---------------------------------------------------------------------------
# n11 (P2)：HybridGroundingRouter Tier1 UIA 节点 NaN/Inf bbox 安全降级
# ---------------------------------------------------------------------------
def _router_with_nodes(nodes, ocr_result=None):
    eng = FakeOcrEngine(result=ocr_result or RouterOcrResult())
    router = HybridGroundingRouter(StaticUIAProvider(nodes), ocr_provider=OcrProvider(engine=eng),
                                   max_rois=1, max_variants=1)
    return router, eng


def test_mm5_n11_tier1_nan_inf_bbox_degrades_without_crash():
    png = _make_png_bytes(200, 160)

    # 正常对照：合法 bbox 的 UIA 节点命中且不调用 OCR
    ctrl_node = UIANode(name="确认", role="Button", bbox=Rect(10, 20, 30, 40), automation_id="ok_btn")
    router_ctrl, eng_ctrl = _router_with_nodes([ctrl_node])
    cr = router_ctrl.ground("确认", screen_png_bytes=png)
    assert cr["found"] is True and cr["tier"] == "uia"
    assert (cr["x"], cr["y"]) == (25, 40) and cr["bbox"] == [10, 20, 40, 60]
    assert cr["ocr_calls"] == 0 and eng_ctrl.calls == []

    # 攻击：NaN / Inf / 非正宽 bbox 不抛 ValueError/OverflowError，不返回假命中，安全降级
    bad_boxes = [Rect(float("nan"), 10, 40, 20), Rect(float("inf"), 10, 40, 20),
                 Rect(10, 10, -5, 20)]
    for bb in bad_boxes:
        node = UIANode(name="确认", role="Button", bbox=bb, automation_id="bad_btn")
        router, _ = _router_with_nodes([node])
        res = router.ground("确认", screen_png_bytes=png)
        assert res["found"] is False
        assert res["tier"] == "exhausted"
        assert (res["x"], res["y"]) == (-1, -1)
        assert res["bbox"] is None
        assert res["reason"].startswith("uia_invalid_bbox")

        # 无截图时同样返回未命中降级结果而非崩溃
        res_no_png = router.ground("确认", screen_png_bytes=None)
        assert res_no_png["found"] is False
        assert res_no_png["reason"] == "uia_invalid_bbox|no_screen_available"


# ---------------------------------------------------------------------------
# n15 (P2)：Tier3 畸形 PNG / foveal.search 异常不逃逸裸异常
# ---------------------------------------------------------------------------
def test_mm5_n15_tier3_invalid_png_bytes_safe_exhausted():
    png_ok = _make_png_bytes(96, 64)

    # 正常对照：合法 PNG 无命中 → 安全 exhausted 且进入 Tier3
    router_ok, _ = _router_with_nodes([])
    cr = router_ok.ground("保存", screen_png_bytes=png_ok)
    assert cr["found"] is False and cr["tier"] == "exhausted"
    assert router_ok.stats["tier_attempts"]["tier3_foveal"] == 1

    # 攻击：非图片/截断/全零 PNG 字节不得让 UnidentifiedImageError 逃逸
    for bad in (b"not-a-png", png_ok[:12], b"\x00" * 32):
        router, _ = _router_with_nodes([])
        res = router.ground("保存", screen_png_bytes=bad)
        assert res["found"] is False
        assert res["tier"] == "exhausted"
        assert (res["x"], res["y"]) == (-1, -1)
        assert "foveal_error:" in res["reason"]
        assert router.stats["tier_attempts"]["tier3_foveal"] == 1


def test_mm5_n15_tier3_foveal_search_exception_caught(monkeypatch):
    png_ok = _make_png_bytes(96, 64)

    # 正常对照：foveal 正常返回未找到 dict 时走标准 exhausted 分支
    router_ctrl, _ = _router_with_nodes([])

    def ctrl_search(*args, **kwargs):
        return {"found": False, "bbox": None, "confidence": 0.0, "method": "none", "matched_text": ""}

    monkeypatch.setattr(router_ctrl.foveal, "search", ctrl_search)
    ctrl = router_ctrl.ground("保存", screen_png_bytes=png_ok)
    assert ctrl["found"] is False and ctrl["tier"] == "exhausted"
    assert "foveal_error:" not in ctrl["reason"]

    # 攻击：foveal.search 直接抛 UnidentifiedImageError 或畸形输入异常均被捕获降级
    for exc in (UnidentifiedImageError("cannot identify image file"),
                OSError("broken data stream"), ValueError("malformed size")):
        router, _ = _router_with_nodes([])

        def bad_search(*args, _exc=exc, **kwargs):
            raise _exc

        monkeypatch.setattr(router.foveal, "search", bad_search)
        res = router.ground("保存", screen_png_bytes=png_ok)
        assert res["found"] is False
        assert res["tier"] == "exhausted"
        assert f"foveal_error:{type(exc).__name__}" in res["reason"]


# ---------------------------------------------------------------------------
# n16 (P2)：render_scale=Inf/NaN/<=0 拒绝而非塌缩 (0,0) 假命中
# ---------------------------------------------------------------------------
def test_mm5_n16_render_scale_inf_and_nan_rejected():
    png_ctrl = _make_png_bytes(400, 300, ink_bands=[(200, 100, 280, 140)])
    ocr_ctrl = RouterOcrResult(text="保存", lines=[RouterOcrLineBox("保存", Rect(200, 100, 80, 40), [])])

    # 正常对照：render_scale=2.0 正确映射回逻辑坐标 (120,60)
    router_ctrl, _ = _router_with_nodes([], ocr_ctrl)
    ctrl = router_ctrl.ground("保存", screen_png_bytes=png_ctrl, context={"render_scale": 2.0})
    assert ctrl["found"] is True and ctrl["tier"] == "ocr_coarse"
    assert (ctrl["x"], ctrl["y"]) == (120, 60) and ctrl["bbox"] == [100, 50, 140, 70]

    # 攻击：render_scale=Inf/NaN/<=0 明确抛 ValueError，绝不返回 (0,0) bbox=[0,0,1,1] 假命中
    ocr_atk = RouterOcrResult(text="保存", lines=[RouterOcrLineBox("保存", Rect(100, 50, 40, 20), [])])
    png_atk = _make_png_bytes(400, 300, ink_bands=[(100, 50, 140, 70)])
    for s in (float("inf"), float("-inf"), float("nan"), 0.0, -2.0):
        router, eng = _router_with_nodes([], ocr_atk)
        with pytest.raises(ValueError, match="render_scale"):
            router.ground("保存", screen_png_bytes=png_atk, context={"render_scale": s})
        assert eng.calls == [], "非法 render_scale 应在任何 OCR/dispatch 前拒绝"


# ---------------------------------------------------------------------------
# n20 (P1)：ocr.grounding 显式 scale=1.0 覆盖 ocr_result.scale=2.0
# ---------------------------------------------------------------------------
def test_mm5_n20_effective_scale_explicit_one():
    r = _ocr_result_scale_2()
    box = BBox(160, 300, 120, 40)

    # 正常对照：显式 2.0 / 默认省略 / 显式 4.0 行为不变
    assert effective_scale(r, 2.0) == 2.0
    assert map_ocr_bbox_for_click(box, r, scale=2.0) == BBox(80, 150, 60, 20)
    assert map_ocr_bbox_for_click(box, r) == BBox(80, 150, 60, 20)
    assert map_ocr_bbox_for_click(box, r, scale=4.0) == BBox(40, 75, 30, 10)

    # 攻击：显式 scale=1.0 必须优先于 ocr_result.scale=2.0
    assert effective_scale(r, 1.0) == 1.0
    assert map_ocr_bbox_for_click(box, r, scale=1.0) == BBox(160, 300, 120, 40)


def test_mm5_n20_explicit_scale_one_click_and_screen_mapping():
    r = _ocr_result_scale_2()
    box = BBox(160, 300, 120, 40)

    # 正常对照：默认省略 scale 时沿用 r.scale=2.0 映射
    ctrl_pt = resolve_click_point("保存", r)
    assert ctrl_pt["found"] is True
    assert (ctrl_pt["x"], ctrl_pt["y"]) == (110, 160)
    assert ctrl_pt["bbox_screen"] == [80, 150, 60, 20]

    # 攻击：显式 scale=1.0 时点击点与屏幕框不缩半，且不修改原 OcrResult
    click = resolve_click_point("保存", r, scale=1.0)
    assert click["found"] is True
    assert (click["x"], click["y"]) == (220, 320)
    assert click["bbox_screen"] == [160, 300, 120, 40]

    mapped = map_ocr_result_to_screen(r, scale=1.0)
    assert mapped.scale == 1.0
    assert mapped.lines[0].bbox == BBox(160, 300, 120, 40)
    assert r.scale == 2.0 and r.lines[0].bbox == box


# ---------------------------------------------------------------------------
# n21 (P2)：OCR 坐标映射 scale=Inf/NaN 拒绝，绝不产出 (0,0,0,0) 零面积框
# ---------------------------------------------------------------------------
def test_mm5_n21_scale_inf_nan_rejected_in_mapping():
    box = BBox(10, 10, 5, 5)

    # 正常对照：scale=1.25 正常映射且两实现一致
    ctrl_coords = map_bbox_to_screen_coords(box, None, scale=1.25)
    ctrl_types = map_bbox_to_screen(box, None, scale=1.25)
    assert ctrl_coords == BBox(8, 8, 4, 4)
    assert ctrl_types == ctrl_coords

    # 攻击：Inf/-Inf/NaN 均抛 ValueError，绝不返回零面积 BBox(0,0,0,0)
    for s in (float("inf"), float("-inf"), float("nan"), 0.0, -1.0):
        with pytest.raises(ValueError):
            map_bbox_to_screen_coords(box, None, scale=s)
        with pytest.raises(ValueError):
            map_bbox_to_screen(box, None, scale=s)


def test_mm5_n21_effective_scale_nan_inf_rejected():
    r = _ocr_result_scale_2()

    # 正常对照
    assert effective_scale(r, 1.25) == 1.25
    assert effective_scale(r) == 2.0

    # 攻击：显式 NaN/Inf 不再静默回落到 r.scale 或接受 Inf；ocr_result.scale 非有限也拒绝
    for s in (float("nan"), float("inf"), float("-inf"), 0.0):
        with pytest.raises(ValueError):
            effective_scale(r, s)

    bad_r = _ocr_result_scale_2()
    bad_r.scale = float("nan")
    with pytest.raises(ValueError):
        effective_scale(bad_r)
