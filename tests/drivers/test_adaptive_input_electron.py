# -*- coding: utf-8 -*-
"""R4.2 实战迭代新增单测：Electron/Chromium 输入与点击适配、占位符识别、UIA 动作模式级联。
全部离线 mock，不发送真实输入。"""
from __future__ import annotations

import pytest

import neurocu.proprio.uia_win as uia_mod
from neurocu.contracts import BBox, UIElement
from neurocu.drivers.adaptive_input import (
    VK_A,
    VK_BACK,
    VK_CONTROL,
    VK_RETURN,
    WM_CHAR,
    WM_KEYDOWN,
    WM_KEYUP,
    WM_MOUSEMOVE,
    AdaptiveInputDriver,
    _is_placeholder_text,
)
from neurocu.drivers.adaptive_input import EM_SETSEL  # noqa: F401

MAIN_HWND = 1001
RENDER_HWND = 3003
EDIT_HWND = 2002
TITLE_OK = "WorkBuddy"


def make_chrome_driver(monkeypatch, *, cls_name="Chrome_RenderWidgetHostHWND", initial_val="", invoke_ok=False):
    d = AdaptiveInputDriver(
        allow_real_input=True,
        allowed_title_prefixes=("WorkBuddy",),
        char_delay_s=0.0,
    )
    state = {"val": initial_val}
    events = []
    monkeypatch.setattr(d, "_window_title", lambda hwnd: TITLE_OK)
    monkeypatch.setattr(d, "_class_name", lambda hwnd: cls_name)
    monkeypatch.setattr(d, "_is_window", lambda hwnd: True)
    monkeypatch.setattr(d, "_focus_hwnd", lambda hwnd: None)

    class _P:
        def scan(self, hwnd=None, **kw):
            return [], 0

        def read_value(self, target, hwnd_hint=0, timeout_s=2.5):
            return state["val"]

        def invoke_control(self, target, use_value=False, text="", hwnd_hint=0, timeout_s=3.0):
            if use_value and invoke_ok:
                state["val"] = text
                return (True, True, "ok")
            return (False, True, "SetValue ignored by contenteditable")

    d._proprio = _P()

    def fake_send(hwnd, msg, wp, lp):
        events.append(("send", hwnd, msg, wp, lp))
        return 0

    def fake_post(hwnd, msg, wp, lp):
        events.append(("post", hwnd, msg, wp, lp))
        # 模拟 Chromium contenteditable 对 Ctrl+A / Backspace 与 WM_CHAR 的真实响应
        if msg == WM_CHAR and wp != 1:
            state["val"] += chr(wp)
        elif msg == WM_KEYDOWN and wp == VK_BACK:
            state["val"] = ""
        return True

    monkeypatch.setattr(d, "_send_msg", fake_send)
    monkeypatch.setattr(d, "_post_msg", fake_post)
    return d, state, events


def test_placeholder_detection_double_condition():
    assert _is_placeholder_text("\ufeff\n今天帮你做些什么？@ 添加上下文，/调用技能与指令") is True
    assert _is_placeholder_text("\ufeff用户正文里没有占位提示语") is False  # 只有 BOM 无提示语不误判
    # 真实用户正文不以 \ufeff 开头，绝不误判
    assert _is_placeholder_text("今天帮你做些什么——这句话是用户正文") is False
    assert _is_placeholder_text("请输入用户名：张三") is False
    assert _is_placeholder_text("") is False


def test_placeholder_old_value_treated_as_empty_for_replace(monkeypatch):
    ph = "\ufeff\n今天帮你做些什么？@ 添加上下文，/调用技能与指令"
    d, state, events = make_chrome_driver(monkeypatch, initial_val=ph, invoke_ok=False)
    el = UIElement(index=1, name="", control_type="Edit", bbox=BBox(682, 930, 856, 128), hwnd=0, patterns=("Value",))
    r = d.set_text(MAIN_HWND, "你好 WorkBuddy", mode="replace", target_el=el, edit_hwnd=RENDER_HWND, confirm_overwrite=False)
    assert r.verified and r.status == "verified"
    assert state["val"] == "你好 WorkBuddy"
    b = [a for a in r.attempts if a["channel"] == "WM_CHAR"][0]
    assert b["ctrl_a_backspace_sent"] is True


def test_chromium_replace_sends_ctrl_a_backspace_after_em_setsel(monkeypatch):
    d, state, events = make_chrome_driver(monkeypatch, initial_val="旧内容残留", invoke_ok=False)
    el = UIElement(index=1, name="", control_type="Edit", bbox=BBox(0, 0, 500, 100), hwnd=RENDER_HWND, patterns=("Value",))
    r = d.set_text(MAIN_HWND, "新内容", mode="replace", target_el=el, confirm_overwrite=True)
    assert r.verified
    assert state["val"] == "新内容"
    posts = [e for e in events if e[0] == "post"]
    ctrl_idx = next(i for i, e in enumerate(posts) if e[2] == WM_KEYDOWN and e[3] == VK_CONTROL)
    bs_idx = next(i for i, e in enumerate(posts) if e[2] == WM_KEYDOWN and e[3] == VK_BACK)
    first_char_idx = next(i for i, e in enumerate(posts) if e[2] == WM_CHAR and e[3] != 1)
    assert ctrl_idx < bs_idx < first_char_idx


def test_native_edit_replace_does_not_send_ctrl_a_sequence(monkeypatch):
    d, state, events = make_chrome_driver(monkeypatch, cls_name="Edit", initial_val="abc", invoke_ok=False)
    el = UIElement(index=1, name="e", control_type="Edit", bbox=BBox(0, 0, 200, 30), hwnd=EDIT_HWND, patterns=("Value",))
    # Edit 类不模拟 WM_CHAR 自动改 state，单独提供 verify_fn 验证消息序列
    r = d.set_text(MAIN_HWND, "xyz", mode="replace", target_el=el, confirm_overwrite=True, verify_fn=lambda s: True)
    assert r.verified
    assert not any(e[0] == "post" and e[2] == WM_KEYDOWN and e[3] == VK_CONTROL for e in events)


def test_wm_gettext_empty_on_chromium_treated_as_unknown_not_empty(monkeypatch):
    d, state, events = make_chrome_driver(monkeypatch, initial_val=None)
    # target_el=None 时走 WM_GETTEXT 分支；模拟 Chromium 返回长度 0
    monkeypatch.setattr(d, "_send_msg", lambda h, m, w, l: 0)
    val = d._read_text_best(None, RENDER_HWND, MAIN_HWND)
    assert val is None  # 防止把「读取盲区」误判为「输入框为空」


def test_click_uia_element_with_hwnd0_routes_to_render_hwnd_and_bbox_center(monkeypatch):
    d, state, events = make_chrome_driver(monkeypatch)
    monkeypatch.setattr(d, "_find_render_hwnd", lambda main_hwnd: RENDER_HWND)
    monkeypatch.setattr(d, "_screen_to_client", lambda hwnd, sx, sy: (int(sx) - 100, int(sy) - 50))
    el = UIElement(index=2, name="新建任务", control_type="TabItem", bbox=BBox(64, 232, 512, 64), hwnd=0, patterns=("SelectionItem",))
    r = d.click(MAIN_HWND, target_el=el, verify_fn=lambda: True)
    assert r.verified
    mouse_posts = [e for e in events if e[0] == "post" and e[1] == RENDER_HWND]
    types = [e[2] for e in mouse_posts]
    assert WM_MOUSEMOVE in types
    assert types.index(WM_MOUSEMOVE) < types.index(0x0201) < types.index(0x0202)
    att = [a for a in r.attempts if a["channel"] == "PostMessage_MouseClick"][0]
    # bbox 屏幕中心 = (64+256, 232+32) = (320, 264) → 减渲染原点 (100, 50) = (220, 214)
    assert att["client_xy_in_target"] == [220, 214]
    assert att["target_hwnd"] == RENDER_HWND


def test_press_enter_respects_whitelist_and_posts_vk_return(monkeypatch):
    d, state, events = make_chrome_driver(monkeypatch)
    r_dry = AdaptiveInputDriver(allow_real_input=False).press_enter(MAIN_HWND, target_hwnd=RENDER_HWND)
    assert r_dry.verdict == "dry_run" and r_dry.meta["real_input_sent"] is False
    r = d.press_enter(MAIN_HWND, target_hwnd=RENDER_HWND)
    assert r.meta["dispatch_ok"] is True
    kd = [e for e in events if e[0] == "post" and e[2] == WM_KEYDOWN and e[3] == VK_RETURN]
    ku = [e for e in events if e[0] == "post" and e[2] == WM_KEYUP and e[3] == VK_RETURN]
    assert len(kd) == 1 and len(ku) == 1
    monkeypatch.setattr(d, "_window_title", lambda hwnd: "SecretOtherWindow" if hwnd == 999999 else TITLE_OK)
    with pytest.raises(PermissionError):
        d.press_enter(999999, target_hwnd=RENDER_HWND)  # 非白名单窗口标题拦截


def test_uia_invoke_or_set_cascades_invoke_then_selectionitem_then_toggle(monkeypatch):
    sess = object.__new__(uia_mod._UiaSession)
    monkeypatch.setattr(sess, "find_live_element", lambda target, hwnd_hint, timeout_s: 0x1000)
    released = []
    monkeypatch.setattr(uia_mod, "_release", lambda addr: released.append(addr))

    pat_map = {}

    def fake_get_pattern(el_addr, pid, iid):
        return pat_map.get(pid, 0)

    monkeypatch.setattr(sess, "_get_pattern", fake_get_pattern)

    calls = []

    def fake_vtable(pat_addr, slot, *a):
        calls.append((pat_addr, slot))
        return lambda *args: 0

    monkeypatch.setattr(uia_mod, "_vtable_method", fake_vtable)

    tgt = UIElement(index=1, name="新建任务", control_type="TabItem", bbox=BBox(0, 0, 10, 10), hwnd=0, patterns=("SelectionItem",))

    # 1) 仅 SelectionItem：走 Select
    pat_map.clear()
    pat_map[uia_mod.PATTERN_SELECTION_ITEM_ID] = 0x2222
    ok, found, msg = sess.invoke_or_set(tgt, False, "", 0, 1.0)
    assert (ok, found) == (True, True) and "SelectionItemPattern.Select" in msg
    assert calls == [(0x2222, 3)] and 0x2222 in released

    # 2) Invoke 与 Toggle 都有：优先 Invoke
    calls.clear()
    pat_map[uia_mod.PATTERN_INVOKE_ID] = 0x1111
    pat_map[uia_mod.PATTERN_TOGGLE_ID] = 0x3333
    ok, found, msg = sess.invoke_or_set(tgt, False, "", 0, 1.0)
    assert ok and "InvokePattern.Invoke" in msg
    assert calls == [(0x1111, 3)]

    # 3) 仅 Toggle：走 Toggle
    calls.clear()
    pat_map.clear()
    pat_map[uia_mod.PATTERN_TOGGLE_ID] = 0x3333
    ok, found, msg = sess.invoke_or_set(tgt, False, "", 0, 1.0)
    assert ok and "TogglePattern.Toggle" in msg
    assert calls == [(0x3333, 3)]

    # 4) 全不支持：found=False 如实返回（让上层降级鼠标通道）
    pat_map.clear()
    ok, found, msg = sess.invoke_or_set(tgt, False, "", 0, 1.0)
    assert ok is False and found is False and "unsupported" in msg


def test_verify_timeout_window_prevents_double_click_on_async_react(monkeypatch):
    d, state, events = make_chrome_driver(monkeypatch)
    d.verify_timeout_s = 0.5
    monkeypatch.setattr(d, "_find_render_hwnd", lambda main_hwnd: RENDER_HWND)
    el = UIElement(index=1, name="发送", control_type="Button", bbox=BBox(1482, 1058, 64, 64), hwnd=0, patterns=("Invoke",))
    # 模拟 React 异步更新：第一次立即查询 False，0.15s 后才变为 True（仅 UIA_Invoke 一次成功，不触发鼠标二次点击）
    calls = {"n": 0}

    def async_dom_ready():
        calls["n"] += 1
        return calls["n"] >= 3

    # invoke_control 返回 True（dispatch_ok True）让 verify_fn 走 UIA_Invoke 通道后校验
    d._proprio = type("P", (), {
        "invoke_control": lambda self, target, use_value=False, text="", hwnd_hint=0, timeout_s=3.0: (True, True, "ok")
    })()
    r = d.click(MAIN_HWND, target_el=el, verify_fn=async_dom_ready)
    assert r.verified
    assert [a["channel"] for a in r.attempts] == ["UIA_Invoke"]
    assert not any(e[0] == "post" and e[2] in (0x0201, 0x0202) for e in events)


def test_prefer_wm_char_skips_uia_setvalue_for_react_state_sync(monkeypatch):
    d, state, events = make_chrome_driver(monkeypatch, initial_val="", invoke_ok=True)
    el = UIElement(index=1, name="", control_type="Edit", bbox=BBox(0, 0, 500, 100), hwnd=RENDER_HWND, patterns=("Value",))
    r = d.set_text(MAIN_HWND, "触发真实input事件", mode="replace", target_el=el, edit_hwnd=RENDER_HWND, prefer_wm_char=True)
    assert r.verified and state["val"] == "触发真实input事件"
    chans = [a["channel"] for a in r.attempts]
    assert "WM_CHAR" in chans
    uia_a = [a for a in r.attempts if a["channel"] == "UIA_Value_SetValue"][0]
    assert uia_a.get("skipped") is True
    assert b"prefer_wm_char" in b"prefer_wm_char"


def test_chromium_wm_char_clicks_input_first_to_establish_dom_focus(monkeypatch):
    d, state, events = make_chrome_driver(monkeypatch, initial_val="", invoke_ok=False)
    # 模拟真实 Electron 行为：未点击聚焦输入框时 WM_CHAR 不进输入框，点击后获得焦点才接收字符
    dom = {"focused": False}

    orig_post = d._post_msg

    def focus_aware_post(hwnd, msg, wp, lp):
        if msg == 0x0202:  # WM_LBUTTONUP 点击完成 → DOM 聚焦
            dom["focused"] = True
        if msg == WM_CHAR and wp != 1:
            if not dom["focused"]:
                return True  # 消息投递成功但无焦点时 Chromium 丢弃字符
            state["val"] += chr(wp)
            return True
        if msg == WM_KEYDOWN and wp == VK_BACK and dom["focused"]:
            state["val"] = ""
        return orig_post(hwnd, msg, wp, lp)

    monkeypatch.setattr(d, "_post_msg", focus_aware_post)
    monkeypatch.setattr(d, "_screen_to_client", lambda h, sx, sy: (int(sx) - 10, int(sy) - 10))
    el = UIElement(index=1, name="", control_type="Edit", bbox=BBox(682, 930, 856, 128), hwnd=0, patterns=("Value",))
    r = d.set_text(MAIN_HWND, "聚焦后才打得进", mode="replace", target_el=el, edit_hwnd=RENDER_HWND, prefer_wm_char=True)
    assert r.verified and state["val"] == "聚焦后才打得进"
    b = [a for a in r.attempts if a["channel"] == "WM_CHAR"][0]
    assert b["dom_focus_click"] is True
