# -*- coding: utf-8 -*-
"""反馈 `prompt_not_in_box_after_channels`（WBCN / Electron contenteditable）回归测试。

全部离线 mock：模拟 Chromium 渲染窗口的 WM_CHAR / VK_RETURN 消息响应与 React 异步状态，
绝不发送真实键鼠或窗口消息。
"""
from __future__ import annotations

import pytest

from neurocu.contracts import BBox, UIElement
from neurocu.drivers.adaptive_input import (
    VK_BACK,
    VK_CONTROL,
    VK_RETURN,
    WM_CHAR,
    WM_KEYDOWN,
    WM_LBUTTONUP,
    AdaptiveInputDriver,
)

MAIN_HWND = 1001
RENDER_HWND = 3003
TITLE = "WBCN Client"


def _edit_el() -> UIElement:
    return UIElement(
        index=1, name="", control_type="Edit", bbox=BBox(200, 900, 800, 120),
        hwnd=RENDER_HWND, patterns=("Value",),
    )


def _make_driver(monkeypatch, state, *, read_value_fn=None, cls_name="Chrome_RenderWidgetHostHWND"):
    d = AdaptiveInputDriver(
        allow_real_input=True,
        allowed_title_prefixes=("WBCN",),
        char_delay_s=0.0,
        readback_timeout_s=0.25,
        readback_poll_interval_s=0.01,
    )
    monkeypatch.setattr(d, "_window_title", lambda h: TITLE)
    monkeypatch.setattr(d, "_class_name", lambda h: cls_name)
    monkeypatch.setattr(d, "_is_window", lambda h: True)
    monkeypatch.setattr(d, "_focus_hwnd", lambda h: None)
    monkeypatch.setattr(d, "_find_target_hwnd_for_wm", lambda m, t, e: RENDER_HWND)
    monkeypatch.setattr(d, "_screen_to_client", lambda h, x, y: (int(x), int(y)))

    class _P:
        def scan(self, hwnd=None, **kw):
            return [_edit_el()], MAIN_HWND

        def read_value(self, target, hwnd_hint=0, timeout_s=2.5):
            return read_value_fn() if read_value_fn is not None else state["val"]

        def invoke_control(self, target, use_value=False, text="", hwnd_hint=0, timeout_s=3.0):
            if use_value:
                state["val"] = text
                return (True, True, "ok")
            return (False, False, "unsupported")

    d._proprio = _P()

    posted = []

    def fake_post(hwnd, msg, wp, lp):
        posted.append((hwnd, msg, wp, lp))
        return True

    monkeypatch.setattr(d, "_post_msg", fake_post)
    monkeypatch.setattr(d, "_send_msg", lambda h, m, w, l: 0)
    return d, posted


def test_multiline_wm_char_builtin_readback_matches_newline_safe_expected(monkeypatch):
    # 根因 A：WM_CHAR 防误发剥离了换行，但回读期望值仍带 \n，导致 100% 误判 prompt_not_in_box
    state = {"val": ""}
    d, posted = _make_driver(monkeypatch, state)
    d._channel_a_uia_setvalue = lambda *a, **k: (False, "disabled_for_test")

    orig_post = d._post_msg

    def chrome_post(hwnd, msg, wp, lp):
        orig_post(hwnd, msg, wp, lp)
        if msg == WM_KEYDOWN and wp == VK_BACK:
            state["val"] = ""
        elif msg == WM_CHAR and wp != 1:
            state["val"] += chr(wp)
        return True

    monkeypatch.setattr(d, "_post_msg", chrome_post)
    prompt = "line1\nline2\r\nline3"
    r = d.set_text(MAIN_HWND, prompt, mode="replace", target_el=_edit_el(), edit_hwnd=RENDER_HWND)
    assert r.verified is True and r.status == "verified"
    assert state["val"] == "line1line2line3"
    assert not any(m == WM_CHAR and wp in (10, 13) for _, m, wp, _ in posted)


def test_contenteditable_zero_width_bom_readback_is_normalized(monkeypatch):
    # 根因 B：Chromium contenteditable 回读带 \ufeff / \u200b，精确比较误判未写入
    state = {"val": ""}
    d, _ = _make_driver(
        monkeypatch, state,
        read_value_fn=lambda: ("\ufeff" + state["val"] + "\u200b") if state["val"] else "",
    )
    r = d.set_text(MAIN_HWND, "模型测试 prompt", mode="replace", target_el=_edit_el(), edit_hwnd=RENDER_HWND)
    assert r.verified is True
    assert [a["channel"] for a in r.attempts] == ["text_guard", "UIA_Value_SetValue"]


def test_async_react_delayed_readback_polls_without_duplicate_channel_writes(monkeypatch):
    # 根因 C：React/Electron 异步更新 DOM，单次立即回读读到旧值 -> 轮询窗口内自愈且不重打通道 B
    state = {"val": "", "reads_after_set": 0, "pending": None}

    class _P:
        def scan(self, hwnd=None, **kw):
            return [_edit_el()], MAIN_HWND

        def invoke_control(self, target, use_value=False, text="", hwnd_hint=0, timeout_s=3.0):
            state["pending"] = text
            return (True, True, "ok")

        def read_value(self, target, hwnd_hint=0, timeout_s=2.5):
            if state["pending"] is not None and state["reads_after_set"] < 3:
                state["reads_after_set"] += 1
                return state["val"]
            if state["pending"] is not None:
                state["val"] = state["pending"]
                state["pending"] = None
            return state["val"]

    d, posted = _make_driver(monkeypatch, state)
    d._proprio = _P()
    r = d.set_text(MAIN_HWND, "async prompt", mode="replace", target_el=_edit_el(), edit_hwnd=RENDER_HWND)
    assert r.verified is True
    assert [a["channel"] for a in r.attempts] == ["text_guard", "UIA_Value_SetValue"]
    assert state["val"] == "async prompt"


def test_append_partial_channel_a_only_types_missing_suffix(monkeypatch):
    # 根因 D：通道 A 部分写入后验证失败，通道 B 在已有部分文本上整段重打 -> 重复文本导致永远验证失败
    state = {"val": "draft:"}

    class _P:
        def scan(self, hwnd=None, **kw):
            return [_edit_el()], MAIN_HWND

        def read_value(self, target, hwnd_hint=0, timeout_s=2.5):
            return state["val"]

        def invoke_control(self, target, use_value=False, text="", hwnd_hint=0, timeout_s=3.0):
            if use_value:
                state["val"] = "draft:NE"  # 部分写入
                return (True, True, "ok")
            return (True, True, "ok")

    d, posted = _make_driver(monkeypatch, state, read_value_fn=lambda: state["val"])
    d._proprio = _P()
    d.readback_timeout_s = 0.05

    orig_post = d._post_msg

    def chrome_post(hwnd, msg, wp, lp):
        orig_post(hwnd, msg, wp, lp)
        if msg == WM_CHAR and wp != 1:
            state["val"] += chr(wp)
        return True

    monkeypatch.setattr(d, "_post_msg", chrome_post)
    # Chrome 渲染窗口走 WM_CHAR 追加通道
    r = d.set_text(
        MAIN_HWND, "NEW", mode="append", target_el=_edit_el(), edit_hwnd=RENDER_HWND,
        prefer_wm_char=False,
    )
    # 通道 A 失败后通道 B 基于 base_b="draft:NE" 只补 "W"
    assert r.verified is True
    assert state["val"] == "draft:NEW"
    wm_typed = "".join(chr(wp) for _, m, wp, _ in posted if m == WM_CHAR and wp != 1)
    assert wm_typed == "W"


def _wire_react_chat(monkeypatch, d, dom, *, enter_clears=True):
    """把 mock 消息接到一个 React 受控聊天状态机上。"""
    monkeypatch.setattr(d, "_class_name", lambda h: "Chrome_RenderWidgetHostHWND")

    def fake_post(hwnd, msg, wp, lp):
        if msg == WM_LBUTTONUP:
            dom["focused"] = True
        elif msg == WM_KEYDOWN and wp == VK_BACK and dom["focused"]:
            dom["val"] = ""
        elif msg == WM_CHAR and wp != 1 and dom["focused"]:
            dom["val"] += chr(wp)
        elif msg == WM_KEYDOWN and wp == VK_RETURN and dom["focused"]:
            if enter_clears and dom["val"]:
                dom["messages"].append(dom["val"])
                dom["val"] = ""
        return True

    monkeypatch.setattr(d, "_post_msg", fake_post)
    return fake_post


def test_send_prompt_wbcn_success_clears_box_and_verifies(monkeypatch):
    dom = {"val": "", "focused": False, "messages": []}
    d, _ = _make_driver(monkeypatch, dom, read_value_fn=lambda: dom["val"])
    _wire_react_chat(monkeypatch, d, dom)

    out = d.send_prompt(
        MAIN_HWND, "请帮我整理本周周报", client="WBCN", model="Hy4.1 flash",
        edit_hwnd=RENDER_HWND, submit=True,
    )
    assert out["sent"] is True and out["verified"] is True
    assert out["client"] == "WBCN" and out["model"] == "Hy4.1 flash"
    assert out["info"] == "prompt_sent_and_box_cleared"
    assert dom["messages"] == ["请帮我整理本周周报"] and dom["val"] == ""
    # Electron chat_mode 自动优先 WM_CHAR，跳过不同步 React 状态的 UIA SetValue
    chans = [a["channel"] for a in out["attempts"] if not a.get("skipped")]
    assert "WM_CHAR" in chans


def test_send_prompt_chat_multiline_newlines_sanitized_and_verified(monkeypatch):
    dom = {"val": "", "focused": False, "messages": []}
    d, _ = _make_driver(monkeypatch, dom, read_value_fn=lambda: dom["val"])
    _wire_react_chat(monkeypatch, d, dom)

    out = d.dispatch_prompt(  # 别名同样可用
        MAIN_HWND, "第一行\n第二行", client="WBCN", edit_hwnd=RENDER_HWND, chat_mode=True,
    )
    assert out["sent"] is True and dom["messages"] == ["第一行 第二行"]


def test_send_prompt_react_rollback_before_enter_never_sends_blindly(monkeypatch):
    # 根因 E：SetValue/WM_CHAR 后 DOM 短暂有文本，React 异步回滚清空 -> 回车前复核查住，绝不盲按 Enter
    dom = {"val": "", "focused": False, "messages": []}
    d, posted = _make_driver(monkeypatch, dom, read_value_fn=lambda: dom["val"])
    _wire_react_chat(monkeypatch, d, dom)

    real_read = d._read_text_best
    seen_once = {"done": False}

    def rollback_after_first_match(target, edit_hwnd, main_hwnd):
        val = real_read(target, edit_hwnd, main_hwnd)
        if not seen_once["done"] and val == "会回滚的 prompt":
            seen_once["done"] = True
            dom["val"] = ""  # 第一次验证通过后 React 立刻回滚清空输入框
        return val

    monkeypatch.setattr(d, "_read_text_best", rollback_after_first_match)
    out = d.send_prompt(
        MAIN_HWND, "会回滚的 prompt", client="WBCN", model="Hy4.1 flash",
        edit_hwnd=RENDER_HWND, submit=True, confirm_overwrite=True,
    )
    assert out["sent"] is False and out["verified"] is False
    assert out["info"] == "prompt_not_in_box_before_submit"
    assert not any(m == WM_KEYDOWN and wp == VK_RETURN for _, m, wp, _ in posted)
    assert dom["messages"] == []


def test_send_prompt_reports_unsent_when_prompt_still_in_box_after_enter(monkeypatch):
    # Enter 消息投递成功但框内文本未清（React 未同步/发送按钮未启用）：如实返回 sent=False
    dom = {"val": "", "focused": False, "messages": []}
    d, _ = _make_driver(monkeypatch, dom, read_value_fn=lambda: dom["val"])
    _wire_react_chat(monkeypatch, d, dom, enter_clears=False)

    out = d.send_prompt(
        MAIN_HWND, "发不出去的 prompt", client="WBCN", model="Hy4.1 flash",
        edit_hwnd=RENDER_HWND, submit=True, submit_timeout_s=0.12,
    )
    assert out["sent"] is False and out["verified"] is False
    assert out["info"] == "prompt_still_in_box_after_submit"
    assert dom["messages"] == []


def test_send_prompt_box_partial_residue_after_enter_is_not_reported_sent(monkeypatch):
    # Enter 后框内残留部分内容（并非原 prompt 但也不是清空）：绝不能冒充 prompt_sent_and_box_cleared
    dom = {"val": "", "focused": False, "messages": []}
    d, _ = _make_driver(monkeypatch, dom, read_value_fn=lambda: dom["val"])
    _wire_react_chat(monkeypatch, d, dom)

    def partial_post(hwnd, msg, wp, lp):
        if msg == WM_KEYDOWN and wp == VK_RETURN and dom["val"]:
            dom["val"] = "残留"
        return True

    # 先正常写入，再把 Enter 行为换成部分残留
    real_post = _wire_react_chat(monkeypatch, d, dom)
    monkeypatch.setattr(d, "_post_msg", lambda h, m, w, l: (
        partial_post(h, m, w, l) if (m == WM_KEYDOWN and w == VK_RETURN) else real_post(h, m, w, l)
    ))
    out = d.send_prompt(
        MAIN_HWND, "部分残留 prompt", client="WBCN", edit_hwnd=RENDER_HWND,
        submit=True, submit_timeout_s=0.1,
    )
    assert out["sent"] is False and out["verified"] is False
    assert out["info"] == "prompt_submit_unverified"


def test_send_prompt_dry_run_never_sends(monkeypatch):
    d = AdaptiveInputDriver(allow_real_input=False)
    out = d.send_prompt(MAIN_HWND, "hello", client="WBCN")
    assert out["sent"] is False and out["info"] == "dry_run"
