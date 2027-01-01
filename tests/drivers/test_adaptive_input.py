# -*- coding: utf-8 -*-
"""AdaptiveInputDriver 离线单元测试：全部使用 FakeProprio 与 Win32 薄封装 mock，不发送真实输入。"""
from __future__ import annotations

import pytest

from neurocu.contracts import ActionType, BBox, MotorAction, UIElement
from neurocu.drivers.adaptive_input import (
    BM_CLICK,
    EM_SETSEL,
    MK_LBUTTON,
    WM_CHAR,
    WM_LBUTTONDOWN,
    WM_LBUTTONUP,
    AdaptiveInputDriver,
    make_client_lparam,
)

MAIN_HWND = 1001
EDIT_HWND = 2002
TITLE_OK = "adaptive_test_target.txt - Notepad"


def make_el(hwnd: int = EDIT_HWND, ctype: str = "Edit", patterns=("Value",)) -> UIElement:
    return UIElement(
        index=1, name="文本编辑器", control_type=ctype,
        bbox=BBox(10, 10, 400, 300), hwnd=hwnd, patterns=tuple(patterns),
    )


class FakeProprio:
    def __init__(self, els=None, reads=None, invoke_results=None, default_read=""):
        self.els = list(els) if els is not None else [make_el()]
        self.reads = list(reads) if reads is not None else []
        self.default_read = default_read
        self.invoke_results = list(invoke_results) if invoke_results is not None else [(True, True, "ok")]
        self.invoke_calls: list[dict] = []
        self.scan_calls = 0

    def scan(self, hwnd=None, **kw):
        self.scan_calls += 1
        return list(self.els), {}

    def read_value(self, target, hwnd_hint=0, timeout_s=2.5):
        if self.reads:
            return self.reads.pop(0)
        return self.default_read

    def invoke_control(self, target, use_value=False, text=None, hwnd_hint=0, timeout_s=3.0, **kw):
        self.invoke_calls.append({"use_value": use_value, "text": text, "target": target, "hwnd_hint": hwnd_hint})
        if self.invoke_results:
            item = self.invoke_results.pop(0)
            if isinstance(item, Exception):
                raise item
            return item
        return (True, True, "ok")


@pytest.fixture
def harness(monkeypatch):
    def _make(
        allow=True,
        prefixes=("adaptive_test_target.txt",),
        hw=False,
        proprio=None,
        title=TITLE_OK,
        cls_name="Edit",
        post_ok=True,
    ):
        fp = proprio if proprio is not None else FakeProprio()
        d = AdaptiveInputDriver(
            allow_real_input=allow,
            allowed_title_prefixes=prefixes,
            enable_hardware_fallback=hw,
            proprioceptor=fp,
            char_delay_s=0.0,
        )
        events: list[tuple] = []
        focus_log: list[int] = []
        monkeypatch.setattr(d, "_window_title", lambda hwnd: title)
        monkeypatch.setattr(d, "_class_name", lambda hwnd: cls_name)
        monkeypatch.setattr(d, "_is_window", lambda hwnd: True)
        monkeypatch.setattr(d, "_focus_hwnd", lambda hwnd: focus_log.append(hwnd))

        def fake_send(hwnd, msg, wp, lp):
            events.append(("send", hwnd, msg, wp, lp))
            return 0

        def fake_post(hwnd, msg, wp, lp):
            events.append(("post", hwnd, msg, wp, lp))
            return post_ok

        monkeypatch.setattr(d, "_send_msg", fake_send)
        monkeypatch.setattr(d, "_post_msg", fake_post)
        return d, fp, events, focus_log

    return _make


# ---------------------------------------------------------------- 安全默认与白名单

def test_default_dry_run_set_text_zero_actions(monkeypatch):
    fp = FakeProprio()
    d = AdaptiveInputDriver(proprioceptor=fp)
    monkeypatch.setattr(d, "_window_title", lambda h: (_ for _ in ()).throw(AssertionError("dry-run read title")))
    monkeypatch.setattr(d, "_post_msg", lambda *a: (_ for _ in ()).throw(AssertionError("dry-run post")))
    monkeypatch.setattr(d, "_send_msg", lambda *a: (_ for _ in ()).throw(AssertionError("dry-run send")))
    r = d.set_text(MAIN_HWND, "hello", mode="append", edit_hwnd=EDIT_HWND)
    assert r.status == "dry_run" and r.verdict == "dry_run" and r.ok  # 契约 dry_run 属 ok=True，但绝不实发
    assert r.meta["real_input_sent"] is False
    assert fp.invoke_calls == []


def test_default_dry_run_click_zero_actions(monkeypatch):
    fp = FakeProprio()
    d = AdaptiveInputDriver(proprioceptor=fp)
    monkeypatch.setattr(d, "_window_title", lambda h: (_ for _ in ()).throw(AssertionError("dry-run read title")))
    r = d.click(MAIN_HWND, client_xy=(10, 20), target_el=make_el())
    assert r.status == "dry_run" and r.verdict == "dry_run"
    assert r.meta["dry_run_plan"] == ["UIA_Invoke", "Win32_BM_CLICK", "PostMessage_MouseClick"]
    assert fp.invoke_calls == []


def test_non_whitelist_title_raises_permission_error_zero_dispatch(harness):
    d, fp, events, focus = harness(title="机主私人记事本 - Notepad")
    with pytest.raises(PermissionError):
        d.set_text(MAIN_HWND, "x", mode="append", edit_hwnd=EDIT_HWND)
    assert events == [] and focus == [] and fp.invoke_calls == []


def test_non_whitelist_click_raises_permission_error(harness):
    d, fp, events, focus = harness(title="Other Window")
    with pytest.raises(PermissionError):
        d.click(MAIN_HWND, target_hwnd=EDIT_HWND, client_xy=(1, 1))
    assert events == [] and focus == [] and fp.invoke_calls == []


def test_empty_prefixes_fail_closed_even_when_title_nonempty(harness):
    d, fp, events, _ = harness(prefixes=())
    with pytest.raises(PermissionError):
        d.set_text(MAIN_HWND, "x", edit_hwnd=EDIT_HWND)
    assert events == [] and fp.invoke_calls == []


def test_zero_main_hwnd_fail_closed(harness):
    d, _, events, _ = harness()
    with pytest.raises(PermissionError):
        d.set_text(0, "x", edit_hwnd=EDIT_HWND)
    assert events == []


def test_dirty_prefix_asterisk_title_allowed(harness):
    d, _, _, _ = harness(title="*adaptive_test_target.txt - Notepad", proprio=FakeProprio(reads=["旧值", "OK"]))
    r = d.set_text(MAIN_HWND, "OK", mode="replace", confirm_overwrite=True, target_el=make_el(), edit_hwnd=EDIT_HWND)
    assert r.verified is True and r.status == "verified"


# ---------------------------------------------------------------- set_text 通道与降级

def test_append_via_uia_writes_old_plus_new_and_verifies(harness):
    fp = FakeProprio(reads=["原始草稿", "原始草稿【新】"])
    d, _, _, _ = harness(proprio=fp)
    r = d.set_text(MAIN_HWND, "【新】", mode="append", target_el=make_el(), edit_hwnd=EDIT_HWND)
    assert r.verified and r.status == "verified" and r.verdict == "verified"
    assert fp.invoke_calls[0]["use_value"] is True
    assert fp.invoke_calls[0]["text"] == "原始草稿【新】"
    names = [a["channel"] for a in r.attempts]
    assert names == ["text_guard", "UIA_Value_SetValue"]
    assert r.meta["real_input_sent"] is True


def test_uia_dispatch_ok_but_verify_fail_falls_back_to_wm_char(harness):
    # 监工实测痛点：SetValue 返回成功但内容未生效 -> 必须回读不符并降级 WM_CHAR
    fp = FakeProprio(reads=["abc", "abc", "abc"])
    d, _, events, focus = harness(proprio=fp)
    vf_results = iter([False, True])
    r = d.set_text(
        MAIN_HWND, "XYZ", mode="append", target_el=make_el(), edit_hwnd=EDIT_HWND,
        verify_fn=lambda exp: next(vf_results),
    )
    assert r.verified and r.status == "verified"
    a_chans = [a["channel"] for a in r.attempts if a["channel"] != "text_guard"]
    assert a_chans == ["UIA_Value_SetValue", "WM_CHAR"]
    assert r.attempts[1]["verified"] is False and r.attempts[2]["verified"] is True
    assert focus == [EDIT_HWND]
    wm_chars = [e for e in events if e[0] == "post" and e[2] == WM_CHAR]
    assert [e[3] for e in wm_chars] == [ord("X"), ord("Y"), ord("Z")]


def test_wm_char_channel_sends_exact_expected_full_to_verify_fn(harness):
    seen = []
    fp = FakeProprio(reads=["abc", "abc"])
    d, _, _, _ = harness(proprio=fp)

    def vf(exp):
        seen.append(exp)
        return len(seen) == 2

    r = d.set_text(MAIN_HWND, "def", mode="append", target_el=make_el(), edit_hwnd=EDIT_HWND, verify_fn=vf)
    assert r.verified and seen == ["abcdef", "abcdef"]


def test_append_old_unreadable_skips_uia_and_wm_sets_end_selection(harness):
    # read_value 返回 None，WM_GETTEXT mock 返回长度 0 -> old=None? 注意 WM_GETTEXT 返回 0 会读成 ""，
    # 这里显式 mock _read_text_best 返回 None 模拟完全读不到旧值
    d, fp, events, _ = harness(proprio=FakeProprio())
    seq = [None, None, "OLD" + "NEW"]
    d._read_text_best = lambda *a, **k: seq.pop(0) if seq else "OLDNEW"
    r = d.set_text(MAIN_HWND, "NEW", mode="append", target_el=make_el(), edit_hwnd=EDIT_HWND, verify_fn=lambda e: True)
    assert r.verified
    assert fp.invoke_calls == []  # old 不可读时绝不盲用 SetValue
    a_uia = [a for a in r.attempts if a["channel"] == "UIA_Value_SetValue"][0]
    assert a_uia.get("skipped") is True
    em_idx = next(i for i, e in enumerate(events) if e[0] == "send" and e[2] == EM_SETSEL)
    wm_indices = [i for i, e in enumerate(events) if e[0] == "post" and e[2] == WM_CHAR]
    assert wm_indices and em_idx < wm_indices[0]


def test_wm_char_selection_moves_to_end_for_append_and_all_for_replace(harness):
    d, _, events, _ = harness(proprio=FakeProprio())
    d._channel_a_uia_setvalue = lambda *a, **k: (False, "disabled_for_wm_test")
    d._read_text_best = lambda *a, **k: "abcdef"
    d.set_text(MAIN_HWND, "Z", mode="append", target_el=make_el(), edit_hwnd=EDIT_HWND, verify_fn=lambda e: True)
    em = [e for e in events if e[0] == "send" and e[2] == EM_SETSEL][-1]
    assert (em[3], em[4]) == (6, 6)

    events.clear()
    d.set_text(MAIN_HWND, "Z", mode="replace", confirm_overwrite=True, target_el=make_el(), edit_hwnd=EDIT_HWND, verify_fn=lambda e: True)
    em = [e for e in events if e[0] == "send" and e[2] == EM_SETSEL][-1]
    assert (em[3], em[4]) == (0, 6)


def test_replace_nonempty_without_confirm_blocked_by_text_guard(harness):
    fp = FakeProprio(reads=["abc"])
    d, _, events, focus = harness(proprio=fp)
    r = d.set_text(MAIN_HWND, "evil", mode="replace", target_el=make_el(), edit_hwnd=EDIT_HWND)
    assert r.verdict == "blocked_by_guard" and r.status == "blocked" and not r.ok
    assert "overwrite_requires_confirmation" in r.detail
    assert r.meta["real_input_sent"] is False
    assert fp.invoke_calls == [] and events == [] and focus == []


def test_replace_nonempty_with_confirm_true_writes_via_uia(harness):
    fp = FakeProprio(reads=["旧内容", "新内容"])
    d, _, _, _ = harness(proprio=fp)
    r = d.set_text(MAIN_HWND, "新内容", mode="replace", confirm_overwrite=True, target_el=make_el(), edit_hwnd=EDIT_HWND)
    assert r.verified
    assert fp.invoke_calls[0]["text"] == "新内容"


def test_replace_empty_old_text_needs_no_confirm(harness):
    fp = FakeProprio(reads=["", "hello"])
    d, _, _, _ = harness(proprio=fp)
    r = d.set_text(MAIN_HWND, "hello", mode="replace", target_el=make_el(), edit_hwnd=EDIT_HWND)
    assert r.verified and fp.invoke_calls[0]["text"] == "hello"


def test_replace_unknown_old_text_unconfirmed_blocked(harness):
    d, _, events, _ = harness(proprio=FakeProprio())
    d._read_text_best = lambda *a, **k: None
    r = d.set_text(MAIN_HWND, "x", mode="replace", target_el=make_el(), edit_hwnd=EDIT_HWND)
    assert r.status == "blocked" and r.verdict == "blocked_by_guard"
    assert events == []


def test_all_channels_fail_returns_failed_and_never_blind_success(harness):
    d, fp, _, _ = harness(proprio=FakeProprio(invoke_results=[(True, True, "ok")]))
    r = d.set_text(
        MAIN_HWND, "x", mode="replace", confirm_overwrite=True,
        target_el=make_el(), edit_hwnd=EDIT_HWND, verify_fn=lambda e: False,
    )
    assert r.verdict == "failed" and r.status == "failed" and not r.ok and not r.verified
    assert "all_channels_failed_verified" in r.detail
    assert r.meta["real_input_sent"] is False
    for a in r.attempts:
        assert "channel" in a and "elapsed_ms" in a and "verified" in a
        assert a["elapsed_ms"] >= 0.0
    assert "UIA_Value_SetValue" in r.detail and "elapsed_ms" in r.detail


def test_hardware_fallback_off_by_default_never_invoked(harness):
    d, _, _, _ = harness(proprio=FakeProprio())
    d._channel_c_hardware_type = lambda *a, **k: (_ for _ in ()).throw(AssertionError("hw invoked!"))
    r = d.set_text(MAIN_HWND, "x", mode="replace", confirm_overwrite=True, target_el=make_el(), edit_hwnd=EDIT_HWND, verify_fn=lambda e: False)
    assert r.status == "failed"
    assert all(a["channel"] != "Win32_Hardware" for a in r.attempts)


def test_hardware_fallback_on_runs_third_and_verifies(harness):
    d, _, _, _ = harness(hw=True, proprio=FakeProprio())
    called = []
    d._channel_c_hardware_type = lambda *a: (called.append(a[3]) or (True, "hw typed"))
    seq = iter([False, False, True])
    r = d.set_text(MAIN_HWND, "new", mode="replace", confirm_overwrite=True, target_el=make_el(), edit_hwnd=EDIT_HWND, verify_fn=lambda e: next(seq))
    assert r.verified and called == ["new"]
    chans = [a["channel"] for a in r.attempts if a["channel"] != "text_guard"]
    assert chans == ["UIA_Value_SetValue", "WM_CHAR", "Win32_Hardware"]


def test_uia_invoke_control_exception_falls_back_cleanly(harness):
    fp = FakeProprio(reads=["old", "old", "oldNEW"], invoke_results=[RuntimeError("com boom")])
    d, _, _, _ = harness(proprio=fp)
    r = d.set_text(MAIN_HWND, "NEW", mode="append", target_el=make_el(), edit_hwnd=EDIT_HWND)
    assert r.verified
    assert r.attempts[1]["channel"] == "UIA_Value_SetValue" and r.attempts[1]["dispatched"] is False
    assert "RuntimeError" in r.attempts[1]["detail"]


def test_wm_char_never_posts_newline_chars_even_on_failure(harness):
    d, _, events, _ = harness(proprio=FakeProprio())
    r = d.set_text(MAIN_HWND, "line1\r\nline2\n", mode="append", target_el=make_el(), edit_hwnd=EDIT_HWND, verify_fn=lambda e: False)
    assert r.status == "failed"
    wm = [e for e in events if e[0] == "post" and e[2] == WM_CHAR]
    assert wm and all(e[3] not in (10, 13) for e in wm)
    b_att = [a for a in r.attempts if a["channel"] == "WM_CHAR"][0]
    assert b_att["newline_skipped"] == 3


def test_wm_char_non_bmp_emoji_splits_utf16_surrogate_pair(harness):
    d, _, events, _ = harness(proprio=FakeProprio())
    d._channel_a_uia_setvalue = lambda *a, **k: (False, "disabled_for_wm_test")
    r = d.set_text(MAIN_HWND, "A😀中", mode="append", target_el=make_el(), edit_hwnd=EDIT_HWND, verify_fn=lambda e: True)
    assert r.verified
    wm_codes = [e[3] for e in events if e[0] == "post" and e[2] == WM_CHAR]
    assert wm_codes == [0x41, 0xD83D, 0xDE00, ord("中")]


def test_chat_mode_newline_sanitized_by_text_guard_before_uia(harness):
    fp = FakeProprio(reads=["abc", "abcX Y"])
    d, _, _, _ = harness(proprio=fp)
    r = d.set_text(MAIN_HWND, "X\nY", mode="append", target_el=make_el(), edit_hwnd=EDIT_HWND, chat_mode=True)
    assert r.verified
    assert "\n" not in fp.invoke_calls[0]["text"]
    assert fp.invoke_calls[0]["text"] == "abcX Y"


def test_builtin_readback_without_verify_fn_detects_unverified_write(harness):
    # A SetValue 假成功，但回读一直是旧值 -> A 与 B 均验证失败
    fp = FakeProprio(reads=["old", "old", "old", "old"])
    d, _, _, _ = harness(proprio=fp)
    r = d.set_text(MAIN_HWND, "NEW", mode="append", target_el=make_el(), edit_hwnd=EDIT_HWND)
    assert r.status == "failed" and "all_channels_failed_verified" in r.detail


def test_invalid_mode_raises_value_error(harness):
    d, _, _, _ = harness()
    with pytest.raises(ValueError):
        d.set_text(MAIN_HWND, "x", mode="insert")


def test_target_resolved_by_scan_when_target_el_not_given(harness):
    fp = FakeProprio(els=[make_el(ctype="Document", patterns=("Value",))], reads=["a", "aX"])
    d, _, _, _ = harness(proprio=fp)
    r = d.set_text(MAIN_HWND, "X", mode="append", edit_hwnd=EDIT_HWND)
    assert r.verified and fp.scan_calls >= 1


# ---------------------------------------------------------------- click 通道链

def test_click_uia_invoke_success_single_channel(harness):
    fp = FakeProprio(invoke_results=[(True, True, "Invoke ok")])
    d, _, events, _ = harness(proprio=fp)
    el = make_el()
    r = d.click(MAIN_HWND, target_el=el, verify_fn=lambda: True)
    assert r.verified and r.status == "verified"
    assert [a["channel"] for a in r.attempts] == ["UIA_Invoke"]
    assert events == []  # 未触碰任何鼠标消息


def test_click_uia_failed_verify_then_bm_click_on_standard_button(harness):
    fp = FakeProprio(invoke_results=[(True, True, "Invoke ok")])
    d, _, events, _ = harness(proprio=fp, cls_name="Button")
    seq = iter([False, True])
    r = d.click(MAIN_HWND, target_hwnd=3003, target_el=make_el(), verify_fn=lambda: next(seq))
    assert r.verified
    assert [a["channel"] for a in r.attempts] == ["UIA_Invoke", "Win32_BM_CLICK"]
    bm = [e for e in events if e[0] == "post" and e[2] == BM_CLICK]
    assert len(bm) == 1 and bm[0][1] == 3003


def test_click_non_button_skips_bm_click_and_converts_child_client_coords(harness):
    d, _, events, _ = harness(proprio=FakeProprio(), cls_name="Chrome_RenderWidgetHostHWND")
    # main 客户区原点屏幕 (500,300)，目标子窗口客户区原点屏幕 (520,310)
    d._client_to_screen = lambda h, x, y: (int(x) + 500, int(y) + 300)
    d._screen_to_client = lambda h, x, y: (int(x) - 520, int(y) - 310)
    r = d.click(MAIN_HWND, target_hwnd=3003, client_xy=(50, 40), verify_fn=lambda: True)
    assert r.verified
    assert all(a["channel"] != "Win32_BM_CLICK" for a in r.attempts)
    assert all(e[2] != BM_CLICK for e in events if e[0] == "post")
    downs = [e for e in events if e[0] == "post" and e[2] == WM_LBUTTONDOWN]
    ups = [e for e in events if e[0] == "post" and e[2] == WM_LBUTTONUP]
    assert len(downs) == 1 and len(ups) == 1
    exp_lp = make_client_lparam(30, 30)
    assert downs[0][1] == 3003 and downs[0][3] == MK_LBUTTON and downs[0][4] == exp_lp
    assert ups[0][3] == 0 and ups[0][4] == exp_lp
    # 错误用法（直接把 main 坐标当子窗口客户区坐标）的 lParam 必须不等
    assert exp_lp != make_client_lparam(50, 40)
    m_att = [a for a in r.attempts if a["channel"] == "PostMessage_MouseClick"][0]
    assert m_att["client_xy_in_target"] == [30, 30]


def test_click_without_target_el_does_not_call_uia_invoke(harness):
    fp = FakeProprio()
    d, _, _, _ = harness(proprio=fp)
    r = d.click(MAIN_HWND, target_hwnd=3003, client_xy=(5, 5), verify_fn=lambda: True)
    assert r.verified
    assert fp.invoke_calls == [] and r.attempts[0]["channel"] == "PostMessage_MouseClick"


def test_click_all_channels_fail_and_hardware_off(harness):
    d, _, _, _ = harness(proprio=FakeProprio(), cls_name="Chrome_RenderWidgetHostHWND")
    d._channel_hw_click = lambda *a: (_ for _ in ()).throw(AssertionError("hw click invoked"))
    r = d.click(MAIN_HWND, target_hwnd=3003, client_xy=(5, 5), verify_fn=lambda: False)
    assert r.status == "failed" and r.verdict == "failed"
    assert "all_channels_failed_verified" in r.detail
    assert r.attempts[-1]["channel"] == "PostMessage_MouseClick"


def test_make_client_lparam_handles_negative_coords():
    lp = make_client_lparam(-5, -10)
    assert lp & 0xFFFF == (0xFFFF - 4)
    assert (lp >> 16) & 0xFFFF == (0xFFFF - 9)


# ---------------------------------------------------------------- Driver 基类 execute 适配

def test_execute_adapter_type_text_and_click(harness):
    fp = FakeProprio(reads=["old", "oldNEW"])
    d, _, _, _ = harness(proprio=fp)
    r1 = d.execute(MotorAction(action_type=ActionType.TYPE_TEXT, text="NEW", meta={"main_hwnd": MAIN_HWND, "mode": "append", "edit_hwnd": EDIT_HWND}))
    assert r1.verified
    r2 = d.execute(MotorAction(action_type=ActionType.CLICK, meta={"main_hwnd": MAIN_HWND, "target_hwnd": 3003, "client_xy": (3, 4), "verify_fn": lambda: True}))
    assert r2.verified


def test_execute_adapter_unsupported_action_fails_closed(harness):
    d, _, _, _ = harness()
    r = d.execute(MotorAction(action_type=ActionType.SCROLL, meta={"main_hwnd": MAIN_HWND}))
    assert r.status == "failed" and not r.ok
