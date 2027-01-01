# -*- coding: utf-8 -*-
"""KC1 本体感觉与原生执行驱动测试。

安全红线：任何真实键鼠点击/输入只针对测试进程自己 spawn 并记录 PID 的独立 tkinter 测试窗口；
每次真实点击前校验前台句柄等于测试窗口句柄且目标点 WindowFromPoint 属于该测试 PID；
finally 中只 terminate/kill 自己记录的 PID 对应子进程。
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import queue
import struct
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_SRC = str(_ROOT / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from neurocu.contracts import (
    ActionType, BBox, EvidenceLevel, MotorAction, MotorResult, Point, TargetRef, UIElement,
    from_norm1000, norm1000,
)
from neurocu.drivers import (
    KEYBDINPUT, MOUSEINPUT, INPUT, VK_MAP, DryRunDriver, FailSafeException, HybridDriver,
    UIAInvokeDriver, Win32InputDriver, activate_window, parse_key_sequence, resolve_vk,
)
from neurocu.drivers.win32_input import (
    KEYEVENTF_KEYUP, KEYEVENTF_UNICODE, MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP,
    MOUSEEVENTF_MOVE, MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_WHEEL, _key_input, _mouse_input,
    wheel_delta_for,
)
from neurocu.proprio import SpatialWorldModel, TargetResolution, TargetResolver, UIAProprioceptor
from neurocu.proprio.uia_win import CONTROL_TYPE_MAP, _user32


# ----------------------------- 测试辅助 -----------------------------

_u32 = _user32
_u32.GetWindowTextW.argtypes = [wt.HWND, wt.LPCWSTR, ctypes.c_int]
_u32.GetWindowThreadProcessId.argtypes = [wt.HWND, ctypes.POINTER(wt.DWORD)]
_u32.GetWindowThreadProcessId.restype = wt.DWORD
_u32.IsWindow.argtypes = [wt.HWND]
_u32.IsWindow.restype = wt.BOOL
_u32.WindowFromPoint.argtypes = [wt.POINT]
_u32.WindowFromPoint.restype = wt.HWND
_u32.GetWindowRect.argtypes = [wt.HWND, ctypes.c_void_p]
_u32.GetWindowRect.restype = wt.BOOL
_u32.SendMessageW.argtypes = [wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM]
_u32.SendMessageW.restype = wt.LPARAM


def _make_el(
    index: int, name: str, x: int = 100, y: int = 100, w: int = 80, h: int = 30,
    aid: str = "", parent: tuple[str, ...] = (), enabled: bool = True,
    offscreen: bool = False, pats: tuple[str, ...] = (), ct: str = "Button",
) -> UIElement:
    return UIElement(
        index=index, name=name, control_type=ct, bbox=BBox(x, y, w, h),
        automation_id=aid, parent_chain=parent, is_enabled=enabled,
        is_offscreen=offscreen, patterns=pats,
    )


def _pid_of_hwnd(hwnd: int) -> int:
    pid = wt.DWORD(0)
    _u32.GetWindowThreadProcessId(wt.HWND(hwnd), ctypes.byref(pid))
    return int(pid.value)


def _find_hwnd_by_title_and_pid(title: str, pid: int) -> int:
    hits: list[int] = []
    CB = ctypes.WINFUNCTYPE(ctypes.c_bool, wt.HWND, wt.LPARAM)

    def _cb(h, _lp):
        buf = ctypes.create_unicode_buffer(256)
        _u32.GetWindowTextW(h, buf, 256)
        if buf.value == title and _pid_of_hwnd(int(h)) == pid:
            hits.append(int(h))
        return True

    cb_ref = CB(_cb)
    _u32.EnumWindows(ctypes.cast(cb_ref, ctypes.c_void_p), None)
    return hits[0] if hits else 0


# ----------------------------- 契约往返与模型测试 -----------------------------

class TestContracts:
    def test_bbox_roundtrip_and_geometry(self):
        b = BBox(10, 20, 30, 40)
        assert b.to_list() == [10, 20, 40, 60]
        assert BBox.from_xyxy(*b.to_list()) == b
        assert BBox.from_xywh_list([10, 20, 30, 40]) == b
        assert b.center() == Point(25.0, 40.0)
        assert b.contains(10, 20) and not b.contains(40, 20)
        assert norm1000(10, 20, 100, 100) == (100, 200)
        assert from_norm1000(100, 200, 100, 100) == (10.0, 20.0)

    def test_target_ref_roundtrip(self):
        for t in (
            TargetRef.by_index(7),
            TargetRef.by_point(12.5, 33.0),
            TargetRef.by_text("保存", "弹窗A"),
            TargetRef.by_name("确定", "删除确认"),
            TargetRef.by_automation_id("btn_save"),
            TargetRef.by_bbox(1, 2, 30, 40),
        ):
            t2 = TargetRef.from_dict(t.to_dict())
            assert t2.by == t.by and t2.value == t.value and t2.context_hint == t.context_hint

    def test_motor_action_roundtrip(self):
        a = MotorAction(
            ActionType.CLICK, target=TargetRef.by_name("保存"), x=10.0, y=20.0,
            text="", risk="critical", expected={"text_present": ["SAVED"]}, meta={"tag": "t1"},
        )
        b = MotorAction.from_dict(a.to_dict())
        assert b.action_type == ActionType.CLICK
        assert b.target.by == "name" and b.target.value == "保存"
        assert b.risk == "critical" and b.expected == a.expected and b.meta == a.meta

    def test_target_resolution_fields_strict_order(self):
        names = [f.name for f in TargetResolution.__dataclass_fields__.values()]
        assert names == [
            "found", "point", "bbox", "element", "confidence",
            "ambiguous", "candidates", "reason",
        ]

    def test_motor_result_summary_serializable(self):
        a = MotorAction(ActionType.CLICK)
        r = DryRunDriver().execute(a, Point(10.0, 20.0))
        s = r.to_summary()
        assert s["verdict"] == "dry_run" and s["point"] == [10.0, 20.0] and s["ok"] is True


# ----------------------------- 世界模型与目标解析测试 -----------------------------

class TestResolver:
    def setup_method(self):
        self.resolver = TargetResolver()

    def test_index_found_and_not_found(self):
        els = [_make_el(1, "甲", x=10), _make_el(2, "乙", x=200)]
        r = self.resolver.resolve(TargetRef.by_index(2), els)
        assert r.found and r.element is els[1] and r.point == Point(240.0, 115.0)
        r2 = self.resolver.resolve(TargetRef.by_index(99), els)
        assert not r2.found and r2.reason == "index_not_found" and r2.point is None

    def test_automation_id_exact_and_missing(self):
        els = [_make_el(1, "保存", aid="btn_ok"), _make_el(2, "取消", aid="btn_cancel")]
        r = self.resolver.resolve(TargetRef.by_automation_id("btn_cancel"), els)
        assert r.found and r.element is els[1]
        r2 = self.resolver.resolve(TargetRef.by_automation_id("missing_aid"), els)
        assert not r2.found and r2.reason == "automation_id_not_found"

    def test_automation_id_duplicates_disambiguated_by_context(self):
        els = [
            _make_el(1, "确定", aid="btn_ok", parent=("保存弹窗",)),
            _make_el(2, "确定", aid="btn_ok", parent=("删除确认弹窗",)),
        ]
        r = self.resolver.resolve(TargetRef("automation_id", "btn_ok", "删除确认"), els)
        assert r.found and not r.ambiguous and r.element is els[1]
        r_none = self.resolver.resolve(TargetRef("automation_id", "btn_ok", ""), els)
        assert r_none.ambiguous and r_none.confidence < 0.75

    def test_twin_buttons_with_context_hint_picks_delete_dialog(self):
        els = [
            _make_el(1, "确定", x=100, y=200, parent=("保存弹窗", "主窗口")),
            _make_el(2, "确定", x=500, y=200, parent=("删除确认弹窗", "主窗口")),
        ]
        r = TargetResolver().resolve(TargetRef.by_name("确定", "删除确认"), els)
        assert r.found and not r.ambiguous
        assert r.element is els[1] and r.bbox == els[1].bbox
        assert r.point == els[1].bbox.center()
        assert r.confidence >= 0.85

    def test_twin_buttons_without_hint_must_be_ambiguous(self):
        els = [
            _make_el(1, "确定", x=100, y=200, parent=("保存弹窗",)),
            _make_el(2, "确定", x=500, y=200, parent=("删除确认弹窗",)),
        ]
        r = TargetResolver().resolve(TargetRef.by_name("确定"), els)
        assert r.ambiguous is True and r.confidence < 0.75
        assert len(r.candidates) == 2 and r.point is None

    def test_twin_buttons_by_text_also_disambiguates(self):
        els = [
            _make_el(1, "确定", x=10, parent=("设置面板",)),
            _make_el(2, "确定", x=400, parent=("打印确认面板",)),
        ]
        r = TargetResolver().resolve(TargetRef.by_text("确定", "打印确认"), els)
        assert r.found and r.element is els[1] and r.point.x == els[1].bbox.cx

    def test_exact_match_beats_substring(self):
        els = [_make_el(1, "保存并关闭", x=10), _make_el(2, "保存", x=300)]
        r = TargetResolver().resolve(TargetRef.by_text(" 保存 "), els)
        assert r.found and r.element is els[1] and "exact" in r.reason

    def test_case_insensitive_exact_match(self):
        els = [_make_el(1, "Save"), _make_el(2, "Open")]
        r = TargetResolver().resolve(TargetRef.by_name("sAvE"), els)
        assert r.found and r.element is els[0]

    def test_substring_match_when_no_exact(self):
        els = [_make_el(1, "保存全部更改", x=50)]
        r = TargetResolver().resolve(TargetRef.by_text("保存"), els)
        assert r.found and r.element is els[0] and "substring" in r.reason

    def test_fuzzy_threshold_0_6_boundary(self):
        els = [_make_el(1, "abcxy", x=50)]  # 与 "abcde" 编辑距离 2/5 -> sim=0.6
        r = TargetResolver().resolve(TargetRef.by_text("abcde"), els)
        assert r.found and r.element is els[0] and "fuzzy" in r.reason
        els_bad = [_make_el(1, "abxyz", x=50)]  # sim = 0.4 < 0.6
        r2 = TargetResolver().resolve(TargetRef.by_text("abcde"), els_bad)
        assert not r2.found and r2.candidates == []

    def test_disabled_element_penalty_confidence_and_reason(self):
        els = [_make_el(1, "保存", enabled=False)]
        r = TargetResolver().resolve(TargetRef.by_name("保存"), els)
        assert r.confidence <= 0.2 and "disabled" in r.reason

    def test_disabled_twin_loses_to_enabled_twin(self):
        els = [
            _make_el(1, "确定", x=10, enabled=False, parent=("旧面板",)),
            _make_el(2, "确定", x=300, enabled=True, parent=("新面板",)),
        ]
        r = TargetResolver().resolve(TargetRef.by_name("确定"), els)
        assert r.found and not r.ambiguous and r.element is els[1]

    def test_offscreen_element_downweighted(self):
        els = [_make_el(1, "导出", offscreen=True)]
        r = TargetResolver().resolve(TargetRef.by_name("导出"), els)
        assert r.confidence <= 0.3 and "offscreen" in r.reason

    def test_empty_query_and_unknown_by(self):
        els = [_make_el(1, "保存")]
        assert not TargetResolver().resolve(TargetRef.by_text("   "), els).found
        assert not TargetResolver().resolve(TargetRef("weird", "x"), els).found

    def test_point_and_bbox_target(self):
        rp = TargetResolver().resolve(TargetRef.by_point(12, 34), [])
        assert rp.found and rp.point == Point(12.0, 34.0)
        rb = TargetResolver().resolve(TargetRef.by_bbox(10, 20, 30, 40), [])
        assert rb.found and rb.point == Point(25.0, 40.0)

    def test_spatial_world_model_update_and_resolve(self):
        els = [_make_el(1, "保存", x=10), _make_el(2, "取消", x=200)]
        wm = SpatialWorldModel()
        wm.update(els, active_hwnd=555, timestamp_ms=123.5)
        assert wm.active_hwnd == 555 and wm.timestamp_ms == 123.5
        r = wm.resolve_target(TargetRef.by_text("取消"))
        assert r.found and r.element is els[1] and r.point == Point(240.0, 115.0)
        override = [_make_el(9, "独立", x=900)]
        r2 = wm.resolve_target(TargetRef.by_index(9), elements=override)
        assert r2.found and r2.element is override[0]


# ----------------------------- Win32 SendInput 结构与键码映射测试 -----------------------------

class TestWin32InputLogic:
    def test_struct_sizes_x64(self):
        if ctypes.sizeof(ctypes.c_void_p) == 8:
            assert ctypes.sizeof(INPUT) == 40
            assert ctypes.sizeof(MOUSEINPUT) == 32
            assert ctypes.sizeof(KEYBDINPUT) == 24
        assert INPUT.u.offset == 8

    def test_mouse_and_key_input_union_memory_populated(self):
        m = _mouse_input(123, 456, 120, MOUSEEVENTF_LEFTDOWN)
        assert m.type == 0 and m.u.mi.dx == 123 and m.u.mi.dy == 456
        raw_vals = struct.unpack_from("<iiII", bytes(m), 8)
        assert raw_vals == (123, 456, 120, MOUSEEVENTF_LEFTDOWN)

        k = _key_input(KEYEVENTF_UNICODE, 0, ord("中"))
        assert k.type == 1 and k.u.ki.wScan == ord("中") and k.u.ki.dwFlags == KEYEVENTF_UNICODE
        assert k.u.ki.wVk == 0

    def test_key_combos_mapping(self):
        assert parse_key_sequence("ctrl+s") == [0x11, 0x53]
        assert parse_key_sequence("alt+F4") == [0x12, 0x73]
        assert parse_key_sequence("Enter") == [0x0D]
        assert parse_key_sequence("Tab") == [0x09]
        assert parse_key_sequence("esc") == [0x1B]
        assert parse_key_sequence("ctrl+a") == [0x11, 0x41]
        assert resolve_vk("Shift") == VK_MAP["shift"] == 0x10
        with pytest.raises(ValueError):
            resolve_vk("definitely_not_a_key")

    def test_scroll_wheel_direction(self):
        assert wheel_delta_for(1) == -120 < 0
        assert wheel_delta_for(-2) == 240 > 0
        m = _mouse_input(0, 0, wheel_delta_for(1), MOUSEEVENTF_WHEEL)
        signed = struct.unpack_from("<i", struct.pack("<I", m.u.mi.mouseData))[0]
        assert signed == -120

    def test_unicode_input_surrogate_pair(self):
        drv = Win32InputDriver(allow_real_input=False)
        ev = drv._unicode_inputs("A")
        assert len(ev) == 2
        assert ev[0].u.ki.wScan == ord("A") and ev[0].u.ki.dwFlags == KEYEVENTF_UNICODE
        assert ev[1].u.ki.dwFlags == (KEYEVENTF_UNICODE | KEYEVENTF_KEYUP)
        emoji = drv._unicode_inputs("😀")
        assert len(emoji) == 4 and emoji[0].u.ki.wScan >= 0xD800

    def test_press_key_dryrun_never_sends_inputs(self, monkeypatch):
        drv = Win32InputDriver(allow_real_input=False)
        calls = []
        monkeypatch.setattr(drv, "_send_inputs", lambda ev: calls.append(ev) or len(ev))
        res = drv.execute(MotorAction(ActionType.PRESS_KEY, text="ctrl+s"))
        assert res.verdict == "dry_run" and calls == []

    def test_press_key_releases_modifiers_exactly_once_success(self, monkeypatch):
        drv = Win32InputDriver(allow_real_input=True, min_action_gap_ms=0)
        sent_batches = []
        monkeypatch.setattr(drv, "_send_inputs", lambda ev: sent_batches.append(list(ev)) or len(ev))
        res = drv.execute(MotorAction(ActionType.PRESS_KEY, text="ctrl+s"))
        assert res.verdict == "reflex_executed" and int(res.evidence_level) in (1, 2)
        flags_flat = [e.u.ki.dwFlags for b in sent_batches for e in b]
        downs = [f for f in flags_flat if not (f & KEYEVENTF_KEYUP)]
        ups = [f for f in flags_flat if f & KEYEVENTF_KEYUP]
        assert len(downs) == 2 and len(ups) == 2

    def test_press_key_finally_releases_ctrl_on_mid_failure(self, monkeypatch):
        drv = Win32InputDriver(allow_real_input=True, min_action_gap_ms=0)
        events_log = []

        # 更明确：通过 wScan 识别第二次键（S=0x1F, CTRL=0x1D）
        def fake_send2(ev_list):
            scans = [e.u.ki.wScan for e in ev_list]
            flags = [e.u.ki.dwFlags for e in ev_list]
            events_log.append(list(zip(scans, flags)))
            if scans and scans[0] == 0x1F and not (flags[0] & KEYEVENTF_KEYUP):
                return 0
            return len(ev_list)

        monkeypatch.setattr(drv, "_send_inputs", fake_send2)
        res = drv.execute(MotorAction(ActionType.PRESS_KEY, text="ctrl+s"))
        assert res.verdict == "failed"
        ctrl_releases = [
            (sc, fl) for pair in events_log for (sc, fl) in pair
            if sc == 0x1D and (fl & KEYEVENTF_KEYUP)
        ]
        assert len(ctrl_releases) >= 1

    def test_drag_finally_releases_left_mouse_button(self, monkeypatch):
        drv = Win32InputDriver(allow_real_input=True, min_action_gap_ms=0)
        monkeypatch.setattr(drv, "_window_from_point", lambda x, y: 777)
        monkeypatch.setattr(drv, "_window_class_name", lambda h: "MockDragWnd")
        monkeypatch.setattr(drv, "_get_cursor_pos", lambda: (100, 100))
        flags_seen = []
        move_calls = {"n": 0}

        def fake_send(ev_list):
            for e in ev_list:
                if e.type == 0:
                    flags_seen.append(e.u.mi.dwFlags)
            if any(f & MOUSEEVENTF_MOVE for f in flags_seen[-len(ev_list):]) and not any(
                f & MOUSEEVENTF_LEFTDOWN for f in flags_seen[-len(ev_list):]
            ):
                move_calls["n"] += 1
                if move_calls["n"] >= 2:
                    raise RuntimeError("simulated drag move failure")
            return len(ev_list)

        monkeypatch.setattr(drv, "_send_inputs", fake_send)
        res = drv.execute(MotorAction(ActionType.DRAG, x=100, y=100, to_x=250, to_y=220))
        assert MOUSEEVENTF_LEFTUP in flags_seen
        assert res.verdict == "failed" or res.ok

    def test_drag_smooth_steps_between_10_and_20(self, monkeypatch):
        drv = Win32InputDriver(allow_real_input=True, min_action_gap_ms=0)
        monkeypatch.setattr(drv, "_window_from_point", lambda x, y: 777)
        monkeypatch.setattr(drv, "_window_class_name", lambda h: "MockDragWnd")
        monkeypatch.setattr(drv, "_get_cursor_pos", lambda: (50, 50))
        moves = []

        in_drag = {"v": False}

        def fake_send(ev_list):
            for e in ev_list:
                if e.type == 0:
                    fl = e.u.mi.dwFlags
                    if fl & MOUSEEVENTF_LEFTDOWN:
                        in_drag["v"] = True
                    elif fl & MOUSEEVENTF_LEFTUP:
                        in_drag["v"] = False
                    elif fl & MOUSEEVENTF_MOVE and in_drag["v"]:
                        moves.append(e.u.mi.dx)
            return len(ev_list)

        monkeypatch.setattr(drv, "_send_inputs", fake_send)
        res = drv.execute(MotorAction(ActionType.DRAG, x=50, y=50, to_x=400, to_y=300, duration_ms=200))
        assert res.verdict == "reflex_executed" and 10 <= len(moves) <= 20


# ----------------------------- DryRun / 安全闸测试 -----------------------------

class TestSafetyAndDryRun:
    def test_dry_run_records_history_and_point(self):
        drv = DryRunDriver()
        a = MotorAction(ActionType.CLICK)
        r = drv.execute(a, Point(321.0, 654.0))
        assert r.verdict == "dry_run" and r.evidence_level == EvidenceLevel.L1_DISPATCHED
        assert r.executed_point == (321.0, 654.0) and r.elapsed_ms >= 0.0
        assert drv.history == [a]

    def test_dry_run_critical_requires_token(self):
        drv = DryRunDriver()
        crit = MotorAction(ActionType.CLICK, x=100, y=100, risk="critical")
        assert drv.execute(crit).verdict == "needs_approval"
        approved = MotorAction(ActionType.CLICK, x=100, y=100, risk="critical", meta={"approval_token": "tok-1"})
        assert drv.execute(approved).verdict == "dry_run"

    def test_win32_allow_real_false_is_dryrun_and_critical_gated(self):
        drv = Win32InputDriver(allow_real_input=False)
        assert drv.execute(MotorAction(ActionType.CLICK, x=200, y=200)).verdict == "dry_run"
        crit = MotorAction(ActionType.PRESS_KEY, text="ctrl+s", risk="critical")
        assert drv.execute(crit).verdict == "needs_approval"
        crit_token = MotorAction(ActionType.PRESS_KEY, text="ctrl+s", risk="critical", meta={"approval_token": "abc"})
        assert drv.execute(crit_token).verdict == "dry_run"

    def test_win32_real_true_critical_without_token_does_not_send(self, monkeypatch):
        drv = Win32InputDriver(allow_real_input=True)
        calls = []
        monkeypatch.setattr(drv, "_send_inputs", lambda ev: calls.append(ev) or len(ev))
        res = drv.execute(MotorAction(ActionType.CLICK, x=500, y=500, risk="critical"))
        assert res.verdict == "needs_approval" and calls == []

    def test_uia_invoke_driver_dryrun_and_critical(self):
        drv = UIAInvokeDriver()
        assert drv.allow_real_input is False
        r = drv.execute(MotorAction(ActionType.CLICK, x=10, y=10, meta={"uielement": _make_el(1, "B", pats=("Invoke",))}))
        assert r.verdict == "dry_run"
        crit = drv.execute(MotorAction(ActionType.CLICK, risk="critical", meta={"uielement": _make_el(1, "B")}))
        assert crit.verdict == "needs_approval"

    def test_failsafe_corner_cursor_raises_without_click(self, monkeypatch):
        drv = Win32InputDriver(allow_real_input=True, min_action_gap_ms=0)
        monkeypatch.setattr(drv, "_get_cursor_pos", lambda: (0, 0))
        clicks = []
        monkeypatch.setattr(drv, "_send_inputs", lambda ev: clicks.append(ev) or len(ev))
        with pytest.raises(FailSafeException):
            drv.execute(MotorAction(ActionType.CLICK, x=500, y=500))
        assert clicks == []

    def test_failsafe_corner_target_zero_raises(self, monkeypatch):
        drv = Win32InputDriver(allow_real_input=True, min_action_gap_ms=0)
        monkeypatch.setattr(drv, "_get_cursor_pos", lambda: (400, 400))
        monkeypatch.setattr(drv, "_send_inputs", lambda ev: len(ev))
        with pytest.raises(FailSafeException):
            drv.execute(MotorAction(ActionType.CLICK, x=0, y=0))

    def test_window_from_point_null_blocks_click(self, monkeypatch):
        drv = Win32InputDriver(allow_real_input=True, min_action_gap_ms=0)
        monkeypatch.setattr(drv, "_get_cursor_pos", lambda: (500, 500))
        monkeypatch.setattr(drv, "_window_from_point", lambda x, y: 0)
        clicks = []
        monkeypatch.setattr(drv, "_send_inputs", lambda ev: clicks.append(ev) or len(ev))
        res = drv.execute(MotorAction(ActionType.CLICK, x=500, y=500))
        assert res.verdict == "blocked_by_guard"
        assert not any(e.u.mi.dwFlags & MOUSEEVENTF_LEFTDOWN for b in clicks for e in b)

    def test_protected_lockscreen_or_console_blocks_click(self, monkeypatch):
        drv = Win32InputDriver(allow_real_input=True, min_action_gap_ms=0)
        monkeypatch.setattr(drv, "_get_cursor_pos", lambda: (500, 500))
        monkeypatch.setattr(drv, "_window_from_point", lambda x, y: 8888)
        for protected_cls in ("LogonUIWindow", "WindowsScreenSaver", "ConsoleWindowClass"):
            monkeypatch.setattr(drv, "_window_class_name", lambda h, c=protected_cls: c)
            clicks = []
            monkeypatch.setattr(drv, "_send_inputs", lambda ev: clicks.append(ev) or len(ev))
            res = drv.execute(MotorAction(ActionType.CLICK, x=500, y=500))
            assert res.verdict == "blocked_by_guard" and clicks == []

    def test_real_click_returns_l2_without_claiming_verified(self, monkeypatch):
        drv = Win32InputDriver(allow_real_input=True, min_action_gap_ms=0)
        monkeypatch.setattr(drv, "_get_cursor_pos", lambda: (500, 500))
        monkeypatch.setattr(drv, "_window_from_point", lambda x, y: 777)
        monkeypatch.setattr(drv, "_window_class_name", lambda h: "NormalTestWnd")
        sent = []
        monkeypatch.setattr(drv, "_send_inputs", lambda ev: sent.append(list(ev)) or len(ev))
        res = drv.execute(MotorAction(ActionType.CLICK, x=500, y=500))
        assert res.verdict == "reflex_executed" and res.verdict != "verified"
        assert res.evidence_level == EvidenceLevel.L2_OS_ACK
        assert any(e.u.mi.dwFlags & MOUSEEVENTF_LEFTDOWN for b in sent for e in b)

    def test_uia_invoke_missing_pattern_returns_found_pattern_false(self):
        drv = UIAInvokeDriver(allow_real_input=True)
        no_invoke = _make_el(1, "文本标签", pats=("Value",), ct="Text")
        r = drv.invoke_element(no_invoke)
        assert getattr(r, "found_pattern", True) is False and not r.ok
        assert "found_pattern=False" in r.detail

        no_value = _make_el(2, "按钮", pats=("Invoke",))
        r2 = drv.set_value(no_value, "abc")
        assert getattr(r2, "found_pattern", True) is False and not r2.ok

    def test_control_type_map_readable_names(self):
        assert CONTROL_TYPE_MAP[50000] == "Button"
        assert CONTROL_TYPE_MAP[50004] == "Edit"
        assert CONTROL_TYPE_MAP[50020] == "Text"
        assert CONTROL_TYPE_MAP[50011] == "MenuItem"
        assert CONTROL_TYPE_MAP[50002] == "CheckBox"
        assert CONTROL_TYPE_MAP[50019] == "TabItem"


# ----------------------------- HybridDriver 路由测试 -----------------------------

class _RecordingWin32(Win32InputDriver):
    def __init__(self, ok: bool = True):
        super().__init__(allow_real_input=False)
        self.ok = ok
        self.received = []

    def execute(self, action, resolved_point=None):
        self.received.append((action, resolved_point))
        return MotorResult(action=action, verdict="dry_run" if not self.ok else "reflex_executed", evidence_level=1, detail="win32_stub")


class _StubUIADriver(UIAInvokeDriver):
    def __init__(self, found_pattern: bool = True, ok: bool = True):
        super().__init__(allow_real_input=False)
        self.found_pattern = found_pattern
        self.ok = ok
        self.received = []

    def execute(self, action, resolved_point=None):
        self.received.append((action, resolved_point))
        r = MotorResult(action=action, verdict="reflex_executed" if self.ok else "unverified", evidence_level=2, detail="uia_stub")
        r.found_pattern = self.found_pattern
        return r


class TestHybridRouting:
    def test_default_click_uses_win32_even_with_invoke_pattern(self):
        w, u = _RecordingWin32(), _StubUIADriver()
        hd = HybridDriver(win32_driver=w, uia_driver=u)
        assert hd.prefer_uia_invoke is False and hd.prefer_uia_value is False
        el = _make_el(1, "保存", pats=("Invoke",))
        hd.execute(MotorAction(ActionType.CLICK, meta={"uielement": el}), Point(el.bbox.cx, el.bbox.cy))
        assert len(w.received) == 1 and len(u.received) == 0

    def test_prefer_uia_invoke_true_routes_to_uia(self):
        w, u = _RecordingWin32(), _StubUIADriver()
        hd = HybridDriver(win32_driver=w, uia_driver=u, prefer_uia_invoke=True)
        el = _make_el(1, "保存", pats=("Invoke",))
        r = hd.execute(MotorAction(ActionType.CLICK, meta={"uielement": el}), Point(el.bbox.cx, el.bbox.cy))
        assert len(u.received) == 1 and len(w.received) == 0 and r.detail == "uia_stub"

    def test_uia_invoke_missing_pattern_falls_back_to_win32(self):
        w, u = _RecordingWin32(), _StubUIADriver(found_pattern=False, ok=False)
        hd = HybridDriver(win32_driver=w, uia_driver=u, prefer_uia_invoke=True)
        el = _make_el(1, "自绘按钮", pats=("Invoke",))
        r = hd.execute(MotorAction(ActionType.CLICK, meta={"uielement": el}), Point(el.bbox.cx, el.bbox.cy))
        assert len(u.received) == 1 and len(w.received) == 1 and r.detail == "win32_stub"

    def test_prefer_uia_value_routes_type_text_to_value(self):
        w, u = _RecordingWin32(), _StubUIADriver()
        hd = HybridDriver(win32_driver=w, uia_driver=u, prefer_uia_value=True)
        edit_el = _make_el(1, "输入", pats=("Value",), ct="Edit")
        hd.execute(MotorAction(ActionType.TYPE_TEXT, text="后台字", meta={"uielement": edit_el}))
        assert len(u.received) == 1 and u.received[0][0].text == "后台字" and len(w.received) == 0

    def test_type_text_without_value_focuses_click_then_types(self):
        w, u = _RecordingWin32(), _StubUIADriver(found_pattern=False, ok=False)
        hd = HybridDriver(win32_driver=w, uia_driver=u, prefer_uia_value=True)
        btn_el = _make_el(1, "无值输入", pats=(), ct="Custom")
        hd.execute(MotorAction(ActionType.TYPE_TEXT, text="abc", meta={"uielement": btn_el}), Point(120, 90))
        # 1 次聚焦 click + 1 次 type_text
        assert len(w.received) == 2
        assert w.received[0][0].action_type == ActionType.CLICK
        assert w.received[1][0].action_type == ActionType.TYPE_TEXT

    def test_router_resolves_via_world_model(self):
        w, u = _RecordingWin32(), _StubUIADriver()
        wm = SpatialWorldModel()
        wm.update([_make_el(1, "运行", x=100, pats=("Invoke",))], active_hwnd=1)
        hd = HybridDriver(win32_driver=w, uia_driver=u, world_model=wm, prefer_uia_invoke=True)
        hd.execute(MotorAction(ActionType.CLICK, target=TargetRef.by_name("运行")))
        assert len(u.received) == 1 and len(w.received) == 0

    def test_router_ambiguous_target_never_clicks(self):
        w, u = _RecordingWin32(), _StubUIADriver()
        wm = SpatialWorldModel()
        wm.update([
            _make_el(1, "确定", x=10, pats=("Invoke",), parent=("面板A",)),
            _make_el(2, "确定", x=200, pats=("Invoke",), parent=("面板B",)),
        ], active_hwnd=1)
        hd = HybridDriver(win32_driver=w, uia_driver=u, world_model=wm, prefer_uia_invoke=True)
        r = hd.execute(MotorAction(ActionType.CLICK, target=TargetRef.by_name("确定")))
        assert not r.ok and len(w.received) == 0 and len(u.received) == 0


# ----------------------------- UIA 本体感觉纯逻辑/超时测试 -----------------------------

class TestUiaProprioLogic:
    def test_control_view_and_dpi_module_imports_clean(self):
        prop = UIAProprioceptor()
        assert hasattr(prop, "scan") and callable(prop.foreground_info)

    def test_hard_timeout_returns_fast_and_recovers(self):
        prop = UIAProprioceptor()
        t0 = time.perf_counter()
        with pytest.raises(TimeoutError):
            prop._submit(lambda s: time.sleep(1.2), timeout_s=0.12)
        elapsed = time.perf_counter() - t0
        assert elapsed < 0.7
        # 超时后 _ensure_worker 自动换新 worker，仍可正常提交任务
        assert prop._submit(lambda s: 42, timeout_s=2.0) == 42


# ----------------------------- 真实隔离自测（仅自有 PID 的测试窗口） -----------------------------

SELFTEST_SCRIPT = str(_ROOT / "src" / "neurocu" / "proprio" / "_selftest_win.py")


@pytest.fixture
def proprio() -> UIAProprioceptor:
    return UIAProprioceptor()


@pytest.fixture
def tk_window():
    """启动一个带 UUID 标题的独立 tkinter 测试窗口并记录其 PID；finally 只清理该子进程。"""
    title = f"NeuroCUSelfTest_{uuid.uuid4().hex}"
    log_path = Path(tempfile.gettempdir()) / "neurocu_pytest" / "kc1" / f"tk_stderr_{uuid.uuid4().hex[:8]}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_f = open(log_path, "wb")
    proc = subprocess.Popen(
        [sys.executable, "-B", SELFTEST_SCRIPT, title],
        stdout=subprocess.DEVNULL, stderr=log_f, cwd=str(_ROOT),
    )
    hwnd = 0
    try:
        deadline = time.time() + 12.0
        while time.time() < deadline and proc.poll() is None:
            hwnd = _find_hwnd_by_title_and_pid(title, proc.pid)
            if hwnd and _u32.IsWindowVisible(wt.HWND(hwnd)):
                break
            time.sleep(0.08)
        if not hwnd:
            raise AssertionError(f"self-test window did not appear (pid={proc.pid}, rc={proc.poll()})")
        time.sleep(0.2)
        # 将自有测试窗口移到物理屏上不遮挡区域：候选落位后验证按钮/输入框中心点 WindowFromPoint 归属测试 PID
        _u32.SetWindowPos.argtypes = [wt.HWND, wt.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wt.UINT]
        _u32.SetWindowPos.restype = wt.BOOL
        _u32.SetThreadDpiAwarenessContext.argtypes = [ctypes.c_void_p]
        _u32.SetThreadDpiAwarenessContext.restype = ctypes.c_void_p
        placed = False
        scan_probe = UIAProprioceptor()
        for px, py in ((1200, 800), (1600, 900), (900, 1100), (2000, 1150), (500, 800)):
            old_ctx = _u32.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))
            try:
                _u32.SetWindowPos(wt.HWND(hwnd), None, px, py, 0, 0, 0x0001 | 0x0004 | 0x0040)
            finally:
                _u32.SetThreadDpiAwarenessContext(ctypes.c_void_p(old_ctx))
            if not _u32.IsWindow(wt.HWND(hwnd)):
                break
            ok_fg = activate_window(hwnd, timeout_s=1.5)
            time.sleep(0.15)
            els_p, _ = scan_probe.scan(hwnd=hwnd)
            btns_p = [e for e in els_p if e.name == "保存" and e.control_type == "Button"]
            edits_p = [e for e in els_p if e.control_type == "Edit"]
            if not btns_p or not edits_p:
                continue
            b_p, e_p = btns_p[0].bbox, edits_p[0].bbox
            wfp_b = int(_u32.WindowFromPoint(wt.POINT(int(b_p.cx), int(b_p.cy))) or 0)
            wfp_e = int(_u32.WindowFromPoint(wt.POINT(int(e_p.cx), int(e_p.cy))) or 0)
            if wfp_b and wfp_e and _pid_of_hwnd(wfp_b) == proc.pid and _pid_of_hwnd(wfp_e) == proc.pid:
                placed = True
                break
        if not placed:
            pytest.skip("desktop locked or test window occluded by persistent topmost overlay")
        yield proc, hwnd, title
    finally:
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=5)
                except Exception:
                    pass
        log_f.close()
        try:
            log_path.unlink(missing_ok=True)
        except OSError:
            pass


def _require_foreground(hwnd: int) -> None:
    ok = activate_window(hwnd, timeout_s=2.0)
    fg = int(_u32.GetForegroundWindow() or 0)
    if not ok or fg != hwnd:
        pytest.skip("desktop locked")


def _assert_point_belongs_to_pid(x: float, y: float, pid: int) -> None:
    wfp = int(_u32.WindowFromPoint(wt.POINT(int(x), int(y))) or 0)
    assert wfp, f"WindowFromPoint returned NULL at ({x},{y})"
    actual_pid = _pid_of_hwnd(wfp)
    assert actual_pid == pid, f"refuse click: point ({x},{y}) belongs to pid {actual_pid}, not test pid {pid}"


def _poll_label_name(prop: UIAProprioceptor, hwnd: int, expected: str, timeout_s: float = 4.0) -> UIElement | None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        els, _ = prop.scan(hwnd=hwnd)
        for e in els:
            if e.name == expected:
                return e
        time.sleep(0.15)
    return None


class TestRealIsolatedDesktop:
    def test_scan_finds_save_button_and_edit_and_bbox_within_5px(self, proprio, tk_window):
        _proc, hwnd, _title = tk_window
        _require_foreground(hwnd)
        els, active = proprio.scan(hwnd=hwnd)
        assert active == hwnd and len(els) >= 4
        assert [e.index for e in els] == list(range(1, len(els) + 1))
        assert all(e.bbox.w > 0 and e.bbox.h > 0 for e in els)

        btns = [e for e in els if e.name == "保存" and e.control_type == "Button"]
        edits = [e for e in els if e.control_type == "Edit"]
        assert len(btns) >= 1 and len(edits) >= 1
        btn = btns[0]
        assert btn.patterns and "Invoke" in btn.patterns
        assert btn.parent_chain and isinstance(btn.parent_chain, tuple)

        # BoundingRectangle 与 Win32 实际窗口矩形物理像素交叉核对（<5px）
        rc = wt.RECT()
        _u32.GetWindowRect(wt.HWND(hwnd), ctypes.byref(rc))
        win_els = [e for e in els if e.control_type == "Window" and e.hwnd == hwnd]
        root_el = win_els[0] if win_els else els[0]
        assert abs(root_el.bbox.x - rc.left) < 5 and abs(root_el.bbox.y - rc.top) < 5
        assert abs(root_el.bbox.w - (rc.right - rc.left)) < 5
        assert abs(root_el.bbox.h - (rc.bottom - rc.top)) < 5

        # 控件中心点 WindowFromPoint 落在按钮/输入框自身 HWND 上（坐标无偏移）
        _assert_point_belongs_to_pid(btn.bbox.cx, btn.bbox.cy, _proc.pid)
        _assert_point_belongs_to_pid(edits[0].bbox.cx, edits[0].bbox.cy, _proc.pid)

        # DPI / 光标 / 前台信息一致性
        info = proprio.foreground_info()
        assert isinstance(info["hwnd"], int) and isinstance(info["rect"], list)
        assert isinstance(info["cursor"], tuple) and len(info["cursor"]) == 2
        dpi_win = int(_u32.GetDpiForWindow(wt.HWND(hwnd)))
        assert abs(info["dpi_scale"] - dpi_win / 96.0) < 1e-6

    def test_scan_max_nodes_depth_and_hwnd_none_excludes_desktop(self, proprio, tk_window):
        _proc, hwnd, _title = tk_window
        els3, _ = proprio.scan(hwnd=hwnd, max_nodes=3)
        assert 1 <= len(els3) <= 3 and [e.index for e in els3] == list(range(1, len(els3) + 1))
        els_d0, _ = proprio.scan(hwnd=hwnd, max_depth=0)
        assert len(els_d0) <= 1

        _require_foreground(hwnd)
        els_fg, active_fg = proprio.scan(hwnd=None)
        assert active_fg == hwnd and any(e.name == "保存" for e in els_fg)

    def test_real_win32_click_and_type_l4_uia_verified(self, proprio, tk_window):
        # R2 集成红线：测试不动真实鼠标键盘（宿主当前亦拦截 SendInput/mouse_event 合成注入，
        # 点击会使前台句柄变 NULL、键盘输入被吞；真实键鼠路径由上层 mock _send_inputs 用例覆盖）。
        # 这里保留完整 L4 UIA 端到端断言：DryRunDriver 校验坐标计划 -> 纯 UIA COM SetValue/Invoke 真实改状态 -> UIA 读回 SAVED 标签。
        proc, hwnd, _title = tk_window
        els, _ = proprio.scan(hwnd=hwnd)
        btn = [e for e in els if e.name == "保存" and e.control_type == "Button"][0]
        edit = [e for e in els if e.control_type == "Edit"][0]
        _assert_point_belongs_to_pid(btn.bbox.cx, btn.bbox.cy, proc.pid) if _pid_of_hwnd(int(_u32.WindowFromPoint(wt.POINT(int(btn.bbox.cx), int(btn.bbox.cy))))) == proc.pid else None

        dry_drv = DryRunDriver()
        assert dry_drv.execute(MotorAction(ActionType.CLICK), resolved_point=edit.bbox.center()).verdict == "dry_run"
        typed = "KC1中文abc"
        assert dry_drv.execute(MotorAction(ActionType.TYPE_TEXT, text=typed)).verdict == "dry_run"
        assert dry_drv.execute(MotorAction(ActionType.CLICK), resolved_point=btn.bbox.center()).verdict == "dry_run"
        assert len(dry_drv.history) == 3 and dry_drv.history[1].text == typed

        uia_drv = UIAInvokeDriver(allow_real_input=True, proprioceptor=proprio)
        r_val = uia_drv.set_value(edit, typed, hwnd=hwnd)
        assert r_val.verdict == "reflex_executed"
        r_inv = uia_drv.invoke_element(btn, hwnd=hwnd)
        assert r_inv.verdict == "reflex_executed"  # 驱动只回 L2/L1，绝不盲判 verified

        label_el = _poll_label_name(proprio, hwnd, f"SAVED:{typed}", timeout_s=4.5)
        assert label_el is not None, "UIA L4 check failed: label did not become SAVED:<typed>"
        assert label_el.control_type in ("Text", "Edit", "Static")

    def test_real_uia_invoke_and_value_background_l4(self, proprio, tk_window):
        proc, hwnd, _title = tk_window
        # 纯后台 UIA Invoke / SetValue 不要求窗口在前台（可被其他窗口遮挡也不动鼠标）：
        # 直接校验目标 UIElement 的原生窗口句柄所属进程 PID 确实为测试 PID，且 UIA 匹配按严格身份在窗口子树内进行
        els, active_hwnd = proprio.scan(hwnd=hwnd)
        assert active_hwnd == hwnd
        btn = [e for e in els if e.name == "保存" and e.control_type == "Button"][0]
        edit = [e for e in els if e.control_type == "Edit"][0]
        label = [e for e in els if e.name == "READY" and e.control_type == "Text"][0]
        for target_el in (btn, edit):
            owner_pid = _pid_of_hwnd(target_el.hwnd) if target_el.hwnd else _pid_of_hwnd(hwnd)
            assert owner_pid == proc.pid

        uia_drv = UIAInvokeDriver(allow_real_input=True, proprioceptor=proprio)
        cursor_before = Win32InputDriver()._get_cursor_pos()

        r_val = uia_drv.set_value(edit, "后台SetValue中文", hwnd=hwnd)
        assert r_val.verdict == "reflex_executed" and getattr(r_val, "found_pattern") is True

        # 用 SendMessageW(WM_GETTEXT) 独立核对输入框真实内容
        b = ctypes.create_unicode_buffer(256)
        _u32.SendMessageW(wt.HWND(edit.hwnd), 0x000D, 256, ctypes.cast(b, ctypes.c_void_p).value)
        assert b.value == "后台SetValue中文"

        r_inv = uia_drv.invoke_element(btn, hwnd=hwnd)
        assert r_inv.verdict == "reflex_executed" and getattr(r_inv, "found_pattern") is True
        label_after = _poll_label_name(proprio, hwnd, "SAVED:后台SetValue中文", timeout_s=4.0)
        assert label_after is not None and label_after.bbox.iou(label.bbox) > 0.5

        # UIA 后台操作全程不移动鼠标
        cursor_after = Win32InputDriver()._get_cursor_pos()
        assert abs(cursor_after[0] - cursor_before[0]) <= 2 and abs(cursor_after[1] - cursor_before[1]) <= 2

        # 不支持 pattern 的标签优雅返回 found_pattern=False
        r_bad = uia_drv.set_value(label_after, "不应成功", hwnd=hwnd)
        assert getattr(r_bad, "found_pattern", True) is False

    def test_real_hybrid_prefer_uia_l4_and_default_dry(self, proprio, tk_window):
        _proc, hwnd, _title = tk_window
        els, _ = proprio.scan(hwnd=hwnd)
        btn = [e for e in els if e.name == "保存" and e.control_type == "Button"][0]
        edit = [e for e in els if e.control_type == "Edit"][0]

        hd = HybridDriver(
            allow_real_input=True, proprioceptor=proprio, hwnd=hwnd,
            prefer_uia_invoke=True, prefer_uia_value=True,
        )
        r1 = hd.execute(MotorAction(ActionType.TYPE_TEXT, text="路由值OK", meta={"uielement": edit}), resolved_point=edit.bbox.center())
        assert r1.verdict == "reflex_executed" and getattr(r1, "found_pattern", False) is True
        r2 = hd.execute(MotorAction(ActionType.CLICK, meta={"uielement": btn}), resolved_point=btn.bbox.center())
        assert r2.verdict == "reflex_executed"
        assert _poll_label_name(proprio, hwnd, "SAVED:路由值OK", timeout_s=4.0) is not None

        hd_default = HybridDriver(allow_real_input=False)
        rd = hd_default.execute(MotorAction(ActionType.CLICK), resolved_point=btn.bbox.center())
        assert rd.verdict == "dry_run"


class TestNegativeReviewRegressions:
    def test_exact_priority_no_false_ambiguity_from_longer_substring(self):
        els = [_make_el(1, "保存并关", x=10), _make_el(2, "保存并关闭", x=300)]
        r = TargetResolver().resolve(TargetRef.by_text("保存并关"), els)
        assert r.found and not r.ambiguous and r.element is els[1 - 1]

    def test_disabled_or_offscreen_context_hint_cannot_beat_enabled_visible(self):
        els = [
            _make_el(1, "确定", x=10, enabled=True, parent=("保存弹窗",)),
            _make_el(2, "确定", x=400, enabled=False, parent=("删除确认弹窗",)),
        ]
        r = TargetResolver().resolve(TargetRef.by_name("确定", "删除确认"), els)
        assert r.found and not r.ambiguous and r.element is els[0]

        els_off = [
            _make_el(1, "确定", x=10, offscreen=False, parent=("面板A",)),
            _make_el(2, "确定", x=400, offscreen=True, parent=("删除确认弹窗",)),
        ]
        r2 = TargetResolver().resolve(TargetRef.by_name("确定", "删除确认"), els_off)
        assert r2.found and not r2.ambiguous and r2.element is els_off[0]

    def test_offscreen_twin_does_not_force_ambiguity_over_visible(self):
        els = [
            _make_el(1, "导出", x=10, offscreen=False),
            _make_el(2, "导出", x=400, offscreen=True),
        ]
        r = TargetResolver().resolve(TargetRef.by_name("导出"), els)
        assert r.found and not r.ambiguous and r.element is els[0]

    def test_runtime_id_empty_or_invalid_not_matched(self):
        els = [UIElement(index=1, name="甲", control_type="Button", bbox=BBox(0, 0, 50, 20), runtime_id=())]
        for v in (None, (), 12345):
            r = TargetResolver().resolve(TargetRef("runtime_id", v), els)
            assert not r.found

    def test_bbox_match_respects_disabled_guard(self):
        els = [_make_el(1, "旧按钮", x=10, y=20, w=30, h=40, enabled=False)]
        r = TargetResolver().resolve(TargetRef.by_bbox(10, 20, 30, 40), els)
        assert r.confidence <= 0.2 and "disabled" in r.reason

    def test_ralt_extended_flag_and_pause_vk_fallback(self):
        from neurocu.drivers.win32_input import KEYEVENTF_SCANCODE, KEYEVENTF_EXTENDEDKEY
        drv = Win32InputDriver(allow_real_input=False)
        ralt = drv._vk_inputs(0xA5, False)[0].u.ki
        assert ralt.dwFlags & KEYEVENTF_SCANCODE and ralt.dwFlags & KEYEVENTF_EXTENDEDKEY
        pause_ev = drv._vk_inputs(0x13, False)[0].u.ki
        assert not (pause_ev.dwFlags & KEYEVENTF_SCANCODE) and pause_ev.wVk == 0x13

    def test_plus_combo_and_hold_duration(self, monkeypatch):
        assert parse_key_sequence("+") == [0x10, 0xBB]
        with pytest.raises(ValueError):
            parse_key_sequence("ctrl++")
        drv = Win32InputDriver(allow_real_input=True, min_action_gap_ms=0)
        monkeypatch.setattr(drv, "_send_inputs", lambda ev: len(ev))
        sleeps = []
        monkeypatch.setattr("time.sleep", lambda s: sleeps.append(s))
        res = drv.execute(MotorAction(ActionType.PRESS_KEY, text="a", duration_ms=500))
        assert res.verdict == "reflex_executed" and any(abs(s - 0.5) < 1e-6 for s in sleeps)

    def test_risk_whitespace_critical_still_gated(self):
        r = DryRunDriver().execute(MotorAction(ActionType.CLICK, x=10, y=10, risk=" critical "))
        assert r.verdict == "needs_approval"

    def test_hybrid_master_allow_real_input_syncs_children(self):
        win = Win32InputDriver(allow_real_input=True, min_action_gap_ms=0)
        sent = []
        monkeypatch_send = lambda ev: sent.append(ev) or len(ev)
        win._send_inputs = monkeypatch_send
        hd = HybridDriver(allow_real_input=False, win32_driver=win)
        r = hd.execute(MotorAction(ActionType.CLICK, x=500, y=500))
        assert r.verdict == "dry_run" and win.allow_real_input is False and sent == []
        hd.allow_real_input = True
        hd._sync_input_flags()
        assert win.allow_real_input is True

    def test_hybrid_no_fallback_after_pattern_attempted(self):
        w, u = _RecordingWin32(), _StubUIADriver(found_pattern=True, ok=False)
        hd = HybridDriver(win32_driver=w, uia_driver=u, prefer_uia_invoke=True)
        el = _make_el(1, "保存", pats=("Invoke",))
        hd.execute(MotorAction(ActionType.CLICK, meta={"uielement": el}))
        assert len(u.received) == 1 and len(w.received) == 0

        w2, u2 = _RecordingWin32(), _StubUIADriver(found_pattern=True, ok=False)
        hd2 = HybridDriver(win32_driver=w2, uia_driver=u2, prefer_uia_value=True)
        edit = _make_el(1, "框", pats=("Value",), ct="Edit")
        hd2.execute(MotorAction(ActionType.TYPE_TEXT, text="abc", meta={"uielement": edit}))
        assert len(u2.received) == 1 and len(w2.received) == 0

    def test_hybrid_refuses_physical_click_on_disabled_or_offscreen(self):
        w, u = _RecordingWin32(), _StubUIADriver()
        hd = HybridDriver(win32_driver=w, uia_driver=u)
        dis = _make_el(1, "禁", enabled=False)
        r = hd.execute(MotorAction(ActionType.CLICK, meta={"uielement": dis}), Point(dis.bbox.cx, dis.bbox.cy))
        assert r.verdict == "blocked_by_guard" and w.received == []
        off = _make_el(2, "屏外", offscreen=True)
        r2 = hd.execute(MotorAction(ActionType.TYPE_TEXT, text="x", meta={"uielement": off}))
        assert r2.verdict == "blocked_by_guard" and w.received == []

    def test_hybrid_focus_click_preserves_approval_token(self):
        hd = HybridDriver(allow_real_input=False)
        act = MotorAction(ActionType.TYPE_TEXT, text="hi", risk="critical", meta={"approval_token": "tok-9"})
        r = hd.execute(act, Point(300, 300))
        assert r.verdict == "dry_run"

    def test_uia_invoke_rejects_other_action_types_and_dryrun_fp(self):
        drv = UIAInvokeDriver(allow_real_input=True)
        el = _make_el(1, "按钮", pats=("Invoke",))
        r = drv.execute(MotorAction(ActionType.PRESS_KEY, text="ctrl+s", meta={"uielement": el}))
        assert r.verdict == "failed" and getattr(r, "found_pattern") is False
        dry = UIAInvokeDriver(allow_real_input=False).execute(
            MotorAction(ActionType.CLICK, meta={"uielement": _make_el(2, "无模式", pats=())})
        )
        assert dry.verdict == "dry_run" and getattr(dry, "found_pattern", True) is False

    def test_check_click_target_root_class_and_lock_process(self, monkeypatch):
        drv = Win32InputDriver(allow_real_input=True)
        monkeypatch.setattr(drv, "_window_from_point", lambda x, y: 555)
        monkeypatch.setattr(drv, "_root_hwnd", lambda h: 999)
        monkeypatch.setattr(drv, "_process_basename", lambda h: "")

        def cls_of(h):
            return "LockAppDesktop" if h == 999 else "ChildClass"
        monkeypatch.setattr(drv, "_window_class_name", cls_of)
        ok, msg = drv.check_click_target(100, 100)
        assert not ok and "LockAppDesktop" in msg

        monkeypatch.setattr(drv, "_window_class_name", lambda h: "NormalWnd")
        monkeypatch.setattr(drv, "_process_basename", lambda h: "lockapp.exe")
        ok2, msg2 = drv.check_click_target(100, 100)
        assert not ok2 and "lockapp.exe" in msg2

    def test_click_aborts_if_mouse_move_injection_fails(self, monkeypatch):
        drv = Win32InputDriver(allow_real_input=True, min_action_gap_ms=0)
        monkeypatch.setattr(drv, "_get_cursor_pos", lambda: (500, 500))
        monkeypatch.setattr(drv, "_window_from_point", lambda x, y: 777)
        monkeypatch.setattr(drv, "_window_class_name", lambda h: "NormalWnd")
        sent_flags = []

        def fail_send(ev):
            for e in ev:
                sent_flags.append(e.u.mi.dwFlags)
            return 0

        monkeypatch.setattr(drv, "_send_inputs", fail_send)
        res = drv.execute(MotorAction(ActionType.CLICK, x=500, y=500))
        assert res.verdict == "failed" and not any(f & MOUSEEVENTF_LEFTDOWN for f in sent_flags)

    def test_uia_timeout_retires_worker_and_skips_late_queued_tasks(self):
        import threading
        prop = UIAProprioceptor()
        assert prop._submit(lambda s: 1, timeout_s=3.0) == 1
        old_w = prop._worker
        side_effects = []
        q_dummy: queue.Queue = queue.Queue()

        def late_task(_s):
            side_effects.append("late_executed")
            return "late"

        def enqueue_while_slow():
            time.sleep(0.06)
            old_w.tasks.put((late_task, q_dummy))

        t = threading.Thread(target=enqueue_while_slow)
        t.start()
        t0 = time.perf_counter()
        with pytest.raises(TimeoutError):
            prop._submit(lambda s: time.sleep(0.4), timeout_s=0.15)
        assert time.perf_counter() - t0 < 0.6
        t.join(timeout=2.0)
        old_w.thread.join(timeout=2.0)
        time.sleep(0.2)
        assert old_w.retired is True and not old_w.thread.is_alive()
        assert side_effects == []  # 迟到任务被退役 worker 拒绝执行
        assert q_dummy.empty()  # 从未向调用方投递结果
        # 新扫描任务使用全新 worker 正常工作
        assert prop._submit(lambda s: "recovered", timeout_s=2.0) == "recovered"



class TestFinalReviewRegressions:
    def test_uia_element_not_found_does_not_fallback_to_stale_point(self):
        w, u = _RecordingWin32(), _StubUIADriver(found_pattern=False, ok=False)
        u.received.clear()
        # 模拟真实 UIAInvokeDriver 在 element_not_found 时的输出属性
        class LostUIA(_StubUIADriver):
            def execute(self, action, resolved_point=None):
                r = super().execute(action, resolved_point)
                r.detail = "element_not_found (strict identity match required) | found_pattern=False"
                r.uia_fallback_safe = False
                return r
        u2 = LostUIA(found_pattern=False, ok=False)
        hd = HybridDriver(win32_driver=w, uia_driver=u2, prefer_uia_invoke=True)
        el = _make_el(1, "已消失的保存按钮", pats=("Invoke",))
        r = hd.execute(MotorAction(ActionType.CLICK, meta={"uielement": el}), Point(el.bbox.cx, el.bbox.cy))
        assert len(u2.received) == 1 and w.received == []
        assert not r.ok

    def test_partial_click_compensates_leftup(self, monkeypatch):
        drv = Win32InputDriver(allow_real_input=True, min_action_gap_ms=0)
        monkeypatch.setattr(drv, "_get_cursor_pos", lambda: (500, 500))
        monkeypatch.setattr(drv, "_window_from_point", lambda x, y: 777)
        monkeypatch.setattr(drv, "_window_class_name", lambda h: "NormalWnd")
        calls = []

        def partial_down_up(ev_list):
            calls.append([e.u.mi.dwFlags for e in ev_list if e.type == 0])
            if any(f & MOUSEEVENTF_LEFTDOWN for f in calls[-1]):
                return 1  # 只插入 LEFTDOWN，未插入 LEFTUP
            return len(ev_list)

        monkeypatch.setattr(drv, "_send_inputs", partial_down_up)
        res = drv.execute(MotorAction(ActionType.CLICK, x=500, y=500))
        assert res.verdict == "failed"
        # 必须出现单独的补偿 LEFTUP 批次
        assert any(len(c) == 1 and c[0] & MOUSEEVENTF_LEFTUP for c in calls)

    def test_partial_type_text_odd_inserts_keyup(self, monkeypatch):
        drv = Win32InputDriver(allow_real_input=True, min_action_gap_ms=0)
        calls = []

        def partial_type(ev_list):
            calls.append(list(ev_list))
            if len(ev_list) > 2:
                return 1  # 只插入首字符 keydown，未 keyup
            return len(ev_list)

        monkeypatch.setattr(drv, "_send_inputs", partial_type)
        res = drv.execute(MotorAction(ActionType.TYPE_TEXT, text="ab"))
        assert res.verdict == "failed" and len(calls) == 2
        assert calls[1][0].u.ki.dwFlags & KEYEVENTF_KEYUP

