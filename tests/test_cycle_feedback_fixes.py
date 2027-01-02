# -*- coding: utf-8 -*-
"""周期反馈回归测试（全部离线 mock / 纯内存，不连接桌面、不点真实软件）：
1. Electron 从宿主环境启动秒退（ELECTRON_RUN_AS_NODE / ELECTRON_* 污染）；
2. 200% DPI 缩放下 GetWindowRect 逻辑坐标与抓屏物理像素不一致；
3. UIA 长时间运行假死/模型标签丢失：硬超时 + 选择后强制回读 + 连续失败阈值重启客户端。
"""
from __future__ import annotations

import ctypes
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

import neurocu.dpi as dpi
import neurocu.process_launch as pl
import neurocu.vision.screen_capture as sc
from neurocu.contracts import BBox, UIElement
from neurocu.proprio.uia_win import UIAProprioceptor


# ---------------------------------------------------------------- 问题 1：Electron 环境清理与启动


def test_clean_electron_env_strips_run_as_node_case_insensitively_without_mutation():
    src = {
        "PATH": "bin",
        "ELECTRON_RUN_AS_NODE": "1",
        "electron_no_attach_console": "1",
        "ELECTRON_ENABLE_LOGGING": "1",
        "NORMAL_VAR": "keep",
    }
    cleaned = pl.clean_electron_env(src)
    assert "PATH" in cleaned and cleaned["PATH"] == "bin" and cleaned["NORMAL_VAR"] == "keep"
    assert all(not k.upper().startswith("ELECTRON_") for k in cleaned)
    assert src["ELECTRON_RUN_AS_NODE"] == "1"  # 不修改调用方字典

    partial = pl.clean_electron_env(src, strip_electron_prefix=False)
    assert "ELECTRON_RUN_AS_NODE" not in partial
    assert partial["ELECTRON_ENABLE_LOGGING"] == "1"


def test_clean_electron_env_extra_env_and_keep_list():
    cleaned = pl.clean_electron_env(
        {"ELECTRON_RUN_AS_NODE": "1"},
        extra_env={"ELECTRON_RUN_AS_NODE": "0", "ELECTRON_FOO": "bar"},
        keep=("ELECTRON_FOO",),
    )
    assert "ELECTRON_RUN_AS_NODE" not in cleaned  # extra_env 里的同名变量也拦截
    assert cleaned["ELECTRON_FOO"] == "bar"


def test_launch_process_sanitizes_host_env_and_enables_dpi(monkeypatch):
    monkeypatch.setenv("ELECTRON_RUN_AS_NODE", "1")
    monkeypatch.setenv("ELECTRON_HOST_FLAG", "x")
    monkeypatch.setenv("KEEP_PATH_TOKEN", "present")
    dpi_calls = []
    monkeypatch.setattr(pl, "ensure_dpi_awareness", lambda: dpi_calls.append(1) or True)
    seen = {}

    def fake_popen(args, **kw):
        seen["args"] = args
        seen.update(kw)
        return SimpleNamespace(pid=1234)

    proc = pl.launch_process(["wb_client.exe"], popen_fn=fake_popen)
    assert proc.pid == 1234
    assert dpi_calls == [1]
    env = seen["env"]
    assert "ELECTRON_RUN_AS_NODE" not in env and "ELECTRON_HOST_FLAG" not in env
    assert env.get("KEEP_PATH_TOKEN") == "present"


def test_launch_electron_app_forces_clean_env_even_if_disabled(monkeypatch):
    seen = {}

    def fake_popen(args, **kw):
        seen.update(args=args, **kw)
        return object()

    monkeypatch.setattr(pl, "ensure_dpi_awareness", lambda: True)
    pl.launch_electron_app("client.exe", ["--flag"], env={"ELECTRON_RUN_AS_NODE": "1"}, clean_electron=False, popen_fn=fake_popen)
    assert seen["args"] == ["client.exe", "--flag"]
    assert "ELECTRON_RUN_AS_NODE" not in seen["env"]


def test_launch_process_real_child_python_does_not_inherit_electron_run_as_node(monkeypatch):
    import sys

    monkeypatch.setenv("ELECTRON_RUN_AS_NODE", "1")
    proc = pl.launch_process(
        [sys.executable, "-B", "-c", "import os, sys; sys.exit(0 if 'ELECTRON_RUN_AS_NODE' not in os.environ else 7)"],
    )
    assert proc.wait(timeout=15) == 0


# ---------------------------------------------------------------- 问题 2：统一 DPI 感知与物理窗口矩形


@pytest.fixture(autouse=True)
def _reset_dpi_cache():
    dpi._DPI_READY = False
    yield
    dpi._DPI_READY = False


def test_ensure_dpi_awareness_prefers_per_monitor_v2_context(monkeypatch):
    u32 = SimpleNamespace(SetProcessDpiAwarenessContext=Mock(return_value=True))
    shcore = SimpleNamespace(SetProcessDpiAwareness=Mock(return_value=0))
    monkeypatch.setattr(dpi, "_is_windows", lambda: True)
    monkeypatch.setattr(dpi, "_load_dlls", lambda: (u32, shcore))

    assert dpi.ensure_dpi_awareness() is True
    u32.SetProcessDpiAwarenessContext.assert_called_once()
    assert u32.SetProcessDpiAwarenessContext.call_args[0][0].value == (dpi.PER_MONITOR_AWARE_V2 & 0xFFFFFFFFFFFFFFFF)
    shcore.SetProcessDpiAwareness.assert_not_called()

    # 幂等：第二次不再重复调用系统 API
    assert dpi.ensure_dpi_awareness() is True
    u32.SetProcessDpiAwarenessContext.assert_called_once()


def test_ensure_dpi_awareness_falls_back_to_shcore_level_2(monkeypatch):
    u32 = SimpleNamespace(
        SetProcessDpiAwarenessContext=Mock(return_value=False),
        SetProcessDPIAware=Mock(return_value=True),
    )
    shcore = SimpleNamespace(SetProcessDpiAwareness=Mock(return_value=0))
    monkeypatch.setattr(dpi, "_is_windows", lambda: True)
    monkeypatch.setattr(dpi, "_load_dlls", lambda: (u32, shcore))

    assert dpi.ensure_dpi_awareness() is True
    shcore.SetProcessDpiAwareness.assert_called_once_with(dpi.PROCESS_PER_MONITOR_DPI_AWARE)
    u32.SetProcessDPIAware.assert_not_called()


def test_ensure_dpi_awareness_handles_already_set_e_accessdenied(monkeypatch):
    u32 = SimpleNamespace(
        SetProcessDpiAwarenessContext=Mock(return_value=False),
        SetProcessDPIAware=Mock(return_value=False),
    )
    shcore = SimpleNamespace(SetProcessDpiAwareness=Mock(return_value=0x80070005 - 0x100000000))
    monkeypatch.setattr(dpi, "_is_windows", lambda: True)
    monkeypatch.setattr(dpi, "_load_dlls", lambda: (u32, shcore))

    assert dpi.ensure_dpi_awareness() is True
    u32.SetProcessDPIAware.assert_not_called()


def test_ensure_dpi_awareness_non_windows_is_noop(monkeypatch):
    monkeypatch.setattr(dpi, "_is_windows", lambda: False)
    monkeypatch.setattr(dpi, "_load_dlls", Mock(side_effect=AssertionError("must not load dll")))
    assert dpi.ensure_dpi_awareness() is False


def test_physical_window_rect_uses_physical_thread_context_and_restores(monkeypatch):
    monkeypatch.setattr(dpi, "_is_windows", lambda: True)
    monkeypatch.setattr(dpi, "ensure_dpi_awareness", lambda: True)
    ctx_calls = []

    def fake_set_thread_ctx(v):
        ctx_calls.append(v.value if v is not None else None)
        return 88  # 模拟旧上下文句柄值

    def fake_get_window_rect(hwnd, ptr):
        rc = ctypes.cast(ptr, ctypes.POINTER(dpi._RECT)).contents
        rc.left, rc.top, rc.right, rc.bottom = 1560, 400, 4680, 2080
        return 1

    u32 = SimpleNamespace(
        SetThreadDpiAwarenessContext=fake_set_thread_ctx,
        GetWindowRect=fake_get_window_rect,
    )
    # 200% 缩放下物理像素 1560..4680（宽 3120），绝不被当作逻辑坐标减半
    rect = dpi.physical_window_rect(777, user32=u32)
    assert rect == (1560, 400, 4680, 2080)
    assert ctx_calls[0] == (dpi.PER_MONITOR_AWARE_V2 & 0xFFFFFFFFFFFFFFFF) and ctx_calls[-1] == 88


def test_win_capture_window_uses_physical_rect_after_dpi(monkeypatch):
    monkeypatch.setattr(sc, "u32", Mock(IsWindow=Mock(return_value=True)))
    monkeypatch.setattr(sc, "g32", Mock())
    monkeypatch.setattr(sc, "set_dpi_awareness", Mock())
    monkeypatch.setattr(sc, "physical_window_rect", lambda hwnd, user32=None: (0, 0, 800, 600))
    monkeypatch.setattr(sc, "_blit_from_screen", lambda *a, **k: np.zeros((600, 800, 3), dtype=np.uint8))

    cap = sc.WinScreenCapture()
    out = cap.capture_window(123, use_print_window=False)
    assert out is not None
    arr, box = out
    assert arr.shape == (600, 800, 3)
    assert box == BBox(0, 0, 800, 600)
    sc.set_dpi_awareness.assert_called()


# ---------------------------------------------------------------- 问题 3：UIA 超时、模型标签回读与阈值重启


def _mk_el(name: str, ct: str = "Button", aid: str = "") -> UIElement:
    return UIElement(
        index=1, name=name, control_type=ct, bbox=BBox(100, 100, 200, 40),
        automation_id=aid, hwnd=777, patterns=("Invoke",),
    )


def _selector_env(monkeypatch, scans):
    monkeypatch.setattr("sys.platform", "win32")
    prop = UIAProprioceptor(model_select_failure_threshold=3)
    scan_iter = iter(scans)

    def fake_scan(hwnd=None, max_nodes=1000, max_depth=12, timeout_s=4.0):
        item = next(scan_iter, [])
        if isinstance(item, str) and item == "__TIMEOUT__":
            prop.last_timed_out = True
            prop.last_error = "scan_hard_timeout"
            return [], 777
        prop.last_timed_out = False
        return list(item), 777

    invokes = []
    monkeypatch.setattr(prop, "scan", fake_scan)
    monkeypatch.setattr(prop, "invoke_control", lambda el, use_value=False, hwnd_hint=0, timeout_s=3.0: (
        invokes.append(el.name) or (True, True, "InvokePattern.Invoke ok")
    ))
    return prop, invokes


def test_select_model_happy_path_requires_fresh_uia_label_readback(monkeypatch):
    s, m = "Select model", "Hy4.1 flash"
    prop, invokes = _selector_env(monkeypatch, [
        [_mk_el(s)],                 # 初始扫描：Select model 按钮
        [_mk_el(s), _mk_el(m)],      # 下拉展开：目标模型选项出现
        [_mk_el(m, ct="ComboBox")],  # 点击后新鲜 UIA 回读：标签已变为目标模型
    ])
    cb = Mock(return_value=True)
    out = prop.select_model(m, hwnd=777, restart_callback=cb)
    assert out["ok"] is True and out["verified"] is True
    assert out["reason"] == "model_label_readback_verified"
    assert invokes == [s, m]
    assert out["attempts"][-1] == {"step": "readback_scan", "found": True}
    cb.assert_not_called()


def test_select_model_does_not_pass_on_stale_preclick_tree(monkeypatch):
    s, m = "Select model", "Hy4.1 flash"
    stale_before = [_mk_el(s), _mk_el("Hy3", ct="Text"), _mk_el(m)]
    after_tree = [_mk_el(s), _mk_el("Hy3", ct="Text")]  # 点击后下拉收起但标签未更新
    prop, _ = _selector_env(monkeypatch, [stale_before, stale_before] + [after_tree] * 30)
    out = prop.select_model(m, hwnd=777, readback_timeout_s=0.12)
    assert out["ok"] is False and out["verified"] is False
    assert out["reason"] == "model_label_readback_timeout"
    assert out["consecutive_failures"] == 1 and out["restarted"] is False


def test_select_model_scan_hard_timeout_triggers_client_restart_at_threshold(monkeypatch):
    prop, _ = _selector_env(monkeypatch, ["__TIMEOUT__"] * 10)
    cb = Mock(return_value=True)
    prop.model_select_failure_threshold = 3

    r1 = prop.select_model("Hy4.1 flash", hwnd=777, timeout_s=0.05, restart_callback=cb)
    r2 = prop.select_model("Hy4.1 flash", hwnd=777, timeout_s=0.05, restart_callback=cb)
    r3 = prop.select_model("Hy4.1 flash", hwnd=777, timeout_s=0.05, restart_callback=cb)
    assert r1["reason"] == "uia_scan_timeout" and r1["consecutive_failures"] == 1 and not r1["restarted"]
    assert r2["consecutive_failures"] == 2 and not r2["restarted"]
    assert r3["restarted"] is True and r3["restart_attempted"] is True and r3["consecutive_failures"] == 0
    cb.assert_called_once_with(777)

    # 重启后再次失败计数从 1 重新累计，而非立即重复重启
    r4 = prop.select_model("Hy4.1 flash", hwnd=777, timeout_s=0.05, restart_callback=cb)
    assert r4["consecutive_failures"] == 1 and not r4["restarted"]
    cb.assert_called_once()


def test_select_model_success_resets_consecutive_failure_streak(monkeypatch):
    s, m = "Select model", "Hy4.1 flash"
    prop, _ = _selector_env(monkeypatch, [
        [_mk_el("OtherButton")],     # 第 1 次：树里拿不到 Select model
        [_mk_el(s)], [_mk_el(s), _mk_el(m)], [_mk_el(m)],
    ])
    prop.model_select_failure_threshold = 2
    bad = prop.select_model(m, hwnd=777)
    assert not bad["ok"] and bad["reason"] == "selector_not_found" and bad["consecutive_failures"] == 1
    good = prop.select_model(m, hwnd=777)
    assert good["ok"] and prop.consecutive_model_failures == 0


def test_verify_label_returns_false_on_scan_timeout(monkeypatch):
    prop, _ = _selector_env(monkeypatch, ["__TIMEOUT__"])
    assert prop.verify_label("Select model", hwnd=777, timeout_s=0.05) is False


def test_restart_client_for_hwnd_guards_pid_and_exe_path(monkeypatch):
    import os

    monkeypatch.setattr(pl.sys, "platform", "win32")
    term = Mock(return_value=True)
    monkeypatch.setattr(pl, "_terminate_pid", term)

    # 自身 PID 与系统关键 PID 一律拒绝
    monkeypatch.setattr(pl, "_pid_for_hwnd", lambda hwnd: os.getpid())
    assert pl.restart_client_for_hwnd(777) is False
    monkeypatch.setattr(pl, "_pid_for_hwnd", lambda hwnd: 4)
    assert pl.restart_client_for_hwnd(777) is False

    # 取不到 exe 路径时不终止进程，防止杀掉后无法拉起
    monkeypatch.setattr(pl, "_pid_for_hwnd", lambda hwnd: 424242)
    monkeypatch.setattr(pl, "_image_path_for_pid", lambda pid: "")
    assert pl.restart_client_for_hwnd(777) is False
    term.assert_not_called()


def test_restart_client_for_hwnd_restarts_only_target_pid_with_clean_env(monkeypatch):
    monkeypatch.setattr(pl.sys, "platform", "win32")
    monkeypatch.setattr(pl, "_pid_for_hwnd", lambda hwnd: 424242)
    monkeypatch.setattr(pl, "_image_path_for_pid", lambda pid: "client_app.exe")
    term = Mock(return_value=True)
    monkeypatch.setattr(pl, "_terminate_pid", term)
    monkeypatch.setattr(pl, "ensure_dpi_awareness", lambda: True)
    spawned = {}

    def fake_popen(args, **kw):
        spawned.update(args=args, **kw)
        return SimpleNamespace(pid=555555)

    ok = pl.restart_client_for_hwnd(
        777, extra_args=["--reopen"], env={"ELECTRON_RUN_AS_NODE": "1", "PATH": "bin"}, popen_fn=fake_popen
    )
    assert ok is True
    term.assert_called_once_with(424242)
    assert spawned["args"] == ["client_app.exe", "--reopen"]
    assert "ELECTRON_RUN_AS_NODE" not in spawned["env"] and spawned["env"]["PATH"] == "bin"
