# -*- coding: utf-8 -*-
"""AdaptiveInputDriver 真实独立记事本端到端验收脚本（仅操作本次自启测试文件对应的窗口）。

安全红线：
- 启动前断言当前没有任何标题含 adaptive_test_target.txt 的窗口，绝不操作既有同名窗口；
- 严格只向标题含 adaptive_test_target.txt 的本测试记事本窗口发消息；
- 清理时先只对本测试窗口发 WM_CLOSE；仅在确认窗口所属进程不是启动前既有进程且没有任何其它可见窗口时，
  才用 taskkill /PID <pid> /F（绝不带 /T，避免误杀 UWP 包进程组内其它记事本实例）。

运行：
  python -B scripts/verify_adaptive_notepad.py
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from neurocu.drivers.adaptive_input import AdaptiveInputDriver  # noqa: E402
from neurocu.proprio.uia_win import UIAProprioceptor  # noqa: E402

_u32 = ctypes.windll.user32
_k32 = ctypes.windll.kernel32

WM_CLOSE = 0x0010
WM_KEYDOWN = 0x0100
WM_KEYUP = 0x0101
VK_CONTROL = 0x11
VK_S = 0x53

TARGET_NAME = "adaptive_test_target.txt"
TITLE_TOKEN = "adaptive_test_target.txt"
INIT_TEXT = "原始草稿第一行。"
APPEND_TEXT = "【NeuroCU追加成功】"
EXPECTED_1 = INIT_TEXT + APPEND_TEXT
EXPECTED_3 = "确认覆盖全文2027"


def _enum_windows() -> list[tuple[int, str, str, int]]:
    """返回 [(hwnd, title, class_name, pid)]（仅可见顶层窗口）。"""
    out: list[tuple[int, str, str, int]] = []
    CB = ctypes.WINFUNCTYPE(ctypes.c_bool, wt.HWND, wt.LPARAM)

    def _cb(h, _lp):
        try:
            if not _u32.IsWindowVisible(h):
                return True
            buf = ctypes.create_unicode_buffer(512)
            n = _u32.GetWindowTextW(h, buf, 512)
            title = buf[:n] if n > 0 else ""
            cbuf = ctypes.create_unicode_buffer(128)
            cn = _u32.GetClassNameW(h, cbuf, 128)
            cname = cbuf[:cn] if cn > 0 else ""
            pid = wt.DWORD(0)
            _u32.GetWindowThreadProcessId(h, ctypes.byref(pid))
            out.append((int(h), title, cname, int(pid.value)))
        except Exception:
            pass
        return True

    _u32.EnumWindows(CB(_cb), 0)
    return out


def _test_windows() -> list[tuple[int, str, str, int]]:
    return [w for w in _enum_windows() if w[2] == "Notepad" and TITLE_TOKEN in w[1]]


def _all_notepad_pids() -> set[int]:
    pids = {w[3] for w in _enum_windows() if w[2] == "Notepad"}
    # 同时把无可见窗口的 Notepad.exe 后台进程纳入保护基线（不主动结束它们）
    try:
        r = subprocess.run(
            ["tasklist", "/FI", "IMAGENAME eq Notepad.exe", "/FO", "CSV", "/NH"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10,
        )
        for line in r.stdout.splitlines():
            parts = [p.strip('"') for p in line.split('","')]
            if len(parts) >= 2 and parts[0].lower() == "notepad.exe" and parts[1].isdigit():
                pids.add(int(parts[1]))
    except Exception:
        pass
    return pids


def _pid_exists(pid: int) -> bool:
    h = _k32.OpenProcess(0x1000, False, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return False
    _k32.CloseHandle(h)
    return True


def _visible_windows_of_pid(pid: int) -> list[tuple[int, str]]:
    return [(w[0], w[1]) for w in _enum_windows() if w[3] == pid]


def _post_ctrl_s(hwnd: int) -> None:
    _u32.PostMessageW(wt.HWND(hwnd), WM_KEYDOWN, VK_CONTROL, 0)
    _u32.PostMessageW(wt.HWND(hwnd), WM_KEYDOWN, VK_S, 0)
    _u32.PostMessageW(wt.HWND(hwnd), WM_KEYUP, VK_S, 0)
    _u32.PostMessageW(wt.HWND(hwnd), WM_KEYUP, VK_CONTROL, 0)


def _read_disk_text(tmp_path: Path) -> str | None:
    try:
        return tmp_path.read_bytes().decode("utf-8-sig")
    except Exception:
        return None


def _poll_disk_eq(tmp_path: Path, expected: str, timeout_s: float) -> bool:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        if _read_disk_text(tmp_path) == expected:
            return True
        time.sleep(0.1)
    return _read_disk_text(tmp_path) == expected


def _find_editor(prop: UIAProprioceptor, hwnd: int):
    deadline = time.perf_counter() + 8.0
    while time.perf_counter() < deadline:
        els, _ = prop.scan(hwnd=hwnd, max_nodes=1500)
        cands = [
            e for e in els
            if "Value" in tuple(e.patterns or ()) and e.control_type in ("Edit", "Document")
        ]
        if cands:
            cands.sort(key=lambda e: -e.bbox.area)
            return cands[0]
        # 兼容 Document 未标 patterns 但可读值的情形
        cands2 = [e for e in els if e.control_type in ("Edit", "Document")]
        cands2.sort(key=lambda e: -e.bbox.area)
        for el in cands2[:3]:
            if prop.read_value(el, hwnd_hint=hwnd) is not None:
                return el
        time.sleep(0.25)
    raise RuntimeError("cannot find UIA Value-capable editor element in test Notepad")


def _find_menu_item(prop: UIAProprioceptor, hwnd: int, names: tuple[str, ...]):
    els, _ = prop.scan(hwnd=hwnd, max_nodes=1500)
    hits = [e for e in els if e.control_type == "MenuItem" and e.name in names]
    if hits:
        return hits[0]
    # 弹出菜单可能挂在桌面/前台独立弹窗下
    els_all, _ = prop.scan(hwnd=None, max_nodes=2000)
    hits = [e for e in els_all if e.control_type == "MenuItem" and e.name in names]
    if not hits:
        return None
    # 优先属于本测试窗口 PID 的菜单项
    for e in hits:
        if e.hwnd:
            wp = wt.DWORD(0)
            _u32.GetWindowThreadProcessId(wt.HWND(int(e.hwnd)), ctypes.byref(wp))
            if int(wp.value) == _pid_of_hwnd(hwnd):
                return e
    return hits[0]


def _pid_of_hwnd(hwnd: int) -> int:
    wp = wt.DWORD(0)
    _u32.GetWindowThreadProcessId(wt.HWND(int(hwnd)), ctypes.byref(wp))
    return int(wp.value)


def _save_and_verify(prop: UIAProprioceptor, hwnd: int, tmp_path: Path, expected: str) -> dict:
    """先发 Ctrl+S 消息序列（任务书指定），若 Win11 XAML 未消费该加速键则走原生 UIA 文件→保存菜单兜底。"""
    t0 = time.perf_counter()
    _post_ctrl_s(hwnd)
    if _poll_disk_eq(tmp_path, expected, 0.9):
        return {
            "ok": True,
            "save_channel": "PostMessage_CtrlS",
            "save_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "disk_sha256": hashlib.sha256(tmp_path.read_bytes()).hexdigest(),
        }
    # 原生 UIA 菜单保存兜底（已在真机探针验证对 Win11 XAML 记事本 100% 落盘）
    fm = _find_menu_item(prop, hwnd, ("文件", "File"))
    menu_detail = ""
    if fm is not None:
        ok1, _, msg1 = prop.invoke_control(fm, use_value=False, hwnd_hint=hwnd, timeout_s=3.0)
        menu_detail = f"file_menu_ok={ok1}:{msg1}"
        time.sleep(0.45)
        sm = _find_menu_item(prop, hwnd, ("保存", "Save"))
        if sm is not None:
            ok2, _, msg2 = prop.invoke_control(sm, use_value=False, hwnd_hint=hwnd, timeout_s=3.0)
            menu_detail += f" | save_menu_ok={ok2}:{msg2}"
        else:
            menu_detail += " | save_menu_not_found"
    matched = _poll_disk_eq(tmp_path, expected, 5.0)
    return {
        "ok": bool(matched),
        "save_channel": "UIA_FileMenu_SaveInvoke",
        "save_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "disk_sha256": hashlib.sha256(tmp_path.read_bytes()).hexdigest() if tmp_path.exists() else "",
        "menu_detail": menu_detail,
    }


def _attempts_brief(res) -> list[dict]:
    out = []
    for a in getattr(res, "attempts", []) or []:
        item = {k: a[k] for k in ("channel", "dispatched", "verified", "elapsed_ms", "reason", "detail") if k in a}
        out.append(item)
    return out


def main() -> int:
    tmp_dir = Path(tempfile.gettempdir()) / "neurocu_verify"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = tmp_dir / TARGET_NAME

    preexisting_token_wins = [w for w in _enum_windows() if TITLE_TOKEN in w[1]]
    if preexisting_token_wins:
        print(json.dumps({"fatal": f"pre-existing window contains {TITLE_TOKEN}: {preexisting_token_wins}"}, ensure_ascii=False))
        return 2

    base_np_pids = _all_notepad_pids()
    tmp_path.write_bytes(b"\xef\xbb\xbf" + INIT_TEXT.encode("utf-8"))

    prop = UIAProprioceptor()
    drv = AdaptiveInputDriver(
        allow_real_input=True,
        allowed_title_prefixes=("adaptive_test_target.txt",),
        proprioceptor=prop,
        char_delay_s=0.004,
    )

    proc = subprocess.Popen(["notepad.exe", str(tmp_path.resolve())])
    hwnd = 0
    win_pid = 0
    results = []
    cleanup_info = {}
    t_launch = time.perf_counter()

    try:
        deadline = time.perf_counter() + 18.0
        while time.perf_counter() < deadline:
            wins = _test_windows()
            if wins:
                hwnd, title, _, win_pid = wins[0]
                break
            time.sleep(0.15)
        if not hwnd:
            raise RuntimeError("test Notepad window did not appear within 18s")

        editor = _find_editor(prop, hwnd)
        edit_hwnd = int(getattr(editor, "hwnd", 0) or hwnd)
        editor_desc = {"control_type": editor.control_type, "name": editor.name, "hwnd": edit_hwnd, "patterns": list(editor.patterns)}

        # ① 末尾追加 append
        r1 = drv.set_text(hwnd, APPEND_TEXT, mode="append", target_el=editor, edit_hwnd=edit_hwnd)
        s1 = _save_and_verify(prop, hwnd, tmp_path, EXPECTED_1)
        uia_v1 = prop.read_value(editor, hwnd_hint=edit_hwnd)
        ok1 = bool(r1.verified and s1["ok"] and _read_disk_text(tmp_path) == EXPECTED_1)
        results.append({
            "name": "append_to_existing_text",
            "pass": ok1,
            "channel": next((a["channel"] for a in reversed(r1.attempts) if a["channel"] != "text_guard" and a.get("verified")), None),
            "driver_verdict": r1.verdict,
            "driver_ms": r1.elapsed_ms,
            "attempts": _attempts_brief(r1),
            "save": s1,
            "expected_text": EXPECTED_1,
            "uia_readback": uia_v1,
            "disk_text": _read_disk_text(tmp_path),
        })

        # ② 未传 confirm_overwrite 的 replace 非空必须被 text_guard 拦截且内容未变
        r2 = drv.set_text(hwnd, "未确认覆盖内容", mode="replace", target_el=editor, edit_hwnd=edit_hwnd)
        s2 = _save_and_verify(prop, hwnd, tmp_path, EXPECTED_1)
        uia_v2 = prop.read_value(editor, hwnd_hint=edit_hwnd)
        ok2 = bool(
            not r2.ok and not r2.verified and r2.verdict == "blocked_by_guard"
            and "overwrite_requires_confirmation" in r2.detail
            and s2["ok"] and _read_disk_text(tmp_path) == EXPECTED_1 and uia_v2 == EXPECTED_1
        )
        results.append({
            "name": "replace_nonempty_without_confirm_blocked",
            "pass": ok2,
            "channel": "text_guard_blocked",
            "driver_verdict": r2.verdict,
            "driver_ms": r2.elapsed_ms,
            "guard_reason": r2.meta.get("guard_reason"),
            "attempts": _attempts_brief(r2),
            "save": s2,
            "expected_text": EXPECTED_1,
            "uia_readback": uia_v2,
            "disk_text": _read_disk_text(tmp_path),
        })

        # ③ confirm_overwrite=True 确认覆盖全文
        r3 = drv.set_text(hwnd, EXPECTED_3, mode="replace", confirm_overwrite=True, target_el=editor, edit_hwnd=edit_hwnd)
        s3 = _save_and_verify(prop, hwnd, tmp_path, EXPECTED_3)
        uia_v3 = prop.read_value(editor, hwnd_hint=edit_hwnd)
        ok3 = bool(r3.verified and s3["ok"] and _read_disk_text(tmp_path) == EXPECTED_3)
        results.append({
            "name": "replace_confirmed_overwrite",
            "pass": ok3,
            "channel": next((a["channel"] for a in reversed(r3.attempts) if a["channel"] != "text_guard" and a.get("verified")), None),
            "driver_verdict": r3.verdict,
            "driver_ms": r3.elapsed_ms,
            "attempts": _attempts_brief(r3),
            "save": s3,
            "expected_text": EXPECTED_3,
            "uia_readback": uia_v3,
            "disk_text": _read_disk_text(tmp_path),
        })

        summary_inner = {
            "editor": editor_desc,
            "launch_to_window_ms": round((time.perf_counter() - t_launch) * 1000.0, 1),
            "popen_launcher_pid": int(proc.pid),
            "window_owner_pid": int(win_pid),
        }
    except Exception as exc:
        results.append({"name": "fatal_exception", "pass": False, "error": f"{type(exc).__name__}: {exc}"})
        summary_inner = {"error": f"{type(exc).__name__}: {exc}"}
    finally:
        # 安全清理：仅对本测试标题窗口发 WM_CLOSE，绝不碰机主其它窗口，绝不 taskkill /T
        wins = _test_windows()
        for h, t, c, p in wins:
            if TITLE_TOKEN in t:
                _u32.PostMessageW(wt.HWND(h), WM_CLOSE, 0, 0)
        close_deadline = time.perf_counter() + 4.0
        while time.perf_counter() < close_deadline and _test_windows():
            time.sleep(0.15)

        target_pid = int(win_pid or proc.pid or 0)
        killed_pids: list[int] = []
        win_pid_preexisting = target_pid in base_np_pids if target_pid else True
        # 若目标 PID 是本次新拉起且已无任何可见窗口的后台残留进程，仅按精确 PID 清理（绝不带 /T）
        if target_pid and _pid_exists(target_pid) and not win_pid_preexisting:
            other_vis = [t for (_, t) in _visible_windows_of_pid(target_pid) if TITLE_TOKEN not in t]
            if not other_vis and not _test_windows():
                kr = subprocess.run(
                    ["taskkill", "/PID", str(target_pid), "/F"],
                    capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10,
                )
                if kr.returncode == 0:
                    killed_pids.append(target_pid)
        time.sleep(0.3)
        # 若启动器 PID 也是全新专属且已无可见窗口且无其它子窗口标题，同样只按 PID 精确清理（无 /T）
        lp = int(proc.pid or 0)
        if lp and lp != target_pid and lp not in base_np_pids and _pid_exists(lp):
            if not _visible_windows_of_pid(lp):
                kr = subprocess.run(
                    ["taskkill", "/PID", str(lp), "/F"],
                    capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10,
                )
                if kr.returncode == 0:
                    killed_pids.append(lp)

        remaining_token_wins = [t for (_, t, _, _) in _test_windows()]
        cleanup_info = {
            "win_pid_preexisting_in_base": bool(win_pid_preexisting),
            "explicitly_taskkilled_pids_no_tree_flag": killed_pids,
            "base_np_pids": sorted(base_np_pids),
            "base_np_pids_still_alive_after": sorted([p for p in base_np_pids if _pid_exists(p)]),
            "remaining_test_title_windows": remaining_token_wins,
            "no_test_window_left": len(remaining_token_wins) == 0,
        }

    out = {
        "all_pass": bool(all(r.get("pass") for r in results)) and len(results) == 3 and cleanup_info.get("no_test_window_left"),
        "tmp_file": str(tmp_path),
        "title_whitelist_prefix": "adaptive_test_target.txt",
        "tests": results,
        **summary_inner,
        "cleanup": cleanup_info,
    }
    out_path = tmp_dir / "adaptive_notepad_verify.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False))
    return 0 if out["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
