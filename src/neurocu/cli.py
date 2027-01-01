# -*- coding: utf-8 -*-
"""NeuroCU 命令行：doctor（只读环境自检）/ scan（只读 UIA 表）/ dry-demo（零真实点击闭环）。"""
from __future__ import annotations

import argparse
import ctypes
import importlib
import json
import platform
import sys
from pathlib import Path
from typing import Any

from neurocu.contracts import ActionType, BBox, MotorAction, ScreenPacket, TargetRef, UIElement
from neurocu.drivers import DryRunDriver
from neurocu.runtime import NeuroCU


def _has_module(name: str) -> bool:
    try:
        importlib.import_module(name)
        return True
    except Exception:
        return False


def _dpi_info() -> dict[str, Any]:
    info: dict[str, Any] = {"dpi_awareness_level": None, "dpi_scale": None, "system_dpi": None}
    if sys.platform != "win32":
        return info
    try:
        u32 = ctypes.windll.user32
        u32.GetThreadDpiAwarenessContext.argtypes = []
        u32.GetThreadDpiAwarenessContext.restype = ctypes.c_void_p
        u32.GetAwarenessFromDpiAwarenessContext.argtypes = [ctypes.c_void_p]
        u32.GetAwarenessFromDpiAwarenessContext.restype = ctypes.c_int
        u32.GetDpiForSystem.argtypes = []
        u32.GetDpiForSystem.restype = ctypes.c_uint
        ctx = u32.GetThreadDpiAwarenessContext()
        info["dpi_awareness_level"] = int(u32.GetAwarenessFromDpiAwarenessContext(ctypes.c_void_p(ctx)))
        sys_dpi = int(u32.GetDpiForSystem())
        info["system_dpi"] = sys_dpi
        info["dpi_scale"] = round(sys_dpi / 96.0, 4)
    except Exception as exc:  # noqa: BLE001
        info["error"] = str(exc)
    return info


def run_doctor() -> dict[str, Any]:
    import neurocu

    rt = NeuroCU()
    is_dry = isinstance(rt.driver, DryRunDriver)
    uia_ok = False
    element_count = 0
    uia_note = ""
    try:
        pkt = rt.observe(hwnd=None, want_screenshot=False)
        uia_ok = True
        element_count = len(pkt.ui_elements or [])
    except Exception as exc:  # noqa: BLE001
        uia_note = f"{type(exc).__name__}: {exc}"

    return {
        "python_version": platform.python_version(),
        "executable": sys.executable,
        "packages": {
            "numpy": _has_module("numpy"),
            "PIL": _has_module("PIL"),
            "cv2": _has_module("cv2"),
            "pywin32_win32gui": _has_module("win32gui"),
        },
        "dpi": _dpi_info(),
        "uia_readonly_ok": uia_ok,
        "foreground_element_count": element_count,
        "uia_note": uia_note,
        "default_driver": type(rt.driver).__name__,
        "default_driver_is_dry_run": is_dry,
        "main_tree_package_dir": str(Path(neurocu.__file__).resolve().parent),
        "real_input_sent": False,
    }


def run_scan(max_rows: int = 25) -> dict[str, Any]:
    rt = NeuroCU()
    elements, active_hwnd = rt.uia.scan(hwnd=None)
    n = max(0, int(max_rows))
    rows = []
    for el in elements[:n]:
        nm = (el.name or "").replace("\n", " ").replace("|", "/")[:40]
        rows.append(
            f"{el.index:>3} | {el.control_type:<12} | {nm:<40} | {int(bool(el.is_enabled))} | {el.bbox.to_list()}"
        )
    return {
        "foreground_hwnd": int(active_hwnd or 0),
        "total_elements": len(elements),
        "shown_rows": len(rows),
        "header": "index | control_type | name | enabled | bbox",
        "rows": rows,
        "real_input_sent": False,
    }


def make_local_demo_planner(max_local_clicks: int = 1):
    """基于 DualBrainRouter 本地规则通道的确定性演示规划器（只产 TargetRef.by_index 引用）。"""
    from neurocu.cognition import DualBrainRouter

    router = DualBrainRouter()
    state = {"emitted": 0}

    def local_demo_planner(task: str, packet: ScreenPacket, history_text: str) -> list[MotorAction]:
        done = MotorAction(action_type=ActionType.DONE)
        if state["emitted"] >= max_local_clicks:
            return [done]
        dec = router.route(task, packet)
        acts = [a for a in dec.local_actions if isinstance(a, MotorAction)]
        chosen = None
        if acts:
            chosen = acts[0]
        else:
            # 本地规则未直接命中时，挑当前只读元素表里第一个可点击的启用按钮做确定性演示引用
            for el in packet.ui_elements or []:
                if el.is_enabled and not el.is_offscreen and el.control_type in (
                    "Button", "MenuItem", "TabItem", "Hyperlink", "SplitButton", "CheckBox",
                ):
                    chosen = MotorAction(action_type=ActionType.CLICK, target=TargetRef.by_index(el.index))
                    break
        if chosen is None:
            return [done]
        state["emitted"] += 1
        return [chosen, done]

    return local_demo_planner


def build_demo_save_fixture_elements() -> list[UIElement]:
    """构造内置「保存」离线演示控件快照（真实 UIElement 结构，零前台扫描）。"""
    parent = ("演示记事本", "另存为")
    return [
        UIElement(
            index=1, name="保存(S)", control_type="Button", bbox=BBox(360, 420, 96, 32),
            automation_id="SaveButton", class_name="Button", hwnd=10001,
            runtime_id=(10001, 1), parent_chain=parent, patterns=("Invoke",),
        ),
        UIElement(
            index=2, name="取消", control_type="Button", bbox=BBox(468, 420, 96, 32),
            automation_id="CancelButton", class_name="Button", hwnd=10001,
            runtime_id=(10001, 2), parent_chain=parent, patterns=("Invoke",),
        ),
        UIElement(
            index=3, name="文件名(N):", control_type="Edit", bbox=BBox(120, 424, 220, 26),
            automation_id="FileNameEdit", class_name="Edit", hwnd=10001,
            runtime_id=(10001, 3), parent_chain=parent, patterns=("Value",),
        ),
        UIElement(
            index=4, name="另存为", control_type="Text", bbox=BBox(20, 14, 80, 22),
            automation_id="DialogTitleText", class_name="Text", hwnd=10001,
            runtime_id=(10001, 4), parent_chain=("演示记事本",), z_order=-1,
        ),
    ]


class _DemoSaveFixtureUIA:
    """固定快照 UIA 源：接口与 UIAProprioceptor.scan/foreground_info 对齐，绝不触真实桌面。"""

    HWND = 10001

    def __init__(self, elements: list[UIElement] | None = None) -> None:
        self._elements = list(elements) if elements is not None else build_demo_save_fixture_elements()

    def scan(self, hwnd=None, max_nodes=1000, max_depth=12, timeout_s=4.0):
        return list(self._elements), self.HWND

    def foreground_info(self) -> dict[str, Any]:
        return {
            "hwnd": self.HWND, "title": "演示记事本 - 另存为", "pid": 100,
            "rect": [80, 60, 960, 600], "cursor": (0, 0), "focused_name": "", "dpi_scale": 1.0,
        }


def run_dry_demo(task: str, fixture: str | None = None) -> dict[str, Any]:
    # 强制 DryRunDriver：无论外部默认配置如何，演示全程零真实键鼠注入
    dry_driver = DryRunDriver()
    if fixture is None:
        rt = NeuroCU(driver=dry_driver, max_steps=4)
    elif fixture == "demo-save":
        rt = NeuroCU(driver=dry_driver, uia=_DemoSaveFixtureUIA(), max_steps=4)
    else:
        raise ValueError(f"未知演示快照 fixture: {fixture!r}（支持：demo-save）")
    planner = make_local_demo_planner(max_local_clicks=1)
    result = rt.run_task(task, planner)
    all_dry = all(r.get("verdict") == "dry_run" for r in result["verdicts"] if r.get("verdict") not in ("blocked_by_guard", "blocked", "observe_only"))
    out = {
        "task": task,
        "driver_class": type(rt.driver).__name__,
        "is_dry_run_driver": isinstance(rt.driver, DryRunDriver),
        "real_input_sent": False,
        "dry_run_driver_history_len": len(dry_driver.history),
        "all_driver_results_dry_run": all_dry,
        "completed": result["completed"],
        "steps_executed": result["steps_executed"],
        "reason": result["reason"],
        "verdicts": result["verdicts"],
        "time_summary_steps": result["time_summary"]["steps"],
        "history_text": result["history_text"],
    }
    if fixture is not None:
        out["fixture"] = fixture
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m neurocu", description="NeuroCU（神枢）主运行时命令行")
    sub = p.add_subparsers(dest="command")

    sub.add_parser("doctor", help="只读环境自检，输出 JSON")

    ps = sub.add_parser("scan", help="只读打印前台窗口 UIA 控件表")
    ps.add_argument("--max", type=int, default=25, help="最多打印行数（默认 25）")

    pd = sub.add_parser("dry-demo", help="强制 DryRunDriver 跑完整规划-重绑-安全闸-执行演示")
    pd.add_argument("--task", type=str, default="测试", help="任务描述（用于本地规则匹配）")
    pd.add_argument("--fixture", type=str, default=None, choices=["demo-save"],
                    help="内置离线演示快照（demo-save），不传则保持默认前台扫描")

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "doctor":
        print(json.dumps(run_doctor(), ensure_ascii=False, indent=2))
        return 0
    if args.command == "scan":
        res = run_scan(max_rows=int(args.max))
        print(f"foreground_hwnd={res['foreground_hwnd']} total={res['total_elements']} shown={res['shown_rows']} (read-only)")
        print(res["header"])
        for r in res["rows"]:
            print(r)
        return 0
    if args.command == "dry-demo":
        res = run_dry_demo(task=str(args.task), fixture=args.fixture)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
