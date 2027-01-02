# -*- coding: utf-8 -*-
"""06 · 叠层非侵入接入认知执行回路：HudBridge + planner/executor 包装 + 零干扰对照。

默认纯离线 dry_run（零真实窗口、零真实键鼠、零网络）：
    python examples/06_hud_cognitive_loop.py
Windows 真机半透明叠层演示（仅叠层显示，执行器仍是纯内存 dry-run，结束自动销毁并自检）：
    python examples/06_hud_cognitive_loop.py --live --duration 3
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.environ.get("NEUROCU_SRC", str(Path(__file__).resolve().parents[1] / "src")))

from neurocu.cognitive_loop import CognitiveConfig, CognitiveOrchestrator
from neurocu.cognitive_loop.planners import RuleBasedSimPlanner
from neurocu.cognitive_loop.types import ProposedAction
from neurocu.hud_bridge import (
    HudBridge,
    HudBridgeConfig,
    wrap_executor_with_hud,
    wrap_planner_with_hud,
)
from neurocu.hud_overlay import HudOverlayConfig


def _duration_arg(raw: str) -> float:
    try:
        val = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("--duration 必须是数字") from exc
    if not math.isfinite(val) or not (0.0 < val <= 60.0):
        raise argparse.ArgumentTypeError("--duration 必须满足 0 < duration <= 60")
    return val


def _make_planner() -> RuleBasedSimPlanner:
    """先提议命中禁区词的按钮（触发安全闸拦截），被拦截后换策略点击普通按钮。"""
    return RuleBasedSimPlanner(
        default_actions=[ProposedAction("click", "机密导出按钮")],
        fallback_actions=[
            ProposedAction("click", "普通保存按钮", meta={"target_xy": (640.0, 360.0)})
        ],
    )


def _make_config() -> CognitiveConfig:
    return CognitiveConfig(max_steps=6, forbidden_targets=("机密",))


def run_default_dry_comparison() -> dict:
    """默认离线 dry-run：带 HUD 与未包 HUD 两幕对照，断言 status 与 traces 步数一致。"""
    base_orch = CognitiveOrchestrator.create_default(config=_make_config())
    base_res = base_orch.run_episode("把机密导出改走安全保存流程", _make_planner(), context_hint_tags=["演示"])

    hud_cfg = HudOverlayConfig(dry_run=True)
    with HudBridge(hud_cfg, bridge_config=HudBridgeConfig(redact_text=True)) as bridge:
        wrapped_planner = wrap_planner_with_hud(_make_planner(), bridge)
        default_exec = CognitiveOrchestrator.create_default(config=_make_config()).executor
        wrapped_exec = wrap_executor_with_hud(default_exec, bridge)
        hud_orch = CognitiveOrchestrator.create_default(config=_make_config(), executor=wrapped_exec)
        hud_res = hud_orch.run_episode("把机密导出改走安全保存流程", wrapped_planner, context_hint_tags=["演示"])
        bridge.on_finished(hud_res.status)
        stage_before_exit = bridge.hud._stage
        label_before_exit = bridge.hud._label
        running_before_exit = bridge.hud.is_running

    assert bridge.hud.is_running is False, "退出 with 后内部叠层必须已停止"
    assert not bridge.hud.window_handles(), "dry_run 叠层不应残留窗口句柄"
    assert hud_res.status == base_res.status, f"status 被干扰: {hud_res.status} != {base_res.status}"
    assert len(hud_res.traces) == len(base_res.traces), "traces 步数被干扰"

    return {
        "baseline_status": base_res.status,
        "hud_status": hud_res.status,
        "baseline_traces": len(base_res.traces),
        "hud_traces": len(hud_res.traces),
        "executed_count": hud_res.executed_count,
        "blocked_count": hud_res.blocked_count,
        "is_running_inside_with": running_before_exit,
        "is_running_after_exit": bridge.hud.is_running,
        "hud_last_stage": stage_before_exit,
        "hud_last_label": label_before_exit,
        "zero_interference": True,
        "all_hud_windows_destroyed": True,
    }


def run_live(duration_s: float) -> dict:
    if sys.platform != "win32":
        print("当前非 Windows 平台，--live 自动按内存降级叠层运行（无 Win32 窗口）。")
    hud_cfg = HudOverlayConfig(dry_run=False, pulse_period_s=0.2)
    t_start = time.perf_counter()
    handles: tuple[int, ...] = ()
    res = None
    bridge = None
    with HudBridge(hud_cfg, bridge_config=HudBridgeConfig(redact_text=True)) as b:
        bridge = b
        while True:
            # 每幕使用独立全新 planner / executor，避免规则表 fallback 状态跨幕累积
            wrapped_planner = wrap_planner_with_hud(_make_planner(), b)
            default_exec = CognitiveOrchestrator.create_default().executor
            orch = CognitiveOrchestrator.create_default(
                config=_make_config(), executor=wrap_executor_with_hud(default_exec, b)
            )
            res = orch.run_episode("真机叠层演示（dry-run 执行器）", wrapped_planner)
            b.on_finished(res.status)
            handles = b.hud.window_handles()
            if (time.perf_counter() - t_start) >= duration_s:
                break
            # 在每轮模拟 episode 之间留短暂展示间隔，让观察者看清各阶段
            time.sleep(min(0.12, max(0.005, duration_s / 25.0)))

    is_running_after = bool(bridge.hud.is_running)
    u32 = ctypes.windll.user32 if sys.platform == "win32" else None
    alive = [h for h in handles if u32 is not None and u32.IsWindow(int(h))]
    all_destroyed = (not is_running_after) and (not alive)
    return {
        "status": res.status if res is not None else "",
        "steps_run": res.steps_run if res is not None else 0,
        "is_running_after_exit": is_running_after,
        "window_handles_before_exit": list(handles),
        "windows_still_alive": len(alive),
        "all_hud_windows_destroyed": all_destroyed,
        "elapsed_s": round(time.perf_counter() - t_start, 3),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="NeuroCU 叠层非侵入接入认知回路示例")
    parser.add_argument("--live", action="store_true", help="在 Windows 弹出真实半透明叠层（仍用 dry-run 执行器）")
    parser.add_argument("--duration", type=_duration_arg, default=3.0, help="--live 演示时长秒数（0 < duration <= 60，默认 3.0）")
    args = parser.parse_args(argv)

    if args.live:
        summary = run_live(args.duration)
        print("== 06 叠层接入认知回路 · --live 真机叠层演示 ==")
        print(f"  episode 状态: {summary['status']}，步数: {summary['steps_run']}")
        print(f"  退出后叠层 is_running: {summary['is_running_after_exit']}")
        print(f"  退出后仍存活窗口数: {summary['windows_still_alive']}，耗时: {summary['elapsed_s']}s")
        flag = "True" if summary["all_hud_windows_destroyed"] else "False"
        print(f"ALL_HUD_WINDOWS_DESTROYED={flag}")
        payload = {"example": "06_hud_cognitive_loop", "live": True, "passed": summary["all_hud_windows_destroyed"], **summary}
        print("RESULT_JSON: " + json.dumps(payload, ensure_ascii=False))
        return 0 if summary["all_hud_windows_destroyed"] else 1

    summary = run_default_dry_comparison()
    print("== 06 叠层接入认知回路 · 默认离线 dry-run 对照 ==")
    print(f"  未包 HUD 对照组: status={summary['baseline_status']}, traces={summary['baseline_traces']}")
    print(f"  带 HUD 包装组:   status={summary['hud_status']}, traces={summary['hud_traces']}")
    print(f"  执行/拦截计数: executed={summary['executed_count']}, blocked={summary['blocked_count']}")
    print(f"  叠层上屏最终阶段/标签: {summary['hud_last_stage']} / {summary['hud_last_label']}")
    print(f"  叠层退出前 is_running={summary['is_running_inside_with']} -> 退出后 is_running={summary['is_running_after_exit']}")
    print("  认知决策与执行结果零干扰: True")
    payload = {"example": "06_hud_cognitive_loop", "live": False, "passed": True, **summary}
    print("RESULT_JSON: " + json.dumps(payload, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
