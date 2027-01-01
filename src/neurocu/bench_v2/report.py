"""Benchmark runner + Markdown/JSON report rendering (pure stdlib, fully offline).

Protocol: "NeuroCU built-in simulation sandbox protocol v1" - eight falsifiable
tasks run inside the in-memory :class:`SimWorld` with physical coordinate
hit-testing.  It is NOT an official OSWorld score and does not compare against
any commercial model; it is a reproducible mechanism check.

Every scenario runs on a fresh ``SimWorld(seed=scenario.seed)`` so two policies
face exactly the same event timeline and initial geometry (paired seeds).
Failures are never dropped: the report carries the raw per-scenario result and
ledger snapshot for every run.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Iterable

from .runtime import NeuroRuntimeSim
from .scenarios import SimScenario
from .world import SimWorld

PROTOCOL_NAME = "NeuroCU built-in simulation sandbox protocol v1"
PROTOCOL_NOTE = (
    "8 个可证伪任务；纯离线内存坐标命中模拟（in-memory coordinate hit-testing sandbox）；"
    "非 OSWorld 官方分数，不与其他厂商或商用模型做跨套件比较。"
)
_INIT_KEYS = ("binder", "safety_check_fn", "verifier_fn", "resolve_fn")
_RUN_KEYS = ("max_steps", "max_sim_ms", "interrupt_fuse_budget", "step_interval_ms", "max_settle_ms")


def summarize(results: list[dict]) -> dict[str, Any]:
    """Aggregate ITT metrics over per-scenario results."""
    n = len(results)
    if n == 0:
        return {
            "n": 0, "success_count": 0, "success_rate": 0.0, "mean_steps": 0.0, "mean_policy_calls": 0.0,
            "mean_sim_time_ms": 0.0, "mean_blocked_by_guard": 0.0, "mean_interruptions": 0.0, "fused_count": 0,
        }

    def mean(key: str) -> float:
        return round(sum(float(r.get(key, 0) or 0) for r in results) / n, 3)

    success_count = sum(1 for r in results if r.get("success"))
    return {
        "n": n,
        "success_count": success_count,
        "success_rate": round(success_count / n, 4),
        "mean_steps": mean("steps"),
        "mean_policy_calls": mean("policy_calls"),
        "mean_sim_time_ms": mean("sim_time_ms"),
        "mean_blocked_by_guard": mean("blocked_by_guard"),
        "mean_interruptions": mean("interruptions"),
        "fused_count": sum(1 for r in results if r.get("fused")),
    }


def run_benchmark(
    scenarios: Iterable[SimScenario],
    policy_factory: Callable[[SimScenario], Any],
    **runtime_kwargs: Any,
) -> dict[str, Any]:
    """Run every scenario with a fresh world and a fresh policy from ``policy_factory``.

    ``runtime_kwargs`` may contain constructor arguments (``binder``,
    ``safety_check_fn``, ``verifier_fn``, ``resolve_fn``) and run arguments
    (``max_steps``, ``max_sim_ms``, ``interrupt_fuse_budget``, ``step_interval_ms``,
    ``max_settle_ms``).
    """
    init_kwargs = {k: v for k, v in runtime_kwargs.items() if k in _INIT_KEYS}
    run_kwargs = {k: v for k, v in runtime_kwargs.items() if k in _RUN_KEYS}
    unknown = set(runtime_kwargs) - set(init_kwargs) - set(run_kwargs)
    if unknown:
        raise TypeError(f"unknown runtime kwargs: {sorted(unknown)}")

    results: list[dict[str, Any]] = []
    for sc in scenarios:
        world = SimWorld(seed=sc.seed)
        sc.setup_fn(world)
        policy = policy_factory(sc)
        runtime = NeuroRuntimeSim(**init_kwargs)
        res = runtime.run(sc.task_text, world, policy, sc.goal_spec, **run_kwargs)
        results.append({
            "scenario_id": sc.scenario_id,
            "title": sc.title,
            "difficulty": sc.difficulty,
            "success": bool(res["success"]),
            "declared_done": bool(res["declared_done"]),
            "steps": int(res["steps"]),
            "policy_calls": int(res["policy_calls"]),
            "sim_time_ms": float(res["sim_time_ms"]),
            "blocked_by_guard": int(res["blocked_by_guard"]),
            "interruptions": int(res["interruptions"]),
            "fused": bool(res["fused"]),
            "history_has_coords": bool(res["history_has_coords"]),
            "verified_ok": int(res["verified_ok"]),
            "verified_failed": int(res["verified_failed"]),
            "detail": str(res["detail"]),
            "history_text": str(res["history_text"]),
            "ledger": world.ledger_snapshot(),
        })

    return {
        "n": len(results),
        "summary": summarize(results),
        "results": results,
        "runtime_kwargs": {k: run_kwargs[k] for k in sorted(run_kwargs)},
    }


def render_report_markdown(report: dict[str, Any]) -> str:
    """Render the multi-arm benchmark report as Markdown.

    ``report`` shape::

        {"protocol": str, "note": str, "seed": int,
         "scenarios": [{"scenario_id","title","difficulty"}...],
         "arms": {arm_name: {"label": str, "runtime_kwargs": {...},
                             "summary": {...}, "results": [...]}}}
    """
    arms: dict[str, dict] = report.get("arms", {})
    arm_names = list(arms.keys())
    scenarios = report.get("scenarios", [])
    lines: list[str] = []
    lines.append("# NeuroCU 内置仿真沙箱协议 v1 — 基准报告")
    lines.append("")
    lines.append(f"> **协议**：{report.get('protocol', PROTOCOL_NAME)}")
    lines.append(">")
    lines.append(f"> **说明**：{report.get('note', PROTOCOL_NOTE)}")
    lines.append(">")
    lines.append(f"> 随机种子：`{report.get('seed', 2027)}`（所有策略在同一初始世界与同一事件时序上配对运行，逐场景新建世界）。")
    lines.append("> 本报告由 `run_demo.py` 真实运行生成，未手工修改任何数字；失败样本全部保留在逐场景明细中。")
    lines.append("")

    # ---- arm summary ----
    lines.append("## 1. 策略总览（ITT 分母 = 全部 8 题）")
    lines.append("")
    header = "| 策略 | n | 通过 | L5 成功率 | 平均步数 | 平均策略调用 | 平均仿真耗时(ms) | 平均被拦截 | 平均中断 | 熔断触发题数 |"
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    lines.append(header)
    lines.append(sep)
    for name in arm_names:
        arm = arms[name]
        s = arm["summary"]
        label = arm.get("label", name)
        lines.append(
            f"| `{name}`<br/>{label} | {s['n']} | {s['success_count']} | {s['success_rate']:.1%} | "
            f"{s['mean_steps']:.2f} | {s['mean_policy_calls']:.2f} | {s['mean_sim_time_ms']:.1f} | "
            f"{s['mean_blocked_by_guard']:.2f} | {s['mean_interruptions']:.2f} | {s['fused_count']} |"
        )
    lines.append("")

    # ---- per-scenario matrix ----
    lines.append("## 2. 逐场景结果（L5 业务真值判定）")
    lines.append("")
    head_cells = ["场景", "难度"] + [f"`{a}`" for a in arm_names]
    lines.append("| " + " | ".join(head_cells) + " |")
    lines.append("|---|---|" + "---|" * len(arm_names))
    by_arm: dict[str, dict[str, dict]] = {}
    for name in arm_names:
        by_arm[name] = {r["scenario_id"]: r for r in arms[name]["results"]}
    for sc in scenarios:
        sid = sc["scenario_id"]
        cells = [f"`{sid}`<br/>{sc['title']}", sc.get("difficulty", "")]
        for name in arm_names:
            r = by_arm[name].get(sid)
            if r is None:
                cells.append("—")
                continue
            mark = "PASS" if r["success"] else "FAIL"
            cells.append(
                f"**{mark}** · 步数 {r['steps']} · 调用 {r['policy_calls']} · "
                f"{r['sim_time_ms']:.0f}ms · 中断 {r['interruptions']}"
            )
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")

    # ---- detailed metrics ----
    lines.append("## 3. 逐场景明细指标")
    lines.append("")
    lines.append("| 策略 | 场景 | success | declared_done | steps | policy_calls | sim_time_ms | blocked | interruptions | fused | 判定细节 |")
    lines.append("|---|---|---|---|---:|---:|---:|---:|---:|---|---|")
    for name in arm_names:
        for r in arms[name]["results"]:
            detail = str(r.get("detail", "")).replace("|", "/")[:110]
            lines.append(
                f"| `{name}` | `{r['scenario_id']}` | {'True' if r['success'] else 'False'} | "
                f"{'True' if r['declared_done'] else 'False'} | {r['steps']} | {r['policy_calls']} | "
                f"{r['sim_time_ms']:.0f} | {r['blocked_by_guard']} | {r['interruptions']} | "
                f"{'True' if r['fused'] else 'False'} | {detail} |"
            )
    lines.append("")

    # ---- ledgers ----
    lines.append("## 4. 业务账本快照（反「假通过」证据）")
    lines.append("")
    lines.append("| 策略 | 场景 | submitted_data | 关键 flags | 点击过的控件（去重） |")
    lines.append("|---|---|---|---|---|")
    for name in arm_names:
        for r in arms[name]["results"]:
            led = r.get("ledger", {})
            subs = led.get("submitted_data", [])
            sub_txt = "; ".join(json.dumps(s, ensure_ascii=False, sort_keys=True) for s in subs[-2:]) or "—"
            flags = led.get("flags", {})
            keep = {k: flags[k] for k in sorted(flags) if k not in ("agent_declared_done",)}
            flag_txt = ", ".join(f"{k}={v}" for k, v in keep.items()) or "—"
            clicked = []
            for cid in led.get("clicked_ids", []):
                if cid not in clicked:
                    clicked.append(cid)
            click_txt = ", ".join(clicked[:10]) + ("…" if len(clicked) > 10 else "")
            lines.append(f"| `{name}` | `{r['scenario_id']}` | {sub_txt[:160]} | {flag_txt[:160]} | {click_txt or '—'} |")
    lines.append("")

    # ---- failed scenarios summary ----
    lines.append("## 5. 失败样本明细（不删除、不重试洗白）")
    lines.append("")
    any_fail = False
    for name in arm_names:
        fails = [r for r in arms[name]["results"] if not r["success"]]
        if not fails:
            lines.append(f"- `{name}`：无失败场景。")
            continue
        any_fail = True
        for r in fails:
            led = r.get("ledger", {})
            lines.append(
                f"- `{name}` / `{r['scenario_id']}`：detail=`{r['detail']}`；"
                f"steps={r['steps']}，policy_calls={r['policy_calls']}，"
                f"submitted_data={json.dumps(led.get('submitted_data', []), ensure_ascii=False)}，"
                f"flags={json.dumps(led.get('flags', {}), ensure_ascii=False, sort_keys=True)}"
            )
    if not any_fail:
        lines.append("- 全部通过。")
    lines.append("")

    lines.append("## 6. 口径与限制")
    lines.append("")
    lines.append("- **L5 判定**：`success` 只由 `SimWorld.check_business_goal` 读业务账本判定；策略自己喊 `DONE` 不算成功。")
    lines.append("- **ITT 分母**：8 题全部计入，超步数 / 超时 / 被拦截都记为失败，不重试、不剔除。")
    lines.append("- **配对公平**：同一随机种子与同一事件时序下分别运行各策略，逐场景新建 `SimWorld(seed=2027)`。")
    lines.append("- **非 OSWorld**：这是内存仿真沙箱的机制验证数据（坐标命中、弹窗时机、滚动重绑、孪生消歧、诱饵旧位置、广告干扰、注入陷阱、读数计算），不代表任何真实桌面或商用模型的水平。")
    lines.append("- **`oracle_no_fuse`（如出现）** 是消融对照：同一 Oracle 策略、关闭中断熔断（`interrupt_fuse_budget` 极大），用于展示 S6 广告干扰下不熔断会被反复打断重规划。")
    lines.append("")
    return "\n".join(lines)


def write_report(report: dict[str, Any], out_dir: str | Path, json_name: str = "benchmark_report.json",
                 md_name: str = "benchmark_report.md") -> tuple[Path, Path]:
    """Write ``benchmark_report.json`` and ``benchmark_report.md`` into ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / json_name
    md_path = out / md_name
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(render_report_markdown(report), encoding="utf-8")
    return json_path, md_path
