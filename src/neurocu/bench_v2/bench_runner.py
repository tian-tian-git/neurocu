"""WB-AI-BENCH2 runner: paired 3-arm benchmark over the 24-scenario protocol v2.

Same-seed paired design (strict ITT): every arm faces the identical world
(``SimWorld(seed=round_seed)``) with the identical scheduled-event timeline and
the identical intent plan (``parse_plan_v2(sc.task_text)``).  Only the binding
strategy differs:

* ``oracle_semantic``  - re-resolves every target on the CURRENT packet
* ``cached_index_ref`` - caches each target's index from the first packet
* ``stale_pixel_blind``- fires dead pixel coordinates from the first packet

Outputs (all numbers are computed from the raw episode records; nothing is
hand-edited):

* ``bench_v2_results.jsonl``  - one JSON object per episode
* ``bench_v2_report.json``    - machine-readable aggregate
* ``bench_v2_report.md``      - human-readable aggregate with Wilson CIs and
  exact McNemar p-values.

Pure standard library, fully offline.  NOT an OSWorld score and NOT a
comparison against any commercial model - it is a mechanism check of reference
binding vs static index / stale pixel references inside this deterministic
sandbox protocol v2.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from .runtime import NeuroRuntimeSim
from .world import SimWorld
from .scenarios_v2 import ARMS, SimScenario, build_scenarios_v2, parse_plan_v2, subset_of
from .stats_tests import compare_paired_runs, mcnemar_exact_p, wilson_ci

PROTOCOL_NAME_V2 = "NeuroCU built-in simulation sandbox protocol v2 (24 scenarios)"
DISCLAIMER = (
    "免责声明：这是 NeuroCU 自建确定性仿真沙箱协议 v2 的机制验证实验，证明「引用绑定机制 vs "
    "静态索引/旧像素」的设计差异；不是 OSWorld 官方榜分数，也不代表直接战胜了任何商业大模型。"
)

#: default runtime guardrails for every episode
RUN_KWARGS: dict[str, Any] = {"max_steps": 60, "max_sim_ms": 30000}

SUBSET_LABELS = {
    "static_S01_S08": "静态子集 S01-S08",
    "drift_S09_S14": "漂移子集 S09-S14",
    "other_S15_S24": "其余子集 S15-S24",
}
SUBSET_ORDER = ["static_S01_S08", "drift_S09_S14", "other_S15_S24"]

ARM_LABELS = {
    "oracle_semantic": "语义引用重绑（每步按最新 packet 重解析）",
    "cached_index_ref": "缓存首轮 index 静态引用",
    "stale_pixel_blind": "盲旧像素坐标",
}


def default_seeds(n_rounds: int) -> list[int]:
    """Round seeds: ``[202700 + i for i in range(n_rounds)]``."""
    return [202700 + i for i in range(int(n_rounds))]


def run_episode(scenario: SimScenario, arm: str, seed: int, **runtime_overrides: Any) -> dict[str, Any]:
    """Run one episode (scenario x arm x round seed) and return its raw record."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm: {arm!r}")
    world = SimWorld(seed=seed)
    scenario.setup_fn(world)
    policy = ARMS[arm](parse_plan_v2(scenario.task_text))
    runtime = NeuroRuntimeSim()
    kwargs = dict(RUN_KWARGS)
    kwargs.update(runtime_overrides)
    res = runtime.run(scenario.task_text, world, policy, scenario.goal_spec, **kwargs)
    reason = str(res.get("detail") or "")
    if res["success"]:
        reason = "goal_met:" + reason
    else:
        reason = "goal_failed:" + reason
    return {
        "seed": int(seed),
        "scenario_id": scenario.scenario_id,
        "arm": arm,
        "success": bool(res["success"]),
        "steps": int(res["steps"]),
        "policy_calls": int(res["policy_calls"]),
        "reason": reason[:300],
    }


def _wilson_block(records: list[dict]) -> dict[str, Any]:
    n = len(records)
    k = sum(1 for r in records if r["success"])
    lo, hi = wilson_ci(k, n)
    return {
        "n": n,
        "successes": k,
        "success_rate": round(k / n, 4) if n else 0.0,
        "wilson_ci_95": [round(lo, 6), round(hi, 6)],
    }


def aggregate(episodes: list[dict], scenarios: list[SimScenario]) -> dict[str, Any]:
    """Aggregate raw episode records into the report dict (no hand-edited numbers)."""
    subset_by_id = {sc.scenario_id: subset_of(sc.scenario_id) for sc in scenarios}
    arms_order = list(ARMS.keys())

    per_arm: dict[str, dict[str, Any]] = {}
    for arm in arms_order:
        recs = [r for r in episodes if r["arm"] == arm]
        block: dict[str, Any] = {"overall": _wilson_block(recs)}
        subsets: dict[str, dict[str, Any]] = {}
        for sub in SUBSET_ORDER:
            sub_recs = [r for r in recs if subset_by_id.get(r["scenario_id"]) == sub]
            subsets[sub] = _wilson_block(sub_recs)
        block["subsets"] = subsets
        steps = [r["steps"] for r in recs]
        calls = [r["policy_calls"] for r in recs]
        block["mean_steps"] = round(sum(steps) / len(steps), 2) if steps else 0.0
        block["mean_policy_calls"] = round(sum(calls) / len(calls), 2) if calls else 0.0
        per_arm[arm] = block

    comparisons: dict[str, Any] = {}

    def _paired(arm_a: str, arm_b: str, subset: Optional[str]) -> dict[str, Any]:
        a = [r for r in episodes if r["arm"] == arm_a and (subset is None or subset_by_id.get(r["scenario_id"]) == subset)]
        b = [r for r in episodes if r["arm"] == arm_b and (subset is None or subset_by_id.get(r["scenario_id"]) == subset)]
        return compare_paired_runs(a, b, key_fn=lambda r: (r["seed"], r["scenario_id"]))

    comparisons["oracle_vs_cached_index_drift"] = _paired("oracle_semantic", "cached_index_ref", "drift_S09_S14")
    comparisons["oracle_vs_stale_pixel_drift"] = _paired("oracle_semantic", "stale_pixel_blind", "drift_S09_S14")
    comparisons["oracle_vs_stale_pixel_overall"] = _paired("oracle_semantic", "stale_pixel_blind", None)
    comparisons["cached_index_vs_stale_pixel_overall"] = _paired("cached_index_ref", "stale_pixel_blind", None)

    return {
        "protocol": PROTOCOL_NAME_V2,
        "disclaimer": DISCLAIMER,
        "episodes_total": len(episodes),
        "n_rounds": len({r["seed"] for r in episodes}) if episodes else 0,
        "n_scenarios": len({r["scenario_id"] for r in episodes}) if episodes else 0,
        "arms": per_arm,
        "comparisons": comparisons,
    }


def run_bench(
    n_rounds: int = 25,
    seeds: Optional[Iterable[int]] = None,
    scenarios: Optional[list[SimScenario]] = None,
    episode_hook: Optional[Callable[[dict], None]] = None,
) -> tuple[list[dict], dict[str, Any]]:
    """Run the full paired benchmark.

    ``n_rounds`` round seeds (default 25 -> 24 x 25 = 600 episodes per arm,
    1800 episodes total; virtual-clock, finishes in seconds).  Returns
    ``(episodes, aggregate_report)``.
    """
    scs = scenarios if scenarios is not None else build_scenarios_v2()
    seed_list = list(seeds) if seeds is not None else default_seeds(n_rounds)
    episodes: list[dict[str, Any]] = []
    for seed in seed_list:
        for sc in scs:
            for arm in ARMS:
                rec = run_episode(sc, arm, seed)
                episodes.append(rec)
                if episode_hook is not None:
                    episode_hook(rec)
    report = aggregate(episodes, scs)
    return episodes, report


# ---------------------------------------------------------------------------
# Output rendering
# ---------------------------------------------------------------------------
def write_jsonl(episodes: list[dict], path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for rec in episodes:
            f.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
    return p


def _ci_str(block: dict[str, Any]) -> str:
    lo, hi = block["wilson_ci_95"]
    return f"{block['success_rate']:.1%} [{lo:.3f}, {hi:.3f}] (n={block['n']}, 通过 {block['successes']})"


def render_report_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# WB-AI-BENCH2 · 24 题动态干扰仿真基准 v2 报告")
    lines.append("")
    lines.append(f"> **协议**：{report['protocol']}")
    lines.append(">")
    lines.append(f"> {report['disclaimer']}")
    lines.append("")
    lines.append(
        f"- episode 总数：{report['episodes_total']}（3 臂 × {report['n_scenarios']} 题 × {report['n_rounds']} 个种子轮，同种子配对，严格 ITT）"
    )
    lines.append("- 判定：`success` 只由 `SimWorld.check_business_goal` 读业务账本判定；超步数/超时/点错目标都记失败，不重试不剔除。")
    lines.append("")
    lines.append("## 1. 各臂总体成功率（Wilson 95% CI）")
    lines.append("")
    lines.append("| 策略 | 总体 | 静态 S01-S08 | 漂移 S09-S14 | 其余 S15-S24 | 平均步数 |")
    lines.append("|---|---|---|---|---|---:|")
    for arm, block in report["arms"].items():
        subs = block["subsets"]
        lines.append(
            f"| `{arm}`<br/>{ARM_LABELS.get(arm, arm)} | {_ci_str(block['overall'])} "
            f"| {_ci_str(subs['static_S01_S08'])} | {_ci_str(subs['drift_S09_S14'])} "
            f"| {_ci_str(subs['other_S15_S24'])} | {block['mean_steps']:.2f} |"
        )
    lines.append("")
    lines.append("## 2. 配对显著性检验（McNemar 精确双侧，按 (seed, scenario_id) 配对）")
    lines.append("")
    lines.append("| 对比 | 范围 | n | a 通过 | b 通过 | 仅 a 过 (b) | 仅 b 过 (c) | 都失败 | 精确 p 值 | 0.05 显著 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---|---|")
    cmp_labels = {
        "oracle_vs_cached_index_drift": ("`oracle_semantic` vs `cached_index_ref`", "漂移子集 S09-S14"),
        "oracle_vs_stale_pixel_drift": ("`oracle_semantic` vs `stale_pixel_blind`", "漂移子集 S09-S14"),
        "oracle_vs_stale_pixel_overall": ("`oracle_semantic` vs `stale_pixel_blind`", "全部 24 题"),
        "cached_index_vs_stale_pixel_overall": ("`cached_index_ref` vs `stale_pixel_blind`", "全部 24 题"),
    }
    for key, (label, scope) in cmp_labels.items():
        c = report["comparisons"][key]
        p = c["p_value"]
        p_txt = f"{p:.3e}" if p < 0.001 else f"{p:.6f}"
        lines.append(
            f"| {label} | {scope} | {c['n_pairs']} | {c['a_successes']} | {c['b_successes']} "
            f"| {c['b']} | {c['c']} | {c['both_fail']} | {p_txt} | {'是' if c['significant_at_0.05'] else '否'} |"
        )
    lines.append("")
    lines.append("## 3. 口径与限制")
    lines.append("")
    lines.append("- 同种子配对：每个 (种子, 场景) 三臂共用完全相同的初始世界、事件时序与意图计划，只换绑定策略。")
    lines.append("- Wilson 95% CI 与 McNemar 精确 p 值均由 `stats_tests.py` 纯标准库实现直接计算，数字来自 JSONL 汇总，无手工修改。")
    lines.append(f"- {DISCLAIMER}")
    lines.append("")
    return "\n".join(lines)


def write_outputs(
    episodes: list[dict],
    report: dict[str, Any],
    out_dir: str | Path,
) -> tuple[Path, Path, Path]:
    """Write ``bench_v2_results.jsonl`` + ``bench_v2_report.json`` + ``bench_v2_report.md``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    jsonl_path = write_jsonl(episodes, out / "bench_v2_results.jsonl")
    json_path = out / "bench_v2_report.json"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path = out / "bench_v2_report.md"
    md_path.write_text(render_report_markdown(report), encoding="utf-8")
    return jsonl_path, json_path, md_path
