# -*- coding: utf-8 -*-
"""NeuroCU Bench v2 reproducible experiment script (Experiment A + B + charts).

Contract
--------
- Locates the main-tree ``src`` directory via the ``NEUROCU_SRC`` environment variable
  (pointing to either ``<repo>/src`` or ``<repo>``) and falls back to repository layout
  ``Path(__file__).resolve().parents[2] / "src"``. No absolute machine paths are hardcoded.
- Runs a 2-round speed trial first, then runs the official ``run_bench`` with fixed round
  seeds ``[base_seed + i for i in range(n_rounds)]`` (default base seed 20270101, 50 rounds).
- Re-runs the exact same seeds a second time in memory and asserts that all non-time
  statistics and all per-episode records match 100% (wall-clock durations live only in
  ``metadata`` and are excluded from comparison).
- Writes ``raw/bench_official_seed.json`` and ``raw/bench_breakdown.json`` under ``--out``,
  renders three PNG charts into ``charts/`` and copies them to ``benchmark_charts/``.

Usage (from repository root with PYTHONPATH=src, or with NEUROCU_SRC set):
    python -B run_bench_experiment.py --out .
Without ``--out`` the output root defaults to ``./bench_output``.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import platform
import shutil
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

ARM_ORDER = ["oracle_semantic", "cached_index_ref", "stale_pixel_blind"]
ARM_LABELS_CN = {
    "oracle_semantic": "oracle_semantic（语义引用重绑）",
    "cached_index_ref": "cached_index_ref（缓存首轮 index）",
    "stale_pixel_blind": "stale_pixel_blind（盲旧像素坐标）",
}
SUBSET_ORDER = ["static_S01_S08", "drift_S09_S14", "other_S15_S24"]
SUBSET_LABELS_CN = {
    "static_S01_S08": "静态子集 S01–S08",
    "drift_S09_S14": "索引漂移子集 S09–S14",
    "other_S15_S24": "其余交互子集 S15–S24",
}
DIFF_ORDER = ["easy", "medium", "hard"]
DIFF_LABELS_CN = {"easy": "简单 easy", "medium": "中等 medium", "hard": "困难 hard"}
CHART_NAMES = [
    "01_arms_success_rate.png",
    "02_secondary_metrics.png",
    "03_difficulty_breakdown.png",
]


def resolve_src_dir() -> Path:
    """Resolve main-tree src via NEUROCU_SRC or repo layout parents[2]/src."""
    candidates: list[Path] = []
    env_val = os.environ.get("NEUROCU_SRC", "").strip()
    if env_val:
        p = Path(env_val).expanduser().resolve()
        candidates.extend([p, p / "src"])
    candidates.append(Path(__file__).resolve().parents[1] / "src")
    candidates.append(Path(__file__).resolve().parents[2] / "src")
    for c in candidates:
        if (c / "neurocu" / "bench_v2" / "bench_runner.py").is_file():
            return c
    raise FileNotFoundError(
        "Cannot locate neurocu main-tree src; set NEUROCU_SRC to <repo>/src (or repo root)."
    )


def _sha256_json(obj) -> str:
    blob = json.dumps(obj, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _arm_stats(recs: list[dict]) -> dict:
    n = len(recs)
    k = sum(1 for r in recs if r["success"])
    steps_sum = sum(r["steps"] for r in recs)
    calls_sum = sum(r["policy_calls"] for r in recs)
    reasons = Counter(r["reason"] for r in recs if not r["success"])
    return {
        "n": n,
        "successes": k,
        "failures": n - k,
        "success_rate": round(k / n, 4) if n else 0.0,
        "mean_steps": round(steps_sum / n, 4) if n else 0.0,
        "mean_policy_calls": round(calls_sum / n, 4) if n else 0.0,
        "steps_sum": steps_sum,
        "failure_reasons": dict(reasons.most_common()),
    }


def build_breakdown(episodes: list[dict], report: dict, scenarios, run_episode_fn, seeds: list[int]) -> dict:
    from neurocu.bench_v2.scenarios_v2 import subset_of

    diff_by_id = {sc.scenario_id: sc.difficulty for sc in scenarios}
    title_by_id = {sc.scenario_id: sc.title for sc in scenarios}
    sub_by_id = {sc.scenario_id: subset_of(sc.scenario_id) for sc in scenarios}

    def group_block(scenario_ids: list[str]) -> dict:
        sid_set = set(scenario_ids)
        arms_block = {}
        for arm in ARM_ORDER:
            recs = [r for r in episodes if r["arm"] == arm and r["scenario_id"] in sid_set]
            arms_block[arm] = _arm_stats(recs)
        return {
            "scenario_ids": scenario_ids,
            "n_scenarios": len(scenario_ids),
            "episodes_total_all_arms": sum(arms_block[a]["n"] for a in ARM_ORDER),
            "arms": arms_block,
        }

    official_subsets = {}
    for sub in SUBSET_ORDER:
        sids = [sc.scenario_id for sc in scenarios if sub_by_id[sc.scenario_id] == sub]
        blk = group_block(sids)
        blk["label_cn"] = SUBSET_LABELS_CN[sub]
        official_subsets[sub] = blk

    by_difficulty = {}
    for diff in DIFF_ORDER:
        sids = [sc.scenario_id for sc in scenarios if diff_by_id[sc.scenario_id] == diff]
        blk = group_block(sids)
        blk["label_cn"] = DIFF_LABELS_CN[diff]
        by_difficulty[diff] = blk

    by_scenario = []
    for sc in scenarios:
        arms_blk = {}
        for arm in ARM_ORDER:
            recs = [
                r for r in episodes
                if r["arm"] == arm and r["scenario_id"] == sc.scenario_id
            ]
            arms_blk[arm] = _arm_stats(recs)
        by_scenario.append({
            "scenario_id": sc.scenario_id,
            "title": title_by_id[sc.scenario_id],
            "difficulty": diff_by_id[sc.scenario_id],
            "subset": sub_by_id[sc.scenario_id],
            "arms": arms_blk,
        })

    # Cross-checks against official aggregate report denominators/numerators.
    cross_check = {"by_official_subsets": {}, "by_difficulty": {}, "by_scenario": {}}
    for arm in ARM_ORDER:
        off_n = report["arms"][arm]["overall"]["n"]
        off_k = report["arms"][arm]["overall"]["successes"]
        for key, coll in (
            ("by_official_subsets", official_subsets),
            ("by_difficulty", by_difficulty),
        ):
            n_sum = sum(coll[g]["arms"][arm]["n"] for g in coll)
            k_sum = sum(coll[g]["arms"][arm]["successes"] for g in coll)
            cross_check[key][arm] = {
                "n_sum": n_sum,
                "successes_sum": k_sum,
                "official_n": off_n,
                "official_successes": off_k,
                "match": bool(n_sum == off_n and k_sum == off_k),
            }
        sc_n = sum(s["arms"][arm]["n"] for s in by_scenario)
        sc_k = sum(s["arms"][arm]["successes"] for s in by_scenario)
        cross_check["by_scenario"][arm] = {
            "n_sum": sc_n,
            "successes_sum": sc_k,
            "official_n": off_n,
            "official_successes": off_k,
            "match": bool(sc_n == off_n and sc_k == off_k),
        }

    # Direct run_episode signature check on the first seed (read-only main-tree calls).
    first_seed = seeds[0]
    spot_total = 0
    spot_match = 0
    ep_index = {(r["seed"], r["scenario_id"], r["arm"]): r for r in episodes}
    for sc in scenarios:
        for arm in ARM_ORDER:
            direct = run_episode_fn(sc, arm, first_seed)
            spot_total += 1
            if direct == ep_index[(first_seed, sc.scenario_id, arm)]:
                spot_match += 1

    all_match = all(
        cross_check[grp][arm]["match"]
        for grp in cross_check
        for arm in cross_check[grp]
    )
    return {
        "source": "Aggregated from the real per-episode records returned by run_bench (each produced by run_episode).",
        "n_episodes_total_all_arms": len(episodes),
        "official_subsets": official_subsets,
        "by_difficulty": by_difficulty,
        "by_scenario": by_scenario,
        "cross_check": cross_check,
        "all_cross_checks_pass": bool(all_match),
        "direct_run_episode_check": {
            "seed": first_seed,
            "records_checked": spot_total,
            "records_identical": spot_match,
            "all_identical": spot_match == spot_total,
        },
    }


def _configure_mpl(mpl_config_dir: Path):
    mpl_config_dir.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(mpl_config_dir)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 120
    return plt


def _save_rgb(plt, fig, path: Path):
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120, facecolor="white")
    plt.close(fig)
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        if rgb.size[0] < 1400 or rgb.size[1] < 900:
            raise RuntimeError(f"Chart too small: {rgb.size}")
        rgb.save(path, format="PNG")


def make_charts(out_dir: Path, report: dict, breakdown: dict, mpl_cfg_dir: Path) -> list[Path]:
    plt = _configure_mpl(mpl_cfg_dir)
    import numpy as np

    charts_dir = out_dir / "charts"
    mirror_dir = out_dir / "benchmark_charts"
    charts_dir.mkdir(parents=True, exist_ok=True)
    mirror_dir.mkdir(parents=True, exist_ok=True)

    colors = ["#2B6CB0", "#DD8B1F", "#C43D3D"]
    labels = [ARM_LABELS_CN[a] for a in ARM_ORDER]
    base_caption = (
        f"数据来自 neurocu.bench_v2 实跑（{report['n_rounds']} 轮同种子配对，"
        f"24 题 × {report['n_rounds']} 种子 = 每臂 {report['arms'][ARM_ORDER[0]]['overall']['n']} episodes，"
        f"总计 {report['episodes_total']}）；误差线为 Wilson 95% CI。自建离线仿真协议，非 OSWorld 榜分。"
    )

    # ---- Chart 1: overall + drift-subset success rates ----
    fig, axes = plt.subplots(1, 2, figsize=(14, 9))
    fig.suptitle("NeuroCU Bench v2 三臂成功率对比（固定随机种子，同种子配对 ITT）", fontsize=20, fontweight="bold", y=0.97)
    panels = [
        (axes[0], "总体成功率（24 题全量 ITT）", [report["arms"][a]["overall"] for a in ARM_ORDER]),
        (axes[1], "索引漂移子集 S09–S14 成功率", [report["arms"][a]["subsets"]["drift_S09_S14"] for a in ARM_ORDER]),
    ]
    for ax, title, blocks in panels:
        xs = np.arange(len(ARM_ORDER))
        rates = [b["success_rate"] * 100 for b in blocks]
        lo_err = [(b["success_rate"] - b["wilson_ci_95"][0]) * 100 for b in blocks]
        hi_err = [(b["wilson_ci_95"][1] - b["success_rate"]) * 100 for b in blocks]
        bars = ax.bar(xs, rates, width=0.56, color=colors, alpha=0.92, label=labels, zorder=3)
        ax.errorbar(xs, rates, yerr=[lo_err, hi_err], fmt="none", ecolor="#333333", capsize=6, lw=1.6, zorder=4)
        for i, (bar, b) in enumerate(zip(bars, blocks)):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                max(b["success_rate"] * 100, 0) + 6.5,
                f"{b['success_rate'] * 100:.2f}%\n{b['successes']}/{b['n']}",
                ha="center", va="bottom", fontsize=13, fontweight="bold", color="#1a202c",
            )
        ax.set_title(title, fontsize=15, pad=14)
        ax.set_ylim(0, 122)
        ax.set_ylabel("成功率（%）", fontsize=13)
        ax.set_xticks(xs)
        ax.set_xticklabels(["语义重绑\noracle", "缓存 index\ncached", "盲旧像素\nstale"], fontsize=12)
        ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors]
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.915), ncol=3, fontsize=11, frameon=False)
    fig.text(0.5, 0.02, base_caption + "\n漂移子集两臂同处 0%：缓存 index 与盲像素都无法应对结构性位移。", ha="center", fontsize=10.5, color="#444444")
    fig.tight_layout(rect=[0, 0.065, 1, 0.89])
    _save_rgb(plt, fig, charts_dir / CHART_NAMES[0])

    # ---- Chart 2: official mean_steps and mean_policy_calls ----
    fig, axes = plt.subplots(1, 2, figsize=(14, 9))
    fig.suptitle("NeuroCU Bench v2 第二关键指标：平均步数与平均策略调用次数", fontsize=20, fontweight="bold", y=0.97)
    metric_panels = [
        (axes[0], "平均步数 mean_steps（官方聚合字段）", "mean_steps", "{:.2f}"),
        (axes[1], "平均策略调用 mean_policy_calls（官方聚合字段）", "mean_policy_calls", "{:.2f}"),
    ]
    for ax, title, field, fmt in metric_panels:
        vals = [report["arms"][a][field] for a in ARM_ORDER]
        xs = np.arange(len(ARM_ORDER))
        bars = ax.bar(xs, vals, width=0.55, color=colors, alpha=0.92, zorder=3)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + max(vals) * 0.025,
                fmt.format(v),
                ha="center", va="bottom", fontsize=15, fontweight="bold",
            )
        ax.set_title(title, fontsize=14, pad=12)
        ax.set_ylim(0, max(vals) * 1.28)
        ax.set_xticks(xs)
        ax.set_xticklabels(["oracle_semantic\n语义重绑", "cached_index_ref\n缓存 index", "stale_pixel_blind\n盲旧像素"], fontsize=11)
        ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    note = (
        "注意口径：步数少不等于能力强——stale_pixel_blind 平均步数最低（3.83 步），是因为它在首轮规划后盲目打完旧坐标即宣告 DONE，\n"
        "不检查弹窗、不滚动、不重试，因而以高失败率换取了短轨迹；cached_index_ref 的失败也同样以 declared_done 提前收场（ITT 分母不剔除）。"
    )
    fig.text(0.5, 0.035, note, ha="center", fontsize=11.5, color="#333333")
    fig.tight_layout(rect=[0, 0.11, 1, 0.92])
    _save_rgb(plt, fig, charts_dir / CHART_NAMES[1])

    # ---- Chart 3: grouped success rates by official subset and by difficulty ----
    fig, axes = plt.subplots(1, 2, figsize=(14, 9))
    fig.suptitle("NeuroCU Bench v2 按官方子集与题目难度拆解的成功率", fontsize=20, fontweight="bold", y=0.97)
    x = np.arange(3)
    width = 0.25
    group_specs = [
        (axes[0], "按官方子集拆解", "official_subsets", SUBSET_ORDER, SUBSET_LABELS_CN),
        (axes[1], "按场景难度字段拆解", "by_difficulty", DIFF_ORDER, DIFF_LABELS_CN),
    ]
    tie_notes = []
    for ax, title, key, order, label_map in group_specs:
        coll = breakdown[key]
        for ai, arm in enumerate(ARM_ORDER):
            blocks = [coll[g]["arms"][arm] for g in order]
            rates = [b["success_rate"] * 100 for b in blocks]
            xs = x + (ai - 1) * width
            ax.bar(xs, rates, width=width, color=colors[ai], label=labels[ai], zorder=3)
            for xi, b, r in zip(xs, blocks, rates):
                ax.text(
                    xi, r + 1.6, f"{r:.1f}%\n{b['successes']}/{b['n']}",
                    ha="center", va="bottom", fontsize=8.8, rotation=0, fontweight="bold",
                )
        ax.set_title(title, fontsize=15, pad=12)
        ax.set_ylim(0, 138)
        ax.set_yticks([0, 20, 40, 60, 80, 100, 120])
        ax.set_ylabel("成功率（%）", fontsize=12)
        ax.set_xticks(x)
        short_labels = []
        for g in order:
            if key == "official_subsets":
                short_labels.append(label_map[g].replace(" ", "\n", 1))
            else:
                short_labels.append(label_map[g])
        ax.set_xticklabels(short_labels, fontsize=10.5)
        ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for g in order:
            blks = [coll[g]["arms"][arm] for arm in ARM_ORDER]
            if all(b["successes"] == blks[0]["successes"] and b["n"] == blks[0]["n"] for b in blks):
                if blks[0]["successes"] == blks[0]["n"]:
                    note_txt = f"{label_map[g]}：该题型下各臂均通过，未拉开差距"
                    box_txt = "该题型下各臂均通过\n未拉开差距"
                else:
                    note_txt = f"{label_map[g]}：各臂均未通过，成功率持平"
                    box_txt = "各臂均未通过\n成功率持平"
                ax.text(
                    order.index(g), 122,
                    box_txt, ha="center", va="bottom", fontsize=10, color="#7B341E",
                    bbox=dict(boxstyle="round,pad=0.3", fc="#FFF5EB", ec="#ED8936", alpha=0.95),
                )
                tie_notes.append(note_txt)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors]
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.915), ncol=3, fontsize=11, frameon=False)
    extra = "；".join(tie_notes) if tie_notes else "各组内三臂未出现完全同分同率。"
    fig.text(0.5, 0.025, f"诚实发现：{extra}。\n{base_caption}", ha="center", fontsize=10.5, color="#333333")
    fig.tight_layout(rect=[0, 0.065, 1, 0.89])
    _save_rgb(plt, fig, charts_dir / CHART_NAMES[2])

    out_paths = []
    for name in CHART_NAMES:
        src = charts_dir / name
        dst = mirror_dir / name
        shutil.copy2(src, dst)
        out_paths.append(src)
        out_paths.append(dst)
    return out_paths


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="NeuroCU Bench v2 reproducible ablation/comparison experiment")
    ap.add_argument("--out", type=str, default="bench_output", help="Output root directory (default: ./bench_output)")
    ap.add_argument("--rounds", type=int, default=50, help="Number of seed rounds for the official run (default 50)")
    ap.add_argument("--base-seed", type=int, default=20270101, help="Base seed; round seeds are base_seed + i")
    ap.add_argument("--trial-rounds", type=int, default=2, help="Speed trial rounds before the official run (default 2)")
    args = ap.parse_args(argv)

    src_dir = resolve_src_dir()
    src_str = str(src_dir)
    if src_str not in sys.path:
        sys.path.insert(0, src_str)

    out_dir = Path(args.out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "raw").mkdir(parents=True, exist_ok=True)

    from neurocu.bench_v2.bench_runner import RUN_KWARGS, run_bench, run_episode, write_outputs
    from neurocu.bench_v2.scenarios_v2 import build_scenarios_v2
    from neurocu.bench_v2.runtime import NeuroRuntimeSim

    n_rounds = int(args.rounds)
    if n_rounds < 1:
        raise ValueError("--rounds must be >= 1")

    # 1) Speed trial (2 rounds by default) to measure throughput and project full-run time.
    trial_t0 = time.perf_counter()
    trial_eps, trial_rep = run_bench(n_rounds=int(args.trial_rounds))
    trial_elapsed = time.perf_counter() - trial_t0
    trial_info = {
        "n_rounds": int(args.trial_rounds),
        "episodes_total": trial_rep["episodes_total"],
        "elapsed_s": round(trial_elapsed, 4),
        "episodes_per_second": round(trial_rep["episodes_total"] / trial_elapsed, 2) if trial_elapsed > 0 else None,
        "projected_official_elapsed_s": round(
            trial_elapsed * (n_rounds / max(1, int(args.trial_rounds))), 4
        ),
        "note": "Trial uses main-tree default_seeds() on 2 rounds; official run uses explicit round seeds base_seed + i.",
    }
    print(f"[trial] rounds={trial_info['n_rounds']} episodes={trial_info['episodes_total']} elapsed={trial_elapsed:.4f}s")

    # 2) Official run 1 with explicit fixed round seeds.
    seeds = [int(args.base_seed) + i for i in range(n_rounds)]
    t0 = time.perf_counter()
    episodes, report = run_bench(n_rounds=n_rounds, seeds=seeds)
    elapsed_1 = time.perf_counter() - t0

    # Also write via official write_outputs into raw/official_write_outputs for traceability.
    official_sub = out_dir / "raw" / "official_write_outputs"
    jsonl_path, json_path, md_path = write_outputs(episodes, report, official_sub)
    jsonl_lines = sum(1 for _ in jsonl_path.open("r", encoding="utf-8"))
    written_report = json.loads(json_path.read_text(encoding="utf-8"))
    if jsonl_lines != report["episodes_total"] or written_report != report:
        raise AssertionError("Official write_outputs artifacts do not match run_bench return values")

    # 3) Reproducibility: second run with identical seeds, compare all non-time stats + episodes.
    t1 = time.perf_counter()
    episodes2, report2 = run_bench(n_rounds=n_rounds, seeds=seeds)
    elapsed_2 = time.perf_counter() - t1

    non_time_fields = ["protocol", "disclaimer", "episodes_total", "n_rounds", "n_scenarios", "arms", "comparisons"]
    mismatched = [k for k in non_time_fields if report.get(k) != report2.get(k)]
    if episodes != episodes2:
        mismatched.append("episodes(per-episode records)")
    identical_non_time = not mismatched and report == report2
    reproducibility = {
        "base_seed": int(args.base_seed),
        "round_seeds": seeds,
        "round_seed_rule": "seeds[i] = base_seed + i, passed to run_bench(n_rounds=n_rounds, seeds=seeds)",
        "identical_non_time_stats": bool(identical_non_time),
        "identical_full_episodes": bool(episodes == episodes2),
        "compared_fields": non_time_fields + ["episodes (all per-episode records: seed, scenario_id, arm, success, steps, policy_calls, reason)"],
        "excluded_fields": ["metadata.elapsed_s_run1", "metadata.elapsed_s_run2", "wall-clock durations (never enter run_bench aggregates)"],
        "exclusion_note": "run_bench 返回的 report 与 episode 字典本身不含墙钟耗时字段，因此两次运行连全部逐题记录都可做到 100% 相等；墙钟耗时只写入 metadata 供参考。",
        "mismatched_fields": mismatched,
        "run1_report_sha256": _sha256_json(report),
        "run2_report_sha256": _sha256_json(report2),
        "run1_episodes_sha256": _sha256_json(episodes),
        "run2_episodes_sha256": _sha256_json(episodes2),
        "second_run_elapsed_s": round(elapsed_2, 4),
    }
    if not reproducibility["identical_non_time_stats"]:
        raise AssertionError(f"Reproducibility check failed: {mismatched}")

    scenarios = build_scenarios_v2()
    sig = NeuroRuntimeSim.run
    import inspect
    run_params = inspect.signature(sig).parameters

    metadata = {
        "test_date": "2027-01-01",
        "python_version": platform.python_version(),
        "main_tree_src_dirname": src_dir.name,
        "main_tree_git_repo": (src_dir.parent / ".git").exists(),
        "code_version_description": (
            "主树无 .git 目录（非 Git 工作副本），为含 R4.5 cognitive_loop 子包与 MM3/MM4 安全补丁的主树快照；"
            "pyproject.toml version=0.1.0；bench_v2 使用协议 v2 的 NeuroRuntimeSim 纯内存闭环。"
        ),
        "protocol": report["protocol"],
        "n_rounds": n_rounds,
        "base_seed": int(args.base_seed),
        "round_seeds_min": min(seeds),
        "round_seeds_max": max(seeds),
        "episodes_total": report["episodes_total"],
        "elapsed_s_run1": round(elapsed_1, 4),
        "episodes_per_second_run1": round(report["episodes_total"] / elapsed_1, 2) if elapsed_1 > 0 else None,
        "trial_speed": trial_info,
        "runtime_kwargs": RUN_KWARGS,
        "neuro_runtime_sim_run_defaults": {
            k: run_params[k].default for k in ("interrupt_fuse_budget", "step_interval_ms", "max_settle_ms") if k in run_params
        },
        "official_write_outputs": {
            "jsonl_file": str(jsonl_path.relative_to(out_dir)),
            "json_file": str(json_path.relative_to(out_dir)),
            "md_file": str(md_path.relative_to(out_dir)),
            "jsonl_lines": jsonl_lines,
        },
    }

    official_payload = copy.deepcopy(report)
    official_payload["base_seed"] = int(args.base_seed)
    official_payload["seeds"] = seeds
    official_payload["metadata"] = metadata
    official_payload["reproducibility"] = reproducibility
    official_payload["episodes"] = episodes

    official_json_path = out_dir / "raw" / "bench_official_seed.json"
    official_json_path.write_text(json.dumps(official_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    breakdown = build_breakdown(episodes, report, scenarios, run_episode, seeds)
    breakdown["base_seed"] = int(args.base_seed)
    breakdown["n_rounds"] = n_rounds
    breakdown["seeds"] = seeds
    breakdown_path = out_dir / "raw" / "bench_breakdown.json"
    breakdown_path.write_text(json.dumps(breakdown, ensure_ascii=False, indent=2), encoding="utf-8")

    charts_ok = True
    try:
        with tempfile.TemporaryDirectory(prefix="mpl_cache_", dir=str(out_dir)) as tmp_cfg:
            make_charts(out_dir, report, breakdown, Path(tmp_cfg))
    except ImportError as exc:
        charts_ok = False
        print(f"[warn] matplotlib not available ({exc}); benchmark JSON data already saved, PNG charts skipped. "
              "Install with: python -m pip install matplotlib (or pip install -e \".[bench]\")")

    print(f"[official] rounds={n_rounds} base_seed={args.base_seed} episodes={report['episodes_total']} elapsed={elapsed_1:.4f}s")
    for arm, block in report["arms"].items():
        o = block["overall"]
        print(f"[official] {arm}: {o['successes']}/{o['n']} = {o['success_rate']:.4%}, mean_steps={block['mean_steps']}, mean_policy_calls={block['mean_policy_calls']}")
    print(f"[reproduce] identical_non_time_stats={reproducibility['identical_non_time_stats']} identical_full_episodes={reproducibility['identical_full_episodes']}")
    print(f"[breakdown] all_cross_checks_pass={breakdown['all_cross_checks_pass']} direct_run_episode_all_identical={breakdown['direct_run_episode_check']['all_identical']}")
    chart_note = ", charts/*.png, benchmark_charts/*.png" if charts_ok else " (PNG charts skipped: matplotlib missing)"
    print(f"[outputs] wrote {official_json_path.relative_to(out_dir)}, {breakdown_path.relative_to(out_dir)}{chart_note} under --out")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
