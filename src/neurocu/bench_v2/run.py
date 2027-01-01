# -*- coding: utf-8 -*-
"""Bench v2 一键运行入口：python -B -m neurocu.bench_v2.run [--rounds 25] [--out 目录]。

默认输出到系统临时目录 neurocu/bench_v2/，绝不把 JSONL 堆在源码目录或包目录内。
"""
from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

from neurocu.bench_v2.bench_runner import run_bench, write_outputs


def default_out_dir() -> Path:
    return Path(tempfile.gettempdir()) / "neurocu" / "bench_v2"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="NeuroCU Bench v2 paired 3-arm offline benchmark (self-built protocol)")
    ap.add_argument("--rounds", type=int, default=25, help="seed rounds per scenario (default 25)")
    ap.add_argument("--out", type=str, default=str(default_out_dir()), help="output directory")
    args = ap.parse_args(argv)

    n_rounds = max(1, int(args.rounds))
    t0 = time.perf_counter()
    episodes, report = run_bench(n_rounds=n_rounds)
    elapsed = time.perf_counter() - t0
    jsonl_path, json_path, md_path = write_outputs(episodes, report, args.out)
    results_summary_path = Path(args.out) / "bench_v2_results.json"
    summary_payload = dict(report)
    summary_payload["wall_elapsed_s"] = round(elapsed, 4)
    results_summary_path.write_text(json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = sum(1 for _ in jsonl_path.open("r", encoding="utf-8"))
    print(f"[bench2] episodes={report['episodes_total']} rounds={report['n_rounds']} "
          f"scenarios={report['n_scenarios']} elapsed={elapsed:.2f}s")
    print(f"[bench2] jsonl records written: {lines} (expected {3 * 24 * n_rounds})")
    if lines != report["episodes_total"]:
        print("[bench2] ERROR: jsonl line count does not match episode count!", file=__import__("sys").stderr)
        return 2
    for arm, block in report["arms"].items():
        o = block["overall"]
        d = block["subsets"]["drift_S09_S14"]
        print(f"[bench2] {arm:18s} overall={o['success_rate']:.1%} "
              f"ci=[{o['wilson_ci_95'][0]:.3f},{o['wilson_ci_95'][1]:.3f}] drift={d['success_rate']:.1%}")
    cmp = report["comparisons"]["oracle_vs_cached_index_drift"]
    print(f"[bench2] McNemar oracle vs cached_index on drift subset: "
          f"n={cmp['n_pairs']} b={cmp['b']} c={cmp['c']} p={cmp['p_value']:.3e}")
    cmp2 = report["comparisons"]["oracle_vs_stale_pixel_overall"]
    print(f"[bench2] McNemar oracle vs stale_pixel overall: "
          f"n={cmp2['n_pairs']} b={cmp2['b']} c={cmp2['c']} p={cmp2['p_value']:.3e}")
    print(f"[bench2] outputs: {jsonl_path.name}, {json_path.name}, {md_path.name}, {results_summary_path.name} in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
