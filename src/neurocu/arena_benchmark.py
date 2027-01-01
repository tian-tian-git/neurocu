"""公开可离线复现的合成游戏感知对照基准与 CLI（纯内存 NumPy，零真实键鼠/截图/外网）。

一致性口径：
- 纯镜头平移使用 ``n_targets=0`` 的 ``render_frame``，两帧 HUD 逐像素一致，因此朴素差分
  ``diff_change_regions`` 与感知模块内部差分都不受 HUD 干扰；感知传 ``hud_height=cfg.hud_height``。
- 运动目标场景同样含固定 HUD（两帧 HUD 像素一致），naive 直接对 ``f1, f2`` 整帧做 ``cell=16`` 差分，
  补偿侧传 ``hud_height=cfg.hud_height`` 并将区域中心映射回 ``next_frame`` 屏幕坐标。
- 落盘安全：``--json-out`` 若解析后位于仓库根目录内部，抛 ``ValueError`` 且不写任何文件。
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
from pathlib import Path

import numpy as np

from neurocu import synth_arena as sa
from neurocu.fovea_frame import diff_change_regions

BENCHMARK_NAME = "NeuroCU-SynthArena-Internal-1.0"
DISCLAIMER = "NeuroCU 自研合成靶场内部对照基准（纯内存合成图像，非 OSWorld 等第三方官方榜单分数）"
DEFAULT_RESOLUTIONS = ((640, 360), (800, 450), (960, 400), (480, 800))

_PAN_SHIFTS = (
    (8, 4),
    (-10, 6),
    (6, -12),
    (-8, -8),
    (12, -4),
    (-6, 10),
    (10, -6),
    (-12, 8),
)

_MOVING_SPECS = (
    ((10, 6), (7.0, -5.0)),
    ((-12, 8), (-8.0, 6.0)),
    ((8, -10), (9.0, 7.0)),
    ((-6, -12), (-6.0, -9.0)),
    ((14, -4), (-7.0, 8.0)),
    ((-8, 10), (8.0, -6.0)),
    ((6, 14), (10.0, -5.0)),
    ((-14, -6), (-9.0, 6.0)),
)

_PAN_CACHE: dict[tuple[int, int, int], tuple[float, float, bool]] = {}
_MOVING_CACHE: dict[tuple[int, int, int], tuple[float, float, bool, bool]] = {}


def _res_list(resolutions: object) -> list[tuple[int, int]]:
    source = DEFAULT_RESOLUTIONS if resolutions is None else resolutions
    return [(int(w), int(h)) for w, h in source]  # type: ignore[union-attr]


def _mean(values: list[float]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0


def _rate(hits: int, total: int) -> float:
    return round(hits / total, 4) if total else 0.0


def _naive_nearest_button(x: float, y: float, width: int, height: int) -> str:
    best_name = ""
    best_dist = math.inf
    for name, (bx, by, bw, bh) in sa.ui_button_rects(width, height):
        cx, cy = bx + bw / 2.0, by + bh / 2.0
        d = math.hypot(x - cx, y - cy)
        if d < best_dist:
            best_dist = d
            best_name = name
    return best_name


def run_button_grounding_trials(
    resolutions: object = None, *, n_per_button: int = 8, seed: int = 101
) -> dict:
    res_list = _res_list(resolutions)
    n_per_button = max(1, int(n_per_button))
    rng = np.random.default_rng(int(seed))

    in_total = 0
    naive_in_hits = 0
    neuro_in_hits = 0
    gap_total = 0
    naive_gap_false = 0
    neuro_gap_false = 0
    neuro_gap_abstain = 0

    for w, h in res_list:
        rects = sa.ui_button_rects(w, h)
        gap_bases: list[tuple[float, float]] = []
        for i in range(len(rects) - 1):
            _, (x1, y1, bw1, bh1) = rects[i]
            _, (x2, y2, _, _) = rects[i + 1]
            gx = (x1 + bw1 + x2) / 2.0
            gy = y1 + bh1 / 2.0
            if sa.hit_test_button(gx, gy, w, h) is None:
                gap_bases.append((gx, gy))
        for px, py in ((w - 3.0, h - 3.0), (w * 0.85, h * 0.5), (-4.0, 2.0)):
            if sa.hit_test_button(px, py, w, h) is None:
                gap_bases.append((px, py))

        for name, (bx, by, bw, bh) in rects:
            for _ in range(n_per_button):
                x = float(rng.uniform(bx + 0.2 * bw, bx + 0.8 * bw))
                y = float(rng.uniform(by + 0.2 * bh, by + 0.8 * bh))
                if sa.hit_test_button(x, y, w, h) != name:
                    continue
                in_total += 1
                if _naive_nearest_button(x, y, w, h) == name:
                    naive_in_hits += 1
                if sa.hit_test_button(x, y, w, h) == name:
                    neuro_in_hits += 1

        if gap_bases:
            for i in range(n_per_button * len(gap_bases)):
                bx, by = gap_bases[i % len(gap_bases)]
                gx = bx + float(rng.uniform(-1.5, 1.5))
                gy = by + float(rng.uniform(-1.0, 1.0))
                if sa.hit_test_button(gx, gy, w, h) is not None:
                    gx, gy = bx, by
                if sa.hit_test_button(gx, gy, w, h) is not None:
                    continue
                gap_total += 1
                if _naive_nearest_button(gx, gy, w, h) is not None:
                    naive_gap_false += 1
                neuro_pred = sa.hit_test_button(gx, gy, w, h)
                if neuro_pred is not None:
                    neuro_gap_false += 1
                else:
                    neuro_gap_abstain += 1

    return {
        "task": "button_grounding",
        "naive_in_target_hit_rate": _rate(naive_in_hits, in_total),
        "neurocu_in_target_hit_rate": _rate(neuro_in_hits, in_total),
        "naive_gap_false_trigger_rate": _rate(naive_gap_false, gap_total),
        "neurocu_gap_false_trigger_rate": _rate(neuro_gap_false, gap_total),
        "neurocu_gap_abstain_rate": _rate(neuro_gap_abstain, gap_total),
        "trials": in_total + gap_total,
    }


def _pan_case(w: int, h: int, case_idx: int) -> tuple[float, float, bool]:
    spec_idx = int(case_idx) % len(_PAN_SHIFTS)
    key = (int(w), int(h), spec_idx)
    cached = _PAN_CACHE.get(key)
    if cached is not None:
        return cached

    dcx, dcy = _PAN_SHIFTS[spec_idx]
    cfg = sa.default_config(w, h)
    s1 = sa.init_state(cfg, n_targets=0, seed=11)
    m = max(int(cfg.margin), 112)
    nx = min(max(s1.cam_x + dcx, m), cfg.world_w - w - m)
    ny = min(max(s1.cam_y + dcy, m), cfg.world_h - h - m)
    s2 = dataclasses.replace(s1, cam_x=nx, cam_y=ny)
    f1 = sa.render_frame(s1, cfg)
    f2 = sa.render_frame(s2, cfg)

    expected_dx = -(s2.cam_x - s1.cam_x)
    expected_dy = -(s2.cam_y - s1.cam_y)
    naive_ratio = float(diff_change_regions(f1, f2, cell=16)["changed_ratio"])
    comp = sa.perceive_ego_compensated(
        f1, f2, hud_height=cfg.hud_height, max_shift=20, step=2, cell=16
    )
    comp_ratio = float(comp["compensated_changed_ratio"])
    recovered = abs(int(comp["best_dx"]) - expected_dx) <= 1 and abs(int(comp["best_dy"]) - expected_dy) <= 1
    out = (naive_ratio, comp_ratio, bool(recovered))
    _PAN_CACHE[key] = out
    return out


def run_ego_pan_trials(
    resolutions: object = None, *, n_cases: int = 4, seed: int = 202
) -> dict:
    res_list = _res_list(resolutions)
    n_cases = max(1, int(n_cases))
    _ = int(seed)

    naive_ratios: list[float] = []
    comp_ratios: list[float] = []
    recovered_n = 0
    total = 0
    for w, h in res_list:
        for i in range(n_cases):
            naive_r, comp_r, ok = _pan_case(w, h, i)
            naive_ratios.append(naive_r)
            comp_ratios.append(comp_r)
            recovered_n += int(ok)
            total += 1

    naive_mean = _mean(naive_ratios)
    comp_mean = _mean(comp_ratios)
    return {
        "task": "ego_pan_rejection",
        "naive_mean_changed_ratio": naive_mean,
        "compensated_mean_changed_ratio": comp_mean,
        "compensation_reduction_factor": round(naive_mean / max(comp_mean, 1e-6), 2),
        "shift_recovery_rate": _rate(recovered_n, total),
        "cases": total,
    }


def _moving_case(w: int, h: int, case_idx: int) -> tuple[float, float, bool, bool]:
    spec_idx = int(case_idx) % len(_MOVING_SPECS)
    key = (int(w), int(h), spec_idx)
    cached = _MOVING_CACHE.get(key)
    if cached is not None:
        return cached

    (dcx, dcy), (vx, vy) = _MOVING_SPECS[spec_idx]
    cfg = sa.default_config(w, h)
    s = sa.init_state(cfg, n_targets=1, seed=11)
    hud_height = cfg.hud_height
    target = {
        "x": s.cam_x + w * 0.35,
        "y": s.cam_y + hud_height + (h - hud_height) * 0.4,
        "vx": float(vx),
        "vy": float(vy),
        "radius": cfg.sprite_radius,
        "color": (255, 60, 200),
    }
    s1 = dataclasses.replace(s, targets=[target])
    s2 = sa.step_sim(s1, {"cam_dx": dcx, "cam_dy": dcy})
    f1 = sa.render_frame(s1, cfg)
    f2 = sa.render_frame(s2, cfg)

    target2 = s2.targets[0]
    gt_cx = float(target2["x"]) - s2.cam_x
    gt_cy = float(target2["y"]) - s2.cam_y
    half_diag = 0.5 * math.hypot(w, h)

    naive_regions = diff_change_regions(f1, f2, cell=16)["regions"]
    if naive_regions:
        reg = max(naive_regions, key=lambda r: r["changed_cells"])
        naive_err = math.hypot(float(reg["center"][0]) - gt_cx, float(reg["center"][1]) - gt_cy)
    else:
        naive_err = half_diag

    comp = sa.perceive_ego_compensated(
        f1, f2, hud_height=cfg.hud_height, max_shift=20, step=2, cell=16
    )
    comp_regions = comp["regions"]
    if comp_regions:
        reg = max(comp_regions, key=lambda r: r["changed_cells"])
        neuro_err = math.hypot(float(reg["center"][0]) - gt_cx, float(reg["center"][1]) - gt_cy)
    else:
        neuro_err = half_diag

    thresh = max(18.0, cfg.sprite_radius * 2.5)
    out = (naive_err, neuro_err, bool(naive_err <= thresh), bool(neuro_err <= thresh))
    _MOVING_CACHE[key] = out
    return out


def run_moving_target_under_egomotion(
    resolutions: object = None, *, n_cases: int = 4, seed: int = 303
) -> dict:
    res_list = _res_list(resolutions)
    n_cases = max(1, int(n_cases))
    _ = int(seed)

    naive_errs: list[float] = []
    neuro_errs: list[float] = []
    naive_hits = 0
    neuro_hits = 0
    total = 0
    for w, h in res_list:
        for i in range(n_cases):
            ne, ce, nh, ch = _moving_case(w, h, i)
            naive_errs.append(ne)
            neuro_errs.append(ce)
            naive_hits += int(nh)
            neuro_hits += int(ch)
            total += 1

    return {
        "task": "moving_target_under_egomotion",
        "naive_mean_error_px": _mean(naive_errs),
        "neurocu_mean_error_px": _mean(neuro_errs),
        "naive_hit_rate": _rate(naive_hits, total),
        "neurocu_hit_rate": _rate(neuro_hits, total),
        "cases": total,
    }


def run_cross_resolution_trials(
    resolutions: object = None, *, seed: int = 404
) -> dict:
    res_list = _res_list(resolutions)
    per_resolution: list[dict] = []
    all_in_bounds = True

    for w, h in res_list:
        rects = sa.ui_button_rects(w, h)
        for _, (bx, by, bw, bh) in rects:
            if bx < 0 or by < 0 or bx + bw > w or by + bh > h:
                all_in_bounds = False

        btn = run_button_grounding_trials(((w, h),), n_per_button=4, seed=int(seed))
        pan_rows = [_pan_case(w, h, i) for i in range(2)]
        mov_rows = [_moving_case(w, h, i) for i in range(2)]
        per_resolution.append(
            {
                "width": w,
                "height": h,
                "naive_in_target_hit_rate": btn["naive_in_target_hit_rate"],
                "neurocu_in_target_hit_rate": btn["neurocu_in_target_hit_rate"],
                "neurocu_gap_false_trigger_rate": btn["neurocu_gap_false_trigger_rate"],
                "pan_naive_changed_ratio": _mean([r[0] for r in pan_rows]),
                "pan_compensated_changed_ratio": _mean([r[1] for r in pan_rows]),
                "moving_target_hit_rate": _rate(sum(int(r[3]) for r in mov_rows), len(mov_rows)),
            }
        )

    return {
        "task": "cross_resolution",
        "per_resolution": per_resolution,
        "all_in_bounds": all_in_bounds,
    }


def run_all_benchmarks(
    resolutions: object = None, *, seed: int = 7, quick: bool = False
) -> dict:
    res_list = _res_list(resolutions)
    n_per_button = 4 if quick else 6
    n_cases = 2 if quick else 3
    return {
        "benchmark_name": BENCHMARK_NAME,
        "disclaimer": DISCLAIMER,
        "seed": int(seed),
        "resolutions": [[w, h] for w, h in res_list],
        "sections": {
            "button_grounding": run_button_grounding_trials(
                res_list, n_per_button=n_per_button, seed=int(seed) + 101
            ),
            "ego_pan_rejection": run_ego_pan_trials(
                res_list, n_cases=n_cases, seed=int(seed) + 202
            ),
            "moving_target": run_moving_target_under_egomotion(
                res_list, n_cases=n_cases, seed=int(seed) + 303
            ),
            "cross_resolution": run_cross_resolution_trials(
                res_list, seed=int(seed) + 404
            ),
        },
    }


def format_markdown_report(report: dict) -> str:
    sections = report["sections"]
    btn = sections["button_grounding"]
    pan = sections["ego_pan_rejection"]
    mov = sections["moving_target"]
    cross = sections["cross_resolution"]

    lines = [
        str(report.get("disclaimer", DISCLAIMER)),
        "",
        f"# {report.get('benchmark_name', BENCHMARK_NAME)} 对照报告",
        "",
        f"随机种子：`{report.get('seed')}`；分辨率数：`{len(report.get('resolutions', []))}`。",
        "",
        "## 1. 按钮几何命中与间隙误触对比",
        "",
        "| 指标 | naive 强制最近吸附 | NeuroCU 精确几何命中 |",
        "|---|---|---|",
        f"| 框内目标按钮命中率 | {btn['naive_in_target_hit_rate']} | {btn['neurocu_in_target_hit_rate']} |",
        f"| 间隙诱饵误触率 | {btn['naive_gap_false_trigger_rate']} | {btn['neurocu_gap_false_trigger_rate']} |",
        f"| 间隙正确拒识率 | {round(1.0 - btn['naive_gap_false_trigger_rate'], 4)} | {btn['neurocu_gap_abstain_rate']} |",
        "",
        "## 2. 纯镜头平移未补偿 vs 自运动补偿差分",
        "",
        "| 指标 | 数值 |",
        "|---|---|",
        f"| 未补偿朴素差分平均 changed_ratio | {pan['naive_mean_changed_ratio']} |",
        f"| 自运动补偿后平均 changed_ratio | {pan['compensated_mean_changed_ratio']} |",
        f"| 补偿降低倍数（naive / max(comp, 1e-6)） | {pan['compensation_reduction_factor']} |",
        f"| 位移估计精确恢复率（误差 ≤ 1px） | {pan['shift_recovery_rate']} |",
        "",
        "## 3. 镜头滚动下运动目标定位对比",
        "",
        "| 策略 | 平均欧氏定位误差 (px) | 目标命中率 |",
        "|---|---|---|",
        f"| naive 未补偿最大差分块 | {mov['naive_mean_error_px']} | {mov['naive_hit_rate']} |",
        f"| NeuroCU 自运动补偿最大残余块 | {mov['neurocu_mean_error_px']} | {mov['neurocu_hit_rate']} |",
        "",
        "## 4. 各分辨率分项表现",
        "",
        "| 分辨率 | 框内命中率 | 间隙误触率 | 纯平移未补偿比 | 纯平移补偿残余比 | 运动目标命中率 |",
        "|---|---|---|---|---|---|",
    ]
    for row in cross["per_resolution"]:
        lines.append(
            f"| {row['width']}×{row['height']} "
            f"| {row['neurocu_in_target_hit_rate']} "
            f"| {row['neurocu_gap_false_trigger_rate']} "
            f"| {row['pan_naive_changed_ratio']} "
            f"| {row['pan_compensated_changed_ratio']} "
            f"| {row['moving_target_hit_rate']} |"
        )
    lines.extend(
        [
            "",
            "差分一致性口径：纯平移使用无独立目标且 HUD 固定的渲染帧，两帧 HUD 逐像素一致；",
            "运动目标差分同样在固定 HUD 口径下计算，补偿侧屏蔽 HUD 行并映射回新帧屏幕坐标。",
            "成功率 100% 说明：间隙诱饵均经精确几何命中函数预先确认位于按钮框外，几何策略按定义拒识，",
            "故几何拒识率为 1 属于确定性规则结果而非统计泛化保证。",
            "补偿残余比四舍五入为 0.0 时，降低倍数按契约 1e-6 下限计算，仅作差分假变化消除的参考。",
            "合成靶场纹理与运动幅度有限，结果不外推为真实商业游戏或第三方榜单表现。",
        ]
    )
    return "\n".join(lines)


def _strip_extended_prefix(path: Path) -> Path:
    """剥离 Windows 扩展长度/UNC 路径前缀，供仓库内落盘闸规范化比较。"""
    text = str(path)
    if text.startswith("\\\\?\\UNC\\"):
        return Path("\\\\" + text[len("\\\\?\\UNC\\") :])
    if text.startswith("\\\\?\\"):
        return Path(text[len("\\\\?\\") :])
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=DISCLAIMER)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args(argv)

    target: Path | None = None
    repo_root = _strip_extended_prefix(Path(__file__).resolve().parents[2])
    if args.json_out:
        target = _strip_extended_prefix(Path(args.json_out).expanduser().resolve())
        if target.is_relative_to(repo_root):
            raise ValueError(f"拒绝向源码仓库内写入 benchmark 产物: {target}")
        if target.exists() and target.is_file() and target.stat().st_nlink > 1:
            raise ValueError(f"拒绝写入仓库文件的多重硬链接别名: {target}")

    report = run_all_benchmarks(seed=args.seed, quick=bool(args.quick))
    print(format_markdown_report(report))

    if target is not None:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    main()
