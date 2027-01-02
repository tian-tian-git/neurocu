# -*- coding: utf-8 -*-
"""KC64 `neurocu.bio_trajectory` 单元测试（纯标准库 + pytest，零外部副作用）。"""
from __future__ import annotations

import dataclasses
import inspect
import math
import random
import time

import pytest

from neurocu.bio_trajectory import (
    TrajectoryConfig,
    TrajectoryResult,
    movement_duration_s,
    resample,
    sample_trajectory,
)


def _proj_along(result: TrajectoryResult) -> list[float]:
    sx, sy = result.points[0]
    gx, gy = result.points[-1]
    dx, dy = gx - sx, gy - sy
    length = math.hypot(dx, dy)
    ux, uy = dx / length, dy / length
    return [(x - sx) * ux + (y - sy) * uy for x, y in result.points]


def _interp_at(result: TrajectoryResult, t: float) -> tuple[float, float]:
    ts, ps = result.timestamps_s, result.points
    if t <= ts[0]:
        return ps[0]
    if t >= ts[-1]:
        return ps[-1]
    lo, hi = 0, len(ts) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if ts[mid] <= t:
            lo = mid
        else:
            hi = mid
    alpha = (t - ts[lo]) / (ts[hi] - ts[lo]) if ts[hi] > ts[lo] else 0.0
    return (
        ps[lo][0] + alpha * (ps[hi][0] - ps[lo][0]),
        ps[lo][1] + alpha * (ps[hi][1] - ps[lo][1]),
    )


# ---------------------------------------------------------------------------
# 1. TrajectoryConfig.validate 合法与非法边界
# ---------------------------------------------------------------------------


def test_config_defaults_valid_and_exact():
    cfg = TrajectoryConfig()
    cfg.validate()
    assert cfg.a_s == 0.05
    assert cfg.b_s_per_bit == 0.085
    assert cfg.min_duration_s == 0.08
    assert cfg.max_duration_s == 2.5
    assert cfg.peak_u == 0.4
    assert cfg.sigma == 0.45
    assert cfg.tremor_px == 0.35
    assert cfg.tremor_hz == 10.0
    assert cfg.tremor_harmonic2_ratio == 0.3
    assert cfg.overshoot_prob == 0.0
    assert cfg.overshoot_ratio == 0.06
    assert cfg.overshoot_peak_s == 0.82
    assert cfg.dt_s == pytest.approx(1.0 / 240.0)
    assert cfg.table_samples == 2048


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"a_s": 0.0},
        {"b_s_per_bit": 1e-6},
        {"min_duration_s": 0.01, "max_duration_s": 0.01},
        {"min_duration_s": 0.5, "max_duration_s": 0.5},
        {"peak_u": 0.01},
        {"peak_u": 0.99},
        {"sigma": 0.05},
        {"sigma": 2.0},
        {"tremor_px": 0.0},
        {"tremor_hz": 1.0},
        {"tremor_hz": 30.0},
        {"tremor_harmonic2_ratio": 0.0},
        {"tremor_harmonic2_ratio": 1.0},
        {"overshoot_prob": 1.0},
        {"overshoot_prob": 0.0},
        {"overshoot_ratio": 0.0},
        {"overshoot_ratio": 0.4999},
        {"overshoot_peak_s": 0.5},
        {"overshoot_peak_s": 0.95},
        {"dt_s": 0.1},
        {"dt_s": 1e-4},
        {"table_samples": 64},
        {"table_samples": 8192},
    ],
)
def test_config_valid_boundaries(overrides):
    TrajectoryConfig(**overrides).validate()


_FIELD_BOUNDS = {
    "a_s": [0.0],
    "b_s_per_bit": [1e-4, 5.0],
    "min_duration_s": [1e-3, 0.1],
    "max_duration_s": [0.1, 3.0],
    "peak_u": [0.1, 0.9],
    "sigma": [0.05, 0.5, 2.0],
    "tremor_px": [0.0, 2.0],
    "tremor_hz": [1.0, 10.0, 30.0],
    "tremor_harmonic2_ratio": [0.0, 0.5, 1.0],
    "overshoot_prob": [0.0, 0.5, 1.0],
    "overshoot_ratio": [0.0, 0.06, 0.4],
    "overshoot_peak_s": [0.5, 0.82, 0.95],
    "dt_s": [0.004, 0.05, 0.1],
}

# 每字段非法值集合（非有限值、0、负数、越界、类型错误等）
_INVALID_CASES = []
for _field in _FIELD_BOUNDS:
    for _bad in (float("nan"), float("inf"), float("-inf"), "not-a-number", None):
        _INVALID_CASES.append((_field, _bad))
_INVALID_CASES += [
    ("a_s", -1e-9),
    ("a_s", -5.0),
    ("b_s_per_bit", 0.0),
    ("b_s_per_bit", -0.01),
    ("min_duration_s", 0.0),
    ("min_duration_s", -0.05),
    ("min_duration_s", 0.2),  # min > max (max=0.1)
    ("max_duration_s", 0.0),
    ("max_duration_s", -1.0),
    ("max_duration_s", 0.01),  # max < min (min=0.1)
    ("peak_u", 0.0),
    ("peak_u", 1.0),
    ("peak_u", -0.2),
    ("peak_u", 1.2),
    ("sigma", 0.049),
    ("sigma", 0.0),
    ("sigma", -0.5),
    ("sigma", 2.001),
    ("tremor_px", -0.01),
    ("tremor_hz", 0.0),
    ("tremor_hz", 0.99),
    ("tremor_hz", 30.01),
    ("tremor_hz", -5.0),
    ("tremor_harmonic2_ratio", -0.01),
    ("tremor_harmonic2_ratio", 1.01),
    ("overshoot_prob", -0.01),
    ("overshoot_prob", 1.01),
    ("overshoot_ratio", -0.01),
    ("overshoot_ratio", 0.5),
    ("overshoot_ratio", 1.0),
    ("overshoot_peak_s", 0.49),
    ("overshoot_peak_s", 0.951),
    ("overshoot_peak_s", 0.0),
    ("overshoot_peak_s", 1.0),
    ("dt_s", 0.0),
    ("dt_s", -0.001),
    ("dt_s", 0.1001),
    ("dt_s", 1.0),
    ("table_samples", 63),
    ("table_samples", 0),
    ("table_samples", -64),
    ("table_samples", True),
    ("table_samples", False),
    ("table_samples", 64.0),
    ("table_samples", 128.5),
    ("table_samples", "2048"),
]


@pytest.mark.parametrize("field,value", _INVALID_CASES, ids=[f"{f}={v!r}" for f, v in _INVALID_CASES])
def test_config_invalid_values_raise_valueerror_with_fieldname(field, value):
    kwargs = {"min_duration_s": 0.1, "max_duration_s": 0.1} if field in ("min_duration_s", "max_duration_s") else {}
    if field in ("min_duration_s", "max_duration_s"):
        # 避免覆盖测试目标字段
        kwargs[field] = value
    else:
        kwargs[field] = value
    cfg = TrajectoryConfig(**kwargs)
    with pytest.raises(ValueError) as exc_info:
        cfg.validate()
    assert field in str(exc_info.value)


@pytest.mark.parametrize("bad_min,bad_max", [(0.2, 0.1), (0.0, 0.1), (-0.1, 1.0)])
def test_config_min_max_pair_invalid(bad_min, bad_max):
    with pytest.raises(ValueError):
        TrajectoryConfig(min_duration_s=bad_min, max_duration_s=bad_max).validate()


def test_config_frozen_immutable():
    cfg = TrajectoryConfig()
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.tremor_px = 1.0  # type: ignore[misc]


# ---------------------------------------------------------------------------
# 2. movement_duration_s Fitts 定律
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("width", [2.0, 10.0, 50.0, 200.0])
def test_duration_distance_monotonic(width):
    ds = [0.0, 1.0, 10.0, 50.0, 150.0, 400.0, 1000.0, 3000.0]
    ts = [movement_duration_s(d, width) for d in ds]
    for a, b in zip(ts, ts[1:]):
        assert b >= a


@pytest.mark.parametrize("distance", [10.0, 80.0, 250.0, 900.0])
def test_duration_width_monotonic(distance):
    ws = [1.0, 5.0, 20.0, 80.0, 300.0]
    ts = [movement_duration_s(distance, w) for w in ws]
    for a, b in zip(ts, ts[1:]):
        assert b <= a


@pytest.mark.parametrize("width", [1.0, 15.0, 100.0])
def test_duration_zero_distance_returns_min(width):
    cfg = TrajectoryConfig(min_duration_s=0.123)
    assert movement_duration_s(0.0, width, cfg) == 0.123


def test_duration_fitts_formula_and_clamping():
    cfg = TrajectoryConfig()
    t = movement_duration_s(200.0, 20.0, cfg)
    expected = cfg.a_s + cfg.b_s_per_bit * math.log2(200.0 / 20.0 + 1.0)
    assert t == pytest.approx(expected)
    assert movement_duration_s(1e-6, 100.0, cfg) == cfg.min_duration_s
    assert movement_duration_s(1e9, 0.5, cfg) == cfg.max_duration_s
    assert isinstance(t, float)


@pytest.mark.parametrize("bad_d", [-1.0, -1e-9, float("nan"), float("inf"), float("-inf")])
def test_duration_invalid_distance(bad_d):
    with pytest.raises(ValueError):
        movement_duration_s(bad_d, 10.0)


@pytest.mark.parametrize("bad_w", [0.0, -1.0, -0.5, float("nan"), float("inf"), float("-inf")])
def test_duration_invalid_width(bad_w):
    with pytest.raises(ValueError):
        movement_duration_s(100.0, bad_w)


def test_duration_invalid_config_rejected():
    with pytest.raises(ValueError):
        movement_duration_s(100.0, 10.0, TrajectoryConfig(b_s_per_bit=0.0))


# ---------------------------------------------------------------------------
# 3. 首末点精确、时间戳与点数契约
# ---------------------------------------------------------------------------

_ENDPOINT_CASES = [
    ((0.0, 0.0), (300.0, 200.0)),
    ((-450.5, -120.25), (230.75, -880.125)),
    ((123.456789012, -987.654321098), (-555.123456789, 432.987654321)),
    ((1e7, -1e7), (1e7 + 777.5, -1e7 + 333.25)),
    ((-1e7, 1e7), (-1e7 - 2500.0, 1e7 - 1500.0)),
    ((500.0, 500.0), (10.0, 20.0)),
    ((0.0, 0.0), (0.0, 640.0)),
    ((0.0, 0.0), (-640.0, 0.0)),
    ((1920.0, 1080.0), (0.0, 0.0)),
    ((10.0, 10.0), (10.001, 10.002)),
]


@pytest.mark.parametrize("start,goal", _ENDPOINT_CASES)
def test_endpoints_exact_and_timestamps_strict(start, goal):
    res = sample_trajectory(start, goal, width=18.0, seed=11)
    assert res.points[0] == (float(start[0]), float(start[1]))
    assert res.points[-1] == (float(goal[0]), float(goal[1]))
    assert len(res.points) == len(res.timestamps_s)
    assert len(res.points) >= 3
    assert res.timestamps_s[0] == 0.0
    assert res.timestamps_s[-1] == res.duration_s
    for i in range(len(res.timestamps_s) - 1):
        assert res.timestamps_s[i + 1] > res.timestamps_s[i]
    expected_n = max(2, int(math.ceil(res.duration_s / TrajectoryConfig().dt_s))) + 1
    assert len(res.points) == expected_n


@pytest.mark.parametrize("dt_s", [0.1, 0.05, 1.0 / 60.0, 1.0 / 240.0, 0.002])
def test_point_count_formula_custom_dt(dt_s):
    cfg = TrajectoryConfig(dt_s=dt_s)
    res = sample_trajectory((0.0, 0.0), (800.0, 300.0), 25.0, cfg)
    assert len(res.points) == max(2, int(math.ceil(res.duration_s / dt_s))) + 1
    assert len(res.points) >= 2


@pytest.mark.parametrize("width", [5.0, 20.0, 120.0])
def test_fitts_id_and_duration_consistent(width):
    start, goal = (12.0, 34.0), (412.0, 434.0)
    res = sample_trajectory(start, goal, width=width)
    d = math.hypot(goal[0] - start[0], goal[1] - start[1])
    assert res.fitts_id_bits == pytest.approx(math.log2(d / width + 1.0))
    assert res.duration_s == pytest.approx(movement_duration_s(d, width))
    assert res.mean_speed == pytest.approx(d / res.duration_s)


# ---------------------------------------------------------------------------
# 4. 默认无过冲单调性与微颤行为
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tremor_px", [0.0, 0.35, 1.2])
@pytest.mark.parametrize(
    "start,goal",
    [
        ((0.0, 0.0), (500.0, 0.0)),
        ((0.0, 0.0), (300.0, 400.0)),
        ((500.0, 500.0), (-100.0, 100.0)),
        ((0.0, 0.0), (0.0, -350.0)),
    ],
)
def test_default_no_overshoot_projection_monotonic(start, goal, tremor_px):
    cfg = TrajectoryConfig(tremor_px=tremor_px, overshoot_prob=0.0)
    res = sample_trajectory(start, goal, 30.0, cfg, seed=99)
    assert res.overshoot_occurred is False
    assert res.submovement_count == 1
    projs = _proj_along(res)
    total = projs[-1]
    for p in projs:
        assert -1e-6 <= p <= total + 1e-6
    for a, b in zip(projs, projs[1:]):
        assert b >= a - 1e-9
    assert projs[-1] == pytest.approx(math.hypot(goal[0] - start[0], goal[1] - start[1]))


def test_tremor_disabled_straight_line():
    cfg = TrajectoryConfig(tremor_px=0.0)
    res = sample_trajectory((10.0, 20.0), (410.0, 320.0), 20.0, cfg, seed=5)
    for x, y in res.points:
        # 共线校验：叉积接近 0
        cross = (x - 10.0) * 300.0 - (y - 20.0) * 400.0
        assert abs(cross) < 1e-8


def test_tremor_orthogonal_and_bounded():
    cfg = TrajectoryConfig(tremor_px=0.8)
    start, goal = (0.0, 0.0), (600.0, 0.0)
    res = sample_trajectory(start, goal, 20.0, cfg, seed=13)
    ys = [y for _, y in res.points]
    assert max(abs(y) for y in ys) > 0.05  # 中间确有微颤
    assert max(abs(y) for y in ys) <= 0.8 + 1e-9
    assert res.points[0] == (0.0, 0.0)
    assert res.points[-1] == (600.0, 0.0)


# ---------------------------------------------------------------------------
# 5. seed 可复现性与全局随机状态隔离
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cfg",
    [
        TrajectoryConfig(),
        TrajectoryConfig(overshoot_prob=0.5),
        TrajectoryConfig(overshoot_prob=1.0, tremor_px=0.6),
        TrajectoryConfig(tremor_px=0.0),
    ],
)
def test_seed_reproducible(cfg):
    r1 = sample_trajectory((10.0, 20.0), (610.0, 420.0), 25.0, cfg, seed=2024)
    r2 = sample_trajectory((10.0, 20.0), (610.0, 420.0), 25.0, cfg, seed=2024)
    assert r1 == r2
    assert r1.points == r2.points
    assert r1.timestamps_s == r2.timestamps_s


@pytest.mark.parametrize("cfg", [TrajectoryConfig(), TrajectoryConfig(overshoot_prob=0.7)])
def test_different_seeds_middle_differs_endpoints_equal(cfg):
    start, goal = (50.0, 60.0), (450.0, 360.0)
    a = sample_trajectory(start, goal, 25.0, cfg, seed=1)
    b = sample_trajectory(start, goal, 25.0, cfg, seed=2)
    assert a.points[0] == b.points[0] == start
    assert a.points[-1] == b.points[-1] == goal
    assert a.points[1:-1] != b.points[1:-1]


@pytest.mark.parametrize("overshoot_prob", [0.0, 0.6, 1.0])
def test_global_random_state_not_polluted(overshoot_prob):
    random.seed(777)
    before = random.getstate()
    cfg = TrajectoryConfig(overshoot_prob=overshoot_prob)
    res = sample_trajectory((0.0, 0.0), (300.0, 150.0), 20.0, cfg, seed=None)
    resample(res, 1.0 / 60.0)
    after = random.getstate()
    assert before == after
    movement_duration_s(100.0, 20.0)
    assert random.getstate() == before


def test_sample_does_not_mutate_config_or_inputs():
    cfg = TrajectoryConfig(overshoot_prob=0.5)
    snapshot = dataclasses.asdict(cfg)
    start = [10.0, 20.0]
    goal = [310.0, 220.0]
    sample_trajectory(start, goal, 20.0, cfg, seed=42)  # type: ignore[arg-type]
    assert dataclasses.asdict(cfg) == snapshot
    assert start == [10.0, 20.0] and goal == [310.0, 220.0]


# ---------------------------------------------------------------------------
# 6. 微过冲与二次瞄准
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "ratio,peak_s,seed",
    [
        (0.06, 0.82, 1),
        (0.06, 0.82, 2),
        (0.12, 0.78, 3),
        (0.03, 0.85, 4),
        (0.2, 0.6, 5),
        (0.08, 0.95, 6),
    ],
)
def test_overshoot_prob_one_behavior(ratio, peak_s, seed):
    cfg = TrajectoryConfig(overshoot_prob=1.0, overshoot_ratio=ratio, overshoot_peak_s=peak_s, tremor_px=0.0)
    start, goal = (0.0, 0.0), (500.0, 0.0)
    res = sample_trajectory(start, goal, 30.0, cfg, seed=seed)
    assert res.overshoot_occurred is True
    assert res.submovement_count == 2
    projs = _proj_along(res)
    assert max(projs) > 500.0 + 0.4 * ratio * 500.0
    assert max(projs) <= 500.0 * (1.0 + ratio) + 1e-6
    assert res.points[-1] == (500.0, 0.0)
    # 末端回拉段确实存在（峰值后回到终点）
    imax = max(range(len(projs)), key=lambda i: projs[i])
    assert imax < len(projs) - 1
    assert projs[-2] <= projs[imax]
    assert projs[-1] == pytest.approx(500.0)


@pytest.mark.parametrize("seed", [0, 1, 2, 42, 12345])
def test_overshoot_prob_zero_never_overshoots(seed):
    cfg = TrajectoryConfig(overshoot_prob=0.0, overshoot_ratio=0.4)
    res = sample_trajectory((0.0, 0.0), (200.0, 0.0), 10.0, cfg, seed=seed)
    assert res.overshoot_occurred is False
    assert res.submovement_count == 1
    assert max(_proj_along(res)) <= 200.0 + 1e-9


def test_overshoot_prob_half_both_outcomes():
    cfg = TrajectoryConfig(overshoot_prob=0.5)
    flags = {
        sample_trajectory((0.0, 0.0), (300.0, 0.0), 20.0, cfg, seed=s).overshoot_occurred
        for s in range(40)
    }
    assert flags == {True, False}


def test_overshoot_no_velocity_step():
    cfg = TrajectoryConfig(overshoot_prob=1.0, tremor_px=0.0)
    res = sample_trajectory((0.0, 0.0), (400.0, 0.0), 25.0, cfg, seed=7)
    vels = [
        (res.points[i + 1][0] - res.points[i][0]) / (res.timestamps_s[i + 1] - res.timestamps_s[i])
        for i in range(len(res.points) - 1)
    ]
    # 相邻时间步速度变化有界，不存在从一个有限速度瞬间跳到另一速度的阶跃
    max_jump = max(abs(b - a) for a, b in zip(vels, vels[1:]))
    assert max_jump < 0.08 * res.peak_speed

    # C1 连续性：直接对连续位置进度函数 g(s) 检验节点左右导数随步长缩小而收敛一致
    from neurocu.bio_trajectory import _make_progress_fn

    g = _make_progress_fn(cfg, True)
    for knot_s in (0.45, cfg.overshoot_peak_s):
        for h in (1e-3, 1e-4):
            dl = (g(knot_s) - g(knot_s - h)) / h
            dr = (g(knot_s + h) - g(knot_s)) / h
            assert abs(dl - dr) / res.duration_s < 0.01 * res.peak_speed


# ---------------------------------------------------------------------------
# 7. 零长度位移 D == 0
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("start", [(0.0, 0.0), (-123.456, 789.012), (1e7, -1e7), (3.3, -4.4)])
@pytest.mark.parametrize("overshoot_prob", [0.0, 1.0])
def test_zero_distance_all_points_equal_start(start, overshoot_prob):
    cfg = TrajectoryConfig(overshoot_prob=overshoot_prob, tremor_px=2.0)
    res = sample_trajectory(start, start, 15.0, cfg, seed=8)
    assert len(res.points) >= 2
    for pt in res.points:
        assert pt == (float(start[0]), float(start[1]))
    assert res.path_length == 0.0
    assert res.fitts_id_bits == 0.0
    assert res.peak_speed == 0.0
    assert res.mean_speed == 0.0
    assert res.overshoot_occurred is False
    assert res.submovement_count == 1
    assert res.duration_s == cfg.min_duration_s
    assert math.isfinite(res.peak_speed) and math.isfinite(res.mean_speed)


# ---------------------------------------------------------------------------
# 8. resample 重采样
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "start,goal,cfg",
    [
        ((0.0, 0.0), (600.0, 200.0), TrajectoryConfig()),
        ((500.0, 300.0), (100.0, -200.0), TrajectoryConfig()),
        ((0.0, 0.0), (900.0, 0.0), TrajectoryConfig(tremor_px=0.0)),
        ((0.0, 0.0), (450.0, 450.0), TrajectoryConfig(overshoot_prob=1.0)),
        ((100.0, 100.0), (120.0, 140.0), TrajectoryConfig()),
    ],
)
@pytest.mark.parametrize("target_dt", [1.0 / 60.0, 1.0 / 120.0, 1.0 / 240.0])
def test_resample_aligned_positions_close(start, goal, cfg, target_dt):
    base = sample_trajectory(start, goal, 30.0, cfg, seed=21)
    rs = resample(base, target_dt)
    for t in rs.timestamps_s:
        p_expected = _interp_at(base, t)
        p_actual = rs.points[rs.timestamps_s.index(t)]
        err = math.hypot(p_expected[0] - p_actual[0], p_expected[1] - p_actual[1])
        assert err < 1e-9
    # 60Hz 与 240Hz 互采样在共同对齐时间点上位置差 < 1.5px
    r60 = resample(base, 1.0 / 60.0)
    r240 = resample(base, 1.0 / 240.0)
    for i, t in enumerate(r60.timestamps_s):
        p240 = _interp_at(r240, t)
        err = math.hypot(p240[0] - r60.points[i][0], p240[1] - r60.points[i][1])
        assert err < 1.5
    assert rs.points[0] == base.points[0]
    assert rs.points[-1] == base.points[-1]


@pytest.mark.parametrize("bad_dt", [0.0, -0.0, -1.0 / 60.0, float("nan"), float("inf"), float("-inf"), "x"])
def test_resample_invalid_dt_raises(bad_dt):
    base = sample_trajectory((0.0, 0.0), (200.0, 100.0), 20.0)
    with pytest.raises(ValueError):
        resample(base, bad_dt)  # type: ignore[arg-type]


@pytest.mark.parametrize("factor", [1.0, 1.5, 10.0])
def test_resample_target_dt_ge_duration_returns_two_points(factor):
    base = sample_trajectory((5.0, 6.0), (305.0, 206.0), 20.0)
    rs = resample(base, base.duration_s * factor)
    assert len(rs.points) == 2
    assert len(rs.timestamps_s) == 2
    assert rs.timestamps_s[0] == 0.0
    assert rs.timestamps_s[-1] == base.duration_s
    assert rs.timestamps_s[1] > rs.timestamps_s[0]
    assert rs.points[0] == base.points[0]
    assert rs.points[-1] == base.points[-1]


def test_resample_monotonic_timestamps_and_metadata_preserved():
    base = sample_trajectory((10.0, 10.0), (510.0, 310.0), 22.0, TrajectoryConfig(overshoot_prob=1.0), seed=4)
    rs = resample(base, 1.0 / 120.0)
    assert rs.duration_s == base.duration_s
    assert rs.fitts_id_bits == base.fitts_id_bits
    assert rs.submovement_count == base.submovement_count
    assert rs.overshoot_occurred == base.overshoot_occurred
    assert rs.timestamps_s[0] == 0.0
    assert rs.timestamps_s[-1] == base.duration_s
    for i in range(len(rs.timestamps_s) - 1):
        assert rs.timestamps_s[i + 1] > rs.timestamps_s[i]
    # 相邻点距离之和与 path_length 一致
    s = sum(
        math.hypot(rs.points[i + 1][0] - rs.points[i][0], rs.points[i + 1][1] - rs.points[i][1])
        for i in range(len(rs.points) - 1)
    )
    assert rs.path_length == pytest.approx(s)
    assert rs.peak_speed > 0.0
    assert rs.mean_speed == pytest.approx(math.hypot(500.0, 300.0) / base.duration_s)


# ---------------------------------------------------------------------------
# 9. 峰值速度位置与非对称加减速
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "peak_u,dist,width",
    [
        (0.4, 400.0, 25.0),
        (0.4, 150.0, 15.0),
        (0.4, 1000.0, 50.0),
        (0.35, 600.0, 30.0),
        (0.45, 600.0, 30.0),
    ],
)
def test_peak_speed_location_in_first_half_near_peak_u(peak_u, dist, width):
    cfg = TrajectoryConfig(peak_u=peak_u, tremor_px=0.0, overshoot_prob=0.0)
    res = sample_trajectory((0.0, 0.0), (dist, 0.0), width, cfg, seed=3)
    speeds = [
        (res.points[i + 1][0] - res.points[i][0]) / (res.timestamps_s[i + 1] - res.timestamps_s[i])
        for i in range(len(res.points) - 1)
    ]
    imax = max(range(len(speeds)), key=lambda i: speeds[i])
    s_peak_actual = res.timestamps_s[imax] / res.duration_s
    assert s_peak_actual < 0.5
    assert abs(s_peak_actual - peak_u) < 0.08
    assert res.peak_speed == pytest.approx(max(speeds), rel=1e-3)
    assert res.peak_speed > res.mean_speed * 1.3
    # 非对称性：收速段平均减速度绝对值小于加速段平均加速度（慢收速）
    rise_time = res.timestamps_s[imax + 1]
    fall_time = res.duration_s - rise_time
    assert fall_time > rise_time


# ---------------------------------------------------------------------------
# 10. 性能测试与公开契约签名
# ---------------------------------------------------------------------------


def test_performance_200_trajectories_under_1s():
    t0 = time.perf_counter()
    for i in range(200):
        sample_trajectory((100.0, 200.0), (600.0 + (i % 50), 700.0 - (i % 40)), 35.0, seed=i)
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.0, f"200 trajectories took {elapsed:.4f}s >= 1.0s"


def test_public_signatures_contract():
    sig_m = inspect.signature(movement_duration_s)
    assert list(sig_m.parameters) == ["distance", "width", "config"]
    sig_s = inspect.signature(sample_trajectory)
    assert list(sig_s.parameters) == ["start", "goal", "width", "config", "seed"]
    assert sig_s.parameters["config"].default is None
    assert sig_s.parameters["seed"].default is None
    sig_r = inspect.signature(resample)
    assert list(sig_r.parameters) == ["result", "target_dt_s"]
    fields = [f.name for f in dataclasses.fields(TrajectoryResult)]
    assert fields == [
        "points",
        "timestamps_s",
        "duration_s",
        "peak_speed",
        "mean_speed",
        "fitts_id_bits",
        "submovement_count",
        "overshoot_occurred",
        "path_length",
    ]
