# -*- coding: utf-8 -*-
"""NeuroCU 仿生手眼运动轨迹生成模块（`bio_trajectory`，纯计算，零系统 API 调用）。

本模块只输出时间-位置轨迹点序列，绝不执行任何真实鼠标键盘操作、不访问任何硬件或
系统接口（实际执行交给下游驱动层）。跨平台、跨分辨率、游戏与普通桌面软件通用。

仿生四级运动生成机制（NeuroCU 运动皮层-小脑-视觉反馈主线）：
1. **大脑皮层目标规划（Fitts 定律，Shannon 形式）**：
   目标索引 `ID = log2(D / W + 1)`，运动时长 `T = a_s + b_s_per_bit * ID`，
   并截断到 `[min_duration_s, max_duration_s]`。距离越远、目标越窄，规划耗时越长。
2. **小脑与脊髓运动程序（Sigma-Lognormal 思想的主冲程速度剖面）**：
   以 lognormal 概率密度形状 `f(u) ∝ exp(-(ln(u) - mu)^2 / (2*sigma^2)) / u` 采样，
   其中 `mu = ln(peak_u) + sigma^2` 使速度峰值精确落在 `peak_u`（默认 0.4，即约 40%
   时长处），模拟人体「快速爆发启动 + 缓慢精细收速」的非对称钟形速度曲线；再用
   累积梯形积分并端点归一化得到严格单调不减的位置进度函数 `p(s)`（`p(0)=0, p(1)=1`）。
3. **视觉反馈末端修正（可选微过冲 + 回拉二次瞄准，Plamondon 子运动叠加）**：
   默认 `overshoot_prob=0.0` 时无过冲（单子运动 `submovement_count=1`）。开启后按
   独立 `random.Random(seed)` 以概率决定是否触发一次微过冲子运动：主冲程末段在
   `overshoot_peak_s` 平滑达峰 `1 + overshoot_ratio`，随后以三次 Hermite 曲线无速度
   阶跃地精确回拉收敛到 `1.0`，形成二次瞄准双子运动（`submovement_count=2`）。
4. **生理性微颤（physiological tremor）**：
   沿运动主方向的正交法向叠加基频（默认 10 Hz，可在 1–30 Hz 配置）与二次谐波合成微颤，
   乘以端点归零包络 `sin(pi*s)^2`，保证起点与终点不受微颤影响严格精确；零长度位移
   （`D=0`）时位移向量与法向均无意义，微颤自然为 0，所有点精确等于 `start`。
"""

from __future__ import annotations

import math
import random
from bisect import bisect_right
from dataclasses import dataclass
from typing import Optional

__all__ = [
    "TrajectoryConfig",
    "TrajectoryResult",
    "movement_duration_s",
    "sample_trajectory",
    "resample",
]

_MAX_POINTS = 100_000


@dataclass(frozen=True)
class TrajectoryConfig:
    """仿生轨迹生成配置（不可变；所有参数在 `validate()` 中做范围与有限性校验）。

    - `a_s`, `b_s_per_bit`：Fitts 定律 Shannon 形式的截距（>=0，秒）与斜率（>0，秒/bit）。
    - `min_duration_s`, `max_duration_s`：运动时长上下限，`0 < min <= max`。
    - `peak_u`：主冲程速度峰值所在的归一化时间位置，`0 < peak_u < 1`（默认 0.4）。
    - `sigma`：lognormal 速度剖面宽度参数，`0.05 <= sigma <= 2.0`（越大收速尾越长）。
    - `tremor_px`：生理性微颤幅度（像素，>=0，0 表示关闭）。
    - `tremor_hz`：微颤基频（Hz，`1.0 <= tremor_hz <= 30.0`，生理典型 8–12 Hz）。
    - `tremor_harmonic2_ratio`：二次谐波相对幅度，`0.0 <= ratio <= 1.0`。
    - `overshoot_prob`：触发视觉反馈微过冲的概率，`0.0 <= p <= 1.0`（默认 0 关闭）。
    - `overshoot_ratio`：过冲幅度比例，`0.0 <= ratio < 0.5`。
    - `overshoot_peak_s`：过冲峰值所在的归一化时间，`0.5 <= s <= 0.95`。
    - `dt_s`：采样时间间隔上限（秒），`0 < dt_s <= 0.1`。
    - `table_samples`：lognormal 速度剖面积分查找表分段数，整数且 `>= 64`（非 bool）。
    """

    a_s: float = 0.05
    b_s_per_bit: float = 0.085
    min_duration_s: float = 0.08
    max_duration_s: float = 2.5
    peak_u: float = 0.4
    sigma: float = 0.45
    tremor_px: float = 0.35
    tremor_hz: float = 10.0
    tremor_harmonic2_ratio: float = 0.3
    overshoot_prob: float = 0.0
    overshoot_ratio: float = 0.06
    overshoot_peak_s: float = 0.82
    dt_s: float = 1.0 / 240.0
    table_samples: int = 2048

    def validate(self) -> None:
        """校验全部数值字段的有限性与生理/数值范围，不合法抛带字段名的 `ValueError`。"""
        float_fields = (
            "a_s",
            "b_s_per_bit",
            "min_duration_s",
            "max_duration_s",
            "peak_u",
            "sigma",
            "tremor_px",
            "tremor_hz",
            "tremor_harmonic2_ratio",
            "overshoot_prob",
            "overshoot_ratio",
            "overshoot_peak_s",
            "dt_s",
            "table_samples",
        )
        for name in float_fields:
            value = getattr(self, name)
            try:
                finite = math.isfinite(value)
            except (TypeError, ValueError, OverflowError):
                finite = False
            if not finite:
                raise ValueError(f"TrajectoryConfig.{name} must be finite, got {value!r}")

        def _require(cond: bool, name: str, rule: str) -> None:
            if not cond:
                raise ValueError(f"TrajectoryConfig.{name} violates {rule}: got {getattr(self, name)!r}")

        _require(self.a_s >= 0.0, "a_s", "a_s >= 0")
        _require(self.b_s_per_bit > 0.0, "b_s_per_bit", "b_s_per_bit > 0")
        _require(
            0.0 < self.min_duration_s <= self.max_duration_s,
            "min_duration_s",
            "0 < min_duration_s <= max_duration_s",
        )
        _require(
            self.max_duration_s >= self.min_duration_s and self.max_duration_s > 0.0,
            "max_duration_s",
            "0 < min_duration_s <= max_duration_s",
        )
        _require(0.0 < self.peak_u < 1.0, "peak_u", "0 < peak_u < 1")
        _require(0.05 <= self.sigma <= 2.0, "sigma", "0.05 <= sigma <= 2.0")
        _require(self.tremor_px >= 0.0, "tremor_px", "tremor_px >= 0")
        _require(1.0 <= self.tremor_hz <= 30.0, "tremor_hz", "1.0 <= tremor_hz <= 30.0")
        _require(
            0.0 <= self.tremor_harmonic2_ratio <= 1.0,
            "tremor_harmonic2_ratio",
            "0.0 <= tremor_harmonic2_ratio <= 1.0",
        )
        _require(0.0 <= self.overshoot_prob <= 1.0, "overshoot_prob", "0.0 <= overshoot_prob <= 1.0")
        _require(0.0 <= self.overshoot_ratio < 0.5, "overshoot_ratio", "0.0 <= overshoot_ratio < 0.5")
        _require(0.5 <= self.overshoot_peak_s <= 0.95, "overshoot_peak_s", "0.5 <= overshoot_peak_s <= 0.95")
        _require(0.0 < self.dt_s <= 0.1, "dt_s", "0 < dt_s <= 0.1")
        if isinstance(self.table_samples, bool) or not isinstance(self.table_samples, int):
            raise ValueError(
                f"TrajectoryConfig.table_samples must be an integer (not bool), got {self.table_samples!r}"
            )
        if self.table_samples < 64:
            raise ValueError(
                f"TrajectoryConfig.table_samples must satisfy table_samples >= 64, got {self.table_samples!r}"
            )


@dataclass(frozen=True)
class TrajectoryResult:
    """一次仿生运动轨迹的计算结果（不可变）。

    - `points` / `timestamps_s`：等长的时间-位置序列，首末点与请求精确一致。
    - `duration_s`：Fitts 定律规划并经截断后的总时长（秒）。
    - `peak_speed`：相邻点距离 / 相邻时间差的最大值（像素/秒）。
    - `mean_speed`：首末直线距离 / `duration_s`（像素/秒）。
    - `fitts_id_bits`：目标难度指数 `log2(D/W + 1)`（bit）。
    - `submovement_count`：子运动个数，主冲程为 1，触发二次瞄准过冲时为 2。
    - `overshoot_occurred`：本次轨迹是否实际发生了微过冲。
    - `path_length`：相邻点欧氏距离之和（像素）。
    """

    points: tuple[tuple[float, float], ...]
    timestamps_s: tuple[float, ...]
    duration_s: float
    peak_speed: float
    mean_speed: float
    fitts_id_bits: float
    submovement_count: int
    overshoot_occurred: bool
    path_length: float


def _is_finite_number(value: float) -> bool:
    try:
        return math.isfinite(value)
    except (TypeError, ValueError, OverflowError):
        return False


def _resolve_config(config: Optional[TrajectoryConfig]) -> TrajectoryConfig:
    cfg = TrajectoryConfig() if config is None else config
    if not isinstance(cfg, TrajectoryConfig):
        raise ValueError(f"config must be a TrajectoryConfig or None, got {type(cfg).__name__}")
    cfg.validate()
    return cfg


def _fitts_id_bits(distance: float, width: float) -> float:
    if distance <= 0.0:
        return 0.0
    ratio = distance / width
    if math.isfinite(ratio):
        return math.log2(ratio + 1.0)
    return math.log2(distance) - math.log2(width)


def _bounded_interval_count(duration_s: float, step_s: float, label: str) -> int:
    raw_steps = duration_s / step_s
    if not math.isfinite(raw_steps) or raw_steps > _MAX_POINTS:
        raise ValueError(f"{label} requests too many trajectory points (limit {_MAX_POINTS})")
    steps = int(math.ceil(raw_steps))
    if steps >= _MAX_POINTS:
        raise ValueError(f"{label} requests too many trajectory points (limit {_MAX_POINTS})")
    return max(2, steps)


def _strict_timestamps(duration_s: float, intervals: int) -> tuple[float, ...]:
    raw = []
    for i in range(intervals):
        product = duration_s * i
        if math.isfinite(product):
            raw.append(product / intervals)
        else:
            raw.append(duration_s * (i / intervals))
    raw.append(duration_s)
    out = [raw[0]]
    for t in raw[1:]:
        if t > out[-1]:
            out.append(t)
    if out[-1] != duration_s:
        out[-1] = duration_s
    return tuple(out)


def movement_duration_s(
    distance: float,
    width: float,
    config: Optional[TrajectoryConfig] = None,
) -> float:
    """按大脑皮层 Fitts 定律（Shannon 形式）计算目标规划运动时长（秒）。

    `ID = log2(distance / width + 1)`，`T = a_s + b_s_per_bit * ID`，截断到
    `[min_duration_s, max_duration_s]`。`distance == 0` 时返回 `min_duration_s`。

    异常：`distance` 非有限或 `< 0`、`width` 非有限或 `<= 0`、配置非法时抛 `ValueError`。
    """
    cfg = _resolve_config(config)
    if not _is_finite_number(distance):
        raise ValueError(f"distance must be finite, got {distance!r}")
    if not _is_finite_number(width):
        raise ValueError(f"width must be finite, got {width!r}")
    if distance < 0:
        raise ValueError(f"distance must be >= 0, got {distance!r}")
    if width <= 0:
        raise ValueError(f"width must be > 0, got {width!r}")
    if distance == 0:
        return float(cfg.min_duration_s)
    fitts_id = _fitts_id_bits(distance, width)
    raw_t = cfg.a_s + cfg.b_s_per_bit * fitts_id
    return float(min(max(raw_t, cfg.min_duration_s), cfg.max_duration_s))


def _build_progress_table(cfg: TrajectoryConfig) -> list[float]:
    """采样 lognormal 速度密度并用累积梯形积分构造归一化位置进度表 `p(s)`（索引对应 s*N）。"""
    n = cfg.table_samples
    mu = math.log(cfg.peak_u) + cfg.sigma * cfg.sigma
    inv_two_sigma2 = 1.0 / (2.0 * cfg.sigma * cfg.sigma)
    eps = 1e-12

    speeds = []
    for k in range(n + 1):
        u = max(k / n, eps)
        speeds.append(math.exp(-((math.log(u) - mu) ** 2) * inv_two_sigma2) / u)

    cum = [0.0] * (n + 1)
    du = 1.0 / n
    for k in range(n):
        cum[k + 1] = cum[k] + 0.5 * (speeds[k] + speeds[k + 1]) * du
    total = cum[-1]
    if total <= 0.0 or not math.isfinite(total):
        raise ValueError("degenerate lognormal progress table (check peak_u and sigma)")
    return [c / total for c in cum]


def _make_progress_fn(cfg: TrajectoryConfig, overshoot: bool):
    """构造位置进度函数 `g(s)`：默认严格单调不减；开启过冲时叠加平滑二次瞄准修正段。"""
    table = _build_progress_table(cfg)
    n = cfg.table_samples

    def base_p(s: float) -> float:
        if s <= 0.0:
            return 0.0
        if s >= 1.0:
            return 1.0
        x = s * n
        idx = int(x)
        if idx >= n:
            return 1.0
        frac = x - idx
        return table[idx] + frac * (table[idx + 1] - table[idx])

    if not overshoot:
        return base_p

    s_peak = cfg.overshoot_peak_s
    s_join = min(0.45, s_peak - 0.15)
    y_join = base_p(s_join)
    y_peak = 1.0 + cfg.overshoot_ratio
    span1 = s_peak - s_join
    h = 1e-3
    lo, hi = max(0.0, s_join - h), min(1.0, s_join + h)
    slope_join = (base_p(hi) - base_p(lo)) / (hi - lo)
    # 限制 Hermite 起点切线以保证过冲上升段平滑单调，峰值处切线为 0 避免速度阶跃。
    m0 = min(max(0.0, slope_join), 2.4 * (y_peak - y_join) / span1)
    span2 = 1.0 - s_peak

    def progress(s: float) -> float:
        if s <= 0.0:
            return 0.0
        if s >= 1.0:
            return 1.0
        if s < s_join:
            return base_p(s)
        if s <= s_peak:
            t = (s - s_join) / span1
            t2, t3 = t * t, t * t * t
            h00 = 2.0 * t3 - 3.0 * t2 + 1.0
            h10 = t3 - 2.0 * t2 + t
            h01 = -2.0 * t3 + 3.0 * t2
            return h00 * y_join + h10 * (span1 * m0) + h01 * y_peak
        # 峰值 -> 1.0 的零端点切线三次 Hermite（等价 smoothstep），平滑回拉无超调无阶跃。
        t = (s - s_peak) / span2
        t2, t3 = t * t, t * t * t
        h00 = 2.0 * t3 - 3.0 * t2 + 1.0
        h01 = -2.0 * t3 + 3.0 * t2
        return h00 * y_peak + h01 * 1.0

    return progress


def _metrics(points, timestamps, duration_s):
    path_length = 0.0
    peak_speed = 0.0
    for i in range(len(points) - 1):
        dx = points[i + 1][0] - points[i][0]
        dy = points[i + 1][1] - points[i][1]
        step = math.hypot(dx, dy)
        path_length += step
        dt = timestamps[i + 1] - timestamps[i]
        if dt > 0.0:
            spd = step / dt
            if spd > peak_speed:
                peak_speed = spd
    sx, sy = points[0]
    ex, ey = points[-1]
    mean_speed = math.hypot(ex - sx, ey - sy) / duration_s if duration_s > 0.0 else 0.0
    return path_length, peak_speed, mean_speed


def sample_trajectory(
    start: tuple[float, float],
    goal: tuple[float, float],
    width: float,
    config: Optional[TrajectoryConfig] = None,
    seed: Optional[int] = None,
) -> TrajectoryResult:
    """生成一条完整的仿生手眼运动轨迹（纯计算函数，不触碰全局随机状态或系统 API）。

    流程对应四级神经机制：Fitts 定律规划时长 -> lognormal 主冲程 -> 可选视觉反馈过冲
    回拉 -> 正交法向端点归零生理微颤。随机性仅来自局部 `random.Random(seed)` 实例。

    首点强制精确等于 `(float(start[0]), float(start[1]))`，末点强制精确等于
    `(float(goal[0]), float(goal[1]))`；时间戳严格递增且末时间戳精确等于 `duration_s`。
    """
    cfg = _resolve_config(config)
    sx, sy = float(start[0]), float(start[1])
    gx, gy = float(goal[0]), float(goal[1])
    for label, v in (("start[0]", sx), ("start[1]", sy), ("goal[0]", gx), ("goal[1]", gy)):
        if not _is_finite_number(v):
            raise ValueError(f"{label} must be finite, got {v!r}")

    dx, dy = gx - sx, gy - sy
    dist = math.hypot(dx, dy)
    duration_s = movement_duration_s(dist, width, cfg)
    fitts_id = _fitts_id_bits(dist, width) if dist > 0.0 else 0.0

    intervals = _bounded_interval_count(duration_s, cfg.dt_s, "dt_s")
    timestamps = _strict_timestamps(duration_s, intervals)
    n = len(timestamps)

    if dist == 0.0:
        points = tuple((sx, sy) for _ in range(n))
        return TrajectoryResult(
            points=points,
            timestamps_s=timestamps,
            duration_s=duration_s,
            peak_speed=0.0,
            mean_speed=0.0,
            fitts_id_bits=0.0,
            submovement_count=1,
            overshoot_occurred=False,
            path_length=0.0,
        )

    rng = random.Random(seed)
    overshoot = bool(cfg.overshoot_prob > 0.0 and rng.random() < cfg.overshoot_prob)
    progress = _make_progress_fn(cfg, overshoot)

    # 生理微颤的初始相位逐次运动随机化（由独立 seed 派生），与运动起点不锁相。
    phase1 = rng.uniform(0.0, 2.0 * math.pi)
    phase2 = rng.uniform(0.0, 2.0 * math.pi)

    ex, ey = dx / dist, dy / dist
    nx, ny = -ey, ex
    two_pi_f = 2.0 * math.pi * cfg.tremor_hz
    harm = cfg.tremor_harmonic2_ratio
    inv_norm = 1.0 / (1.0 + harm) if harm > 0.0 else 1.0

    pts = []
    for i in range(n):
        t = timestamps[i]
        s = t / duration_s
        along = dist * progress(s)
        off = 0.0
        if cfg.tremor_px > 0.0:
            env = math.sin(math.pi * s) ** 2
            wave = math.sin(two_pi_f * t + phase1) + harm * math.sin(2.0 * two_pi_f * t + phase2)
            off = cfg.tremor_px * env * wave * inv_norm
        pts.append((sx + along * ex + off * nx, sy + along * ey + off * ny))

    pts[0] = (sx, sy)
    pts[-1] = (gx, gy)
    points = tuple(pts)
    path_length, peak_speed, mean_speed = _metrics(points, timestamps, duration_s)
    return TrajectoryResult(
        points=points,
        timestamps_s=timestamps,
        duration_s=duration_s,
        peak_speed=peak_speed,
        mean_speed=mean_speed,
        fitts_id_bits=fitts_id,
        submovement_count=2 if overshoot else 1,
        overshoot_occurred=overshoot,
        path_length=path_length,
    )


def resample(result: TrajectoryResult, target_dt_s: float) -> TrajectoryResult:
    """按给定采样间隔对已有轨迹做分段线性插值重采样（纯函数，返回新 `TrajectoryResult`）。

    时间戳从 `0.0` 开始严格递增，末时间戳精确等于 `result.duration_s`；首末位置精确
    保持原首末点。当 `target_dt_s >= result.duration_s` 时仅返回 `[首点, 末点]` 两点。
    其余元数据（如 `fitts_id_bits`、`submovement_count`、`overshoot_occurred`）保留自原结果。
    """
    if not _is_finite_number(target_dt_s) or target_dt_s <= 0:
        raise ValueError(f"target_dt_s must be finite and > 0, got {target_dt_s!r}")
    if not isinstance(result, TrajectoryResult):
        raise ValueError(f"result must be a TrajectoryResult, got {type(result).__name__}")
    try:
        duration = float(result.duration_s)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"result.duration_s must be finite and > 0, got {result.duration_s!r}") from exc
    if not math.isfinite(duration) or duration <= 0.0:
        raise ValueError(f"result.duration_s must be finite and > 0, got {result.duration_s!r}")
    src_t = result.timestamps_s
    src_p = result.points
    try:
        n_ts = len(src_t)
        n_pts = len(src_p)
    except TypeError as exc:
        raise ValueError("result points/timestamps must be sequences") from exc
    if n_pts < 2 or n_ts != n_pts:
        raise ValueError(
            f"result must have at least 2 points and equal-length timestamps, got {n_pts} points and {n_ts} timestamps"
        )
    for i in range(n_ts):
        if not _is_finite_number(src_t[i]):
            raise ValueError(f"result.timestamps_s[{i}] must be finite, got {src_t[i]!r}")
        if i > 0 and not (src_t[i] > src_t[i - 1]):
            raise ValueError("result.timestamps_s must be strictly increasing")
    for i in range(n_pts):
        pt = src_p[i]
        try:
            plen = len(pt)
        except TypeError as exc:
            raise ValueError(f"result.points[{i}] must be a pair of finite numbers") from exc
        if plen != 2 or not (_is_finite_number(pt[0]) and _is_finite_number(pt[1])):
            raise ValueError(f"result.points[{i}] must be a pair of finite numbers")
    first_p = src_p[0]
    last_p = src_p[-1]

    if duration <= 0.0:
        points = (first_p, first_p)
        return TrajectoryResult(
            points=points,
            timestamps_s=(0.0, 0.0),
            duration_s=duration,
            peak_speed=0.0,
            mean_speed=0.0,
            fitts_id_bits=result.fitts_id_bits,
            submovement_count=result.submovement_count,
            overshoot_occurred=result.overshoot_occurred,
            path_length=0.0,
        )

    if target_dt_s >= duration:
        timestamps = (0.0, duration)
        points = (first_p, last_p)
        path_length, peak_speed, mean_speed = _metrics(points, timestamps, duration)
        return TrajectoryResult(
            points=points,
            timestamps_s=timestamps,
            duration_s=duration,
            peak_speed=peak_speed,
            mean_speed=mean_speed,
            fitts_id_bits=result.fitts_id_bits,
            submovement_count=result.submovement_count,
            overshoot_occurred=result.overshoot_occurred,
            path_length=path_length,
        )

    last_idx = _bounded_interval_count(duration, target_dt_s, "target_dt_s")
    ts = list(_strict_timestamps(duration, last_idx))
    ts[0] = 0.0

    out_pts = []
    for t in ts:
        if t <= src_t[0]:
            out_pts.append(first_p)
            continue
        if t >= src_t[-1]:
            out_pts.append(last_p)
            continue
        j = bisect_right(src_t, t) - 1
        if j < 0:
            out_pts.append(first_p)
            continue
        if j >= len(src_t) - 1:
            out_pts.append(last_p)
            continue
        t0, t1 = src_t[j], src_t[j + 1]
        span = t1 - t0
        alpha = 0.0 if span <= 0.0 else (t - t0) / span
        x0, y0 = src_p[j]
        x1, y1 = src_p[j + 1]
        out_pts.append((x0 + alpha * (x1 - x0), y0 + alpha * (y1 - y0)))

    out_pts[0] = first_p
    out_pts[-1] = last_p
    timestamps = tuple(ts)
    points = tuple(out_pts)
    path_length, peak_speed, mean_speed = _metrics(points, timestamps, duration)
    return TrajectoryResult(
        points=points,
        timestamps_s=timestamps,
        duration_s=duration,
        peak_speed=peak_speed,
        mean_speed=mean_speed,
        fitts_id_bits=result.fitts_id_bits,
        submovement_count=result.submovement_count,
        overshoot_occurred=result.overshoot_occurred,
        path_length=path_length,
    )
