"""TimeLedger：每步耗时分解时间账本与统计分位数。

阶段键约定：
- 白名单阶段：`capture_ms, proprio_ms, router_ms, llm_ttft_ms, llm_total_ms,
  bind_ms, execute_ms, verify_ms, total_ms`；
- 额外允许 `custom` 子字典，或任意以 `_ms` 结尾的扩展键；
- 其它非 `_ms` 后缀键一律拒绝写入并抛 ValueError。

total_ms 缺省计算公式（排除子阶段 llm_ttft_ms，避免重复相加）：
    capture_ms + proprio_ms + router_ms + llm_total_ms + bind_ms + execute_ms + verify_ms
其中 `llm_ttft_ms` 只是 `llm_total_ms` 的组成子集，绝不重复计入总和。

分位数定义（明确选择最近秩法 nearest-rank）：
    将样本升序排列为 v[0..n-1]，对分位 p 取 rank = ceil(p * n)，
    返回第 rank 个值（1-based，即 v[rank - 1]）。
    例如样本 [1..10]：p50 → ceil(5)=5 → 5.0；p95 → ceil(9.5)=10 → 10.0。
"""
from __future__ import annotations

import math
from typing import Any, Optional

STAGE_WHITELIST = (
    "capture_ms", "proprio_ms", "router_ms", "llm_ttft_ms", "llm_total_ms",
    "bind_ms", "execute_ms", "verify_ms", "total_ms",
)
# total_ms 缺省公式 constituents（llm_ttft_ms 是 llm_total_ms 的子集，排除）
TOTAL_FORMULA_KEYS = (
    "capture_ms", "proprio_ms", "router_ms", "llm_total_ms",
    "bind_ms", "execute_ms", "verify_ms",
)


def _nearest_rank(sorted_values: list[float], p: float) -> float:
    n = len(sorted_values)
    rank = max(1, min(n, math.ceil(p * n)))
    return float(sorted_values[rank - 1])


class TimeLedger:
    """记录每步各阶段毫秒耗时并给出均值 / p50 / p95 / max 统计。"""

    def __init__(self) -> None:
        self.steps: list[dict[str, float]] = []

    @staticmethod
    def _validate_duration(key: str, value: Any) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"duration {key} must be a finite non-negative number")
        try:
            num = float(value)
        except (OverflowError, ValueError) as exc:
            raise ValueError(f"duration {key} must be finite and non-negative") from exc
        if not math.isfinite(num) or num < 0:
            raise ValueError(f"duration {key} must be finite and non-negative")
        return num

    @staticmethod
    def _finite_sum(values, label: str) -> float:
        try:
            total = float(sum(values))
        except OverflowError as exc:
            raise ValueError(f"{label} overflowed to a non-finite value") from exc
        if not math.isfinite(total) or total < 0.0:
            raise ValueError(f"{label} must be finite and non-negative")
        return total

    @classmethod
    def _finite_mean(cls, ordered: list[float], label: str) -> float:
        """非负有限样本均值：按最大值归一化求和，避免中间 sum 溢出（均值不超过 max）。"""
        peak = ordered[-1]
        if peak == 0.0:
            return 0.0
        ratio = min(1.0, sum(v / peak for v in ordered) / len(ordered))
        return cls._finite_sum([peak * ratio], f"{label}")

    def record_step(self, step_index: int, durations_ms: dict[str, float]) -> None:
        """记录一步耗时；负数、NaN、Inf、求和溢出与非法键名一律抛 ValueError（失败不写入账本）。"""
        if not isinstance(durations_ms, dict):
            raise ValueError("durations_ms must be a dict")
        clean: dict[str, float] = {}
        for key, val in durations_ms.items():
            if not isinstance(key, str):
                raise ValueError("duration keys must be strings")
            if key == "custom":
                if not isinstance(val, dict):
                    raise ValueError("custom must be a dict")
                continue
            if key in STAGE_WHITELIST or key.endswith("_ms"):
                clean[key] = self._validate_duration(key, val)
            else:
                raise ValueError(f"invalid duration key (must end with '_ms'): {key}")

        if "total_ms" not in clean:
            clean["total_ms"] = self._finite_sum(
                (clean.get(k, 0.0) for k in TOTAL_FORMULA_KEYS), "total_ms"
            )
        self.steps.append(clean)

    def summary(self) -> dict:
        """返回 steps / total_wall_ms / stages（不含 total_ms 汇总项）；汇总溢出抛 ValueError。"""
        if not self.steps:
            return {"steps": 0, "total_wall_ms": 0.0, "stages": {}}

        stage_values: dict[str, list[float]] = {}
        for step in self.steps:
            for key, val in step.items():
                if key == "total_ms":
                    continue
                stage_values.setdefault(key, []).append(val)

        stages: dict[str, dict[str, float]] = {}
        for name, values in stage_values.items():
            ordered = sorted(values)
            mean_ms = self._finite_mean(ordered, f"{name}.mean_ms")
            stages[name] = {
                "mean_ms": float(mean_ms),
                "p50_ms": _nearest_rank(ordered, 0.50),
                "p95_ms": _nearest_rank(ordered, 0.95),
                "max_ms": float(ordered[-1]),
            }
        return {
            "steps": len(self.steps),
            "total_wall_ms": self._finite_sum(
                (step["total_ms"] for step in self.steps), "total_wall_ms"
            ),
            "stages": stages,
        }

    def bottleneck_stage(self) -> Optional[str]:
        """返回平均耗时最大的阶段名（空账本返回 None；不含 total_ms 汇总项）。"""
        stages = self.summary()["stages"]
        if not stages:
            return None
        return max(stages.items(), key=lambda kv: kv[1]["mean_ms"])[0]
