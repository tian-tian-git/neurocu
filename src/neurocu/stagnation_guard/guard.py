"""StagnationGuard：动作-状态停滞监测器（确定性、离线、零外部模型调用、线程安全）。"""

from __future__ import annotations

import math
import threading
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any

from .fingerprints import action_fingerprint, normalize_action_type, text_semantic_digest

_LEVELS = ("ok", "warn", "switch_strategy", "halt_for_review")
_SNAPSHOT_VERSION = 1


@dataclass(frozen=True)
class StepObservation:
    """单次执行观测。state_digest 为调用方给出的环境摘要哈希，可为 None（不可得）。"""

    action_type: str
    target_key: str
    text: str = ""
    state_digest: str | None = None
    timestamp: float = 0.0
    ok: bool = True


@dataclass(frozen=True)
class StagnationConfig:
    repeat_window: int = 6
    identical_action_threshold: int = 3
    no_progress_threshold: int = 4
    oscillation_max_period: int = 3
    escalation_strikes: int = 2
    # 坐标桶边长（px）与恢复所需连续状态推进步数，均可配置
    bucket_size_px: float = 8.0
    recovery_progress_steps: int = 3

    def __post_init__(self) -> None:
        for name in (
            "repeat_window",
            "identical_action_threshold",
            "no_progress_threshold",
            "oscillation_max_period",
            "escalation_strikes",
            "recovery_progress_steps",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be an integer >= 1")
        if self.oscillation_max_period < 2:
            raise ValueError("oscillation_max_period must be >= 2")
        bucket = self.bucket_size_px
        try:
            bucket_ok = (
                not isinstance(bucket, bool)
                and isinstance(bucket, (int, float))
                and math.isfinite(float(bucket))
                and float(bucket) > 0
            )
        except (OverflowError, TypeError, ValueError):
            bucket_ok = False
        if not bucket_ok:
            raise ValueError("bucket_size_px must be finite and > 0")


@dataclass(frozen=True)
class StagnationVerdict:
    level: str  # "ok" | "warn" | "switch_strategy" | "halt_for_review"
    stagnant: bool
    reason_code: str
    confidence: float
    evidence: dict[str, Any] = field(default_factory=dict)
    suggested_strategy: str = ""


@dataclass(frozen=True)
class _Entry:
    # 内部滑动窗口只存哈希/长度/规范化类型，绝不保存明文 text 或原始 target_key
    action_type: str
    fingerprint: str
    state_digest: str | None
    timestamp: float
    ok: bool
    text_len: int
    text_digest: str


class StagnationGuard:
    """线程安全的动作-状态停滞检测器（内部使用 threading.RLock）。"""

    def __init__(self, config: StagnationConfig | None = None) -> None:
        self.config = config if config is not None else StagnationConfig()
        self._lock = threading.RLock()
        self._window_maxlen = max(
            self.config.repeat_window, 2 * self.config.oscillation_max_period
        )
        self._reset_locked()

    # ------------------------------------------------------------------ API
    def observe(self, step: StepObservation) -> StagnationVerdict:
        if not isinstance(step, StepObservation):
            raise TypeError("step must be a StepObservation")
        with self._lock:
            # 非单调时间戳：只打标记，忽略时间间隔，完全按逻辑步序判定
            non_monotonic = (
                self._last_timestamp is not None
                and step.timestamp <= self._last_timestamp
            )
            if non_monotonic:
                self._non_monotonic_total += 1
            self._last_timestamp = float(step.timestamp)

            text_digest, text_len = text_semantic_digest(step.text)
            digest = step.state_digest if step.state_digest is None else str(step.state_digest)
            prev = self._window[-1] if self._window else None
            entry = _Entry(
                action_type=normalize_action_type(step.action_type),
                fingerprint=action_fingerprint(step, self.config.bucket_size_px),
                state_digest=digest,
                timestamp=float(step.timestamp),
                ok=bool(step.ok),
                text_len=text_len,
                text_digest=text_digest,
            )
            self._window.append(entry)
            self._total_observed += 1

            # 连续未推进计数：仅对非空且相邻相等的摘要累加，绝不把 None==None 判为无进展
            if digest is not None and prev is not None and prev.state_digest == digest:
                self._unchanged_streak += 1
            else:
                self._unchanged_streak = 0

            missing = digest is None
            repeat_count = self._count_repeats(entry, missing)
            period = self._detect_oscillation()
            progressed = (
                digest is not None
                and prev is not None
                and prev.state_digest is not None
                and prev.state_digest != digest
            )

            # 原始停滞信号与基础置信度
            trigger_reason: str | None = None
            base_conf = 0.95
            if period >= 2:
                trigger_reason = "state_oscillation"
                base_conf = 0.88
            elif repeat_count >= self.config.identical_action_threshold:
                trigger_reason = "repeated_identical_state"
                if missing:
                    # 摘要缺失时主要依赖动作重复证据，显著下调置信度
                    base_conf = min(0.62, 0.40 + 0.06 * repeat_count)
                else:
                    extra = repeat_count - self.config.identical_action_threshold
                    base_conf = min(0.98, 0.88 + 0.03 * extra)
            elif (not missing) and self._unchanged_streak >= self.config.no_progress_threshold:
                trigger_reason = "state_digest_unchanged"
                base_conf = 0.90

            raw_stagnant = trigger_reason is not None
            recovering = False
            just_recovered = False

            if raw_stagnant:
                self._strikes += 1
                self._progress_streak = 0
                rung = (self._strikes - 1) // self.config.escalation_strikes
                if rung <= 0:
                    level = "warn"
                    reason = trigger_reason or "repeated_identical_state"
                elif rung == 1:
                    level = "switch_strategy"
                    reason = "repeated_strategy_failure"
                else:
                    level = "halt_for_review"
                    reason = "repeated_strategy_failure"
                stagnant = True
                self._last_level = level
                self._last_reason = reason
            elif self._strikes > 0:
                # 曾触发停滞：需连续 recovery_progress_steps 步真实状态推进才清零降级
                if progressed:
                    self._progress_streak += 1
                else:
                    self._progress_streak = 0
                if self._progress_streak >= self.config.recovery_progress_steps:
                    self._clear_stagnation_locked()
                    level = "ok"
                    reason = "ok"
                    stagnant = False
                    just_recovered = True
                    base_conf = 0.99
                else:
                    recovering = True
                    level = self._last_level
                    reason = self._last_reason
                    stagnant = False
                    base_conf = 0.60
            else:
                self._progress_streak = 0
                level = "ok"
                reason = "ok"
                stagnant = False

            evidence: dict[str, Any] = {
                "window_size": len(self._window),
                "repeat_count": repeat_count,
                "oscillation_period": period,
                "unchanged_streak": self._unchanged_streak,
                "state_digest_missing": missing,
                "non_monotonic_time": non_monotonic,
                "strikes": self._strikes,
                "progress_streak": self._progress_streak,
                "recovering": recovering,
                "trigger_reason": trigger_reason,
                "action_fingerprint": entry.fingerprint,
                "text_length": entry.text_len,
                "action_ok": entry.ok,
                "total_observed": self._total_observed,
            }
            return StagnationVerdict(
                level=level,
                stagnant=stagnant,
                reason_code=reason,
                confidence=round(min(1.0, max(0.0, base_conf)), 4),
                evidence=evidence,
                suggested_strategy=self._suggest(level, trigger_reason, just_recovered),
            )

    def reset(self) -> None:
        with self._lock:
            self._reset_locked()

    def checkpoint(self) -> dict[str, Any]:
        """返回可 JSON 序列化的周期性质检点快照（不含任何明文输入文本）。"""
        with self._lock:
            return {
                "version": _SNAPSHOT_VERSION,
                "timestamp": self._last_timestamp,
                "window_maxlen": self._window_maxlen,
                "window": [asdict(e) for e in self._window],
                "unchanged_streak": self._unchanged_streak,
                "progress_streak": self._progress_streak,
                "strikes": self._strikes,
                "last_level": self._last_level,
                "last_reason": self._last_reason,
                "total_observed": self._total_observed,
                "non_monotonic_total": self._non_monotonic_total,
                "config": asdict(self.config),
            }

    def restore(self, snapshot: dict[str, Any]) -> None:
        """从 checkpoint() 快照恢复，恢复后与快照时状态严格等价。"""
        if not isinstance(snapshot, dict):
            raise TypeError("snapshot must be a dict")
        if snapshot.get("version") != _SNAPSHOT_VERSION:
            raise ValueError("unsupported checkpoint version")
        for key in (
            "window",
            "unchanged_streak",
            "progress_streak",
            "strikes",
            "last_level",
            "last_reason",
            "timestamp",
            "total_observed",
        ):
            if key not in snapshot:
                raise ValueError(f"missing snapshot field: {key}")
        window_items = snapshot.get("window")
        if not isinstance(window_items, list):
            raise ValueError("snapshot.window must be a list")

        last_level = snapshot["last_level"]
        if not isinstance(last_level, str) or last_level not in _LEVELS:
            raise ValueError("invalid last_level in snapshot")

        def snapshot_count(field: str, default: Any = None) -> int:
            value = snapshot.get(field, default)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"snapshot.{field} must be a non-negative integer")
            return value

        window_maxlen = snapshot.get("window_maxlen", self._window_maxlen)
        if isinstance(window_maxlen, bool) or not isinstance(window_maxlen, int) or window_maxlen < 1:
            raise ValueError("snapshot.window_maxlen must be an integer >= 1")
        unchanged_streak = snapshot_count("unchanged_streak")
        progress_streak = snapshot_count("progress_streak")
        strikes = snapshot_count("strikes")
        total_observed = snapshot_count("total_observed")
        non_monotonic_total = snapshot_count("non_monotonic_total", 0)

        ts = snapshot["timestamp"]
        if ts is None:
            last_timestamp = None
        elif isinstance(ts, bool) or not isinstance(ts, (int, float)):
            raise ValueError("snapshot.timestamp must be a finite number or null")
        else:
            last_timestamp = float(ts)
            if not math.isfinite(last_timestamp):
                raise ValueError("snapshot.timestamp must be finite")

        allowed = set(_Entry.__dataclass_fields__)
        entries: list[_Entry] = []
        for item in window_items:
            if not isinstance(item, dict) or set(item) - allowed or allowed - set(item):
                raise ValueError("invalid window entry in snapshot")
            digest = item["state_digest"]
            if digest is not None and not isinstance(digest, str):
                raise ValueError("invalid state_digest in window entry")
            entry_ts = item["timestamp"]
            if isinstance(entry_ts, bool) or not isinstance(entry_ts, (int, float)):
                raise ValueError("invalid timestamp in window entry")
            entry_ts_f = float(entry_ts)
            if not math.isfinite(entry_ts_f):
                raise ValueError("non-finite timestamp in window entry")
            text_len = item["text_len"]
            if isinstance(text_len, bool) or not isinstance(text_len, int) or text_len < 0:
                raise ValueError("invalid text_len in window entry")
            if not isinstance(item["ok"], bool):
                raise ValueError("invalid ok flag in window entry")
            for field_name in ("action_type", "fingerprint", "text_digest"):
                if not isinstance(item[field_name], str):
                    raise ValueError(f"invalid {field_name} in window entry")
            entries.append(
                _Entry(
                    action_type=item["action_type"],
                    fingerprint=item["fingerprint"],
                    state_digest=digest,
                    timestamp=entry_ts_f,
                    ok=item["ok"],
                    text_len=text_len,
                    text_digest=item["text_digest"],
                )
            )

        with self._lock:
            self._window_maxlen = window_maxlen
            self._window = deque(entries, maxlen=self._window_maxlen)
            self._unchanged_streak = unchanged_streak
            self._progress_streak = progress_streak
            self._strikes = strikes
            self._last_level = last_level
            self._last_reason = str(snapshot["last_reason"])
            self._last_timestamp = last_timestamp
            self._total_observed = total_observed
            self._non_monotonic_total = non_monotonic_total

    # -------------------------------------------------------------- internal
    def _clear_stagnation_locked(self) -> None:
        self._strikes = 0
        self._progress_streak = 0
        self._unchanged_streak = 0

    def _reset_locked(self) -> None:
        self._window: deque[_Entry] = deque(maxlen=self._window_maxlen)
        self._unchanged_streak = 0
        self._progress_streak = 0
        self._strikes = 0
        self._last_level = "ok"
        self._last_reason = "ok"
        self._last_timestamp: float | None = None
        self._total_observed = 0
        self._non_monotonic_total = 0

    def _count_repeats(self, current: _Entry, missing_digest: bool) -> int:
        # 仅在最近 repeat_window 个逻辑步内累计（时间戳重复/回拨不影响步序）
        recent = list(self._window)[-self.config.repeat_window :]
        if missing_digest:
            # 摘要缺失：只按动作指纹计数
            return sum(1 for e in recent if e.fingerprint == current.fingerprint)
        return sum(
            1
            for e in recent
            if e.fingerprint == current.fingerprint and e.state_digest == current.state_digest
        )

    def _state_digest_tail(self) -> list[str]:
        seq: list[str] = []
        for entry in reversed(self._window):
            if entry.state_digest is None:
                break
            seq.append(entry.state_digest)
        seq.reverse()
        return seq

    def _detect_oscillation(self) -> int:
        seq = self._state_digest_tail()
        max_p = min(self.config.oscillation_max_period, len(seq) // 2)
        for p in range(2, max_p + 1):
            # 最近 2*p 步满足周期 p，且周期块内至少 2 个不同摘要（排除 AAAA 静态重复）
            block = seq[-2 * p :]
            period_part = block[p:]
            if block[:p] == period_part and len(set(period_part)) >= 2:
                return p
        return 0

    @staticmethod
    def _suggest(level: str, trigger_reason: str | None, just_recovered: bool) -> str:
        if just_recovered:
            return "环境状态已连续推进，停滞计数与升级状态已清零，可恢复正常任务执行"
        if level == "ok":
            return "状态持续推进或证据不足，继续当前策略并持续观察状态摘要"
        if level == "warn":
            if trigger_reason == "state_oscillation":
                return "检测到状态周期振荡，停止 A→B 往返切换，固定目标状态并改用单向导航"
            if trigger_reason == "state_digest_unchanged":
                return "连续动作未改变环境摘要，先回读界面状态确认前置条件，再调整目标或操作参数"
            return "动作指纹反复出现但环境未推进，停止重复点击同一位置，先回读控件状态再换锚点"
        if level == "switch_strategy":
            return "停止重复点击同一坐标，切换 UIA/本体感觉通道、键盘快捷键或滚动寻找新锚点"
        return "触发规划级停滞熔断建议：立即保存质检点快照，停止自动重试并转人工复核目标与权限"
