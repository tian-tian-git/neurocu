# -*- coding: utf-8 -*-
"""确定性 L1–L5 分级自愈与防死循环恢复决策状态机（纯标准库，零模型、亚毫秒决策）。"""
from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass
from typing import Any, Optional

from .types import FailureKind, FailureObservation, RecoveryLevel, RecoveryPlan

UNCLEAR_HIGH_RISK_KINDS = frozenset({
    FailureKind.NO_EFFECT.value,
    FailureKind.TIMEOUT.value,
    FailureKind.EVIDENCE_MISMATCH.value,
    FailureKind.OCCLUDED_BY_DIALOG.value,
    FailureKind.WRONG_FOCUS.value,
    FailureKind.FORBIDDEN_BLOCKED.value,
})
SAFE_DIALOG_ALLOWLIST = ("取消", "关闭")
SAFE_DIALOG_KEYS = frozenset({"esc", "escape"})


@dataclass
class _HistoryEntry:
    attempt_index: int
    failure_kind: str
    level: int
    strategy: str
    success: bool
    elapsed_total_ms: float
    ui_diff_ratio: float
    is_high_risk_action: bool = False
    is_sensitive_input: bool = False


class RecoveryEngine:
    """按 (task_id, step_id) 独立追踪失败轨迹，输出分级恢复计划。

    设计原则：
    - 安全禁区（forbidden_blocked / 审批拒绝）与敏感输入失败一律直接 L5，绝不建议绕过；
    - 弹窗清理只允许 esc / 安全关闭白名单，绝不点「确定/是/删除」；
    - 高风险证据不明跳过盲重试，直接请求人工审批；
    - cooldown 指数退避（300→600→1200→2400ms 封顶，±10% 确定性抖动，可注入 seed）；
    - 全局与单步双预算，保证连续失败在 12 次内必然熔断收敛到 L5。
    """

    def __init__(
        self,
        seed: int = 20270101,
        max_local_attempts: int = 4,
        max_slow_model_uses: int = 2,
        max_total_failures: int = 12,
        max_total_elapsed_ms: float = 120_000.0,
        max_step_elapsed_ms: float = 40_000.0,
        cooldown_base_ms: int = 300,
        cooldown_cap_ms: int = 2400,
    ) -> None:
        if min(max_local_attempts, max_slow_model_uses, max_total_failures,
               cooldown_base_ms, cooldown_cap_ms) <= 0:
            raise ValueError("budgets and cooldown base/cap must be positive")
        for _name, _val in (
            ("max_local_attempts", max_local_attempts),
            ("max_slow_model_uses", max_slow_model_uses),
            ("max_total_failures", max_total_failures),
            ("cooldown_base_ms", cooldown_base_ms),
            ("cooldown_cap_ms", cooldown_cap_ms),
        ):
            if isinstance(_val, bool) or not isinstance(_val, int) or _val <= 0:
                raise ValueError(f"{_name} must be a positive int, got {_val!r}")
        for _name, _val in (
            ("max_total_elapsed_ms", max_total_elapsed_ms),
            ("max_step_elapsed_ms", max_step_elapsed_ms),
        ):
            if (isinstance(_val, bool) or not isinstance(_val, (int, float))
                    or not math.isfinite(float(_val)) or float(_val) < 0):
                raise ValueError(f"{_name} must be a finite non-negative number, got {_val!r}")
        self.seed = int(seed)
        self.max_local_attempts = int(max_local_attempts)
        self.max_slow_model_uses = int(max_slow_model_uses)
        self.max_total_failures = int(max_total_failures)
        self.max_total_elapsed_ms = float(max_total_elapsed_ms)
        self.max_step_elapsed_ms = float(max_step_elapsed_ms)
        self.cooldown_base_ms = int(cooldown_base_ms)
        self.cooldown_cap_ms = int(cooldown_cap_ms)
        self.history: dict[tuple[str, str], list[_HistoryEntry]] = {}
        self.audit: list[dict[str, Any]] = []
        self._global_streak = 0
        self.decisions = 0

    # ------------------------------------------------------------------ 内部查询
    @staticmethod
    def _key(task_id: str, step_id: str) -> tuple[str, str]:
        return (str(task_id), str(step_id))

    def _entries(self, task_id: str, step_id: str) -> list[_HistoryEntry]:
        return self.history.get(self._key(task_id, step_id), [])

    def _step_streak(self, task_id: str, step_id: str) -> int:
        """本步骤自上次成功以来的连续失败数。"""
        count = 0
        for e in reversed(self._entries(task_id, step_id)):
            if e.success:
                break
            count += 1
        return count

    def _step_elapsed(self, task_id: str, step_id: str) -> float:
        """本步骤自上次成功以来的最大累计耗时（毫秒，obs.elapsed_total_ms 本身已累计）。"""
        latest = 0.0
        for e in reversed(self._entries(task_id, step_id)):
            if e.success:
                break
            latest = max(latest, max(0.0, e.elapsed_total_ms))
        return latest

    def _slow_model_uses(self, task_id: str, step_id: str) -> int:
        streak = self._step_streak(task_id, step_id)
        entries = self._entries(task_id, step_id)[-streak:] if streak else []
        return sum(1 for e in entries if e.level == int(RecoveryLevel.L4_SLOW_REPLAN))

    def _recent_kind_count(self, task_id: str, step_id: str, kind: str, limit: int = 3) -> int:
        return sum(1 for e in self._entries(task_id, step_id)[-limit:]
                   if not e.success and e.failure_kind == kind)

    def _cooldown(self, streak: int, task_id: str, step_id: str, level: RecoveryLevel) -> int:
        if level >= RecoveryLevel.L5_HUMAN_TAKEOVER:
            return 0
        raw = self.cooldown_base_ms * (2 ** min(streak, 8))
        if raw >= self.cooldown_cap_ms:
            return self.cooldown_cap_ms  # 封顶后不再抖动，保证单调退避
        # 确定性 ±10% 抖动，便于压测复现与注入 seed
        digest = hashlib.sha256(
            f"{self.seed}|{task_id}|{step_id}|{streak}".encode("utf-8")
        ).digest()
        frac = (int.from_bytes(digest[:4], "big") / 0xFFFFFFFF) * 0.2 - 0.1
        return min(int(round(raw * (1.0 + frac))), self.cooldown_cap_ms)

    @staticmethod
    def _plan(
        level: RecoveryLevel,
        strategy: str,
        actions: list[dict[str, Any]],
        reason: str,
        cooldown_ms: int,
        *,
        rebind_target: bool = False,
        need_slow_model: bool = False,
        request_human: bool = False,
        terminate_action: bool = False,
    ) -> RecoveryPlan:
        return RecoveryPlan(
            level=int(level),
            strategy=strategy,
            suggested_actions=actions,
            rebind_target=bool(rebind_target),
            need_slow_model=bool(need_slow_model),
            request_human=bool(request_human),
            cooldown_ms=int(cooldown_ms),
            reason=reason,
            terminate_action=bool(terminate_action),
        )

    def _stop(self, task_id: str, step_id: str, strategy: str, reason: str) -> RecoveryPlan:
        return self._plan(
            RecoveryLevel.L5_HUMAN_TAKEOVER, strategy, [], reason, 0,
            request_human=True, terminate_action=True,
        )

    # ------------------------------------------------------------------ 主决策
    def decide(self, obs: FailureObservation) -> RecoveryPlan:
        """基于当前观测与历史轨迹给出唯一确定性恢复计划。"""
        self.decisions += 1
        try:
            task_id, step_id = obs.task_id, obs.step_id
            kind = obs.failure_kind
            if isinstance(kind, FailureKind):
                kind = kind.value
            if kind not in {k.value for k in FailureKind}:
                raise ValueError(f"unknown failure_kind: {kind!r}")
            for _fname in ("elapsed_total_ms", "retry_budget_remaining",
                           "evidence_level_reached", "expected_evidence", "ui_diff_ratio"):
                _v = getattr(obs, _fname)
                if isinstance(_v, bool) or not isinstance(_v, (int, float)) or not math.isfinite(float(_v)):
                    raise ValueError(f"{_fname} must be a finite number, got {_v!r}")
            if obs.retry_budget_remaining < 0 or obs.elapsed_total_ms < 0:
                raise ValueError("negative budget or elapsed time")
            streak = self._step_streak(task_id, step_id)
        except Exception as exc:  # noqa: BLE001 - 非法/不可读观测一律保守熔断
            return self._stop("", "", "invalid_observation_stop",
                              f"非法或不可读的观测输入，保守熔断请求人工接管：{type(exc).__name__}: {exc}")

        # ===== 安全禁区与硬红线：绝不自动绕过 =====
        if kind == FailureKind.FORBIDDEN_BLOCKED.value or obs.requires_approval:
            return self._stop(task_id, step_id, "forbidden_stop",
                              "安全禁区或审批拒绝：绝不自动绕过，终止当前动作并请求人工接管")
        if obs.is_sensitive_input:
            return self._stop(task_id, step_id, "sensitive_input_human",
                              "密码/验证码等敏感输入失败：禁止自动重输或换焦点盲打，请人工确认焦点与内容")
        unclear_high_risk = (
            obs.is_high_risk_action
            and (obs.evidence_level_reached < obs.expected_evidence
                 or kind in UNCLEAR_HIGH_RISK_KINDS)
        )
        if unclear_high_risk:
            return self._stop(task_id, step_id, "high_risk_unclear_stop",
                              "高风险动作且证据不明确：跳过盲目重试，直接请求人工审批确认")
        if obs.retry_budget_remaining <= 0:
            return self._stop(task_id, step_id, "retry_budget_exhausted",
                              "执行器重试预算已耗尽：熔断停止，请求人工接管")
        if self._global_streak >= self.max_total_failures:
            return self._stop(task_id, step_id, "global_circuit_breaker",
                              f"全局连续失败已达 {self._global_streak} 次上限：熔断停止，防止死循环")
        if (obs.elapsed_total_ms >= self.max_total_elapsed_ms
                or self._step_elapsed(task_id, step_id) >= self.max_step_elapsed_ms):
            return self._stop(task_id, step_id, "time_budget_exhausted",
                              "恢复时间预算已耗尽：熔断停止，请求人工接管")

        # ===== 高风险但证据明确（仅 stale 允许纯重绑感知，不做盲点击） =====
        if obs.is_high_risk_action and kind == FailureKind.ELEMENT_STALE.value and obs.evidence_level_reached >= obs.expected_evidence:
            cd = self._cooldown(streak, task_id, step_id, RecoveryLevel.L3_DEEP_REBIND)
            return self._plan(
                RecoveryLevel.L3_DEEP_REBIND, "high_risk_safe_rebind",
                [{"op": "refresh_uia"}, {"op": "rebind_target"}, {"op": "re_observe"}],
                "高风险动作仅目标过期且证据明确：只做安全重绑定，不自动重复执行动作",
                cd, rebind_target=True,
            )

        # ===== L4 慢脑重规划与有限可逆回退 =====
        slow_used = self._slow_model_uses(task_id, step_id)
        big_layout_change = obs.ui_diff_ratio > 0.45
        local_budget_hit = streak >= self.max_local_attempts
        if big_layout_change or local_budget_hit:
            if slow_used >= self.max_slow_model_uses:
                return self._stop(task_id, step_id, "slow_model_budget_exhausted",
                                  "慢脑重规划预算已用尽仍未收敛：熔断并请求人工接管")
            actions: list[dict[str, Any]] = []
            if (obs.reversible_edit and not obs.is_sensitive_input
                    and not obs.is_high_risk_action
                    and obs.action_type in ("type_text", "hotkey", "press_key")):
                actions.append({"op": "press_key", "key": "ctrl+z"})
            actions += [{"op": "re_observe"}, {"op": "slow_replan"}]
            reason = ("屏幕布局大变（ui_diff_ratio>0.45）" if big_layout_change
                      else f"本步骤本地恢复已达 {streak} 次尝试上限")
            if any(a.get("op") == "press_key" for a in actions):
                reason += "；附带可逆编辑回退 ctrl+z"
            return self._plan(
                RecoveryLevel.L4_SLOW_REPLAN, "slow_replan_or_rollback", actions,
                reason + "，请求慢脑/VLM 重新规划路径",
                self._cooldown(streak, task_id, step_id, RecoveryLevel.L4_SLOW_REPLAN),
                rebind_target=True, need_slow_model=True,
            )

        # ===== L2 弹窗/遮挡清理与焦点复位 =====
        if kind == FailureKind.OCCLUDED_BY_DIALOG.value:
            actions = [{"op": "press_key", "key": "esc"}]
            if not obs.dialog_has_confirm_only:
                actions.append({"op": "close_safe", "allowlist": list(SAFE_DIALOG_ALLOWLIST)})
            actions += [{"op": "re_observe"}, {"op": "rebind_target"}]
            return self._plan(
                RecoveryLevel.L2_DIALOG_FOCUS, "safe_dialog_dismiss", actions,
                "目标被弹窗遮挡：仅用 esc / 安全关闭白名单清理，严禁未确认内容时点确定/删除",
                self._cooldown(streak, task_id, step_id, RecoveryLevel.L2_DIALOG_FOCUS),
                rebind_target=True,
            )
        if kind == FailureKind.WRONG_FOCUS.value and streak >= 1:
            actions = [
                {"op": "click", "target": "safe_blank"},
                {"op": "click", "target": "target_focus_area"},
                {"op": "clear_input"},
                {"op": "re_observe"},
            ]
            return self._plan(
                RecoveryLevel.L2_DIALOG_FOCUS, "focus_reset", actions,
                "焦点反复错误：先点安全空白复位，再聚焦目标并清空重输（敏感输入已转人工）",
                self._cooldown(streak, task_id, step_id, RecoveryLevel.L2_DIALOG_FOCUS),
                rebind_target=True,
            )
        if (kind == FailureKind.NO_EFFECT.value and streak == 2 and obs.ui_diff_ratio < 0.02):
            return self._plan(
                RecoveryLevel.L2_DIALOG_FOCUS, "stagnation_cleanup",
                [{"op": "press_key", "key": "esc"}, {"op": "re_observe"}, {"op": "rebind_target"}],
                "连续无效果且屏幕无进展：安全清理潜在遮挡并重新观测重绑",
                self._cooldown(streak, task_id, step_id, RecoveryLevel.L2_DIALOG_FOCUS),
                rebind_target=True,
            )

        # ===== L3 深度重绑定与局部感知升级 =====
        repeated_mismatch = self._recent_kind_count(task_id, step_id,
                                                    FailureKind.EVIDENCE_MISMATCH.value) >= 2
        if streak >= 2 or repeated_mismatch:
            return self._plan(
                RecoveryLevel.L3_DEEP_REBIND, "deep_rebind",
                [{"op": "refresh_uia"}, {"op": "ocr_locate"}, {"op": "template_match"},
                 {"op": "rebind_target"}, {"op": "re_observe"}],
                "同目标重试已达 2 次或证据反复不匹配：升级全量 UIA + OCR + 模板重绑（仍为本地确定性路径）",
                self._cooldown(streak, task_id, step_id, RecoveryLevel.L3_DEEP_REBIND),
                rebind_target=True,
            )

        # ===== L1 局部轻纠偏（零模型、亚毫秒） =====
        cd = self._cooldown(streak, task_id, step_id, RecoveryLevel.L1_LOCAL_CORRECT)
        if kind == FailureKind.WRONG_FOCUS.value:
            return self._plan(
                RecoveryLevel.L1_LOCAL_CORRECT, "focus_tap",
                [{"op": "click", "target": "target_focus_area"}, {"op": "re_observe"}],
                "首次焦点错误：轻触目标焦点区后重新观测，不调用慢模型",
                cd,
            )
        if kind == FailureKind.EVIDENCE_MISMATCH.value:
            return self._plan(
                RecoveryLevel.L1_LOCAL_CORRECT, "evidence_reverify",
                [{"op": "re_observe"}, {"op": "verify_evidence"}],
                "首次证据不匹配：先重新观测复核证据，避免盲目重复执行",
                cd,
            )
        if kind == FailureKind.ELEMENT_STALE.value:
            return self._plan(
                RecoveryLevel.L1_LOCAL_CORRECT, "rebind_retry",
                [{"op": "wait", "ms": 300}, {"op": "re_observe"}, {"op": "rebind_target"}],
                "首次轻微目标过期：短暂等待并按 TargetRef 重绑定后重试一次",
                cd, rebind_target=True,
            )
        return self._plan(
            RecoveryLevel.L1_LOCAL_CORRECT, "wait_reobserve_retry",
            [{"op": "wait", "ms": 300}, {"op": "re_observe"}],
            "首次无效果/超时：短暂等待 300ms 并重新观测后再试一次，不调用慢模型",
            cd,
        )

    # ------------------------------------------------------------------ 轨迹记录
    def record_outcome(
        self,
        task_id: str,
        step_id: str,
        plan: RecoveryPlan,
        success: bool,
        obs: Optional[FailureObservation] = None,
    ) -> None:
        """更新 (task_id, step_id) 轨迹；成功后重置该步骤失败轨迹，且仅当该步骤此前确有
        失败记录（真实恢复）时才同步重置全局连续失败预算——无关步骤的成功不得清零全局
        熔断计数（防交替成败/轮换 step_id 绕过 max_total_failures 全局熔断）。

        ``obs`` 可选：传入时记录真实失败类型、屏幕变化率与耗时，供 L3/L4 精确判定。
        """
        if not isinstance(plan, RecoveryPlan):
            raise ValueError(f"plan must be RecoveryPlan, got {type(plan).__name__}")
        try:
            failure_kind = "success" if success else (obs.failure_kind if obs is not None else "failure")
            elapsed_total_ms = float(obs.elapsed_total_ms if obs is not None else plan.cooldown_ms)
            ui_diff_ratio = float(obs.ui_diff_ratio if obs is not None else 0.0)
            is_high_risk_action = bool(obs.is_high_risk_action if obs is not None else False)
            is_sensitive_input = bool(obs.is_sensitive_input if obs is not None else False)
            if not math.isfinite(elapsed_total_ms) or not math.isfinite(ui_diff_ratio):
                raise ValueError("non-finite observation metric")
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"invalid record_outcome input: {type(exc).__name__}: {exc}") from exc
        key = self._key(task_id, step_id)
        lst = self.history.setdefault(key, [])
        entry = _HistoryEntry(
            attempt_index=len(lst),
            failure_kind=failure_kind,
            level=int(plan.level),
            strategy=plan.strategy,
            success=bool(success),
            elapsed_total_ms=elapsed_total_ms,
            ui_diff_ratio=ui_diff_ratio,
            is_high_risk_action=is_high_risk_action,
            is_sensitive_input=is_sensitive_input,
        )
        self.audit.append({"task_id": task_id, "step_id": step_id, **asdict(entry)})
        if len(self.audit) > 1000:
            del self.audit[: len(self.audit) - 1000]
        if success:
            had_failures = any(not e.success for e in lst)
            if had_failures:
                self._global_streak = 0
            self.history[key] = []  # 成功后彻底清空失败轨迹，允许新失败从 L1 开始
        else:
            lst.append(entry)
            if len(lst) > 200:
                del lst[: len(lst) - 200]
            self._global_streak += 1

    def get_history(self, task_id: str, step_id: str) -> list[dict[str, Any]]:
        return [asdict(e) for e in self._entries(task_id, step_id)]

    def stats(self) -> dict[str, Any]:
        return {
            "decisions": self.decisions,
            "global_consecutive_failures": self._global_streak,
            "tracked_steps": len(self.history),
        }
