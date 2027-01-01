# -*- coding: utf-8 -*-
"""cognitive_loop.orchestrator —— 仿生人脑闭环编排器 CognitiveOrchestrator。

认知周期（每步）：感知定向 → 联想回忆（EpisodicMemory.retrieve + WorkingMemory
上下文包）→ planner 提议 → 前额叶抑制与安全闸（先审后行）→ 运动执行（注入
executor，默认零真实键鼠）→ 预测编码验证与反馈学习 → 预算/完成判定。

安全闸顺序铁律（不可颠倒，任何拦截 executor 调用次数严格为 0）：
  ① 白名单 blocked_whitelist → ② 禁区词 blocked_forbidden →
  ③ 高风险审批 needs_approval（默认 fail-closed：无 checker 一律拦截）→
  ④ 停滞抑制 blocked_stagnation / halted。

停滞计数防翻倍契约：主树 StagnationGuard.observe 是有状态更新；本编排器
**只在动作真实执行后调用一次 observe**，把 verdict 缓存为下一周期的门控输入，
绝不在预检阶段二次 observe。单步内换策略重试若再次命中同一停滞指纹，用
无状态指纹比对直接拦截（不触碰主树内部状态）。

planner 契约：返回 ProposedAction 继续；返回 None 或抛异常 → 记录
planner_empty / planner_error 并立即终止（status=planner_stopped），不烧预算。
"""
from __future__ import annotations

import hashlib
import threading
import time
from typing import Any, Callable, Optional

from neurocu.working_memory import WorkingMemory, EpisodicMemory, truncate_summary
from neurocu.stagnation_guard import (
    StagnationGuard,
    StagnationVerdict,
    StepObservation,
    normalize_action_type,
)

from .types import (
    GATE_BLOCKED_FORBIDDEN,
    GATE_BLOCKED_STAGNATION,
    GATE_BLOCKED_WHITELIST,
    GATE_EXECUTED,
    GATE_HALTED,
    GATE_NEEDS_APPROVAL,
    GATE_PLANNER_EMPTY,
    GATE_PLANNER_ERROR,
    GATE_PLANNER_INVALID,
    CognitiveConfig,
    EpisodeResult,
    ProposedAction,
    StepTrace,
    proposal_digest,
    proposal_summary,
)

__all__ = ["CognitiveOrchestrator", "CognitiveDryRunExecutor"]

Executor = Callable[[ProposedAction], tuple[bool, Optional[str], Optional[str]]]
Planner = Callable[[dict], Optional[ProposedAction]]
ApprovalChecker = Callable[[ProposedAction, Any], bool]
ObserveFn = Callable[[StepObservation], StagnationVerdict]

_OK_VERDICT = StagnationVerdict(
    level="ok", stagnant=False, reason_code="ok", confidence=1.0,
    evidence={}, suggested_strategy="",
)
_MAX_LESSON = 200
_MAX_NOTE = 200


def _state_fp(digest: str) -> str:
    return hashlib.sha256(digest.encode("utf-8")).hexdigest()[:16]


class CognitiveDryRunExecutor:
    """内置安全离线 DryRun 执行器：纯内存模拟执行，零真实窗口/键鼠。

    协议与 ``Executor = Callable[[ProposedAction], tuple[bool, Optional[str], Optional[str]]]``
    完全一致；每次调用记录到 ``self.calls``，返回 ``(True, 新状态摘要, dry_run 说明)``。
    状态摘要随调用次数确定性推进，便于编排器完成预测编码验证与闭环判定。
    """

    def __init__(self) -> None:
        self.allow_real_input: bool = False
        self.real_input_sent: bool = False
        self.calls: list[ProposedAction] = []

    def __call__(self, action: ProposedAction) -> tuple[bool, Optional[str], Optional[str]]:
        self.calls.append(action)
        step_no = len(self.calls)
        digest = f"dry_state_{step_no}_{proposal_digest(action)[:12]}"
        at = normalize_action_type(action.action_type)
        return True, digest, f"dry_run: simulated {at}@{action.target_key} (no OS input)"


class CognitiveOrchestrator:
    """把 working_memory / episodic / stagnation_guard / 安全闸串成完整认知回路。

    全部状态变更持 threading.RLock；executor / planner / approval_checker 在锁外
    调用（可重入安全，外部回调可并发查询 snapshot）。本包绝不自带真实键鼠、
    绝不调用任何大模型 API：planner 与 executor 均为外部注入 callable。
    """

    def __init__(
        self,
        working_memory: WorkingMemory,
        episodic: EpisodicMemory,
        stagnation: StagnationGuard,
        config: CognitiveConfig,
        executor: Executor,
        approval_checker: Optional[ApprovalChecker] = None,
        stagnation_observe_fn: Optional[ObserveFn] = None,
        state_reader: Optional[Callable[[], str]] = None,
    ) -> None:
        if not isinstance(working_memory, WorkingMemory):
            raise TypeError("working_memory must be a neurocu WorkingMemory instance")
        if not isinstance(episodic, EpisodicMemory):
            raise TypeError("episodic must be a neurocu EpisodicMemory instance")
        if not isinstance(stagnation, StagnationGuard):
            raise TypeError("stagnation must be a neurocu StagnationGuard instance")
        if not isinstance(config, CognitiveConfig):
            raise TypeError("config must be a CognitiveConfig")
        if not callable(executor):
            raise TypeError("executor must be callable")
        if approval_checker is not None and not callable(approval_checker):
            raise TypeError("approval_checker must be callable or None")
        if stagnation_observe_fn is not None and not callable(stagnation_observe_fn):
            raise TypeError("stagnation_observe_fn must be callable or None")
        if state_reader is not None and not callable(state_reader):
            raise TypeError("state_reader must be callable or None")
        self.working_memory = working_memory
        self.episodic = episodic
        self.stagnation = stagnation
        self.config = config
        self.executor = executor
        self.approval_checker = approval_checker
        self.state_reader = state_reader
        # 默认 observe 包装：把已执行动作包装为主树 StepObservation 喂给 stagnation.observe。
        # 真实签名（已只读核实 guard.py）：observe(step: StepObservation) -> StagnationVerdict，
        # StepObservation(action_type, target_key, text="", state_digest=None, timestamp=0.0, ok=True)。
        self._observe_fn: ObserveFn = (
            stagnation_observe_fn if stagnation_observe_fn is not None
            else stagnation.observe
        )
        self._lock = threading.RLock()
        self._reset_episode_state()

    @classmethod
    def create_default(
        cls,
        *,
        config: Optional[CognitiveConfig] = None,
        executor: Optional[Executor] = None,
        working_memory: Optional[WorkingMemory] = None,
        episodic: Optional[EpisodicMemory] = None,
        stagnation: Optional[StagnationGuard] = None,
        approval_checker: Optional[ApprovalChecker] = None,
        stagnation_observe_fn: Optional[ObserveFn] = None,
        state_reader: Optional[Callable[[], str]] = None,
    ) -> "CognitiveOrchestrator":
        """一键构造安全离线编排器：所有协作者可选覆盖，默认零真实键鼠。

        未传入的依赖使用与主树单测一致的默认实例（``CognitiveConfig()``、
        ``WorkingMemory()``、``EpisodicMemory()``、``StagnationGuard()``）；
        ``executor`` 为 None 时使用内置 ``CognitiveDryRunExecutor``（纯内存模拟）。

        用法示例：
            orch = CognitiveOrchestrator.create_default()
            res = orch.run_episode("模拟保存", lambda ctx: ProposedAction("click", "保存"))
        """
        return cls(
            working_memory=working_memory if working_memory is not None else WorkingMemory(),
            episodic=episodic if episodic is not None else EpisodicMemory(),
            stagnation=stagnation if stagnation is not None else StagnationGuard(),
            config=config if config is not None else CognitiveConfig(),
            executor=executor if executor is not None else CognitiveDryRunExecutor(),
            approval_checker=approval_checker,
            stagnation_observe_fn=stagnation_observe_fn,
            state_reader=state_reader,
        )

    # ------------------------------------------------------------------
    def _reset_episode_state(self) -> None:
        self._last_verdict: StagnationVerdict = _OK_VERDICT
        self._last_state_digest: Optional[str] = None
        self._last_gate: str = ""
        self._last_lesson: str = ""
        self._blocked_fps: set[str] = set()
        self._stagnation_fp: str = ""
        self._stagnation_active: bool = False
        self._consecutive_stag_blocks: int = 0
        self._max_consecutive_stag_blocks: int = 3
        self._auto_trace_ids: set[str] = set()
        self._traces: list[StepTrace] = []
        self._steps_run = 0
        self._executed_count = 0
        self._blocked_count = 0
        self._status = ""
        self._halt_reason = ""
        self._goal = ""
        self._episode_active = False

    # ------------------------------------------------------------------
    # 安全闸（先审后行；返回拦截决策字符串，None 表示放行）
    # ------------------------------------------------------------------
    def _gate_whitelist(self, action: ProposedAction) -> Optional[str]:
        at = normalize_action_type(action.action_type)
        if at not in self.config.allowed_action_types:
            return GATE_BLOCKED_WHITELIST
        return None

    def _gate_forbidden(self, action: ProposedAction) -> Optional[str]:
        for word in self.config.forbidden_targets:
            if word and word in action.target_key:
                return GATE_BLOCKED_FORBIDDEN
        return None

    def _gate_approval(self, action: ProposedAction) -> Optional[str]:
        at = normalize_action_type(action.action_type)
        if at not in self.config.require_approval_for:
            return None
        # fail-closed：无 checker 一律拦截；无 token 一律拦截；checker 异常/False 拦截。
        if self.approval_checker is None:
            return GATE_NEEDS_APPROVAL
        token = action.meta.get("approval_token")
        if token is None or token == "":
            return GATE_NEEDS_APPROVAL
        try:
            ok = self.approval_checker(action, token)
        except Exception:
            return GATE_NEEDS_APPROVAL
        if ok is not True:
            return GATE_NEEDS_APPROVAL
        return None

    def _gate_stagnation(self, action: ProposedAction) -> Optional[str]:
        """用上一执行步缓存的 verdict 做门控（绝不二次 observe）。

        - halt_for_review：立即熔断（调用方负责停机）。
        - switch_strategy：同一指纹的重复提议直接拦截，逼 planner 换策略。
        - 本 episode 内已被停滞拦截过的指纹：无状态拦截（不触碰主树计数）。
        """
        verdict = self._last_verdict
        if verdict.level == "halt_for_review":
            return GATE_HALTED
        fp = proposal_digest(action)
        # 停滞激活期间：导致停滞的动作指纹再次提议 → 直接抑制（0 执行），
        # 逼 planner 换策略。用缓存 verdict + 无状态指纹比对，绝不二次 observe。
        if self._stagnation_active and self._stagnation_fp and fp == self._stagnation_fp:
            return GATE_BLOCKED_STAGNATION
        # 本 episode 内已被停滞拦截过的指纹：无状态拦截（不触碰主树计数）。
        if fp in self._blocked_fps:
            return GATE_BLOCKED_STAGNATION
        return None

    # ------------------------------------------------------------------
    def _build_context(self, hint_tags: list[str], step_index: int, retries: int) -> dict[str, Any]:
        """planner 输入：脱敏上下文包 + caution 经验 + goal + 上次门控反馈 + 停滞建议。"""
        digest = self._last_state_digest
        ui_sig = f"state:{_state_fp(digest)}" if digest is not None else ""
        packet = self.working_memory.build_context_packet(
            max_steps=5, max_traces=3, episodic=self.episodic,
            current_query_tags=hint_tags, current_ui=ui_sig, goal=self._goal,
        )
        hits = self.episodic.retrieve(
            query_tags=hint_tags, query_ui_signature=ui_sig,
            goal=self._goal, top_k=3,
        )
        # 只把与当前情境标签相关的经验作为「被复用经验」参与成败反馈，
        # 避免无关经验被误计反馈（标签交集非空；无 hint 标签时不视为复用）。
        hint_set = {t.strip().lower() for t in hint_tags if isinstance(t, str) and t.strip()}
        experiences = [
            {"trace_id": h.trace_id, "score": round(float(h.score), 6),
             "caution": bool(h.caution), "lesson": truncate_summary(h.lesson, 120),
             "outcome": h.outcome,
             "reused": bool(hint_set and hint_set.intersection(h.context_tags))}
            for h in hits
        ]
        verdict = self._last_verdict
        return {
            "goal": self._goal,
            "step_index": step_index,
            "retries_used": retries,
            "max_plan_retries_per_step": self.config.max_plan_retries_per_step,
            "context_packet": packet,
            "experiences": experiences,
            "has_caution": any(e["caution"] for e in experiences),
            "last_gate_decision": self._last_gate,
            "last_lesson": self._last_lesson,
            "stagnation_level": verdict.level,
            "stagnation_stagnant": bool(verdict.stagnant),
            "stagnation_reason": verdict.reason_code,
            "stagnation_suggestion": verdict.suggested_strategy,
            "state_digest_fp": _state_fp(digest) if digest is not None else "",
        }

    # ------------------------------------------------------------------
    def _observe_executed(
        self, action: ProposedAction, ok: bool, next_digest: Optional[str], step_index: int,
    ) -> StagnationVerdict:
        """真实执行后唯一一次 observe（主树内部状态每个执行步只推进一次）。"""
        obs = StepObservation(
            action_type=action.action_type, target_key=action.target_key,
            text=action.text, state_digest=next_digest,
            timestamp=time.monotonic(), ok=ok,
        )
        verdict = self._observe_fn(obs)
        if not isinstance(verdict, StagnationVerdict):
            raise TypeError("stagnation_observe_fn must return a StagnationVerdict")
        return verdict

    def _learn(
        self, action: ProposedAction, ok: bool, state_changed: bool,
        note: str, hint_tags: list[str], step_index: int, reused_ids: list[str],
    ) -> str:
        """预测编码验证 + 反馈学习，返回 lesson_note（已脱敏截断）。

        - 成功且状态推进：对被检索复用的经验 record_feedback(True)，并清理工作记忆
          未闭环子目标（pop_subgoal）。
        - 失败或状态未推进：仅当本次动作是「重复已停滞指纹」时才给复用经验记失败
          （连续重试同一失败经验 → 主树检索权重下调）；换策略的新动作无进展只记
          新坑教训，不惩罚旧经验。首次遇到的新坑自动 add_trace 记录 failure 教训。
        """
        parts: list[str] = []
        good = ok and state_changed
        repeated_stagnant = proposal_digest(action) == self._stagnation_fp and bool(self._stagnation_fp)
        for tid in reused_ids:
            if good:
                try:
                    self.episodic.record_feedback(tid, True)
                except KeyError:
                    continue
                parts.append(f"feedback(+):{tid}")
            elif repeated_stagnant:
                try:
                    self.episodic.record_feedback(tid, False)
                except KeyError:
                    continue
                parts.append(f"feedback(-):{tid}")
        if good:
            popped = self.working_memory.pop_subgoal()
            if popped is not None:
                parts.append("subgoal_closed")
        else:
            fp = proposal_digest(action)[:12]
            tid = f"auto_lesson_{fp}"
            if tid not in self._auto_trace_ids:
                digest = self._last_state_digest
                ui_sig = f"state:{_state_fp(digest)}" if digest is not None else ""
                lesson = truncate_summary(
                    f"动作 {normalize_action_type(action.action_type)}@{action.target_key} "
                    f"未达成预期（ok={ok}, state_changed={state_changed}）：{note}",
                    _MAX_LESSON,
                )
                try:
                    self.episodic.add_trace(
                        trace_id=tid, context_tags=hint_tags or ["cognitive_loop"],
                        ui_signature=ui_sig, goal=self._goal,
                        outcome="failure", lesson=lesson,
                    )
                    self._auto_trace_ids.add(tid)
                    parts.append(f"new_lesson:{tid}")
                except ValueError:
                    self._auto_trace_ids.add(tid)
        return truncate_summary("; ".join(parts) if parts else ("ok" if good else "no_progress"), _MAX_LESSON)

    # ------------------------------------------------------------------
    def run_episode(
        self,
        initial_goal: str,
        planner: Planner,
        context_hint_tags: Optional[list[str]] = None,
    ) -> EpisodeResult:
        """运行一幕认知回路。硬预算 max_steps 到顶必停；halt_for_review 立即熔断。"""
        if not isinstance(initial_goal, str) or not initial_goal:
            raise ValueError("initial_goal must be non-empty str")
        if not callable(planner):
            raise TypeError("planner must be callable")
        hint_tags = list(context_hint_tags) if context_hint_tags is not None else []
        with self._lock:
            if self._episode_active:
                raise RuntimeError("episode already running on this orchestrator")
            self._reset_episode_state()
            self._episode_active = True
            self._goal = initial_goal
        try:
            return self._run_locked(initial_goal, planner, hint_tags)
        finally:
            with self._lock:
                self._episode_active = False

    def _run_locked(self, goal: str, planner: Planner, hint_tags: list[str]) -> EpisodeResult:
        cfg = self.config
        # 感知定向：读取初始状态摘要（可注入 state_reader；缺省为 None 不可得）。
        if self.state_reader is not None:
            try:
                init_digest = self.state_reader()
            except Exception:
                init_digest = None
            if isinstance(init_digest, str) and init_digest:
                with self._lock:
                    self._last_state_digest = init_digest
        self.working_memory.push_subgoal(goal)

        status = "budget_exhausted"
        halt_reason = ""
        for step_index in range(cfg.max_steps):
            retries = 0
            trace: Optional[StepTrace] = None
            # 步首无状态停滞预检（任务书④的正确实现方式之一）：上一执行步缓存的
            # verdict 若已 halt_for_review → 立即熔断，不请 planner、不烧执行。
            # 绝不在此调用 observe——主树状态每个真实执行步只推进一次。
            if self._last_verdict.level == "halt_for_review":
                trace = self._make_trace(
                    step_index, None, GATE_HALTED, retries, lesson="halt_for_review",
                )
                status = "halted_for_review"
                halt_reason = self._last_verdict.reason_code
                self._traces_append(trace)
                with self._lock:
                    self._steps_run = step_index + 1
                break
            while True:
                ctx = self._build_context(hint_tags, step_index, retries)
                # planner 在锁外调用：返回 None/抛异常 → planner_stopped 立即终止。
                try:
                    proposal = planner(ctx)
                except Exception as exc:
                    trace = self._make_trace(
                        step_index, None, GATE_PLANNER_ERROR, retries,
                        lesson=f"planner_error:{type(exc).__name__}",
                    )
                    status = "planner_stopped"
                    break
                if proposal is None:
                    trace = self._make_trace(
                        step_index, None, GATE_PLANNER_EMPTY, retries, lesson="planner_empty",
                    )
                    status = "planner_stopped"
                    break
                if not isinstance(proposal, ProposedAction):
                    trace = self._make_trace(
                        step_index, None, GATE_PLANNER_INVALID, retries,
                        lesson=f"planner_invalid:{type(proposal).__name__}",
                    )
                    status = "planner_stopped"
                    break

                gate = (
                    self._gate_whitelist(proposal)
                    or self._gate_forbidden(proposal)
                    or self._gate_approval(proposal)
                    or self._gate_stagnation(proposal)
                )
                if gate == GATE_HALTED:
                    trace = self._make_trace(
                        step_index, proposal, GATE_HALTED, retries,
                        lesson="halt_for_review",
                    )
                    status = "halted_for_review"
                    halt_reason = self._last_verdict.reason_code
                    break
                if gate is not None:
                    # 拦截：0 执行。仅停滞拦截记录指纹（无状态重复拦截用）；
                    # 白名单/禁区/审批拦截不记指纹——补齐审批后同一动作应可放行。
                    with self._lock:
                        if gate == GATE_BLOCKED_STAGNATION:
                            self._blocked_fps.add(proposal_digest(proposal))
                            self._consecutive_stag_blocks += 1
                        else:
                            self._consecutive_stag_blocks = 0
                        self._blocked_count += 1
                        self._last_gate = gate
                        self._last_lesson = f"blocked:{gate}"
                    trace = self._make_trace(
                        step_index, proposal, gate, retries, lesson=f"blocked:{gate}",
                    )
                    # 连续多步同一指纹被停滞抑制、planner 拒绝换策略 → 熔断停机
                    # 转人工复核（与主树 halt_for_review 语义一致，绝不无限烧预算）。
                    if (
                        gate == GATE_BLOCKED_STAGNATION
                        and self._consecutive_stag_blocks >= self._max_consecutive_stag_blocks
                    ):
                        status = "halted_for_review"
                        halt_reason = "planner_refused_strategy_switch"
                        break
                    # 重试语义：安全拦截允许 planner 在同一步内换策略/补审批重试；
                    # 停滞拦截直接结束本步（下一步 planner 收到换策略建议）。
                    if (
                        retries < cfg.max_plan_retries_per_step
                        and gate != GATE_BLOCKED_STAGNATION
                    ):
                        retries += 1
                        self._traces_append(trace)
                        trace = None
                        continue
                    break

                # ---- 安全门全部放行后才调用 executor（先审后行）----
                # 停滞抑制兜底：verdict 已升级且 planner 仍提议同一停滞指纹 →
                # 拦截（0 执行），不依赖 planner 自觉换策略。无状态指纹比对，
                # 绝不二次 observe。
                if (
                    self._stagnation_active
                    and self._stagnation_fp
                    and proposal_digest(proposal) == self._stagnation_fp
                ):
                    with self._lock:
                        self._blocked_fps.add(proposal_digest(proposal))
                        self._blocked_count += 1
                        self._consecutive_stag_blocks += 1
                        self._last_gate = GATE_BLOCKED_STAGNATION
                        self._last_lesson = "blocked:stagnation_repeat"
                    trace = self._make_trace(
                        step_index, proposal, GATE_BLOCKED_STAGNATION, retries,
                        lesson="blocked:stagnation_repeat",
                    )
                    if self._consecutive_stag_blocks >= self._max_consecutive_stag_blocks:
                        status = "halted_for_review"
                        halt_reason = "planner_refused_strategy_switch"
                    break
                with self._lock:
                    self._consecutive_stag_blocks = 0
                prev_digest = self._last_state_digest
                try:
                    result = self.executor(proposal)
                except Exception as exc:
                    result = (False, None, f"executor_error:{type(exc).__name__}")
                ok, next_digest, note = self._normalize_exec_result(result)
                # 预测编码验证：有基线时比较摘要差异；无基线（初始状态不可得）时
                # executor 报告了新状态摘要即视为观测到状态变化。
                state_changed = ok and next_digest is not None and (
                    prev_digest is None or next_digest != prev_digest
                )
                with self._lock:
                    self._executed_count += 1
                # 唯一一次 observe：真实执行步推进主树停滞状态。
                verdict = self._observe_executed(proposal, ok, next_digest, step_index)
                with self._lock:
                    self._last_verdict = verdict
                    self._last_state_digest = next_digest if next_digest is not None else prev_digest
                    if verdict.level in ("switch_strategy", "halt_for_review"):
                        # 记录导致停滞升级的动作指纹：后续同一指纹的再次提议一律
                        # 无状态抑制（0 执行），逼 planner 换策略；不二次 observe。
                        fp_exec = proposal_digest(proposal)
                        self._stagnation_fp = fp_exec
                        self._stagnation_active = True
                        self._blocked_fps.add(fp_exec)
                    elif verdict.level == "ok" and not verdict.stagnant:
                        # 主树确认恢复（连续真实推进达标）→ 解除停滞抑制。
                        self._stagnation_active = False
                        self._stagnation_fp = ""
                # 工作记忆入库（脱敏摘要，不含 text 明文）。
                outcome = "success" if (ok and state_changed) else ("failure" if not ok else "partial")
                self.working_memory.remember_step(
                    action_type=normalize_action_type(proposal.action_type),
                    target_summary=proposal_summary(proposal),
                    outcome=outcome, state_digest=next_digest,
                )
                # 反馈学习：复用经验成败计数 + 新坑自动教训。
                reused_ids = [e["trace_id"] for e in ctx["experiences"] if e["reused"]]
                lesson = self._learn(
                    proposal, ok, state_changed, note or "", hint_tags, step_index, reused_ids,
                )
                with self._lock:
                    self._last_gate = GATE_EXECUTED
                    self._last_lesson = lesson
                trace = self._make_trace(
                    step_index, proposal, GATE_EXECUTED, retries,
                    lesson=lesson, executed=True, state_changed=state_changed,
                    stagnation_level=verdict.level,
                )
                if verdict.level == "halt_for_review":
                    status = "halted_for_review"
                    halt_reason = verdict.reason_code
                elif ok and state_changed:
                    # 完成判定（预测编码验证）：动作成功 + 状态摘要真实推进。
                    # 停滞升级后换策略的新动作只要真实推进状态即可闭环；
                    # 状态未推进的「假成功」（ok 但摘要不变）绝不宣告完成。
                    status = "completed"
                break

            if trace is not None:
                self._traces_append(trace)
            with self._lock:
                self._steps_run = step_index + 1
            if status in ("planner_stopped", "halted_for_review", "completed"):
                break

        with self._lock:
            self._status = status
            self._halt_reason = halt_reason
            return EpisodeResult(
                status=status, steps_run=self._steps_run,
                executed_count=self._executed_count, blocked_count=self._blocked_count,
                traces=list(self._traces), goal=goal, halt_reason=halt_reason,
            )

    # ------------------------------------------------------------------
    @staticmethod
    def _normalize_exec_result(result: Any) -> tuple[bool, Optional[str], str]:
        if (
            not isinstance(result, tuple) or len(result) != 3
            or not isinstance(result[0], bool)
            or not (result[1] is None or isinstance(result[1], str))
        ):
            return False, None, "executor_bad_result"
        note = result[2] if isinstance(result[2], str) else ""
        return result[0], result[1], truncate_summary(note, _MAX_NOTE)

    def _make_trace(
        self, step_index: int, action: Optional[ProposedAction], gate: str, retries: int,
        lesson: str, executed: bool = False, state_changed: bool = False,
        stagnation_level: str = "",
    ) -> StepTrace:
        with self._lock:
            level = stagnation_level or self._last_verdict.level
        if action is None:
            return StepTrace(
                step_index=step_index, proposal_summary="(no proposal)",
                gate_decision=gate, executed=executed, state_changed=state_changed,
                lesson_note=truncate_summary(lesson, _MAX_LESSON), stagnation_level=level,
                retries=retries,
            )
        return StepTrace(
            step_index=step_index, proposal_summary=proposal_summary(action),
            gate_decision=gate, executed=executed, state_changed=state_changed,
            lesson_note=truncate_summary(lesson, _MAX_LESSON), stagnation_level=level,
            action_type=normalize_action_type(action.action_type),
            target_key=action.target_key, retries=retries,
            proposal_fp=proposal_digest(action),
        )

    def _traces_append(self, trace: StepTrace) -> None:
        with self._lock:
            self._traces.append(trace)
            # 只有停滞拦截才记指纹（无状态重复拦截用）；安全拦截不记，
            # 保证补齐审批令牌后同一动作可正常放行。
            if trace.gate_decision == GATE_BLOCKED_STAGNATION and trace.proposal_fp:
                self._blocked_fps.add(trace.proposal_fp)

    # ------------------------------------------------------------------
    def snapshot(self) -> dict[str, Any]:
        """并发安全只读快照（JSON 可序列化，零敏感明文）。"""
        with self._lock:
            return {
                "episode_active": self._episode_active,
                "status": self._status,
                "goal": self._goal,
                "steps_run": self._steps_run,
                "executed_count": self._executed_count,
                "blocked_count": self._blocked_count,
                "last_gate_decision": self._last_gate,
                "stagnation_level": self._last_verdict.level,
                "stagnation_reason": self._last_verdict.reason_code,
                "halt_reason": self._halt_reason,
                "blocked_fingerprints": sorted(self._blocked_fps),
                "auto_lesson_ids": sorted(self._auto_trace_ids),
                "traces": [t.to_dict() for t in self._traces],
            }