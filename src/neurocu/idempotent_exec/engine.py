# -*- coding: utf-8 -*-
"""可断点续跑的幂等 GUI 步骤事务执行器（纯标准库）。"""
from __future__ import annotations

import copy
import threading
import time
from typing import Any, Callable, Iterable, Optional

from .types import (
    MemoKey,
    StepSpec,
    TxContext,
    make_idempotency_key,
    resolve_slots,
)


def _strict_equal(actual: Any, expected: Any) -> bool:
    """类型严格的递归相等：拒绝 bool 与 int 互判相等（Python 中 True == 1 会导致探针误判）。

    dict / list / tuple / set 逐层递归比较，嵌套容器内的 bool/int 同样严格分离；
    标量保持 ``actual == expected``（保留 1.0 == 1 的数值等价语义）。
    """
    if isinstance(actual, bool) or isinstance(expected, bool):
        return isinstance(actual, bool) and isinstance(expected, bool) and actual == expected
    if isinstance(actual, dict) or isinstance(expected, dict):
        if not (isinstance(actual, dict) and isinstance(expected, dict)):
            return False
        if len(actual) != len(expected):
            return False
        remaining = list(expected.keys())
        for k in actual.keys():
            hit = next((i for i, ek in enumerate(remaining) if _strict_equal(k, ek)), None)
            if hit is None:
                return False
            ek = remaining.pop(hit)
            if not _strict_equal(actual[k], expected[ek]):
                return False
        return True
    if isinstance(actual, (list, tuple)) or isinstance(expected, (list, tuple)):
        if type(actual) is not type(expected):
            return False
        if len(actual) != len(expected):
            return False
        return all(_strict_equal(a, e) for a, e in zip(actual, expected))
    if isinstance(actual, (set, frozenset)) or isinstance(expected, (set, frozenset)):
        if type(actual) is not type(expected) or len(actual) != len(expected):
            return False
        remaining = list(expected)
        for a in actual:
            hit = next((i for i, e in enumerate(remaining) if _strict_equal(a, e)), None)
            if hit is None:
                return False
            remaining.pop(hit)
        return True
    return actual == expected


class ProbeError(ValueError):
    """未知或格式错误的幂等探针。"""


class IdempotentTransactionRunner:
    """按幂等探针 + checkpoint 执行多步 GUI 事务，避免重复副作用。

    核心不变量：
    - 每步执行前先 ``observe()`` 跑 `precondition_probe`，已达目标直接跳过；
    - 每次 ``execute()`` 后不轻信 ``ok=True/False``，再用探针核验世界状态；
      未显式给探针时按动作目标字段推导默认后置核验（覆盖多字段与追加输入）；
    - 每次重试前重新探针，处理「动作其实进去了但状态延迟刷新」；
    - 任一步最终失败立即停止后续所有步骤（含保存/提交/支付）；
    - 失败时只对本次运行内**实际执行成功**且 `reversible=True` 且有 `compensate`
      的步骤逆序补偿（探针判定原本已完成而未执行的步骤不替外部状态擦除）；
      补偿失败或存在不可逆/无补偿步骤时标记人工核对。
    """

    def __init__(
        self,
        executor: Any,
        rollback_on_failure: bool = True,
        on_step_done: Optional[Callable[[str, TxContext], None]] = None,
        task_id: str = "tx",
        retry_settle_s: float = 0.01,
        extra_probe_checks: int = 2,
    ) -> None:
        self.executor = executor
        self.rollback_on_failure = bool(rollback_on_failure)
        self.on_step_done = on_step_done
        self.task_id = str(task_id)
        self.retry_settle_s = max(0.0, float(retry_settle_s))
        self.extra_probe_checks = max(0, int(extra_probe_checks))

    # ------------------------------------------------------------------ 探针
    @classmethod
    def evaluate_probe(cls, probe: dict[str, Any] | None, state: dict[str, Any]) -> bool:
        """用世界状态快照判定幂等效果是否已达成。格式错误抛 ``ProbeError``。"""
        if probe is None:
            return False
        if not isinstance(probe, dict):
            raise ProbeError(f"probe must be dict or None, got {type(probe).__name__}")
        if not isinstance(state, dict):
            raise ProbeError(f"state must be dict, got {type(state).__name__}")
        kind = str(probe.get("kind") or "").strip().lower()
        if kind == "field_equals":
            field = probe.get("field")
            fields = state.get("fields") or {}
            # 字段不存在时不允许与 expected=None 误判相等
            return field in fields and _strict_equal(fields[field], probe.get("expected"))
        if kind == "field_contains":
            fields = state.get("fields") or {}
            field = probe.get("field")
            expected = probe.get("expected")
            if field not in fields or fields[field] is None or expected is None or str(expected) == "":
                return False
            return str(expected) in str(fields[field])
        if kind == "window_exists":
            needle = str(probe.get("title_contains") or "")
            active = str(state.get("active_window_title") or "")
            windows = [str(w) for w in (state.get("windows") or [])]
            return bool(needle) and any(needle in t for t in [active] + windows)
        if kind == "text_present":
            needle = str(probe.get("text") or "")
            texts = [str(t) for t in (state.get("visible_texts") or [])]
            return bool(needle) and any(needle in t for t in texts)
        if kind == "and":
            subs = probe.get("probes")
            if not isinstance(subs, list) or not subs:
                raise ProbeError("'and' probe requires a non-empty 'probes' list")
            return all(cls.evaluate_probe(s, state) for s in subs)
        raise ProbeError(f"unknown probe kind: {kind!r}")

    @classmethod
    def _validate_probe_structure(cls, probe: dict[str, Any] | None) -> None:
        """在物理执行前静态校验探针结构，避免后置探针格式错误在动作已生效后裸崩。"""
        if probe is None:
            return
        if not isinstance(probe, dict):
            raise ProbeError(f"probe must be dict or None, got {type(probe).__name__}")
        kind = str(probe.get("kind") or "").strip().lower()
        if "${" in kind:
            return  # 待槽位解析后再校验
        if kind == "and":
            subs = probe.get("probes")
            if not isinstance(subs, list) or not subs:
                raise ProbeError("'and' probe requires a non-empty 'probes' list")
            for sub in subs:
                cls._validate_probe_structure(sub)
            return
        if kind not in {"field_equals", "field_contains", "window_exists", "text_present"}:
            raise ProbeError(f"unknown probe kind: {kind!r}")

    @classmethod
    def default_postcondition(
        cls,
        action: dict[str, Any],
        pre_state: dict[str, Any] | None,
        state: dict[str, Any],
        exec_result: dict[str, Any],
    ) -> bool:
        """未提供任何探针时的默认后置核验：优先核验动作声明的状态目标，不轻信 ok。"""
        op = str(action.get("op") or "")
        fields = state.get("fields") or {}
        pre_fields = (pre_state or {}).get("fields") or {}

        # 多字段表单动作：所有目标字段都必须达成，缺一个即未达成
        if isinstance(action.get("fields"), dict) and action["fields"]:
            for f, expected in action["fields"].items():
                if f not in fields or not _strict_equal(fields[f], expected):
                    return False
            return True

        field = action.get("field")
        if field is not None and "value" in action:
            value = action["value"]
            if op == "type_text":
                if field not in fields or fields[field] is None:
                    return False
                actual = str(fields[field])
                if pre_state is not None and field in pre_fields:
                    # type_text 是追加语义：核验追加后精确等于 原值+新值，而非只 endswith
                    expected_after = str(pre_fields.get(field) or "") + str(value)
                    return actual == expected_after
                return actual.endswith(str(value)) and str(value) != ""
            # set_field 等赋值动作：精确相等（类型严格，防 True/1 误判）
            return field in fields and _strict_equal(fields[field], value)

        if action.get("window_title"):
            return cls.evaluate_probe(
                {"kind": "window_exists", "title_contains": str(action["window_title"])}, state
            )
        # 无明确状态目标可核验（如纯点击按钮且无探针），最后手段才参考回执
        return bool(exec_result.get("ok"))

    def check_postcondition(
        self,
        step: StepSpec,
        probe: dict[str, Any] | None,
        action: dict[str, Any],
        post_probe: dict[str, Any] | None,
        pre_state: dict[str, Any] | None,
        state: dict[str, Any],
        exec_result: dict[str, Any],
    ) -> bool:
        if post_probe is not None:
            return self.evaluate_probe(post_probe, state)
        if probe is not None:
            return self.evaluate_probe(probe, state)
        return self.default_postcondition(action, pre_state, state, exec_result)

    def _emit(self, ctx: TxContext, event: str, step_id: str, **details: Any) -> None:
        ctx.add_event({"event": event, "step_id": step_id, **copy.deepcopy(details)})

    def _mark_done(self, step: StepSpec, ctx: TxContext) -> None:
        ctx.completed_steps.add(step.step_id)
        if self.on_step_done is not None:
            self.on_step_done(step.step_id, ctx)

    @staticmethod
    def _slot_table(ctx: TxContext) -> dict[str, Any]:
        table = dict(ctx.step_outputs)
        table.update(ctx.slots)  # 显式 slots 优先
        return table

    def _resolve_step(self, step: StepSpec, ctx: TxContext) -> tuple[dict, dict | None, dict | None, dict | None]:
        table = self._slot_table(ctx)
        action = resolve_slots(step.action, table)
        probe = resolve_slots(step.precondition_probe, table) if step.precondition_probe else None
        post_probe = resolve_slots(step.postcondition, table) if step.postcondition else None
        compensate = resolve_slots(step.compensate, table) if step.compensate else None
        return action, probe, compensate, post_probe

    def _call_execute(self, action: dict[str, Any], step_id: str) -> dict[str, Any]:
        """调用底层执行器；若套了幂等包装器则传入 task_id/step_id 防止跨步骤误去重。"""
        if isinstance(self.executor, IdempotentExecutorWrapper):
            res = self.executor.execute(
                copy.deepcopy(action), task_id=self.task_id, step_id=step_id
            )
        else:
            res = self.executor.execute(copy.deepcopy(action))
        if not isinstance(res, dict):
            return {"ok": False, "error": f"non-dict executor result: {type(res).__name__}", "outputs": {}}
        return res

    # ------------------------------------------------------------------ 主流程
    def run(
        self,
        steps: Iterable[StepSpec],
        ctx: TxContext,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        step_list = list(steps)
        for s in step_list:
            if not isinstance(s, StepSpec):
                raise TypeError("steps must contain StepSpec instances")
        ids = [s.step_id for s in step_list]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate step_id in transaction")
        for s in step_list:
            for pval in (s.precondition_probe, s.postcondition):
                if isinstance(pval, dict):
                    self._validate_probe_structure(pval)

        executed = 0
        skipped_probe = 0
        skipped_checkpoint = 0
        failed_step: Optional[str] = None
        uncertain_failed_step: Optional[str] = None
        executed_this_run: list[StepSpec] = []  # 仅本 run 实际执行成功的步骤才参与补偿
        compensated_steps: list[str] = []
        receipt_lost_recovered = 0
        delayed_refresh_recovered = 0
        physical_execute_calls = 0

        for step in step_list:
            # 1) checkpoint 已完成 -> 直接跳过，绝不重复执行（槽位缺失也不得阻断续跑）
            if step.step_id in ctx.completed_steps:
                self._emit(ctx, "STEP_BEGIN", step.step_id, action=step.action,
                           probe=step.precondition_probe, dry_run=dry_run)
                skipped_checkpoint += 1
                self._emit(ctx, "SKIP_CHECKPOINT_DONE", step.step_id)
                continue
            action, probe, compensate, post_probe = self._resolve_step(step, ctx)
            self._validate_probe_structure(probe)
            self._validate_probe_structure(post_probe)
            self._emit(ctx, "STEP_BEGIN", step.step_id, action=action, probe=probe, dry_run=dry_run)

            # 2) 前置探针：世界已达目标 -> 跳过执行（经典回执丢失恢复）
            # 注意：observe 异常与探针格式错误分开处理，ProbeError 不被吞掉
            pre_state = None
            for _observe_try in range(2):
                try:
                    pre_state = self.executor.observe()
                except Exception as exc:  # noqa: BLE001 - 观察 I/O 失败按未达成处理并记录
                    self._emit(ctx, "PROBE_OBSERVE_ERROR", step.step_id, error=f"{type(exc).__name__}: {exc}")
                    pre_state = None
                if isinstance(pre_state, dict):
                    break
                pre_state = None
            if probe is not None and pre_state is None:
                failed_step = step.step_id
                self._emit(ctx, "PROBE_UNAVAILABLE_STOP", step.step_id,
                           reason="precondition_probe_unobservable")
                break
            already = self.evaluate_probe(probe, pre_state) if (probe is not None and pre_state is not None) else False
            if already:
                skipped_probe += 1
                self._record_done(step, ctx, value=self._probe_output_value(probe))
                self._emit(ctx, "SKIP_ALREADY_DONE_BY_PROBE", step.step_id)
                continue

            # 3) dry_run：只读观察，绝不调用 execute
            if dry_run:
                self._emit(ctx, "DRY_RUN_SKIP_EXECUTE", step.step_id, action=action)
                continue

            # 4) 执行 + 后置核验 + 重试前重新探针
            done = False
            res: dict[str, Any] = {}
            step_pre_state = pre_state  # 固定为首次执行前状态，供默认后置核验做精确追加判定
            uncertain_execution = False
            for attempt in range(1, step.max_attempts + 1):
                try:
                    res = self._call_execute(action, step.step_id)
                except Exception as exc:  # noqa: BLE001 - 执行器异常视为未核验，允许重试
                    res = {"ok": False, "error": f"{type(exc).__name__}: {exc}", "outputs": {}}
                physical_execute_calls += 1
                ok_flag = bool(res.get("ok"))

                post_state = None
                try:
                    post_state = self.executor.observe()
                except Exception as exc:  # noqa: BLE001
                    self._emit(ctx, "POST_PROBE_ERROR", step.step_id,
                               attempt=attempt, error=f"{type(exc).__name__}: {exc}")
                if not isinstance(post_state, dict):
                    if post_state is not None:
                        self._emit(ctx, "POST_PROBE_ERROR", step.step_id, attempt=attempt,
                                   error=f"invalid state type: {type(post_state).__name__}")
                    post_state = None
                post_ok = (
                    self.check_postcondition(step, probe, action, post_probe, step_pre_state, post_state, res)
                    if post_state is not None else False
                )

                if post_ok:
                    done = True
                    executed += 1
                    event = "EXECUTED_VERIFIED" if ok_flag else "EXECUTED_RECEIPT_LOST_RECOVERED"
                    if not ok_flag:
                        receipt_lost_recovered += 1
                    self._emit(ctx, event, step.step_id, attempt=attempt,
                               execute_ok=ok_flag, execute_error=res.get("error"))
                    break

                self._emit(ctx, "ATTEMPT_UNVERIFIED", step.step_id, attempt=attempt,
                           execute_ok=ok_flag, execute_error=res.get("error"))
                if attempt < step.max_attempts:
                    # 重试前重新探针（含多次 settle 后复查），防止慢刷新导致重复输入；
                    # 若幂等前置探针已确认动作目标达成，即使显式 postcondition 尚未满足也绝不再执行一次
                    # 物理动作（防重复输入/重复发送）。
                    recovered = False
                    observed_valid = False
                    for check_idx in range(1 + self.extra_probe_checks):
                        if self.retry_settle_s > 0:
                            time.sleep(self.retry_settle_s)
                        retry_state = None
                        try:
                            retry_state = self.executor.observe()
                        except Exception as exc:  # noqa: BLE001
                            self._emit(ctx, "RETRY_PROBE_ERROR", step.step_id,
                                       attempt=attempt, error=f"{type(exc).__name__}: {exc}")
                        if not isinstance(retry_state, dict):
                            if retry_state is not None:
                                self._emit(ctx, "RETRY_PROBE_ERROR", step.step_id, attempt=attempt,
                                           error=f"invalid state type: {type(retry_state).__name__}")
                            continue
                        observed_valid = True
                        retry_ok = False
                        if post_probe is not None and self.evaluate_probe(post_probe, retry_state):
                            retry_ok = True
                        if not retry_ok and probe is not None and self.evaluate_probe(probe, retry_state):
                            retry_ok = True
                        if not retry_ok and post_probe is None and probe is None:
                            retry_ok = self.check_postcondition(
                                step, probe, action, post_probe, step_pre_state, retry_state, res
                            )
                        if retry_ok:
                            done = True
                            executed += 1
                            delayed_refresh_recovered += 1
                            recovered = True
                            self._emit(ctx, "DELAYED_REFRESH_RECOVERED", step.step_id,
                                       attempt=attempt, probe_check=check_idx, execute_ok=ok_flag)
                            break
                    if recovered:
                        break
                    if not observed_valid:
                        uncertain_execution = True
                        self._emit(ctx, "POST_PROBE_UNAVAILABLE_STOP", step.step_id,
                                   attempt=attempt, reason="no_valid_state_after_execute")
                        break
                elif post_state is None:
                    uncertain_execution = True

            if not done:
                failed_step = step.step_id
                if uncertain_execution:
                    uncertain_failed_step = step.step_id
                self._emit(ctx, "FAILED_STOPPED", step.step_id,
                           max_attempts=step.max_attempts,
                           reason=("post_probe_unavailable" if uncertain_execution
                                   else "postcondition_never_matched"))
                break

            # 5) 步骤完成：记录输出与 checkpoint 回调
            value = self._step_output_value(action, probe, res)
            self._record_done(step, ctx, value=value)
            executed_this_run.append(step)

        partial_manual_review = False
        if failed_step is not None:
            manual_reason: list[str] = []
            if self.rollback_on_failure and not dry_run:
                for prev in reversed(executed_this_run):
                    prev_comp = self._resolve_step(prev, ctx)[2]
                    if prev.reversible and prev_comp:
                        try:
                            c_res = self._call_execute(prev_comp, f"{prev.step_id}#compensate")
                        except Exception as exc:  # noqa: BLE001
                            c_res = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                        physical_execute_calls += 1
                        comp_ok = bool(c_res.get("ok"))
                        if comp_ok:
                            compensated_steps.append(prev.step_id)
                            ctx.completed_steps.discard(prev.step_id)  # 已撤销，后续需重新执行
                            self._emit(ctx, "COMPENSATED", prev.step_id, action=prev_comp,
                                       ok=True, error=None)
                        else:
                            manual_reason.append(prev.step_id)
                            self._emit(ctx, "COMPENSATE_FAILED", prev.step_id, action=prev_comp,
                                       ok=False, error=c_res.get("error"))
                    else:
                        manual_reason.append(prev.step_id)
            else:
                # 未做补偿回滚：所有本次实际执行且未撤销的步骤都保持生效，需人工核对
                manual_reason = [p.step_id for p in executed_this_run]
            if uncertain_failed_step and uncertain_failed_step not in manual_reason:
                # 动作已发出但后置状态不可观测，副作用是否生效未知，禁止假定未执行
                manual_reason.append(uncertain_failed_step)
            if manual_reason:
                partial_manual_review = True
                self._emit(ctx, "MANUAL_REVIEW_REQUIRED", failed_step,
                           unreversible_completed_steps=manual_reason,
                           reason="存在未撤销的不可逆/无补偿/补偿失败步骤，禁止盲目回滚")

        status = "dry_run_ok" if dry_run else ("failed_stopped" if failed_step else "completed")
        return {
            "status": status,
            "executed_count": executed,
            "skipped_already_done_count": skipped_probe,
            "skipped_checkpoint_count": skipped_checkpoint,
            "failed_step": failed_step,
            "partial_manual_review": partial_manual_review,
            "partial_completed_manual_review_required": partial_manual_review,
            "compensated_steps": compensated_steps,
            "completed_steps": sorted(ctx.completed_steps),
            "receipt_lost_recovered": receipt_lost_recovered,
            "delayed_refresh_recovered": delayed_refresh_recovered,
            "physical_execute_calls": physical_execute_calls,
            "events": copy.deepcopy(ctx.events),
        }

    def _record_done(self, step: StepSpec, ctx: TxContext, value: Any = None) -> None:
        ctx.completed_steps.add(step.step_id)
        if step.on_done_value_key:
            ctx.step_outputs[step.on_done_value_key] = copy.deepcopy(value)
        if self.on_step_done is not None:
            self.on_step_done(step.step_id, ctx)

    @staticmethod
    def _probe_output_value(probe: dict[str, Any] | None) -> Any:
        if isinstance(probe, dict) and "expected" in probe:
            return probe["expected"]
        return None

    @staticmethod
    def _step_output_value(action: dict[str, Any], probe: dict[str, Any] | None, res: dict[str, Any]) -> Any:
        outputs = res.get("outputs") if isinstance(res.get("outputs"), dict) else {}
        if "value" in outputs:
            return outputs["value"]
        if "action_value" in outputs:
            return outputs["action_value"]
        if isinstance(action, dict) and "value" in action:
            return action["value"]
        return IdempotentTransactionRunner._probe_output_value(probe)


class IdempotentExecutorWrapper:
    """双保险：同一幂等键在去重窗口内拦截完全相同的重复物理调用。

    默认只缓存 `ok=True` 的成功结果（`cache_failures=False`），避免把超时/瞬时
    失败缓存后阻挡真正需要的重试。
    """

    def __init__(
        self,
        executor: Any,
        dedupe_window_ms: float = 30_000.0,
        cache_failures: bool = False,
    ) -> None:
        self.executor = executor
        self.dedupe_window_ms = float(dedupe_window_ms)
        self.cache_failures = bool(cache_failures)
        self._cache: dict[str, tuple[float, dict[str, Any]]] = {}
        self._lock = threading.RLock()
        self._inflight: set[str] = set()
        self.dedupe_hits = 0
        self.physical_calls = 0

    def observe(self) -> dict[str, Any]:
        return self.executor.observe()

    def execute(
        self,
        action: dict[str, Any],
        *,
        task_id: str = "",
        step_id: str = "",
        idempotency_key: Optional[str] = None,
    ) -> dict[str, Any]:
        key = idempotency_key or make_idempotency_key(task_id, step_id, action)
        with self._lock:
            if key in self._inflight:
                return {"ok": False, "error": "reentrant_duplicate_blocked", "outputs": {}}
            now = time.monotonic()
            cached = self._cache.get(key)
            if cached is not None and self.dedupe_window_ms > 0:
                ts, result = cached
                if (now - ts) * 1000.0 <= self.dedupe_window_ms:
                    self.dedupe_hits += 1
                    return copy.deepcopy(result)
                self._cache.pop(key, None)
            self._inflight.add(key)
            try:
                result = self.executor.execute(copy.deepcopy(action))
                self.physical_calls += 1
                if self.cache_failures or (isinstance(result, dict) and result.get("ok")):
                    self._cache[key] = (time.monotonic(), copy.deepcopy(result))
                return copy.deepcopy(result)
            finally:
                self._inflight.discard(key)

    def key_for(self, task_id: str, step_id: str, action: dict[str, Any]) -> MemoKey:
        return MemoKey.from_action(task_id, step_id, action)
