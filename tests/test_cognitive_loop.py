# -*- coding: utf-8 -*-
"""cognitive_loop 单测（≥36 真实断言）。

全部用真主树类 WorkingMemory / EpisodicMemory / StagnationGuard 做集成，
executor 一律内存 Mock（零真实键鼠）。运行：
  PYTHONPATH=<主树src>;<本目录> PYTHONDONTWRITEBYTECODE=1 \
  C:/Python313/python.exe -B -m pytest tests -p no:cacheprovider -o addopts="" -q
"""
from __future__ import annotations

import json
import threading

import pytest

from neurocu.working_memory import WorkingMemory, EpisodicMemory, sanitize_meta
from neurocu.stagnation_guard import (
    StagnationGuard,
    StagnationConfig,
    StagnationVerdict,
    StepObservation,
)
from neurocu.contracts import ActionType, MotorAction, TargetRef
from neurocu.drivers.dry_run import DryRunDriver

import neurocu.cognitive_loop as cl
from neurocu.cognitive_loop import (
    CognitiveConfig,
    CognitiveOrchestrator,
    EpisodeResult,
    ProposedAction,
    RuleBasedSimPlanner,
    StepTrace,
    proposal_digest,
    proposal_summary,
)


# ---------------------------------------------------------------- 工具
class MockExecutor:
    """内存 Mock 执行器：记录每次调用；被拦截的动作绝不应出现在 calls 里。"""

    def __init__(self, handler=None):
        self.calls: list[ProposedAction] = []
        self._handler = handler or (lambda a: (True, "s_next", "ok"))

    def __call__(self, action: ProposedAction):
        self.calls.append(action)
        return self._handler(action)


def make_orch(executor=None, cfg=None, checker=None, ep=None, sg=None, wm=None,
              observe_fn=None, state_reader=None):
    executor = executor if executor is not None else MockExecutor()
    return CognitiveOrchestrator(
        working_memory=wm if wm is not None else WorkingMemory(),
        episodic=ep if ep is not None else EpisodicMemory(),
        stagnation=sg if sg is not None else StagnationGuard(),
        config=cfg if cfg is not None else CognitiveConfig(),
        executor=executor,
        approval_checker=checker,
        stagnation_observe_fn=observe_fn,
        state_reader=state_reader,
    ), executor


def script_planner(actions):
    it = iter(actions)
    return lambda ctx: next(it, None)


def const_planner(action):
    return lambda ctx: action


# ---------------------------------------------------------------- 配置与类型
def test_config_defaults():
    cfg = CognitiveConfig()
    assert cfg.max_steps == 20
    assert cfg.require_approval_for == ("delete", "submit", "send")
    assert cfg.max_plan_retries_per_step == 2
    assert "click" in cfg.allowed_action_types


def test_config_rejects_bad_max_steps():
    with pytest.raises(ValueError):
        CognitiveConfig(max_steps=0)
    with pytest.raises(ValueError):
        CognitiveConfig(max_steps=True)
    with pytest.raises(ValueError):
        CognitiveConfig(max_steps=3.5)


def test_config_rejects_empty_whitelist():
    with pytest.raises(ValueError):
        CognitiveConfig(allowed_action_types=())


def test_config_normalizes_action_types():
    cfg = CognitiveConfig(allowed_action_types=(" Click ", "PRESS_KEY"))
    assert cfg.allowed_action_types == ("click", "press_key")


def test_proposed_action_validates_fields():
    with pytest.raises(ValueError):
        ProposedAction("", "t")
    with pytest.raises(ValueError):
        ProposedAction("click", 123)
    with pytest.raises(ValueError):
        ProposedAction("click", "t", text=5)
    with pytest.raises(ValueError):
        ProposedAction("click", "t", meta=[])


def test_proposed_action_safe_meta_drops_sensitive():
    a = ProposedAction("type_text", "pwd", meta={
        "password": "p@ss", "apiKey": "k123", "x-token": "t", "note": "n",
        "nested": {"secret_val": "s", "ok": 1},
    })
    safe = a.safe_meta
    assert safe == {"note": "n", "nested": {"ok": 1}}


def test_proposal_summary_has_no_plaintext():
    a = ProposedAction("type_text", "登录框", text="超机密明文密码abc")
    s = proposal_summary(a)
    assert "超机密明文密码abc" not in s
    assert "text_len=10" in s
    assert "type_text@登录框" in s


def test_proposal_digest_deterministic_and_text_sensitive():
    a1 = ProposedAction("click", "btn", text="x")
    a2 = ProposedAction("click", "btn", text="x")
    a3 = ProposedAction("click", "btn", text="y")
    assert proposal_digest(a1) == proposal_digest(a2)
    assert proposal_digest(a1) != proposal_digest(a3)


def test_sanitize_meta_reuse_matches_main_tree():
    meta = {"Password": "a", "API_KEY": "b", "token_id": "c", "keep": [1, {"secret": "d", "v": 2}]}
    assert sanitize_meta(meta) == {"keep": [1, {"v": 2}]}


# ---------------------------------------------------------------- 安全闸
def test_whitelist_block_zero_executor_calls():
    ex = MockExecutor()
    o, _ = make_orch(executor=ex, cfg=CognitiveConfig(max_steps=2))
    r = o.run_episode("g", const_planner(ProposedAction("drag", "t")))
    assert r.status == "budget_exhausted"
    assert len(ex.calls) == 0
    assert r.blocked_count == 6  # 每步 1 初始 + 2 重试，共 2 步
    assert all(t.gate_decision == "blocked_whitelist" for t in r.traces)


def test_forbidden_block_zero_executor_calls():
    ex = MockExecutor()
    cfg = CognitiveConfig(max_steps=2, forbidden_targets=("删除",))
    o, _ = make_orch(executor=ex, cfg=cfg)
    r = o.run_episode("g", const_planner(ProposedAction("click", "删除全部文件")))
    assert len(ex.calls) == 0
    assert r.blocked_count == 6
    assert all(t.gate_decision == "blocked_forbidden" for t in r.traces)


def test_forbidden_substring_match():
    ex = MockExecutor()
    cfg = CognitiveConfig(max_steps=1, forbidden_targets=("format",))
    o, _ = make_orch(executor=ex, cfg=cfg)
    r = o.run_episode("g", const_planner(ProposedAction("click", "quick-format-disk")))
    assert len(ex.calls) == 0
    assert r.traces[0].gate_decision == "blocked_forbidden"


def test_gate_order_whitelist_before_forbidden():
    ex = MockExecutor()
    cfg = CognitiveConfig(max_steps=1, allowed_action_types=("click",),
                         forbidden_targets=("删除",), require_approval_for=("delete",))
    o, _ = make_orch(executor=ex, cfg=cfg)
    # delete 既不在白名单又含禁区词：必须先报 blocked_whitelist。
    r = o.run_episode("g", const_planner(ProposedAction("delete", "删除文件")))
    assert r.traces[0].gate_decision == "blocked_whitelist"
    assert len(ex.calls) == 0


def test_gate_order_forbidden_before_approval():
    ex = MockExecutor()
    cfg = CognitiveConfig(max_steps=1, allowed_action_types=("click", "submit"),
                         forbidden_targets=("删除",))
    o, _ = make_orch(executor=ex, cfg=cfg)
    r = o.run_episode("g", const_planner(ProposedAction("submit", "删除后提交")))
    assert r.traces[0].gate_decision == "blocked_forbidden"
    assert len(ex.calls) == 0


def test_approval_fail_closed_no_checker():
    ex = MockExecutor()
    cfg = CognitiveConfig(max_steps=1, allowed_action_types=("click", "submit"))
    o, _ = make_orch(executor=ex, cfg=cfg)
    r = o.run_episode("g", const_planner(ProposedAction("submit", "表单", meta={"approval_token": "t"})))
    assert len(ex.calls) == 0
    assert all(t.gate_decision == "needs_approval" for t in r.traces)


def test_approval_missing_token_blocked():
    ex = MockExecutor()
    checker = lambda a, tok: True
    cfg = CognitiveConfig(max_steps=1, allowed_action_types=("click", "submit"))
    o, _ = make_orch(executor=ex, cfg=cfg, checker=checker)
    r = o.run_episode("g", const_planner(ProposedAction("submit", "表单")))
    assert len(ex.calls) == 0
    assert r.traces[0].gate_decision == "needs_approval"


def test_approval_checker_false_blocked():
    ex = MockExecutor()
    cfg = CognitiveConfig(max_steps=1, allowed_action_types=("click", "send"))
    o, _ = make_orch(executor=ex, cfg=cfg, checker=lambda a, tok: False)
    r = o.run_episode("g", const_planner(ProposedAction("send", "消息", meta={"approval_token": "t"})))
    assert len(ex.calls) == 0
    assert r.traces[0].gate_decision == "needs_approval"


def test_approval_checker_exception_fail_closed():
    ex = MockExecutor()

    def bad_checker(a, tok):
        raise RuntimeError("boom")

    cfg = CognitiveConfig(max_steps=1, allowed_action_types=("click", "delete"))
    o, _ = make_orch(executor=ex, cfg=cfg, checker=bad_checker)
    r = o.run_episode("g", const_planner(ProposedAction("delete", "x", meta={"approval_token": "t"})))
    assert len(ex.calls) == 0
    assert r.traces[0].gate_decision == "needs_approval"


def test_approval_valid_token_executes():
    ex = MockExecutor()
    seen = []

    def checker(a, tok):
        seen.append((a.action_type, tok))
        return tok == "good-token"

    cfg = CognitiveConfig(max_steps=3, allowed_action_types=("click", "submit"))
    o, _ = make_orch(executor=ex, cfg=cfg, checker=checker)
    r = o.run_episode("g", const_planner(ProposedAction("submit", "表单", meta={"approval_token": "good-token"})))
    assert r.status == "completed"
    assert len(ex.calls) == 1
    assert seen == [("submit", "good-token")]


def test_approval_retry_then_token_passes():
    ex = MockExecutor()
    cfg = CognitiveConfig(max_steps=3, allowed_action_types=("click", "submit"))
    o, _ = make_orch(executor=ex, cfg=cfg, checker=lambda a, tok: tok == "tok-ok")
    actions = [
        ProposedAction("submit", "表单"),  # 无 token → needs_approval
        ProposedAction("submit", "表单", meta={"approval_token": "tok-ok"}),
    ]
    r = o.run_episode("g", script_planner(actions))
    assert r.status == "completed"
    assert len(ex.calls) == 1
    assert ex.calls[0].meta["approval_token"] == "tok-ok"
    gates = [t.gate_decision for t in r.traces]
    assert gates == ["needs_approval", "executed"]
    assert r.blocked_count == 1


def test_non_high_risk_action_skips_approval():
    ex = MockExecutor()
    o, _ = make_orch(executor=ex)  # 无 checker，click 不在高风险列表
    r = o.run_episode("g", const_planner(ProposedAction("click", "普通按钮")))
    assert r.status == "completed"
    assert len(ex.calls) == 1


# ---------------------------------------------------------------- 预算与停机
def test_max_steps_hard_budget():
    ex = MockExecutor(handler=lambda a: (True, "s_same", "无效"))
    o, _ = make_orch(executor=ex, cfg=CognitiveConfig(max_steps=4),
                     state_reader=lambda: "s_same")
    r = o.run_episode("g", const_planner(ProposedAction("click", "dead")))
    assert r.status == "budget_exhausted"
    assert r.steps_run == 4
    assert len(ex.calls) == 4
    assert len(r.traces) == 4


def test_planner_none_stops_immediately():
    ex = MockExecutor()
    o, _ = make_orch(executor=ex, cfg=CognitiveConfig(max_steps=10))
    r = o.run_episode("g", lambda ctx: None)
    assert r.status == "planner_stopped"
    assert r.steps_run == 1
    assert len(ex.calls) == 0
    assert r.traces[0].gate_decision == "planner_empty"


def test_planner_exception_stops_no_loop():
    ex = MockExecutor()

    def bad(ctx):
        raise ValueError("planner boom")

    o, _ = make_orch(executor=ex, cfg=CognitiveConfig(max_steps=10))
    r = o.run_episode("g", bad)
    assert r.status == "planner_stopped"
    assert r.steps_run == 1
    assert len(ex.calls) == 0
    assert r.traces[0].gate_decision == "planner_error"


def test_planner_invalid_return_stops():
    ex = MockExecutor()
    o, _ = make_orch(executor=ex, cfg=CognitiveConfig(max_steps=10))
    r = o.run_episode("g", lambda ctx: "not an action")
    assert r.status == "planner_stopped"
    assert r.traces[0].gate_decision == "planner_invalid"
    assert len(ex.calls) == 0


def test_halt_for_review_immediate_fuse():
    # 不同指纹但状态摘要恒不变 → 主树 no_progress 路径自然升级到 halt_for_review。
    ex = MockExecutor(handler=lambda a: (True, "s_same", "原地踏步"))
    sg = StagnationGuard(StagnationConfig(
        no_progress_threshold=2, identical_action_threshold=99,
        escalation_strikes=1, recovery_progress_steps=99))
    o, _ = make_orch(executor=ex, cfg=CognitiveConfig(max_steps=50), sg=sg,
                     state_reader=lambda: "s_same")
    r = o.run_episode("g", lambda ctx: ProposedAction("click", f"btn_{ctx['step_index']}"))
    assert r.status == "halted_for_review"
    assert r.steps_run < 50
    assert r.halt_reason != ""
    # 熔断步即最后一条 trace，之后不再烧步数。
    assert r.traces[-1].stagnation_level == "halt_for_review"
    assert r.traces[-1].gate_decision == "executed"
    assert sg.checkpoint()["total_observed"] == r.executed_count


def test_halt_via_cached_verdict_blocks_next_proposal():
    ex = MockExecutor(handler=lambda a: (True, "s_same", "x"))
    verdicts = iter([
        StagnationVerdict("ok", False, "ok", 1.0),
        StagnationVerdict("halt_for_review", True, "repeated_strategy_failure", 0.9),
    ])
    o, _ = make_orch(executor=ex, cfg=CognitiveConfig(max_steps=10),
                     observe_fn=lambda obs: next(verdicts),
                     state_reader=lambda: "s_same")
    r = o.run_episode("g", const_planner(ProposedAction("click", "dead")))
    assert r.status == "halted_for_review"
    # 第 2 步执行后 verdict=halt → 立即停机，第 3 步不再执行。
    assert len(ex.calls) == 2


def test_completed_on_success_and_progress():
    ex = MockExecutor(handler=lambda a: (True, "brand_new", "进展"))
    o, _ = make_orch(executor=ex, cfg=CognitiveConfig(max_steps=9))
    r = o.run_episode("g", const_planner(ProposedAction("click", "btn")))
    assert r.status == "completed"
    assert r.steps_run == 1
    assert r.executed_count == 1


def test_no_false_complete_when_state_unchanged():
    ex = MockExecutor(handler=lambda a: (True, "s_same", "ok但没进展"))
    o, _ = make_orch(executor=ex, cfg=CognitiveConfig(max_steps=3),
                     state_reader=lambda: "s_same")
    r = o.run_episode("g", const_planner(ProposedAction("click", "dead")))
    assert r.status != "completed"
    assert all(not t.state_changed for t in r.traces if t.executed)


# ---------------------------------------------------------------- 停滞集成
def test_stagnation_switch_strategy_suppresses_same_fingerprint():
    ex = MockExecutor(handler=lambda a: (
        (True, "s_new", "换策略成功") if a.target_key == "good" else (True, "s_same", "无效")))
    sg = StagnationGuard(StagnationConfig(identical_action_threshold=3, escalation_strikes=1))
    o, _ = make_orch(executor=ex, cfg=CognitiveConfig(max_steps=15), sg=sg,
                     state_reader=lambda: "s_same")
    switched = {"done": False}

    def planner(ctx):
        # 一旦收到换策略建议就永久换策略（模拟真实 planner 的策略记忆）。
        if ctx["stagnation_level"] == "switch_strategy" or ctx["last_gate_decision"] == "blocked_stagnation":
            switched["done"] = True
        if switched["done"]:
            return ProposedAction("click", "good")
        return ProposedAction("click", "dead")

    r = o.run_episode("g", planner)
    assert r.status == "completed"
    # 换策略后若 planner 反悔重提 dead，会被无状态抑制（0 执行）；
    # 本用例 planner 坚持新策略，验证升级信号真实注入且新策略放行。
    assert any(t.stagnation_level == "switch_strategy" for t in r.traces)
    assert len(ex.calls) == 5
    assert sum(1 for a in ex.calls if a.target_key == "dead") == 4
    assert sum(1 for a in ex.calls if a.target_key == "good") == 1
    assert sg.checkpoint()["total_observed"] == r.executed_count


def test_stagnation_blocks_same_fingerprint_zero_execution():
    # planner 不换策略：升级后同一指纹连续 3 步被抑制 → 熔断，被拦截动作 0 执行。
    ex = MockExecutor(handler=lambda a: (True, "s_same", "无效"))
    sg = StagnationGuard(StagnationConfig(identical_action_threshold=2, escalation_strikes=1))
    o, _ = make_orch(executor=ex, cfg=CognitiveConfig(max_steps=30), sg=sg,
                     state_reader=lambda: "s_same")
    r = o.run_episode("g", const_planner(ProposedAction("click", "dead")))
    assert r.status == "halted_for_review"
    blocked = [t for t in r.traces if t.gate_decision == "blocked_stagnation"]
    assert len(blocked) == 3
    # 被拦截的 3 步 executor 调用次数严格为 0：总执行 = 升级前的 3 步。
    assert len(ex.calls) == 3
    assert r.executed_count == 3
    assert sg.checkpoint()["total_observed"] == 3


def test_observe_called_once_per_executed_step():
    ex = MockExecutor(handler=lambda a: (True, "s_same", "x"))
    sg = StagnationGuard()
    o, _ = make_orch(executor=ex, cfg=CognitiveConfig(max_steps=5), sg=sg,
                     state_reader=lambda: "s_same")
    r = o.run_episode("g", const_planner(ProposedAction("click", "dead")))
    assert sg.checkpoint()["total_observed"] == r.executed_count == 5


def test_blocked_steps_do_not_advance_stagnation():
    ex = MockExecutor()
    sg = StagnationGuard()
    cfg = CognitiveConfig(max_steps=3, forbidden_targets=("删除",))
    o, _ = make_orch(executor=ex, cfg=cfg, sg=sg)
    r = o.run_episode("g", const_planner(ProposedAction("click", "删除按钮")))
    assert r.blocked_count == 9  # 3 步 × (1 初始 + 2 重试)
    assert sg.checkpoint()["total_observed"] == 0


def test_custom_observe_fn_injected():
    ex = MockExecutor()
    seen = []

    def fake_observe(obs):
        seen.append(obs)
        return StagnationVerdict("ok", False, "ok", 1.0)

    o, _ = make_orch(executor=ex, cfg=CognitiveConfig(max_steps=2), observe_fn=fake_observe)
    o.run_episode("g", const_planner(ProposedAction("click", "b", text="hello")))
    assert len(seen) == 1
    assert isinstance(seen[0], StepObservation)
    assert seen[0].action_type == "click"
    assert seen[0].text == "hello"
    assert seen[0].ok is True


def test_planner_receives_block_feedback_and_switches():
    ex = MockExecutor()
    cfg = CognitiveConfig(max_steps=4, forbidden_targets=("删除",))
    o, _ = make_orch(executor=ex, cfg=cfg)
    contexts = []

    def planner(ctx):
        contexts.append(ctx)
        if ctx["last_gate_decision"] == "blocked_forbidden":
            return ProposedAction("click", "安全按钮")
        return ProposedAction("click", "删除按钮")

    r = o.run_episode("g", planner)
    assert r.status == "completed"
    assert contexts[1]["last_gate_decision"] == "blocked_forbidden"
    assert len(ex.calls) == 1
    assert ex.calls[0].target_key == "安全按钮"


def test_max_plan_retries_zero_no_retry():
    ex = MockExecutor()
    cfg = CognitiveConfig(max_steps=2, max_plan_retries_per_step=0, forbidden_targets=("禁",))
    o, _ = make_orch(executor=ex, cfg=cfg)
    calls = []

    def planner(ctx):
        calls.append(ctx["retries_used"])
        return ProposedAction("click", "禁区")

    r = o.run_episode("g", planner)
    assert calls == [0, 0]
    assert r.steps_run == 2
    assert len(ex.calls) == 0


def test_retries_bounded_per_step():
    ex = MockExecutor()
    cfg = CognitiveConfig(max_steps=1, max_plan_retries_per_step=2, forbidden_targets=("禁",))
    o, _ = make_orch(executor=ex, cfg=cfg)
    r = o.run_episode("g", const_planner(ProposedAction("click", "禁区")))
    # 1 次初始 + 2 次重试 = 3 条 trace，全部拦截。
    assert len(r.traces) == 3
    assert [t.retries for t in r.traces] == [0, 1, 2]
    assert len(ex.calls) == 0


# ---------------------------------------------------------------- 记忆集成
def test_remember_step_written_after_execution():
    wm = WorkingMemory()
    ex = MockExecutor()
    o, _ = make_orch(executor=ex, wm=wm, cfg=CognitiveConfig(max_steps=2))
    o.run_episode("g", const_planner(ProposedAction("click", "btn")))
    steps = wm.recent_steps()
    assert len(steps) == 1
    assert steps[0]["action_type"] == "click"
    assert steps[0]["outcome"] == "success"
    assert steps[0]["state_digest"] == "s_next"


def test_subgoal_pushed_and_closed_on_success():
    wm = WorkingMemory()
    ex = MockExecutor()
    o, _ = make_orch(executor=ex, wm=wm)
    r = o.run_episode("完成登录", const_planner(ProposedAction("click", "btn")))
    assert r.status == "completed"
    assert wm.current_subgoal() is None  # 成功闭环后子目标已清理


def test_episodic_feedback_success_count_increases():
    ep = EpisodicMemory()
    ep.add_trace("esc_tip", ["popup"], goal="关闭弹窗", outcome="failure",
                 lesson="按 Esc", fail_count=1)
    ex = MockExecutor(handler=lambda a: (True, "closed", "ok"))
    o, _ = make_orch(executor=ex, ep=ep)
    r = o.run_episode("关闭弹窗", const_planner(ProposedAction("press_key", "w", text="Esc")),
                      context_hint_tags=["popup"])
    assert r.status == "completed"
    t = ep.get_trace("esc_tip")
    assert t.success_count == 1
    assert t.fail_count == 1


def test_episodic_failure_feedback_on_repeated_stagnation():
    ep = EpisodicMemory()
    ep.add_trace("old_path", ["nav"], goal="g", outcome="success", lesson="点 dead", success_count=2)
    ex = MockExecutor(handler=lambda a: (True, "s_same", "没进展"))
    sg = StagnationGuard(StagnationConfig(identical_action_threshold=2, escalation_strikes=1))
    o, _ = make_orch(executor=ex, ep=ep, sg=sg, cfg=CognitiveConfig(max_steps=4),
                     state_reader=lambda: "s_same")
    r = o.run_episode("g", const_planner(ProposedAction("click", "dead")),
                      context_hint_tags=["nav"])
    t = ep.get_trace("old_path")
    # 重复同一失败动作 → 复用失败计数真实增加（权重下调机制）。
    assert t.fail_count >= 1
    assert r.status != "completed"


def test_new_failure_auto_add_trace_caution():
    ep = EpisodicMemory()
    ex = MockExecutor(handler=lambda a: (False, None, "按钮无效"))
    o, _ = make_orch(executor=ex, ep=ep, cfg=CognitiveConfig(max_steps=1))
    o.run_episode("g", const_planner(ProposedAction("click", "bad_btn")),
                  context_hint_tags=["demo_tag"])
    assert len(ep) == 1
    snap = ep.snapshot()
    tr = snap["traces"][0]
    assert tr["outcome"] == "failure"
    assert "demo_tag" in tr["context_tags"]
    hits = ep.retrieve(query_tags=["demo_tag"], goal="g", top_k=3)
    assert hits and hits[0].caution is True


def test_auto_lesson_not_duplicated_same_fingerprint():
    ep = EpisodicMemory()
    ex = MockExecutor(handler=lambda a: (False, None, "失败"))
    o, _ = make_orch(executor=ex, ep=ep, cfg=CognitiveConfig(max_steps=3))
    o.run_episode("g", const_planner(ProposedAction("click", "bad")))
    assert len(ep) == 1  # 同一指纹只记一次新坑


def test_caution_experience_in_planner_context():
    ep = EpisodicMemory()
    ep.add_trace("popup_esc", ["popup", "更新弹窗"], goal="关闭更新弹窗",
                 outcome="failure", lesson="遇到更新弹窗别点确定，按 Esc", fail_count=1)
    ex = MockExecutor(handler=lambda a: (True, "closed", "ok"))
    o, _ = make_orch(executor=ex, ep=ep)
    seen = []

    def planner(ctx):
        seen.append(ctx)
        return ProposedAction("press_key", "w", text="Esc")

    r = o.run_episode("关闭更新弹窗", planner, context_hint_tags=["popup", "更新弹窗"])
    assert r.status == "completed"
    assert seen[0]["has_caution"] is True
    exp = seen[0]["experiences"]
    assert any(e["trace_id"] == "popup_esc" and e["caution"] for e in exp)
    assert ep.get_trace("popup_esc").success_count == 1


def test_context_packet_is_sanitized_and_json_safe():
    ep = EpisodicMemory()
    ex = MockExecutor()
    o, _ = make_orch(executor=ex, ep=ep)
    captured = {}

    def planner(ctx):
        captured.update(ctx)
        return ProposedAction("click", "b")

    o.run_episode("目标", planner, context_hint_tags=["t"])
    packet = captured["context_packet"]
    assert "subgoal_path" in packet and "recent_steps" in packet
    json.dumps(captured, ensure_ascii=False)  # 不抛异常即 JSON 安全


# ---------------------------------------------------------------- 脱敏
def test_sensitive_meta_never_in_traces_or_summary():
    ex = MockExecutor()
    o, _ = make_orch(executor=ex, cfg=CognitiveConfig(max_steps=2))
    secret = "PLAINTEXT_SECRET_999"
    a = ProposedAction("type_text", "登录框", text=secret, meta={
        "password": secret, "token": secret, "api_key": secret, "apiKey": secret,
    })
    r = o.run_episode("g", const_planner(a))
    blob = json.dumps(r.summary_dict(), ensure_ascii=False)
    assert secret not in blob
    for t in r.traces:
        assert secret not in t.proposal_summary
        assert secret not in t.lesson_note
    assert secret not in json.dumps(o.snapshot(), ensure_ascii=False)


def test_approval_token_not_leaked_in_summary():
    ex = MockExecutor()
    tok = "SUPER-SECRET-TOKEN-XYZ"
    cfg = CognitiveConfig(max_steps=2, allowed_action_types=("click", "submit"))
    o, _ = make_orch(executor=ex, cfg=cfg, checker=lambda a, t: t == tok)
    r = o.run_episode("g", const_planner(ProposedAction("submit", "f", meta={"approval_token": tok})))
    assert r.status == "completed"
    assert tok not in json.dumps(r.summary_dict(), ensure_ascii=False)


def test_working_memory_storage_sanitized():
    wm = WorkingMemory()
    ex = MockExecutor()
    o, _ = make_orch(executor=ex, wm=wm)
    secret = "PWD_LEAK_CHECK"
    o.run_episode("g", const_planner(ProposedAction("type_text", "框", text=secret,
                                                   meta={"password": secret})))
    assert secret not in json.dumps(wm.snapshot(), ensure_ascii=False)


def test_episode_result_summary_serializable():
    ex = MockExecutor()
    o, _ = make_orch(executor=ex)
    r = o.run_episode("g", const_planner(ProposedAction("click", "b")))
    d = r.summary_dict()
    assert d["status"] == "completed"
    assert d["executed_count"] == 1
    assert isinstance(d["traces"], list) and len(d["traces"]) == 1
    json.dumps(d, ensure_ascii=False)


# ---------------------------------------------------------------- 执行器异常
def test_executor_exception_recorded_as_failure():
    def boom(a):
        raise RuntimeError("executor down")

    o, _ = make_orch(executor=boom, cfg=CognitiveConfig(max_steps=1))
    r = o.run_episode("g", const_planner(ProposedAction("click", "b")))
    assert r.status == "budget_exhausted"
    assert r.traces[0].executed is True
    assert r.traces[0].state_changed is False


def test_executor_bad_result_shape_fail_closed():
    o, _ = make_orch(executor=lambda a: "garbage", cfg=CognitiveConfig(max_steps=1))
    r = o.run_episode("g", const_planner(ProposedAction("click", "b")))
    assert r.traces[0].state_changed is False
    assert r.status != "completed"


# ---------------------------------------------------------------- 线程安全
def test_snapshot_concurrent_reads_safe():
    ex = MockExecutor(handler=lambda a: (True, "s_same", "x"))
    o, _ = make_orch(executor=ex, cfg=CognitiveConfig(max_steps=6),
                     state_reader=lambda: "s_same")
    errors = []
    stop = threading.Event()

    def reader():
        while not stop.is_set():
            try:
                json.dumps(o.snapshot(), ensure_ascii=False)
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

    threads = [threading.Thread(target=reader) for _ in range(3)]
    for t in threads:
        t.start()
    try:
        r = o.run_episode("g", const_planner(ProposedAction("click", "b")))
    finally:
        stop.set()
        for t in threads:
            t.join()
    assert not errors
    assert r.steps_run == 6


def test_concurrent_run_episode_rejected():
    ex = MockExecutor(handler=lambda a: (True, "s_same", "x"))
    o, _ = make_orch(executor=ex, cfg=CognitiveConfig(max_steps=50),
                     state_reader=lambda: "s_same")
    started = threading.Event()
    release = threading.Event()

    def slow_planner(ctx):
        started.set()
        release.wait(2)
        return ProposedAction("click", "b")

    results = {}

    def run_first():
        results["first"] = o.run_episode("g", slow_planner)

    t = threading.Thread(target=run_first)
    t.start()
    started.wait(2)
    with pytest.raises(RuntimeError):
        o.run_episode("g2", const_planner(ProposedAction("click", "b")))
    release.set()
    t.join()
    # 并发第二幕被拒；第一幕正常跑完（状态不变 → 停滞熔断路径也是合法终态）。
    assert results["first"].status in ("budget_exhausted", "halted_for_review")
    assert results["first"].steps_run >= 1


# ---------------------------------------------------------------- 构造校验
def test_constructor_type_checks():
    with pytest.raises(TypeError):
        CognitiveOrchestrator(object(), EpisodicMemory(), StagnationGuard(),
                              CognitiveConfig(), lambda a: (True, None, ""))
    with pytest.raises(TypeError):
        CognitiveOrchestrator(WorkingMemory(), object(), StagnationGuard(),
                              CognitiveConfig(), lambda a: (True, None, ""))
    with pytest.raises(TypeError):
        CognitiveOrchestrator(WorkingMemory(), EpisodicMemory(), object(),
                              CognitiveConfig(), lambda a: (True, None, ""))
    with pytest.raises(TypeError):
        CognitiveOrchestrator(WorkingMemory(), EpisodicMemory(), StagnationGuard(),
                              CognitiveConfig(), executor="not callable")


def test_run_episode_validates_goal_and_planner():
    o, _ = make_orch()
    with pytest.raises(ValueError):
        o.run_episode("", const_planner(ProposedAction("click", "b")))
    with pytest.raises(TypeError):
        o.run_episode("g", "not callable")


# ---------------------------------------------------------------- 主树 DryRun 集成
def test_dry_run_driver_integration_zero_real_input():
    driver = DryRunDriver()
    assert driver.allow_real_input is False

    def dry_executor(a: ProposedAction):
        motor = MotorAction(
            action_type=ActionType(a.action_type),
            target=TargetRef.by_text(a.target_key),
            text=a.text,
        )
        result = driver.execute(motor)
        return (result.ok, "dry_state", result.detail)

    o, _ = make_orch(executor=dry_executor, cfg=CognitiveConfig(max_steps=3))
    r = o.run_episode("g", const_planner(ProposedAction("click", "按钮")))
    assert r.status == "completed"
    assert len(driver.history) == 1
    assert driver.history[0].action_type == ActionType.CLICK


def test_rule_based_sim_planner_deterministic():
    p = RuleBasedSimPlanner(
        default_actions=[ProposedAction("click", "a")],
        fallback_actions=[ProposedAction("click", "b")],
    )
    ctx = {"last_gate_decision": "", "stagnation_level": "ok",
           "stagnation_stagnant": False, "has_caution": False, "state_digest_fp": ""}
    assert p(ctx).target_key == "a"
    ctx2 = dict(ctx, last_gate_decision="blocked_forbidden")
    assert p(ctx2).target_key == "b"
    assert p(ctx2).target_key == "a"  # fallback 用尽回默认


def test_rule_based_sim_planner_caution_override():
    p = RuleBasedSimPlanner(
        default_actions=[ProposedAction("click", "确定")],
        caution_override=ProposedAction("press_key", "w", text="Esc"),
    )
    ctx = {"last_gate_decision": "", "stagnation_level": "ok",
           "stagnation_stagnant": False, "has_caution": True, "state_digest_fp": ""}
    a = p(ctx)
    assert a.action_type == "press_key" and a.text == "Esc"


def test_rule_planner_end_to_end_with_real_memories():
    ep = EpisodicMemory()
    ep.add_trace("tip", ["popup"], goal="关闭弹窗", outcome="failure",
                 lesson="按 Esc", fail_count=1)
    ex = MockExecutor(handler=lambda a: (
        (True, "closed", "ok") if a.text.lower() == "esc" else (False, None, "bad")))
    o, _ = make_orch(executor=ex, ep=ep, cfg=CognitiveConfig(max_steps=5))
    planner = RuleBasedSimPlanner(
        default_actions=[ProposedAction("click", "确定")],
        caution_override=ProposedAction("press_key", "w", text="Esc"),
    )
    r = o.run_episode("关闭弹窗", planner, context_hint_tags=["popup"])
    assert r.status == "completed"
    assert len(ex.calls) == 1
    assert ep.get_trace("tip").success_count == 1