# -*- coding: utf-8 -*-
"""CognitiveOrchestrator.create_default 默认安全工厂测试（纯内存，零真实键鼠）。"""
from __future__ import annotations

import inspect

import pytest

from neurocu.working_memory import WorkingMemory, EpisodicMemory
from neurocu.stagnation_guard import StagnationGuard, StagnationVerdict
from neurocu.cognitive_loop import (
    CognitiveConfig,
    CognitiveDryRunExecutor,
    CognitiveOrchestrator,
    ProposedAction,
    RuleBasedSimPlanner,
)


def _const_planner(action: ProposedAction):
    return lambda ctx: action


def test_create_default_no_args_all_collaborators_non_none():
    o = CognitiveOrchestrator.create_default()
    assert isinstance(o.working_memory, WorkingMemory)
    assert isinstance(o.episodic, EpisodicMemory)
    assert isinstance(o.stagnation, StagnationGuard)
    assert isinstance(o.config, CognitiveConfig)
    assert o.executor is not None and callable(o.executor)
    assert o.approval_checker is None and o.state_reader is None


def test_create_default_executor_is_builtin_safe_dry_run():
    o = CognitiveOrchestrator.create_default()
    assert isinstance(o.executor, CognitiveDryRunExecutor)
    assert o.executor.allow_real_input is False
    assert o.executor.real_input_sent is False
    assert o.executor.calls == []


def test_create_default_config_matches_existing_test_defaults():
    o = CognitiveOrchestrator.create_default()
    assert o.config == CognitiveConfig()
    assert o.config.require_approval_for == ("delete", "submit", "send")
    assert "click" in o.config.allowed_action_types


def test_override_working_memory_identity():
    wm = WorkingMemory()
    o = CognitiveOrchestrator.create_default(working_memory=wm)
    assert o.working_memory is wm


def test_override_episodic_identity():
    ep = EpisodicMemory()
    o = CognitiveOrchestrator.create_default(episodic=ep)
    assert o.episodic is ep


def test_override_stagnation_identity():
    sg = StagnationGuard()
    o = CognitiveOrchestrator.create_default(stagnation=sg)
    assert o.stagnation is sg


def test_override_config_identity():
    cfg = CognitiveConfig(max_steps=3, forbidden_targets=("危险",))
    o = CognitiveOrchestrator.create_default(config=cfg)
    assert o.config is cfg


def test_override_executor_identity():
    seen = []

    def custom_exec(a: ProposedAction):
        seen.append(a)
        return True, "custom_next", "custom"

    o = CognitiveOrchestrator.create_default(executor=custom_exec)
    assert o.executor is custom_exec
    r = o.run_episode("g", _const_planner(ProposedAction("click", "btn")))
    assert r.status == "completed" and len(seen) == 1


def test_override_optional_callbacks_identity():
    checker = lambda a, tok: True
    obs_fn = lambda obs: StagnationVerdict("ok", False, "ok", 1.0)
    sr = lambda: "initial_digest"
    o = CognitiveOrchestrator.create_default(
        approval_checker=checker, stagnation_observe_fn=obs_fn, state_reader=sr,
    )
    assert o.approval_checker is checker
    assert o._observe_fn is obs_fn
    assert o.state_reader is sr


def test_default_executor_runs_minimal_episode_completed():
    o = CognitiveOrchestrator.create_default()
    r = o.run_episode("点击保存按钮", _const_planner(ProposedAction("click", "保存按钮")))
    assert r.status == "completed"
    assert r.steps_run == 1 and r.executed_count == 1 and r.blocked_count == 0
    assert o.executor.real_input_sent is False and len(o.executor.calls) == 1
    assert o.working_memory.current_subgoal() is None


def test_default_executor_runs_rule_based_sim_planner():
    o = CognitiveOrchestrator.create_default()
    planner = RuleBasedSimPlanner(default_actions=[ProposedAction("click", "模拟按钮")])
    r = o.run_episode("模拟流程", planner)
    assert r.status == "completed" and r.traces[0].state_changed is True
    assert r.traces[0].lesson_note or r.traces[0].gate_decision == "executed"


def test_default_executor_direct_call_matches_protocol():
    ex = CognitiveDryRunExecutor()
    ok, digest, note = ex(ProposedAction("type_text", "输入框", text="hello"))
    assert isinstance(ok, bool) and ok is True
    assert isinstance(digest, str) and digest
    assert isinstance(note, str) and "dry_run" in note and "OS input" in note
    assert len(ex.calls) == 1 and ex.calls[0].target_key == "输入框"
    assert ex.real_input_sent is False


def test_default_executor_state_digest_progresses_and_deterministic():
    ex1 = CognitiveDryRunExecutor()
    ex2 = CognitiveDryRunExecutor()
    a = ProposedAction("click", "b1")
    r1 = ex1(a)
    r2 = ex1(a)
    assert r1[1] != r2[1]
    assert ex2(a) == r1  # 全新实例确定性可复现


def test_default_executor_fail_closed_approval_still_blocks():
    cfg = CognitiveConfig(max_steps=1, allowed_action_types=("click", "submit"))
    o = CognitiveOrchestrator.create_default(config=cfg)
    r = o.run_episode("提交", _const_planner(ProposedAction("submit", "提交按钮")))
    assert r.traces[0].gate_decision == "needs_approval"
    assert len(o.executor.calls) == 0 and o.executor.real_input_sent is False


def test_default_instances_not_shared_across_calls():
    a = CognitiveOrchestrator.create_default()
    b = CognitiveOrchestrator.create_default()
    assert a.working_memory is not b.working_memory
    assert a.episodic is not b.episodic
    assert a.stagnation is not b.stagnation
    assert a.executor is not b.executor
    a.executor(ProposedAction("click", "x"))
    assert b.executor.calls == []


def test_original_init_signature_unchanged():
    params = list(inspect.signature(CognitiveOrchestrator.__init__).parameters.items())
    assert [name for name, _ in params] == [
        "self", "working_memory", "episodic", "stagnation", "config", "executor",
        "approval_checker", "stagnation_observe_fn", "state_reader",
    ]
    by_name = dict(params)
    for name in ("working_memory", "episodic", "stagnation", "config", "executor"):
        assert by_name[name].default is inspect.Parameter.empty
    for name in ("approval_checker", "stagnation_observe_fn", "state_reader"):
        assert by_name[name].default is None
