# -*- coding: utf-8 -*-
"""tests/test_hud_bridge.py — HudBridge 非侵入叠层桥接单元测试与 Windows 真机验证。"""
from __future__ import annotations

import os

import ctypes
import sys
import time

import pytest

from neurocu.cognitive_loop import CognitiveConfig, CognitiveOrchestrator
from neurocu.cognitive_loop.planners import RuleBasedSimPlanner
from neurocu.cognitive_loop.types import ProposedAction
from neurocu.hud_bridge import (
    HudBridge,
    HudBridgeConfig,
    wrap_executor_with_hud,
    wrap_planner_with_hud,
)
from neurocu.hud_overlay import HudOverlayConfig


class FakeHud:
    """轻量记录型假叠层：支持故障注入，不触碰任何真实窗口。"""

    def __init__(self, fail_methods: tuple[str, ...] = ()) -> None:
        self.calls: list[tuple] = []
        self.updates: list[dict] = []
        self.pulses: list[tuple] = []
        self.start_calls = 0
        self.stop_calls = 0
        self.is_running = False
        self.fail_methods = set(fail_methods)

    def _maybe_fail(self, name: str) -> None:
        if name in self.fail_methods:
            raise RuntimeError("hud boom")

    def start(self, label: str = "NeuroCU 工作中") -> None:
        self.start_calls += 1
        self.calls.append(("start", label))
        self._maybe_fail("start")
        self.is_running = True

    def stop(self) -> None:
        self.stop_calls += 1
        self.calls.append(("stop",))
        self._maybe_fail("stop")
        self.is_running = False

    def update_status(self, stage, target_xy=None, label=None, progress=None) -> None:
        self.calls.append(("update_status", stage, label, target_xy, progress))
        self._maybe_fail("update_status")
        self.updates.append(
            {"stage": stage, "target_xy": target_xy, "label": label, "progress": progress}
        )

    def pulse_click(self, x, y, kind="click") -> None:
        self.calls.append(("pulse_click", x, y, kind))
        self.pulses.append((x, y, kind))
        self._maybe_fail("pulse_click")


def _texts(hud: FakeHud) -> list[str]:
    out: list[str] = []
    for u in hud.updates:
        out.extend([str(u["stage"]), str(u["label"])])
    return out


# ---------------------------------------------------------------------------
# 1. HudBridgeConfig 校验
# ---------------------------------------------------------------------------
class TestHudBridgeConfig:
    def test_defaults(self):
        cfg = HudBridgeConfig()
        cfg.validate()
        assert cfg.enabled is True
        assert cfg.redact_text is True
        assert cfg.max_label_chars == 24
        assert cfg.show_click_pulse is True
        assert cfg.start_label == "NeuroCU 认知执行中"

    @pytest.mark.parametrize("overrides", [
        {},
        {"enabled": False},
        {"redact_text": False},
        {"show_click_pulse": False},
        {"max_label_chars": 6},
        {"max_label_chars": 60},
        {"max_label_chars": 36},
        {"start_label": "自定义开始"},
        {"enabled": True, "redact_text": True, "max_label_chars": 24, "show_click_pulse": True},
    ])
    def test_valid_configs(self, overrides):
        HudBridgeConfig(**overrides).validate()

    @pytest.mark.parametrize("field,value", [
        ("enabled", 1), ("enabled", 0), ("enabled", "True"), ("enabled", None), ("enabled", []),
        ("redact_text", 1), ("redact_text", 0), ("redact_text", "False"), ("redact_text", None),
        ("show_click_pulse", 1), ("show_click_pulse", 0), ("show_click_pulse", "yes"), ("show_click_pulse", None),
        ("max_label_chars", True), ("max_label_chars", False),
        ("max_label_chars", 5), ("max_label_chars", 61), ("max_label_chars", 0),
        ("max_label_chars", -1), ("max_label_chars", 24.0), ("max_label_chars", "24"),
        ("max_label_chars", float("nan")), ("max_label_chars", float("inf")), ("max_label_chars", None),
        ("start_label", ""), ("start_label", "   "), ("start_label", 123), ("start_label", None),
    ])
    def test_invalid_configs_raise(self, field, value):
        cfg = HudBridgeConfig(**{field: value})
        with pytest.raises((ValueError, TypeError)):
            cfg.validate()

    def test_bridge_init_validates_config_and_types(self):
        with pytest.raises(ValueError):
            HudBridge(bridge_config=HudBridgeConfig(max_label_chars=2))
        with pytest.raises(TypeError):
            HudBridge(bridge_config={"enabled": True})
        with pytest.raises(TypeError):
            HudBridge(hud_config={"dry_run": True})
        with pytest.raises((ValueError, TypeError)):
            HudBridge(HudOverlayConfig(dry_run=True), bridge_config=HudBridgeConfig(max_label_chars=True))


# ---------------------------------------------------------------------------
# 2. 所有权与生命周期
# ---------------------------------------------------------------------------
class TestOwnership:
    def test_external_hud_never_started_or_stopped(self):
        fake = FakeHud()
        with HudBridge(hud=fake) as bridge:
            assert bridge.hud is fake
            bridge.on_planning(0, max_steps=4)
            bridge.on_plan_ready(ProposedAction("click", "保存"), step_index=0)
            bridge.on_executing({"action_type": "click", "target_xy": (120, 240)}, target_xy=(120, 240))
            bridge.on_executed({"action_type": "click", "xy": (120, 240)}, True, (120, 240))
        assert fake.start_calls == 0
        assert fake.stop_calls == 0
        assert len(fake.updates) > 0
        assert len(fake.pulses) == 1

    def test_external_hud_exception_inside_with_still_not_stopped(self):
        fake = FakeHud()
        with pytest.raises(ValueError, match="host failure"):
            with HudBridge(hud=fake):
                raise ValueError("host failure")
        assert fake.start_calls == 0
        assert fake.stop_calls == 0

    def test_internal_hud_lifecycle_and_exception_cleanup(self):
        b = HudBridge(HudOverlayConfig(dry_run=True))
        with pytest.raises(RuntimeError, match="inner boom"):
            with b:
                assert b.hud is not None
                assert b.hud.is_running is True
                b.on_planning(1, max_steps=5)
                raise RuntimeError("inner boom")
        assert b.hud.is_running is False

    def test_internal_hud_normal_exit_stops(self):
        with HudBridge(HudOverlayConfig(dry_run=True)) as b:
            assert b.hud.is_running is True
        assert b.hud.is_running is False
        assert b.hud.window_handles() == ()

    def test_internal_hud_default_config_uses_hudoverlay_config(self):
        with HudBridge(HudOverlayConfig(dry_run=True), bridge_config=HudBridgeConfig(enabled=True)) as b:
            assert b.hud.config.dry_run is True
            assert b.hud.is_running is True

    def test_enabled_false_external_hud_completely_bypassed(self):
        fake = FakeHud()
        cfg = HudBridgeConfig(enabled=False)
        with HudBridge(hud=fake, bridge_config=cfg) as b:
            b.on_planning(0, 10)
            b.on_plan_ready(ProposedAction("click", "按钮"), 0)
            b.on_executing({"action_type": "click", "target_xy": (10, 20)}, 0, (10, 20))
            b.on_executed({"action_type": "click", "target_xy": (10, 20)}, True, (10, 20))
            b.on_blocked("blocked_forbidden")
            b.on_finished("completed")

        def planner(ctx):
            return "ok"

        def executor(a):
            return (True, "s", "n")

        assert wrap_planner_with_hud(planner, b)({}) == "ok"
        assert wrap_executor_with_hud(executor, b)(ProposedAction("click", "x")) == (True, "s", "n")
        assert fake.calls == []
        assert fake.updates == []
        assert fake.pulses == []
        assert b.last_hud_error is None

    def test_enabled_false_internal_no_window_created(self):
        with HudBridge(HudOverlayConfig(dry_run=False), bridge_config=HudBridgeConfig(enabled=False)) as b:
            assert b.hud is not None
            assert b.hud.is_running is False
            assert b.hud.window_handles() == ()
            b.on_planning(1)
            b.on_finished("completed")
            assert b.hud.is_running is False
        assert b.hud.is_running is False
        assert b.hud.window_handles() == ()


# ---------------------------------------------------------------------------
# 3. 故障隔离（叠层异常绝不传给宿主）
# ---------------------------------------------------------------------------
class TestHudFaultIsolation:
    def test_update_and_pulse_errors_caught_and_recorded(self):
        fake = FakeHud(fail_methods=("update_status", "pulse_click"))
        with HudBridge(hud=fake) as bridge:
            wp = wrap_planner_with_hud(lambda ctx: "PLAN_SENTINEL", bridge)
            we = wrap_executor_with_hud(lambda act: (True, "d1", "ok"), bridge)
            r1 = wp({"step_index": 0})
            r2 = we(ProposedAction("click", "按钮"))
        assert r1 == "PLAN_SENTINEL"
        assert r2 == (True, "d1", "ok")
        assert bridge.last_hud_error is not None
        assert "hud boom" in bridge.last_hud_error

    def test_internal_start_failure_never_raises_and_exit_attempts_stop(self):
        fake = FakeHud(fail_methods=("start", "stop"))

        # 通过外部引用包装 FakeHud 但强制视为内部所有（模拟 start 故障）
        b = HudBridge(bridge_config=HudBridgeConfig(enabled=True))
        b.hud = fake
        b._owns_hud = True
        with b:
            pass
        assert fake.start_calls == 1
        assert fake.stop_calls == 1
        assert bridge_err_contains(b, "hud boom")

    def test_self_healing_after_transient_hud_failure(self):
        class FlakyHud(FakeHud):
            def update_status(self, stage, target_xy=None, label=None, progress=None):
                if len(self.updates) < 2:
                    self.updates.append({"failed": True})
                    raise RuntimeError("hud boom")
                super().update_status(stage, target_xy=target_xy, label=label, progress=progress)

        fake = FlakyHud()
        with HudBridge(hud=fake) as bridge:
            bridge.on_planning(0, 5)  # 抛错被吞
            bridge.on_planning(1, 5)  # 仍抛错被吞
            bridge.on_planning(2, 5)  # 自愈成功上屏
        assert bridge.last_hud_error is not None and "hud boom" in bridge.last_hud_error
        assert any("stage" in u and u["stage"] == "规划下一步" for u in fake.updates)

    def test_host_exception_not_swallowed_when_hud_also_fails(self):
        fake = FakeHud(fail_methods=("stop",))
        with pytest.raises(KeyError, match="host-key"):
            with HudBridge(hud=fake) as bridge:
                bridge.on_planning(0)
                raise KeyError("host-key")
        assert bridge.last_hud_error is None  # 外部 hud 退出不调用 stop


def bridge_err_contains(b: HudBridge, needle: str) -> bool:
    return b.last_hud_error is not None and needle in b.last_hud_error


# ---------------------------------------------------------------------------
# 4. 文本脱敏与截断
# ---------------------------------------------------------------------------
class TestRedactionAndTruncation:
    def test_sensitive_password_text_never_on_screen(self):
        fake = FakeHud()
        secret = "Secret123456"
        with HudBridge(hud=fake) as bridge:
            act = ProposedAction("type_text", "password=Secret123456", text="password=Secret123456")
            bridge.on_plan_ready(act)
            bridge.on_executing(act, target_xy=(100, 200))
            bridge.on_executed(act, True, (100, 200))
        joined = "\n".join(_texts(fake))
        assert secret not in joined
        assert "password=" not in joined
        assert "输入文本（已脱敏）" in joined

    def test_raw_sensitive_string_input_not_displayed_when_redacted(self):
        fake = FakeHud()
        with HudBridge(hud=fake) as bridge:
            bridge.on_plan_ready("password=Secret123456", 0)
            bridge.on_executing("password=Secret123456", 0)
        joined = "\n".join(_texts(fake))
        assert "Secret123456" not in joined

    def test_long_text_truncated_to_max_label_chars(self):
        fake = FakeHud()
        long_str = "长" * 100
        with HudBridge(hud=fake, bridge_config=HudBridgeConfig(max_label_chars=12)) as bridge:
            bridge.on_blocked(long_str)
        for u in fake.updates:
            assert len(str(u["stage"])) <= 12
            assert len(str(u["label"])) <= 12
            assert "…" in str(u["label"]) or len(str(u["label"])) < 12
            assert long_str not in str(u["label"])

    def test_max_label_chars_boundary_6_truncates(self):
        fake = FakeHud()
        with HudBridge(hud=fake, bridge_config=HudBridgeConfig(max_label_chars=6)) as bridge:
            bridge.on_plan_ready(ProposedAction("type_text", "敏感字段"), 0)
            bridge.on_blocked("blocked_forbidden_very_long_gate_name")
        for u in fake.updates:
            assert len(str(u["label"])) <= 6
            assert len(str(u["stage"])) <= 12
        assert fake.updates[-1]["stage"] == "安全抑制 · 未执行"

    def test_on_blocked_sensitive_gate_string_not_leaked(self):
        fake = FakeHud()
        with HudBridge(hud=fake) as bridge:
            bridge.on_blocked("password=Secret123456")
        joined = "\n".join(_texts(fake))
        assert "Secret123456" not in joined
        assert "password=" not in joined
        assert fake.updates[-1]["stage"] == "安全抑制 · 未执行"

    def test_internal_start_label_displayed(self):
        with HudBridge(HudOverlayConfig(dry_run=True), bridge_config=HudBridgeConfig(start_label="自定义启动标签")) as b:
            assert b.hud._label == "自定义启动标签"

    def test_redact_false_allows_truncated_target_key_but_still_bounded(self):
        fake = FakeHud()
        with HudBridge(hud=fake, bridge_config=HudBridgeConfig(redact_text=False, max_label_chars=18)) as bridge:
            bridge.on_plan_ready(ProposedAction("click", "我的目标按钮名字很长很长需要被截断" * 4), 0)
        labels = [str(u["label"]) for u in fake.updates]
        assert any("我的目标按钮" in lb and lb.endswith("…") for lb in labels)
        assert all(len(lb) <= 18 for lb in labels)

    def test_planning_on_blocked_labels(self):
        fake = FakeHud()
        with HudBridge(hud=fake) as bridge:
            bridge.on_planning(2, max_steps=10)
            assert fake.updates[-1]["stage"] == "规划下一步"
            assert fake.updates[-1]["progress"] == pytest.approx(0.2)
            bridge.on_blocked("needs_approval")
            assert fake.updates[-1]["stage"] == "安全抑制 · 未执行"
            assert "needs_approval" in fake.updates[-1]["label"]

    @pytest.mark.parametrize("step,max_steps", [
        (0, 100), (50, 100), (100, 100), (200, 100), (-5, 100),
    ])
    def test_planning_progress_with_max_steps_clamped_0_1(self, step, max_steps):
        fake = FakeHud()
        with HudBridge(hud=fake) as bridge:
            bridge.on_planning(step, max_steps=max_steps)
        p = fake.updates[-1]["progress"]
        assert 0.0 <= p <= 1.0
        assert p == pytest.approx(min(1.0, max(0.0, step / max_steps)))

    def test_planning_pseudo_progress_clamped_005_085(self):
        fake = FakeHud()
        with HudBridge(hud=fake) as bridge:
            for i in [0, 1, 2, 3, 10, 100, 1000, -10]:
                bridge.on_planning(i)
                p = fake.updates[-1]["progress"]
                assert 0.05 <= p <= 0.85

    @pytest.mark.parametrize("status,expected", [
        ("completed", "任务完成"),
        ("halted_for_review", "已安全停机复核"),
        ("halted", "已安全停机复核"),
        ("budget_exhausted", "已结束"),
        ("planner_stopped", "已结束"),
        ("other", "已结束"),
    ])
    def test_on_finished_status_mapping(self, status, expected):
        fake = FakeHud()
        with HudBridge(hud=fake) as bridge:
            bridge.on_finished(status)
        assert fake.updates[-1]["stage"] == expected
        assert fake.updates[-1]["label"] == expected

    @pytest.mark.parametrize("action,expected", [
        (ProposedAction("click", "b"), "定位并点击"),
        ({"action_type": "type"}, "输入文本（已脱敏）"),
        ({"type": "input_text"}, "输入文本（已脱敏）"),
        (ProposedAction("key", "Enter"), "按键操作"),
        (ProposedAction("press_key", "Tab"), "按键操作"),
        (ProposedAction("scroll", "list"), "滚动页面"),
        (ProposedAction("wait", ""), "等待观察"),
        (ProposedAction("custom_action", "x"), "执行动作"),
    ])
    def test_on_plan_ready_labels(self, action, expected):
        fake = FakeHud()
        with HudBridge(hud=fake) as bridge:
            bridge.on_plan_ready(action, 0)
        assert fake.updates[-1]["label"] == expected
        assert fake.updates[-1]["stage"] == expected


# ---------------------------------------------------------------------------
# 5. 坐标安全与点击脉冲规则
# ---------------------------------------------------------------------------
class TestCoordinatesAndPulse:
    @pytest.mark.parametrize("bad_xy", [
        None, (1,), (1, 2, 3), (float("nan"), 2), (1, float("nan")), (1, float("inf")),
        (-float("inf"), 0), (True, 20), (20, False), ("100", 200), (100, "200"),
        "100,200", 123, {"x": 1, "y": 2},
    ])
    def test_invalid_target_xy_never_pulses_nor_raises(self, bad_xy):
        fake = FakeHud()
        with HudBridge(hud=fake) as bridge:
            bridge.on_executing({"action_type": "click"}, 0, target_xy=bad_xy)
            bridge.on_executed({"action_type": "click"}, True, target_xy=bad_xy)
            bridge.on_executing(ProposedAction("click", "b"), 0, target_xy=bad_xy)
            bridge.on_executed(ProposedAction("click", "b"), (True, "d", "n"), target_xy=bad_xy)
        assert fake.pulses == []
        for u in fake.updates:
            tx = u["target_xy"]
            assert tx is None  # 显式坏坐标绝不透传给 HudOverlay

    @pytest.mark.parametrize("at", ["click", "double_click", "right_click", "tap"])
    def test_valid_click_actions_pulse_with_kind(self, at):
        fake = FakeHud()
        with HudBridge(hud=fake) as bridge:
            bridge.on_executed(ProposedAction(at, "按钮"), (True, "d", "n"), (320, 480))
        assert fake.pulses == [(320.0, 480.0, at)]

    @pytest.mark.parametrize("at", ["type", "input_text", "type_text", "key", "press_key", "scroll", "wait"])
    def test_non_click_actions_do_not_pulse(self, at):
        fake = FakeHud()
        with HudBridge(hud=fake) as bridge:
            bridge.on_executed(ProposedAction(at, "输入框"), True, (320, 480))
        assert fake.pulses == []

    def test_failed_execution_does_not_pulse(self):
        fake = FakeHud()
        with HudBridge(hud=fake) as bridge:
            bridge.on_executed(ProposedAction("click", "b"), False, (10, 20))
            bridge.on_executed(ProposedAction("click", "b"), (False, None, "err"), (10, 20))
        assert fake.pulses == []

    def test_show_click_pulse_false_disables_pulse(self):
        fake = FakeHud()
        with HudBridge(hud=fake, bridge_config=HudBridgeConfig(show_click_pulse=False)) as bridge:
            bridge.on_executed(ProposedAction("click", "b"), True, (10, 20))
        assert fake.pulses == []

    def test_target_xy_extracted_from_dict_object_and_meta_only(self):
        class ActWithXY:
            action_type = "click"
            target_xy = (111, 222)

        fake = FakeHud()
        with HudBridge(hud=fake) as bridge:
            bridge.on_executed(ActWithXY(), True)
            bridge.on_executed({"action_type": "click", "xy": [333, 444]}, True)
            bridge.on_executed({"action_type": "click", "point": (555, 666)}, True)
            # 绝不从 target_key 字符串解析坐标，绝不瞎编
            bridge.on_executed(ProposedAction("click", "(700, 800)"), True)
        assert fake.pulses == [
            (111.0, 222.0, "click"),
            (333.0, 444.0, "click"),
            (555.0, 666.0, "click"),
        ]


# ---------------------------------------------------------------------------
# 6. planner / executor 包装恒等性与异常透传
# ---------------------------------------------------------------------------
class TestWrappersIdentityAndErrors:
    def test_planner_return_identity_preserved(self):
        fake = FakeHud()
        sentinel = object()
        bridge = HudBridge(hud=fake)
        calls = []

        def planner(ctx):
            calls.append(ctx)
            return sentinel

        wp = wrap_planner_with_hud(planner, bridge)
        ctx = {"step_index": 3, "goal": "g"}
        assert wp(ctx) is sentinel
        assert calls == [ctx]
        assert fake.updates[0]["stage"] == "规划下一步"
        assert fake.updates[-1]["label"] == "执行动作"

    def test_planner_step_index_counter_when_context_has_none(self):
        fake = FakeHud()
        bridge = HudBridge(hud=fake)
        wp = wrap_planner_with_hud(lambda x: x, bridge)
        for i in range(3):
            wp("not-a-dict")
        stages = [u for u in fake.updates if u["stage"] == "规划下一步"]
        assert [s["progress"] for s in stages] == [
            pytest.approx(HudBridge(hud=FakeHud())._pseudo_progress(i)) for i in range(3)
        ]

    def test_planner_exception_reraised_identically_and_on_blocked_called(self):
        fake = FakeHud()
        bridge = HudBridge(hud=fake)
        boom = RuntimeError("planner-specific-failure")

        def bad_planner(ctx):
            raise boom

        wp = wrap_planner_with_hud(bad_planner, bridge)
        with pytest.raises(RuntimeError) as excinfo:
            wp({"step_index": 0})
        assert excinfo.value is boom
        assert any(u["stage"] == "安全抑制 · 未执行" and "planner_error" in str(u["label"]) for u in fake.updates)

    def test_executor_return_identity_and_single_or_two_arg_signatures(self):
        fake = FakeHud()
        bridge = HudBridge(hud=fake)
        ret = object()
        seen = []

        def exec1(proposal):
            seen.append(("one", proposal))
            return ret

        def exec2(proposal, ctx):
            seen.append(("two", proposal, ctx))
            return ret

        act = ProposedAction("click", "b", meta={"target_xy": (50, 60)})
        ctx = {"step_index": 1}
        assert wrap_executor_with_hud(exec1, bridge)(act) is ret
        assert wrap_executor_with_hud(exec2, bridge)(act, ctx) is ret
        assert seen == [("one", act), ("two", act, ctx)]
        assert len(fake.pulses) == 2  # 每次点击执行后各触发一次脉冲

    def test_executor_exception_reraised_and_error_status_updated(self):
        fake = FakeHud()
        bridge = HudBridge(hud=fake)
        boom = ValueError("exec-specific-failure")

        def bad_exec(proposal):
            raise boom

        we = wrap_executor_with_hud(bad_exec, bridge)
        with pytest.raises(ValueError) as excinfo:
            we(ProposedAction("click", "b"))
        assert excinfo.value is boom
        assert fake.pulses == []
        assert any(u["stage"] == "执行异常" for u in fake.updates)

    def test_wrappers_with_narrow_fake_bridge(self):
        # 只实现部分回调且形参收窄的 FakeBridge 也不影响宿主返回与原异常透传
        class NarrowBridge:
            def __init__(self):
                self.plan_calls = []
                self.exec_calls = []
                self.blocked = []

            def on_planning(self, step_index):
                self.plan_calls.append(step_index)

            def on_plan_ready(self, action_or_info):
                self.exec_calls.append(action_or_info)

            def on_blocked(self, gate_name):
                self.blocked.append(gate_name)

        class OnlyTwoExecBridge(NarrowBridge):
            def on_executing(self, action):
                self.exec_calls.append(action)

            def on_executed(self, action, result):
                self.exec_calls.append((action, result))

        nb = OnlyTwoExecBridge()
        sentinel = object()
        assert wrap_planner_with_hud(lambda ctx: sentinel, nb)({"step_index": 2}) is sentinel
        assert nb.plan_calls == [2]
        assert nb.exec_calls == [sentinel]

        act = ProposedAction("click", "b")
        assert wrap_executor_with_hud(lambda a: (True, "d", "n"), nb)(act) == (True, "d", "n")
        boom = RuntimeError("narrow-boom")

        def bad_exec(a):
            raise boom

        with pytest.raises(RuntimeError) as ei:
            wrap_executor_with_hud(bad_exec, nb)(act)
        assert ei.value is boom
        assert nb.blocked == ["executor_error"]

    def test_wrapper_survives_raising_fake_bridge(self):
        class AngryBridge:
            def on_planning(self, *a, **kw):
                raise RuntimeError("bridge down")

            def on_plan_ready(self, *a, **kw):
                raise RuntimeError("bridge down")

            def on_blocked(self, *a, **kw):
                raise RuntimeError("bridge down")

        ab = AngryBridge()
        wp = wrap_planner_with_hud(lambda ctx: "ok", ab)
        assert wp({}) == "ok"

    def test_wrapper_rejects_bad_arguments(self):
        b = HudBridge(hud=FakeHud())
        with pytest.raises(TypeError):
            wrap_planner_with_hud("not-callable", b)
        with pytest.raises(TypeError):
            wrap_executor_with_hud(None, b)
        with pytest.raises(TypeError):
            wrap_planner_with_hud(lambda c: c, object())
        with pytest.raises(TypeError):
            wrap_executor_with_hud(lambda a: a, object())
        with pytest.raises(TypeError):
            wrap_planner_with_hud(lambda c: c, b, redact_text=123)

    def test_planner_wrapper_surfaces_prior_gate_block_from_context(self):
        fake = FakeHud()
        bridge = HudBridge(hud=fake)
        wp = wrap_planner_with_hud(lambda ctx: ProposedAction("click", "ok"), bridge)
        wp({"step_index": 0, "last_gate_decision": "blocked_whitelist"})
        assert any(u["stage"] == "安全抑制 · 未执行" for u in fake.updates)


# ---------------------------------------------------------------------------
# 7. 真 CognitiveOrchestrator 集成（不改核心逻辑，零干扰对照）
# ---------------------------------------------------------------------------
class TestOrchestratorIntegration:
    def _make_planner(self):
        return RuleBasedSimPlanner(
            default_actions=[ProposedAction("click", "机密按钮")],
            fallback_actions=[
                ProposedAction("click", "普通保存", meta={"target_xy": (640, 360)})
            ],
        )

    def test_episode_with_and_without_hud_identical(self):
        cfg = CognitiveConfig(max_steps=8, forbidden_targets=("机密",))
        orch_base = CognitiveOrchestrator.create_default(config=cfg)
        res_base = orch_base.run_episode("安全保存文件", self._make_planner())

        fake = FakeHud()
        with HudBridge(hud=fake) as bridge:
            orch_hud = CognitiveOrchestrator.create_default(
                config=cfg,
                executor=wrap_executor_with_hud(CognitiveOrchestrator.create_default().executor, bridge),
            )
            wp = wrap_planner_with_hud(self._make_planner(), bridge)
            res_hud = orch_hud.run_episode("安全保存文件", wp)
            bridge.on_finished(res_hud.status)

        assert res_base.status == res_hud.status == "completed"
        assert len(res_base.traces) == len(res_hud.traces)
        assert res_hud.blocked_count == res_base.blocked_count == 1
        assert res_hud.executed_count == res_base.executed_count == 1
        # 安全门拦截阶段触发了「安全抑制 · 未执行」展示，点击保存触发了脉冲
        assert any(u["stage"] == "安全抑制 · 未执行" for u in fake.updates)
        assert fake.pulses == [(640.0, 360.0, "click")]

    def test_on_blocked_spy_called_on_gate_block(self):
        cfg = CognitiveConfig(max_steps=6, forbidden_targets=("机密",))
        fake = FakeHud()
        with HudBridge(hud=fake) as bridge:
            seen = []
            orig = bridge.on_blocked
            bridge.on_blocked = lambda gate: (seen.append(gate), orig(gate))[1]  # type: ignore[method-assign]
            wp = wrap_planner_with_hud(self._make_planner(), bridge)
            we = wrap_executor_with_hud(CognitiveOrchestrator.create_default().executor, bridge)
            orch = CognitiveOrchestrator.create_default(config=cfg, executor=we)
            res = orch.run_episode("目标", wp)
        assert res.status == "completed"
        assert "blocked_forbidden" in seen

    def test_planner_exception_inside_episode_remains_planner_stopped(self):
        fake = FakeHud()
        with HudBridge(hud=fake) as bridge:
            def bad_planner(ctx):
                raise RuntimeError("planner crashed deliberately")

            wp = wrap_planner_with_hud(bad_planner, bridge)
            orch = CognitiveOrchestrator.create_default(config=CognitiveConfig(max_steps=5))
            res = orch.run_episode("异常规划测试", wp)
        assert res.status == "planner_stopped"
        assert res.executed_count == 0
        assert any(u["stage"] == "安全抑制 · 未执行" for u in fake.updates)


# ---------------------------------------------------------------------------
# 8. Windows 真机分层窗口测试（前台焦点不变、不泵消息、退出零残留）
# ---------------------------------------------------------------------------
@pytest.mark.skipif(sys.platform != "win32" or bool(os.environ.get("CI")), reason="Windows layered windows only (skipped on headless CI)")
class TestWindowsRealBridgeWindows:
    @pytest.mark.parametrize("round_idx", [0, 1])
    def test_real_hud_episode_twice_clean_destroy_and_focus_unchanged(self, round_idx):
        u32 = ctypes.windll.user32
        fg_before = u32.GetForegroundWindow()
        handles_snapshot: tuple[int, ...] = ()

        with HudBridge(HudOverlayConfig(pulse_period_s=0.2)) as bridge:
            assert bridge.hud is not None and bridge.hud.is_running is True
            wp = wrap_planner_with_hud(
                RuleBasedSimPlanner(default_actions=[ProposedAction("click", "保存")]),
                bridge,
            )
            we = wrap_executor_with_hud(CognitiveOrchestrator.create_default().executor, bridge)
            orch = CognitiveOrchestrator.create_default(executor=we)
            res = orch.run_episode(f"真机第 {round_idx + 1} 幕", wp)
            bridge.on_finished(res.status)
            assert res.status == "completed"
            handles_snapshot = bridge.hud.window_handles()
            assert len(handles_snapshot) == 2
            # 主线程不泵任何消息，直接 sleep
            time.sleep(0.2)
            assert u32.GetForegroundWindow() == fg_before

        assert bridge.hud.is_running is False
        assert bridge.hud.window_handles() == ()
        for hwnd in handles_snapshot:
            assert not u32.IsWindow(hwnd)
        assert u32.GetForegroundWindow() == fg_before

    def test_real_hud_main_thread_unpumped_sleep_0_5s_then_exit_no_residue(self):
        u32 = ctypes.windll.user32
        fg_before = u32.GetForegroundWindow()
        with HudBridge(HudOverlayConfig(pulse_period_s=0.2)) as bridge:
            bridge.on_planning(0, 3)
            bridge.on_executed(ProposedAction("click", "按钮"), True, (800, 500))
            time.sleep(0.5)
            handles = bridge.hud.window_handles()
            assert len(handles) == 2
        assert bridge.hud.is_running is False
        for hwnd in handles:
            assert not u32.IsWindow(hwnd)
        assert u32.GetForegroundWindow() == fg_before
