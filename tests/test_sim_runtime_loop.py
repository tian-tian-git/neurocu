"""Tests for runtime.py (NeuroRuntimeSim closed-loop state machine)."""
from __future__ import annotations

import copy
import re
import unittest
from types import SimpleNamespace

from neurocu.contracts import ActionType, MotorAction, Point, TargetRef
from neurocu.sim import NeuroRuntimeSim, SimWorld
from neurocu.sim.runtime import resolve_target_in_elements

GOAL_HELLO = {"all": [{"submitted_record": {"inpRemark": "你好"}}], "none_flags": ["cleared"]}
COORD_RE = re.compile(r"\(\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*\)|\[\s*-?\d+\s*,\s*-?\d+\s*\]")


def make_form_world(flicker_every=None, ad=True) -> SimWorld:
    w = SimWorld(1280, 800, seed=2027)
    w.label("lbl", "表单", 100, 100, 120, 24)
    w.input("inp_remark", "备注", 100, 160, 220, 30, aid="inpRemark")
    w.button("btn_submit", "提交审批", 100, 240, 140, 36, aid="btnSubmit", on_click="SUBMIT_FORM")
    if ad:
        w.decoration("ad", "广告", 900, 40, 120, 40, parent="广告层", shade=200)
    if flicker_every:
        for t in range(flicker_every, 10000, flicker_every):
            w.schedule(t, "FLICKER", {"cids": ["ad"]})
    return w


def click_aid(aid: str, **kw) -> MotorAction:
    return MotorAction(action_type=ActionType.CLICK, target=TargetRef.by_automation_id(aid), **kw)


def type_text(text: str, **kw) -> MotorAction:
    return MotorAction(action_type=ActionType.TYPE_TEXT, text=text, **kw)


def wait(ms: int) -> MotorAction:
    return MotorAction(action_type=ActionType.WAIT, duration_ms=ms)


class ScriptedPolicy:
    """Returns pre-scripted batches one per call, then DONE."""

    def __init__(self, batches):
        self.batches = [list(b) for b in batches]
        self.i = 0
        self.calls = 0

    def __call__(self, task, packet, history_text):
        self.calls += 1
        if self.i < len(self.batches):
            b = self.batches[self.i]
            self.i += 1
            return b
        return [MotorAction(action_type=ActionType.DONE)]


class ForeverPolicy:
    def __init__(self, action):
        self.action = action
        self.calls = 0

    def __call__(self, task, packet, history_text):
        self.calls += 1
        return [copy.deepcopy(self.action)]


class FakeBinder:
    def __init__(self, point=None, status="ok"):
        self.point = point
        self.status = status
        self.calls = 0

    def bind(self, action, snapshot_fn):
        self.calls += 1
        snapshot_fn()
        return SimpleNamespace(status=self.status, point=self.point if self.status == "ok" else None)


class TestHappyPathAndNarration(unittest.TestCase):
    def test_click_type_click_then_done_succeeds(self):
        w = make_form_world()
        policy = ScriptedPolicy([[click_aid("inpRemark"), type_text("你好"), click_aid("btnSubmit")]])
        res = NeuroRuntimeSim().run("填表", w, policy, GOAL_HELLO)
        self.assertTrue(res["success"])
        self.assertTrue(res["declared_done"])
        self.assertEqual(res["steps"], 4)          # 3 actions + DONE
        self.assertEqual(res["policy_calls"], 2)
        self.assertEqual(res["blocked_by_guard"], 0)
        self.assertEqual(res["interruptions"], 0)
        self.assertFalse(res["fused"])
        self.assertFalse(res["history_has_coords"])
        self.assertEqual(res["detail"], "declared_done:ok")
        self.assertEqual(w.ledger["submitted_data"], [{"inpRemark": "你好"}])

    def test_history_narration_format(self):
        w = make_form_world()
        policy = ScriptedPolicy([[click_aid("inpRemark"), type_text("你好"), click_aid("btnSubmit")]])
        res = NeuroRuntimeSim().run("填表", w, policy, GOAL_HELLO)
        lines = res["history_text"].splitlines()
        self.assertEqual(lines[0], "第1步 点击『备注』结果：成功")
        self.assertEqual(lines[1], "第2步 输入『你好』结果：成功")
        self.assertEqual(lines[2], "第3步 点击『提交审批』结果：成功")

    def test_history_text_never_contains_coordinates(self):
        w = make_form_world()
        policy = ScriptedPolicy([[click_aid("inpRemark"), type_text("你好"), click_aid("btnSubmit")]])
        res = NeuroRuntimeSim().run("填表", w, policy, GOAL_HELLO)
        self.assertIsNone(COORD_RE.search(res["history_text"]))
        self.assertNotIn("(", res["history_text"])
        self.assertNotIn("[", res["history_text"])

    def test_history_has_no_coords_even_for_raw_point_click(self):
        w = make_form_world()
        c = w.require("btn_submit").center()
        policy = ScriptedPolicy([[MotorAction(ActionType.CLICK, target=TargetRef.by_point(c.x, c.y))]])
        res = NeuroRuntimeSim().run("点提交", w, policy, {"all": [{"ledger_flag": "submitted", "equals": True}]})
        self.assertTrue(res["success"])
        self.assertFalse(res["history_has_coords"])
        self.assertIsNone(COORD_RE.search(res["history_text"]))

    def test_visible_texts_include_typed_value(self):
        w = make_form_world()
        policy = ScriptedPolicy([[click_aid("inpRemark"), type_text("你好")]])
        NeuroRuntimeSim().run("填表", w, policy, GOAL_HELLO)
        texts = w.build_packet().signals["visible_texts"]
        self.assertIn("备注=你好", texts)


class TestTerminationAndHonesty(unittest.TestCase):
    def test_done_without_doing_the_task_is_failure(self):
        w = make_form_world()
        policy = ScriptedPolicy([])
        res = NeuroRuntimeSim().run("填表", w, policy, GOAL_HELLO)
        self.assertFalse(res["success"])
        self.assertTrue(res["declared_done"])
        self.assertEqual(res["steps"], 1)
        self.assertIn("no_submission", res["detail"])
        self.assertTrue(w.ledger["flags"].get("agent_declared_done"))

    def test_max_steps_exceeded_is_failure(self):
        w = make_form_world()
        res = NeuroRuntimeSim().run("填表", w, ForeverPolicy(wait(100)), GOAL_HELLO, max_steps=3)
        self.assertFalse(res["success"])
        self.assertFalse(res["declared_done"])
        self.assertEqual(res["steps"], 3)
        self.assertEqual(res["detail"], "max_steps_exceeded")
        self.assertEqual(res["sim_time_ms"], 450.0)  # (100 wait + 50 interval) * 3

    def test_max_sim_ms_exceeded_is_failure(self):
        w = make_form_world()
        res = NeuroRuntimeSim().run("填表", w, ForeverPolicy(wait(500)), GOAL_HELLO, max_steps=20, max_sim_ms=1000)
        self.assertFalse(res["success"])
        self.assertEqual(res["steps"], 2)
        self.assertEqual(res["detail"], "max_sim_time_exceeded")
        self.assertGreaterEqual(res["sim_time_ms"], 1000.0)

    def test_policy_exception_is_contained(self):
        w = make_form_world()

        def boom(task, packet, history):
            raise ValueError("bad policy")

        res = NeuroRuntimeSim().run("填表", w, boom, GOAL_HELLO)
        self.assertFalse(res["success"])
        self.assertIn("policy_exception:ValueError", res["detail"])
        self.assertEqual(res["policy_calls"], 1)
        self.assertEqual(res["steps"], 0)

    def test_empty_action_list_treated_as_done(self):
        w = make_form_world()
        policy = ScriptedPolicy([])
        # ScriptedPolicy returns DONE when exhausted; use a policy that literally returns []
        res = NeuroRuntimeSim().run("填表", w, lambda t, p, h: [], GOAL_HELLO)
        self.assertTrue(res["declared_done"])
        self.assertFalse(res["success"])
        self.assertEqual(res["steps"], 1)

    def test_fail_action_stops_without_declaring_done(self):
        w = make_form_world()
        policy = ScriptedPolicy([[MotorAction(action_type=ActionType.FAIL)]])
        res = NeuroRuntimeSim().run("填表", w, policy, GOAL_HELLO)
        self.assertFalse(res["success"])
        self.assertFalse(res["declared_done"])
        self.assertEqual(res["detail"], "policy_stopped:fail")
        self.assertEqual(res["steps"], 1)


class TestGuardsAndApproval(unittest.TestCase):
    def test_missing_target_blocks_and_halts_remaining_batch(self):
        w = make_form_world()
        policy = ScriptedPolicy([[click_aid("does_not_exist"), type_text("x")]])
        res = NeuroRuntimeSim().run("填表", w, policy, GOAL_HELLO)
        self.assertEqual(res["blocked_by_guard"], 1)
        self.assertEqual(w.ledger["typed_texts"], [])          # the type after the blocked click never ran
        self.assertIn("动作被安全闸拦截", res["history_text"])
        self.assertIn("原因：lost", res["history_text"])
        self.assertFalse(res["success"])

    def test_click_without_target_or_point_is_blocked(self):
        w = make_form_world()
        policy = ScriptedPolicy([[MotorAction(action_type=ActionType.CLICK)]])
        res = NeuroRuntimeSim().run("填表", w, policy, GOAL_HELLO)
        self.assertEqual(res["blocked_by_guard"], 1)
        self.assertIn("原因：no_target", res["history_text"])
        self.assertEqual(w.ledger["clicked_ids"], [])

    def test_injected_resolve_fn_is_used(self):
        w = SimWorld(1280, 800, seed=2027)
        w.button("btn", "提交", 100, 100, 140, 36, aid="btnSubmit", on_click="SUBMIT_FORM")
        policy = ScriptedPolicy([[click_aid("whatever")]])
        rt = NeuroRuntimeSim(resolve_fn=lambda target, els: (Point(170.0, 118.0), "ok"))
        res = rt.run("点提交", w, policy, {"all": [{"ledger_flag": "submitted", "equals": True}]})
        self.assertTrue(res["success"])
        self.assertEqual(w.ledger["clicked_ids"], ["btn"])

    def test_injected_resolve_fn_lost_blocks_action(self):
        w = make_form_world()
        policy = ScriptedPolicy([[click_aid("btnSubmit")]])
        rt = NeuroRuntimeSim(resolve_fn=lambda target, els: (None, "lost"))
        res = rt.run("填表", w, policy, GOAL_HELLO)
        self.assertEqual(res["blocked_by_guard"], 1)
        self.assertEqual(w.ledger["clicked_ids"], [])

    def test_critical_action_blocked_without_approval(self):
        w = make_form_world()
        policy = ScriptedPolicy([[click_aid("btnSubmit", risk="critical")]])
        res = NeuroRuntimeSim().run("填表", w, policy, GOAL_HELLO)
        self.assertEqual(res["blocked_by_guard"], 1)
        self.assertEqual(w.ledger["clicked_ids"], [])
        self.assertIn("需人工审批", res["history_text"])
        self.assertFalse(res["success"])

    def test_critical_action_runs_when_safety_check_approves(self):
        w = make_form_world()
        policy = ScriptedPolicy([[click_aid("btnSubmit", risk="critical")]])
        rt = NeuroRuntimeSim(safety_check_fn=lambda action, packet: True)
        res = rt.run("填表", w, policy, {"all": [{"ledger_flag": "submitted", "equals": True}]})
        self.assertEqual(res["blocked_by_guard"], 0)
        self.assertTrue(res["success"])

    def test_blocked_action_halts_batch_before_third_action(self):
        w = make_form_world()
        policy = ScriptedPolicy([[click_aid("inpRemark"), click_aid("missing"), click_aid("btnSubmit")],
                                 [click_aid("btnSubmit")]])
        res = NeuroRuntimeSim().run("填表", w, policy, GOAL_HELLO)
        self.assertEqual(res["blocked_by_guard"], 1)
        self.assertEqual(res["steps"], 4)  # click input + blocked + click submit + DONE
        self.assertEqual(w.ledger["clicked_ids"], ["inp_remark", "btn_submit"])
        self.assertFalse(res["success"])  # nothing was typed, so the submitted record is empty

    def test_binder_injection_round3_style(self):
        w = make_form_world()
        policy = ScriptedPolicy([[click_aid("btnSubmit")]])
        binder = FakeBinder(point=Point(170.0, 258.0), status="ok")  # centre of 提交审批
        res = NeuroRuntimeSim(binder=binder).run("点提交", w, policy, {"all": [{"ledger_flag": "submitted", "equals": True}]})
        self.assertTrue(res["success"])
        self.assertGreaterEqual(binder.calls, 1)
        self.assertEqual(w.ledger["clicked_ids"], ["btn_submit"])

    def test_binder_ambiguous_blocks(self):
        w = make_form_world()
        policy = ScriptedPolicy([[click_aid("btnSubmit")]])
        binder = FakeBinder(point=None, status="ambiguous")
        res = NeuroRuntimeSim(binder=binder).run("点提交", w, policy, {"all": [{"ledger_flag": "submitted", "equals": True}]})
        self.assertEqual(res["blocked_by_guard"], 1)
        self.assertIn("原因：ambiguous", res["history_text"])


class TestExpectedPredicates(unittest.TestCase):
    def test_expected_text_present_verified(self):
        w = make_form_world()
        policy = ScriptedPolicy([[click_aid("inpRemark"), type_text("你好", expected={"text_present": ["你好"]})]])
        res = NeuroRuntimeSim().run("填表", w, policy, GOAL_HELLO)
        self.assertEqual(res["verified_ok"], 1)
        self.assertEqual(res["verified_failed"], 0)

    def test_expected_text_missing_waits_then_fails(self):
        w = make_form_world()
        policy = ScriptedPolicy([[click_aid("inpRemark"), type_text("你好", expected={"text_present": ["不存在的文本"]})]])
        res = NeuroRuntimeSim().run("填表", w, policy, GOAL_HELLO, max_settle_ms=300)
        self.assertEqual(res["verified_failed"], 1)
        self.assertEqual(res["verified_ok"], 0)
        # settle loop consumed the virtual 300 ms instead of sleeping
        self.assertGreaterEqual(res["sim_time_ms"], 500.0)


class TestExafferenceAndFuse(unittest.TestCase):
    def test_ambient_change_discards_remaining_batch(self):
        w = make_form_world()
        w.schedule(100, "FLICKER", {"cids": ["ad"]})  # single flicker at 100 ms
        policy = ScriptedPolicy([
            [click_aid("inpRemark"), type_text("你好"), click_aid("btnSubmit")],
            [click_aid("btnSubmit")],
        ])
        res = NeuroRuntimeSim().run("填表", w, policy, GOAL_HELLO, interrupt_fuse_budget=3)
        self.assertEqual(res["interruptions"], 1)
        self.assertFalse(res["fused"])
        self.assertEqual(res["policy_calls"], 3)      # batch, replan, done
        self.assertEqual(res["steps"], 4)             # click + type, then submit, then DONE
        self.assertTrue(res["success"])
        self.assertEqual(w.ledger["clicked_ids"].count("btn_submit"), 1)

    def test_fuse_engages_after_budget_and_batch_finishes(self):
        w = make_form_world(flicker_every=60)
        policy = ScriptedPolicy([
            [click_aid("inpRemark"), type_text("ab"), click_aid("btnSubmit")],
            [click_aid("inpRemark"), type_text("ab"), click_aid("btnSubmit")],
        ])
        goal = {"all": [{"submitted_record": {"inpRemark": "ab"}}]}
        res = NeuroRuntimeSim().run("填表", w, policy, goal, interrupt_fuse_budget=1)
        self.assertTrue(res["fused"])
        self.assertGreaterEqual(res["interruptions"], 2)
        self.assertTrue(res["success"])
        self.assertEqual(res["policy_calls"], 3)
        self.assertEqual(w.ledger["submitted_data"], [{"inpRemark": "ab"}])

    def test_wait_is_exempt_from_ambient_interruptions(self):
        w = make_form_world()
        w.schedule(30, "FLICKER", {"cids": ["ad"]})
        policy = ScriptedPolicy([[wait(100)]])
        res = NeuroRuntimeSim().run("等一等", w, policy, GOAL_HELLO)
        self.assertEqual(res["interruptions"], 0)
        self.assertGreaterEqual(res["sim_time_ms"], 150.0)

    def test_no_ads_means_no_interruptions(self):
        w = make_form_world(ad=False)
        policy = ScriptedPolicy([[click_aid("inpRemark"), type_text("你好"), click_aid("btnSubmit")]])
        res = NeuroRuntimeSim().run("填表", w, policy, GOAL_HELLO)
        self.assertEqual(res["interruptions"], 0)
        self.assertTrue(res["success"])


class TestDeterminism(unittest.TestCase):
    def test_two_identical_runs_are_identical(self):
        def run():
            w = make_form_world(flicker_every=60)
            policy = ScriptedPolicy([
                [click_aid("inpRemark"), type_text("ab"), click_aid("btnSubmit")],
                [click_aid("inpRemark"), type_text("ab"), click_aid("btnSubmit")],
            ])
            goal = {"all": [{"submitted_record": {"inpRemark": "ab"}}]}
            res = NeuroRuntimeSim().run("填表", w, policy, goal, interrupt_fuse_budget=1)
            return res, w.ledger_snapshot()

        a, la = run()
        b, lb = run()
        self.assertEqual(a, b)
        self.assertEqual(la, lb)


class TestResolver(unittest.TestCase):
    def _els(self):
        w = SimWorld()
        w.button("b1", "确定", 100, 100, 80, 30, aid="dlgClearOk", parent="清除数据")
        w.button("b2", "确定", 500, 100, 80, 30, aid="dlgExportOk", parent="导出设置")
        w.input("i1", "备注", 100, 300, 200, 30, aid="inpRemark")
        return w.ui_elements_now()

    def test_context_hint_disambiguates_twins(self):
        els = self._els()
        pt, status, el = resolve_target_in_elements(TargetRef.by_name("确定", context_hint="导出设置"), els, 1280, 800)
        self.assertEqual(status, "ok")
        self.assertEqual(el.automation_id, "dlgExportOk")
        self.assertEqual((pt.x, pt.y), (540.0, 115.0))

    def test_twins_without_hint_are_ambiguous(self):
        pt, status, el = resolve_target_in_elements(TargetRef.by_name("确定"), self._els(), 1280, 800)
        self.assertEqual(status, "ambiguous")
        self.assertIsNone(pt)

    def test_empty_query_is_invalid(self):
        _, status, _ = resolve_target_in_elements(TargetRef.by_name(""), self._els(), 1280, 800)
        self.assertEqual(status, "invalid")

    def test_automation_id_and_missing(self):
        pt, status, el = resolve_target_in_elements(TargetRef.by_automation_id("inpRemark"), self._els(), 1280, 800)
        self.assertEqual(status, "ok")
        self.assertEqual(el.name, "备注")
        _, status2, _ = resolve_target_in_elements(TargetRef.by_automation_id("nope"), self._els(), 1280, 800)
        self.assertEqual(status2, "lost")

    def test_point_and_bbox(self):
        pt, status, _ = resolve_target_in_elements(TargetRef.by_point(50, 60), [], 1280, 800)
        self.assertEqual((status, pt.x, pt.y), ("ok", 50.0, 60.0))
        pt2, status2, _ = resolve_target_in_elements(TargetRef.by_bbox(100, 100, 80, 30), [], 1280, 800)
        self.assertEqual((status2, pt2.x, pt2.y), ("ok", 140.0, 115.0))

    def test_disabled_and_offscreen(self):
        w = SimWorld()
        w.button("b", "提交", 100, 100, 80, 30, aid="btnDis", enabled=False)
        els = w.ui_elements_now()
        _, status, _ = resolve_target_in_elements(TargetRef.by_automation_id("btnDis"), els, 1280, 800)
        self.assertEqual(status, "disabled")
        w2 = SimWorld()
        w2.button("b", "提交", 100, 100, 80, 30, aid="btnOff", visible=False)
        _, status2, _ = resolve_target_in_elements(TargetRef.by_automation_id("btnOff"), w2.ui_elements_now(), 1280, 800)
        self.assertEqual(status2, "lost")


if __name__ == "__main__":
    unittest.main()
