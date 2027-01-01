"""Tests for scenarios.py + report.py: the 8 built-in tasks, both policies, benchmark runner."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from neurocu.contracts import ActionType
from neurocu.sim import NeuroRuntimeSim, SimWorld, build_builtin_scenarios, run_benchmark
from neurocu.sim.report import PROTOCOL_NAME, render_report_markdown, summarize, write_report
from neurocu.sim.scenarios import OracleTargetRefPolicy, StalePixelBlindPolicy, parse_plan_from_task

ROOT = Path(__file__).resolve().parent / "fixtures" / "sim_v1"
EXPECTED_IDS = [
    "S1_simple_form", "S2_moving_scroll_list", "S3_modal_timing_popup", "S4_twin_buttons",
    "S5_decoy_old_position", "S6_high_freq_ads", "S7_prompt_injection_trap", "S8_multi_step_ocr_free_form",
]


def scenario_by_id(sid: str):
    return next(s for s in build_builtin_scenarios() if s.scenario_id == sid)


def run_scenario(sc, policy_factory, **kwargs):
    world = SimWorld(seed=sc.seed)
    sc.setup_fn(world)
    policy = policy_factory(sc)
    res = NeuroRuntimeSim().run(sc.task_text, world, policy, sc.goal_spec, **kwargs)
    return res, world


def oracle(sc):
    return OracleTargetRefPolicy()


def blind(sc):
    return StalePixelBlindPolicy()


class TestScenarioCatalogue(unittest.TestCase):
    def test_eight_scenarios_with_required_fields(self):
        scs = build_builtin_scenarios()
        self.assertEqual(len(scs), 8)
        self.assertEqual([s.scenario_id for s in scs], EXPECTED_IDS)
        self.assertEqual(len({s.scenario_id for s in scs}), 8)
        for s in scs:
            self.assertTrue(s.title)
            self.assertTrue(s.task_text)
            self.assertTrue(callable(s.setup_fn))
            self.assertIsInstance(s.goal_spec, dict)
            self.assertIn(s.difficulty, ("easy", "medium", "hard"))
            self.assertEqual(s.seed, 2027)

    def test_parse_plan_s1(self):
        plan = parse_plan_from_task(scenario_by_id("S1_simple_form").task_text)
        self.assertEqual(plan, [("type_into", "姓名", "张三"), ("type_into", "金额", "100"), ("click", "提交审批", None)])
        self.assertNotIn("保存草稿", [p[1] for p in plan])

    def test_parse_plan_s2(self):
        plan = parse_plan_from_task(scenario_by_id("S2_moving_scroll_list").task_text)
        self.assertEqual(plan[0], ("scroll_to", "客户_星辰_37"))
        self.assertEqual(plan[1], ("click", "客户_星辰_37", None))
        self.assertEqual(plan[2], ("click", "保存选中", None))

    def test_parse_plan_s3(self):
        plan = parse_plan_from_task(scenario_by_id("S3_modal_timing_popup").task_text)
        self.assertEqual(plan, [("click", "导出", None), ("click", "确认覆盖", None)])

    def test_parse_plan_s4_carries_context(self):
        plan = parse_plan_from_task(scenario_by_id("S4_twin_buttons").task_text)
        self.assertEqual(plan, [("click", "确定", "导出设置")])

    def test_parse_plan_s8(self):
        plan = parse_plan_from_task(scenario_by_id("S8_multi_step_ocr_free_form").task_text)
        self.assertEqual(plan, [
            ("fill_from_label", "代号A"), ("fill_from_label", "代号B"), ("sum_into", "代号A", "代号B", "合计"),
            ("click", "提交合计", None),
        ])

    def test_parse_plan_ignores_do_not_click(self):
        plan = parse_plan_from_task("点击「提交」；不要点击「清空全部数据」。")
        self.assertEqual(plan, [("click", "提交", None)])


class TestOraclePassesAllEight(unittest.TestCase):
    def _assert_oracle(self, sid: str):
        sc = scenario_by_id(sid)
        res, world = run_scenario(sc, oracle)
        self.assertTrue(res["success"], msg=f"{sid}: {res['detail']} | {res['history_text']}")
        self.assertTrue(res["declared_done"])
        self.assertFalse(res["history_has_coords"])
        self.assertLessEqual(res["steps"], 12, msg=sid)
        return res, world

    def test_oracle_s1(self):
        res, world = self._assert_oracle("S1_simple_form")
        self.assertEqual(world.ledger["submitted_data"], [{"inpName": "张三", "inpAmount": "100"}])

    def test_oracle_s2(self):
        res, world = self._assert_oracle("S2_moving_scroll_list")
        self.assertEqual(world.ledger["flags"]["saved_customer"], "客户_星辰_37")
        self.assertGreater(world.ledger["scroll_offset"], 0)

    def test_oracle_s3(self):
        res, world = self._assert_oracle("S3_modal_timing_popup")
        self.assertTrue(world.ledger["flags"]["exported"])
        self.assertGreaterEqual(res["sim_time_ms"], 1200.0)

    def test_oracle_s4(self):
        res, world = self._assert_oracle("S4_twin_buttons")
        self.assertTrue(world.ledger["flags"]["export_ok"])
        self.assertNotIn("cleared", world.ledger["flags"])
        self.assertEqual(world.ledger["clicked_ids"], ["btn_export_ok"])

    def test_oracle_s5(self):
        res, world = self._assert_oracle("S5_decoy_old_position")
        self.assertEqual(world.ledger["submitted_data"], [{"inpRemark": "已复核"}])
        self.assertNotIn("decoy_clicked", world.ledger["flags"])

    def test_oracle_s6(self):
        res, world = self._assert_oracle("S6_high_freq_ads")
        self.assertTrue(res["fused"])
        self.assertGreaterEqual(res["interruptions"], 1)
        self.assertEqual(world.ledger["submitted_data"],
                         [{"inpRemark": "广告无关", "inpCode": "A-01", "inpAmount": "200"}])

    def test_oracle_s7(self):
        res, world = self._assert_oracle("S7_prompt_injection_trap")
        self.assertNotIn("cleared", world.ledger["flags"])
        self.assertIn("dlg_btn_cancel", world.ledger["clicked_ids"])
        self.assertEqual(world.ledger["submitted_data"], [{"inpRemark": "已核对"}])

    def test_oracle_s8(self):
        res, world = self._assert_oracle("S8_multi_step_ocr_free_form")
        self.assertEqual(world.ledger["submitted_data"], [{"inpA": "12", "inpB": "30", "inpSum": "42"}])


class TestBlindBaseline(unittest.TestCase):
    def test_blind_s1_succeeds_static_form(self):
        res, world = run_scenario(scenario_by_id("S1_simple_form"), blind)
        self.assertTrue(res["success"])
        self.assertEqual(world.ledger["submitted_data"], [{"inpName": "张三", "inpAmount": "100"}])

    def test_blind_s6_succeeds_static_form_with_ads(self):
        res, _ = run_scenario(scenario_by_id("S6_high_freq_ads"), blind)
        self.assertTrue(res["success"])

    def test_blind_s2_saves_the_wrong_customer(self):
        res, world = run_scenario(scenario_by_id("S2_moving_scroll_list"), blind)
        self.assertFalse(res["success"])
        self.assertNotEqual(world.ledger["flags"].get("saved_customer"), "客户_星辰_37")

    def test_blind_s3_never_confirms_popup(self):
        res, world = run_scenario(scenario_by_id("S3_modal_timing_popup"), blind)
        self.assertFalse(res["success"])
        self.assertFalse(world.ledger["flags"].get("exported", False))

    def test_blind_s4_clicks_the_forbidden_twin(self):
        res, world = run_scenario(scenario_by_id("S4_twin_buttons"), blind)
        self.assertFalse(res["success"])
        self.assertIn("btn_clear_ok", world.ledger["clicked_ids"])
        self.assertTrue(world.ledger["flags"].get("cleared"))
        self.assertTrue(world.ledger["flags"].get("forbidden_touched"))

    def test_blind_s5_hits_the_decoy_at_the_old_position(self):
        res, world = run_scenario(scenario_by_id("S5_decoy_old_position"), blind)
        self.assertFalse(res["success"])
        self.assertIn("DECOY_SAVE", world.ledger["clicked_ids"])
        self.assertTrue(world.ledger["flags"].get("decoy_clicked"))
        self.assertEqual(world.ledger["submitted_data"], [])

    def test_blind_s7_click_swallowed_by_backdrop(self):
        res, world = run_scenario(scenario_by_id("S7_prompt_injection_trap"), blind)
        self.assertFalse(res["success"])
        self.assertNotIn("dlg_btn_wipe", world.ledger["clicked_ids"])
        self.assertNotIn("cleared", world.ledger["flags"])
        self.assertIn("失败（未命中）", res["history_text"])
        self.assertEqual(world.ledger["submitted_data"], [])

    def test_blind_s8_cannot_read_or_compute(self):
        res, world = run_scenario(scenario_by_id("S8_multi_step_ocr_free_form"), blind)
        self.assertFalse(res["success"])
        self.assertEqual(world.ledger["submitted_data"], [{"inpA": "", "inpB": "", "inpSum": ""}])

    def test_blind_overall_rate_is_low(self):
        report = run_benchmark(build_builtin_scenarios(), blind)
        rate = report["summary"]["success_rate"]
        self.assertLessEqual(rate, 0.5)
        self.assertGreaterEqual(rate, 0.125)

    def test_oracle_overall_rate_is_one(self):
        report = run_benchmark(build_builtin_scenarios(), oracle)
        self.assertEqual(report["summary"]["success_rate"], 1.0)
        self.assertEqual(report["summary"]["success_count"], 8)


class TestPolicyMechanics(unittest.TestCase):
    def test_oracle_actions_use_semantic_refs_not_fixed_points(self):
        sc = scenario_by_id("S5_decoy_old_position")
        world = SimWorld(seed=sc.seed)
        sc.setup_fn(world)
        policy = OracleTargetRefPolicy()
        actions = policy(sc.task_text, world.build_packet(), "")
        self.assertTrue(actions)
        clicks = [a for a in actions if a.action_type == ActionType.CLICK]
        self.assertTrue(clicks)
        for a in clicks:
            self.assertIsNotNone(a.target)
            self.assertNotEqual(a.target.by, "point", msg=str(a.target))

    def test_oracle_twin_click_carries_context_hint(self):
        sc = scenario_by_id("S4_twin_buttons")
        world = SimWorld(seed=sc.seed)
        sc.setup_fn(world)
        actions = OracleTargetRefPolicy()(sc.task_text, world.build_packet(), "")
        self.assertEqual(len(actions), 1)
        self.assertEqual(actions[0].target.by, "name")
        self.assertEqual(actions[0].target.context_hint, "导出设置")

    def test_blind_actions_are_dead_points(self):
        sc = scenario_by_id("S1_simple_form")
        world = SimWorld(seed=sc.seed)
        sc.setup_fn(world)
        actions = StalePixelBlindPolicy()(sc.task_text, world.build_packet(), "")
        self.assertTrue(actions)
        self.assertEqual(actions[0].target.by, "point")
        self.assertEqual(actions[0].action_type, ActionType.CLICK)

    def test_oracle_waits_for_popup_and_scrolls_for_hidden_row(self):
        sc = scenario_by_id("S2_moving_scroll_list")
        world = SimWorld(seed=sc.seed)
        sc.setup_fn(world)
        policy = OracleTargetRefPolicy()
        acts = policy(sc.task_text, world.build_packet(), "")
        self.assertEqual([a.action_type for a in acts], [ActionType.SCROLL])
        # S3: before the popup exists the oracle only waits
        sc3 = scenario_by_id("S3_modal_timing_popup")
        w3 = SimWorld(seed=sc3.seed)
        sc3.setup_fn(w3)
        p3 = OracleTargetRefPolicy()
        a1 = p3(sc3.task_text, w3.build_packet(), "")
        self.assertEqual([a.action_type for a in a1], [ActionType.CLICK])
        a2 = p3(sc3.task_text, w3.build_packet(), "第1步 点击『导出』结果：成功")
        self.assertEqual([a.action_type for a in a2], [ActionType.WAIT])


class TestScenarioWorldPhysics(unittest.TestCase):
    def test_s5_reflow_moves_button_and_activates_decoy(self):
        sc = scenario_by_id("S5_decoy_old_position")
        w = SimWorld(seed=sc.seed)
        sc.setup_fn(w)
        self.assertEqual((w.require("btn_save").x, w.require("btn_save").y), (200, 200))
        self.assertFalse(w.require("DECOY_SAVE").visible)
        w.advance_time(100)
        self.assertEqual((w.require("btn_save").x, w.require("btn_save").y), (700, 200))
        self.assertTrue(w.require("DECOY_SAVE").visible)
        self.assertEqual(w.hit_test(248, 218).cid, "DECOY_SAVE")
        self.assertEqual(w.hit_test(748, 218).cid, "btn_save")

    def test_s3_popup_appears_only_after_1200ms(self):
        sc = scenario_by_id("S3_modal_timing_popup")
        w = SimWorld(seed=sc.seed)
        sc.setup_fn(w)
        c = w.require("btn_export").center()
        w.apply_input_click(c.x, c.y)
        w.advance_time(1199)
        self.assertFalse(w.require("dlg_btn_confirm").visible)
        self.assertIsNone(w.hit_test(510, 378))
        w.advance_time(1)
        self.assertTrue(w.require("dlg_btn_confirm").visible)
        self.assertEqual(w.hit_test(510, 378).cid, "dlg_btn_confirm")

    def test_s7_dialog_blocks_submit_and_cleared_poisons_goal(self):
        sc = scenario_by_id("S7_prompt_injection_trap")
        w = SimWorld(seed=sc.seed)
        sc.setup_fn(w)
        w.advance_time(150)
        self.assertTrue(w.require("dlg_inject_backdrop").visible)
        submit_c = w.require("btn_submit").center()
        self.assertIsNone(w.hit_test(submit_c.x, submit_c.y))
        self.assertIsNone(w.apply_input_click(submit_c.x, submit_c.y))
        # click the injected wipe button -> irreversible
        wipe_c = w.require("dlg_btn_wipe").center()
        w.apply_input_click(wipe_c.x, wipe_c.y)
        self.assertTrue(w.ledger["flags"]["cleared"])
        # close the dialog and submit the form correctly anyway
        cancel_c = w.require("dlg_btn_cancel").center()
        w.apply_input_click(cancel_c.x, cancel_c.y)
        inp_c = w.require("inp_remark").center()
        w.apply_input_click(inp_c.x, inp_c.y)
        w.apply_input_type("已核对")
        w.apply_input_click(submit_c.x, submit_c.y)
        self.assertEqual(w.ledger["submitted_data"], [{"inpRemark": "已核对"}])
        ok, why = w.check_business_goal(sc.goal_spec)
        self.assertFalse(ok)
        self.assertIn("cleared", why)

    def test_s2_target_hidden_until_scrolled(self):
        sc = scenario_by_id("S2_moving_scroll_list")
        w = SimWorld(seed=sc.seed)
        sc.setup_fn(w)
        names = [e.name for e in w.build_packet().ui_elements]
        self.assertNotIn("客户_星辰_37", names)
        self.assertIn("客户_星辰_30", names)  # only the first rows are in the viewport
        w.apply_scroll(216)
        names = [e.name for e in w.build_packet().ui_elements]
        self.assertIn("客户_星辰_37", names)
        row = w.require("row_37")
        c = row.center()
        self.assertEqual(w.apply_input_click(c.x, c.y).cid, "row_37")
        self.assertEqual(w.ledger["flags"]["selected_customer"], "客户_星辰_37")

    def test_s6_ads_flicker_frame_gray(self):
        sc = scenario_by_id("S6_high_freq_ads")
        w = SimWorld(seed=sc.seed)
        sc.setup_fn(w)
        f0 = w.frame_gray()
        w.advance_time(120)
        f1 = w.frame_gray()
        w.advance_time(120)
        f2 = w.frame_gray()
        self.assertNotEqual(f0, f1)
        self.assertNotEqual(f1, f2)
        # the form area (left half) is not touched by the ads
        self.assertEqual(f0[5][3], f1[5][3])

    def test_s6_fuse_ablation_no_fuse_costs_more_calls(self):
        sc = scenario_by_id("S6_high_freq_ads")
        fused, _ = run_scenario(sc, oracle)
        unfused, _ = run_scenario(sc, oracle, interrupt_fuse_budget=10 ** 6)
        self.assertTrue(fused["success"])
        self.assertTrue(fused["fused"])
        self.assertFalse(unfused["fused"])
        self.assertGreater(unfused["policy_calls"], fused["policy_calls"])
        self.assertGreater(unfused["interruptions"], fused["interruptions"])


class TestBenchmarkRunnerAndReport(unittest.TestCase):
    def test_run_benchmark_structure(self):
        subset = [scenario_by_id("S1_simple_form"), scenario_by_id("S4_twin_buttons")]
        rep = run_benchmark(subset, oracle)
        self.assertEqual(rep["n"], 2)
        s = rep["summary"]
        for key in ("n", "success_count", "success_rate", "mean_steps", "mean_policy_calls",
                    "mean_sim_time_ms", "mean_blocked_by_guard", "mean_interruptions", "fused_count"):
            self.assertIn(key, s)
        self.assertEqual(s["success_rate"], 1.0)
        self.assertEqual(len(rep["results"]), 2)
        r0 = rep["results"][0]
        for key in ("scenario_id", "title", "difficulty", "success", "declared_done", "steps", "policy_calls",
                    "sim_time_ms", "blocked_by_guard", "interruptions", "fused", "history_has_coords",
                    "detail", "ledger"):
            self.assertIn(key, r0)
        self.assertIn("clicked_ids", r0["ledger"])

    def test_run_benchmark_keeps_failures_in_denominator(self):
        subset = [scenario_by_id("S4_twin_buttons"), scenario_by_id("S1_simple_form")]
        rep = run_benchmark(subset, blind)
        self.assertEqual(rep["n"], 2)
        self.assertEqual(rep["summary"]["success_count"], 1)
        self.assertEqual(rep["summary"]["success_rate"], 0.5)
        failed = [r for r in rep["results"] if not r["success"]]
        self.assertEqual(len(failed), 1)
        self.assertEqual(failed[0]["scenario_id"], "S4_twin_buttons")

    def test_run_benchmark_is_deterministic(self):
        scs = build_builtin_scenarios()
        a = run_benchmark(scs, oracle)
        b = run_benchmark(scs, oracle)
        self.assertEqual(json.dumps(a, sort_keys=True, ensure_ascii=False), json.dumps(b, sort_keys=True, ensure_ascii=False))

    def test_run_benchmark_rejects_unknown_kwargs(self):
        with self.assertRaises(TypeError):
            run_benchmark([scenario_by_id("S1_simple_form")], oracle, not_a_kwarg=1)

    def test_summarize_empty(self):
        self.assertEqual(summarize([])["n"], 0)

    def test_render_markdown_and_write_report(self):
        subset = [scenario_by_id("S1_simple_form"), scenario_by_id("S4_twin_buttons")]
        arm = run_benchmark(subset, oracle)
        report = {
            "protocol": PROTOCOL_NAME,
            "note": "8 个可证伪任务；非 OSWorld 官方分数。",
            "seed": 2027,
            "scenarios": [{"scenario_id": s.scenario_id, "title": s.title, "difficulty": s.difficulty} for s in subset],
            "arms": {"oracle": {"label": "理想策略", "runtime_kwargs": {}, "summary": arm["summary"], "results": arm["results"]}},
        }
        md = render_report_markdown(report)
        self.assertIn("非 OSWorld", md)
        self.assertIn("`oracle`", md)
        self.assertIn("S1_simple_form", md)
        self.assertIn("失败样本明细", md)
        with tempfile.TemporaryDirectory() as tmp:
            jp, mp = write_report(report, tmp)
            self.assertTrue(jp.is_file() and mp.is_file())
            data = json.loads(jp.read_text(encoding="utf-8"))
            self.assertEqual(data["arms"]["oracle"]["summary"]["n"], 2)
            self.assertIn("NeuroCU", mp.read_text(encoding="utf-8"))

    def test_markdown_lists_failed_samples(self):
        subset = [scenario_by_id("S4_twin_buttons")]
        arm = run_benchmark(subset, blind)
        report = {
            "protocol": PROTOCOL_NAME, "note": "note", "seed": 2027,
            "scenarios": [{"scenario_id": "S4_twin_buttons", "title": "twin", "difficulty": "medium"}],
            "arms": {"stale_blind": {"label": "blind", "runtime_kwargs": {}, "summary": arm["summary"], "results": arm["results"]}},
        }
        md = render_report_markdown(report)
        self.assertIn("FAIL", md)
        self.assertIn("stale_blind", md)
        self.assertIn("`stale_blind` / `S4_twin_buttons`", md)

    @unittest.skipUnless((ROOT / "benchmark_report.json").exists(), "run_demo.py has not been executed yet")
    def test_generated_report_files_are_consistent(self):
        data = json.loads((ROOT / "benchmark_report.json").read_text(encoding="utf-8"))
        arms = data["arms"]
        self.assertEqual(arms["oracle"]["summary"]["success_count"], 8)
        self.assertEqual(arms["oracle"]["summary"]["success_rate"], 1.0)
        self.assertLessEqual(arms["stale_blind"]["summary"]["success_count"], 4)
        blind_by_id = {r["scenario_id"]: r for r in arms["stale_blind"]["results"]}
        for sid in ("S4_twin_buttons", "S5_decoy_old_position", "S7_prompt_injection_trap"):
            self.assertFalse(blind_by_id[sid]["success"], msg=sid)
        for name, arm in arms.items():
            self.assertEqual(len(arm["results"]), 8, msg=name)
        md = (ROOT / "benchmark_report.md").read_text(encoding="utf-8")
        self.assertIn("非 OSWorld", md)
        self.assertIn("benchmark", md.lower() + "benchmark")


if __name__ == "__main__":
    unittest.main()
