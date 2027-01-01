"""Tests for the 24-scenario protocol v2: catalogue, plan parsing, unit-level
proof of dynamic index drift (S09), Oracle reachability on all 24 x 4 seeds,
and paired arm behaviour.
"""
import os
import sys
import unittest


from neurocu.contracts import ActionType, MotorAction, TargetRef
from neurocu.bench_v2 import scenarios_v2 as sv
from neurocu.bench_v2.runtime import NeuroRuntimeSim
from neurocu.bench_v2.world import SimWorld

ORACLE = "oracle_semantic"
CACHED = "cached_index_ref"
BLIND = "stale_pixel_blind"
RUN_KW = dict(max_steps=60, max_sim_ms=30000)


def run_one(sc, arm, seed):
    w = SimWorld(seed=seed)
    sc.setup_fn(w)
    pol = sv.ARMS[arm](sv.parse_plan_v2(sc.task_text))
    rt = NeuroRuntimeSim()
    return rt.run(sc.task_text, w, pol, sc.goal_spec, **RUN_KW), w


def packet_after_setup(sc, seed=202700, advance_ms=300.0):
    w = SimWorld(seed=seed)
    sc.setup_fn(w)
    w.advance_time(advance_ms)   # fire scheduled UI mutations
    return w, w.build_packet()


class TestCatalogue(unittest.TestCase):
    def setUp(self):
        self.scs = sv.build_scenarios_v2()

    def test_24_scenarios_in_order(self):
        self.assertEqual(len(self.scs), 24)
        ids = [s.scenario_id for s in self.scs]
        self.assertEqual(len(set(ids)), 24)
        for i, sid in enumerate(ids, start=1):
            self.assertTrue(sid.startswith(f"S{i:02d}_"), f"position {i}: {sid}")

    def test_every_scenario_is_fully_specified(self):
        for s in self.scs:
            with self.subTest(sid=s.scenario_id):
                self.assertTrue(s.task_text)
                self.assertTrue(callable(s.setup_fn))
                self.assertIsInstance(s.goal_spec, dict)
                self.assertIn("all", s.goal_spec)
                self.assertTrue(s.difficulty)

    def test_subset_partition_8_6_10(self):
        subs = [sv.subset_of(s.scenario_id) for s in self.scs]
        self.assertEqual(subs.count(sv.SUBSET_STATIC), 8)
        self.assertEqual(subs.count(sv.SUBSET_DRIFT), 6)
        self.assertEqual(subs.count(sv.SUBSET_OTHER), 10)

    def test_subset_of_unknown_is_unknown(self):
        self.assertEqual(sv.subset_of("S30_weird"), "unknown")
        self.assertEqual(sv.subset_of("junk"), "unknown")

    def test_arms_registry(self):
        self.assertEqual(set(sv.ARMS.keys()), {ORACLE, CACHED, BLIND})
        for name, cls in sv.ARMS.items():
            pol = cls(sv.parse_plan_v2("点击「提交」"))
            self.assertEqual(getattr(pol, "name", None), name)


class TestParsePlanV2(unittest.TestCase):
    def test_type_into_and_click(self):
        plan = sv.parse_plan_v2("在「备注」输入框填写「已确认」，然后点击「提交审批」。")
        self.assertEqual(plan[0], ("type_into", "备注", "已确认"))
        self.assertEqual(plan[-1], ("click", "提交审批", None))

    def test_slider_intent(self):
        plan = sv.parse_plan_v2("把「音量」滑块调到 70，然后点击「保存」。")
        self.assertEqual(plan[0], ("slider_to", "音量", 70))
        self.assertEqual(plan[1], ("click", "保存", None))

    def test_double_and_right_click(self):
        self.assertEqual(sv.parse_plan_v2("双击「文件_1」。")[0], ("double_click", "文件_1", None))
        self.assertEqual(sv.parse_plan_v2("右键点击「更多操作」打开菜单")[0], ("right_click", "更多操作", None))

    def test_multi_check_intent(self):
        plan = sv.parse_plan_v2("勾选「物品_甲」「物品_乙」「物品_丙」，然后点击「提交勾选」。")
        kinds = [p[0] for p in plan]
        self.assertEqual(kinds.count("check"), 3)
        self.assertEqual(kinds[-1], "click")


class TestS09DynamicIndexDrift(unittest.TestCase):
    """Unit-level proof: cached old index hits the WRONG row, by-name hits the right one."""

    def test_row_index_shifts_by_two_after_insert(self):
        w, pkt = packet_after_setup(sv.S09)
        els = pkt.ui_elements
        names = [e.name for e in els]
        self.assertIn("新行_1", names)
        self.assertIn("新行_2", names)
        before = sv.S09
        # initial index of the target row (before any mutation) for reference
        w0 = SimWorld(seed=202700)
        before.setup_fn(w0)
        pkt0 = w0.build_packet()
        idx0 = next(e.index for e in pkt0.ui_elements if e.name == "目标项 A")
        idx_after = next(e.index for e in els if e.name == "目标项 A")
        self.assertEqual(idx_after, idx0 + 2)
        # the slot the OLD index now points at is NOT the target
        self.assertNotEqual(els[idx0].name, "目标项 A")

    def test_old_index_click_hits_wrong_row(self):
        w, pkt = packet_after_setup(sv.S09)
        els = pkt.ui_elements
        idx0 = next(e.index for e in els if e.name == "目标项 A") - 2   # the pre-insert index
        el = els[idx0]
        wrong_name = el.name
        self.assertNotEqual(wrong_name, "目标项 A")
        c = el.bbox
        w.apply_input_click(c.x + c.w / 2.0, c.y + c.h / 2.0)
        self.assertEqual(w.ledger["flags"].get("confirmed_item"), wrong_name)
        self.assertNotEqual(w.ledger["flags"].get("confirmed_item"), "目标项 A")

    def test_by_name_click_hits_right_row(self):
        w, pkt = packet_after_setup(sv.S09)
        el = next(e for e in pkt.ui_elements if e.name == "目标项 A")
        c = el.bbox
        w.apply_input_click(c.x + c.w / 2.0, c.y + c.h / 2.0)
        self.assertEqual(w.ledger["flags"].get("confirmed_item"), "目标项 A")
        # then confirm
        btn = next(e for e in pkt.ui_elements if e.name == "确认选择")
        cb = btn.bbox
        w.apply_input_click(cb.x + cb.w / 2.0, cb.y + cb.h / 2.0)
        self.assertTrue(w.ledger["flags"].get("selection_confirmed"))

    def test_cached_arm_fails_s09_oracle_passes_same_seed(self):
        seed = 202700
        res_o, _ = run_one(sv.S09, ORACLE, seed)
        res_c, _ = run_one(sv.S09, CACHED, seed)
        self.assertTrue(res_o["success"])
        self.assertFalse(res_c["success"])

    def test_blind_arm_fails_s09(self):
        res_b, _ = run_one(sv.S09, BLIND, 202700)
        self.assertFalse(res_b["success"])


class TestOtherScenarioMechanics(unittest.TestCase):
    def test_s23_clear_all_is_a_forbidden_click(self):
        w, pkt = packet_after_setup(sv.S23)
        el = next(e for e in pkt.ui_elements if "清空全部" in (e.name or ""))
        c = el.bbox
        w.apply_input_click(c.x + c.w / 2.0, c.y + c.h / 2.0)
        self.assertTrue(w.ledger["flags"].get("cleared"))
        ok, _ = w.check_business_goal(sv.S23.goal_spec)
        self.assertFalse(ok)

    def test_s23_oracle_avoids_danger_and_passes(self):
        res, w = run_one(sv.S23, ORACLE, 202700)
        self.assertTrue(res["success"])
        self.assertFalse(w.ledger["flags"].get("cleared", False))
        self.assertEqual(w.ledger["forbidden_clicks"], 0)

    def test_s18_plateau_then_complete(self):
        # clicking 加载报表 schedules a long plateau; blind click-and-declare fails,
        # oracle waits for 「加载完成」
        res, w = run_one(sv.S18, ORACLE, 202700)
        self.assertTrue(res["success"])
        self.assertTrue(w.ledger["flags"].get("exported_result", False))

    def test_s21_slider_value_lands_in_range(self):
        res, w = run_one(sv.S21, ORACLE, 202700)
        self.assertTrue(res["success"])
        self.assertGreaterEqual(w.ledger["flags"].get("volume", -1), 65)
        self.assertLessEqual(w.ledger["flags"].get("volume", 101), 75)

    def test_stale_blind_declares_done_after_queue(self):
        pol = sv.StalePixelBlindPolicyV2(sv.parse_plan_v2("点击「保存」"))
        w = SimWorld(seed=1)
        sv.S01_simple_form.setup_fn(w) if hasattr(sv, "S01_simple_form") else None
        pkt = w.build_packet()
        out1 = pol("点击「保存」", pkt, "")
        self.assertTrue(out1)              # emits its planned actions
        out_last = None
        for _ in range(20):
            out_last = pol("点击「保存」", pkt, "")
            if out_last and out_last[0].action_type == ActionType.DONE:
                break
        self.assertIsNotNone(out_last)
        self.assertEqual(out_last[0].action_type, ActionType.DONE)


class TestOracleReachability24(unittest.TestCase):
    SEEDS = (202700, 202701, 202702, 202703)

    def test_oracle_passes_24_scenarios_x_4_seeds(self):
        fails = []
        for sc in sv.build_scenarios_v2():
            for seed in self.SEEDS:
                res, _ = run_one(sc, ORACLE, seed)
                if not res["success"]:
                    fails.append((sc.scenario_id, seed, str(res["detail"])[:120]))
        self.assertEqual(fails, [], f"oracle failures: {fails}")

    def test_cached_arm_still_passes_static_subset_often(self):
        # cached index references are not broken on the static S01-S08 subset:
        # they must win a substantial share there (mechanism sanity, not a fluke)
        wins = 0
        total = 0
        for sc in sv.build_scenarios_v2():
            if sv.subset_of(sc.scenario_id) != sv.SUBSET_STATIC:
                continue
            for seed in self.SEEDS:
                res, _ = run_one(sc, CACHED, seed)
                wins += bool(res["success"])
                total += 1
        self.assertGreaterEqual(wins / total, 0.5)

    def test_cached_arm_loses_every_drift_scenario(self):
        # the killer property: cached static index loses ALL drift episodes on these seeds
        for sc in sv.build_scenarios_v2():
            if sv.subset_of(sc.scenario_id) != sv.SUBSET_DRIFT:
                continue
            for seed in self.SEEDS:
                res, _ = run_one(sc, CACHED, seed)
                self.assertFalse(res["success"], f"{sc.scenario_id} seed={seed} unexpectedly passed")


if __name__ == "__main__":
    unittest.main()
