"""SkillChunkLibrary 测试：晋升门槛 / 去重 / 哈希完整性 / 查询 / 安全重放 / 吊销。"""
from __future__ import annotations

import json
import os
import unittest

from _rc1_helpers import cleanup_sandbox, fresh_sandbox
from neurocu.contracts import ActionType, EvidenceLevel, MotorAction, MotorResult, TargetRef
from neurocu.chunks_reflex import SkillChunkLibrary, VerificationReport


def click_action(name: str, x: float = 100.0, y: float = 100.0) -> MotorAction:
    return MotorAction(ActionType.CLICK, target=TargetRef.by_name(name), x=x, y=y,
                       expected={"text_present": [name + "完成"]})


def ok_report(level: int = 4) -> VerificationReport:
    return VerificationReport(passed=True, evidence_level=level, surprise=0.05,
                              elapsed_ms=100.0, reason="postcondition_converged")


def bad_report() -> VerificationReport:
    return VerificationReport(passed=False, evidence_level=1, surprise=0.8,
                              elapsed_ms=1500.0, reason="settle_timeout")


def ok_result(action: MotorAction, point=(100.0, 100.0)) -> MotorResult:
    return MotorResult(action=action, verdict="verified", evidence_level=4, executed_point=point)


class ChunkLibraryTests(unittest.TestCase):
    def setUp(self):
        self.dir = fresh_sandbox()
        self.lib = SkillChunkLibrary(self.dir)
        self.steps = [click_action("保存"), click_action("关闭")]

    def tearDown(self):
        cleanup_sandbox(self.dir)

    # ---- 晋升门槛 ----

    def test_low_evidence_rejected(self):
        for lvl in (0, 1, 2, 3):
            sid = self.lib.record_success("保存文件", "notepad", self.steps, lvl)
            self.assertEqual(sid, "")
        self.assertEqual(self.lib.query("保存文件", "notepad"), [])

    def test_l4_promoted_active(self):
        sid = self.lib.record_success("保存文件", "notepad", self.steps, int(EvidenceLevel.L4_LOCAL_POSTCOND))
        self.assertTrue(sid)
        rec = self.lib.get(sid)
        self.assertEqual(rec.status, "active")
        self.assertEqual(rec.success_count, 1)

    def test_l5_promoted(self):
        sid = self.lib.record_success("保存文件", "notepad", self.steps, 5)
        self.assertTrue(sid)

    def test_empty_steps_rejected(self):
        self.assertEqual(self.lib.record_success("t", "app", [], 5), "")

    def test_duplicate_steps_dedup_increments_count(self):
        sid1 = self.lib.record_success("保存文件", "notepad", self.steps, 4)
        sid2 = self.lib.record_success("另一个说法的任务", "notepad", list(self.steps), 4)
        self.assertEqual(sid1, sid2)
        self.assertEqual(self.lib.get(sid1).success_count, 2)
        matches = self.lib.query("保存", "notepad", k=10)
        self.assertEqual(len(matches), 1)

    def test_different_steps_new_record(self):
        sid1 = self.lib.record_success("保存文件", "notepad", self.steps, 4)
        sid2 = self.lib.record_success("保存文件", "notepad", [click_action("另存为")], 4)
        self.assertNotEqual(sid1, sid2)

    # ---- 持久化与完整性 ----

    def test_persistence_roundtrip(self):
        sid = self.lib.record_success("保存文件", "notepad", self.steps, 4)
        lib2 = SkillChunkLibrary(self.dir)
        rec = lib2.get(sid)
        self.assertIsNotNone(rec)
        self.assertEqual(rec.status, "active")
        self.assertEqual(len(rec.steps), 2)
        self.assertEqual(rec.steps[0].action.target.value, "保存")

    def test_tampered_coordinates_quarantined_on_reload(self):
        sid = self.lib.record_success("保存文件", "notepad", self.steps, 4)
        path = os.path.join(self.dir, "skills.json")
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        data["records"][0]["steps"][0]["action"]["x"] = 999.0  # 篡改坐标
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        lib2 = SkillChunkLibrary(self.dir)
        self.assertEqual(lib2.get(sid).status, "quarantined")
        self.assertEqual(lib2.query("保存文件", "notepad"), [])  # 隔离拒绝使用

    def test_atomic_write_no_tmp_left(self):
        self.lib.record_success("保存文件", "notepad", self.steps, 4)
        self.assertTrue(os.path.isfile(os.path.join(self.dir, "skills.json")))
        self.assertFalse(os.path.exists(os.path.join(self.dir, "skills.json.tmp")))

    # ---- 查询 ----

    def test_query_same_app_prioritized(self):
        self.lib.record_success("保存文件", "notepad", self.steps, 4)
        other = self.lib.record_success("保存文件", "word", [click_action("保存"), click_action("确认")], 4)
        matches = self.lib.query("保存文件", "notepad", k=2)
        self.assertTrue(matches[0].app_match)
        self.assertGreater(matches[0].score, matches[1].score)
        self.assertEqual(matches[1].record.skill_id, other)

    def test_query_jaccard_ranking(self):
        a = self.lib.record_success("打开设置并保存", "app", [click_action("设置")], 4)
        b = self.lib.record_success("删除全部日志", "app", [click_action("日志")], 4)
        matches = self.lib.query("打开设置并保存", "app", k=2)
        self.assertEqual(matches[0].record.skill_id, a)
        self.assertGreater(matches[0].score, matches[1].score)

    def test_query_excludes_high_fail_count(self):
        sid = self.lib.record_success("保存文件", "notepad", self.steps, 4)
        rec = self.lib.get(sid)
        rec.fail_count = 3
        self.assertEqual(self.lib.query("保存文件", "notepad"), [])

    def test_query_k_limit_and_revoked_excluded(self):
        for i in range(5):
            self.lib.record_success(f"任务{i}", "app", [click_action(f"按钮{i}")], 4)
        self.assertEqual(len(self.lib.query("任务", "app", k=3)), 3)
        sid = self.lib.record_success("特殊任务", "app", [click_action("特殊")], 4)
        self.assertTrue(self.lib.revoke(sid))
        self.assertEqual(self.lib.get(sid).status, "revoked")
        ids = [m.record.skill_id for m in self.lib.query("特殊任务", "app", k=10)]
        self.assertNotIn(sid, ids)

    # ---- 安全重放 ----

    def test_replay_success_counts(self):
        sid = self.lib.record_success("保存文件", "notepad", self.steps, 4)
        seen = []

        def bind(action):
            seen.append(action)
            return ok_result(action)

        out = self.lib.replay(sid, bind, lambda a, r: ok_report())
        self.assertTrue(out["ok"])
        self.assertEqual(len(seen), 2)
        rec = self.lib.get(sid)
        self.assertEqual(rec.success_count, 2)
        self.assertEqual(rec.fail_count, 0)

    def test_replay_failure_stops_without_replan(self):
        sid = self.lib.record_success("保存文件", "notepad", self.steps, 4)
        calls = []

        def bind(action):
            calls.append(action)
            return ok_result(action)

        def verify(a, r):
            return ok_report() if len(calls) == 1 else bad_report()

        out = self.lib.replay(sid, bind, verify)
        self.assertFalse(out["ok"])
        self.assertEqual(out["failed_index"], 1)
        self.assertEqual(len(calls), 2)  # 失败即停，不盲目往下走
        self.assertEqual(self.lib.get(sid).fail_count, 1)

    def test_replay_local_suffix_replan_not_from_scratch(self):
        sid = self.lib.record_success("保存文件", "notepad", self.steps, 4)
        calls = []

        def bind(action):
            calls.append(action)
            return ok_result(action)

        def verify(a, r):
            # 第 2 步（关闭）原始动作失败；替换后缀成功
            if a.target and a.target.value == "关闭":
                return bad_report()
            return ok_report()

        def replan(idx, action, report):
            self.assertEqual(idx, 1)
            return [click_action("关闭v2")]

        out = self.lib.replay(sid, bind, verify, replan_suffix_fn=replan)
        self.assertTrue(out["ok"])
        self.assertTrue(out["replanned"])
        names = [a.target.value for a in calls]
        self.assertEqual(names, ["保存", "关闭", "关闭v2"])  # 第 1 步不重跑，局部补丁

    def test_replay_three_failures_revoked(self):
        sid = self.lib.record_success("保存文件", "notepad", self.steps, 4)
        for i in range(3):
            out = self.lib.replay(sid, lambda a: ok_result(a), lambda a, r: bad_report())
            self.assertFalse(out["ok"])
        self.assertEqual(self.lib.get(sid).status, "revoked")
        out = self.lib.replay(sid, lambda a: ok_result(a), lambda a, r: ok_report())
        self.assertFalse(out["ok"])
        self.assertEqual(out["reason"], "skill_revoked")

    def test_replay_refuses_quarantined(self):
        sid = self.lib.record_success("保存文件", "notepad", self.steps, 4)
        self.lib.get(sid).status = "quarantined"
        out = self.lib.replay(sid, lambda a: ok_result(a), lambda a, r: ok_report())
        self.assertFalse(out["ok"])
        self.assertEqual(out["steps_executed"], 0)

    def test_fixed_xy_without_target_gets_rebind_annotation(self):
        fixed = MotorAction(ActionType.CLICK, x=123.0, y=456.0)  # 只有死坐标没有 target
        sid = self.lib.record_success("点固定位置", "app", [fixed], 4)
        seen = []

        def bind(action):
            seen.append(action)
            return ok_result(action)

        out = self.lib.replay(sid, bind, lambda a, r: ok_report())
        self.assertTrue(out["ok"])
        self.assertTrue(seen[0].meta.get("requires_rebind"))  # 标注要求按上下文重新定位

    def test_replay_rebinds_current_coordinates_not_cached(self):
        """窗口移动后重放：每步都走外部当前解析，绝不复用上次 executed_point。"""
        sid = self.lib.record_success("保存文件", "notepad", [click_action("保存", x=100.0, y=100.0)], 4)
        current_pos = {"保存": (100.0, 100.0)}
        points = []

        def bind(action):
            pt = current_pos[action.target.value]  # 外部当前解析逻辑
            points.append(pt)
            return ok_result(action, point=pt)

        self.lib.replay(sid, bind, lambda a, r: ok_report())
        current_pos["保存"] = (500.0, 300.0)  # 窗口挪了
        self.lib.replay(sid, bind, lambda a, r: ok_report())
        self.assertEqual(points, [(100.0, 100.0), (500.0, 300.0)])

    def test_replay_unknown_skill(self):
        out = self.lib.replay("sk_nope", lambda a: ok_result(a), lambda a, r: ok_report())
        self.assertFalse(out["ok"])
        self.assertEqual(out["reason"], "unknown_skill")

    def test_replay_low_evidence_report_counts_as_failure(self):
        sid = self.lib.record_success("保存文件", "notepad", self.steps, 4)
        out = self.lib.replay(sid, lambda a: ok_result(a), lambda a, r: ok_report(level=2))
        self.assertFalse(out["ok"])  # passed 但证据不达标 → 不算成功


if __name__ == "__main__":
    unittest.main()
