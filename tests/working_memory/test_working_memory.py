# -*- coding: utf-8 -*-
"""working_memory 单元测试（unittest 风格，pytest 运行）。

覆盖：容量 7±2 淘汰顺序、pinned 保护、子目标栈深上限、敏感 meta 过滤、
情景检索打分/排序稳定性（同输入 5 次一致）、record_feedback 双向影响、
截断防超长、snapshot/restore 往返等价、坏 restore 抛 ValueError 且原状态不变、
非单调时间戳安全、16 线程并发、上下文包 JSON 可序列化且无敏感明文。
"""
from __future__ import annotations

import copy
import json
import math
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor

from neurocu.working_memory import (
    DEFAULT_SENSITIVE_MARKERS,
    EpisodicMemory,
    EpisodicTrace,
    RetrievedExperience,
    WorkingMemory,
    sanitize_meta,
    tokenize,
    truncate_summary,
)


def make_wm(**kw) -> WorkingMemory:
    return WorkingMemory(**kw)


def make_em(now: float = 1_000_000.0) -> EpisodicMemory:
    return EpisodicMemory(clock=lambda: now)


# ---------------------------------------------------------------------------
class TestCapacityEviction(unittest.TestCase):
    def test_default_capacity_is_seven(self):
        wm = make_wm()
        for i in range(10):
            wm.remember_step("click", f"t{i}", "success")
        steps = wm.recent_steps()
        self.assertEqual(len(steps), 7)                       # A1 默认容量 7
        self.assertEqual([s["target_summary"] for s in steps],
                         [f"t{i}" for i in range(3, 10)])     # A2 FIFO 淘汰最旧

    def test_capacity_configurable_within_7_plus_minus_2(self):
        for cap in (2, 5, 9, 12):
            wm = make_wm(capacity=cap, max_depth=cap)
            for i in range(cap + 3):
                wm.remember_step("click", f"t{i}", "ok")
            self.assertEqual(len(wm.recent_steps()), cap)     # A3 可配容量生效

    def test_capacity_invalid_types_and_range(self):
        for bad in (True, 1.5, "7", None, 1, 13, 0):
            with self.assertRaises(ValueError):
                make_wm(capacity=bad)                          # A4 严格校验
        with self.assertRaises(ValueError):
            make_wm(capacity=7, max_depth=8)                   # A5 深度不得超容量

    def test_eviction_event_recorded(self):
        wm = make_wm(capacity=2, max_depth=2)
        wm.remember_step("click", "a", "ok")
        wm.remember_step("click", "b", "ok")
        wm.remember_step("click", "c", "ok")
        events = wm.eviction_events()
        self.assertEqual(len(events), 1)                       # A6 事件记录
        self.assertEqual(events[0]["kind"], "step")            # A7
        self.assertEqual(events[0]["reason"], "capacity_nonpinned")  # A8
        self.assertEqual(events[0]["title"], "a")              # A9 被淘汰者

    def test_pinned_survives_nonpinned_eviction(self):
        wm = make_wm(capacity=3, max_depth=3)
        wm.remember_step("click", "key-step", "ok", pinned=True)
        for i in range(5):
            wm.remember_step("click", f"n{i}", "ok")
        summaries = [s["target_summary"] for s in wm.recent_steps()]
        self.assertIn("key-step", summaries)                   # A10 pinned 保护
        self.assertEqual(len(summaries), 3)                    # A11
        self.assertNotIn("n0", summaries)                      # A12 非 pinned 先走
        self.assertNotIn("n1", summaries)                      # A13

    def test_all_pinned_lru_eviction_with_event(self):
        wm = make_wm(capacity=2, max_depth=2)
        wm.remember_step("click", "p0", "ok", pinned=True)
        wm.remember_step("click", "p1", "ok", pinned=True)
        wm.remember_step("click", "p2", "ok", pinned=True)
        summaries = [s["target_summary"] for s in wm.recent_steps()]
        self.assertEqual(summaries, ["p1", "p2"])              # A14 全 pinned 按 LRU
        ev = wm.eviction_events()
        self.assertEqual(ev[-1]["reason"], "capacity_pinned_lru")  # A15
        self.assertTrue(ev[-1]["pinned"])                      # A16

    def test_pinned_evicted_last_mixed(self):
        wm = make_wm(capacity=3, max_depth=3)
        wm.remember_step("click", "p-old", "ok", pinned=True)
        wm.remember_step("click", "n1", "ok")
        wm.remember_step("click", "n2", "ok")
        wm.remember_step("click", "n3", "ok")  # 淘汰 n1（最旧非 pinned），p-old 保留
        self.assertIn("p-old", [s["target_summary"] for s in wm.recent_steps()])  # A17


class TestSubgoalStack(unittest.TestCase):
    def test_push_pop_current(self):
        wm = make_wm()
        self.assertIsNone(wm.current_subgoal())                # A18 空栈
        self.assertIsNone(wm.pop_subgoal())                    # A19
        wm.push_subgoal("root")
        wm.push_subgoal("child")
        self.assertEqual(wm.current_subgoal().title, "child")  # A20 栈顶
        self.assertEqual(wm.pop_subgoal().title, "child")      # A21 LIFO
        self.assertEqual(wm.current_subgoal().title, "root")   # A22

    def test_default_max_depth_five(self):
        wm = make_wm()
        for i in range(7):
            wm.push_subgoal(f"g{i}")
        stack = wm.subgoal_stack()
        self.assertEqual(len(stack), 5)                        # A23 默认深度 5
        self.assertEqual(stack[-1]["title"], "g6")             # A24 栈顶保留
        self.assertNotIn("g0", [s["title"] for s in stack])    # A25 最旧非栈顶淘汰

    def test_depth_eviction_skips_pinned(self):
        wm = make_wm(max_depth=3)
        wm.push_subgoal("pinned-base", pinned=True)
        wm.push_subgoal("mid")
        wm.push_subgoal("top")
        wm.push_subgoal("new-top")  # 候选: pinned-base(pinned), mid → 淘汰 mid
        titles = [s["title"] for s in wm.subgoal_stack()]
        self.assertEqual(titles, ["pinned-base", "top", "new-top"])  # A26
        ev = wm.eviction_events()
        self.assertEqual(ev[-1]["reason"], "depth_nonpinned")  # A27
        self.assertEqual(ev[-1]["title"], "mid")               # A28

    def test_depth_all_pinned_lru_never_evicts_top(self):
        wm = make_wm(max_depth=2)
        wm.push_subgoal("p0", pinned=True)
        wm.push_subgoal("p1", pinned=True)
        wm.push_subgoal("p2", pinned=True)  # 除栈顶外全 pinned → LRU 淘汰 p0
        titles = [s["title"] for s in wm.subgoal_stack()]
        self.assertEqual(titles, ["p1", "p2"])                 # A29 栈顶永不淘汰
        self.assertEqual(wm.eviction_events()[-1]["reason"], "depth_pinned_lru")  # A30

    def test_returned_subgoal_is_copy(self):
        wm = make_wm()
        wm.push_subgoal("g", {"k": [1, 2]})
        sg = wm.current_subgoal()
        sg.meta["k"].append(99)                                # 外部修改副本
        self.assertEqual(wm.current_subgoal().meta["k"], [1, 2])  # A31 无别名泄漏


class TestSensitiveFiltering(unittest.TestCase):
    def test_default_markers_removed_case_insensitive(self):
        wm = make_wm()
        meta = {"Password": "p1", "access_TOKEN": "t1", "my_api_key_v2": "k1",
                "client_secret": "s1", "panel": "network"}
        wm.push_subgoal("g", meta)
        got = wm.current_subgoal().meta
        self.assertEqual(got, {"panel": "network"})            # A32 四类默认标记
        self.assertEqual(len(DEFAULT_SENSITIVE_MARKERS), 4)    # A33

    def test_custom_markers(self):
        wm = make_wm(sensitive_keys=["credential"])
        wm.push_subgoal("g", {"credential_blob": "x", "password": "keep-now", "ok": 1})
        got = wm.current_subgoal().meta
        self.assertNotIn("credential_blob", got)               # A34 自定义标记
        self.assertIn("password", got)                         # A35 默认标记被替换
        self.assertEqual(got["ok"], 1)                         # A36

    def test_non_json_and_non_str_keys_dropped(self):
        wm = make_wm()
        wm.push_subgoal("g", {7: "int-key", "obj": object(), "nan": float("nan"),
                              "nested": {"a": [1, "two"]}})
        got = wm.current_subgoal().meta
        self.assertEqual(set(got), {"nested"})                 # A37 白名单值
        self.assertEqual(got["nested"], {"a": [1, "two"]})     # A38

    def test_sanitize_meta_helper(self):
        out = sanitize_meta({"Secret_X": "s", "plain": "v"})
        self.assertEqual(out, {"plain": "v"})                  # A39
        self.assertEqual(sanitize_meta(None), {})              # A40


class TestTruncation(unittest.TestCase):
    def test_long_summary_truncated_at_ingest(self):
        wm = make_wm()
        rec = wm.remember_step("type", "x" * 500, "ok")
        self.assertLessEqual(len(rec.target_summary), 120)     # A41 入库即截断
        self.assertTrue(rec.target_summary.endswith("…"))      # A42

    def test_exact_limit_unchanged(self):
        self.assertEqual(truncate_summary("a" * 120), "a" * 120)  # A43
        self.assertEqual(len(truncate_summary("a" * 121)), 120)   # A44
        self.assertEqual(truncate_summary("abc", 1), "…")         # A45 limit=1

    def test_custom_summary_limit(self):
        wm = make_wm(summary_limit=10)
        rec = wm.remember_step("click", "y" * 50, "ok")
        self.assertEqual(len(rec.target_summary), 10)          # A46

    def test_invalid_truncate_args(self):
        with self.assertRaises(ValueError):
            truncate_summary("abc", 0)                          # A47
        with self.assertRaises(TypeError):
            truncate_summary(123)                               # A48


class TestEpisodicRetrieval(unittest.TestCase):
    def setUp(self):
        self.em = make_em()

    def _add(self, tid, tags, ui="dlg", goal="close popup", outcome="success",
             lesson="do it", ts=1_000_000.0, sc=0, fc=0):
        return self.em.add_trace(tid, tags, ui, goal, outcome, lesson,
                                 created_at=ts, success_count=sc, fail_count=fc)

    def test_tag_overlap_ranking(self):
        self._add("both", ["popup", "modal"])
        self._add("one", ["popup"])
        self._add("none", ["settings"])
        hits = self.em.retrieve(["popup", "modal"])
        ids = [h.trace_id for h in hits]
        self.assertEqual(ids[0], "both")                        # A49 重合多者先
        self.assertNotIn("none", ids)                           # A50 无重合被过滤

    def test_idf_rare_tag_weighs_more(self):
        for i in range(6):
            self._add(f"common{i}", ["common"])
        self._add("rare-hit", ["rare"])
        hits = self.em.retrieve(["common", "rare"], top_k=10)
        self.assertEqual(hits[0].trace_id, "rare-hit")          # A51 罕见标签 IDF 高

    def test_ui_substring_match_boost(self):
        self._add("ui-match", ["popup"], ui="确认弹窗 确定按钮")
        self._add("ui-miss", ["popup"], ui="完全无关界面")
        hits = self.em.retrieve(["popup"], query_ui_signature="确认弹窗")
        self.assertEqual(hits[0].trace_id, "ui-match")          # A52 UI 子串加成
        self.assertGreater(hits[0].score, hits[1].score)        # A53

    def test_goal_token_overlap(self):
        self._add("goal-match", ["popup"], goal="close the popup dialog")
        self._add("goal-miss", ["popup"], goal="unrelated task")
        hits = self.em.retrieve(["popup"], goal="close popup")
        self.assertEqual(hits[0].trace_id, "goal-match")        # A54

    def test_success_beats_failure_same_context(self):
        self._add("fail", ["popup"], outcome="failure", lesson="坑")
        self._add("win", ["popup"], outcome="success", lesson="成功路径")
        hits = self.em.retrieve(["popup"])
        self.assertEqual(hits[0].trace_id, "win")               # A55 成功加成
        fail_hit = next(h for h in hits if h.trace_id == "fail")
        self.assertTrue(fail_hit.caution)                       # A56 failure→caution
        self.assertEqual(fail_hit.lesson, "坑")                 # A57 避坑 lesson 保留

    def test_caution_when_fail_count_exceeds_success(self):
        self._add("mixed", ["popup"], outcome="success", sc=1, fc=3)
        hits = self.em.retrieve(["popup"])
        self.assertTrue(hits[0].caution)                        # A58 坑多→caution

    def test_score_bounded_zero_one(self):
        self._add("a", ["x", "y"], ui="dlg", goal="g", sc=100, fc=0)
        self._add("b", ["x"], outcome="failure", fc=100)
        for q in (["x"], ["x", "y"], ["zzz"], []):
            for h in self.em.retrieve(q, query_ui_signature="dlg", goal="g", top_k=10):
                self.assertGreaterEqual(h.score, 0.0)           # A59 下界
                self.assertLessEqual(h.score, 1.0)              # A60 上界

    def test_top_k_and_min_score(self):
        for i in range(6):
            self._add(f"t{i}", ["popup"])
        self.assertEqual(len(self.em.retrieve(["popup"], top_k=2)), 2)   # A61
        self.assertEqual(self.em.retrieve(["popup"], min_score=0.999999,
                                          top_k=10), [])                  # A62 阈值过滤
        self.assertEqual(self.em.retrieve(["popup"], top_k=0), [])        # A63
        with self.assertRaises(ValueError):
            self.em.retrieve(["popup"], min_score=1.5)                    # A63b 越界拒绝

    def test_determinism_five_runs_identical(self):
        for i in range(8):
            self._add(f"t{i}", ["popup", "modal"] if i % 2 else ["popup"],
                      outcome="success" if i % 3 else "failure", sc=i, fc=i % 2)
        runs = [self.em.retrieve(["popup", "modal"], query_ui_signature="dlg",
                                 goal="close popup", top_k=8) for _ in range(5)]
        for r in runs[1:]:
            self.assertEqual(r, runs[0])                        # A64 5 次完全一致

    def test_tie_break_by_id_lexicographic(self):
        self._add("zeta", ["popup"])   # 先插入 zeta
        self._add("alpha", ["popup"])  # 后插入 alpha，同分
        hits = self.em.retrieve(["popup"])
        self.assertEqual([h.trace_id for h in hits], ["alpha", "zeta"])  # A65 同分按 id

    def test_duplicate_id_rejected(self):
        self._add("dup", ["popup"])
        with self.assertRaises(ValueError):
            self._add("dup", ["other"])                         # A66

    def test_invalid_outcome_rejected(self):
        with self.assertRaises(ValueError):
            self.em.add_trace("bad", ["t"], "ui", "g", "unknown", "l")  # A67

    def test_empty_library_returns_empty(self):
        self.assertEqual(self.em.retrieve(["anything"]), [])    # A68

    def test_retrieved_is_frozen_dataclass(self):
        self._add("a", ["popup"])
        h = self.em.retrieve(["popup"])[0]
        self.assertIsInstance(h, RetrievedExperience)           # A69
        with self.assertRaises(Exception):
            h.score = 0.5                                       # A70 frozen


class TestFeedback(unittest.TestCase):
    def setUp(self):
        self.em = make_em()
        self.em.add_trace("pit", ["popup"], "dlg", "g", "failure", "坑", created_at=1e6)
        self.em.add_trace("path", ["popup"], "dlg", "g", "success", "路", created_at=1e6)

    def test_feedback_counters(self):
        t = self.em.record_feedback("path", True)
        self.assertEqual(t.success_count, 1)                    # A71
        self.assertEqual(t.fail_count, 0)                       # A72
        t2 = self.em.record_feedback("path", False)
        self.assertEqual(t2.fail_count, 1)                      # A73
        self.assertEqual(t2.success_count, 1)                   # A74

    def test_unknown_id_raises_keyerror(self):
        with self.assertRaises(KeyError):
            self.em.record_feedback("nope", True)               # A75

    def test_success_feedback_raises_rank(self):
        before = {h.trace_id: h.score for h in self.em.retrieve(["popup"], "dlg", "g")}
        for _ in range(6):
            self.em.record_feedback("pit", True)
        after = {h.trace_id: h.score for h in self.em.retrieve(["popup"], "dlg", "g")}
        self.assertGreater(after["pit"], before["pit"])         # A76 成功反馈提权
        self.assertEqual(after["path"], before["path"])         # A77 未动者不变

    def test_failure_feedback_sinks_below_fresh_pit(self):
        self.assertEqual(self.em.retrieve(["popup"], "dlg", "g")[0].trace_id, "path")  # A78
        for _ in range(5):
            self.em.record_feedback("path", False)
        hits = self.em.retrieve(["popup"], "dlg", "g")
        self.assertEqual(hits[0].trace_id, "pit")               # A79 反复失败沉底
        path_hit = next(h for h in hits if h.trace_id == "path")
        self.assertTrue(path_hit.caution)                       # A80 翻转为 caution

    def test_feedback_requires_bool(self):
        with self.assertRaises(ValueError):
            self.em.record_feedback("path", 1)                  # A81 拒绝非 bool


class TestSnapshotRestore(unittest.TestCase):
    def _filled_wm(self) -> WorkingMemory:
        wm = make_wm(capacity=4, max_depth=3)
        wm.push_subgoal("root", {"panel": "net"})
        wm.push_subgoal("child", pinned=True)
        wm.remember_step("click", "a", "ok", state_digest="d1", pinned=True)
        wm.remember_step("type", "b", "failure")
        wm.remember_step("click", "c", "ok")
        wm.remember_step("click", "d", "ok")
        wm.remember_step("click", "e", "ok")  # 触发一次淘汰
        return wm

    def test_wm_roundtrip_exact(self):
        wm = self._filled_wm()
        snap = wm.snapshot()
        wm2 = make_wm()
        wm2.restore(snap)
        self.assertEqual(wm2.snapshot(), snap)                  # A82 严格一致
        self.assertEqual(wm2.recent_steps(), wm.recent_steps())  # A83 窗口内容
        self.assertEqual(wm2.subgoal_stack(), wm.subgoal_stack())  # A84
        self.assertEqual(wm2.eviction_events(), wm.eviction_events())  # A85

    def test_wm_restore_replaces_state(self):
        wm = self._filled_wm()
        snap = wm.snapshot()
        wm.restore(make_wm().snapshot())  # 清空
        self.assertEqual(wm.recent_steps(), [])                 # A86
        wm.restore(snap)
        self.assertEqual(wm.snapshot(), snap)                   # A87 恢复回来

    def test_episodic_roundtrip_exact(self):
        em = make_em()
        em.add_trace("a", ["popup"], "dlg", "g", "failure", "l", created_at=1e6, fail_count=2)
        em.record_feedback("a", True)
        snap = em.snapshot()
        em2 = make_em()
        em2.restore(snap)
        self.assertEqual(em2.snapshot(), snap)                  # A88
        self.assertEqual(em2.retrieve(["popup"], "dlg", "g"),
                         em.retrieve(["popup"], "dlg", "g"))    # A89 检索一致

    def test_bad_restore_preserves_state(self):
        wm = self._filled_wm()
        before = wm.snapshot()
        base = copy.deepcopy(before)
        bad_variants = []
        b = copy.deepcopy(base); b["capacity"] = True; bad_variants.append(b)
        b = copy.deepcopy(base); b["capacity"] = 99; bad_variants.append(b)
        b = copy.deepcopy(base); b["seq"] = 1.5; bad_variants.append(b)
        b = copy.deepcopy(base); b["version"] = 999; bad_variants.append(b)
        b = copy.deepcopy(base); b["unknown_key"] = 1; bad_variants.append(b)
        b = copy.deepcopy(base); del b["steps"]; bad_variants.append(b)
        b = copy.deepcopy(base); b["steps"] = "not-a-list"; bad_variants.append(b)
        b = copy.deepcopy(base); b["steps"][0]["pinned"] = 1; bad_variants.append(b)
        b = copy.deepcopy(base); b["steps"][0]["created_at"] = float("nan"); bad_variants.append(b)
        b = copy.deepcopy(base); b["steps"][0]["seq"] = b["steps"][1]["seq"]; bad_variants.append(b)
        b = copy.deepcopy(base); b["steps"].reverse(); bad_variants.append(b)
        b = copy.deepcopy(base); b["subgoals"][0]["meta"]["password"] = "x"; bad_variants.append(b)
        b = copy.deepcopy(base); b["subgoals"][0]["title"] = 5; bad_variants.append(b)
        b = copy.deepcopy(base); b["steps"][0]["extra"] = 1; bad_variants.append(b)
        b = copy.deepcopy(base); b["eviction_events"][0]["reason"] = "bogus"; bad_variants.append(b)
        for i, bad in enumerate(bad_variants):
            with self.assertRaises(ValueError, msg=f"variant {i}"):
                wm.restore(bad)                                 # A90 坏数据全拒绝
        self.assertEqual(wm.snapshot(), before)                 # A91 原状态不变
        self.assertEqual(len(wm.recent_steps()), 4)             # A92

    def test_restore_non_dict_rejected(self):
        wm = self._filled_wm()
        before = wm.snapshot()
        for bad in (None, [], "x", 42):
            with self.assertRaises(ValueError):
                wm.restore(bad)                                 # A93
        self.assertEqual(wm.snapshot(), before)                 # A94

    def test_episodic_bad_restore_preserves_state(self):
        em = make_em()
        em.add_trace("a", ["popup"], "dlg", "g", "success", "l", created_at=1e6)
        before = em.snapshot()
        bad = copy.deepcopy(before)
        bad["traces"][0]["outcome"] = "weird"
        with self.assertRaises(ValueError):
            em.restore(bad)                                     # A95
        bad2 = copy.deepcopy(before)
        bad2["traces"][0]["success_count"] = -1
        with self.assertRaises(ValueError):
            em.restore(bad2)                                    # A96
        bad3 = copy.deepcopy(before)
        bad3["traces"].append(copy.deepcopy(bad3["traces"][0]))  # 重复 id
        with self.assertRaises(ValueError):
            em.restore(bad3)                                    # A97
        self.assertEqual(em.snapshot(), before)                 # A98

    def test_snapshot_json_serializable(self):
        wm = self._filled_wm()
        em = make_em()
        em.add_trace("a", ["popup"], "dlg", "g", "success", "l", created_at=1e6)
        json.dumps(wm.snapshot(), ensure_ascii=False)           # A99 不抛异常
        json.dumps(em.snapshot(), ensure_ascii=False)           # A100


class TestNonMonotonicTime(unittest.TestCase):
    def test_clock_backwards_recency_safe(self):
        t = [1000.0]
        em = EpisodicMemory(clock=lambda: t[0])
        em.add_trace("future", ["popup"], created_at=1000.0)
        t[0] = 500.0  # 时钟回拨：now < created_at
        hits = em.retrieve(["popup"])
        self.assertEqual(len(hits), 1)                          # A101 不崩溃
        self.assertLessEqual(hits[0].score, 1.0)                # A102 仍有界
        self.assertGreaterEqual(hits[0].score, 0.0)             # A103

    def test_negative_and_decreasing_created_at_restore(self):
        wm = make_wm(capacity=3, max_depth=3)
        wm.remember_step("click", "s1", "ok")
        wm.remember_step("click", "s2", "ok")
        snap = wm.snapshot()
        snap["steps"][0]["created_at"] = -5.0   # 负时间戳
        snap["steps"][1]["created_at"] = -10.0  # 递减（非单调）
        wm.restore(snap)                                        # A104 合法接受
        wm.remember_step("click", "s3", "ok")
        wm.remember_step("click", "s4", "ok")   # 淘汰按 seq 而非时间
        self.assertEqual([s["target_summary"] for s in wm.recent_steps()],
                         ["s2", "s3", "s4"])                    # A105 seq 序不受时钟影响

    def test_episodic_negative_timestamp_accepted(self):
        em = make_em(now=0.0)
        em.add_trace("old", ["popup"], created_at=-1e9)
        hits = em.retrieve(["popup"])
        self.assertEqual(len(hits), 1)                          # A106
        self.assertTrue(math.isfinite(hits[0].score))           # A107


class TestConcurrency(unittest.TestCase):
    def test_16_threads_mixed_ops_no_exception(self):
        wm = make_wm(capacity=7, max_depth=5)
        em = make_em()
        for i in range(5):
            em.add_trace(f"seed{i}", ["popup", "modal"], "dlg", "g",
                         "success" if i % 2 else "failure", f"lesson{i}", created_at=1e6)
        errors: list[BaseException] = []
        barrier = threading.Barrier(16)

        def worker(tid: int):
            try:
                barrier.wait(timeout=10)
                for i in range(120):
                    op = (tid + i) % 8
                    if op == 0:
                        wm.push_subgoal(f"g{tid}-{i}", {"n": i})
                    elif op == 1:
                        wm.pop_subgoal()
                    elif op == 2:
                        wm.remember_step("click", f"t{tid}-{i}", "ok",
                                         pinned=(i % 7 == 0))
                    elif op == 3:
                        wm.build_context_packet(episodic=em,
                                                current_query_tags=["popup"],
                                                current_ui="dlg")
                    elif op == 4:
                        em.retrieve(["popup"], "dlg", "g", top_k=3)
                    elif op == 5:
                        em.record_feedback(f"seed{i % 5}", i % 2 == 0)
                    elif op == 6:
                        wm.restore(wm.snapshot())
                    else:
                        em.restore(em.snapshot())
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        with ThreadPoolExecutor(max_workers=16) as pool:
            list(pool.map(worker, range(16)))
        self.assertEqual(errors, [])                            # A108 16 线程无异常
        self.assertLessEqual(len(wm.recent_steps()), 7)         # A109 容量不变式
        self.assertLessEqual(len(wm.subgoal_stack()), 5)        # A110 深度不变式
        self.assertEqual(len(em), 5)                            # A111 经验数稳定
        seqs = [s["seq"] for s in wm.recent_steps()]
        self.assertEqual(seqs, sorted(seqs))                    # A112 seq 单调

    def test_concurrent_feedback_counts_exact(self):
        em = make_em()
        em.add_trace("hot", ["popup"], created_at=1e6)
        with ThreadPoolExecutor(max_workers=16) as pool:
            list(pool.map(lambda _: em.record_feedback("hot", True), range(160)))
        self.assertEqual(em.get_trace("hot").success_count, 160)  # A113 无丢失更新


class TestContextPacket(unittest.TestCase):
    def _setup(self):
        wm = make_wm(capacity=5, max_depth=4)
        wm.push_subgoal("open settings", {"password": "hunter2", "panel": "net"})
        wm.push_subgoal("disable popup")
        for i in range(7):
            wm.remember_step("click", f"step-{i} " + "z" * 200, "ok")
        em = make_em()
        em.add_trace("pit", ["popup"], "弹窗", "close popup", "failure",
                     "先 Esc 别点确定", created_at=1e6)
        em.add_trace("win", ["popup"], "弹窗", "close popup", "success",
                     "点 X 关闭", created_at=1e6)
        return wm, em

    def test_packet_json_serializable_no_secrets(self):
        wm, em = self._setup()
        pkt = wm.build_context_packet(episodic=em, current_query_tags=["popup"],
                                      current_ui="弹窗", goal="close popup")
        text = json.dumps(pkt, ensure_ascii=False)              # A114 可序列化
        self.assertNotIn("hunter2", text)                       # A115 无密钥明文
        self.assertNotIn("password", text)                      # A116 无敏感键名

    def test_packet_structure_and_limits(self):
        wm, em = self._setup()
        pkt = wm.build_context_packet(max_steps=3, max_traces=2, episodic=em,
                                      current_query_tags=["popup"], current_ui="弹窗")
        self.assertEqual(pkt["subgoal_path"], ["open settings", "disable popup"])  # A117
        self.assertEqual(len(pkt["recent_steps"]), 3)           # A118 max_steps
        self.assertEqual(len(pkt["experiences"]), 2)            # A119 max_traces
        for s in pkt["recent_steps"]:
            self.assertLessEqual(len(s["summary"]), 120)        # A120 防 token 爆炸
        for e in pkt["experiences"]:
            self.assertIn("lesson", e)                          # A121
            self.assertIn("caution", e)                         # A122
            self.assertIn("score", e)                           # A123
            self.assertLessEqual(len(e["lesson"]), 120)         # A124

    def test_packet_without_episodic(self):
        wm, _ = self._setup()
        pkt = wm.build_context_packet()
        self.assertEqual(pkt["experiences"], [])                # A125
        self.assertEqual(len(pkt["recent_steps"]), 5)           # A126 默认 5 步

    def test_packet_zero_limits(self):
        wm, em = self._setup()
        pkt = wm.build_context_packet(max_steps=0, max_traces=0, episodic=em,
                                      current_query_tags=["popup"])
        self.assertEqual(pkt["recent_steps"], [])               # A127
        self.assertEqual(pkt["experiences"], [])                # A128


class TestTokenizer(unittest.TestCase):
    def test_ascii_and_cjk_bigram(self):
        toks = tokenize("Click 确定按钮 OK")
        self.assertIn("click", toks)                            # A129 小写 ASCII
        self.assertIn("确定", toks)                             # A130 中文 bigram
        self.assertIn("定按", toks)                             # A131 跨词 bigram
        self.assertEqual(tokenize("abc"), tokenize("ABC"))      # A132 大小写不敏感

    def test_trace_frozen(self):
        em = make_em()
        tr = em.add_trace("a", ["popup"], created_at=1e6)
        self.assertIsInstance(tr, EpisodicTrace)                # A133
        with self.assertRaises(Exception):
            tr.lesson = "x"                                     # A134 frozen


if __name__ == "__main__":
    unittest.main()
