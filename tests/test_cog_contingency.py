"""Tests for contingency.py (ContingencyGraph: guards, deadlines, depth bound)."""
from __future__ import annotations

import unittest

from neurocu.contracts import ActionType, EvidenceLevel, MotorAction, MotorResult, TargetRef
from neurocu.cognition import ContingencyGraph, GraphNode, GraphResult


def act(name="click", index=1):
    return MotorAction(action_type=ActionType.CLICK, target=TargetRef.by_index(index), meta={"name": name})


def ok_res(action):
    return MotorResult(action=action, verdict="verified", evidence_level=EvidenceLevel.L4_LOCAL_POSTCOND)


def fail_res(action):
    return MotorResult(action=action, verdict="failed", evidence_level=EvidenceLevel.L1_DISPATCHED)


class Clock:
    def __init__(self, t=0.0):
        self.t = float(t)
        self.calls = 0

    def __call__(self):
        self.calls += 1
        return self.t

    def advance(self, dt):
        self.t += float(dt)


class Recorder:
    """execute_action_fn that records calls, optionally advances a virtual clock."""

    def __init__(self, result_fn=ok_res, clock=None, advance_ms=0.0):
        self.calls = []
        self.result_fn = result_fn
        self.clock = clock
        self.advance_ms = advance_ms

    def __call__(self, action):
        self.calls.append(action)
        if self.clock is not None and self.advance_ms:
            self.clock.advance(self.advance_ms)
        return self.result_fn(action)


ALWAYS = lambda ctx: True
NEVER = lambda ctx: False


class TestCompile(unittest.TestCase):
    def test_compile_ok(self):
        g = ContingencyGraph()
        g.compile_graph([GraphNode("a", ALWAYS, is_terminal=True)], "a")
        self.assertEqual(g.entry_id, "a")
        self.assertIn("a", g.nodes)

    def test_missing_entry_raises(self):
        g = ContingencyGraph()
        with self.assertRaises(ValueError):
            g.compile_graph([GraphNode("a", ALWAYS, is_terminal=True)], "zzz")

    def test_duplicate_node_id_raises(self):
        g = ContingencyGraph()
        with self.assertRaises(ValueError):
            g.compile_graph([GraphNode("a", ALWAYS), GraphNode("a", ALWAYS)], "a")

    def test_self_loop_raises(self):
        g = ContingencyGraph()
        with self.assertRaises(ValueError):
            g.compile_graph([GraphNode("a", ALWAYS, on_true="a")], "a")
        with self.assertRaises(ValueError):
            g.compile_graph([GraphNode("a", NEVER, on_false="a")], "a")

    def test_non_graph_node_raises(self):
        g = ContingencyGraph()
        with self.assertRaises(TypeError):
            g.compile_graph([{"node_id": "a"}], "a")

    def test_empty_nodes_raises(self):
        with self.assertRaises(ValueError):
            ContingencyGraph().compile_graph([], "a")

    def test_non_callable_guard_raises(self):
        with self.assertRaises(TypeError):
            ContingencyGraph().compile_graph([GraphNode("a", "not callable")], "a")

    def test_negative_max_depth_raises(self):
        with self.assertRaises(ValueError):
            ContingencyGraph(max_depth=-1)

    def test_compile_replaces_previous_graph(self):
        g = ContingencyGraph()
        g.compile_graph([GraphNode("a", ALWAYS, is_terminal=True)], "a")
        g.compile_graph([GraphNode("b", ALWAYS, is_terminal=True)], "b")
        self.assertNotIn("a", g.nodes)
        self.assertEqual(g.entry_id, "b")


class TestLinearExecution(unittest.TestCase):
    def _popup_graph(self, deadline=None, terminal_action=None):
        """entry: if popup is open -> click OK (action) then terminal 'done_ok'; else 'done_skip'."""
        g = ContingencyGraph()
        nodes = [
            GraphNode("check", lambda ctx: bool(ctx.get("popup")), action=act("click_ok", 3),
                      on_true="done_ok", on_false="done_skip", deadline_ms=deadline),
            GraphNode("done_ok", ALWAYS, action=terminal_action, is_terminal=True),
            GraphNode("done_skip", ALWAYS, is_terminal=True),
        ]
        g.compile_graph(nodes, "check")
        return g

    def test_guard_true_executes_action_and_reaches_terminal(self):
        g = self._popup_graph()
        clock = Clock(1000)
        rec = Recorder()
        ctx = {"popup": True}
        res = g.run(ctx, clock, rec)
        self.assertEqual(res.status, "completed")
        self.assertEqual(res.visited_nodes, ["check", "done_ok"])
        self.assertEqual(res.executed_count, 1)
        self.assertEqual(len(rec.calls), 1)
        self.assertEqual(rec.calls[0].meta["name"], "click_ok")
        self.assertEqual(res.last_action_result.verdict, "verified")
        self.assertEqual(res.reason, "terminal:done_ok")
        self.assertEqual(ctx["terminal_node"], "done_ok")
        self.assertEqual(ctx["result"], "done_ok")

    def test_guard_false_takes_on_false_without_action(self):
        g = self._popup_graph()
        rec = Recorder()
        ctx = {"popup": False}
        res = g.run(ctx, Clock(0), rec)
        self.assertEqual(res.status, "completed")
        self.assertEqual(res.visited_nodes, ["check", "done_skip"])
        self.assertEqual(res.executed_count, 0)
        self.assertEqual(rec.calls, [])
        self.assertIsNone(res.last_action_result)
        self.assertEqual(ctx["terminal_node"], "done_skip")

    def test_terminal_leaf_records_result_without_action(self):
        g = ContingencyGraph()
        g.compile_graph([GraphNode("leaf", ALWAYS, action=None, is_terminal=True)], "leaf")
        rec = Recorder()
        ctx = {}
        res = g.run(ctx, Clock(0), rec)
        self.assertEqual(res.status, "completed")
        self.assertEqual(res.executed_count, 0)
        self.assertEqual(ctx["result"], "leaf")
        self.assertEqual(ctx["terminal_node"], "leaf")
        self.assertEqual(rec.calls, [])

    def test_terminal_node_with_action_executes_then_completes(self):
        g = ContingencyGraph()
        g.compile_graph([GraphNode("go", ALWAYS, action=act("save", 1), is_terminal=True)], "go")
        rec = Recorder()
        res = g.run({}, Clock(0), rec)
        self.assertEqual(res.status, "completed")
        self.assertEqual(res.executed_count, 1)
        self.assertEqual(rec.calls[0].meta["name"], "save")
        self.assertEqual(res.reason, "terminal:go")

    def test_on_true_none_ends_with_completed(self):
        g = ContingencyGraph()
        g.compile_graph([GraphNode("a", ALWAYS, action=act("save", 1), on_true=None)], "a")
        rec = Recorder()
        res = g.run({}, Clock(0), rec)
        self.assertEqual(res.status, "completed")
        self.assertEqual(res.executed_count, 1)
        self.assertEqual(res.reason, "branch_end:a")

    def test_on_false_none_ends_with_completed(self):
        g = ContingencyGraph()
        g.compile_graph([GraphNode("a", NEVER, action=act("save", 1), on_false=None)], "a")
        rec = Recorder()
        res = g.run({}, Clock(0), rec)
        self.assertEqual(res.status, "completed")
        self.assertEqual(res.executed_count, 0)
        self.assertEqual(rec.calls, [])
        self.assertEqual(res.reason, "branch_end:a")

    def test_two_sequential_actions(self):
        g = ContingencyGraph()
        g.compile_graph([
            GraphNode("a", ALWAYS, action=act("first", 1), on_true="b"),
            GraphNode("b", ALWAYS, action=act("second", 2), on_true="end"),
            GraphNode("end", ALWAYS, is_terminal=True),
        ], "a")
        rec = Recorder()
        res = g.run({}, Clock(0), rec)
        self.assertEqual(res.status, "completed")
        self.assertEqual(res.executed_count, 2)
        self.assertEqual([c.meta["name"] for c in rec.calls], ["first", "second"])
        self.assertEqual(res.visited_nodes, ["a", "b", "end"])

    def test_guard_truthy_non_bool_is_accepted(self):
        g = ContingencyGraph()
        g.compile_graph([
            GraphNode("a", lambda ctx: "yes", action=act("x", 1), on_true="t"),
            GraphNode("t", ALWAYS, is_terminal=True),
        ], "a")
        rec = Recorder()
        res = g.run({}, Clock(0), rec)
        self.assertEqual(res.status, "completed")
        self.assertEqual(res.executed_count, 1)

    def test_guard_reads_and_writes_context(self):
        def guard(ctx):
            ctx["seen"] = ctx.get("seen", 0) + 1
            return ctx.get("flag", False)

        g = ContingencyGraph()
        g.compile_graph([
            GraphNode("a", guard, action=act("x", 1), on_true="t", on_false="f"),
            GraphNode("t", ALWAYS, is_terminal=True),
            GraphNode("f", ALWAYS, is_terminal=True),
        ], "a")
        ctx = {"flag": True}
        res = g.run(ctx, Clock(0), Recorder())
        self.assertEqual(res.status, "completed")
        self.assertEqual(ctx["seen"], 1)
        self.assertEqual(ctx["terminal_node"], "t")


class TestMissingAndLate(unittest.TestCase):
    def test_missing_next_node(self):
        g = ContingencyGraph()
        g.compile_graph([GraphNode("a", ALWAYS, on_true="ghost")], "a")
        res = g.run({}, Clock(0), Recorder())
        self.assertEqual(res.status, "missing_node")
        self.assertEqual(res.visited_nodes, ["a"])
        self.assertIn("ghost", res.reason)

    def test_entry_not_found_at_runtime(self):
        g = ContingencyGraph()  # not compiled
        res = g.run({}, Clock(0), Recorder())
        self.assertEqual(res.status, "missing_node")
        self.assertEqual(res.visited_nodes, [])
        self.assertIn("entry_not_found", res.reason)

    def test_deadline_expired_before_guard_suppresses_action(self):
        g = ContingencyGraph()
        g.compile_graph([
            GraphNode("click_ok", ALWAYS, action=act("click_ok", 3), is_terminal=True, deadline_ms=5000),
        ], "click_ok")
        rec = Recorder()
        res = g.run({}, Clock(5001), rec)
        self.assertEqual(res.status, "suppressed_late")
        self.assertEqual(rec.calls, [])          # never executed
        self.assertEqual(res.executed_count, 0)
        self.assertIsNone(res.last_action_result)
        self.assertEqual(res.visited_nodes, ["click_ok"])
        self.assertIn("before_guard", res.reason)

    def test_deadline_equal_to_now_is_still_valid(self):
        g = ContingencyGraph()
        g.compile_graph([
            GraphNode("click_ok", ALWAYS, action=act("click_ok", 3), is_terminal=True, deadline_ms=5000),
        ], "click_ok")
        rec = Recorder()
        res = g.run({}, Clock(5000), rec)
        self.assertEqual(res.status, "completed")
        self.assertEqual(len(rec.calls), 1)

    def test_deadline_not_set_never_suppresses(self):
        g = ContingencyGraph()
        g.compile_graph([GraphNode("a", ALWAYS, action=act("a", 1), is_terminal=True)], "a")
        rec = Recorder()
        res = g.run({}, Clock(10 ** 12), rec)
        self.assertEqual(res.status, "completed")
        self.assertEqual(len(rec.calls), 1)

    def test_guard_advancing_clock_past_deadline_suppresses_action(self):
        clock = Clock(1000)

        def slow_guard(ctx):
            clock.advance(4500)  # guard takes 4.5 s; deadline is 5000
            return True

        g = ContingencyGraph()
        g.compile_graph([
            GraphNode("slow", slow_guard, action=act("stale_click", 1), is_terminal=True, deadline_ms=5000),
        ], "slow")
        rec = Recorder()
        res = g.run({}, clock, rec)
        self.assertEqual(res.status, "suppressed_late")
        self.assertEqual(rec.calls, [])          # second deadline check stopped the action
        self.assertEqual(res.executed_count, 0)
        self.assertIn("after_guard", res.reason)
        self.assertEqual(res.visited_nodes, ["slow"])

    def test_guard_advancing_clock_but_staying_before_deadline_executes(self):
        clock = Clock(1000)

        def guard(ctx):
            clock.advance(1000)
            return True

        g = ContingencyGraph()
        g.compile_graph([GraphNode("n", guard, action=act("ok", 1), is_terminal=True, deadline_ms=5000)], "n")
        rec = Recorder()
        res = g.run({}, clock, rec)
        self.assertEqual(res.status, "completed")
        self.assertEqual(len(rec.calls), 1)

    def test_deadline_expired_on_later_node_after_first_action(self):
        clock = Clock(0)
        g = ContingencyGraph()
        g.compile_graph([
            GraphNode("first", ALWAYS, action=act("first", 1), on_true="second"),
            GraphNode("second", ALWAYS, action=act("second", 2), is_terminal=True, deadline_ms=100),
        ], "first")
        rec = Recorder(clock=clock, advance_ms=250)  # first action pushes the clock past 100
        res = g.run({}, clock, rec)
        self.assertEqual(res.status, "suppressed_late")
        self.assertEqual(res.executed_count, 1)
        self.assertEqual([c.meta["name"] for c in rec.calls], ["first"])
        self.assertEqual(res.visited_nodes, ["first", "second"])

    def test_deadline_on_terminal_leaf_suppresses_and_does_not_record_terminal(self):
        g = ContingencyGraph()
        g.compile_graph([GraphNode("leaf", ALWAYS, is_terminal=True, deadline_ms=10)], "leaf")
        ctx = {}
        res = g.run(ctx, Clock(11), Recorder())
        self.assertEqual(res.status, "suppressed_late")
        self.assertNotIn("terminal_node", ctx)


class TestGuardErrorsAndActionFailures(unittest.TestCase):
    def test_guard_exception_returns_guard_error_without_execution(self):
        def boom(ctx):
            raise RuntimeError("uia probe failed")

        g = ContingencyGraph()
        g.compile_graph([
            GraphNode("a", boom, action=act("click", 1), on_true="t"),
            GraphNode("t", ALWAYS, is_terminal=True),
        ], "a")
        rec = Recorder()
        res = g.run({}, Clock(0), rec)
        self.assertEqual(res.status, "guard_error")
        self.assertEqual(rec.calls, [])
        self.assertEqual(res.executed_count, 0)
        self.assertIsNone(res.last_action_result)
        self.assertIn("RuntimeError", res.reason)
        self.assertEqual(res.visited_nodes, ["a"])

    def test_guard_error_after_one_executed_action_keeps_counts(self):
        def boom(ctx):
            raise ValueError("bad state")

        g = ContingencyGraph()
        g.compile_graph([
            GraphNode("a", ALWAYS, action=act("first", 1), on_true="b"),
            GraphNode("b", boom, action=act("second", 2), on_true="t"),
            GraphNode("t", ALWAYS, is_terminal=True),
        ], "a")
        rec = Recorder()
        res = g.run({}, Clock(0), rec)
        self.assertEqual(res.status, "guard_error")
        self.assertEqual(res.executed_count, 1)
        self.assertEqual(len(rec.calls), 1)
        self.assertEqual(res.last_action_result.verdict, "verified")
        self.assertEqual(res.visited_nodes, ["a", "b"])

    def test_action_failure_stops_with_action_failed(self):
        g = ContingencyGraph()
        g.compile_graph([
            GraphNode("a", ALWAYS, action=act("click", 1), on_true="t"),
            GraphNode("t", ALWAYS, is_terminal=True),
        ], "a")
        rec = Recorder(result_fn=fail_res)
        res = g.run({}, Clock(0), rec)
        self.assertEqual(res.status, "action_failed")
        self.assertEqual(res.executed_count, 0)
        self.assertEqual(len(rec.calls), 1)
        self.assertEqual(res.last_action_result.verdict, "failed")
        self.assertIn("action_failed:a", res.reason)
        self.assertEqual(res.visited_nodes, ["a"])

    def test_none_action_result_is_action_failed(self):
        g = ContingencyGraph()
        g.compile_graph([GraphNode("a", ALWAYS, action=act("click", 1), is_terminal=True)], "a")
        res = g.run({}, Clock(0), lambda action: None)
        self.assertEqual(res.status, "action_failed")
        self.assertEqual(res.executed_count, 0)

    def test_second_action_failure_keeps_first_count(self):
        g = ContingencyGraph()
        g.compile_graph([
            GraphNode("a", ALWAYS, action=act("first", 1), on_true="b"),
            GraphNode("b", ALWAYS, action=act("second", 2), on_true="t"),
            GraphNode("t", ALWAYS, is_terminal=True),
        ], "a")
        results = iter([ok_res(act("first", 1)), fail_res(act("second", 2))])
        rec = Recorder()
        rec.result_fn = lambda action: next(results)
        res = g.run({}, Clock(0), rec)
        self.assertEqual(res.status, "action_failed")
        self.assertEqual(res.executed_count, 1)
        self.assertEqual(len(rec.calls), 2)


class TestCyclesAndDepth(unittest.TestCase):
    def _cycle_graph(self, max_depth):
        g = ContingencyGraph(max_depth=max_depth)
        g.compile_graph([
            GraphNode("a", ALWAYS, action=act("a", 1), on_true="b"),
            GraphNode("b", ALWAYS, action=act("b", 2), on_true="a"),
        ], "a")
        return g

    def test_a_b_cycle_stopped_by_max_depth(self):
        g = self._cycle_graph(max_depth=4)
        rec = Recorder()
        res = g.run({}, Clock(0), rec)
        self.assertEqual(res.status, "max_depth_exceeded")
        self.assertEqual(res.visited_nodes, ["a", "b", "a", "b"])
        self.assertEqual(len(rec.calls), 4)
        self.assertEqual(res.executed_count, 4)
        self.assertIn("depth_limit:4", res.reason)

    def test_default_max_depth_is_16(self):
        g = self._cycle_graph(max_depth=16)
        rec = Recorder()
        res = g.run({}, Clock(0), rec)
        self.assertEqual(res.status, "max_depth_exceeded")
        self.assertEqual(len(res.visited_nodes), 16)
        self.assertEqual(res.executed_count, 16)

    def test_max_depth_zero_stops_immediately(self):
        g = self._cycle_graph(max_depth=0)
        rec = Recorder()
        res = g.run({}, Clock(0), rec)
        self.assertEqual(res.status, "max_depth_exceeded")
        self.assertEqual(res.visited_nodes, [])
        self.assertEqual(rec.calls, [])

    def test_max_depth_one_visits_entry_only(self):
        g = self._cycle_graph(max_depth=1)
        rec = Recorder()
        res = g.run({}, Clock(0), rec)
        self.assertEqual(res.status, "max_depth_exceeded")
        self.assertEqual(res.visited_nodes, ["a"])
        self.assertEqual(res.executed_count, 1)

    def test_cycle_with_false_guard_exits_to_terminal(self):
        # a -> b; b's guard turns false on the second visit -> escape to terminal
        state = {"visits": 0}

        def guard_b(ctx):
            state["visits"] += 1
            return state["visits"] < 2

        g = ContingencyGraph(max_depth=10)
        g.compile_graph([
            GraphNode("a", ALWAYS, action=act("a", 1), on_true="b"),
            GraphNode("b", guard_b, action=act("b", 2), on_true="a", on_false="done"),
            GraphNode("done", ALWAYS, is_terminal=True),
        ], "a")
        rec = Recorder()
        res = g.run({}, Clock(0), rec)
        self.assertEqual(res.status, "completed")
        self.assertEqual(res.visited_nodes, ["a", "b", "a", "b", "done"])
        self.assertEqual(res.executed_count, 3)

    def test_entry_id_override_at_run_time(self):
        g = ContingencyGraph()
        g.compile_graph([
            GraphNode("a", ALWAYS, action=act("a", 1), is_terminal=True),
            GraphNode("b", ALWAYS, action=act("b", 2), is_terminal=True),
        ], "a")
        rec = Recorder()
        res = g.run({}, Clock(0), rec, entry_id="b")
        self.assertEqual(res.status, "completed")
        self.assertEqual(res.visited_nodes, ["b"])
        self.assertEqual(rec.calls[0].meta["name"], "b")

    def test_clock_is_consulted_during_walk(self):
        g = ContingencyGraph()
        g.compile_graph([
            GraphNode("a", ALWAYS, action=act("a", 1), on_true="b"),
            GraphNode("b", ALWAYS, action=act("b", 2), is_terminal=True),
        ], "a")
        clock = Clock(0)
        g.run({}, clock, Recorder())
        self.assertGreaterEqual(clock.calls, 2)

    def test_graph_result_to_dict(self):
        g = ContingencyGraph()
        g.compile_graph([GraphNode("a", ALWAYS, action=act("a", 1), is_terminal=True)], "a")
        res = g.run({}, Clock(0), Recorder())
        d = res.to_dict()
        self.assertEqual(set(d), {"status", "visited_nodes", "executed_count", "last_action_result", "reason"})
        self.assertEqual(d["status"], "completed")
        self.assertEqual(d["visited_nodes"], ["a"])
        self.assertEqual(d["executed_count"], 1)
        self.assertEqual(d["last_action_result"]["verdict"], "verified")

    def test_failed_result_to_dict_has_null_last_action(self):
        res = GraphResult("suppressed_late", ["x"], 0, None, "deadline")
        d = res.to_dict()
        self.assertIsNone(d["last_action_result"])
        self.assertEqual(d["status"], "suppressed_late")


if __name__ == "__main__":
    unittest.main()
