"""stagnation_guard 离线毫秒级单元测试（stdlib unittest，可直接由 pytest 运行）。"""

from __future__ import annotations

import json
import re
import sys
import threading
import unittest
from dataclasses import asdict
from pathlib import Path


from neurocu.stagnation_guard import (  # noqa: E402
    StagnationConfig,
    StagnationGuard,
    StagnationVerdict,
    StepObservation,
)
from neurocu.stagnation_guard.fingerprints import action_fingerprint  # noqa: E402

_LEVELS = {"ok", "warn", "switch_strategy", "halt_for_review"}
_REASONS = {
    "ok",
    "repeated_identical_state",
    "state_digest_unchanged",
    "state_oscillation",
    "repeated_strategy_failure",
}


def obs(
    action: str = "click",
    target: str = "(104, 208)",
    state: str | None = "S1",
    ts: float = 0.0,
    text: str = "",
    ok: bool = True,
) -> StepObservation:
    return StepObservation(
        action_type=action,
        target_key=target,
        text=text,
        state_digest=state,
        timestamp=ts,
        ok=ok,
    )


class FingerprintTests(unittest.TestCase):
    def test_fingerprint_format_and_determinism(self) -> None:
        a = action_fingerprint(obs(text="abc"))
        b = action_fingerprint(obs(text="abc"))
        self.assertEqual(a, b)
        self.assertEqual(len(a), 32)
        self.assertIsNotNone(re.fullmatch(r"[0-9a-f]{32}", a))

    def test_click_jitter_3px_same_fingerprint(self) -> None:
        base = action_fingerprint(obs(target="(104, 208)"))
        for dx in (-3, -1, 0, 2, 3):
            for dy in (-3, -2, 0, 1, 3):
                self.assertEqual(action_fingerprint(obs(target=f"({104 + dx}, {208 + dy})")), base)

    def test_click_shift_30px_different_fingerprint(self) -> None:
        base = action_fingerprint(obs(target="(104, 208)"))
        moved = action_fingerprint(obs(target="(134, 238)"))
        self.assertNotEqual(base, moved)

    def test_custom_bucket_size_px(self) -> None:
        base = action_fingerprint(obs(target="(100, 200)"), bucket_size_px=20)
        near = action_fingerprint(obs(target="(104, 204)"), bucket_size_px=20)
        far = action_fingerprint(obs(target="(130, 230)"), bucket_size_px=20)
        self.assertEqual(base, near)
        self.assertNotEqual(base, far)
        g = StagnationGuard(StagnationConfig(bucket_size_px=20))
        v = g.observe(obs(target="(104, 204)"))
        self.assertEqual(v.evidence["action_fingerprint"], base)

    def test_type_text_target_normalization(self) -> None:
        a = action_fingerprint(obs(action="type_text", target="  Edit   Name  ", text="x"))
        b = action_fingerprint(obs(action="type_text", target="edit name", text="x"))
        self.assertEqual(a, b)

    def test_type_text_content_changes_fingerprint(self) -> None:
        a = action_fingerprint(obs(action="type_text", target="edit", text="hello"))
        b = action_fingerprint(obs(action="type_text", target="edit", text="world"))
        self.assertNotEqual(a, b)

    def test_action_type_case_and_space_normalized(self) -> None:
        self.assertEqual(action_fingerprint(obs(action=" Click ")), action_fingerprint(obs(action="click")))

    def test_automation_id_not_misparsed_as_coord(self) -> None:
        a = action_fingerprint(obs(target="btn_ok"))
        b = action_fingerprint(obs(target="btn_cancel"))
        self.assertNotEqual(a, b)
        self.assertEqual(a, action_fingerprint(obs(target=" btn_ok ")))

    def test_internal_entry_only_stores_hash_and_length(self) -> None:
        g = StagnationGuard()
        secret = "my-super-secret-password-123"
        g.observe(obs(action="type_text", target="pwd", text=secret))
        entry = g.checkpoint()["window"][-1]
        self.assertEqual(entry["text_len"], len(secret))
        self.assertEqual(len(entry["text_digest"]), 64)
        self.assertNotIn(secret, json.dumps(entry))


class DetectionTests(unittest.TestCase):
    def test_repeated_identical_action_and_state_triggers(self) -> None:
        guard = StagnationGuard()
        v1 = guard.observe(obs(ts=1))
        v2 = guard.observe(obs(ts=2))
        v3 = guard.observe(obs(ts=3))
        self.assertFalse(v1.stagnant)
        self.assertEqual(v1.level, "ok")
        self.assertEqual(v2.level, "ok")
        self.assertEqual(v3.level, "warn")
        self.assertTrue(v3.stagnant)
        self.assertEqual(v3.reason_code, "repeated_identical_state")
        self.assertGreaterEqual(v3.evidence["repeat_count"], 3)

    def test_ok_true_but_state_digest_unchanged_is_caught(self) -> None:
        guard = StagnationGuard()
        verdicts = [guard.observe(obs(state="UNCHANGED", ts=i, ok=True)) for i in range(6)]
        self.assertTrue(all(v.evidence["action_ok"] is True for v in verdicts))
        stagnant_verdicts = [v for v in verdicts if v.stagnant]
        self.assertTrue(stagnant_verdicts)
        self.assertTrue(all(v.level != "ok" for v in stagnant_verdicts))
        self.assertIn(stagnant_verdicts[-1].reason_code, _REASONS - {"ok"})

    def test_no_progress_different_actions_triggers_unchanged_reason(self) -> None:
        guard = StagnationGuard()
        verdicts = [
            guard.observe(obs(target=f"btn_{i}", state="STATIC", ts=i))
            for i in range(6)
        ]
        unchanged_hits = [v for v in verdicts if v.reason_code == "state_digest_unchanged"]
        self.assertTrue(unchanged_hits)
        self.assertTrue(unchanged_hits[-1].stagnant)
        self.assertTrue(all(v.evidence["state_digest_missing"] is False for v in verdicts))

    def test_normal_progress_50_steps_zero_false_positive(self) -> None:
        guard = StagnationGuard()
        for i in range(50):
            action = "type_text" if i % 2 else "click"
            target = f"field_{i}" if i % 3 else "(104, 208)"
            v = guard.observe(obs(action=action, target=target, state=f"H_{i}", ts=float(i), text="same text"))
            self.assertEqual(v.level, "ok")
            self.assertFalse(v.stagnant)
            self.assertEqual(v.reason_code, "ok")
            self.assertIs(v.evidence["state_digest_missing"], False)

    def test_normal_progress_same_target_typing_changing_digest(self) -> None:
        guard = StagnationGuard()
        for i in range(40):
            v = guard.observe(obs(action="type_text", target="editor", text=f"line {i % 5}", state=f"S{i}"))
            self.assertEqual(v.level, "ok")
            self.assertFalse(v.stagnant)

    def test_oscillation_period_2_detected(self) -> None:
        guard = StagnationGuard()
        states = ["A", "B", "A", "B", "A", "B"]
        verdicts = [
            guard.observe(obs(action="click", target=f"btn_{s}", state=s, ts=i))
            for i, s in enumerate(states)
        ]
        self.assertEqual(verdicts[2].evidence["oscillation_period"], 0)
        v4 = verdicts[3]
        self.assertTrue(v4.stagnant)
        self.assertEqual(v4.reason_code, "state_oscillation")
        self.assertEqual(v4.evidence["oscillation_period"], 2)
        self.assertEqual(verdicts[5].evidence["oscillation_period"], 2)

    def test_oscillation_period_3_detected(self) -> None:
        guard = StagnationGuard()
        states = ["A", "B", "C", "A", "B", "C"]
        verdicts = [
            guard.observe(obs(action="click", target=f"btn_{s}", state=s, ts=i))
            for i, s in enumerate(states)
        ]
        self.assertTrue(all(v.evidence["oscillation_period"] == 0 for v in verdicts[:5]))
        v6 = verdicts[5]
        self.assertTrue(v6.stagnant)
        self.assertEqual(v6.reason_code, "state_oscillation")
        self.assertEqual(v6.evidence["oscillation_period"], 3)

    def test_oscillation_period_4_not_reported(self) -> None:
        guard = StagnationGuard()
        states = ["A", "B", "C", "D"] * 4
        for i, s in enumerate(states):
            v = guard.observe(obs(action="click", target=f"btn_{s}", state=s, ts=i))
            self.assertEqual(v.evidence["oscillation_period"], 0)
            self.assertNotEqual(v.reason_code, "state_oscillation")
            self.assertEqual(v.level, "ok")

    def test_single_round_trip_not_oscillation(self) -> None:
        guard = StagnationGuard()
        for i, s in enumerate(["A", "B", "A"]):
            v = guard.observe(obs(state=s, ts=i))
            self.assertEqual(v.level, "ok")
            self.assertFalse(v.stagnant)
            self.assertEqual(v.evidence["oscillation_period"], 0)

    def test_static_repeated_state_not_oscillation(self) -> None:
        guard = StagnationGuard()
        verdicts = [guard.observe(obs(state="A", ts=i)) for i in range(6)]
        self.assertTrue(all(v.evidence["oscillation_period"] == 0 for v in verdicts))
        self.assertEqual(verdicts[2].reason_code, "repeated_identical_state")
        self.assertEqual(verdicts[2].level, "warn")

    def test_missing_digest_never_triggers_no_progress_on_distinct_actions(self) -> None:
        guard = StagnationGuard()
        for i in range(30):
            v = guard.observe(obs(action="click", target=f"btn_{i}", state=None, ts=i))
            self.assertIs(v.evidence["state_digest_missing"], True)
            self.assertNotEqual(v.reason_code, "state_digest_unchanged")
            self.assertEqual(v.evidence["unchanged_streak"], 0)
            self.assertEqual(v.level, "ok")
            self.assertFalse(v.stagnant)

    def test_missing_digest_repetition_lower_confidence(self) -> None:
        g_known = StagnationGuard()
        g_miss = StagnationGuard()
        vk = vm = None
        for i in range(3):
            vk = g_known.observe(obs(state="S", ts=i))
            vm = g_miss.observe(obs(state=None, ts=i))
        assert vk is not None and vm is not None
        self.assertEqual(vk.level, "warn")
        self.assertEqual(vm.level, "warn")
        self.assertEqual(vm.reason_code, "repeated_identical_state")
        self.assertIs(vm.evidence["state_digest_missing"], True)
        self.assertLess(vm.confidence, vk.confidence)
        self.assertLess(vm.confidence, 0.7)

    def test_missing_digest_breaks_unchanged_streak(self) -> None:
        guard = StagnationGuard()
        guard.observe(obs(state="X", ts=1))
        guard.observe(obs(state="X", ts=2))
        v = guard.observe(obs(target="(120, 208)", state=None, ts=3))
        self.assertEqual(v.evidence["unchanged_streak"], 0)
        self.assertIs(v.evidence["state_digest_missing"], True)

    def test_verdict_schema_and_evidence_keys(self) -> None:
        guard = StagnationGuard()
        for i in range(10):
            v = guard.observe(obs(state="S" if i < 5 else f"N{i}", ts=i))
            self.assertIsInstance(v, StagnationVerdict)
            self.assertIn(v.level, _LEVELS)
            self.assertIn(v.reason_code, _REASONS)
            self.assertIsInstance(v.stagnant, bool)
            self.assertGreaterEqual(v.confidence, 0.0)
            self.assertLessEqual(v.confidence, 1.0)
            self.assertIsInstance(v.suggested_strategy, str)
            self.assertTrue(v.suggested_strategy)
            for key in ("window_size", "repeat_count", "oscillation_period", "state_digest_missing"):
                self.assertIn(key, v.evidence)
            self.assertIsInstance(v.evidence["state_digest_missing"], bool)
            json.dumps(asdict(v), ensure_ascii=False)

    def test_sliding_window_size_bounded_and_old_repeats_expire(self) -> None:
        guard = StagnationGuard(StagnationConfig(repeat_window=4))
        for i in range(3):
            guard.observe(obs(state="S", ts=i))
        for i in range(4, 20):
            v = guard.observe(obs(target=f"t{i}", state=f"new_{i}", ts=i))
            self.assertLessEqual(v.evidence["window_size"], max(4, 2 * guard.config.oscillation_max_period))
            self.assertFalse(v.stagnant)
            if i >= 7:
                self.assertEqual(v.level, "ok")
            self.assertEqual(v.evidence["repeat_count"], 1)


class EscalationRecoveryTests(unittest.TestCase):
    def test_ladder_warn_switch_halt_unit_strikes(self) -> None:
        guard = StagnationGuard(StagnationConfig(escalation_strikes=1))
        levels = [guard.observe(obs(ts=i)).level for i in range(6)]
        self.assertEqual(levels, ["ok", "ok", "warn", "switch_strategy", "halt_for_review", "halt_for_review"])

    def test_ladder_reason_codes(self) -> None:
        guard = StagnationGuard(StagnationConfig(escalation_strikes=1))
        vs = [guard.observe(obs(ts=i)) for i in range(6)]
        self.assertEqual(vs[2].reason_code, "repeated_identical_state")
        self.assertEqual(vs[3].reason_code, "repeated_strategy_failure")
        self.assertEqual(vs[4].reason_code, "repeated_strategy_failure")
        self.assertNotEqual(vs[2].suggested_strategy, vs[3].suggested_strategy)
        self.assertNotEqual(vs[3].suggested_strategy, vs[4].suggested_strategy)

    def test_default_escalation_strikes_two_rungs(self) -> None:
        guard = StagnationGuard()
        levels = [guard.observe(obs(ts=i)).level for i in range(7)]
        # 前 2 步 ok，第 3 步起 strike=1,2 warn；3,4 switch；>=5 halt
        self.assertEqual(levels, ["ok", "ok", "warn", "warn", "switch_strategy", "switch_strategy", "halt_for_review"])

    def test_recovery_after_n_progress_steps_resets_counters(self) -> None:
        guard = StagnationGuard(StagnationConfig(escalation_strikes=1, recovery_progress_steps=3))
        for i in range(6):
            guard.observe(obs(state="S", ts=i))
        self.assertEqual(guard.checkpoint()["last_level"], "halt_for_review")
        r1 = guard.observe(obs(target="a", state="P1", ts=10))
        r2 = guard.observe(obs(target="b", state="P2", ts=11))
        self.assertFalse(r1.stagnant)
        self.assertTrue(r1.evidence["recovering"])
        self.assertTrue(r2.evidence["recovering"])
        r3 = guard.observe(obs(target="c", state="P3", ts=12))
        self.assertEqual(r3.level, "ok")
        self.assertFalse(r3.stagnant)
        self.assertEqual(r3.reason_code, "ok")
        snap = guard.checkpoint()
        self.assertEqual(snap["strikes"], 0)
        self.assertEqual(snap["unchanged_streak"], 0)
        self.assertEqual(snap["progress_streak"], 0)

    def test_recovery_interrupted_by_stagnation(self) -> None:
        guard = StagnationGuard(StagnationConfig(escalation_strikes=1))
        for i in range(5):
            guard.observe(obs(state="S", ts=i))
        p1 = guard.observe(obs(state="P1", ts=10))
        self.assertEqual(p1.evidence["progress_streak"], 1)
        s_again = guard.observe(obs(state="S", ts=11))
        # 回到旧摘要 S 不算停滞？窗口中 S 重复已达阈值，应重新计 strike
        self.assertGreaterEqual(s_again.evidence["strikes"], 1)
        self.assertEqual(s_again.evidence["progress_streak"], 0)
        self.assertTrue(s_again.stagnant)

    def test_recovery_interrupted_by_non_progress(self) -> None:
        guard = StagnationGuard(StagnationConfig(escalation_strikes=1))
        for i in range(5):
            guard.observe(obs(state="S", ts=i))
        guard.observe(obs(target="a", state="P1", ts=10))
        mid = guard.observe(obs(target="a", state="P1", ts=11))
        self.assertEqual(mid.evidence["progress_streak"], 0)
        self.assertNotEqual(mid.level, "ok")
        self.assertEqual(guard.checkpoint()["strikes"], 3)

    def test_reset_clears_state(self) -> None:
        guard = StagnationGuard()
        for i in range(6):
            guard.observe(obs(state="S", ts=i))
        guard.reset()
        snap = guard.checkpoint()
        self.assertEqual(snap["window"], [])
        self.assertEqual(snap["strikes"], 0)
        self.assertIsNone(snap["timestamp"])
        v = guard.observe(obs(state="S", ts=0))
        self.assertEqual(v.level, "ok")


class PrivacyAndTimeTests(unittest.TestCase):
    def test_secret_text_not_in_verdict_json(self) -> None:
        secret = "SecretPassw0rd!机密口令"
        guard = StagnationGuard()
        for i in range(6):
            v = guard.observe(obs(action="type_text", target="pwd", text=secret, state="S", ts=i))
            self.assertNotIn(secret, json.dumps(asdict(v), ensure_ascii=False))
            self.assertNotIn(secret, v.suggested_strategy)

    def test_secret_text_not_in_checkpoint_or_guard_repr(self) -> None:
        secret = "TOP_SECRET_TOKEN_abcdef123456"
        guard = StagnationGuard()
        for i in range(8):
            guard.observe(obs(action="type_text", target="pwd", text=secret, state=f"S{i}", ts=i))
        self.assertNotIn(secret, json.dumps(guard.checkpoint(), ensure_ascii=False))
        self.assertNotIn(secret, repr(guard.__dict__))

    def test_non_monotonic_timestamps_safe_and_flagged(self) -> None:
        guard = StagnationGuard()
        ts_list = [100.0, 50.0, 50.0, -10.0, 0.0, 200.0]
        expected_flag = [False, True, True, True, False, False]
        for ts, flag in zip(ts_list, expected_flag):
            v = guard.observe(obs(state=f"S{ts}", ts=ts))
            self.assertIs(v.evidence["non_monotonic_time"], flag)
            self.assertIn(v.level, _LEVELS)

    def test_decreasing_timestamps_still_detect_repetition_logically(self) -> None:
        guard = StagnationGuard()
        vs = [guard.observe(obs(state="S", ts=10 - i)) for i in range(3)]
        self.assertEqual(vs[-1].level, "warn")
        self.assertTrue(vs[-1].evidence["non_monotonic_time"])
        self.assertEqual(vs[-1].evidence["window_size"], 3)


class CheckpointRestoreTests(unittest.TestCase):
    def _mid_stress_guard(self) -> StagnationGuard:
        g = StagnationGuard(StagnationConfig(escalation_strikes=2))
        for i in range(5):
            g.observe(obs(state="S", text="private-abc", ts=i * 1.5))
        g.observe(obs(target="other", state="S", text="private-abc", ts=4))
        return g

    def test_checkpoint_json_serializable(self) -> None:
        snap = self._mid_stress_guard().checkpoint()
        encoded = json.dumps(snap, ensure_ascii=False)
        decoded = json.loads(encoded)
        self.assertEqual(decoded, snap)
        self.assertEqual(snap["timestamp"], 4.0)
        self.assertIn("strikes", snap)

    def test_roundtrip_snapshot_strictly_equal(self) -> None:
        g1 = self._mid_stress_guard()
        snap = g1.checkpoint()
        g2 = StagnationGuard(g1.config)
        g2.restore(snap)
        self.assertEqual(g2.checkpoint(), snap)
        self.assertEqual(g2.checkpoint(), g1.checkpoint())

    def test_restored_guard_future_verdicts_identical(self) -> None:
        g1 = self._mid_stress_guard()
        g2 = StagnationGuard(g1.config)
        g2.restore(g1.checkpoint())
        followups = [
            obs(state="S", ts=6),
            obs(target="x", state="P1", ts=5),  # 非单调时间
            obs(target="y", state="P2", text="secret-next", ts=5),
            obs(target="z", state="P3", ts=7),
            obs(target="z", state="P3", ts=7),
            obs(target="w", state=None, ts=2),
        ]
        for step in followups:
            v1 = g1.observe(step)
            v2 = g2.observe(step)
            self.assertEqual(v2, v1)
        self.assertEqual(g1.checkpoint(), g2.checkpoint())

    def test_restore_over_nonempty_guard(self) -> None:
        g1 = self._mid_stress_guard()
        g_other = StagnationGuard()
        for i in range(9):
            g_other.observe(obs(state=f"D{i}", ts=i))
        g_other.restore(g1.checkpoint())
        self.assertEqual(g_other.checkpoint(), g1.checkpoint())

    def test_restore_during_recovery_state(self) -> None:
        g1 = StagnationGuard(StagnationConfig(escalation_strikes=1, recovery_progress_steps=3))
        for i in range(5):
            g1.observe(obs(state="S", ts=i))
        g1.observe(obs(target="a", state="P1", ts=6))
        snap = g1.checkpoint()
        self.assertEqual(snap["progress_streak"], 1)
        g2 = StagnationGuard(g1.config)
        g2.restore(snap)
        for step in (obs(target="b", state="P2", ts=7), obs(target="c", state="P3", ts=8)):
            self.assertEqual(g2.observe(step), g1.observe(step))
        self.assertEqual(g2.checkpoint(), g1.checkpoint())

    def test_restore_rejects_invalid_snapshot_without_corruption(self) -> None:
        g = self._mid_stress_guard()
        before = g.checkpoint()
        with self.assertRaises(ValueError):
            g.restore({"version": 999, "window": []})
        bad = dict(before)
        bad["window"] = [dict(before["window"][0], text="leak")]
        with self.assertRaises(ValueError):
            g.restore(bad)
        with self.assertRaises(TypeError):
            g.restore([])  # type: ignore[arg-type]
        self.assertEqual(g.checkpoint(), before)


class ConcurrencyAndConfigTests(unittest.TestCase):
    def test_16_threads_20_steps_each_consistent(self) -> None:
        guard = StagnationGuard()
        n_threads, n_steps = 16, 20
        barrier = threading.Barrier(n_threads)
        errors: list[BaseException] = []
        results: list[StagnationVerdict] = []
        lock = threading.Lock()

        def worker(tid: int) -> None:
            try:
                barrier.wait()
                local: list[StagnationVerdict] = []
                for i in range(n_steps):
                    v = guard.observe(obs(target=f"btn_{tid}", state=f"T{tid}_{i}", ts=i))
                    local.append(v)
                    if i % 5 == 0:
                        snap = guard.checkpoint()
                        json.dumps(snap)
                with lock:
                    results.extend(local)
            except BaseException as exc:  # noqa: BLE001
                with lock:
                    errors.append(exc)

        threads = [threading.Thread(target=worker, args=(t,)) for t in range(n_threads)]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=10)

        self.assertEqual(errors, [])
        self.assertEqual(len(results), 320)
        self.assertTrue(all(v.level in _LEVELS for v in results))
        snap = guard.checkpoint()
        self.assertEqual(snap["total_observed"], 320)
        self.assertEqual(len(snap["window"]), snap["window_maxlen"])
        # 所有窗口内摘要属于不同线程步（无 None 摘要污染）
        self.assertTrue(all(e["state_digest"] is not None for e in snap["window"]))
        g2 = StagnationGuard()
        g2.restore(snap)
        self.assertEqual(g2.checkpoint(), snap)

    def test_concurrent_identical_actions_no_lost_updates(self) -> None:
        guard = StagnationGuard()
        errors: list[BaseException] = []

        def worker(tid: int) -> None:
            try:
                for i in range(20):
                    guard.observe(obs(state="SHARED", text="pwd123", ts=i))
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(t,)) for t in range(16)]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=10)
        self.assertEqual(errors, [])
        snap = guard.checkpoint()
        self.assertEqual(snap["total_observed"], 320)
        self.assertEqual(snap["unchanged_streak"], 319)
        self.assertEqual(snap["last_level"], "halt_for_review")

    def test_config_validation(self) -> None:
        with self.assertRaises(ValueError):
            StagnationConfig(repeat_window=0)
        with self.assertRaises(ValueError):
            StagnationConfig(identical_action_threshold=0)
        with self.assertRaises(ValueError):
            StagnationConfig(oscillation_max_period=1)
        with self.assertRaises(ValueError):
            StagnationConfig(bucket_size_px=0)
        with self.assertRaises(ValueError):
            StagnationConfig(recovery_progress_steps=0)

    def test_custom_thresholds_respected(self) -> None:
        guard = StagnationGuard(StagnationConfig(identical_action_threshold=5))
        for i in range(4):
            self.assertEqual(guard.observe(obs(state="S", ts=i)).level, "ok")
        fifth = guard.observe(obs(state="S", ts=4))
        self.assertEqual(fifth.level, "warn")

    def test_observe_rejects_non_observation_type(self) -> None:
        guard = StagnationGuard()
        with self.assertRaises(TypeError):
            guard.observe({"action_type": "click"})  # type: ignore[arg-type]

    def test_checkpoint_restore_empty_initial_state(self) -> None:
        g1 = StagnationGuard()
        snap = g1.checkpoint()
        g2 = StagnationGuard()
        for i in range(4):
            g2.observe(obs(state=f"X{i}", ts=i))
        g2.restore(snap)
        self.assertEqual(g2.checkpoint(), snap)
        self.assertEqual(g2.observe(obs(state="A", ts=10)), g1.observe(obs(state="A", ts=10)))

    def test_switch_strategy_suggestion_mentions_channel_switch(self) -> None:
        guard = StagnationGuard(StagnationConfig(escalation_strikes=1))
        levels_seen = {}
        for i in range(5):
            v = guard.observe(obs(state="S", ts=i))
            levels_seen[v.level] = v.suggested_strategy
        self.assertIn("切换", levels_seen["switch_strategy"])
        self.assertIn("质检点", levels_seen["halt_for_review"])


if __name__ == "__main__":
    unittest.main()
