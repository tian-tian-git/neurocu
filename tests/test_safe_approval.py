"""审批账本测试：HMAC 签名、原子核销、20 线程并发抢令牌、TTL、ROI 与上下文绑定。"""
from __future__ import annotations

import sys
import threading
import unittest
from dataclasses import replace
from pathlib import Path


from neurocu.contracts import ActionType, MotorAction, TargetRef
from neurocu.safety import ApprovalLedger, ApprovalToken

FIXED_KEY = b"unit-test-secret-key-32-bytes-ok!!"


def roi_with_flips(n: int) -> str:
    """构造与全零 64 位哈希汉明距离为 n 的 16 位 hex。"""
    val = 0
    for i in range(n):
        val |= 1 << i
    return format(val, "016x")


def make_action(
    action_type=ActionType.CLICK,
    target=None,
    text="",
    risk="normal",
    meta=None,
    expected=None,
) -> MotorAction:
    return MotorAction(
        action_type=action_type,
        target=target if target is not None else TargetRef.by_index(3),
        text=text,
        risk=risk,
        meta=dict(meta or {}),
        expected=dict(expected or {}),
    )


class TestApprovalIssueAndVerify(unittest.TestCase):
    def setUp(self):
        self.clock = [1000.0]
        self.ledger = ApprovalLedger(
            secret_key=FIXED_KEY, default_ttl_ms=60000, max_hamming=10,
            clock_fn=lambda: self.clock[0],
        )
        self.action = make_action(risk="critical", text="确认转账")
        self.point = (120.0, 240.0)
        self.roi = roi_with_flips(0)
        self.token = self.ledger.issue_token(self.action, self.point, self.roi, "hwnd=42")

    def test_token_fields_and_signature_shape(self):
        self.assertIsInstance(self.token, ApprovalToken)
        self.assertTrue(self.token.token_id.startswith("appr_"))
        self.assertEqual(len(self.token.action_digest), 64)
        self.assertEqual(len(self.token.hmac_sig), 64)
        self.assertEqual(len(self.token.nonce), 32)
        self.assertEqual(self.token.issued_at_ms, 1000.0)
        self.assertEqual(self.token.expires_at_ms, 61000.0)

    def test_happy_path_verify_and_consume(self):
        self.assertEqual(
            self.ledger.verify_and_consume(self.token, self.action, self.point, self.roi, "hwnd=42"),
            (True, "ok"),
        )
        self.assertIn(self.token.token_id, self.ledger.consumed)
        self.assertIn(self.token.nonce, self.ledger.consumed_nonces)

    def test_replay_rejected(self):
        self.assertTrue(self.ledger.verify_and_consume(self.token, self.action, self.point, self.roi, "hwnd=42")[0])
        self.assertEqual(
            self.ledger.verify_and_consume(self.token, self.action, self.point, self.roi, "hwnd=42"),
            (False, "token_replay_rejected"),
        )

    def test_nonce_reuse_rejected_even_with_new_token_id(self):
        forged = replace(
            self.token,
            token_id="appr_new_id_same_nonce",
            hmac_sig="",
        )
        forged = replace(forged, hmac_sig=self.ledger._sign(forged))
        self.assertTrue(self.ledger.verify_and_consume(self.token, self.action, self.point, self.roi, "hwnd=42")[0])
        self.assertEqual(
            self.ledger.verify_and_consume(forged, self.action, self.point, self.roi, "hwnd=42"),
            (False, "token_replay_rejected"),
        )

    def test_expired_token_rejected(self):
        self.clock[0] = 61001.0
        self.assertEqual(
            self.ledger.verify_and_consume(self.token, self.action, self.point, self.roi, "hwnd=42"),
            (False, "token_expired"),
        )

    # S04 安全纠错：TTL 令牌采用半开区间 [issued, expires)，到期整点即失效（旧断言把边界多放行一 tick 当正常）。
    def test_exact_expiry_boundary_expired_and_just_before_valid(self):
        self.clock[0] = 61000.0
        self.assertEqual(
            self.ledger.verify_and_consume(self.token, self.action, self.point, self.roi, "hwnd=42"),
            (False, "token_expired"),
        )
        self.clock[0] = 60999.999
        self.assertTrue(self.ledger.verify_and_consume(self.token, self.action, self.point, self.roi, "hwnd=42")[0])

    def test_hmac_tamper_expiry_plus_one_ms_rejected(self):
        tampered = replace(self.token, expires_at_ms=self.token.expires_at_ms + 1)
        self.assertEqual(
            self.ledger.verify_and_consume(tampered, self.action, self.point, self.roi, "hwnd=42"),
            (False, "invalid_signature"),
        )

    def test_hmac_tamper_digest_and_context_rejected(self):
        for changes in ({"action_digest": "0" * 64}, {"context_tag": "hwnd=999"}, {"roi_hash": "f" * 16}):
            with self.subTest(changes=changes):
                tampered = replace(self.token, **changes)
                self.assertEqual(
                    self.ledger.verify_and_consume(tampered, self.action, self.point, self.roi, "hwnd=42"),
                    (False, "invalid_signature"),
                )

    def test_wrong_secret_key_rejected(self):
        other = ApprovalLedger(secret_key=b"another-secret-key-32-bytes!!!!", clock_fn=lambda: 1000.0)
        self.assertEqual(
            other.verify_and_consume(self.token, self.action, self.point, self.roi, "hwnd=42"),
            (False, "invalid_signature"),
        )

    def test_invalid_token_object_rejected(self):
        self.assertEqual(
            self.ledger.verify_and_consume("token", self.action, self.point, self.roi, "hwnd=42"),
            (False, "invalid_token"),
        )

    def test_default_secret_is_random_and_not_in_repr(self):
        a, b = ApprovalLedger(), ApprovalLedger()
        self.assertEqual(len(a._secret_key), 32)
        self.assertNotEqual(a._secret_key, b._secret_key)
        self.assertNotIn(a._secret_key.hex(), repr(a))


class TestActionDigestCanonicalization(unittest.TestCase):
    def setUp(self):
        self.ledger = ApprovalLedger(secret_key=FIXED_KEY, clock_fn=lambda: 1000.0)

    def test_meta_note_and_expected_do_not_change_digest(self):
        a1 = make_action(meta={"note": "第一条备注"}, expected={"text_present": ["成功"]})
        a2 = make_action(meta={"note": "完全不同的备注", "trace_id": "xyz"}, expected={"text_gone": ["旧"]})
        self.assertEqual(self.ledger.action_digest(a1, (100, 200)), self.ledger.action_digest(a2, (100, 200)))

    def test_one_byte_text_change_changes_digest(self):
        a1 = make_action(action_type=ActionType.TYPE_TEXT, text="确认转账")
        a2 = make_action(action_type=ActionType.TYPE_TEXT, text="确认转帐")
        self.assertNotEqual(self.ledger.action_digest(a1, (100, 200)), self.ledger.action_digest(a2, (100, 200)))

    def test_action_type_and_resolved_point_change_digest(self):
        base = self.ledger.action_digest(make_action(), (100, 200))
        self.assertNotEqual(base, self.ledger.action_digest(make_action(ActionType.DOUBLE_CLICK), (100, 200)))
        self.assertNotEqual(base, self.ledger.action_digest(make_action(), (101, 200)))

    def test_float_jitter_rounds_to_integer_pixel(self):
        a = make_action(target=TargetRef.by_point(100.2, 200.4))
        d1 = self.ledger.action_digest(a, (100.1, 200.49))
        d2 = self.ledger.action_digest(a, (100.49, 200.1))
        self.assertEqual(d1, d2)

    def test_press_key_combo_normalization(self):
        a1 = make_action(ActionType.PRESS_KEY, text="S+Ctrl")
        a2 = make_action(ActionType.PRESS_KEY, text="ctrl + s")
        self.assertEqual(self.ledger.action_digest(a1), self.ledger.action_digest(a2))

    def test_digest_failure_does_not_consume_token(self):
        action = make_action(risk="critical", text="原始文本")
        token = self.ledger.issue_token(action, (10, 20), roi_with_flips(0), "ctx")
        mutated = make_action(risk="critical", text="篡改文本")
        self.assertEqual(
            self.ledger.verify_and_consume(token, mutated, (10, 20), roi_with_flips(0), "ctx"),
            (False, "action_digest_mismatch"),
        )
        self.assertNotIn(token.token_id, self.ledger.consumed)
        self.assertEqual(
            self.ledger.verify_and_consume(token, action, (10, 20), roi_with_flips(0), "ctx"),
            (True, "ok"),
        )


class TestContextAndRoiBinding(unittest.TestCase):
    def setUp(self):
        self.ledger = ApprovalLedger(secret_key=FIXED_KEY, clock_fn=lambda: 1000.0)
        self.action = make_action(risk="critical")
        self.token = self.ledger.issue_token(self.action, (10, 20), roi_with_flips(0), "hwnd=100")

    def test_context_changed_rejected(self):
        self.assertEqual(
            self.ledger.verify_and_consume(self.token, self.action, (10, 20), roi_with_flips(0), "hwnd=200"),
            (False, "context_changed"),
        )

    # S06 安全纠错：旧断言允许 critical 令牌在默认账本上接受 10bit ROI 变化，正是 P0 S06 漏洞本身；
    # 现断言 critical 严格 0 容差（1bit 变化即拒），普通 non-critical 在默认 max_hamming=2 内允许。
    def test_roi_within_max_hamming_accepted(self):
        tok_crit = self.ledger.issue_token(self.action, (10, 20), roi_with_flips(0), "ctx-c")
        self.assertFalse(
            self.ledger.verify_and_consume(tok_crit, self.action, (10, 20), roi_with_flips(1), "ctx-c")[0]
        )
        normal_act = make_action(risk="normal")
        tok_norm = self.ledger.issue_token(normal_act, (10, 20), roi_with_flips(0), "ctx-n")
        self.assertTrue(
            self.ledger.verify_and_consume(tok_norm, normal_act, (10, 20), roi_with_flips(2), "ctx-n")[0]
        )

    def test_roi_beyond_max_hamming_rejected_without_consume(self):
        self.assertEqual(
            self.ledger.verify_and_consume(self.token, self.action, (10, 20), roi_with_flips(11), "hwnd=100"),
            (False, "roi_pixels_tampered"),
        )
        self.assertNotIn(self.token.token_id, self.ledger.consumed)

    def test_roi_hash_length_mismatch_rejected(self):
        self.assertEqual(
            self.ledger.verify_and_consume(self.token, self.action, (10, 20), "ffff", "hwnd=100"),
            (False, "roi_pixels_tampered"),
        )

    def test_custom_ttl_and_zero_ttl_validation(self):
        tok = self.ledger.issue_token(self.action, (10, 20), roi_with_flips(0), ttl_ms=500)
        self.assertEqual(tok.expires_at_ms - tok.issued_at_ms, 500)
        with self.assertRaises(ValueError):
            self.ledger.issue_token(self.action, (10, 20), roi_with_flips(0), ttl_ms=0)

    def test_rejection_counts_recorded(self):
        self.ledger.verify_and_consume(self.token, self.action, (10, 20), roi_with_flips(0), "hwnd=999")
        self.assertEqual(self.ledger.rejection_counts.get("context_changed"), 1)


class TestConcurrentTokenConsumption(unittest.TestCase):
    def test_20_threads_race_same_token_only_one_succeeds(self):
        """threading.Barrier 对齐 20 线程起跑线，原子核销有且仅有 1 个成功。"""
        ledger = ApprovalLedger(secret_key=FIXED_KEY, clock_fn=lambda: 1000.0)
        action = make_action(risk="critical", text="确认支付")
        token = ledger.issue_token(action, (300.0, 400.0), roi_with_flips(0), "hwnd=7")

        thread_count = 20
        barrier = threading.Barrier(thread_count)
        results: list[tuple[bool, str]] = []
        result_lock = threading.Lock()

        def worker():
            barrier.wait()
            outcome = ledger.verify_and_consume(
                token, action, (300.0, 400.0), roi_with_flips(0), "hwnd=7"
            )
            with result_lock:
                results.append(outcome)

        threads = [threading.Thread(target=worker, name=f"race-{i}") for i in range(thread_count)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)

        self.assertEqual(len(results), thread_count)
        successes = [r for r in results if r[0]]
        replays = [r for r in results if not r[0] and r[1] == "token_replay_rejected"]
        self.assertEqual(len(successes), 1, f"expected exactly 1 winner, got {results}")
        self.assertEqual(len(replays), thread_count - 1)
        self.assertEqual(len(ledger.consumed), 1)
        self.assertEqual(len(ledger.consumed_nonces), 1)


if __name__ == "__main__":
    unittest.main()
