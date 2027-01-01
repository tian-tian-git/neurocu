"""Tests for neurocu.bench_v2.stats_tests: exact McNemar + Wilson CI + paired compare.

Reference values are computed independently (closed-form) in the tests so a
wrong implementation cannot pass by echoing its own output.
"""
import math
import os
import sys
import unittest


from neurocu.bench_v2.stats_tests import compare_paired_runs, mcnemar_exact_p, wilson_ci, Z_95


class TestMcNemarExactP(unittest.TestCase):
    def test_known_value_b10_c0(self):
        # classic table (b=10, c=0): p = 2 * (1/2)**10 = 0.001953125
        self.assertAlmostEqual(mcnemar_exact_p(10, 0), 2 * (0.5 ** 10), delta=1e-12)
        self.assertEqual(mcnemar_exact_p(10, 0), 0.001953125)

    def test_known_value_b9_c1(self):
        # p = 2*(C(10,0)+C(10,1))/2^10 = 22/1024
        expected = 22 / 1024
        self.assertAlmostEqual(mcnemar_exact_p(9, 1), expected, delta=1e-12)

    def test_known_value_b0_c5(self):
        expected = 2 * (0.5 ** 5)
        self.assertAlmostEqual(mcnemar_exact_p(0, 5), expected, delta=1e-12)

    def test_zero_pairs_returns_one(self):
        self.assertEqual(mcnemar_exact_p(0, 0), 1.0)

    def test_one_discordant_pair_is_not_significant(self):
        self.assertEqual(mcnemar_exact_p(1, 0), 1.0)

    def test_symmetry(self):
        cases = [(10, 0), (9, 1), (7, 3), (50, 4), (300, 300), (1, 99), (0, 17)]
        for b, c in cases:
            self.assertEqual(mcnemar_exact_p(b, c), mcnemar_exact_p(c, b))

    def test_large_n_600_no_overflow(self):
        # 2**600 overflows float division if computed naively; must not raise
        p = mcnemar_exact_p(100, 500)
        self.assertGreater(p, 0.0)
        self.assertLess(p, 1e-60)

    def test_large_n_600_balanced_near_one(self):
        p = mcnemar_exact_p(300, 300)
        self.assertGreater(p, 0.99)
        self.assertLessEqual(p, 1.0)

    def test_result_always_in_unit_interval(self):
        for b in (0, 1, 5, 33, 250):
            for c in (0, 2, 9, 41, 350):
                p = mcnemar_exact_p(b, c)
                self.assertGreaterEqual(p, 0.0)
                self.assertLessEqual(p, 1.0)

    def test_more_imbalance_gives_smaller_p(self):
        self.assertLess(mcnemar_exact_p(10, 0), mcnemar_exact_p(8, 2))
        self.assertLess(mcnemar_exact_p(8, 2), mcnemar_exact_p(6, 4))

    def test_negative_counts_raise(self):
        with self.assertRaises(ValueError):
            mcnemar_exact_p(-1, 5)
        with self.assertRaises(ValueError):
            mcnemar_exact_p(3, -2)

    def test_matches_closed_form_small_cases(self):
        for n in range(1, 13):
            for m in range(0, n // 2 + 1):
                expected = min(1.0, 2.0 * sum(math.comb(n, k) for k in range(0, m + 1)) / 2 ** n)
                got = mcnemar_exact_p(m, n - m)
                self.assertAlmostEqual(got, expected, places=15)


class TestWilsonCI(unittest.TestCase):
    def test_wilson_8_of_8_lower_bound(self):
        # lower bound == 1/(1 + z^2/n) ~= 0.6756
        z = Z_95
        expected_lo = 1.0 / (1.0 + z * z / 8.0)
        lo, hi = wilson_ci(8, 8)
        self.assertGreaterEqual(lo, 0.67)
        self.assertLessEqual(lo, 0.68)
        self.assertAlmostEqual(lo, expected_lo, delta=1e-9)
        self.assertEqual(hi, 1.0)

    def test_wilson_4_of_8_contains_half(self):
        lo, hi = wilson_ci(4, 8)
        self.assertLessEqual(lo, 0.5)
        self.assertGreaterEqual(hi, 0.5)

    def test_width_comparison_relative_4_8_vs_1_8(self):
        # brief: 4/8 CI contains 0.5 and is clearly NARROWER than 1/8 in RELATIVE width
        lo48, hi48 = wilson_ci(4, 8)
        lo18, hi18 = wilson_ci(1, 8)
        rel48 = (hi48 - lo48) / 0.5
        rel18 = (hi18 - lo18) / 0.125
        self.assertLess(rel48, rel18)

    def test_wilson_zero_trials(self):
        self.assertEqual(wilson_ci(0, 0), (0.0, 1.0))

    def test_wilson_zero_successes_lower_is_zero(self):
        lo, hi = wilson_ci(0, 12)
        self.assertEqual(lo, 0.0)
        self.assertGreater(hi, 0.0)
        self.assertLess(hi, 0.5)

    def test_wilson_all_successes_upper_is_one(self):
        lo, hi = wilson_ci(20, 20)
        self.assertEqual(hi, 1.0)
        self.assertGreater(lo, 0.7)

    def test_wilson_contains_point_estimate(self):
        for k in (0, 1, 3, 7, 11, 20):
            for n in (k, k + 1, 25, 60):
                if k > n:
                    continue
                lo, hi = wilson_ci(k, n)
                p = k / n if n else 0.0
                self.assertLessEqual(lo, p + 1e-12)
                self.assertGreaterEqual(hi, p - 1e-12)

    def test_wilson_invalid_args_raise(self):
        with self.assertRaises(ValueError):
            wilson_ci(9, 8)
        with self.assertRaises(ValueError):
            wilson_ci(-1, 8)

    def test_wilson_monotone_in_n(self):
        # larger n with the same proportion -> narrower interval
        lo1, hi1 = wilson_ci(50, 100)
        lo2, hi2 = wilson_ci(500, 1000)
        self.assertGreaterEqual(hi1 - lo1, hi2 - lo2)


class TestComparePairedRuns(unittest.TestCase):
    @staticmethod
    def _runs(name, outcomes):
        return [
            {"seed": s, "scenario_id": f"S{i:02d}", "arm": name, "success": ok}
            for i, (s, ok) in enumerate(outcomes)
        ]

    def test_known_2x2_table(self):
        # 10 pairs: a passes 8, b passes 2; overlap 2 both-pass -> b=6, c=0
        # p = mcnemar_exact_p(6, 0) = 2*(1/2)**6 = 0.03125 < 0.05
        outcomes_a = [True, True, True, True, True, True, True, True, False, False]
        outcomes_b = [True, True, False, False, False, False, False, False, False, False]
        a = self._runs("a", list(enumerate(outcomes_a, start=1)))
        b = self._runs("b", list(enumerate(outcomes_b, start=1)))
        res = compare_paired_runs(a, b)
        self.assertEqual(res["n_pairs"], 10)
        self.assertEqual(res["both_pass"], 2)
        self.assertEqual(res["a_only_pass"], 6)   # b (a better)
        self.assertEqual(res["b_only_pass"], 0)   # c
        self.assertEqual(res["both_fail"], 2)
        self.assertEqual(res["p_value"], mcnemar_exact_p(6, 0))
        self.assertAlmostEqual(res["p_value"], 0.03125, delta=1e-12)
        self.assertTrue(res["significant_at_0.05"])

    def test_key_mismatch_raises_value_error(self):
        a = self._runs("a", [(1, True), (2, True)])
        b = self._runs("b", [(1, True), (3, True)])
        with self.assertRaises(ValueError):
            compare_paired_runs(a, b)

    def test_missing_key_on_b_side_raises(self):
        a = self._runs("a", [(1, True), (2, True)])
        b = self._runs("b", [(1, True)])
        with self.assertRaises(ValueError):
            compare_paired_runs(a, b)

    def test_duplicate_key_raises(self):
        a = self._runs("a", [(1, True), (1, False)])
        b = self._runs("b", [(1, True), (2, False)])
        with self.assertRaises(ValueError):
            compare_paired_runs(a, b)

    def test_identical_runs_p_value_one(self):
        a = self._runs("a", [(s, i % 2 == 0) for i, s in enumerate(range(202700, 202710))])
        b = self._runs("b", [(s, i % 2 == 0) for i, s in enumerate(range(202700, 202710))])
        res = compare_paired_runs(a, b)
        self.assertEqual(res["p_value"], 1.0)
        self.assertEqual(res["a_success_rate"], res["b_success_rate"])

    def test_custom_key_fn_is_used(self):
        a = [{"k": "x", "success": True}, {"k": "y", "success": False}]
        b = [{"k": "x", "success": False}, {"k": "y", "success": False}]
        res = compare_paired_runs(a, b, key_fn=lambda r: r["k"])
        self.assertEqual(res["a_only_pass"], 1)
        self.assertEqual(res["b_only_pass"], 0)
        self.assertEqual(res["n_pairs"], 2)


if __name__ == "__main__":
    unittest.main()
