"""Integration tests: real end-to-end bench run + output files + line-count
invariants + CLI entry point.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

_MAIN_ROOT = Path(__file__).resolve().parents[1]
_MAIN_SRC = str(_MAIN_ROOT / "src")

from neurocu.bench_v2.bench_runner import (  # noqa: E402
    aggregate,
    default_seeds,
    run_bench,
    write_outputs,
)
from neurocu.bench_v2.scenarios_v2 import build_scenarios_v2, subset_of  # noqa: E402

ORACLE = "oracle_semantic"
CACHED = "cached_index_ref"
BLIND = "stale_pixel_blind"


class TestBenchRunSmall(unittest.TestCase):
    """A real 3-arm x 24-scenario x 2-seed run (144 episodes, seconds)."""

    @classmethod
    def setUpClass(cls):
        cls.episodes, cls.report = run_bench(n_rounds=2)

    def test_episode_count_is_3x24xN(self):
        self.assertEqual(len(self.episodes), 3 * 24 * 2)

    def test_each_arm_has_48_episodes(self):
        for arm in (ORACLE, CACHED, BLIND):
            n = sum(1 for e in self.episodes if e["arm"] == arm)
            self.assertEqual(n, 48, arm)

    def test_seeds_are_paired_across_arms(self):
        keys = {}
        for e in self.episodes:
            keys.setdefault((e["seed"], e["scenario_id"]), set()).add(e["arm"])
        self.assertEqual(len(keys), 24 * 2)
        for k, arms in keys.items():
            self.assertEqual(arms, {ORACLE, CACHED, BLIND}, f"unpaired key {k}")

    def test_episode_record_fields(self):
        for e in self.episodes:
            self.assertIsInstance(e["success"], bool)
            self.assertIsInstance(e["steps"], int)
            self.assertIsInstance(e["policy_calls"], int)
            self.assertTrue(e["reason"])
            self.assertIn(e["scenario_id"], {s.scenario_id for s in build_scenarios_v2()})

    def test_report_structure(self):
        rep = self.report
        for key in ("protocol", "disclaimer", "episodes_total", "arms", "comparisons"):
            self.assertIn(key, rep)
        self.assertEqual(rep["episodes_total"], 144)
        for arm in (ORACLE, CACHED, BLIND):
            block = rep["arms"][arm]
            self.assertIn("overall", block)
            self.assertIn("wilson_ci_95", block["overall"])
            self.assertEqual(block["overall"]["n"], 48)

    def test_oracle_wins_all_episodes_small_run(self):
        o = self.report["arms"][ORACLE]["overall"]
        self.assertEqual(o["successes"], o["n"])

    def test_drift_mcnemar_is_significant(self):
        c = self.report["comparisons"]["oracle_vs_cached_index_drift"]
        self.assertEqual(c["n_pairs"], 12)
        self.assertLess(c["p_value"], 0.05)
        self.assertGreaterEqual(c["b"] + c["c"], 1)

    def test_wilson_ci_bounds_are_ordered(self):
        for arm, block in self.report["arms"].items():
            lo, hi = block["overall"]["wilson_ci_95"]
            self.assertLessEqual(lo, hi)
            for sub in block["subsets"].values():
                slo, shi = sub["wilson_ci_95"]
                self.assertLessEqual(slo, shi)


class TestOutputFiles(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="bench2_test_")
        self.episodes, self.report = run_bench(n_rounds=2)
        self.jsonl, self.json, self.md = write_outputs(self.episodes, self.report, self.tmp)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_jsonl_line_count_equals_records(self):
        with open(self.jsonl, "r", encoding="utf-8") as f:
            lines = [ln for ln in f.read().splitlines() if ln.strip()]
        self.assertEqual(len(lines), len(self.episodes))
        for ln in lines[:5]:
            obj = json.loads(ln)
            self.assertIn("success", obj)

    def test_json_report_parses(self):
        with open(self.json, "r", encoding="utf-8") as f:
            rep = json.load(f)
        self.assertEqual(rep["episodes_total"], len(self.episodes))

    def test_md_report_contains_required_sections(self):
        with open(self.md, "r", encoding="utf-8") as f:
            md = f.read()
        self.assertIn("Wilson", md)
        self.assertIn("McNemar", md)
        self.assertIn("免责声明", md)
        self.assertIn("OSWorld", md)

    def test_numbers_in_report_match_jsonl(self):
        # the reported oracle overall success count must equal the JSONL truth
        with open(self.jsonl, "r", encoding="utf-8") as f:
            recs = [json.loads(ln) for ln in f if ln.strip()]
        oracle_pass = sum(1 for r in recs if r["arm"] == ORACLE and r["success"])
        self.assertEqual(self.report["arms"][ORACLE]["overall"]["successes"], oracle_pass)


class TestCliEntryPoint(unittest.TestCase):
    def test_run_bench_v2_cli_end_to_end(self):
        tmp = tempfile.mkdtemp(prefix="bench2_cli_")
        try:
            cmd = [sys.executable, "-B", "-m", "neurocu.bench_v2.run",
                   "--rounds", "2", "--out", tmp]
            proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120, cwd=str(_MAIN_ROOT),
                                  env={**os.environ, "PYTHONPATH": _MAIN_SRC + os.pathsep + os.environ.get("PYTHONPATH", "")})
            self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
            jsonl = os.path.join(tmp, "bench_v2_results.jsonl")
            jf = os.path.join(tmp, "bench_v2_report.json")
            md = os.path.join(tmp, "bench_v2_report.md")
            for p in (jsonl, jf, md):
                self.assertTrue(os.path.isfile(p), p)
            with open(jsonl, "r", encoding="utf-8") as f:
                lines = [ln for ln in f.read().splitlines() if ln.strip()]
            self.assertEqual(len(lines), 3 * 24 * 2)
            self.assertIn("episodes=144", proc.stdout)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class TestDefaultSeeds(unittest.TestCase):
    def test_default_seeds_sequence(self):
        self.assertEqual(default_seeds(20), [202700 + i for i in range(20)])
        self.assertEqual(default_seeds(1), [202700])


if __name__ == "__main__":
    unittest.main()
