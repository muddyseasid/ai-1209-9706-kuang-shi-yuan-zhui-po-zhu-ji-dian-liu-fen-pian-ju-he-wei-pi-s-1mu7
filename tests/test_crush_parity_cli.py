from __future__ import annotations

import unittest

from cone_crush_align.crush_parity_cli import (
    generate_synthetic_crusher_readings,
    run_fault_replay,
    run_linear_benchmark,
    verify_five_way_parity,
)
from cone_crush_align.crusher_wal_repo.service import DEFAULT_POLICY


class TestCrushParityCli(unittest.TestCase):
    def test_five_way_parity_all_modes_match(self) -> None:
        rows = generate_synthetic_crusher_readings(50, seed=19)
        report = verify_five_way_parity(rows, DEFAULT_POLICY, micro_batch_size=9, pad_to_multiple=True)
        self.assertTrue(report.passed)
        self.assertLessEqual(report.overall_max_delta, 1e-12)
        self.assertEqual(set(report.mode_weights.keys()), {"full_batch", "single_item", "micro_batch", "shuffled", "sharded"})

    def test_five_way_parity_handles_prime_count_and_non_uniform_weights(self) -> None:
        rows = generate_synthetic_crusher_readings(37, seed=88, shard_count=5)
        report = verify_five_way_parity(rows, DEFAULT_POLICY, micro_batch_size=6, pad_to_multiple=True)
        self.assertTrue(report.passed)
        self.assertLessEqual(report.max_weight_delta, 1e-13)
        self.assertLessEqual(report.max_variance_delta, 1e-12)

    def test_linear_bench_reports_tracemalloc_and_throughput(self) -> None:
        metrics = run_linear_benchmark(items=200, batch_size=25, seed=7)
        self.assertEqual(metrics.items, 200)
        self.assertGreater(metrics.throughput_items_per_sec, 0.0)
        self.assertGreater(metrics.peak_memory_kb, 0.0)
        self.assertIsInstance(metrics.linear_budget_ok, bool)

    def test_fault_replay_passes_all_scenarios(self) -> None:
        outcome = run_fault_replay()
        self.assertTrue(outcome.all_passed)
        self.assertIn("five_way_parity", outcome.scenarios)
        self.assertIn("rollback_and_freeze", outcome.scenarios)

    def test_synthetic_generator_is_deterministic(self) -> None:
        r1 = generate_synthetic_crusher_readings(20, seed=55)
        r2 = generate_synthetic_crusher_readings(20, seed=55)
        self.assertEqual(r1, r2)

    def test_parity_report_serialization(self) -> None:
        rows = generate_synthetic_crusher_readings(15, seed=3)
        report = verify_five_way_parity(rows, DEFAULT_POLICY, micro_batch_size=4)
        data = report.to_dict()
        self.assertEqual(data["sample_count"], 15)
        self.assertTrue(data["passed"])


if __name__ == "__main__":
    unittest.main()
