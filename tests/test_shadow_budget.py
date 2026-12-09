from __future__ import annotations

import unittest

from cone_crush_align.shadow_trial.budget import BudgetGuard
from cone_crush_align.shadow_trial.contracts import (
    RESOURCE_BREACH_MEMORY,
    RESOURCE_BREACH_TIME,
    RESOURCE_OK,
)


class TestBudgetGuard(unittest.TestCase):
    def test_healthy_ratios_pass(self) -> None:
        guard = BudgetGuard(limit=3.0, ewma_alpha=0.5, min_samples=2, warmup_samples=1)
        verdict = None
        for _ in range(5):
            _, verdict = guard.observe(
                active_elapsed_ms=10.0, shadow_elapsed_ms=12.0,
                active_peak_kb=100.0, shadow_peak_kb=110.0,
            )
        self.assertTrue(verdict.passed)
        self.assertEqual(verdict.reason, RESOURCE_OK)
        self.assertLess(verdict.smoothed_time_ratio, 3.0)

    def test_sustained_time_breach_rejects_after_warmup(self) -> None:
        guard = BudgetGuard(limit=3.0, ewma_alpha=1.0, min_samples=2, warmup_samples=1)
        # First sample is warmup and never trips, even at 4x.
        usage1, v1 = guard.observe(10.0, 40.0, 100.0, 100.0)
        self.assertTrue(v1.passed)
        self.assertEqual(v1.reason, "warmup_observation")
        self.assertAlmostEqual(usage1.time_ratio, 4.0)
        # Second sustained 4x sample trips the guard.
        _, v2 = guard.observe(10.0, 40.0, 100.0, 100.0)
        self.assertFalse(v2.passed)
        self.assertEqual(v2.breach, RESOURCE_BREACH_TIME)
        self.assertGreater(v2.smoothed_time_ratio, 3.0)

    def test_sustained_memory_breach_rejects(self) -> None:
        guard = BudgetGuard(limit=3.0, ewma_alpha=1.0, min_samples=2, warmup_samples=0)
        guard.observe(10.0, 10.0, 100.0, 350.0)  # warmup disabled; min_samples gate
        _, verdict = guard.observe(10.0, 10.0, 100.0, 350.0)
        self.assertFalse(verdict.passed)
        self.assertEqual(verdict.breach, RESOURCE_BREACH_MEMORY)

    def test_single_outlier_smoothed_away(self) -> None:
        guard = BudgetGuard(limit=3.0, ewma_alpha=0.3, min_samples=3, warmup_samples=1)
        for ratio in (1.1, 1.2, 1.0, 5.0, 1.1):
            _, verdict = guard.observe(10.0, 10.0 * ratio, 100.0, 100.0 * ratio)
        # EWMA absorbs one 5x spike; guard still passes.
        self.assertTrue(verdict.passed)

    def test_measure_helper_returns_peak_memory(self) -> None:
        result, elapsed_ms, peak_kb = BudgetGuard._measure(lambda: [0] * 10_000)
        self.assertEqual(len(result), 10_000)
        self.assertGreaterEqual(elapsed_ms, 0.0)
        self.assertGreater(peak_kb, 0.0)

    def test_invalid_limit(self) -> None:
        with self.assertRaises(ValueError):
            BudgetGuard(limit=0.0)


if __name__ == "__main__":
    unittest.main()
