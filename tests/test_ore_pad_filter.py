from __future__ import annotations

import math
import unittest

from cone_crush_align.crusher_wal_repo.service import DEFAULT_POLICY
from cone_crush_align.ore_pad_filter import (
    ProbeFilterConfig,
    build_scale_lock,
    compute_shifted_feature_stats,
    filter_and_scale_readings,
    inspect_probe_health,
)
from cone_crush_align.quarry_batch_split import CrusherReading


class TestOrePadFilter(unittest.TestCase):
    def test_shifted_stats_resist_large_offset_cancellation(self) -> None:
        base = 1e10
        rows = [
            CrusherReading("CR-1", "S1", f"K{i}", 1000 + i, base + dx, 400.0 + dx, 8.0 + dx, 900.0 + dx)
            for i, dx in enumerate((1.0, 2.0, 3.0, 4.0))
        ]
        stats = compute_shifted_feature_stats(rows)
        self.assertAlmostEqual(stats.means[0], base + 2.5, places=5)
        self.assertAlmostEqual(stats.variances[0], 1.25, places=9)

    def test_zero_variance_uses_min_scale_floor(self) -> None:
        rows = [
            CrusherReading("CR-1", "S1", f"Z{i}", 1000 + i, 24.0, 420.0, 8.5, 950.0)
            for i in range(5)
        ]
        stats = compute_shifted_feature_stats(rows, min_scale_floor=1e-5)
        self.assertEqual(stats.variances, (0.0, 0.0, 0.0, 0.0))
        self.assertEqual(stats.scales, (1e-5, 1e-5, 1e-5, 1e-5))

    def test_padding_slots_contribute_zero_to_stats_and_scaling(self) -> None:
        lock = build_scale_lock(DEFAULT_POLICY)
        active = [
            CrusherReading("CR-1", "S1", "A1", 1000, 22.0, 410.0, 8.2, 920.0, 0.3, 1.0, False),
            CrusherReading("CR-1", "S1", "A2", 1001, 26.0, 450.0, 9.1, 990.0, 0.7, 1.5, False),
        ]
        padded = active + [
            CrusherReading("PAD", "PAD", "P1", 1000, -999.0, -999.0, -999.0, -999.0, 1.0, 2.0, True),
            CrusherReading("PAD", "PAD", "P2", 1000, 9999.0, 9999.0, 99.0, 9999.0, 1.0, 1.0, True),
        ]
        f_clean = filter_and_scale_readings(active, lock)
        f_pad = filter_and_scale_readings(padded, lock)
        self.assertEqual(f_pad.padded_count, 2)
        self.assertEqual(f_clean.active_count, f_pad.active_count)
        self.assertEqual(f_clean.shifted_stats.means, f_pad.shifted_stats.means)
        self.assertEqual(f_clean.shifted_stats.variances, f_pad.shifted_stats.variances)
        for row in f_pad.scaled_readings[2:]:
            self.assertFalse(row.is_active)
            self.assertEqual(row.effective_weight, 0.0)
            self.assertEqual(row.scaled_features, (0.0, 0.0, 0.0, 0.0))

    def test_missing_sentinel_and_non_finite_probes_isolated(self) -> None:
        lock = build_scale_lock(DEFAULT_POLICY)
        rows = [
            CrusherReading("CR-1", "S1", "OK", 1000, 24.0, 420.0, 8.5, 950.0),
            CrusherReading("CR-1", "S1", "SENT", 1001, -999.0, 420.0, 8.5, 950.0),
            CrusherReading("CR-1", "S1", "NAN", 1002, 24.0, float("nan"), 8.5, 950.0),
            CrusherReading("CR-1", "S1", "INF", 1003, 24.0, 420.0, float("inf"), 950.0),
            CrusherReading("CR-1", "S1", "NEG", 1004, -5.0, 420.0, 8.5, 950.0),
        ]
        res = filter_and_scale_readings(rows, lock)
        self.assertEqual(res.active_count, 1)
        self.assertEqual(res.isolated_sentinel_count, 1)
        self.assertEqual(res.isolated_non_finite_count, 2)
        self.assertEqual(res.isolated_bounds_count, 1)

    def test_all_padded_batch_produces_safe_zero_stats(self) -> None:
        lock = build_scale_lock(DEFAULT_POLICY)
        rows = [CrusherReading("PAD", "PAD", f"P{i}", 1000, -999.0, -999.0, -999.0, -999.0, 0.0, 0.0, True) for i in range(4)]
        res = filter_and_scale_readings(rows, lock)
        self.assertEqual(res.active_count, 0)
        self.assertEqual(res.shifted_stats.total_weight, 0.0)
        self.assertTrue(all(math.isfinite(x) and x > 0.0 for x in res.shifted_stats.scales))

    def test_scale_lock_binds_version_and_inspect_probe_health(self) -> None:
        lock = build_scale_lock(DEFAULT_POLICY)
        self.assertEqual(lock.policy_version, DEFAULT_POLICY.policy_version)
        self.assertEqual(lock.scale_version, DEFAULT_POLICY.scale_version)
        bad = CrusherReading("CR-1", "S1", "B1", 1000, 24.0, 420.0, 8.5, 950.0, sample_weight=0.0)
        self.assertEqual(inspect_probe_health(bad, ProbeFilterConfig()), "non_positive_weight")


if __name__ == "__main__":
    unittest.main()
