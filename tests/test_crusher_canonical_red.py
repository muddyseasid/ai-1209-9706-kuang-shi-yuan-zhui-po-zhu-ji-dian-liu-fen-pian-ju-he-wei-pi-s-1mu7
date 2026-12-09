from __future__ import annotations

import random
import unittest

from cone_crush_align.crusher_canonical_red import (
    DoubleDouble,
    DoubleDoubleAccumulator,
    DoubleDoubleVectorAccumulator,
    dd_add,
    dd_div,
    dd_mul,
    merge_shard_summaries,
    reduce_canonical_readings,
)
from cone_crush_align.crusher_wal_repo.service import DEFAULT_POLICY
from cone_crush_align.ore_pad_filter import build_scale_lock, filter_and_scale_readings
from cone_crush_align.quarry_batch_split import CrusherReading


class TestCrusherCanonicalRed(unittest.TestCase):
    def test_double_double_resists_catastrophic_cancellation(self) -> None:
        acc = DoubleDoubleAccumulator()
        acc.add(1e15)
        for _ in range(1000):
            acc.add(0.125)
        acc.add(-1e15)
        self.assertAlmostEqual(acc.to_float(), 125.0, places=9)

    def test_dd_mul_and_dd_div_high_precision(self) -> None:
        a = DoubleDouble(1.0, 1e-16)
        b = DoubleDouble(3.0, 0.0)
        prod = dd_mul(a, b)
        back = dd_div(prod, b)
        self.assertAlmostEqual(back.hi - 1.0 + back.lo, 1e-16, delta=1e-28)
        self.assertEqual(dd_div(a, DoubleDouble(0.0, 0.0)), DoubleDouble(0.0, 0.0))

    def test_key_ordered_reduction_is_permutation_invariant(self) -> None:
        lock = build_scale_lock(DEFAULT_POLICY)
        rows = [
            CrusherReading("CR-1", "S1", f"K{i:03d}", 1000 + i, 20.0 + i * 0.3, 400.0 + i * 2.1, 8.1 + i * 0.05, 910.0 + i * 4.0, 0.2 + 0.01 * i, 1.0 + (i % 3) * 0.5)
            for i in range(25)
        ]
        shuffled = list(rows)
        random.Random(77).shuffle(shuffled)

        f1 = filter_and_scale_readings(rows, lock)
        f2 = filter_and_scale_readings(shuffled, lock)
        s1 = reduce_canonical_readings(f1.scaled_readings, lock.policy_version, lock.scale_version)
        s2 = reduce_canonical_readings(f2.scaled_readings, lock.policy_version, lock.scale_version)
        self.assertEqual(s1.reduction_digest, s2.reduction_digest)
        self.assertEqual(s1.weight_dd, s2.weight_dd)
        self.assertEqual(s1.scaled_sum_dds, s2.scaled_sum_dds)

    def test_shard_split_and_merge_matches_monolithic_reduction(self) -> None:
        lock = build_scale_lock(DEFAULT_POLICY)
        rows = [
            CrusherReading("CR-1", f"SHARD-{i % 3}", f"K{i:03d}", 1000 + i, 21.0 + i * 0.2, 415.0 + i * 1.7, 8.4 + i * 0.04, 930.0 + i * 3.0, 0.5, 1.0)
            for i in range(21)
        ]
        mono_filt = filter_and_scale_readings(rows, lock)
        mono = reduce_canonical_readings(mono_filt.scaled_readings, lock.policy_version, lock.scale_version)

        shard_sums = []
        for sid in ("SHARD-2", "SHARD-0", "SHARD-1"):
            part = [r for r in rows if r.shard_id == sid]
            pf = filter_and_scale_readings(part, lock)
            shard_sums.append(reduce_canonical_readings(pf.scaled_readings, lock.policy_version, lock.scale_version, shard_id=sid))
        merged = merge_shard_summaries(shard_sums, lock.policy_version, lock.scale_version)
        self.assertEqual(mono.active_count, merged.active_count)
        self.assertAlmostEqual(mono.weight_dd.to_float(), merged.weight_dd.to_float(), places=13)
        for a, b in zip(mono.scaled_sum_dds, merged.scaled_sum_dds):
            self.assertAlmostEqual(a.to_float(), b.to_float(), places=13)

    def test_merge_rejects_mismatched_scale_or_policy_version(self) -> None:
        lock = build_scale_lock(DEFAULT_POLICY)
        rows = [CrusherReading("CR-1", "S1", "K1", 1000, 24.0, 420.0, 8.5, 950.0)]
        filt = filter_and_scale_readings(rows, lock)
        s1 = reduce_canonical_readings(filt.scaled_readings, "css-overload-v1", 1, shard_id="S1")
        s2 = reduce_canonical_readings(filt.scaled_readings, "css-overload-v1", 2, shard_id="S2")
        with self.assertRaises(ValueError):
            merge_shard_summaries([s1, s2], "css-overload-v1", 1)

    def test_vector_accumulator_merges_cleanly(self) -> None:
        v1 = DoubleDoubleVectorAccumulator(2)
        v2 = DoubleDoubleVectorAccumulator(2)
        v1.add_vector((1e12, 2.5), weight=1.0)
        v2.add_vector((-1e12, 3.5), weight=1.0)
        v1.merge(v2)
        out = v1.to_floats()
        self.assertAlmostEqual(out[0], 0.0, places=12)
        self.assertAlmostEqual(out[1], 6.0, places=12)
        self.assertEqual(dd_add(DoubleDouble(1.0, 0.0), DoubleDouble(2.0, 0.0)), DoubleDouble(3.0, 0.0))


if __name__ == "__main__":
    unittest.main()
