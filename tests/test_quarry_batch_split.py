from __future__ import annotations

import unittest

from cone_crush_align.quarry_batch_split import (
    CrusherReading,
    TimeWindowSpec,
    compute_batch_digest,
    ingest_and_slice,
    parse_readings,
    partition_by_shard,
)


class TestQuarryBatchSplit(unittest.TestCase):
    def _row(self, key: str, ts: int, shard: str = "PIT-01") -> dict[str, object]:
        return {
            "crusher_id": "CR-01",
            "shard_id": shard,
            "sample_key": key,
            "event_ts_ms": ts,
            "css_mm": 22.5,
            "motor_amps": 415.0,
            "hydro_mpa": 8.6,
            "feed_tph": 960.0,
            "overload_label": 0.4,
            "sample_weight": 1.0,
        }

    def test_future_window_leakage_is_blocked(self) -> None:
        spec = TimeWindowSpec("b-win", window_start_ms=10_000, window_end_ms=20_000, late_grace_ms=1000, batch_size=4)
        rows = [self._row("K1", 15_000), self._row("K2", 20_001), self._row("K3", 20_000)]
        res = ingest_and_slice(rows, spec)
        self.assertEqual(len(res.accepted_readings), 2)
        self.assertEqual([r.sample_key for r in res.rejected_future], ["K2"])

    def test_expired_late_sample_is_rejected_beyond_grace(self) -> None:
        spec = TimeWindowSpec("b-late", window_start_ms=10_000, window_end_ms=20_000, late_grace_ms=500, batch_size=4)
        rows = [self._row("K1", 9_500), self._row("K2", 9_499)]
        res = ingest_and_slice(rows, spec)
        self.assertEqual([r.sample_key for r in res.accepted_readings], ["K1"])
        self.assertEqual([r.sample_key for r in res.rejected_expired], ["K2"])

    def test_padding_slots_fill_partial_tail_slice(self) -> None:
        spec = TimeWindowSpec("b-pad", window_start_ms=1000, window_end_ms=5000, batch_size=4, pad_to_multiple=True)
        rows = [self._row(f"K{i}", 2000 + i) for i in range(5)]
        res = ingest_and_slice(rows, spec)
        self.assertEqual(len(res.slices), 2)
        self.assertEqual(res.slices[0].active_slots, 4)
        self.assertEqual(res.slices[0].padded_slots, 0)
        self.assertEqual(res.slices[1].active_slots, 1)
        self.assertEqual(res.slices[1].padded_slots, 3)
        self.assertEqual(res.padded_slots, 3)

    def test_duplicate_shard_sample_key_is_dropped(self) -> None:
        spec = TimeWindowSpec("b-dup", window_start_ms=1000, window_end_ms=5000, batch_size=4)
        rows = [self._row("K1", 2000, "S1"), self._row("K1", 2100, "S1"), self._row("K1", 2100, "S2")]
        res = ingest_and_slice(rows, spec)
        self.assertEqual(len(res.accepted_readings), 2)
        self.assertEqual(len(res.rejected_duplicate), 1)

    def test_batch_digest_is_permutation_invariant(self) -> None:
        r1 = CrusherReading("CR-1", "S1", "A", 1000, 22.0, 410.0, 8.2, 900.0)
        r2 = CrusherReading("CR-1", "S2", "B", 1200, 24.0, 430.0, 8.8, 980.0)
        d_fwd = compute_batch_digest("b1", 1000, 2000, [r1, r2])
        d_rev = compute_batch_digest("b1", 1000, 2000, [r2, r1])
        self.assertEqual(d_fwd, d_rev)

    def test_partition_by_shard_and_parse_validation(self) -> None:
        rows = parse_readings([self._row("K2", 1200, "S2"), self._row("K1", 1100, "S1"), self._row("K0", 1000, "S2")])
        parts = partition_by_shard(rows)
        self.assertEqual(list(parts.keys()), ["S1", "S2"])
        self.assertEqual([r.sample_key for r in parts["S2"]], ["K0", "K2"])
        with self.assertRaises(ValueError):
            parse_readings([{"crusher_id": "CR-1"}])


if __name__ == "__main__":
    unittest.main()
