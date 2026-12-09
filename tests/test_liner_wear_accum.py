from __future__ import annotations

import unittest

from cone_crush_align.crusher_wal_repo.service import DEFAULT_POLICY
from cone_crush_align.liner_wear_accum import (
    accumulate_micro_batch,
    create_epoch_accumulator,
    finalize_epoch_update,
    merge_epoch_accumulators,
    predict_overload_score,
)
from cone_crush_align.ore_pad_filter import build_scale_lock, filter_and_scale_readings
from cone_crush_align.quarry_batch_split import CrusherReading


class TestLinerWearAccum(unittest.TestCase):
    def _sample_rows(self, n: int = 12) -> list[CrusherReading]:
        return [
            CrusherReading(
                crusher_id="CR-01",
                shard_id=f"S-{i % 3}",
                sample_key=f"K{i:03d}",
                event_ts_ms=1000 + i,
                css_mm=20.0 + (i % 5) * 1.4,
                motor_amps=395.0 + i * 7.5,
                hydro_mpa=8.0 + i * 0.15,
                feed_tph=910.0 + i * 11.0,
                overload_label=0.2 + 0.05 * (i % 10),
                sample_weight=1.0 + 0.5 * (i % 2),
            )
            for i in range(n)
        ]

    def test_micro_batch_matches_full_batch_gradient_and_ewma_update(self) -> None:
        policy = DEFAULT_POLICY
        lock = build_scale_lock(policy)
        rows = self._sample_rows(15)

        full_filt = filter_and_scale_readings(rows, lock)
        full_acc = accumulate_micro_batch(create_epoch_accumulator(policy), full_filt.scaled_readings, policy).state
        full_prop = finalize_epoch_update(full_acc, policy)

        micro_acc = create_epoch_accumulator(policy)
        for i in range(0, len(rows), 4):
            sl_filt = filter_and_scale_readings(rows[i : i + 4], lock)
            micro_acc = accumulate_micro_batch(micro_acc, sl_filt.scaled_readings, policy, slice_index=i).state
        micro_prop = finalize_epoch_update(micro_acc, policy)

        for a, b in zip(full_prop.new_weights, micro_prop.new_weights):
            self.assertAlmostEqual(a, b, places=13)
        self.assertAlmostEqual(full_prop.new_bias, micro_prop.new_bias, places=13)
        for a, b in zip(full_prop.new_means, micro_prop.new_means):
            self.assertAlmostEqual(a, b, places=13)
        for a, b in zip(full_prop.new_variances, micro_prop.new_variances):
            self.assertAlmostEqual(a, b, places=13)

    def test_all_padding_batch_produces_zero_weight_delta(self) -> None:
        policy = DEFAULT_POLICY
        lock = build_scale_lock(policy)
        pads = [
            CrusherReading("PAD", "PAD", f"P{i}", 1000, -999.0, -999.0, -999.0, -999.0, 1.0, 0.0, True)
            for i in range(6)
        ]
        filt = filter_and_scale_readings(pads, lock)
        acc = accumulate_micro_batch(create_epoch_accumulator(policy), filt.scaled_readings, policy).state
        prop = finalize_epoch_update(acc, policy)
        self.assertFalse(prop.has_update)
        self.assertEqual(prop.new_weights, policy.weights)
        self.assertEqual(prop.new_bias, policy.bias)
        self.assertEqual(prop.new_means, policy.feature_means)

    def test_gradient_clipping_caps_extreme_step(self) -> None:
        tight_policy = type(DEFAULT_POLICY)(**{**DEFAULT_POLICY.__dict__, "max_grad_norm": 0.25, "learning_rate": 0.5})
        lock = build_scale_lock(tight_policy)
        extreme = [
            CrusherReading("CR-1", "S1", "E1", 1000, 120.0, 1600.0, 28.0, 4200.0, overload_label=0.0, sample_weight=1.0)
        ]
        filt = filter_and_scale_readings(extreme, lock)
        acc = accumulate_micro_batch(create_epoch_accumulator(tight_policy), filt.scaled_readings, tight_policy).state
        prop = finalize_epoch_update(acc, tight_policy)
        self.assertTrue(prop.clipped)
        step_sq = sum((nw - ow) ** 2 for nw, ow in zip(prop.new_weights, tight_policy.weights)) + (
            prop.new_bias - tight_policy.bias
        ) ** 2
        self.assertAlmostEqual(step_sq ** 0.5, tight_policy.learning_rate * tight_policy.max_grad_norm, places=12)

    def test_ewma_scale_lock_updates_only_at_finalize_and_tracks_decay(self) -> None:
        policy = DEFAULT_POLICY
        lock = build_scale_lock(policy)
        rows = self._sample_rows(6)
        filt = filter_and_scale_readings(rows, lock)
        res1 = accumulate_micro_batch(create_epoch_accumulator(policy), filt.scaled_readings[:3], policy)
        self.assertEqual(res1.state.scale_version, policy.scale_version)
        res2 = accumulate_micro_batch(res1.state, filt.scaled_readings[3:], policy)
        prop = finalize_epoch_update(res2.state, policy)
        self.assertAlmostEqual(prop.next_lr, policy.learning_rate * policy.lr_decay, places=15)
        self.assertNotEqual(prop.new_means, policy.feature_means)

    def test_shard_merge_matches_monolithic_epoch_update(self) -> None:
        policy = DEFAULT_POLICY
        lock = build_scale_lock(policy)
        rows = self._sample_rows(12)
        shard_states = []
        for sid in ("S-0", "S-1", "S-2"):
            part = [r for r in rows if r.shard_id == sid]
            pf = filter_and_scale_readings(part, lock)
            shard_states.append(accumulate_micro_batch(create_epoch_accumulator(policy), pf.scaled_readings, policy).state)
        merged = merge_epoch_accumulators(shard_states, policy)
        prop_sharded = finalize_epoch_update(merged, policy)

        full_f = filter_and_scale_readings(rows, lock)
        prop_full = finalize_epoch_update(
            accumulate_micro_batch(create_epoch_accumulator(policy), full_f.scaled_readings, policy).state,
            policy,
        )
        for a, b in zip(prop_sharded.new_weights, prop_full.new_weights):
            self.assertAlmostEqual(a, b, places=13)

    def test_stale_policy_binding_rejected_and_predict_score(self) -> None:
        acc = create_epoch_accumulator(DEFAULT_POLICY)
        next_policy = type(DEFAULT_POLICY)(**{**DEFAULT_POLICY.__dict__, "revision": 2})
        with self.assertRaises(ValueError):
            finalize_epoch_update(acc, next_policy)
        score = predict_overload_score((1.0, 0.0, 0.0, 0.0), DEFAULT_POLICY.weights, DEFAULT_POLICY.bias)
        self.assertAlmostEqual(score, DEFAULT_POLICY.weights[0] + DEFAULT_POLICY.bias, places=12)


if __name__ == "__main__":
    unittest.main()
