from __future__ import annotations

import unittest

from cone_crush_align.crusher_wal_repo.service import DEFAULT_POLICY
from cone_crush_align.liner_wear_accum import ModelUpdateProposal
from cone_crush_align.ore_pad_filter import build_scale_lock, filter_and_scale_readings
from cone_crush_align.quarry_batch_split import CrusherReading
from cone_crush_align.tramp_iron_gate import (
    GateThresholds,
    evaluate_commit_gate,
    evaluate_shard_health,
    verify_cross_batch_parity,
)


class TestTrampIronGate(unittest.TestCase):
    def _proposal(self, policy=DEFAULT_POLICY, w0: float = 0.36) -> ModelUpdateProposal:
        return ModelUpdateProposal(
            policy_version=policy.policy_version,
            scale_version=policy.scale_version,
            base_revision=policy.revision,
            has_update=True,
            active_count=10,
            applied_weight=10.0,
            mean_loss=0.05,
            grad_norm=0.1,
            clipped=False,
            new_weights=(w0, 0.45, 0.15, 0.05),
            new_bias=-0.2,
            new_means=policy.feature_means,
            new_variances=policy.feature_variances,
            next_lr=policy.learning_rate,
        )

    def test_outlier_shard_quarantined_while_tramp_iron_surge_downweighted(self) -> None:
        lock = build_scale_lock(DEFAULT_POLICY)
        rows = [
            CrusherReading("CR-1", "S-NORM", "N1", 1000, 24.0, 420.0, 8.5, 950.0),
            CrusherReading("CR-1", "S-TRAMP", "T1", 1001, 24.0, 900.0, 13.5, 950.0),
            CrusherReading("CR-1", "S-CORRUPT", "C1", 1002, -999.0, 420.0, 8.5, 950.0),
            CrusherReading("CR-1", "S-CORRUPT", "C2", 1003, 24.0, float("nan"), 8.5, 950.0),
        ]
        filt = filter_and_scale_readings(rows, lock)
        health = evaluate_shard_health(filt.scaled_readings, GateThresholds(spike_z_threshold=3.5, min_downweight=0.2))
        self.assertEqual(health["S-NORM"].disposition, "ACCEPTED")
        self.assertEqual(health["S-NORM"].weight_multiplier, 1.0)
        self.assertEqual(health["S-TRAMP"].disposition, "DOWNWEIGHTED")
        self.assertGreaterEqual(health["S-TRAMP"].weight_multiplier, 0.2)
        self.assertLess(health["S-TRAMP"].weight_multiplier, 1.0)
        self.assertEqual(health["S-CORRUPT"].disposition, "QUARANTINED")
        self.assertEqual(health["S-CORRUPT"].weight_multiplier, 0.0)

    def test_cross_batch_parity_detects_drift_and_quarantines_breach(self) -> None:
        base = self._proposal()
        same = self._proposal()
        drifted = self._proposal(w0=0.36 + 5e-4)
        self.assertTrue(verify_cross_batch_parity(base, same).passed)
        bad = verify_cross_batch_parity(base, drifted, GateThresholds(quarantine_parity_tol=1e-5))
        self.assertFalse(bad.passed)
        self.assertTrue(bad.quarantined)

    def test_stale_version_or_frozen_batch_blocked_as_frozen_stale(self) -> None:
        prop = self._proposal()
        parity = verify_cross_batch_parity(prop, prop)
        stale_policy = type(DEFAULT_POLICY)(**{**DEFAULT_POLICY.__dict__, "revision": 3, "scale_version": 2})

        dec_stale = evaluate_commit_gate("b1", prop, {}, parity, stale_policy, is_batch_frozen=False)
        self.assertEqual(dec_stale.status, "FROZEN_STALE")
        self.assertFalse(dec_stale.allow_commit)

        dec_frozen = evaluate_commit_gate("b1", prop, {}, parity, DEFAULT_POLICY, is_batch_frozen=True)
        self.assertEqual(dec_frozen.status, "FROZEN_STALE")
        self.assertFalse(dec_frozen.allow_commit)

    def test_all_shards_quarantined_blocks_commit(self) -> None:
        lock = build_scale_lock(DEFAULT_POLICY)
        bad_rows = [CrusherReading("CR-1", "S-BAD", "B1", 1000, -999.0, 420.0, 8.5, 950.0)]
        filt = filter_and_scale_readings(bad_rows, lock)
        health = evaluate_shard_health(filt.scaled_readings)
        prop = self._proposal()
        parity = verify_cross_batch_parity(prop, prop)
        dec = evaluate_commit_gate("b-bad", prop, health, parity, DEFAULT_POLICY)
        self.assertEqual(dec.status, "QUARANTINED")
        self.assertFalse(dec.allow_commit)
        self.assertEqual(dec.quarantined_shards, ("S-BAD",))

    def test_downweighted_batch_still_allows_commit_with_status(self) -> None:
        lock = build_scale_lock(DEFAULT_POLICY)
        rows = [
            CrusherReading("CR-1", "S-TRAMP", "T1", 1000, 24.0, 880.0, 12.0, 950.0),
            CrusherReading("CR-1", "S-NORM", "N1", 1001, 24.0, 420.0, 8.5, 950.0),
        ]
        filt = filter_and_scale_readings(rows, lock)
        health = evaluate_shard_health(filt.scaled_readings)
        prop = self._proposal()
        parity = verify_cross_batch_parity(prop, prop)
        dec = evaluate_commit_gate("b-tramp", prop, health, parity, DEFAULT_POLICY)
        self.assertEqual(dec.status, "DOWNWEIGHTED")
        self.assertTrue(dec.allow_commit)
        self.assertEqual(dec.downweighted_shards, ("S-TRAMP",))

    def test_expected_revision_mismatch_blocks_commit(self) -> None:
        prop = self._proposal()
        parity = verify_cross_batch_parity(prop, prop)
        dec = evaluate_commit_gate("b1", prop, {}, parity, DEFAULT_POLICY, expected_revision=99)
        self.assertEqual(dec.status, "FROZEN_STALE")
        self.assertFalse(dec.allow_commit)


if __name__ == "__main__":
    unittest.main()
