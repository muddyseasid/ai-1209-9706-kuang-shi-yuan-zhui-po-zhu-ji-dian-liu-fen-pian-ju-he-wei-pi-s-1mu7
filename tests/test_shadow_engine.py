from __future__ import annotations

import unittest
from dataclasses import replace

from cone_crush_align.crusher_wal_repo.service import DEFAULT_POLICY
from cone_crush_align.crush_parity_cli import generate_synthetic_crusher_readings
from cone_crush_align.ore_pad_filter.service import build_scale_lock
from cone_crush_align.shadow_trial.contracts import (
    BRANCH_ACTIVE,
    BRANCH_SHADOW,
    CandidateSpec,
)
from cone_crush_align.shadow_trial.engine import (
    compute_param_jump,
    derive_candidate_policy,
    detect_rare_conditions,
    overload_from_policy,
    run_branch,
    run_dual_trial,
)


def _candidate(**overrides) -> CandidateSpec:
    base = dict(
        candidate_version="css-overload-v2",
        base_version=DEFAULT_POLICY.policy_version,
        learning_rate=0.03,
        lr_decay=0.99,
        ewma_alpha=0.2,
        l2_penalty=0.005,
        max_grad_norm=2.5,
        min_scale_floor=1e-6,
        scale_multipliers=(1.1, 1.0, 1.0, 1.0),
    )
    base.update(overrides)
    return CandidateSpec(**base)


class TestCandidateDerivation(unittest.TestCase):
    def test_candidate_is_isolated_and_carries_own_hyperparameters(self) -> None:
        spec = _candidate()
        candidate = derive_candidate_policy(DEFAULT_POLICY, spec)
        self.assertEqual(candidate.policy_version, "css-overload-v2")
        self.assertEqual(candidate.learning_rate, 0.03)
        self.assertEqual(candidate.ewma_alpha, 0.2)
        # Scale multiplier 1.1 on feature 0 widens its variance lock by 1.21x.
        self.assertAlmostEqual(
            candidate.feature_variances[0], DEFAULT_POLICY.feature_variances[0] * 1.21, places=9
        )
        # Weights/bias are seeded from the base, not reset.
        self.assertEqual(candidate.weights, DEFAULT_POLICY.weights)
        self.assertEqual(candidate.bias, DEFAULT_POLICY.bias)
        # The original active policy is never mutated.
        self.assertEqual(DEFAULT_POLICY.learning_rate, 0.08)
        self.assertEqual(DEFAULT_POLICY.policy_version, "css-overload-v1")

    def test_invalid_spec_rejected(self) -> None:
        with self.assertRaises(ValueError):
            _candidate(candidate_version=DEFAULT_POLICY.policy_version).validate()
        with self.assertRaises(ValueError):
            _candidate(learning_rate=-0.1).validate()
        with self.assertRaises(ValueError):
            _candidate(scale_multipliers=(1.0, 1.0)).validate()


class TestDualTrialEngine(unittest.TestCase):
    def setUp(self) -> None:
        self.readings = generate_synthetic_crusher_readings(200, seed=11)

    def test_dual_run_advances_two_independent_chains(self) -> None:
        spec = _candidate()
        candidate = derive_candidate_policy(DEFAULT_POLICY, spec)
        out = run_dual_trial(self.readings, DEFAULT_POLICY, candidate, "B1")
        active = out["active_result"]
        shadow = out["shadow_result"]
        self.assertEqual(active.branch, BRANCH_ACTIVE)
        self.assertEqual(shadow.branch, BRANCH_SHADOW)
        self.assertEqual(active.policy_version, "css-overload-v1")
        self.assertEqual(shadow.policy_version, "css-overload-v2")
        # Each lane advances its own revision; active input state stays untouched.
        self.assertEqual(active.next_revision, DEFAULT_POLICY.revision + 1)
        self.assertEqual(shadow.next_revision, candidate.revision + 1)
        self.assertEqual(DEFAULT_POLICY.revision, 1)

    def test_chained_batches_diverge_between_versions(self) -> None:
        spec = _candidate()
        candidate = derive_candidate_policy(DEFAULT_POLICY, spec)
        active_head, shadow_head = DEFAULT_POLICY, candidate
        for i in range(4):
            batch = generate_synthetic_crusher_readings(120, seed=20 + i)
            out = run_dual_trial(batch, active_head, shadow_head, f"B{i}")
            active_head = out["active_advanced"]
            shadow_head = out["shadow_advanced"]
        # Different learning dynamics must produce distinct overload vectors.
        jump = compute_param_jump(
            overload_from_policy(active_head), overload_from_policy(shadow_head)
        )
        self.assertGreater(jump.overall, 0.0)

    def test_same_version_same_payload_is_order_and_slice_invariant(self) -> None:
        """Whole-batch consistency guarantee: identical readings under one version
        converge to the same overload parameters regardless of slice/order. This is
        the property that keeps reordered/split *submissions of one batch* aligned;
        cross-batch steps are deliberately separate gradient steps."""
        import random

        from cone_crush_align.quarry_batch_split.service import ingest_and_slice
        from cone_crush_align.quarry_batch_split.contracts import TimeWindowSpec
        from cone_crush_align.ore_pad_filter.service import build_scale_lock, filter_and_scale_readings
        from cone_crush_align.liner_wear_accum.service import (
            accumulate_micro_batch, create_epoch_accumulator, finalize_epoch_update,
        )

        spec = _candidate(scale_multipliers=(1.0, 1.0, 1.0, 1.0))
        policy = derive_candidate_policy(DEFAULT_POLICY, spec)
        whole_result, whole_head, _ = run_branch(self.readings, policy, BRANCH_SHADOW, "whole")

        # Re-run the SAME payload through explicit micro-batch slicing and confirm
        # the within-batch accumulator equals the single-pass result (five-way parity
        # guarantee reused by the shadow lane).
        win_start = min(r.event_ts_ms for r in self.readings)
        win_end = max(r.event_ts_ms for r in self.readings)
        sliced = ingest_and_slice(
            self.readings,
            TimeWindowSpec("micro", win_start, win_end, late_grace_ms=0, batch_size=13, pad_to_multiple=False),
        )
        lock = build_scale_lock(policy)
        acc = create_epoch_accumulator(policy)
        for sl in sliced.slices:
            filt = filter_and_scale_readings(sl.readings, lock)
            acc = accumulate_micro_batch(acc, filt.scaled_readings, policy, sl.slice_index).state
        micro_prop = finalize_epoch_update(acc, policy)
        for a, b in zip(whole_head.weights, micro_prop.new_weights):
            self.assertAlmostEqual(a, b, places=12)
        self.assertAlmostEqual(whole_head.bias, micro_prop.new_bias, places=12)

        # Shuffled ingestion of the same batch stays canonical (deterministic sort).
        shuffled = list(self.readings)
        random.Random(123).shuffle(shuffled)
        shuffled_result, shuffled_head, _ = run_branch(shuffled, policy, BRANCH_SHADOW, "shuffled")
        for a, b in zip(whole_head.weights, shuffled_head.weights):
            self.assertAlmostEqual(a, b, places=12)
        for a, b in zip(whole_head.feature_means, shuffled_head.feature_means):
            self.assertAlmostEqual(a, b, places=9)

    def test_cross_batch_steps_are_distinct_but_each_deterministic(self) -> None:
        """Chained batches intentionally advance parameters; replaying the same
        sequence reproduces the identical chain (determinism for re-run/recovery)."""
        spec = _candidate()
        policy_a = derive_candidate_policy(DEFAULT_POLICY, spec)
        policy_b = derive_candidate_policy(DEFAULT_POLICY, spec)
        batches = [generate_synthetic_crusher_readings(80, seed=k) for k in range(4)]
        for batch in batches:
            _, policy_a, _ = run_branch(batch, policy_a, BRANCH_SHADOW, "x")
        for batch in batches:
            _, policy_b, _ = run_branch(batch, policy_b, BRANCH_SHADOW, "x")
        self.assertEqual(policy_a.weights, policy_b.weights)
        self.assertEqual(policy_a.feature_means, policy_b.feature_means)

    def test_rare_condition_detection(self) -> None:
        spec = _candidate()
        candidate = derive_candidate_policy(DEFAULT_POLICY, spec)
        _, _, scaled = run_branch(self.readings, candidate, BRANCH_SHADOW, "B1")
        tags = detect_rare_conditions(
            scaled,
            {"spike_z_threshold": 3.5, "high_load_z": 2.0, "low_css_mm": 12.0,
             "high_feed_z": 2.0, "high_label": 0.7},
        )
        self.assertIsInstance(tags, tuple)
        self.assertEqual(tags, tuple(sorted(tags)))

    def test_jump_reflects_feed_scale_change(self) -> None:
        narrow = overload_from_policy(DEFAULT_POLICY)
        wide_policy = replace(
            DEFAULT_POLICY,
            feature_variances=tuple(v * 4.0 for v in DEFAULT_POLICY.feature_variances),
        )
        wide = overload_from_policy(wide_policy)
        jump = compute_param_jump(narrow, wide)
        # Doubling every standard deviation (sqrt(4)) must show a measurable scale jump.
        self.assertGreater(jump.max_scale_delta, 0.0)
        self.assertEqual(jump.overall, max(jump.max_weight_delta, jump.bias_delta, jump.max_scale_delta))


if __name__ == "__main__":
    unittest.main()
