"""Deterministic dual-lane trial computation engine.

Both the in-service (active) version and the candidate version are computed through
the *same* deterministic pipeline already proven by the five-way parity verifier
(slice -> probe filter -> shard health -> double-double micro/full accumulation ->
finalize). The two lanes hold independent :class:`PolicyState` snapshots and
accumulator chains, so concurrent trials can never touch the in-service parameters.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Mapping, Sequence

from cone_crush_align.crusher_wal_repo.contracts import PolicyState
from cone_crush_align.liner_wear_accum.service import (
    accumulate_micro_batch,
    create_epoch_accumulator,
    finalize_epoch_update,
)
from cone_crush_align.ore_pad_filter.contracts import ProbeFilterConfig, ScaledReading
from cone_crush_align.ore_pad_filter.service import build_scale_lock, filter_and_scale_readings
from cone_crush_align.quarry_batch_split.contracts import CrusherReading, TimeWindowSpec
from cone_crush_align.quarry_batch_split.service import ingest_and_slice
from cone_crush_align.tramp_iron_gate.service import (
    evaluate_shard_health,
    verify_cross_batch_parity,
)

from .contracts import (
    BRANCH_ACTIVE,
    BRANCH_SHADOW,
    BranchResult,
    CandidateSpec,
    OverloadParams,
    ParamJump,
)

# Alarm threshold used when turning a policy state into the operator-facing
# overload parameter vector (kept stable across versions so jumps come from the
# learned parameters, not a moving alarm line).
DEFAULT_ALARM_THRESHOLD = 0.72


def derive_candidate_policy(base: PolicyState, spec: CandidateSpec) -> PolicyState:
    """Project a candidate spec onto an isolated policy state.

    The candidate starts from the active base state but carries its own learning
    rate / decay / EWMA alpha and a re-scaled feature variance lock. Weights and
    bias are seeded from the base so any later displacement is attributable to the
    candidate's own learning dynamics rather than a different starting point.
    """
    spec.validate()
    scaled_variances = tuple(
        max(spec.min_scale_floor ** 2, var * mult * mult)
        for var, mult in zip(base.feature_variances, spec.scale_multipliers)
    )
    return replace(
        base,
        policy_version=spec.candidate_version,
        learning_rate=spec.learning_rate,
        lr_decay=spec.lr_decay,
        ewma_alpha=spec.ewma_alpha,
        l2_penalty=spec.l2_penalty,
        max_grad_norm=spec.max_grad_norm,
        min_scale_floor=spec.min_scale_floor,
        feature_variances=scaled_variances,
    )


def overload_from_policy(policy: PolicyState, alarm_threshold: float = DEFAULT_ALARM_THRESHOLD) -> OverloadParams:
    """Extract the operator-visible overload parameter vector from a policy state."""
    lock = build_scale_lock(policy)
    return OverloadParams(
        policy_version=policy.policy_version,
        weights=policy.weights,
        bias=policy.bias,
        alarm_threshold=alarm_threshold,
        feature_scales=lock.feature_scales,
    )


def compute_param_jump(left: OverloadParams, right: OverloadParams) -> ParamJump:
    """Quantify the overload-parameter jump between two version vectors."""
    max_w = max((abs(a - b) for a, b in zip(left.weights, right.weights)), default=0.0)
    bias_d = abs(left.bias - right.bias)
    max_s = max((abs(a - b) for a, b in zip(left.feature_scales, right.feature_scales)), default=0.0)
    return ParamJump(
        max_weight_delta=max_w,
        bias_delta=bias_d,
        max_scale_delta=max_s,
        overall=max(max_w, bias_d, max_s),
    )


def run_branch(
    readings: Sequence[CrusherReading],
    policy: PolicyState,
    branch: str,
    batch_id: str,
    filter_cfg: ProbeFilterConfig | None = None,
    alarm_threshold: float = DEFAULT_ALARM_THRESHOLD,
) -> tuple[BranchResult, PolicyState, tuple[ScaledReading, ...]]:
    """Run one deterministic batch computation under an immutable policy snapshot.

    Returns the branch result, the *advanced* policy state (next revision), and the
    scaled readings used (so the caller can detect rare operating conditions). The
    passed-in policy is never mutated.
    """
    cfg = filter_cfg or ProbeFilterConfig()
    win_start = min((r.event_ts_ms for r in readings if not r.is_padded), default=0)
    win_end = max((r.event_ts_ms for r in readings if not r.is_padded), default=0)
    spec = TimeWindowSpec(batch_id=batch_id, window_start_ms=win_start, window_end_ms=win_end,
                          late_grace_ms=0, batch_size=max(1, len(readings) or 1), pad_to_multiple=False)
    sliced = ingest_and_slice(readings, spec)

    scale_lock = build_scale_lock(policy)
    slice_scaled: list[tuple[int, tuple[ScaledReading, ...]]] = []
    all_scaled: list[ScaledReading] = []
    for sl in sliced.slices:
        filt = filter_and_scale_readings(sl.readings, scale_lock, cfg)
        slice_scaled.append((sl.slice_index, filt.scaled_readings))
        all_scaled.extend(filt.scaled_readings)

    shard_health = evaluate_shard_health(all_scaled)
    multipliers = {sid: item.weight_multiplier for sid, item in shard_health.items()}

    micro_acc = create_epoch_accumulator(policy)
    for sl_idx, rows in slice_scaled:
        micro_acc = accumulate_micro_batch(micro_acc, rows, policy, sl_idx, multipliers).state
    micro_prop = finalize_epoch_update(micro_acc, policy)
    full_prop = finalize_epoch_update(
        accumulate_micro_batch(create_epoch_accumulator(policy), all_scaled, policy, 0, multipliers).state,
        policy,
    )
    parity = verify_cross_batch_parity(micro_prop, full_prop)
    parity_delta = max(parity.max_weight_delta, parity.max_scale_delta)

    if not micro_prop.has_update:
        advanced = replace(policy, revision=policy.revision + 1)
    else:
        advanced = PolicyState(
            policy_version=policy.policy_version,
            scale_version=policy.scale_version + 1,
            revision=policy.revision + 1,
            ewma_alpha=policy.ewma_alpha,
            learning_rate=micro_prop.next_lr,
            lr_decay=policy.lr_decay,
            l2_penalty=policy.l2_penalty,
            max_grad_norm=policy.max_grad_norm,
            min_scale_floor=policy.min_scale_floor,
            weights=micro_prop.new_weights,
            bias=micro_prop.new_bias,
            feature_means=micro_prop.new_means,
            feature_variances=micro_prop.new_variances,
        )

    result = BranchResult(
        branch=branch,
        policy_version=policy.policy_version,
        scale_version=policy.scale_version,
        base_revision=policy.revision,
        overload=overload_from_policy(advanced, alarm_threshold),
        active_count=micro_prop.active_count,
        mean_loss=micro_prop.mean_loss,
        grad_norm=micro_prop.grad_norm,
        clipped=micro_prop.clipped,
        parity_max_delta=parity_delta,
        next_revision=advanced.revision,
    )
    return result, advanced, tuple(all_scaled)


def run_dual_trial(
    readings: Sequence[CrusherReading],
    active_policy: PolicyState,
    candidate_policy: PolicyState,
    batch_id: str,
    filter_cfg: ProbeFilterConfig | None = None,
    alarm_threshold: float = DEFAULT_ALARM_THRESHOLD,
) -> dict[str, object]:
    """Compute active and shadow lanes independently over identical readings.

    The same raw batch feeds both lanes; each lane advances its own isolated state
    chain, guaranteeing the shadow computation cannot alter in-service parameters.
    """
    active_result, active_advanced, active_scaled = run_branch(
        readings, active_policy, BRANCH_ACTIVE, batch_id, filter_cfg, alarm_threshold
    )
    shadow_result, shadow_advanced, shadow_scaled = run_branch(
        readings, candidate_policy, BRANCH_SHADOW, batch_id, filter_cfg, alarm_threshold
    )
    jump = compute_param_jump(active_result.overload, shadow_result.overload)
    return {
        "active_result": active_result,
        "active_advanced": active_advanced,
        "active_scaled": active_scaled,
        "shadow_result": shadow_result,
        "shadow_advanced": shadow_advanced,
        "shadow_scaled": shadow_scaled,
        "jump": jump,
    }


def detect_rare_conditions(scaled_readings: Sequence[ScaledReading], thresholds: Mapping[str, float]) -> tuple[str, ...]:
    """Tag uncommon operating regimes present in a batch.

    Coverage of these tags drives the canary scheduler: waiting longer collects more
    rare regimes, switching earlier saves dual-compute resources.
    """
    tags: set[str] = set()
    active = [r for r in scaled_readings if r.is_active and not r.raw.is_padded]
    if not active:
        return tuple(sorted(tags))

    spike_z = float(thresholds.get("spike_z_threshold", 3.5))
    high_load_z = float(thresholds.get("high_load_z", 2.0))
    low_css = float(thresholds.get("low_css_mm", 12.0))
    high_feed_z = float(thresholds.get("high_feed_z", 2.0))

    for r in active:
        z_amps, z_hydro, z_feed = r.scaled_features[1], r.scaled_features[2], r.scaled_features[3]
        if abs(z_amps) >= spike_z or abs(z_hydro) >= spike_z:
            tags.add("tramp_iron_spike")
        if z_amps >= high_load_z:
            tags.add("sustained_high_load")
        if r.raw.css_mm <= low_css:
            tags.add("tight_css_setting")
        if z_feed >= high_feed_z:
            tags.add("feed_surge")
        if r.overload_label >= float(thresholds.get("high_label", 0.7)):
            tags.add("high_overload_label")
    return tuple(sorted(tags))


def inject_rare_regimes(
    readings: Sequence[CrusherReading],
    seed: int = 0,
    spike_every: int = 17,
    tight_css_every: int = 23,
) -> list[CrusherReading]:
    """Deterministically inject tramp-iron spikes, feed surges, and tight-CSS settings.

    Real rare regimes arrive infrequently; tests and the demo use this helper to
    compress the waiting time so the canary scheduler can accumulate rare-condition
    coverage without thousands of batches.
    """
    import random as _random

    rng = _random.Random(seed)
    out: list[CrusherReading] = []
    for idx, r in enumerate(readings):
        if idx % spike_every == 0:
            out.append(replace(
                r,
                motor_amps=r.motor_amps + rng.uniform(320.0, 420.0),
                hydro_mpa=min(35.0, r.hydro_mpa + rng.uniform(4.0, 7.0)),
                feed_tph=r.feed_tph + rng.uniform(300.0, 600.0),
                overload_label=min(1.0, r.overload_label + 0.3),
            ))
        elif idx % tight_css_every == 0:
            out.append(replace(r, css_mm=min(r.css_mm, 9.0 + rng.uniform(0.0, 2.0))))
        else:
            out.append(r)
    return out
