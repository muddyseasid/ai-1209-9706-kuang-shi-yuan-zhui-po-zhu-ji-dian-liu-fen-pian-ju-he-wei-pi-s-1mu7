from __future__ import annotations

import math
from typing import Mapping, Sequence

from cone_crush_align.crusher_canonical_red.contracts import DoubleDouble
from cone_crush_align.crusher_canonical_red.service import (
    dd_add,
    dd_div,
    dd_mul,
    dd_sub,
    two_prod,
)
from cone_crush_align.crusher_wal_repo.contracts import PolicyState
from cone_crush_align.ore_pad_filter.contracts import ScaledReading

from .contracts import EpochAccumState, MicroBatchAccumResult, ModelUpdateProposal

ZERO_DD = DoubleDouble(0.0, 0.0)


def predict_overload_score(scaled_features: Sequence[float], weights: Sequence[float], bias: float) -> float:
    """Compute linear overload score from locked scaled crusher features."""
    return math.fsum(w * x for w, x in zip(weights, scaled_features)) + bias


def create_epoch_accumulator(policy: PolicyState) -> EpochAccumState:
    """Create an empty epoch accumulator bound to an immutable policy/scale snapshot."""
    z4 = (ZERO_DD, ZERO_DD, ZERO_DD, ZERO_DD)
    return EpochAccumState(
        policy_version=policy.policy_version,
        scale_version=policy.scale_version,
        base_revision=policy.revision,
        active_count=0,
        total_weight_dd=ZERO_DD,
        grad_w_dds=z4,
        grad_b_dd=ZERO_DD,
        loss_sum_dd=ZERO_DD,
        raw_mean_dds=z4,
        raw_m2_dds=z4,
    )


def _validate_policy_binding(state: EpochAccumState, policy: PolicyState) -> None:
    if (
        state.policy_version != policy.policy_version
        or state.scale_version != policy.scale_version
        or state.base_revision != policy.revision
    ):
        raise ValueError(
            "accumulator snapshot mismatch with active policy state: "
            f"({state.policy_version}, {state.scale_version}, {state.base_revision}) != "
            f"({policy.policy_version}, {policy.scale_version}, {policy.revision})"
        )


def _merge_moments(
    wa: DoubleDouble, mean_a: DoubleDouble, m2_a: DoubleDouble,
    wb: DoubleDouble, mean_b: DoubleDouble, m2_b: DoubleDouble,
) -> tuple[DoubleDouble, DoubleDouble]:
    w_tot = dd_add(wa, wb)
    if w_tot.to_float() <= 0.0:
        return ZERO_DD, ZERO_DD
    if wa.to_float() <= 0.0:
        return mean_b, m2_b
    if wb.to_float() <= 0.0:
        return mean_a, m2_a
    delta = dd_sub(mean_b, mean_a)
    mean_new = dd_add(mean_a, dd_div(dd_mul(delta, wb), w_tot))
    m2_cross = dd_mul(dd_mul(delta, delta), dd_div(dd_mul(wa, wb), w_tot))
    return mean_new, dd_add(dd_add(m2_a, m2_b), m2_cross)


def merge_epoch_accumulators(states: Sequence[EpochAccumState], policy: PolicyState) -> EpochAccumState:
    """Merge independent shard or micro-batch accumulators under the same lock."""
    merged = create_epoch_accumulator(policy)
    for item in states:
        _validate_policy_binding(item, policy)
        if item.active_count == 0 or item.total_weight_dd.to_float() <= 0.0:
            continue
        pairs = [
            _merge_moments(merged.total_weight_dd, merged.raw_mean_dds[i], merged.raw_m2_dds[i],
                           item.total_weight_dd, item.raw_mean_dds[i], item.raw_m2_dds[i])
            for i in range(4)
        ]
        merged = EpochAccumState(
            policy_version=policy.policy_version,
            scale_version=policy.scale_version,
            base_revision=policy.revision,
            active_count=merged.active_count + item.active_count,
            total_weight_dd=dd_add(merged.total_weight_dd, item.total_weight_dd),
            grad_w_dds=tuple(dd_add(a, b) for a, b in zip(merged.grad_w_dds, item.grad_w_dds)),
            grad_b_dd=dd_add(merged.grad_b_dd, item.grad_b_dd),
            loss_sum_dd=dd_add(merged.loss_sum_dd, item.loss_sum_dd),
            raw_mean_dds=tuple(p[0] for p in pairs),
            raw_m2_dds=tuple(p[1] for p in pairs),
        )
    return merged


def accumulate_micro_batch(
    state: EpochAccumState,
    scaled_readings: Sequence[ScaledReading],
    policy: PolicyState,
    slice_index: int = 0,
    shard_weight_multipliers: Mapping[str, float] | None = None,
) -> MicroBatchAccumResult:
    """Fold one micro-batch into unnormalized double-double gradients under locked scales."""
    _validate_policy_binding(state, policy)
    active = [r for r in scaled_readings if r.is_active and r.effective_weight > 0.0 and not r.raw.is_padded]
    active.sort(key=lambda r: r.raw.canonical_order_key())

    slice_w_dd = ZERO_DD
    slice_gw = [ZERO_DD, ZERO_DD, ZERO_DD, ZERO_DD]
    slice_gb = ZERO_DD
    slice_loss = ZERO_DD
    slice_means = [ZERO_DD, ZERO_DD, ZERO_DD, ZERO_DD]
    slice_m2s = [ZERO_DD, ZERO_DD, ZERO_DD, ZERO_DD]
    used_count = 0

    for r in active:
        mult = float(shard_weight_multipliers.get(r.raw.shard_id, 1.0)) if shard_weight_multipliers is not None else 1.0
        if mult <= 0.0:
            continue
        wh, wl = two_prod(r.effective_weight, mult)
        w_dd = DoubleDouble(wh, wl)
        w_eff = w_dd.to_float()
        if w_eff <= 0.0:
            continue
        used_count += 1

        err = predict_overload_score(r.scaled_features, policy.weights, policy.bias) - r.overload_label
        err_wh, err_wl = two_prod(w_eff, err)
        err_w_dd = DoubleDouble(err_wh, err_wl)
        for idx in range(4):
            gh, gl = two_prod(err_w_dd.to_float(), r.scaled_features[idx])
            slice_gw[idx] = dd_add(slice_gw[idx], DoubleDouble(gh, gl))
        slice_gb = dd_add(slice_gb, err_w_dd)
        lh, ll = two_prod(0.5 * w_eff, err * err)
        slice_loss = dd_add(slice_loss, DoubleDouble(lh, ll))

        raw_vals = (r.raw.css_mm, r.raw.motor_amps, r.raw.hydro_mpa, r.raw.feed_tph)
        for idx in range(4):
            slice_means[idx], slice_m2s[idx] = _merge_moments(
                slice_w_dd, slice_means[idx], slice_m2s[idx], w_dd, DoubleDouble(raw_vals[idx], 0.0), ZERO_DD
            )
        slice_w_dd = dd_add(slice_w_dd, w_dd)

    slice_state = EpochAccumState(
        policy.policy_version, policy.scale_version, policy.revision, used_count,
        slice_w_dd, tuple(slice_gw), slice_gb, slice_loss, tuple(slice_means), tuple(slice_m2s),
    )
    next_state = merge_epoch_accumulators((state, slice_state), policy)
    sw = slice_w_dd.to_float()
    return MicroBatchAccumResult(slice_index, used_count, sw, (slice_loss.to_float() / sw) if sw > 0.0 else 0.0, next_state)


def finalize_epoch_update(state: EpochAccumState, policy: PolicyState) -> ModelUpdateProposal:
    """Normalize epoch gradients once, clip L2 norm, step weights, and advance EWMA scale lock."""
    _validate_policy_binding(state, policy)
    total_w = state.total_weight_dd.to_float()
    if state.active_count == 0 or total_w <= 0.0:
        return ModelUpdateProposal(
            policy.policy_version, policy.scale_version, policy.revision, False, 0, 0.0, 0.0, 0.0, False,
            policy.weights, policy.bias, policy.feature_means, policy.feature_variances, policy.learning_rate,
        )

    avg_gw = [dd_div(g_dd, state.total_weight_dd).to_float() + policy.l2_penalty * w for g_dd, w in zip(state.grad_w_dds, policy.weights)]
    avg_gb = dd_div(state.grad_b_dd, state.total_weight_dd).to_float()
    grad_norm = math.sqrt(math.fsum(g * g for g in avg_gw) + avg_gb * avg_gb)
    clipped = grad_norm > policy.max_grad_norm and grad_norm > 0.0
    scale_clip = (policy.max_grad_norm / grad_norm) if clipped else 1.0

    new_weights = tuple(w - policy.learning_rate * scale_clip * g for w, g in zip(policy.weights, avg_gw))
    new_bias = policy.bias - policy.learning_rate * scale_clip * avg_gb
    next_lr = policy.learning_rate * policy.lr_decay

    alpha = policy.ewma_alpha
    var_floor = policy.min_scale_floor ** 2
    new_means: list[float] = []
    new_vars: list[float] = []
    for idx in range(4):
        batch_mean = state.raw_mean_dds[idx].to_float()
        batch_var = max(0.0, dd_div(state.raw_m2_dds[idx], state.total_weight_dd).to_float())
        new_means.append((1.0 - alpha) * policy.feature_means[idx] + alpha * batch_mean)
        new_vars.append(max(var_floor, (1.0 - alpha) * policy.feature_variances[idx] + alpha * batch_var))

    return ModelUpdateProposal(
        policy.policy_version, policy.scale_version, policy.revision, True, state.active_count, total_w,
        dd_div(state.loss_sum_dd, state.total_weight_dd).to_float(), grad_norm, clipped,
        new_weights, new_bias, tuple(new_means), tuple(new_vars), next_lr,
    )
