from __future__ import annotations

from typing import Sequence

from cone_crush_align.crusher_wal_repo.contracts import PolicyState
from cone_crush_align.liner_wear_accum.contracts import ModelUpdateProposal
from cone_crush_align.ore_pad_filter.contracts import ScaledReading

from .contracts import (
    GateDecision,
    GateThresholds,
    ParityCheckOutcome,
    ShardHealthAssessment,
)


def evaluate_shard_health(
    scaled_readings: Sequence[ScaledReading],
    thresholds: GateThresholds | None = None,
) -> dict[str, ShardHealthAssessment]:
    """Classify each shard as ACCEPTED, DOWNWEIGHTED (tramp-iron surge), or QUARANTINED."""
    cfg = thresholds or GateThresholds()
    grouped: dict[str, list[ScaledReading]] = {}
    for row in scaled_readings:
        if row.raw.is_padded or row.isolation_reason == "padded_slot":
            continue
        grouped.setdefault(row.raw.shard_id, []).append(row)

    results: dict[str, ShardHealthAssessment] = {}
    for shard_id, rows in sorted(grouped.items()):
        total_non_pad = len(rows)
        active = [r for r in rows if r.is_active]
        corrupt = [r for r in rows if not r.is_active]
        corrupt_ratio = len(corrupt) / total_non_pad if total_non_pad > 0 else 1.0
        peak_amps_z = max((abs(r.scaled_features[1]) for r in active), default=0.0)
        peak_hydro_z = max((abs(r.scaled_features[2]) for r in active), default=0.0)
        peak_z = max(peak_amps_z, peak_hydro_z)

        if not active or corrupt_ratio > cfg.max_corrupt_ratio:
            results[shard_id] = ShardHealthAssessment(
                shard_id=shard_id,
                total_non_pad=total_non_pad,
                active_slots=len(active),
                corrupt_slots=len(corrupt),
                corrupt_ratio=corrupt_ratio,
                peak_amps_z=peak_amps_z,
                peak_hydro_z=peak_hydro_z,
                weight_multiplier=0.0,
                disposition="QUARANTINED",
                reason="corrupt probe ratio exceeded limit or zero active samples",
            )
            continue

        if peak_z > cfg.spike_z_threshold:
            mult = max(cfg.min_downweight, cfg.spike_z_threshold / peak_z)
            results[shard_id] = ShardHealthAssessment(
                shard_id=shard_id,
                total_non_pad=total_non_pad,
                active_slots=len(active),
                corrupt_slots=len(corrupt),
                corrupt_ratio=corrupt_ratio,
                peak_amps_z=peak_amps_z,
                peak_hydro_z=peak_hydro_z,
                weight_multiplier=mult,
                disposition="DOWNWEIGHTED",
                reason=f"tramp-iron surge peak_z={peak_z:.3f} downweighted to {mult:.3f}",
            )
            continue

        results[shard_id] = ShardHealthAssessment(
            shard_id=shard_id,
            total_non_pad=total_non_pad,
            active_slots=len(active),
            corrupt_slots=len(corrupt),
            corrupt_ratio=corrupt_ratio,
            peak_amps_z=peak_amps_z,
            peak_hydro_z=peak_hydro_z,
            weight_multiplier=1.0,
            disposition="ACCEPTED",
            reason="",
        )
    return results


def verify_cross_batch_parity(
    micro_proposal: ModelUpdateProposal,
    full_proposal: ModelUpdateProposal,
    thresholds: GateThresholds | None = None,
) -> ParityCheckOutcome:
    """Compare micro-batch accumulated update against single-pass canonical reference."""
    cfg = thresholds or GateThresholds()
    if (
        micro_proposal.policy_version != full_proposal.policy_version
        or micro_proposal.scale_version != full_proposal.scale_version
    ):
        return ParityCheckOutcome(
            passed=False,
            quarantined=True,
            max_weight_delta=float("inf"),
            max_scale_delta=float("inf"),
            reason="cross-batch parity check received mismatched versions",
        )

    w_deltas = [
        abs(a - b) for a, b in zip(micro_proposal.new_weights, full_proposal.new_weights)
    ]
    w_deltas.append(abs(micro_proposal.new_bias - full_proposal.new_bias))
    max_w_delta = max(w_deltas, default=0.0)

    s_deltas = [
        abs(a - b) for a, b in zip(micro_proposal.new_means, full_proposal.new_means)
    ] + [
        abs(a - b) for a, b in zip(micro_proposal.new_variances, full_proposal.new_variances)
    ]
    max_s_delta = max(s_deltas, default=0.0)
    worst = max(max_w_delta, max_s_delta)

    if worst > cfg.quarantine_parity_tol:
        return ParityCheckOutcome(
            passed=False,
            quarantined=True,
            max_weight_delta=max_w_delta,
            max_scale_delta=max_s_delta,
            reason=f"parity breach {worst:.3e} exceeded quarantine threshold {cfg.quarantine_parity_tol:.3e}",
        )
    if worst > cfg.parity_tol:
        return ParityCheckOutcome(
            passed=False,
            quarantined=False,
            max_weight_delta=max_w_delta,
            max_scale_delta=max_s_delta,
            reason=f"parity drift {worst:.3e} exceeded warning tolerance {cfg.parity_tol:.3e}",
        )
    return ParityCheckOutcome(
        passed=True,
        quarantined=False,
        max_weight_delta=max_w_delta,
        max_scale_delta=max_s_delta,
        reason="parity verified",
    )


def evaluate_commit_gate(
    batch_id: str,
    proposal: ModelUpdateProposal,
    shard_assessments: dict[str, ShardHealthAssessment],
    parity_outcome: ParityCheckOutcome,
    active_policy: PolicyState,
    is_batch_frozen: bool = False,
    expected_revision: int | None = None,
) -> GateDecision:
    """Enforce version binding, frozen-batch isolation, parity, and shard quarantine rules."""
    quarantined = tuple(
        sid for sid, item in sorted(shard_assessments.items()) if item.disposition == "QUARANTINED"
    )
    downweighted = tuple(
        sid for sid, item in sorted(shard_assessments.items()) if item.disposition == "DOWNWEIGHTED"
    )
    multipliers = {sid: item.weight_multiplier for sid, item in sorted(shard_assessments.items())}
    parity_delta = max(parity_outcome.max_weight_delta, parity_outcome.max_scale_delta)

    if is_batch_frozen:
        return GateDecision(
            batch_id=batch_id,
            status="FROZEN_STALE",
            allow_commit=False,
            parity_max_delta=parity_delta,
            quarantined_shards=quarantined,
            downweighted_shards=downweighted,
            shard_multipliers=multipliers,
            reason="batch has been frozen by rollback or retraction",
        )

    if (
        proposal.policy_version != active_policy.policy_version
        or proposal.scale_version != active_policy.scale_version
        or proposal.base_revision != active_policy.revision
    ):
        return GateDecision(
            batch_id=batch_id,
            status="FROZEN_STALE",
            allow_commit=False,
            parity_max_delta=parity_delta,
            quarantined_shards=quarantined,
            downweighted_shards=downweighted,
            shard_multipliers=multipliers,
            reason="proposal version or base revision is stale relative to active ledger",
        )

    if expected_revision is not None and expected_revision != active_policy.revision:
        return GateDecision(
            batch_id=batch_id,
            status="FROZEN_STALE",
            allow_commit=False,
            parity_max_delta=parity_delta,
            quarantined_shards=quarantined,
            downweighted_shards=downweighted,
            shard_multipliers=multipliers,
            reason="client expected_revision does not match active ledger revision",
        )

    if parity_outcome.quarantined:
        return GateDecision(
            batch_id=batch_id,
            status="QUARANTINED",
            allow_commit=False,
            parity_max_delta=parity_delta,
            quarantined_shards=quarantined,
            downweighted_shards=downweighted,
            shard_multipliers=multipliers,
            reason=parity_outcome.reason,
        )

    if shard_assessments and len(quarantined) == len(shard_assessments):
        return GateDecision(
            batch_id=batch_id,
            status="QUARANTINED",
            allow_commit=False,
            parity_max_delta=parity_delta,
            quarantined_shards=quarantined,
            downweighted_shards=downweighted,
            shard_multipliers=multipliers,
            reason="all contributing shards were quarantined",
        )

    status = "DOWNWEIGHTED" if downweighted else "ACCEPTED"
    return GateDecision(
        batch_id=batch_id,
        status=status,
        allow_commit=True,
        parity_max_delta=parity_delta,
        quarantined_shards=quarantined,
        downweighted_shards=downweighted,
        shard_multipliers=multipliers,
        reason="gate passed" if status == "ACCEPTED" else "tramp-iron surge downweighted",
    )
