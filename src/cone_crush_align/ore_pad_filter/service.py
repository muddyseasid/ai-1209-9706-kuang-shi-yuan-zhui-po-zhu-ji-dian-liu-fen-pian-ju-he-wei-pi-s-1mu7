from __future__ import annotations

import math
from typing import Sequence

from cone_crush_align.crusher_wal_repo.contracts import PolicyState
from cone_crush_align.quarry_batch_split.contracts import CrusherReading

from .contracts import (
    FilterSummary,
    ProbeFilterConfig,
    ScaleLockSnapshot,
    ScaledReading,
    ShiftedFeatureStats,
)

ZERO_FEATURES = (0.0, 0.0, 0.0, 0.0)


def _extract_features(reading: CrusherReading) -> tuple[float, float, float, float]:
    return (
        reading.css_mm,
        reading.motor_amps,
        reading.hydro_mpa,
        reading.feed_tph,
    )


def build_scale_lock(policy: PolicyState) -> ScaleLockSnapshot:
    """Construct an immutable feature scale lock from an active ledger policy state."""
    floor = max(policy.min_scale_floor, 1e-12)
    scales = tuple(
        max(math.sqrt(max(var, 0.0)), floor) for var in policy.feature_variances
    )
    return ScaleLockSnapshot(
        policy_version=policy.policy_version,
        scale_version=policy.scale_version,
        feature_means=policy.feature_means,
        feature_scales=scales,
        min_scale_floor=floor,
    )


def inspect_probe_health(
    reading: CrusherReading,
    config: ProbeFilterConfig | None = None,
) -> str:
    """Classify a single reading as active ('') or isolated with an explicit reason."""
    cfg = config or ProbeFilterConfig()
    if reading.is_padded:
        return "padded_slot"
    if not math.isfinite(reading.sample_weight) or reading.sample_weight <= 0.0:
        return "non_positive_weight"
    if not math.isfinite(reading.overload_label):
        return "non_finite_value"

    vals = _extract_features(reading)
    for idx, val in enumerate(vals):
        if not math.isfinite(val):
            return "non_finite_value"
        if any(abs(val - sentinel) <= 1e-9 for sentinel in cfg.missing_sentinels):
            return "missing_sentinel"
        if val < 0.0:
            return "out_of_physical_bounds"
        if cfg.enforce_upper_bounds and val > cfg.upper_bounds[idx]:
            return "out_of_physical_bounds"
    return ""


def compute_shifted_feature_stats(
    readings: Sequence[CrusherReading],
    weights: Sequence[float] | None = None,
    min_scale_floor: float = 1e-6,
) -> ShiftedFeatureStats:
    """Compute anchor-shifted two-pass weighted mean, variance, and floored scale."""
    floor = max(min_scale_floor, 1e-12)
    active_rows: list[tuple[tuple[float, float, float, float], float]] = []
    for idx, r in enumerate(readings):
        w = r.sample_weight if weights is None else float(weights[idx])
        if r.is_padded or not math.isfinite(w) or w <= 0.0:
            continue
        feats = _extract_features(r)
        if not all(math.isfinite(v) for v in feats):
            continue
        active_rows.append((feats, w))

    if not active_rows:
        return ShiftedFeatureStats(
            active_count=0,
            total_weight=0.0,
            means=ZERO_FEATURES,
            variances=ZERO_FEATURES,
            scales=(floor, floor, floor, floor),
        )

    anchors = active_rows[0][0]
    total_w = math.fsum(w for _, w in active_rows)
    if total_w <= 0.0:
        return ShiftedFeatureStats(
            active_count=0,
            total_weight=0.0,
            means=ZERO_FEATURES,
            variances=ZERO_FEATURES,
            scales=(floor, floor, floor, floor),
        )

    means_list: list[float] = []
    vars_list: list[float] = []
    scales_list: list[float] = []

    for col in range(4):
        anchor = anchors[col]
        shifted_sum = math.fsum(w * (feats[col] - anchor) for feats, w in active_rows)
        mean_delta = shifted_sum / total_w
        mean_val = anchor + mean_delta
        sq_dev_sum = math.fsum(
            w * ((feats[col] - anchor) - mean_delta) ** 2 for feats, w in active_rows
        )
        var_val = max(0.0, sq_dev_sum / total_w)
        scale_val = max(math.sqrt(var_val), floor)
        means_list.append(mean_val)
        vars_list.append(var_val)
        scales_list.append(scale_val)

    return ShiftedFeatureStats(
        active_count=len(active_rows),
        total_weight=total_w,
        means=tuple(means_list),
        variances=tuple(vars_list),
        scales=tuple(scales_list),
    )


def filter_and_scale_readings(
    readings: Sequence[CrusherReading],
    scale_lock: ScaleLockSnapshot,
    config: ProbeFilterConfig | None = None,
) -> FilterSummary:
    """Mask padded/corrupt slots to zero contribution and scale active probes under lock."""
    cfg = config or ProbeFilterConfig(min_scale_floor=scale_lock.min_scale_floor)
    scaled_rows: list[ScaledReading] = []
    active_readings: list[CrusherReading] = []
    padded_count = 0
    sentinel_count = 0
    non_finite_count = 0
    bounds_count = 0

    for r in readings:
        reason = inspect_probe_health(r, cfg)
        if reason:
            if reason == "padded_slot":
                padded_count += 1
            elif reason == "missing_sentinel":
                sentinel_count += 1
            elif reason == "non_finite_value":
                non_finite_count += 1
            else:
                bounds_count += 1
            scaled_rows.append(
                ScaledReading(
                    raw=r,
                    scaled_features=ZERO_FEATURES,
                    overload_label=0.0,
                    effective_weight=0.0,
                    is_active=False,
                    isolation_reason=reason,
                )
            )
            continue

        feats = _extract_features(r)
        scaled = tuple(
            (feats[i] - scale_lock.feature_means[i])
            / max(scale_lock.feature_scales[i], scale_lock.min_scale_floor)
            for i in range(4)
        )
        active_readings.append(r)
        scaled_rows.append(
            ScaledReading(
                raw=r,
                scaled_features=scaled,
                overload_label=r.overload_label,
                effective_weight=r.sample_weight,
                is_active=True,
                isolation_reason="",
            )
        )

    shifted_stats = compute_shifted_feature_stats(
        active_readings,
        min_scale_floor=scale_lock.min_scale_floor,
    )
    return FilterSummary(
        policy_version=scale_lock.policy_version,
        scale_version=scale_lock.scale_version,
        scaled_readings=tuple(scaled_rows),
        active_count=len(active_readings),
        padded_count=padded_count,
        isolated_sentinel_count=sentinel_count,
        isolated_non_finite_count=non_finite_count,
        isolated_bounds_count=bounds_count,
        shifted_stats=shifted_stats,
    )
