from __future__ import annotations

from dataclasses import dataclass

from cone_crush_align.quarry_batch_split.contracts import CrusherReading

FEATURE_NAMES: tuple[str, ...] = ("css_mm", "motor_amps", "hydro_mpa", "feed_tph")


@dataclass(frozen=True)
class ProbeFilterConfig:
    missing_sentinels: tuple[float, ...] = (-999.0, -9999.0, -32768.0)
    min_scale_floor: float = 1e-6
    upper_bounds: tuple[float, float, float, float] = (250.0, 5000.0, 80.0, 12000.0)
    enforce_upper_bounds: bool = True


@dataclass(frozen=True)
class ScaleLockSnapshot:
    policy_version: str
    scale_version: int
    feature_means: tuple[float, ...]
    feature_scales: tuple[float, ...]
    min_scale_floor: float


@dataclass(frozen=True)
class ScaledReading:
    raw: CrusherReading
    scaled_features: tuple[float, ...]
    overload_label: float
    effective_weight: float
    is_active: bool
    isolation_reason: str = ""


@dataclass(frozen=True)
class ShiftedFeatureStats:
    active_count: int
    total_weight: float
    means: tuple[float, ...]
    variances: tuple[float, ...]
    scales: tuple[float, ...]


@dataclass(frozen=True)
class FilterSummary:
    policy_version: str
    scale_version: int
    scaled_readings: tuple[ScaledReading, ...]
    active_count: int
    padded_count: int
    isolated_sentinel_count: int
    isolated_non_finite_count: int
    isolated_bounds_count: int
    shifted_stats: ShiftedFeatureStats
