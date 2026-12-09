"""Feature scaling lock, probe sentinel isolation, padding zero-contribution filter, and shifted stats."""

from .contracts import (
    FilterSummary,
    ProbeFilterConfig,
    ScaleLockSnapshot,
    ScaledReading,
    ShiftedFeatureStats,
)
from .service import (
    build_scale_lock,
    compute_shifted_feature_stats,
    filter_and_scale_readings,
    inspect_probe_health,
)

__all__ = [
    "FilterSummary",
    "ProbeFilterConfig",
    "ScaleLockSnapshot",
    "ScaledReading",
    "ShiftedFeatureStats",
    "build_scale_lock",
    "compute_shifted_feature_stats",
    "filter_and_scale_readings",
    "inspect_probe_health",
]
