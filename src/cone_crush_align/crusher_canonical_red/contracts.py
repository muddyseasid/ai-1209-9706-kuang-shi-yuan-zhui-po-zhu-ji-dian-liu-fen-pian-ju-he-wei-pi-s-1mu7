from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DoubleDouble:
    hi: float
    lo: float = 0.0

    def to_float(self) -> float:
        return self.hi + self.lo

    def as_pair(self) -> tuple[float, float]:
        return (self.hi, self.lo)


@dataclass(frozen=True)
class KeyedContribution:
    sample_key: str
    shard_id: str
    event_ts_ms: int
    weight: float
    values: tuple[float, ...]


@dataclass(frozen=True)
class CanonicalShardSummary:
    shard_id: str
    policy_version: str
    scale_version: int
    active_count: int
    weight_dd: DoubleDouble
    scaled_sum_dds: tuple[DoubleDouble, ...]
    raw_sum_dds: tuple[DoubleDouble, ...]
    label_sum_dd: DoubleDouble
    reduction_digest: str
