from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class CrusherReading:
    crusher_id: str
    shard_id: str
    sample_key: str
    event_ts_ms: int
    css_mm: float
    motor_amps: float
    hydro_mpa: float
    feed_tph: float
    overload_label: float = 0.0
    sample_weight: float = 1.0
    is_padded: bool = False

    def canonical_order_key(self) -> tuple[str, str, int]:
        return (self.sample_key, self.shard_id, self.event_ts_ms)

    def to_dict(self) -> dict[str, Any]:
        return {
            "crusher_id": self.crusher_id,
            "shard_id": self.shard_id,
            "sample_key": self.sample_key,
            "event_ts_ms": self.event_ts_ms,
            "css_mm": self.css_mm,
            "motor_amps": self.motor_amps,
            "hydro_mpa": self.hydro_mpa,
            "feed_tph": self.feed_tph,
            "overload_label": self.overload_label,
            "sample_weight": self.sample_weight,
            "is_padded": self.is_padded,
        }


@dataclass(frozen=True)
class TimeWindowSpec:
    batch_id: str
    window_start_ms: int
    window_end_ms: int
    late_grace_ms: int = 5000
    batch_size: int = 32
    pad_to_multiple: bool = False


@dataclass(frozen=True)
class RejectedReading:
    sample_key: str
    shard_id: str
    event_ts_ms: int
    reason: str


@dataclass(frozen=True)
class MicroBatchSlice:
    batch_id: str
    slice_index: int
    readings: tuple[CrusherReading, ...]
    active_slots: int
    padded_slots: int


@dataclass(frozen=True)
class BatchSliceResult:
    batch_id: str
    slices: tuple[MicroBatchSlice, ...]
    accepted_readings: tuple[CrusherReading, ...]
    rejected_future: tuple[RejectedReading, ...]
    rejected_expired: tuple[RejectedReading, ...]
    rejected_duplicate: tuple[RejectedReading, ...]
    total_raw: int
    padded_slots: int
    payload_digest: str
