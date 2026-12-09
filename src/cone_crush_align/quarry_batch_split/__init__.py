"""Open-pit cone crusher CSS/amperage telemetry ingestion, windowing, and micro-batch slicing."""

from .contracts import (
    BatchSliceResult,
    CrusherReading,
    MicroBatchSlice,
    RejectedReading,
    TimeWindowSpec,
)
from .service import (
    compute_batch_digest,
    ingest_and_slice,
    parse_readings,
    partition_by_shard,
)

__all__ = [
    "BatchSliceResult",
    "CrusherReading",
    "MicroBatchSlice",
    "RejectedReading",
    "TimeWindowSpec",
    "compute_batch_digest",
    "ingest_and_slice",
    "parse_readings",
    "partition_by_shard",
]
