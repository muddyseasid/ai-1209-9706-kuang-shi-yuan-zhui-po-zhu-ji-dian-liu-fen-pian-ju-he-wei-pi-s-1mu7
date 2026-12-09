"""Key-ordered double-double compensated accumulation across shards and micro-batches."""

from .contracts import CanonicalShardSummary, DoubleDouble, KeyedContribution
from .service import (
    DoubleDoubleAccumulator,
    DoubleDoubleVectorAccumulator,
    dd_add,
    dd_div,
    dd_mul,
    dd_sub,
    merge_shard_summaries,
    reduce_canonical_readings,
    two_prod,
    two_sum,
)

__all__ = [
    "CanonicalShardSummary",
    "DoubleDouble",
    "DoubleDoubleAccumulator",
    "DoubleDoubleVectorAccumulator",
    "KeyedContribution",
    "dd_add",
    "dd_div",
    "dd_mul",
    "dd_sub",
    "merge_shard_summaries",
    "reduce_canonical_readings",
    "two_prod",
    "two_sum",
]
