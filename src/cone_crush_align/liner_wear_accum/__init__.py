"""Exponentially weighted feature scale lock and deterministic overload gradient accumulation."""

from .contracts import (
    EpochAccumState,
    MicroBatchAccumResult,
    ModelUpdateProposal,
)
from .service import (
    accumulate_micro_batch,
    create_epoch_accumulator,
    finalize_epoch_update,
    merge_epoch_accumulators,
    predict_overload_score,
)

__all__ = [
    "EpochAccumState",
    "MicroBatchAccumResult",
    "ModelUpdateProposal",
    "accumulate_micro_batch",
    "create_epoch_accumulator",
    "finalize_epoch_update",
    "merge_epoch_accumulators",
    "predict_overload_score",
]
