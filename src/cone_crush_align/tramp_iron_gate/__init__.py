"""Tramp-iron spike down-weighting, parity verification, and stale-version quarantine gate."""

from .contracts import (
    GateDecision,
    GateThresholds,
    ParityCheckOutcome,
    ShardHealthAssessment,
)
from .service import (
    evaluate_commit_gate,
    evaluate_shard_health,
    verify_cross_batch_parity,
)

__all__ = [
    "GateDecision",
    "GateThresholds",
    "ParityCheckOutcome",
    "ShardHealthAssessment",
    "evaluate_commit_gate",
    "evaluate_shard_health",
    "verify_cross_batch_parity",
]
