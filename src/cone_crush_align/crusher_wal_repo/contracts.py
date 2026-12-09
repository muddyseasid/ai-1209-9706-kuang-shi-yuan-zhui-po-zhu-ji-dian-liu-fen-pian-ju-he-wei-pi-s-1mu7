from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class PolicyState:
    policy_version: str
    scale_version: int
    revision: int
    ewma_alpha: float
    learning_rate: float
    lr_decay: float
    l2_penalty: float
    max_grad_norm: float
    min_scale_floor: float
    weights: tuple[float, ...]
    bias: float
    feature_means: tuple[float, ...]
    feature_variances: tuple[float, ...]
    updated_at_ms: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_version": self.policy_version, "scale_version": self.scale_version,
            "revision": self.revision, "ewma_alpha": self.ewma_alpha,
            "learning_rate": self.learning_rate, "lr_decay": self.lr_decay,
            "l2_penalty": self.l2_penalty, "max_grad_norm": self.max_grad_norm,
            "min_scale_floor": self.min_scale_floor, "weights": list(self.weights),
            "bias": self.bias, "feature_means": list(self.feature_means),
            "feature_variances": list(self.feature_variances), "updated_at_ms": self.updated_at_ms,
        }


@dataclass(frozen=True)
class BatchCommitRequest:
    batch_id: str
    idempotency_key: str
    payload_digest: str
    policy_version: str
    scale_version: int
    expected_revision: int
    new_weights: tuple[float, ...]
    new_bias: float
    new_means: tuple[float, ...]
    new_variances: tuple[float, ...]
    next_lr: float
    gate_status: str
    active_samples: int
    padded_slots: int
    quarantined_shards: tuple[str, ...] = ()
    diagnostics: dict[str, Any] = field(default_factory=dict)
    committed_at_ms: int = 0


@dataclass(frozen=True)
class CommitOutcome:
    committed: bool
    deduplicated: bool
    conflict: bool
    frozen: bool
    status: str
    batch_id: str
    revision: int
    policy_state: PolicyState
    reason: str = ""
    frozen_batch_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class CheckpointSnapshot:
    checkpoint_id: int
    revision: int
    policy_version: str
    scale_version: int
    batch_id: str
    frozen: bool
    state: PolicyState
    created_at_ms: int


@dataclass(frozen=True)
class AuditRecord:
    event_id: int
    event_type: str
    batch_id: str
    policy_version: str
    revision: int
    detail: dict[str, Any]
    created_at_ms: int
