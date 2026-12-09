"""Data contracts for the multi-crusher shadow-trial / canary-cutover subsystem.

The shadow-trial layer never mutates the in-service (active) parameter ledger.
Every candidate version runs against an isolated, version-pinned state chain, and
each decision is backed by an immutable audit record so operators can always trace
*why* a new parameter version took over (or was retained against).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# Trial lifecycle states.
TRIAL_PENDING = "PENDING"          # candidate registered, no batch yet
TRIAL_RUNNING = "RUNNING"          # shadow batches accumulating
TRIAL_PROMOTED = "PROMOTED"        # candidate became the active version
TRIAL_REJECTED = "REJECTED"        # candidate failed guard / budget / scheduler
TRIAL_ABORTED = "ABORTED"          # manually stopped

# Per-batch branch disposition.
BRANCH_ACTIVE = "ACTIVE"
BRANCH_SHADOW = "SHADOW"

# Budget / decision reason codes.
RESOURCE_OK = "within_budget"
RESOURCE_BREACH_TIME = "time_over_3x"
RESOURCE_BREACH_MEMORY = "memory_over_3x"


@dataclass(frozen=True)
class CandidateSpec:
    """A candidate parameter version trialled in the shadow lane.

    Only learning-rate / scale-lock knobs and model seeds are allowed to change;
    changing them is exactly what makes the overload parameters jump in production,
    which the shadow lane is meant to detect *before* cutover.
    """

    candidate_version: str
    base_version: str
    learning_rate: float
    lr_decay: float
    ewma_alpha: float
    l2_penalty: float
    max_grad_norm: float
    min_scale_floor: float
    scale_multipliers: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    description: str = ""

    def validate(self) -> None:
        if not self.candidate_version or not self.base_version:
            raise ValueError("candidate_version and base_version are required")
        if self.candidate_version == self.base_version:
            raise ValueError("candidate_version must differ from base_version")
        for name, val in (
            ("learning_rate", self.learning_rate),
            ("lr_decay", self.lr_decay),
            ("ewma_alpha", self.ewma_alpha),
            ("l2_penalty", self.l2_penalty),
            ("max_grad_norm", self.max_grad_norm),
            ("min_scale_floor", self.min_scale_floor),
        ):
            if not _finite_positive(val):
                raise ValueError(f"{name} must be a finite positive number")
        if not 0.0 < self.ewma_alpha <= 1.0:
            raise ValueError("ewma_alpha must be within (0, 1]")
        if len(self.scale_multipliers) != 4 or any(
            (not _finite_positive(m)) for m in self.scale_multipliers
        ):
            raise ValueError("scale_multipliers must be four finite positive factors")

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_version": self.candidate_version,
            "base_version": self.base_version,
            "learning_rate": self.learning_rate,
            "lr_decay": self.lr_decay,
            "ewma_alpha": self.ewma_alpha,
            "l2_penalty": self.l2_penalty,
            "max_grad_norm": self.max_grad_norm,
            "min_scale_floor": self.min_scale_floor,
            "scale_multipliers": list(self.scale_multipliers),
            "description": self.description,
        }


def _finite_positive(val: float) -> bool:
    import math

    return isinstance(val, (int, float)) and math.isfinite(val) and val > 0.0


@dataclass(frozen=True)
class OverloadParams:
    """The overload-warning parameter vector whose jump operators observe."""

    policy_version: str
    weights: tuple[float, ...]
    bias: float
    alarm_threshold: float
    feature_scales: tuple[float, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_version": self.policy_version,
            "weights": list(self.weights),
            "bias": self.bias,
            "alarm_threshold": self.alarm_threshold,
            "feature_scales": list(self.feature_scales),
        }


@dataclass(frozen=True)
class ParamJump:
    """Magnitude of overload-parameter displacement between two versions."""

    max_weight_delta: float
    bias_delta: float
    max_scale_delta: float
    overall: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_weight_delta": self.max_weight_delta,
            "bias_delta": self.bias_delta,
            "max_scale_delta": self.max_scale_delta,
            "overall": self.overall,
        }


@dataclass(frozen=True)
class BranchResult:
    """One version's deterministic computation for a single batch."""

    branch: str
    policy_version: str
    scale_version: int
    base_revision: int
    overload: OverloadParams
    active_count: int
    mean_loss: float
    grad_norm: float
    clipped: bool
    parity_max_delta: float
    next_revision: int


@dataclass(frozen=True)
class ResourceUsage:
    """Measured dual-compute resource cost for one batch."""

    active_elapsed_ms: float
    shadow_elapsed_ms: float
    time_ratio: float
    active_peak_kb: float
    shadow_peak_kb: float
    memory_ratio: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "active_elapsed_ms": self.active_elapsed_ms,
            "shadow_elapsed_ms": self.shadow_elapsed_ms,
            "time_ratio": self.time_ratio,
            "active_peak_kb": self.active_peak_kb,
            "shadow_peak_kb": self.shadow_peak_kb,
            "memory_ratio": self.memory_ratio,
        }


@dataclass(frozen=True)
class BudgetVerdict:
    """Triple-budget guard outcome (smoothed across batches)."""

    passed: bool
    reason: str
    smoothed_time_ratio: float
    smoothed_memory_ratio: float
    limit: float
    samples: int
    breach: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "reason": self.reason,
            "smoothed_time_ratio": self.smoothed_time_ratio,
            "smoothed_memory_ratio": self.smoothed_memory_ratio,
            "limit": self.limit,
            "samples": self.samples,
            "breach": self.breach,
        }


@dataclass(frozen=True)
class TrialBatchReceipt:
    """Persisted, version-pinned result of one dual-computed batch."""

    seq: int
    batch_id: str
    crusher_id: str
    pinned_version: str
    active_branch: BranchResult
    shadow_branch: BranchResult
    jump: ParamJump
    resource: ResourceUsage
    budget: BudgetVerdict
    rare_tags: tuple[str, ...]
    official_branch: str
    gate_status: str
    committed_at_ms: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "batch_id": self.batch_id,
            "crusher_id": self.crusher_id,
            "pinned_version": self.pinned_version,
            "active_branch": _branch_dict(self.active_branch),
            "shadow_branch": _branch_dict(self.shadow_branch),
            "jump": self.jump.to_dict(),
            "resource": self.resource.to_dict(),
            "budget": self.budget.to_dict(),
            "rare_tags": list(self.rare_tags),
            "official_branch": self.official_branch,
            "gate_status": self.gate_status,
            "committed_at_ms": self.committed_at_ms,
        }


def _branch_dict(b: BranchResult) -> dict[str, Any]:
    return {
        "branch": b.branch,
        "policy_version": b.policy_version,
        "scale_version": b.scale_version,
        "base_revision": b.base_revision,
        "next_revision": b.next_revision,
        "overload": b.overload.to_dict(),
        "active_count": b.active_count,
        "mean_loss": b.mean_loss,
        "grad_norm": b.grad_norm,
        "clipped": b.clipped,
        "parity_max_delta": b.parity_max_delta,
    }


@dataclass(frozen=True)
class CoverageSnapshot:
    """How much of the rare-condition space the shadow lane has observed."""

    observed: tuple[str, ...]
    target: tuple[str, ...]
    coverage_ratio: float
    batch_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "observed": list(self.observed),
            "target": list(self.target),
            "coverage_ratio": self.coverage_ratio,
            "batch_count": self.batch_count,
        }


@dataclass(frozen=True)
class CanaryDecision:
    """Scheduler verdict for one crusher's candidate."""

    crusher_id: str
    candidate_version: str
    action: str                      # PROMOTE | RETAIN | REJECT | WAIT
    reason: str
    score: float
    coverage: CoverageSnapshot
    budget: BudgetVerdict
    jump: ParamJump
    resource_saving: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "crusher_id": self.crusher_id,
            "candidate_version": self.candidate_version,
            "action": self.action,
            "reason": self.reason,
            "score": self.score,
            "coverage": self.coverage.to_dict(),
            "budget": self.budget.to_dict(),
            "jump": self.jump.to_dict(),
            "resource_saving": self.resource_saving,
        }


@dataclass(frozen=True)
class ShadowAuditEvent:
    """Immutable evidence record for every shadow-trial state transition."""

    event_id: int
    event_type: str
    crusher_id: str
    candidate_version: str
    batch_id: str
    detail: dict[str, Any]
    created_at_ms: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "event_type": self.event_type,
            "crusher_id": self.crusher_id,
            "candidate_version": self.candidate_version,
            "batch_id": self.batch_id,
            "detail": self.detail,
            "created_at_ms": self.created_at_ms,
        }


@dataclass(frozen=True)
class TrialStatus:
    """Full serializable view of one (crusher, candidate) shadow trial."""

    crusher_id: str
    candidate: CandidateSpec
    state: str
    active_version: str
    batch_count: int
    last_seq: int
    coverage: CoverageSnapshot
    budget: BudgetVerdict | None
    latest_jump: ParamJump | None
    created_at_ms: int
    updated_at_ms: int
    receipts: tuple[TrialBatchReceipt, ...] = field(default_factory=tuple, repr=False)

    def to_dict(self, include_receipts: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {
            "crusher_id": self.crusher_id,
            "candidate": self.candidate.to_dict(),
            "state": self.state,
            "active_version": self.active_version,
            "batch_count": self.batch_count,
            "last_seq": self.last_seq,
            "coverage": self.coverage.to_dict(),
            "budget": self.budget.to_dict() if self.budget is not None else None,
            "latest_jump": self.latest_jump.to_dict() if self.latest_jump is not None else None,
            "created_at_ms": self.created_at_ms,
            "updated_at_ms": self.updated_at_ms,
        }
        if include_receipts:
            out["receipts"] = [r.to_dict() for r in self.receipts]
        return out
