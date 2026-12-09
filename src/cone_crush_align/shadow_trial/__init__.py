"""Multi-crusher shadow-trial and canary-cutover subsystem.

Public surface:

* :class:`CandidateSpec` — a candidate parameter version (learning-rate / scale change).
* :class:`ShadowTrialService` — dual-compute batches, budget guard, scheduling, audit.
* :class:`CanaryScheduler` / :class:`SchedulerConfig` — system-driven cutover policy.
* :class:`BudgetGuard` — the 3x time/memory resource guard.
* :class:`ShadowTrialStore` / :class:`VersionPinConflict` — state, pinning, audit.
"""
from __future__ import annotations

from .budget import BudgetGuard
from .contracts import (
    BRANCH_ACTIVE,
    BRANCH_SHADOW,
    BudgetVerdict,
    CandidateSpec,
    CanaryDecision,
    CoverageSnapshot,
    OverloadParams,
    ParamJump,
    ResourceUsage,
    ShadowAuditEvent,
    TrialBatchReceipt,
    TrialStatus,
)
from .scheduler import (
    ACTION_PROMOTE,
    ACTION_REJECT,
    ACTION_RETAIN,
    ACTION_WAIT,
    CanaryScheduler,
    SchedulerConfig,
)
from .service import ShadowTrialError, ShadowTrialService, readings_from_dicts
from .store import ShadowTrialStore, VersionPinConflict

__all__ = [
    "BudgetGuard",
    "BudgetVerdict",
    "CandidateSpec",
    "CanaryDecision",
    "CanaryScheduler",
    "CoverageSnapshot",
    "OverloadParams",
    "ParamJump",
    "ResourceUsage",
    "ShadowAuditEvent",
    "ShadowTrialError",
    "ShadowTrialService",
    "ShadowTrialStore",
    "SchedulerConfig",
    "TrialBatchReceipt",
    "TrialStatus",
    "VersionPinConflict",
    "readings_from_dicts",
    "BRANCH_ACTIVE",
    "BRANCH_SHADOW",
    "ACTION_PROMOTE",
    "ACTION_REJECT",
    "ACTION_RETAIN",
    "ACTION_WAIT",
]
