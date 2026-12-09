"""Thread-safe in-memory store for shadow trials, version pins, and audit evidence.

Design points demanded by operations:

* Concurrent trials on many crushers must never mutate in-service parameters. The
  store therefore keeps the *active* policy state read-only and maintains separate
  shadow state chains per (crusher, candidate).
* After a cutover, out-of-order or split batches must stay consistent with the
  whole batch under the same version. A per-crusher pin table records which version
  every ``batch_id`` was computed under; a conflicting version is rejected.
* Operators must be able to trace every takeover. All transitions append an
  immutable :class:`ShadowAuditEvent`; nothing is ever deleted or rewritten.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any

from cone_crush_align.crusher_wal_repo.contracts import PolicyState

from .contracts import (
    TRIAL_PENDING,
    TrialBatchReceipt,
    TrialStatus,
    CandidateSpec,
    CoverageSnapshot,
    ShadowAuditEvent,
    BudgetVerdict,
    ParamJump,
)


@dataclass
class _TrialRecord:
    crusher_id: str
    candidate: CandidateSpec
    state: str = TRIAL_PENDING
    active_policy: PolicyState | None = None       # read-only in-service chain head
    shadow_policy: PolicyState | None = None        # isolated candidate chain head
    receipts: list[TrialBatchReceipt] = field(default_factory=list)
    observed_tags: set[str] = field(default_factory=set)
    target_tags: tuple[str, ...] = ()
    budget: BudgetVerdict | None = None
    latest_jump: ParamJump | None = None
    created_at_ms: int = 0
    updated_at_ms: int = 0

    def coverage(self) -> CoverageSnapshot:
        if not self.target_tags:
            ratio = 1.0
        else:
            hit = len(self.observed_tags.intersection(self.target_tags))
            ratio = hit / len(self.target_tags)
        return CoverageSnapshot(
            observed=tuple(sorted(self.observed_tags)),
            target=self.target_tags,
            coverage_ratio=ratio,
            batch_count=len(self.receipts),
        )


class ShadowTrialStore:
    """Process-local shadow-trial state, guarded by a single re-entrant lock."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        # crusher_id -> active policy state (the in-service ledger head)
        self._active: dict[str, PolicyState] = {}
        # (crusher_id, candidate_version) -> trial record
        self._trials: dict[tuple[str, str], _TrialRecord] = {}
        # crusher_id -> {batch_id: pinned_version}
        self._pins: dict[str, dict[str, str]] = {}
        # crusher_id -> monotonic batch sequence
        self._seq: dict[str, int] = {}
        self._audit: list[ShadowAuditEvent] = []
        self._event_id = 0
        # crusher_id -> currently promoted (active) version
        self._active_version: dict[str, str] = {}

    # ----- locking helper -------------------------------------------------
    def lock(self) -> threading.RLock:
        return self._lock

    # ----- active ledger (read-only from the shadow perspective) ----------
    def register_crusher(self, crusher_id: str, active_policy: PolicyState) -> None:
        with self._lock:
            self._active[crusher_id] = active_policy
            self._active_version.setdefault(crusher_id, active_policy.policy_version)

    def get_active_policy(self, crusher_id: str) -> PolicyState:
        with self._lock:
            if crusher_id not in self._active:
                raise KeyError(f"unknown crusher_id: {crusher_id}")
            return self._active[crusher_id]

    def active_version(self, crusher_id: str) -> str:
        with self._lock:
            return self._active_version.get(crusher_id, "")

    def promote_active_policy(self, crusher_id: str, policy: PolicyState) -> None:
        """Switch the in-service version. Only called via the audited service layer."""
        with self._lock:
            self._active[crusher_id] = policy
            self._active_version[crusher_id] = policy.policy_version

    # ----- trial lifecycle ------------------------------------------------
    def create_trial(
        self,
        crusher_id: str,
        candidate: CandidateSpec,
        shadow_seed: PolicyState,
        target_tags: tuple[str, ...],
        now_ms: int | None = None,
    ) -> _TrialRecord:
        with self._lock:
            key = (crusher_id, candidate.candidate_version)
            if key in self._trials:
                raise ValueError(f"trial already exists for {key}")
            ts = now_ms or int(time.time() * 1000)
            record = _TrialRecord(
                crusher_id=crusher_id,
                candidate=candidate,
                active_policy=self._active.get(crusher_id),
                shadow_policy=shadow_seed,
                target_tags=tuple(target_tags),
                created_at_ms=ts,
                updated_at_ms=ts,
            )
            self._trials[key] = record
            return record

    def get_trial(self, crusher_id: str, candidate_version: str) -> _TrialRecord:
        with self._lock:
            return self._trials[(crusher_id, candidate_version)]

    def has_trial(self, crusher_id: str, candidate_version: str) -> bool:
        with self._lock:
            return (crusher_id, candidate_version) in self._trials

    def list_trials(self, crusher_id: str | None = None) -> list[_TrialRecord]:
        with self._lock:
            return [r for r in self._trials.values() if crusher_id is None or r.crusher_id == crusher_id]

    def set_trial_state(self, crusher_id: str, candidate_version: str, state: str) -> None:
        with self._lock:
            record = self._trials[(crusher_id, candidate_version)]
            record.state = state
            record.updated_at_ms = int(time.time() * 1000)

    # ----- version pinning (out-of-order / split-batch consistency) -------
    def pin_version(self, crusher_id: str, batch_id: str, version: str) -> str:
        """Return the pinned version, recording it on first sight.

        Raises ``VersionPinConflict`` if the batch was already pinned to another
        version — this is what keeps reordered/split batches identical to the whole
        batch computed under one version.
        """
        with self._lock:
            table = self._pins.setdefault(crusher_id, {})
            existing = table.get(batch_id)
            if existing is not None and existing != version:
                raise VersionPinConflict(batch_id, existing, version)
            table[batch_id] = version
            return table[batch_id]

    def pinned_version(self, crusher_id: str, batch_id: str) -> str | None:
        with self._lock:
            return self._pins.get(crusher_id, {}).get(batch_id)

    def next_seq(self, crusher_id: str) -> int:
        with self._lock:
            nxt = self._seq.get(crusher_id, 0) + 1
            self._seq[crusher_id] = nxt
            return nxt

    # ----- receipt / state-chain updates ----------------------------------
    def append_receipt(
        self,
        crusher_id: str,
        candidate_version: str,
        receipt: TrialBatchReceipt,
        active_advanced: PolicyState,
        shadow_advanced: PolicyState,
        rare_tags: tuple[str, ...],
        budget: BudgetVerdict,
        jump: ParamJump,
    ) -> None:
        with self._lock:
            record = self._trials[(crusher_id, candidate_version)]
            record.receipts.append(receipt)
            record.active_policy = active_advanced
            record.shadow_policy = shadow_advanced
            record.observed_tags.update(rare_tags)
            record.budget = budget
            record.latest_jump = jump
            record.updated_at_ms = receipt.committed_at_ms

    # ----- audit -----------------------------------------------------------
    def append_audit(
        self,
        event_type: str,
        crusher_id: str,
        candidate_version: str,
        batch_id: str,
        detail: dict[str, Any],
        now_ms: int | None = None,
    ) -> ShadowAuditEvent:
        with self._lock:
            self._event_id += 1
            event = ShadowAuditEvent(
                event_id=self._event_id,
                event_type=event_type,
                crusher_id=crusher_id,
                candidate_version=candidate_version,
                batch_id=batch_id,
                detail=detail,
                created_at_ms=now_ms or int(time.time() * 1000),
            )
            self._audit.append(event)
            return event

    def audit_trail(self, crusher_id: str | None = None, limit: int = 100) -> list[ShadowAuditEvent]:
        with self._lock:
            events = [e for e in self._audit if crusher_id is None or e.crusher_id == crusher_id]
            return list(reversed(events[-limit:]))

    # ----- serialization ---------------------------------------------------
    def trial_status(self, record: _TrialRecord, include_receipts: bool = False) -> TrialStatus:
        with self._lock:
            return TrialStatus(
                crusher_id=record.crusher_id,
                candidate=record.candidate,
                state=record.state,
                active_version=self._active_version.get(record.crusher_id, ""),
                batch_count=len(record.receipts),
                last_seq=record.receipts[-1].seq if record.receipts else 0,
                coverage=record.coverage(),
                budget=record.budget,
                latest_jump=record.latest_jump,
                created_at_ms=record.created_at_ms,
                updated_at_ms=record.updated_at_ms,
                receipts=tuple(record.receipts) if include_receipts else (),
            )


class VersionPinConflict(Exception):
    """Raised when a batch is re-submitted under a different pinned version."""

    def __init__(self, batch_id: str, existing: str, requested: str) -> None:
        super().__init__(
            f"batch {batch_id!r} already pinned to {existing!r}; refusing {requested!r} "
            "(out-of-order/split batches must match the whole-batch version)"
        )
        self.batch_id = batch_id
        self.existing_version = existing
        self.requested_version = requested
