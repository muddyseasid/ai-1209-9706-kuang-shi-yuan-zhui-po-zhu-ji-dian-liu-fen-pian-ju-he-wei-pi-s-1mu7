"""Application service for multi-crusher shadow trials and canary cutover.

This is the single entry point used by the HTTP/CLI layers. It enforces the full
operational rule set:

1. A batch is *trial-computed* on the new candidate version while the in-service
   version is computed in parallel. The trial result decides which version issues
   the official receipt; the official receipt always carries the in-service branch
   until a promotion is completed.
2. Concurrent trials never mutate in-service parameters: each candidate owns an
   isolated policy state chain and the active chain is only replaced inside an
   audited, lock-protected promotion.
3. Every batch is version-pinned so reordered or split batches after a switch stay
   numerically identical to the whole batch under the same version.
4. The 3x time/memory budget guard rejects candidates and retains the old version.
5. The canary scheduler decides per crusher when to promote, wait, retain, reject.
"""
from __future__ import annotations

import threading
import time
from typing import Any, Mapping, Sequence

from cone_crush_align.crusher_wal_repo.contracts import PolicyState
from cone_crush_align.ore_pad_filter.contracts import ProbeFilterConfig
from cone_crush_align.quarry_batch_split.contracts import CrusherReading

from .budget import BudgetGuard
from .contracts import (
    BRANCH_ACTIVE,
    BRANCH_SHADOW,
    TRIAL_ABORTED,
    TRIAL_PROMOTED,
    TRIAL_REJECTED,
    TRIAL_RUNNING,
    CandidateSpec,
    TrialBatchReceipt,
)
from .engine import (
    DEFAULT_ALARM_THRESHOLD,
    derive_candidate_policy,
    detect_rare_conditions,
    run_branch,
)
from .scheduler import (
    ACTION_PROMOTE,
    ACTION_REJECT,
    ACTION_RETAIN,
    CanaryDecision,
    CanaryScheduler,
    SchedulerConfig,
)
from .store import ShadowTrialStore, VersionPinConflict

# Audit event type vocabulary (also surfaced via the audit API).
EVT_TRIAL_REGISTERED = "SHADOW_TRIAL_REGISTERED"
EVT_BATCH_DUAL_COMPUTED = "SHADOW_BATCH_DUAL_COMPUTED"
EVT_BUDGET_BREACH = "SHADOW_BUDGET_BREACH"
EVT_PIN_CONFLICT = "SHADOW_VERSION_PIN_CONFLICT"
EVT_AUTO_PROMOTED = "SHADOW_AUTO_PROMOTED"
EVT_AUTO_REJECTED = "SHADOW_AUTO_REJECTED"
EVT_AUTO_RETAINED = "SHADOW_AUTO_RETAINED"
EVT_MANUAL_PROMOTED = "SHADOW_MANUAL_PROMOTED"
EVT_TRIAL_ABORTED = "SHADOW_TRIAL_ABORTED"

DEFAULT_RARE_TAGS = (
    "tramp_iron_spike",
    "sustained_high_load",
    "tight_css_setting",
    "feed_surge",
    "high_overload_label",
)

RARE_TAG_THRESHOLDS = {
    "spike_z_threshold": 3.5,
    "high_load_z": 2.0,
    "low_css_mm": 12.0,
    "high_feed_z": 2.0,
    "high_label": 0.7,
}


class ShadowTrialError(Exception):
    """Service-level validation/state error carrying an HTTP-ish status code."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


class ShadowTrialService:
    def __init__(
        self,
        store: ShadowTrialStore | None = None,
        scheduler: CanaryScheduler | None = None,
        filter_cfg: ProbeFilterConfig | None = None,
        alarm_threshold: float = DEFAULT_ALARM_THRESHOLD,
        rare_tags: Sequence[str] = DEFAULT_RARE_TAGS,
    ) -> None:
        self.store = store or ShadowTrialStore()
        self.scheduler = scheduler or CanaryScheduler(SchedulerConfig())
        self.filter_cfg = filter_cfg or ProbeFilterConfig()
        self.alarm_threshold = float(alarm_threshold)
        self.target_tags = tuple(rare_tags)
        # One guard per trial so EWMA smoothing is scoped to a crusher/candidate.
        self._guards: dict[tuple[str, str], BudgetGuard] = {}
        self._guard_lock = threading.Lock()

    # ----- registration ----------------------------------------------------
    def register_crusher(self, crusher_id: str, active_policy: PolicyState) -> None:
        self.store.register_crusher(crusher_id, active_policy)

    def start_trial(self, crusher_id: str, spec: CandidateSpec) -> dict[str, Any]:
        spec.validate()
        with self.store.lock():
            try:
                active = self.store.get_active_policy(crusher_id)
            except KeyError as exc:
                raise ShadowTrialError(str(exc), 404) from exc
            if self.store.has_trial(crusher_id, spec.candidate_version):
                raise ShadowTrialError(
                    f"candidate {spec.candidate_version!r} already registered for {crusher_id}", 409
                )
            if spec.base_version != active.policy_version:
                raise ShadowTrialError(
                    f"candidate base_version {spec.base_version!r} does not match active "
                    f"{active.policy_version!r}", 409
                )
            shadow_seed = derive_candidate_policy(active, spec)
            record = self.store.create_trial(
                crusher_id, spec, shadow_seed, self.target_tags,
            )
            self.store.set_trial_state(crusher_id, spec.candidate_version, TRIAL_RUNNING)
            self._guards[(crusher_id, spec.candidate_version)] = BudgetGuard()
            self.store.append_audit(
                EVT_TRIAL_REGISTERED, crusher_id, spec.candidate_version, "",
                {"base_version": spec.base_version, "candidate": spec.to_dict()},
                now_ms=record.created_at_ms,
            )
            return self.store.trial_status(record).to_dict()

    # ----- the core dual-computed batch -----------------------------------
    def submit_trial_batch(
        self,
        crusher_id: str,
        candidate_version: str,
        batch_id: str,
        readings: Sequence[CrusherReading],
        auto_schedule: bool = True,
    ) -> dict[str, Any]:
        with self.store.lock():
            try:
                record = self.store.get_trial(crusher_id, candidate_version)
            except KeyError as exc:
                raise ShadowTrialError(str(exc), 404) from exc
            if record.state in {TRIAL_PROMOTED, TRIAL_REJECTED, TRIAL_ABORTED}:
                raise ShadowTrialError(
                    f"trial is {record.state}; no further trial batches accepted", 409
                )
            if not readings:
                raise ShadowTrialError("readings must be a non-empty list", 400)

            # Pin the batch to the candidate version for whole-batch consistency.
            try:
                self.store.pin_version(crusher_id, batch_id, candidate_version)
            except VersionPinConflict as exc:
                self.store.append_audit(
                    EVT_PIN_CONFLICT, crusher_id, candidate_version, batch_id,
                    {"existing": exc.existing_version, "requested": exc.requested_version},
                )
                raise ShadowTrialError(str(exc), 409) from exc

            active_policy = record.active_policy
            shadow_policy = record.shadow_policy
            if active_policy is None or shadow_policy is None:
                raise ShadowTrialError("trial chains are not initialized", 409)

            guard = self._guards[(crusher_id, candidate_version)]
            seq = self.store.next_seq(crusher_id)

            # Measure each lane independently so the 3x ratio is a like-for-like
            # single-version cost comparison on the same thousand-reading payload.
            (active_pack, active_ms, active_peak_kb) = BudgetGuard._measure(
                lambda: run_branch(readings, active_policy, BRANCH_ACTIVE, batch_id,
                                   self.filter_cfg, self.alarm_threshold)
            )
            (shadow_pack, shadow_ms, shadow_peak_kb) = BudgetGuard._measure(
                lambda: run_branch(readings, shadow_policy, BRANCH_SHADOW, batch_id,
                                   self.filter_cfg, self.alarm_threshold)
            )
            active_result, active_advanced, active_scaled = active_pack
            shadow_result, shadow_advanced, shadow_scaled = shadow_pack
            usage, verdict = guard.observe(active_ms, shadow_ms, active_peak_kb, shadow_peak_kb)

            from .engine import compute_param_jump
            jump = compute_param_jump(active_result.overload, shadow_result.overload)
            rare_tags = detect_rare_conditions(shadow_scaled, RARE_TAG_THRESHOLDS)
            now_ms = int(time.time() * 1000)

            # Official receipt is ALWAYS the in-service (active) branch until a
            # promotion completes; the shadow branch is evidence only.
            gate_status = "ACCEPTED" if shadow_result.parity_max_delta < float("inf") else "QUARANTINED"
            receipt = TrialBatchReceipt(
                seq=seq,
                batch_id=batch_id,
                crusher_id=crusher_id,
                pinned_version=candidate_version,
                active_branch=active_result,
                shadow_branch=shadow_result,
                jump=jump,
                resource=usage,
                budget=verdict,
                rare_tags=rare_tags,
                official_branch=BRANCH_ACTIVE,
                gate_status=gate_status,
                committed_at_ms=now_ms,
            )
            self.store.append_receipt(
                crusher_id, candidate_version, receipt,
                active_advanced, shadow_advanced, rare_tags, verdict, jump,
            )
            self.store.append_audit(
                EVT_BATCH_DUAL_COMPUTED, crusher_id, candidate_version, batch_id,
                {
                    "seq": seq,
                    "official_branch": BRANCH_ACTIVE,
                    "official_version": active_result.policy_version,
                    "shadow_version": shadow_result.policy_version,
                    "jump": jump.to_dict(),
                    "budget": verdict.to_dict(),
                    "rare_tags": list(rare_tags),
                    "active_count": shadow_result.active_count,
                },
                now_ms=now_ms,
            )

            # The receipt is fixed at this point; the trial snapshot is refreshed
            # after scheduling below so a promotion made in this same call is visible.
            response: dict[str, Any] = {
                "receipt": receipt.to_dict(),
            }

            # A sustained 3x breach immediately rejects the candidate and retains
            # the old version; the active chain is untouched.
            if not verdict.passed:
                self.store.set_trial_state(crusher_id, candidate_version, TRIAL_REJECTED)
                self.store.append_audit(
                    EVT_BUDGET_BREACH, crusher_id, candidate_version, batch_id,
                    {"verdict": verdict.to_dict(), "retained_version": active_policy.policy_version},
                    now_ms=now_ms,
                )
                self.store.append_audit(
                    EVT_AUTO_REJECTED, crusher_id, candidate_version, batch_id,
                    {"reason": verdict.reason, "retained_version": active_policy.policy_version},
                    now_ms=now_ms,
                )
                response["decision"] = CanaryDecision(
                    crusher_id, candidate_version, ACTION_REJECT, verdict.reason,
                    0.0, record.coverage(), verdict, jump, 0.0,
                ).to_dict()
                response["trial"] = self.store.trial_status(record).to_dict()
                return response

            if auto_schedule:
                response["decision"] = self._evaluate_and_apply(record, now_ms)
            response["trial"] = self.store.trial_status(record).to_dict()
            return response

    # ----- scheduling / promotion -----------------------------------------
    def _evaluate_and_apply(self, record, now_ms: int) -> dict[str, Any]:
        decision = self.scheduler.evaluate(
            record.crusher_id,
            record.candidate.candidate_version,
            record.coverage(),
            record.budget,
            record.latest_jump,
            tuple(record.receipts),
        )
        if decision.action == ACTION_PROMOTE:
            self._promote(record, decision, automatic=True, now_ms=now_ms)
        elif decision.action == ACTION_REJECT:
            self.store.set_trial_state(record.crusher_id, record.candidate.candidate_version, TRIAL_REJECTED)
            self.store.append_audit(
                EVT_AUTO_REJECTED, record.crusher_id, record.candidate.candidate_version,
                record.receipts[-1].batch_id if record.receipts else "",
                {"reason": decision.reason}, now_ms=now_ms,
            )
        elif decision.action == ACTION_RETAIN:
            # Window closed without enough evidence: keep the old version and stop
            # spending dual-compute resources by parking the trial in a terminal state.
            self.store.set_trial_state(record.crusher_id, record.candidate.candidate_version, TRIAL_ABORTED)
            self.store.append_audit(
                EVT_AUTO_RETAINED, record.crusher_id, record.candidate.candidate_version,
                record.receipts[-1].batch_id if record.receipts else "",
                {
                    "reason": decision.reason,
                    "retained_version": self.store.active_version(record.crusher_id),
                    "coverage": decision.coverage.to_dict(),
                },
                now_ms=now_ms,
            )
        return decision.to_dict()

    def _promote(self, record, decision: CanaryDecision, automatic: bool, now_ms: int) -> None:
        """Atomically replace the in-service version with the candidate head."""
        crusher_id = record.crusher_id
        candidate_version = record.candidate.candidate_version
        # The promoted state is the candidate's isolated chain head, re-stamped with
        # its own version. From here on it becomes the new in-service parameter set.
        promoted_state = record.shadow_policy
        if promoted_state is None:
            raise ShadowTrialError("cannot promote: shadow chain unavailable", 409)
        self.store.promote_active_policy(crusher_id, promoted_state)
        self.store.set_trial_state(crusher_id, candidate_version, TRIAL_PROMOTED)
        self.store.append_audit(
            EVT_AUTO_PROMOTED if automatic else EVT_MANUAL_PROMOTED,
            crusher_id, candidate_version,
            record.receipts[-1].batch_id if record.receipts else "",
            {
                "reason": decision.reason,
                "score": decision.score,
                "coverage": decision.coverage.to_dict(),
                "budget": decision.budget.to_dict(),
                "jump": decision.jump.to_dict(),
                "new_active_version": promoted_state.policy_version,
            },
            now_ms=now_ms,
        )

    def manual_promote(self, crusher_id: str, candidate_version: str, reason: str = "operator_promotion") -> dict[str, Any]:
        with self.store.lock():
            try:
                record = self.store.get_trial(crusher_id, candidate_version)
            except KeyError as exc:
                raise ShadowTrialError(str(exc), 404) from exc
            if record.state == TRIAL_PROMOTED:
                raise ShadowTrialError("candidate already promoted", 409)
            if record.state == TRIAL_REJECTED:
                raise ShadowTrialError("cannot promote a budget/quality-rejected candidate", 409)
            decision = self.scheduler.evaluate(
                crusher_id, candidate_version, record.coverage(),
                record.budget, record.latest_jump, tuple(record.receipts),
            )
            # Manual promotion still cannot override a hard budget/quality REJECT.
            if decision.action == ACTION_REJECT:
                raise ShadowTrialError(f"promotion blocked: {decision.reason}", 409)
            self._promote(record, decision, automatic=False, now_ms=int(time.time() * 1000))
            return self.store.trial_status(record).to_dict()

    def abort_trial(self, crusher_id: str, candidate_version: str, reason: str = "operator_abort") -> dict[str, Any]:
        with self.store.lock():
            try:
                record = self.store.get_trial(crusher_id, candidate_version)
            except KeyError as exc:
                raise ShadowTrialError(str(exc), 404) from exc
            self.store.set_trial_state(crusher_id, candidate_version, TRIAL_ABORTED)
            self.store.append_audit(
                EVT_TRIAL_ABORTED, crusher_id, candidate_version,
                record.receipts[-1].batch_id if record.receipts else "",
                {"reason": reason, "retained_version": self.store.active_version(crusher_id)},
            )
            return self.store.trial_status(record).to_dict()

    # ----- read models -----------------------------------------------------
    def get_trial(self, crusher_id: str, candidate_version: str, include_receipts: bool = True) -> dict[str, Any]:
        with self.store.lock():
            try:
                record = self.store.get_trial(crusher_id, candidate_version)
            except KeyError as exc:
                raise ShadowTrialError(str(exc), 404) from exc
            return self.store.trial_status(record, include_receipts=include_receipts).to_dict(include_receipts)

    def list_trials(self, crusher_id: str | None = None) -> dict[str, Any]:
        with self.store.lock():
            records = self.store.list_trials(crusher_id)
            return {
                "trials": [self.store.trial_status(r).to_dict() for r in records],
                "active_versions": dict(self._active_versions_snapshot()),
            }

    def _active_versions_snapshot(self) -> list[tuple[str, str]]:
        crushers = {r.crusher_id for r in self.store.list_trials()}
        return [(cid, self.store.active_version(cid)) for cid in sorted(crushers)]

    def evaluate_now(self, crusher_id: str, candidate_version: str) -> dict[str, Any]:
        with self.store.lock():
            record = self.store.get_trial(crusher_id, candidate_version)
            decision = self.scheduler.evaluate(
                crusher_id, candidate_version, record.coverage(),
                record.budget, record.latest_jump, tuple(record.receipts),
            )
            return decision.to_dict()

    def audit_trail(self, crusher_id: str | None = None, limit: int = 100) -> dict[str, Any]:
        events = self.store.audit_trail(crusher_id=crusher_id, limit=limit)
        return {"events": [e.to_dict() for e in events], "count": len(events)}


def readings_from_dicts(items: Sequence[Mapping[str, Any]]) -> list[CrusherReading]:
    """Parse raw telemetry dicts into CrusherReading with strict validation."""
    out: list[CrusherReading] = []
    for idx, item in enumerate(items):
        if not isinstance(item, Mapping):
            raise ShadowTrialError(f"reading[{idx}] must be an object", 400)
        try:
            out.append(CrusherReading(
                crusher_id=str(item["crusher_id"]),
                shard_id=str(item["shard_id"]),
                sample_key=str(item["sample_key"]),
                event_ts_ms=int(item["event_ts_ms"]),
                css_mm=float(item["css_mm"]),
                motor_amps=float(item["motor_amps"]),
                hydro_mpa=float(item["hydro_mpa"]),
                feed_tph=float(item["feed_tph"]),
                overload_label=float(item.get("overload_label", 0.0)),
                sample_weight=float(item.get("sample_weight", 1.0)),
                is_padded=bool(item.get("is_padded", False)),
            ))
        except KeyError as exc:
            raise ShadowTrialError(f"reading[{idx}] missing field {exc.args[0]}", 400) from exc
        except (TypeError, ValueError) as exc:
            raise ShadowTrialError(f"reading[{idx}] has invalid numeric field: {exc}", 400) from exc
    return out
