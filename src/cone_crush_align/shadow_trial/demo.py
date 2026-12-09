"""End-to-end multi-crusher shadow-trial / canary-cutover demonstration.

Runs three crushers in parallel with distinct candidate versions and drives enough
batches (including injected rare operating regimes) to exercise every scheduler
outcome:

* a well-behaved, cheaper candidate that accumulates rare-condition coverage and is
  automatically PROMOTED by the system;
* a deliberately expensive candidate whose dual-compute cost breaches the 3x
  budget and is REJECTED, retaining the old version;
* a candidate whose observation window closes without enough coverage, so the old
  version is RETAINED instead of switching.

The whole run is deterministic (fixed seeds) and returns a JSON-serializable report
including the immutable audit evidence operators can use to trace each takeover.
"""
from __future__ import annotations

from typing import Any

from cone_crush_align.crusher_wal_repo.service import DEFAULT_POLICY
from cone_crush_align.crush_parity_cli.service import generate_synthetic_crusher_readings
from cone_crush_align.shadow_trial.budget import BudgetGuard
from cone_crush_align.shadow_trial.contracts import CandidateSpec
from cone_crush_align.shadow_trial.engine import inject_rare_regimes
from cone_crush_align.shadow_trial.scheduler import CanaryScheduler, SchedulerConfig
from cone_crush_align.shadow_trial.service import ShadowTrialService
from cone_crush_align.shadow_trial.store import ShadowTrialStore


class _ExpensiveBudgetGuard(BudgetGuard):
    """Test double forcing a sustained >3x ratio to demonstrate budget rejection."""

    def observe(self, active_elapsed_ms, shadow_elapsed_ms, active_peak_kb, shadow_peak_kb):  # type: ignore[override]
        # Pretend the shadow lane consistently costs ~4x the single-version time.
        return super().observe(active_elapsed_ms, active_elapsed_ms * 4.0, active_peak_kb, shadow_peak_kb)


def run_shadow_canary_demo(batches_per_crusher: int = 8, readings_per_batch: int = 240) -> dict[str, Any]:
    store = ShadowTrialStore()
    # Tighten the scheduler so the demo reaches a decision within a few batches.
    scheduler_config = SchedulerConfig(
        min_batches=3,
        max_batches=6,
        promote_coverage=0.5,
        max_jump_overall=4.0,
        quality_min_batches=4,
        quality_loss_tolerance=0.05,
    )
    service = ShadowTrialService(store=store, scheduler=CanaryScheduler(scheduler_config))

    crushers = ("CRUSHER-01", "CRUSHER-02", "CRUSHER-03")
    for cid in crushers:
        service.register_crusher(cid, DEFAULT_POLICY)

    # Good candidate: nearly identical hyperparameters, tiny scale nudge -> small
    # jump, healthy loss, cheap dual compute -> accumulates coverage and is promoted.
    good_spec = CandidateSpec(
        candidate_version="css-overload-v2-good", base_version=DEFAULT_POLICY.policy_version,
        learning_rate=0.08, lr_decay=0.985, ewma_alpha=0.25, l2_penalty=0.005,
        max_grad_norm=2.5, min_scale_floor=1e-6, scale_multipliers=(1.01, 1.0, 1.0, 1.0),
        description="gentle scale nudge, same learning dynamics; expected to promote",
    )
    # Costly candidate: normal numerics but the guard is forced to ~4x dual cost.
    expensive_spec = CandidateSpec(
        candidate_version="css-overload-v2-costly", base_version=DEFAULT_POLICY.policy_version,
        learning_rate=0.08, lr_decay=0.985, ewma_alpha=0.25, l2_penalty=0.005,
        max_grad_norm=2.5, min_scale_floor=1e-6, scale_multipliers=(1.0, 1.0, 1.0, 1.0),
        description="candidate whose dual compute breaches the 3x resource budget",
    )
    # Narrow-coverage candidate: CRUSHER-03 is fed ordinary batches only, so its rare
    # regime coverage stays below the promotion bar until the window closes -> retain.
    narrow_spec = CandidateSpec(
        candidate_version="css-overload-v2-narrow", base_version=DEFAULT_POLICY.policy_version,
        learning_rate=0.08, lr_decay=0.985, ewma_alpha=0.25, l2_penalty=0.005,
        max_grad_norm=2.5, min_scale_floor=1e-6, scale_multipliers=(1.0, 1.0, 1.0, 1.0),
        description="candidate retained because rare-condition coverage stays insufficient",
    )

    service.start_trial("CRUSHER-01", good_spec)
    service.start_trial("CRUSHER-02", expensive_spec)
    service._guards[("CRUSHER-02", expensive_spec.candidate_version)] = _ExpensiveBudgetGuard()
    service.start_trial("CRUSHER-03", narrow_spec)

    decisions: dict[str, list[dict[str, Any]]] = {cid: [] for cid in crushers}
    for batch_idx in range(batches_per_crusher):
        for cid, spec in (
            ("CRUSHER-01", good_spec),
            ("CRUSHER-02", expensive_spec),
            ("CRUSHER-03", narrow_spec),
        ):
            trial = service.store.get_trial(cid, spec.candidate_version)
            if trial.state in {"PROMOTED", "REJECTED", "ABORTED"}:
                continue
            base = generate_synthetic_crusher_readings(
                readings_per_batch, seed=1000 + batch_idx * 7 + int(cid[-2:])
            )
            readings = inject_rare_regimes(base, seed=500 + batch_idx)
            # CRUSHER-03 sees only ordinary batches, so rare coverage stays low.
            if cid == "CRUSHER-03":
                readings = base
            resp = service.submit_trial_batch(
                cid, spec.candidate_version, f"{cid}-B{batch_idx:03d}", readings
            )
            if "decision" in resp:
                decisions[cid].append(resp["decision"])

    final_trials = service.list_trials()
    report = {
        "batches_per_crusher": batches_per_crusher,
        "readings_per_batch": readings_per_batch,
        "active_versions_after_run": final_trials["active_versions"],
        "trials": final_trials["trials"],
        "decisions": decisions,
        "audit": service.audit_trail(limit=200),
    }
    return report
