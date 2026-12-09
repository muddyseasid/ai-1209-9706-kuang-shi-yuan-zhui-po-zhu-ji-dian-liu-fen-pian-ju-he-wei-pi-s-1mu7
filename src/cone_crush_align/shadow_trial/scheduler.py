"""Canary cutover scheduler.

The trade-off set by operations: waiting more batches exposes rare operating
regimes (safer evidence), while switching earlier stops paying for dual
computation (resource saving). The system — not the operator — decides *which*
crusher switches *when*, using a deterministic, fully-audited score.

Decision per (crusher, candidate):

* ``REJECT``  — budget guard tripped (3x time/memory) or candidate destabilizes.
* ``PROMOTE`` — enough rare-condition coverage and the candidate is at least as good;
  earlier promotion is preferred once coverage is sufficient (resource saving).
* ``WAIT``    — coverage still incomplete and the maximum observation window is not
  yet exhausted; keep dual-computing to collect rarer regimes.
* ``RETAIN``  — window exhausted without meeting the promotion bar; keep the old
  version and stop spending shadow resources on this candidate.
"""
from __future__ import annotations

from dataclasses import dataclass

from .contracts import (
    BudgetVerdict,
    CanaryDecision,
    CoverageSnapshot,
    ParamJump,
    TrialBatchReceipt,
)

ACTION_PROMOTE = "PROMOTE"
ACTION_REJECT = "REJECT"
ACTION_WAIT = "WAIT"
ACTION_RETAIN = "RETAIN"


@dataclass(frozen=True)
class SchedulerConfig:
    min_batches: int = 4                 # need at least this many dual-computed batches
    max_batches: int = 24                # stop waiting after this many (resource cap)
    promote_coverage: float = 0.6        # fraction of target rare tags that must be seen
    max_jump_overall: float = 1.0        # reject if overload params jump beyond this
    # A smaller learning rate is expected to lose marginally on the *first* batches
    # (it moves more conservatively); only a sustained, material degradation rejects.
    quality_loss_tolerance: float = 0.02
    quality_min_batches: int = 4
    coverage_weight: float = 0.55
    resource_weight: float = 0.30
    quality_weight: float = 0.15


class CanaryScheduler:
    """Pure, deterministic policy — no I/O, no clocks, easy to test and replay."""

    def __init__(self, config: SchedulerConfig | None = None) -> None:
        self.config = config or SchedulerConfig()
        cfg = self.config
        total = cfg.coverage_weight + cfg.resource_weight + cfg.quality_weight
        if total <= 0.0:
            raise ValueError("scheduler weights must sum to a positive number")
        self._w_cov = cfg.coverage_weight / total
        self._w_res = cfg.resource_weight / total
        self._w_qual = cfg.quality_weight / total

    def evaluate(
        self,
        crusher_id: str,
        candidate_version: str,
        coverage: CoverageSnapshot,
        budget: BudgetVerdict | None,
        jump: ParamJump | None,
        receipts: tuple[TrialBatchReceipt, ...],
    ) -> CanaryDecision:
        cfg = self.config
        n = coverage.batch_count

        if budget is not None and not budget.passed:
            return CanaryDecision(
                crusher_id, candidate_version, ACTION_REJECT,
                f"budget guard tripped: {budget.reason}",
                0.0, coverage, budget, jump or _zero_jump(), 0.0,
            )

        if jump is not None and jump.overall > cfg.max_jump_overall:
            return CanaryDecision(
                crusher_id, candidate_version, ACTION_REJECT,
                f"overload parameter jump {jump.overall:.4f} exceeds limit {cfg.max_jump_overall}",
                0.0, coverage, budget or _passing_budget(), jump, 0.0,
            )

        quality = self._quality_score(receipts)
        # Only reject for quality once enough batches have accumulated AND the
        # degradation is material; conservative (lower-lr) candidates are allowed a
        # small, expected early-loss margin.
        if (
            n >= cfg.quality_min_batches
            and quality < -cfg.quality_loss_tolerance
        ):
            return CanaryDecision(
                crusher_id, candidate_version, ACTION_REJECT,
                f"candidate mean loss worse than active by {abs(quality):.3f} beyond tolerance "
                f"{cfg.quality_loss_tolerance:.3f} over {n} batches",
                0.0, coverage, budget or _passing_budget(), jump or _zero_jump(), 0.0,
            )

        resource_saving = self._resource_saving(receipts, budget)
        score = (
            self._w_cov * coverage.coverage_ratio
            + self._w_res * resource_saving
            + self._w_qual * max(0.0, quality)
        )

        coverage_ready = coverage.coverage_ratio >= cfg.promote_coverage
        if n >= cfg.min_batches and coverage_ready:
            return CanaryDecision(
                crusher_id, candidate_version, ACTION_PROMOTE,
                f"coverage {coverage.coverage_ratio:.0%} met with {n} batches; promoting saves dual-compute cost",
                score, coverage, budget or _passing_budget(), jump or _zero_jump(), resource_saving,
            )

        if n >= cfg.max_batches:
            return CanaryDecision(
                crusher_id, candidate_version, ACTION_RETAIN,
                f"observation window exhausted at {n} batches with coverage {coverage.coverage_ratio:.0%}; retaining old version",
                score, coverage, budget or _passing_budget(), jump or _zero_jump(), resource_saving,
            )

        # Coverage is sufficient but the minimum evidence window has not elapsed:
        # keep collecting to expose rarer regimes before spending the cutover.
        if coverage_ready:
            reason = (
                f"coverage {coverage.coverage_ratio:.0%} sufficient but only {n}/{cfg.min_batches} "
                "evidence batches observed; waiting for more regimes"
            )
        else:
            reason = (
                f"coverage {coverage.coverage_ratio:.0%} below {cfg.promote_coverage:.0%}; "
                f"{n}/{cfg.max_batches} batches observed"
            )
        return CanaryDecision(
            crusher_id, candidate_version, ACTION_WAIT,
            reason, score, coverage, budget or _passing_budget(), jump or _zero_jump(), resource_saving,
        )

    @staticmethod
    def _quality_score(receipts: tuple[TrialBatchReceipt, ...]) -> float:
        """Bounded average loss improvement of shadow over active (positive = better)."""
        gaps = [
            r.active_branch.mean_loss - r.shadow_branch.mean_loss
            for r in receipts
            if r.active_branch.active_count and r.shadow_branch.active_count
        ]
        if not gaps:
            return 0.0
        avg = sum(gaps) / len(gaps)
        # Normalize by the active loss scale to keep the score order-of-one.
        scale = max(1e-9, max(r.active_branch.mean_loss for r in receipts))
        return max(-1.0, min(1.0, avg / scale))

    @staticmethod
    def _resource_saving(receipts: tuple[TrialBatchReceipt, ...], budget: BudgetVerdict | None) -> float:
        """Higher value when the shadow lane is cheap relative to the 3x allowance.

        Promoting stops dual computation entirely, so a cheap shadow lane makes the
        case for an early switch; a lane already near the limit scores near zero.
        """
        if not receipts:
            return 0.0
        limit = budget.limit if budget is not None else 3.0
        ratios = [max(r.resource.time_ratio, r.resource.memory_ratio) for r in receipts]
        worst = max(ratios)
        # Map (0..limit) onto (1..0): low cost -> high saving incentive.
        return max(0.0, min(1.0, 1.0 - worst / max(limit, 1e-9)))


def _zero_jump() -> ParamJump:
    return ParamJump(0.0, 0.0, 0.0, 0.0)


def _passing_budget() -> BudgetVerdict:
    return BudgetVerdict(True, "no_budget_data", 0.0, 0.0, 3.0, 0)
