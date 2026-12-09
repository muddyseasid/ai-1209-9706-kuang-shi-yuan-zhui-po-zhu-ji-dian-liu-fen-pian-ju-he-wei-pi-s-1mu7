from __future__ import annotations

import unittest

from cone_crush_align.crusher_wal_repo.service import DEFAULT_POLICY
from cone_crush_align.crush_parity_cli import generate_synthetic_crusher_readings
from cone_crush_align.shadow_trial.budget import BudgetGuard
from cone_crush_align.shadow_trial.contracts import CandidateSpec, TrialBatchReceipt
from cone_crush_align.shadow_trial.engine import inject_rare_regimes
from cone_crush_align.shadow_trial.scheduler import CanaryScheduler, SchedulerConfig
from cone_crush_align.shadow_trial.service import ShadowTrialService
from cone_crush_align.shadow_trial.store import ShadowTrialStore


def _spec(version: str) -> CandidateSpec:
    return CandidateSpec(
        candidate_version=version, base_version=DEFAULT_POLICY.policy_version,
        learning_rate=0.08, lr_decay=0.985, ewma_alpha=0.25, l2_penalty=0.005,
        max_grad_norm=2.5, min_scale_floor=1e-6,
    )


class _ForcedBreachGuard(BudgetGuard):
    """Drives the shadow/single ratio to ~4x on the time dimension."""

    def observe(self, active_elapsed_ms, shadow_elapsed_ms, active_peak_kb, shadow_peak_kb):  # type: ignore[override]
        return super().observe(
            active_elapsed_ms, max(active_elapsed_ms, 1e-3) * 4.0,
            active_peak_kb, shadow_peak_kb,
        )


class TestThousandReadingBudget(unittest.TestCase):
    def test_dual_compute_on_thousand_readings_stays_under_3x_in_practice(self) -> None:
        """Sanity: two normal lanes over ~1000 readings are roughly equal cost (<3x)."""
        svc = ShadowTrialService()
        svc.register_crusher("C1", DEFAULT_POLICY)
        svc.start_trial("C1", _spec("v2"))
        resp = svc.submit_trial_batch(
            "C1", "v2", "THOUSAND-1",
            generate_synthetic_crusher_readings(1000, seed=101), auto_schedule=False,
        )
        receipt = resp["receipt"]
        self.assertTrue(receipt["budget"]["passed"])
        self.assertLess(receipt["resource"]["time_ratio"], 3.0)
        self.assertLess(receipt["resource"]["memory_ratio"], 3.0)
        # Both lanes really processed the full payload.
        self.assertEqual(receipt["active_branch"]["active_count"],
                         receipt["shadow_branch"]["active_count"])
        self.assertGreaterEqual(receipt["active_branch"]["active_count"], 900)

    def test_forced_3x_breach_retains_old_version(self) -> None:
        store = ShadowTrialStore()
        svc = ShadowTrialService(
            store=store,
            scheduler=CanaryScheduler(SchedulerConfig(min_batches=2, max_batches=8, quality_min_batches=9)),
        )
        svc.register_crusher("C2", DEFAULT_POLICY)
        svc.start_trial("C2", _spec("v-costly"))
        svc._guards[("C2", "v-costly")] = _ForcedBreachGuard()

        final_action = None
        for i in range(4):
            resp = svc.submit_trial_batch(
                "C2", "v-costly", f"B{i}",
                generate_synthetic_crusher_readings(500, seed=200 + i),
            )
            if "decision" in resp:
                final_action = resp["decision"]["action"]
                if final_action == "REJECT":
                    break
        self.assertEqual(final_action, "REJECT")
        # The in-service version is retained unchanged.
        self.assertEqual(store.active_version("C2"), DEFAULT_POLICY.policy_version)
        trial = store.get_trial("C2", "v-costly")
        self.assertEqual(trial.state, "REJECTED")
        # The breaching receipt records the exact ratio evidence.
        breach_receipts = [r for r in trial.receipts if not r.budget.passed]
        self.assertTrue(breach_receipts)
        self.assertGreater(breach_receipts[0].budget.smoothed_time_ratio, 3.0)

    def test_each_crusher_scheduled_independently(self) -> None:
        store = ShadowTrialStore()
        svc = ShadowTrialService(
            store=store,
            scheduler=CanaryScheduler(SchedulerConfig(
                min_batches=2, max_batches=4, promote_coverage=0.4,
                max_jump_overall=4.0, quality_min_batches=9,
            )),
        )
        for cid in ("C-A", "C-B", "C-C"):
            svc.register_crusher(cid, DEFAULT_POLICY)
            svc.start_trial(cid, _spec(f"{cid}-v2"))
        # C-B gets the costly guard; the others run normally.
        svc._guards[("C-B", "C-B-v2")] = _ForcedBreachGuard()

        for i in range(5):
            for cid in ("C-A", "C-B", "C-C"):
                ver = f"{cid}-v2"
                if store.get_trial(cid, ver).state in {"PROMOTED", "REJECTED", "ABORTED"}:
                    continue
                rows = generate_synthetic_crusher_readings(200, seed=300 + i)
                # Healthy crushers see the rare-regime mix so coverage can mature;
                # the costly C-B is rejected on budget before coverage matters.
                if cid != "C-B":
                    rows = inject_rare_regimes(rows, seed=10 + i)
                svc.submit_trial_batch(cid, ver, f"{cid}-B{i}", rows)
        self.assertEqual(store.active_version("C-B"), DEFAULT_POLICY.policy_version)
        # At least one healthy crusher was promoted by the system without an operator.
        promoted = [cid for cid in ("C-A", "C-C") if store.active_version(cid).endswith("-v2")]
        self.assertTrue(promoted, "scheduler should auto-promote at least one healthy crusher")


if __name__ == "__main__":
    unittest.main()
