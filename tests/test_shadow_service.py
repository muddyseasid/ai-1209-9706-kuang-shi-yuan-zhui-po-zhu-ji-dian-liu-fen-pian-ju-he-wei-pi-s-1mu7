from __future__ import annotations

import json
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor

from cone_crush_align.crusher_wal_repo.service import DEFAULT_POLICY
from cone_crush_align.crush_parity_cli import generate_synthetic_crusher_readings
from cone_crush_align.shadow_trial.contracts import (
    BRANCH_ACTIVE,
    TRIAL_ABORTED,
    TRIAL_PROMOTED,
    TRIAL_REJECTED,
    TRIAL_RUNNING,
    CandidateSpec,
)
from cone_crush_align.shadow_trial.scheduler import (
    ACTION_PROMOTE,
    ACTION_REJECT,
    ACTION_WAIT,
    CanaryScheduler,
    SchedulerConfig,
)
from cone_crush_align.shadow_trial.engine import inject_rare_regimes
from cone_crush_align.shadow_trial.service import ShadowTrialError, ShadowTrialService
from cone_crush_align.shadow_trial.store import VersionPinConflict


def _spec(version: str = "css-overload-v2", **over) -> CandidateSpec:
    base = dict(
        candidate_version=version,
        base_version=DEFAULT_POLICY.policy_version,
        learning_rate=0.08,
        lr_decay=0.985,
        ewma_alpha=0.25,
        l2_penalty=0.005,
        max_grad_norm=2.5,
        min_scale_floor=1e-6,
        scale_multipliers=(1.0, 1.0, 1.0, 1.0),
    )
    base.update(over)
    return CandidateSpec(**base)


def _service(**kw) -> ShadowTrialService:
    kw.setdefault(
        "scheduler",
        CanaryScheduler(SchedulerConfig(min_batches=2, max_batches=5, promote_coverage=0.5,
                                        max_jump_overall=4.0, quality_min_batches=5)),
    )
    svc = ShadowTrialService(**kw)
    svc.register_crusher("CRUSHER-01", DEFAULT_POLICY)
    return svc


class TestShadowServiceLifecycle(unittest.TestCase):
    def test_start_requires_matching_base_and_is_idempotent_guard(self) -> None:
        svc = _service()
        svc.start_trial("CRUSHER-01", _spec())
        with self.assertRaises(ShadowTrialError) as ctx:
            svc.start_trial("CRUSHER-01", _spec())
        self.assertEqual(ctx.exception.status_code, 409)

        bad = _spec(version="css-overload-vX", base_version="mismatch-v9")
        with self.assertRaises(ShadowTrialError) as ctx2:
            svc.start_trial("CRUSHER-01", bad)
        self.assertEqual(ctx2.exception.status_code, 409)

    def test_unknown_crusher_and_missing_trial(self) -> None:
        svc = _service()
        with self.assertRaises(ShadowTrialError) as ctx:
            svc.submit_trial_batch("NOPE", "v2", "B", generate_synthetic_crusher_readings(8))
        self.assertEqual(ctx.exception.status_code, 404)
        with self.assertRaises(ShadowTrialError) as ctx2:
            svc.submit_trial_batch("CRUSHER-01", "ghost", "B", generate_synthetic_crusher_readings(8))
        self.assertEqual(ctx2.exception.status_code, 404)

    def test_empty_batch_rejected(self) -> None:
        svc = _service()
        svc.start_trial("CRUSHER-01", _spec())
        with self.assertRaises(ShadowTrialError) as ctx:
            svc.submit_trial_batch("CRUSHER-01", "css-overload-v2", "B", [])
        self.assertEqual(ctx.exception.status_code, 400)


class TestOfficialReceiptAndIsolation(unittest.TestCase):
    def test_official_receipt_always_active_branch_until_promotion(self) -> None:
        svc = _service()
        spec = _spec()
        svc.start_trial("CRUSHER-01", spec)
        for i in range(3):
            resp = svc.submit_trial_batch(
                "CRUSHER-01", spec.candidate_version, f"B{i}",
                generate_synthetic_crusher_readings(120, seed=30 + i), auto_schedule=False,
            )
            receipt = resp["receipt"]
            self.assertEqual(receipt["official_branch"], BRANCH_ACTIVE)
            self.assertEqual(receipt["active_branch"]["policy_version"], "css-overload-v1")
            self.assertEqual(receipt["shadow_branch"]["policy_version"], "css-overload-v2")
        # In-service version unchanged while trials run.
        self.assertEqual(svc.store.active_version("CRUSHER-01"), "css-overload-v1")

    def test_concurrent_trials_never_mutate_in_service_parameters(self) -> None:
        svc = _service()
        before = svc.store.get_active_policy("CRUSHER-01")
        specs = [_spec(f"css-overload-v2-{i}") for i in range(4)]
        for s in specs:
            svc.start_trial("CRUSHER-01", s)

        def worker(s: CandidateSpec) -> None:
            for i in range(4):
                svc.submit_trial_batch(
                    "CRUSHER-01", s.candidate_version, f"{s.candidate_version}-B{i}",
                    generate_synthetic_crusher_readings(100, seed=hash(s.candidate_version) % 999 + i),
                    auto_schedule=False,
                )

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(worker, specs))

        after = svc.store.get_active_policy("CRUSHER-01")
        self.assertEqual(after, before)
        # Each candidate keeps an independent shadow head.
        heads = {s.candidate_version: svc.store.get_trial("CRUSHER-01", s.candidate_version).shadow_policy
                 for s in specs}
        self.assertEqual(len({id(h) for h in heads.values()}), 4)


class TestVersionPinning(unittest.TestCase):
    def test_pin_conflict_on_cross_version_resubmission(self) -> None:
        svc = _service()
        svc.start_trial("CRUSHER-01", _spec("v-a"))
        svc.start_trial("CRUSHER-01", _spec("v-b"))
        svc.store.pin_version("CRUSHER-01", "BATCH-1", "v-a")
        with self.assertRaises(VersionPinConflict):
            svc.store.pin_version("CRUSHER-01", "BATCH-1", "v-b")
        # Re-pinning to the same version is allowed (idempotent retry).
        self.assertEqual(svc.store.pin_version("CRUSHER-01", "BATCH-1", "v-a"), "v-a")

    def test_resubmitted_batch_under_other_version_returns_409(self) -> None:
        svc = _service()
        svc.start_trial("CRUSHER-01", _spec("v-a"))
        svc.start_trial("CRUSHER-01", _spec("v-b"))
        rows = generate_synthetic_crusher_readings(64, seed=5)
        svc.submit_trial_batch("CRUSHER-01", "v-a", "SHARED-BATCH", rows, auto_schedule=False)
        with self.assertRaises(ShadowTrialError) as ctx:
            svc.submit_trial_batch("CRUSHER-01", "v-b", "SHARED-BATCH", rows, auto_schedule=False)
        self.assertEqual(ctx.exception.status_code, 409)


class TestSchedulingAndPromotion(unittest.TestCase):
    def test_good_candidate_promotes_and_switches_active_version(self) -> None:
        svc = _service()
        spec = _spec()
        svc.start_trial("CRUSHER-01", spec)
        actions = []
        i = 0
        while i < 5:
            rows = inject_rare_regimes(generate_synthetic_crusher_readings(150, seed=70 + i), seed=i)
            resp = svc.submit_trial_batch(
                "CRUSHER-01", spec.candidate_version, f"B{i}", rows,
            )
            if "decision" in resp:
                actions.append(resp["decision"]["action"])
            if resp["trial"]["state"] in {TRIAL_PROMOTED, TRIAL_REJECTED, TRIAL_ABORTED}:
                break
            i += 1
        self.assertIn(ACTION_PROMOTE, actions)
        self.assertEqual(svc.store.active_version("CRUSHER-01"), spec.candidate_version)
        trial = svc.get_trial("CRUSHER-01", spec.candidate_version, include_receipts=False)
        self.assertEqual(trial["state"], TRIAL_PROMOTED)
        # After promotion, further trial batches are refused.
        with self.assertRaises(ShadowTrialError) as ctx:
            svc.submit_trial_batch("CRUSHER-01", spec.candidate_version, "BZ",
                                   generate_synthetic_crusher_readings(50))
        self.assertEqual(ctx.exception.status_code, 409)

    def test_wait_then_promote_decision_ordering(self) -> None:
        svc = _service()
        spec = _spec()
        svc.start_trial("CRUSHER-01", spec)
        first = svc.submit_trial_batch("CRUSHER-01", spec.candidate_version, "B0",
                                       generate_synthetic_crusher_readings(150, seed=2))
        # min_batches=2 means the first batch must WAIT rather than switch.
        self.assertEqual(first["decision"]["action"], ACTION_WAIT)

    def test_manual_promotion_blocked_for_rejected_candidate(self) -> None:
        svc = _service()
        spec = _spec(scale_multipliers=(10.0, 10.0, 10.0, 10.0))
        svc.start_trial("CRUSHER-01", spec)
        resp = svc.submit_trial_batch("CRUSHER-01", spec.candidate_version, "B0",
                                      generate_synthetic_crusher_readings(120, seed=4))
        self.assertEqual(resp["decision"]["action"], ACTION_REJECT)
        with self.assertRaises(ShadowTrialError):
            svc.manual_promote("CRUSHER-01", spec.candidate_version)

    def test_abort_retains_old_version(self) -> None:
        svc = _service()
        spec = _spec()
        svc.start_trial("CRUSHER-01", spec)
        svc.abort_trial("CRUSHER-01", spec.candidate_version)
        self.assertEqual(svc.store.active_version("CRUSHER-01"), "css-overload-v1")
        self.assertEqual(svc.get_trial("CRUSHER-01", spec.candidate_version)["state"], TRIAL_ABORTED)


class TestAuditEvidence(unittest.TestCase):
    def test_every_transition_has_immutable_audit_evidence(self) -> None:
        svc = _service()
        spec = _spec()
        svc.start_trial("CRUSHER-01", spec)
        for i in range(3):
            svc.submit_trial_batch("CRUSHER-01", spec.candidate_version, f"B{i}",
                                   generate_synthetic_crusher_readings(120, seed=90 + i))
        audit = svc.audit_trail(limit=50)["events"]
        types = {e["event_type"] for e in audit}
        self.assertIn("SHADOW_TRIAL_REGISTERED", types)
        self.assertIn("SHADOW_BATCH_DUAL_COMPUTED", types)
        # Event ids are monotonic and the trail is newest-first.
        ids = [e["event_id"] for e in audit]
        self.assertEqual(ids, sorted(ids, reverse=True))
        # Evidence is JSON-serializable (operator console / export requirement).
        json.dumps(audit, ensure_ascii=False)


if __name__ == "__main__":
    unittest.main()
