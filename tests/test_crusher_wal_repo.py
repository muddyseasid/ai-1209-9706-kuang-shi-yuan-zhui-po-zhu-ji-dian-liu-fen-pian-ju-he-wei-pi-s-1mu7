from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from cone_crush_align.crusher_wal_repo import BatchCommitRequest, CrusherWalRepository


class TestCrusherWalRepo(unittest.TestCase):
    def _make_req(
        self,
        batch_id: str = "b-1",
        idem: str = "idem-1",
        digest: str = "dig-1",
        expected_rev: int = 1,
        scale_ver: int = 1,
        policy_ver: str = "css-overload-v1",
        gate_status: str = "ACCEPTED",
        w0: float = 0.41,
    ) -> BatchCommitRequest:
        return BatchCommitRequest(
            batch_id=batch_id,
            idempotency_key=idem,
            payload_digest=digest,
            policy_version=policy_ver,
            scale_version=scale_ver,
            expected_revision=expected_rev,
            new_weights=(w0, 0.45, 0.15, 0.05),
            new_bias=-0.19,
            new_means=(24.5, 422.0, 8.6, 955.0),
            new_variances=(15.5, 6300.0, 3.9, 22000.0),
            next_lr=0.078,
            gate_status=gate_status,
            active_samples=16,
            padded_slots=2,
        )

    def test_idempotent_replay_returns_deduplicated_without_advancing_revision(self) -> None:
        repo = CrusherWalRepository(":memory:")
        first = repo.commit_batch(self._make_req())
        self.assertTrue(first.committed)
        self.assertEqual(first.revision, 2)

        replay = repo.commit_batch(self._make_req())
        self.assertFalse(replay.committed)
        self.assertTrue(replay.deduplicated)
        self.assertEqual(replay.status, "DEDUPLICATED")
        self.assertEqual(repo.get_policy_state().revision, 2)
        repo.close()

    def test_idempotency_digest_mismatch_returns_conflict(self) -> None:
        repo = CrusherWalRepository(":memory:")
        repo.commit_batch(self._make_req(digest="dig-a"))
        mismatch = repo.commit_batch(self._make_req(digest="dig-b"))
        self.assertTrue(mismatch.conflict)
        self.assertEqual(mismatch.status, "IDEMPOTENCY_DIGEST_MISMATCH")
        repo.close()

    def test_optimistic_lock_rejects_stale_revision(self) -> None:
        repo = CrusherWalRepository(":memory:")
        repo.commit_batch(self._make_req(batch_id="b-1", idem="i-1", expected_rev=1, scale_ver=1))
        stale = repo.commit_batch(self._make_req(batch_id="b-2", idem="i-2", expected_rev=1, scale_ver=1))
        self.assertFalse(stale.committed)
        self.assertTrue(stale.conflict)
        self.assertEqual(stale.status, "OPTIMISTIC_LOCK_CONFLICT")
        repo.close()

    def test_rollback_freezes_superseded_batches_and_restores_checkpoint(self) -> None:
        repo = CrusherWalRepository(":memory:")
        init_weights = repo.get_policy_state().weights
        repo.commit_batch(self._make_req(batch_id="b-1", idem="i-1", expected_rev=1, scale_ver=1, w0=0.51))
        repo.commit_batch(self._make_req(batch_id="b-2", idem="i-2", expected_rev=2, scale_ver=2, w0=0.61))

        rb = repo.rollback_policy(target_checkpoint_revision=1, reason="bad_liner_batch")
        self.assertTrue(rb.committed)
        self.assertEqual(rb.status, "ROLLED_BACK")
        self.assertEqual(rb.policy_state.weights, init_weights)
        self.assertEqual(set(rb.frozen_batch_ids), {"b-1", "b-2"})
        self.assertTrue(repo.is_batch_frozen("b-1"))
        self.assertTrue(repo.is_batch_frozen("b-2"))

        recommit = repo.commit_batch(
            self._make_req(batch_id="b-1", idem="i-1-new", expected_rev=rb.revision, scale_ver=rb.policy_state.scale_version)
        )
        self.assertTrue(recommit.frozen)
        self.assertEqual(recommit.status, "FROZEN_BATCH")
        repo.close()

    def test_late_batch_retraction_freezes_dependent_checkpoints(self) -> None:
        repo = CrusherWalRepository(":memory:")
        c1 = repo.commit_batch(self._make_req(batch_id="b-1", idem="i-1", expected_rev=1, scale_ver=1, w0=0.44))
        c2 = repo.commit_batch(self._make_req(batch_id="b-2", idem="i-2", expected_rev=2, scale_ver=2, w0=0.55))
        self.assertTrue(c1.committed and c2.committed)

        ret = repo.retract_batch("b-2", reason="late_probe_fault")
        self.assertTrue(ret.committed)
        self.assertEqual(ret.policy_state.weights[0], 0.44)
        self.assertTrue(repo.is_batch_frozen("b-2"))
        self.assertFalse(repo.is_batch_frozen("b-1"))
        repo.close()

    def test_wal_file_persistence_and_quarantined_commit_keeps_weights_intact(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = Path(tmpdir) / "ledger.sqlite3"
            repo = CrusherWalRepository(str(db_file))
            before = repo.get_policy_state()
            q = repo.commit_batch(self._make_req(batch_id="b-q", idem="i-q", gate_status="QUARANTINED", w0=0.99))
            self.assertFalse(q.committed)
            self.assertEqual(q.status, "QUARANTINED")
            after = repo.get_policy_state()
            self.assertEqual(before.weights, after.weights)
            self.assertEqual(before.scale_version, after.scale_version)
            audit = repo.get_audit_trail()
            self.assertEqual(len(audit["commits"]), 1)
            self.assertEqual(audit["commits"][0]["gate_status"], "QUARANTINED")
            repo.close()


if __name__ == "__main__":
    unittest.main()
