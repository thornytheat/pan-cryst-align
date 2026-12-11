from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from pan_cryst_align.fiber_vault.contracts import (
    IdempotencyConflictError,
    OptimisticLockError,
    RetractionNotFoundError,
)
from pan_cryst_align.fiber_vault.service import FiberVaultService
from pan_cryst_align.steam_norm.contracts import NormRuleSpec
from pan_cryst_align.stretch_accum.contracts import CalibrationWeights


def _weights(rule_version: str, intercept: float, digest: str) -> CalibrationWeights:
    return CalibrationWeights(
        rule_version=rule_version,
        intercept=intercept,
        coefficients=(0.5, -0.2, 1.4, 0.1, -0.3, -0.15),
        ridge_alpha=0.05,
        step_count=1,
        moments_digest=digest,
    )


class TestFiberVaultService(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self._tmp.name) / "vault.sqlite3")
        self.vault = FiberVaultService(db_path=self.db_path)

    def tearDown(self) -> None:
        self.vault.close()
        self._tmp.cleanup()

    def test_sqlite_wal_mode_enabled_on_disk_database(self) -> None:
        self.assertEqual(self.vault.journal_mode(), "wal")

    def test_rule_version_registration_and_activation_switch(self) -> None:
        r1 = self.vault.register_rule(NormRuleSpec(rule_version="steam-v1"), activate=True)
        self.assertTrue(r1.is_active)
        self.assertEqual(self.vault.get_active_rule().rule_version, "steam-v1")

        self.vault.register_rule(NormRuleSpec(rule_version="steam-v2"), activate=True)
        self.assertEqual(self.vault.get_active_rule().rule_version, "steam-v2")
        self.assertEqual(len(self.vault.list_rules()), 2)

    def test_idempotent_commit_replay_and_payload_conflict_detection(self) -> None:
        w1 = _weights("steam-v1", 55.2, "digest-aaa")
        rcpt1 = self.vault.commit_checkpoint(
            batch_key="batch-001",
            line_id="line-A",
            weights=w1,
            active_count=24,
            shard_ids=("sh-001", "sh-002"),
            expected_lock_version=0,
        )
        self.assertFalse(rcpt1.replayed)
        self.assertEqual(rcpt1.lock_version, 1)

        # Identical replay returns cached receipt without incrementing lock_version
        rcpt2 = self.vault.commit_checkpoint(
            batch_key="batch-001",
            line_id="line-A",
            weights=w1,
            active_count=24,
            shard_ids=("sh-001", "sh-002"),
            expected_lock_version=0,
        )
        self.assertTrue(rcpt2.replayed)
        self.assertEqual(rcpt2.checkpoint_id, rcpt1.checkpoint_id)
        self.assertEqual(rcpt2.lock_version, 1)

        # Same batch_key with altered payload raises IdempotencyConflictError
        w_diff = _weights("steam-v1", 56.0, "digest-bbb")
        with self.assertRaises(IdempotencyConflictError):
            self.vault.commit_checkpoint(
                batch_key="batch-001",
                line_id="line-A",
                weights=w_diff,
                active_count=24,
                shard_ids=("sh-001",),
            )

    def test_optimistic_lock_rejects_stale_writer_version(self) -> None:
        self.vault.commit_checkpoint(
            batch_key="b-1",
            line_id="line-A",
            weights=_weights("steam-v1", 54.0, "d-1"),
            active_count=12,
            shard_ids=("sh-a",),
            expected_lock_version=0,
        )
        with self.assertRaises(OptimisticLockError):
            self.vault.commit_checkpoint(
                batch_key="b-2",
                line_id="line-A",
                weights=_weights("steam-v1", 55.0, "d-2"),
                active_count=12,
                shard_ids=("sh-b",),
                expected_lock_version=0,
            )

    def test_late_shard_retraction_rolls_back_atomically_and_replays_idempotently(self) -> None:
        w1 = _weights("steam-v1", 53.5, "digest-v1")
        w2 = _weights("steam-v1", 61.8, "digest-v2")
        self.vault.commit_checkpoint("b-1", "line-A", w1, 20, ("sh-1",), expected_lock_version=0)
        c2 = self.vault.commit_checkpoint("b-2", "line-A", w2, 24, ("sh-2-late",), expected_lock_version=1)
        self.assertEqual(c2.lock_version, 2)

        ret1 = self.vault.retract_shard("ret-001", "sh-2-late", expected_lock_version=2)
        self.assertFalse(ret1.replayed)
        self.assertEqual(ret1.new_lock_version, 3)

        active = self.vault.get_active_checkpoint("line-A")
        self.assertIsNotNone(active)
        assert active is not None
        self.assertEqual(active.moments_digest, "digest-v1")
        self.assertAlmostEqual(active.intercept, 53.5, places=6)
        self.assertEqual(active.lock_version, 3)

        # Idempotent replay of retraction
        ret2 = self.vault.retract_shard("ret-001", "sh-2-late", expected_lock_version=2)
        self.assertTrue(ret2.replayed)
        self.assertEqual(ret2.restored_checkpoint_id, ret1.restored_checkpoint_id)

    def test_retract_unknown_shard_or_stale_lock_raises_errors(self) -> None:
        with self.assertRaises(RetractionNotFoundError):
            self.vault.retract_shard("ret-missing", "sh-nonexistent")

        self.vault.commit_checkpoint(
            "b-1", "line-B", _weights("steam-v1", 52.0, "d-b1"), 10, ("sh-b1",)
        )
        with self.assertRaises(OptimisticLockError):
            self.vault.retract_shard("ret-stale", "sh-b1", expected_lock_version=99)

    def test_apply_report_accumulates_samples_idempotently(self) -> None:
        payload = {"batch_key": "r-1", "line_id": "line-C", "weights": {}, "residual_audit": {}, "batch": {}}
        resp, receipt, replayed = self.vault.apply_report(
            batch_id="batch-C", report_key="r-1", batch_key="r-1", line_id="line-C",
            rule_version="steam-v1", payload_hash="h1",
            samples=[{"sample_id": f"s{i}"} for i in range(3)],
            shard_ids=("r-1-sh-0000",), weights=_weights("steam-v1", 50.0, "d-C1"),
            active_count=3, commit=True, response_payload=payload,
        )
        self.assertFalse(replayed)
        self.assertEqual(resp["commit_receipt"]["lock_version"], 1)
        self.assertEqual(self.vault.batch_sample_count("batch-C"), 3)

        # Retry returns the original cached response and does not re-add samples
        retry_payload, retry_receipt, replayed2 = self.vault.apply_report(
            batch_id="batch-C", report_key="r-1", batch_key="r-1", line_id="line-C",
            rule_version="steam-v1", payload_hash="h1",
            samples=[{"sample_id": f"s{i}"} for i in range(3)],
            shard_ids=("r-1-sh-0000",), weights=_weights("steam-v1", 50.0, "d-C1"),
            active_count=3, commit=True, response_payload=payload,
        )
        self.assertTrue(replayed2)
        self.assertEqual(retry_receipt.lock_version, 1)
        self.assertEqual(self.vault.batch_sample_count("batch-C"), 3)

        # Altered payload for the same report key is a conflict
        with self.assertRaises(IdempotencyConflictError):
            self.vault.apply_report(
                batch_id="batch-C", report_key="r-1", batch_key="r-1", line_id="line-C",
                rule_version="steam-v1", payload_hash="different",
                samples=[], shard_ids=(), weights=_weights("steam-v1", 50.0, "d-C1"),
                active_count=0, commit=False, response_payload=payload,
            )

    def test_deferred_commit_reports_pending_samples(self) -> None:
        payload = {"batch": {}}
        _, receipt, _ = self.vault.apply_report(
            batch_id="batch-D", report_key="r-1", batch_key="r-1", line_id="line-D",
            rule_version="steam-v1", payload_hash="h1",
            samples=[{"sample_id": f"s{i}"} for i in range(4)],
            shard_ids=("r-1-sh-0000",), weights=_weights("steam-v1", 50.0, "d-D1"),
            active_count=4, commit=False, response_payload=payload,
        )
        self.assertFalse(receipt.checkpoint_written)
        self.assertEqual(receipt.pending_samples, 4)
        self.assertIsNone(self.vault.get_active_checkpoint("line-D"))
        state = self.vault.get_batch_state("batch-D")
        self.assertIsNotNone(state)
        self.assertEqual(state.total_samples, 4)
        self.assertEqual(state.committed_samples, 0)


if __name__ == "__main__":
    unittest.main()
