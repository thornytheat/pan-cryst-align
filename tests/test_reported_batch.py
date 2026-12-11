from __future__ import annotations

import json
from pathlib import Path
import tempfile
import time
import tracemalloc
import unittest

from pan_cryst_align.cryst_parity.service import generate_synthetic_tow_samples
from pan_cryst_align.fiber_vault.contracts import (
    CheckpointPolicy,
    IdempotencyConflictError,
)
from pan_cryst_align.pipeline import PanCrystPipeline
from pan_cryst_align.steam_norm.contracts import NormRuleSpec


def _whole(pipeline: PanCrystPipeline, samples: list, line: str = "line-A", **kw) -> object:
    return pipeline.align_samples(samples, "whole-batch", line, **kw)


class TestReportedBatchAggregation(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db = str(Path(self._tmp.name) / "vault.sqlite3")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_split_reports_match_whole_batch_weights_and_residuals(self) -> None:
        samples = generate_synthetic_tow_samples(count=48, seed=4101)
        ref_pipe = PanCrystPipeline(":memory:")
        whole = _whole(ref_pipe, samples)
        ref_pipe.close()

        pipe = PanCrystPipeline(self.db, checkpoint_policy=CheckpointPolicy(mode="on_complete"))
        parts = [samples[i : i + 12] for i in range(0, 48, 12)]
        last = None
        for idx, part in enumerate(parts):
            last = pipe.align_samples(
                part, f"rep-{idx}", "line-split", batch_id="B-split",
                expected_total_samples=48, expected_shard_count=4,
            )
        assert last is not None
        self.assertEqual(whole.weights.intercept, last.weights.intercept)
        self.assertEqual(whole.weights.coefficients, last.weights.coefficients)
        self.assertEqual(whole.weights.moments_digest, last.weights.moments_digest)
        self.assertEqual(whole.residual_audit, last.residual_audit)
        self.assertTrue(last.batch_summary["is_final"])
        pipe.close()

    def test_interrupted_run_resumes_without_losing_received_tows(self) -> None:
        samples = generate_synthetic_tow_samples(count=60, seed=4102)
        pipe = PanCrystPipeline(self.db, checkpoint_policy=CheckpointPolicy(mode="on_complete"))
        pipe.align_samples(samples[0:20], "r0", "line-A", batch_id="B1", expected_total_samples=60)
        pipe.align_samples(samples[20:40], "r1", "line-A", batch_id="B1", expected_total_samples=60)
        pipe.close()  # simulated outage after 2 of 3 shards

        resumed = PanCrystPipeline(self.db, checkpoint_policy=CheckpointPolicy(mode="on_complete"))
        self.assertEqual(resumed.get_batch_state("B1").total_samples, 40)  # nothing lost
        out = resumed.align_samples(samples[40:60], "r2", "line-A", batch_id="B1", expected_total_samples=60)
        self.assertEqual(out.batch_summary["total_samples"], 60)
        self.assertTrue(out.commit_receipt.checkpoint_written)

        ref = PanCrystPipeline(":memory:")
        whole = _whole(ref, samples)
        ref.close()
        self.assertEqual(out.weights.intercept, whole.weights.intercept)
        self.assertEqual(out.weights.coefficients, whole.weights.coefficients)
        self.assertEqual(out.residual_audit, whole.residual_audit)
        resumed.close()

    def test_retry_returns_original_result_and_does_not_double_count(self) -> None:
        samples = generate_synthetic_tow_samples(count=32, seed=4103)
        pipe = PanCrystPipeline(self.db)
        first = pipe.align_samples(samples[0:16], "same-key", "line-A", batch_id="B2", expected_total_samples=32)
        n_before = pipe.get_batch_state("B2").total_samples
        retry = pipe.align_samples(samples[0:16], "same-key", "line-A", batch_id="B2", expected_total_samples=32)
        self.assertTrue(retry.commit_receipt.replayed)
        self.assertEqual(retry.commit_receipt.checkpoint_id, first.commit_receipt.checkpoint_id)
        self.assertEqual(retry.weights.intercept, first.weights.intercept)
        self.assertEqual(retry.residual_audit, first.residual_audit)
        self.assertEqual(pipe.get_batch_state("B2").total_samples, n_before)
        pipe.close()

    def test_retry_with_altered_payload_is_rejected(self) -> None:
        samples = generate_synthetic_tow_samples(count=16, seed=4104)
        pipe = PanCrystPipeline(self.db)
        pipe.align_samples(samples, "fixed-key", "line-A", batch_id="B3")
        with self.assertRaises(IdempotencyConflictError):
            pipe.align_samples(samples[:8], "fixed-key", "line-A", batch_id="B3")
        pipe.close()

    def test_rule_switch_re_normalizes_received_tows_on_same_basis(self) -> None:
        samples = generate_synthetic_tow_samples(count=60, seed=4105)
        pipe = PanCrystPipeline(self.db)
        for idx in range(2):
            pipe.align_samples(samples[idx * 20 : (idx + 1) * 20], f"p{idx}", "line-A",
                               batch_id="B4", expected_total_samples=60)
        pipe.register_rule(NormRuleSpec(rule_version="steam-v2026.9"), activate=True)
        out = pipe.align_samples(samples[40:60], "p2", "line-A", batch_id="B4",
                                 rule_version="steam-v2026.9", expected_total_samples=60)
        self.assertTrue(out.batch_summary["rule_version_reset"])
        self.assertEqual(out.stats_summary["active_count"], 60)  # all received tows kept
        ref = PanCrystPipeline(":memory:")
        whole = _whole(ref, samples, rule_version="steam-v2026.9")
        ref.close()
        self.assertEqual(out.weights.intercept, whole.weights.intercept)
        self.assertEqual(out.residual_audit, whole.residual_audit)
        pipe.close()

    def test_checkpoint_policy_defers_writes_until_completion(self) -> None:
        samples = generate_synthetic_tow_samples(count=40, seed=4106)
        pipe = PanCrystPipeline(self.db, checkpoint_policy=CheckpointPolicy(mode="on_complete"))
        writes = []
        for idx in range(4):
            out = pipe.align_samples(samples[idx * 10 : (idx + 1) * 10], f"d{idx}", "line-A",
                                     batch_id="B5", expected_shard_count=4)
            writes.append(out.commit_receipt.checkpoint_written)
            if idx < 3:
                self.assertGreaterEqual(out.commit_receipt.pending_samples, 0)
        self.assertTrue(writes[0])  # first report establishes a baseline snapshot
        self.assertEqual(writes[1:3], [False, False])  # intermediates do not rewrite
        self.assertTrue(writes[3])  # completion persists
        ckpts = pipe.list_checkpoints("line-A")
        self.assertEqual(len(ckpts), 2)  # first snapshot + completion
        self.assertEqual(ckpts[0].active_count, 40)  # newest is full batch
        pipe.close()

    def test_adaptive_policy_writes_within_sample_threshold(self) -> None:
        samples = generate_synthetic_tow_samples(count=60, seed=4107)
        pipe = PanCrystPipeline(
            self.db,
            checkpoint_policy=CheckpointPolicy(
                mode="adaptive", max_pending_samples=25, min_pending_samples=25, max_interval_ms=10**9,
            ),
        )
        writes = []
        for idx in range(6):
            out = pipe.align_samples(samples[idx * 10 : (idx + 1) * 10], f"a{idx}", "line-A",
                                     batch_id="B6", expected_shard_count=6)
            writes.append(out.commit_receipt.checkpoint_written)
        self.assertTrue(writes[0])  # first report always establishes a baseline
        self.assertTrue(any(writes[1:]))  # but not every report
        self.assertLess(sum(writes), len(writes))
        self.assertTrue(writes[-1])  # completion always persists
        pipe.close()

    def test_thousand_tows_stay_within_latency_and_memory_budget(self) -> None:
        samples = generate_synthetic_tow_samples(count=1000, seed=4108)
        pipe = PanCrystPipeline(
            self.db,
            checkpoint_policy=CheckpointPolicy(mode="adaptive", max_pending_samples=128),
        )
        latencies: list[float] = []
        tracemalloc.start()
        try:
            for idx in range(0, 1000, 50):
                t0 = time.perf_counter()
                pipe.align_samples(samples[idx : idx + 50], f"perf-{idx}", "line-perf",
                                   batch_id="B-perf", expected_total_samples=1000)
                latencies.append((time.perf_counter() - t0) * 1000.0)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        latencies.sort()
        p95 = latencies[int(len(latencies) * 0.95)]
        self.assertLess(p95, 1500.0)
        self.assertLess(peak / 1024.0, 64 * 1024.0)
        state = pipe.get_batch_state("B-perf")
        self.assertEqual(state.total_samples, 1000)
        self.assertLessEqual(len(pipe.list_checkpoints("line-perf")), 20)
        pipe.close()

    def test_simple_single_report_keeps_legacy_shape(self) -> None:
        samples = generate_synthetic_tow_samples(count=24, seed=4109)
        pipe = PanCrystPipeline(self.db)
        out = pipe.align_samples(samples, "single", "line-A")
        payload = out.to_dict()
        for key in ("intake", "normalization", "spinneret_gate", "reduction", "weights",
                    "residual_audit", "commit_receipt", "batch"):
            self.assertIn(key, payload)
        self.assertFalse(out.commit_receipt.replayed)
        self.assertTrue(out.commit_receipt.checkpoint_written)
        pipe.close()


if __name__ == "__main__":
    unittest.main()
