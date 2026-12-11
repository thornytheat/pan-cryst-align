from __future__ import annotations

import io
import json
from contextlib import redirect_stdout
import threading
import unittest
import urllib.request

from pan_cryst_align.cli import main as cli_main
from pan_cryst_align.cryst_parity.service import generate_synthetic_tow_samples
from pan_cryst_align.http_api import TowApiApplication, build_http_server
from pan_cryst_align.pipeline import PanCrystPipeline


class TestApiAndCli(unittest.TestCase):
    def setUp(self) -> None:
        self.pipeline = PanCrystPipeline(db_path=":memory:")
        self.app = TowApiApplication(self.pipeline)

    def tearDown(self) -> None:
        self.pipeline.close()

    def test_healthz_and_routes_endpoints(self) -> None:
        status_h, body_h = self.app.dispatch("GET", "/healthz")
        self.assertEqual(status_h, 200)
        self.assertEqual(body_h["status"], "ok")
        self.assertEqual(body_h["service"], "pan_cryst_align")

        status_r, body_r = self.app.dispatch("GET", "/routes")
        self.assertEqual(status_r, 200)
        paths = {route["path"] for route in body_r["routes"]}
        self.assertIn("/api/v1/tow/align", paths)
        self.assertIn("/api/v1/tow/checkpoints", paths)
        self.assertIn("/api/v1/tow/retract", paths)
        self.assertIn("/api/v1/tow/rules", paths)

    def test_align_checkpoints_retract_and_rules_http_flow(self) -> None:
        # Register new rule version
        rule_req = json.dumps({"rule_version": "steam-api-v2", "activate": True}).encode("utf-8")
        st_rule, body_rule = self.app.dispatch("POST", "/api/v1/tow/rules", rule_req)
        self.assertEqual(st_rule, 201)
        self.assertEqual(body_rule["rule_version"], "steam-api-v2")

        # Align two consecutive batches
        samples_1 = [s.to_dict() for s in generate_synthetic_tow_samples(count=18, seed=101)]
        req_1 = json.dumps(
            {"batch_key": "api-b1", "line_id": "line-api", "samples": samples_1, "batch_size": 9}
        ).encode("utf-8")
        st_a1, body_a1 = self.app.dispatch("POST", "/api/v1/tow/align", req_1)
        self.assertEqual(st_a1, 200)
        self.assertEqual(body_a1["rule_version"], "steam-api-v2")
        self.assertEqual(body_a1["commit_receipt"]["lock_version"], 1)

        samples_2 = [s.to_dict() for s in generate_synthetic_tow_samples(count=18, seed=202)]
        req_2 = json.dumps(
            {
                "batch_key": "api-b2",
                "line_id": "line-api",
                "samples": samples_2,
                "batch_size": 9,
                "expected_lock_version": 1,
            }
        ).encode("utf-8")
        st_a2, body_a2 = self.app.dispatch("POST", "/api/v1/tow/align", req_2)
        self.assertEqual(st_a2, 200)
        self.assertEqual(body_a2["commit_receipt"]["lock_version"], 2)

        # List checkpoints
        st_c, body_c = self.app.dispatch("GET", "/api/v1/tow/checkpoints?line_id=line-api&limit=10")
        self.assertEqual(st_c, 200)
        self.assertEqual(body_c["count"], 2)

        # Retract late shard from batch 2
        shard_to_retract = body_a2["commit_receipt"]["shard_ids"][0]
        ret_req = json.dumps(
            {
                "retract_key": "ret-api-1",
                "shard_id": shard_to_retract,
                "expected_lock_version": 2,
            }
        ).encode("utf-8")
        st_ret, body_ret = self.app.dispatch("POST", "/api/v1/tow/retract", ret_req)
        self.assertEqual(st_ret, 200)
        self.assertEqual(body_ret["new_lock_version"], 3)

    def test_http_error_mapping_for_bad_request_and_lock_conflict(self) -> None:
        st_bad, _ = self.app.dispatch("POST", "/api/v1/tow/align", b"{bad-json")
        self.assertEqual(st_bad, 400)

        samples = [s.to_dict() for s in generate_synthetic_tow_samples(count=10, seed=303)]
        req = json.dumps(
            {
                "batch_key": "conflict-b1",
                "line_id": "line-conflict",
                "samples": samples,
                "expected_lock_version": 5,
            }
        ).encode("utf-8")
        st_conflict, body_conflict = self.app.dispatch("POST", "/api/v1/tow/align", req)
        self.assertEqual(st_conflict, 409)
        self.assertEqual(body_conflict["code"], "optimistic_lock_conflict")

        st_nf, _ = self.app.dispatch("GET", "/api/v1/unknown")
        self.assertEqual(st_nf, 404)

    def test_routes_expose_batch_status_endpoint(self) -> None:
        status, body = self.app.dispatch("GET", "/routes")
        self.assertEqual(status, 200)
        paths = {route["path"] for route in body["routes"]}
        self.assertIn("/api/v1/tow/batches", paths)

    def test_split_reports_over_http_match_whole_batch(self) -> None:
        samples = [s.to_dict() for s in generate_synthetic_tow_samples(count=30, seed=808)]
        last = None
        for idx in range(3):
            req = json.dumps({
                "batch_key": f"http-rep-{idx}",
                "batch_id": "http-batch",
                "line_id": "line-http",
                "samples": samples[idx * 10 : (idx + 1) * 10],
                "expected_total_samples": 30,
                "expected_shard_count": 3,
            }).encode("utf-8")
            status, last = self.app.dispatch("POST", "/api/v1/tow/align", req)
            self.assertEqual(status, 200)
        assert last is not None
        self.assertTrue(last["batch"]["is_final"])
        self.assertEqual(last["batch"]["total_samples"], 30)

        whole_req = json.dumps({
            "batch_key": "http-whole", "batch_id": "http-whole",
            "line_id": "line-http-whole", "samples": samples,
        }).encode("utf-8")
        st_w, whole = self.app.dispatch("POST", "/api/v1/tow/align", whole_req)
        self.assertEqual(st_w, 200)
        self.assertEqual(last["weights"], whole["weights"])
        self.assertEqual(last["residual_audit"], whole["residual_audit"])

        # Retry of the first report is a replay and does not advance the batch
        retry = json.dumps({
            "batch_key": "http-rep-0", "batch_id": "http-batch", "line_id": "line-http",
            "samples": samples[0:10], "expected_total_samples": 30, "expected_shard_count": 3,
        }).encode("utf-8")
        st_r, body_r = self.app.dispatch("POST", "/api/v1/tow/align", retry)
        self.assertEqual(st_r, 200)
        self.assertTrue(body_r["commit_receipt"]["replayed"])

        st_b, body_b = self.app.dispatch("GET", "/api/v1/tow/batches?batch_id=http-batch")
        self.assertEqual(st_b, 200)
        self.assertEqual(body_b["total_samples"], 30)
        self.assertEqual(body_b["pending_samples"], 0)

        st_missing, _ = self.app.dispatch("GET", "/api/v1/tow/batches?batch_id=absent")
        self.assertEqual(st_missing, 404)

    def test_ephemeral_port_http_server_smoke(self) -> None:
        server = build_http_server("127.0.0.1", 0, self.pipeline)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_cli_demo_and_bench_emit_valid_json(self) -> None:
        buf_demo = io.StringIO()
        with redirect_stdout(buf_demo):
            rc_demo = cli_main(["demo", "--count", "24"])
        self.assertEqual(rc_demo, 0)
        demo_out = json.loads(buf_demo.getvalue())
        self.assertTrue(demo_out["five_mode_parity"]["all_equivalent"])

        buf_bench = io.StringIO()
        with redirect_stdout(buf_bench):
            rc_bench = cli_main(["bench", "--items", "180", "--batches", "6"])
        self.assertEqual(rc_bench, 0)
        bench_out = json.loads(buf_bench.getvalue())
        self.assertGreater(bench_out["metrics"]["throughput_items_per_sec"], 0.0)
        self.assertGreater(bench_out["metrics"]["peak_memory_kb"], 0.0)

    def test_cli_fault_replay_passes_all_scenarios(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["fault-replay"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["report"]["all_passed"])
        self.assertTrue(payload["report"]["five_mode_parity"]["passed"])
        self.assertTrue(payload["report"]["large_offset_cancellation"]["passed"])
        self.assertTrue(payload["report"]["extreme_scale_and_sentinel"]["passed"])
        self.assertTrue(payload["report"]["version_upgrade_isolation"]["passed"])
        self.assertTrue(payload["report"]["late_shard_retraction"]["passed"])


if __name__ == "__main__":
    unittest.main()
