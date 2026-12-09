from __future__ import annotations

import contextlib
import io
import json
import threading
import unittest
import urllib.request

from cone_crush_align.cli import main as cli_main
from cone_crush_align.coordinator import CrusherPipelineCoordinator
from cone_crush_align.crush_parity_cli import generate_synthetic_crusher_readings
from cone_crush_align.http_api import CrusherApiRouter, make_http_server


class TestCliAndHttpApi(unittest.TestCase):
    def test_http_health_routes_and_unknown_404_via_router(self) -> None:
        coord = CrusherPipelineCoordinator(":memory:")
        router = CrusherApiRouter(coord)

        code_h, health = router.dispatch("GET", "/healthz")
        self.assertEqual(code_h, 200)
        self.assertEqual(health["status"], "ok")

        code_r, routes = router.dispatch("GET", "/routes")
        self.assertEqual(code_r, 200)
        paths = {item["path"] for item in routes["routes"]}
        self.assertIn("/api/v1/crusher/batches", paths)
        self.assertIn("/api/v1/crusher/policies/rollback", paths)

        code_404, missing = router.dispatch("GET", "/api/v1/unknown")
        self.assertEqual(code_404, 404)
        self.assertEqual(missing["error"], "not_found")
        coord.close()

    def test_http_batch_commit_idempotency_and_rollback_cycle(self) -> None:
        coord = CrusherPipelineCoordinator(":memory:")
        router = CrusherApiRouter(coord)
        rows = [r.to_dict() for r in generate_synthetic_crusher_readings(16, seed=12)]
        payload = {
            "batch_id": "http-b1",
            "idempotency_key": "idem-http-b1",
            "window_start_ms": 1_700_000_000_000,
            "window_end_ms": 1_700_000_060_000,
            "batch_size": 6,
            "pad_to_multiple": True,
            "expected_revision": 1,
            "readings": rows,
        }
        code1, res1 = router.dispatch("POST", "/api/v1/crusher/batches", json.dumps(payload).encode("utf-8"))
        self.assertEqual(code1, 200)
        self.assertTrue(res1["committed"])
        self.assertEqual(res1["revision"], 2)

        code_dup, res_dup = router.dispatch("POST", "/api/v1/crusher/batches", json.dumps(payload).encode("utf-8"))
        self.assertEqual(code_dup, 200)
        self.assertTrue(res_dup["deduplicated"])

        code_rb, res_rb = router.dispatch(
            "POST",
            "/api/v1/crusher/policies/rollback",
            json.dumps({"target_checkpoint_revision": 1, "expected_revision": 2, "reason": "api_rb"}).encode("utf-8"),
        )
        self.assertEqual(code_rb, 200)
        self.assertEqual(res_rb["status"], "ROLLED_BACK")
        self.assertIn("http-b1", res_rb["frozen_batch_ids"])

        code_audit, audit = router.dispatch("GET", "/api/v1/crusher/audit?limit=10")
        self.assertEqual(code_audit, 200)
        self.assertGreaterEqual(len(audit["events"]), 2)
        coord.close()

    def test_http_rejects_stale_revision_and_invalid_json(self) -> None:
        coord = CrusherPipelineCoordinator(":memory:")
        router = CrusherApiRouter(coord)

        c_bad, _ = router.dispatch("POST", "/api/v1/crusher/batches", b"{bad-json")
        self.assertEqual(c_bad, 400)

        rows = [r.to_dict() for r in generate_synthetic_crusher_readings(8, seed=9)]
        stale_payload = {"batch_id": "b-stale", "expected_revision": 99, "readings": rows}
        c_stale, res_stale = router.dispatch("POST", "/api/v1/crusher/batches", json.dumps(stale_payload).encode("utf-8"))
        self.assertEqual(c_stale, 409)
        self.assertTrue(res_stale["conflict"])
        coord.close()

    def test_ephemeral_port_http_smoke(self) -> None:
        server, coord = make_http_server(host="127.0.0.1", port=0, db_path=":memory:")
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/v1/crusher/state", timeout=2) as resp:
                self.assertEqual(resp.status, 200)
                body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(body["policy_state"]["policy_version"], "css-overload-v1")
        finally:
            server.shutdown()
            server.server_close()
            coord.close()

    def test_cli_demo_and_bench_commands(self) -> None:
        buf_demo = io.StringIO()
        with contextlib.redirect_stdout(buf_demo):
            rc_demo = cli_main(["demo"])
        self.assertEqual(rc_demo, 0)
        demo_json = json.loads(buf_demo.getvalue())
        self.assertTrue(demo_json["five_way_parity"]["passed"])

        buf_bench = io.StringIO()
        with contextlib.redirect_stdout(buf_bench):
            rc_bench = cli_main(["bench", "--items", "120", "--batch-size", "20"])
        self.assertEqual(rc_bench, 0)
        bench_json = json.loads(buf_bench.getvalue())
        self.assertEqual(bench_json["items"], 120)

    def test_cli_fault_replay_and_fuzz_alias(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["fuzz"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertTrue(parsed["all_passed"])


if __name__ == "__main__":
    unittest.main()
