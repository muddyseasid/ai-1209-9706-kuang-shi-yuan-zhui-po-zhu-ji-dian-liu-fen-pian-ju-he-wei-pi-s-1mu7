from __future__ import annotations

import json
import unittest

from cone_crush_align.coordinator import CrusherPipelineCoordinator
from cone_crush_align.crush_parity_cli import generate_synthetic_crusher_readings
from cone_crush_align.http_api import CrusherApiRouter


class TestShadowHttpApi(unittest.TestCase):
    def setUp(self) -> None:
        self.coord = CrusherPipelineCoordinator(":memory:")
        self.router = CrusherApiRouter(self.coord)

    def tearDown(self) -> None:
        self.coord.close()

    def _post(self, path: str, payload: dict) -> tuple[int, dict]:
        return self.router.dispatch("POST", path, json.dumps(payload).encode("utf-8"))

    def test_routes_manifest_includes_shadow_endpoints(self) -> None:
        code, body = self.router.dispatch("GET", "/routes")
        self.assertEqual(code, 200)
        paths = {r["path"] for r in body["routes"]}
        for p in (
            "/api/v1/crusher/shadow/register",
            "/api/v1/crusher/shadow/trials",
            "/api/v1/crusher/shadow/batches",
            "/api/v1/crusher/shadow/audit",
        ):
            self.assertIn(p, paths)

    def test_full_shadow_flow_over_http(self) -> None:
        code, reg = self._post("/api/v1/crusher/shadow/register", {"crusher_id": "CRUSHER-07"})
        self.assertEqual(code, 200)
        self.assertEqual(reg["active_version"], "css-overload-v1")

        code, started = self._post("/api/v1/crusher/shadow/trials", {
            "crusher_id": "CRUSHER-07",
            "candidate_version": "css-overload-v2-http",
            "base_version": "css-overload-v1",
            "learning_rate": 0.08,
            "scale_multipliers": [1.0, 1.0, 1.0, 1.0],
        })
        self.assertEqual(code, 200)
        self.assertEqual(started["state"], "RUNNING")

        rows = [r.to_dict() for r in generate_synthetic_crusher_readings(150, seed=77)]
        code, batch = self._post("/api/v1/crusher/shadow/batches", {
            "crusher_id": "CRUSHER-07",
            "candidate_version": "css-overload-v2-http",
            "batch_id": "HTTP-B1",
            "auto_schedule": False,
            "readings": rows,
        })
        self.assertEqual(code, 200)
        self.assertEqual(batch["receipt"]["official_branch"], "ACTIVE")
        self.assertEqual(batch["receipt"]["active_branch"]["policy_version"], "css-overload-v1")

        code, status = self.router.dispatch(
            "GET", "/api/v1/crusher/shadow/trials?crusher_id=CRUSHER-07&candidate_version=css-overload-v2-http"
        )
        self.assertEqual(code, 200)
        self.assertEqual(status["batch_count"], 1)

        code, audit = self.router.dispatch("GET", "/api/v1/crusher/shadow/audit?crusher_id=CRUSHER-07")
        self.assertEqual(code, 200)
        self.assertGreaterEqual(audit["count"], 2)

    def test_pin_conflict_returns_409_over_http(self) -> None:
        self._post("/api/v1/crusher/shadow/register", {"crusher_id": "CRUSHER-08"})
        for ver in ("v-a", "v-b"):
            code, _ = self._post("/api/v1/crusher/shadow/trials", {
                "crusher_id": "CRUSHER-08", "candidate_version": ver,
                "base_version": "css-overload-v1", "learning_rate": 0.08,
            })
            self.assertEqual(code, 200)
        rows = [r.to_dict() for r in generate_synthetic_crusher_readings(60, seed=8)]
        payload = {
            "crusher_id": "CRUSHER-08", "candidate_version": "v-a",
            "batch_id": "DUP", "auto_schedule": False, "readings": rows,
        }
        code, ok = self._post("/api/v1/crusher/shadow/batches", payload)
        self.assertEqual(code, 200)
        payload["candidate_version"] = "v-b"
        code, conflict = self._post("/api/v1/crusher/shadow/batches", payload)
        self.assertEqual(code, 409)
        self.assertIn("pinned", conflict["message"])

    def test_invalid_reading_payload_returns_400(self) -> None:
        self._post("/api/v1/crusher/shadow/register", {"crusher_id": "CRUSHER-09"})
        self._post("/api/v1/crusher/shadow/trials", {
            "crusher_id": "CRUSHER-09", "candidate_version": "v2",
            "base_version": "css-overload-v1", "learning_rate": 0.08,
        })
        code, bad = self._post("/api/v1/crusher/shadow/batches", {
            "crusher_id": "CRUSHER-09", "candidate_version": "v2",
            "batch_id": "B", "readings": [{"shard_id": "S1"}],
        })
        self.assertEqual(code, 400)
        self.assertEqual(bad["error"], "validation_error")


if __name__ == "__main__":
    unittest.main()
