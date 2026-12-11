"""Integration tests for CLI commands, in-process HTTP router, and localhost socket smoke."""

from __future__ import annotations

import io
import json
import threading
import unittest
from contextlib import redirect_stdout
from urllib.request import urlopen

from magnesium_flux_accum.cli import main as cli_main
from magnesium_flux_accum.coordinator import SmeltingCoordinator
from magnesium_flux_accum.http_api import SmeltingRouter, create_http_server


class TestCliAndHttpApi(unittest.TestCase):
    """Verify CLI subcommands and HTTP API routing, idempotency, rollback, and 404 handling."""

    def setUp(self) -> None:
        self.coord = SmeltingCoordinator(":memory:")
        self.router = SmeltingRouter(self.coord)

    def tearDown(self) -> None:
        self.coord.close()

    def test_cli_demo_and_run_emit_valid_json_diagnostics(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["demo"])
        self.assertEqual(code, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["service"], "magnesium_flux_accum")
        self.assertTrue(data["parity"]["passed"])
        self.assertEqual(data["batch_result"]["active_count"], 48)

    def test_cli_bench_and_fault_replay_pass(self) -> None:
        bench_buf = io.StringIO()
        with redirect_stdout(bench_buf):
            bench_code = cli_main(["bench", "--items", "160", "--batches", "4"])
        self.assertEqual(bench_code, 0)
        bench_data = json.loads(bench_buf.getvalue())
        self.assertTrue(bench_data["linear_memory_ok"])

        replay_buf = io.StringIO()
        with redirect_stdout(replay_buf):
            replay_code = cli_main(["fault-replay"])
        self.assertEqual(replay_code, 0)
        replay_data = json.loads(replay_buf.getvalue())
        self.assertTrue(replay_data["passed"])
        self.assertTrue(replay_data["late_retraction_exact"])
        self.assertTrue(replay_data["rollback_accumulator_isolated"])

    def test_http_healthz_routes_and_404(self) -> None:
        st_h, body_h = self.router.dispatch("GET", "/healthz")
        self.assertEqual(st_h, 200)
        self.assertEqual(body_h["status"], "ok")
        self.assertEqual(body_h["active_epoch"], 1)

        st_r, body_r = self.router.dispatch("GET", "/routes")
        self.assertEqual(st_r, 200)
        paths = {item["path"] for item in body_r["routes"]}
        self.assertIn("/api/v1/smelting/taps", paths)
        self.assertIn("/api/v1/smelting/state", paths)
        self.assertIn("/api/v1/smelting/audit", paths)
        self.assertIn("/api/v1/smelting/rollback", paths)

        st_nf, body_nf = self.router.dispatch("GET", "/api/v1/smelting/nonexistent")
        self.assertEqual(st_nf, 404)
        self.assertEqual(body_nf["error"], "not_found")

    def test_http_submit_taps_idempotency_and_state_audit_endpoints(self) -> None:
        req = {
            "commit_key": "http-batch-001",
            "watermark_ms": 1_700_005_000_000,
            "records": [
                {
                    "tap_id": "HT-1",
                    "hearth_id": "H01",
                    "sample_ts_ms": 1_700_004_000_000,
                    "flux_ratio_ppm": 1e8 + 10.1,
                    "oxide_ppm": 18.0,
                    "bath_temp_c": 685.0,
                    "target_dross_delta": -0.3,
                },
                {
                    "tap_id": "HT-2",
                    "hearth_id": "H02",
                    "sample_ts_ms": 1_700_004_500_000,
                    "flux_ratio_ppm": 1e8 + 10.4,
                    "oxide_ppm": 66.0,
                    "bath_temp_c": 687.0,
                    "target_dross_delta": 0.4,
                },
            ],
        }
        raw = json.dumps(req).encode("utf-8")
        st1, res1 = self.router.dispatch("POST", "/api/v1/smelting/taps", raw)
        self.assertEqual(st1, 200)
        self.assertFalse(res1["idempotent_replay"])
        self.assertEqual(res1["isolated_hearths"], ["H02"])

        st2, res2 = self.router.dispatch("POST", "/api/v1/smelting/taps", raw)
        self.assertEqual(st2, 200)
        self.assertTrue(res2["idempotent_replay"])
        self.assertEqual(res2["merged_digest"], res1["merged_digest"])

        st_state, state_body = self.router.dispatch("GET", "/api/v1/smelting/state")
        self.assertEqual(st_state, 200)
        self.assertEqual(state_body["grad_state"]["accumulated_samples"], 2)

        st_audit, audit_body = self.router.dispatch("GET", "/api/v1/smelting/audit?limit=10")
        self.assertEqual(st_audit, 200)
        self.assertEqual(len(audit_body["commits"]), 1)

    def test_http_rollback_endpoint_isolates_state_and_detects_conflict(self) -> None:
        self.coord.publish_epoch(1, 2.0, 40.0, 0.8, 0.06, reason="v2_deploy")
        bad_payload = json.dumps({"target_epoch": 1, "expected_version": 1}).encode("utf-8")
        st_conflict, body_conflict = self.router.dispatch("POST", "/api/v1/smelting/rollback", bad_payload)
        self.assertEqual(st_conflict, 409)
        self.assertEqual(body_conflict["error"], "version_conflict")

        ok_payload = json.dumps({"target_epoch": 1, "expected_version": 2, "reason": "recovery"}).encode("utf-8")
        st_ok, body_ok = self.router.dispatch("POST", "/api/v1/smelting/rollback", ok_payload)
        self.assertEqual(st_ok, 200)
        self.assertEqual(body_ok["rule"]["epoch_version"], 1)
        self.assertTrue(body_ok["accumulator_isolated"])

    def test_http_bad_request_validation(self) -> None:
        st, body = self.router.dispatch("POST", "/api/v1/smelting/taps", b"{}")
        self.assertEqual(st, 400)
        self.assertIn("error", body)

    def test_localhost_ephemeral_port_http_smoke(self) -> None:
        server = create_http_server("127.0.0.1", 0, coordinator=self.coord)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2.0) as resp:
                self.assertEqual(resp.status, 200)
                payload = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(payload["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)


if __name__ == "__main__":
    unittest.main()
