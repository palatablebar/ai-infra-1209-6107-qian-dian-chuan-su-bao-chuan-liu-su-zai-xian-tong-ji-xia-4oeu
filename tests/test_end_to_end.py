"""End-to-end tests covering CLI commands, HTTP dispatch, cross-module invalidation, and fallback."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from diving_charter_rank import cli
from diving_charter_rank.server import DEFAULT_POLICY_FILE, PROJECT_ROOT, create_app


class TestEndToEndPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="test_charter_e2e_")
        self.tmp_dir = Path(self._tmp.name)
        self.db_path = self.tmp_dir / "e2e_wal.sqlite3"
        self.receipt_dir = self.tmp_dir / "receipts"
        self.sample_bundle = json.loads(
            (PROJECT_ROOT / "sample_data" / "charter_candidates.json").read_text(encoding="utf-8")
        )
        self.v2_policy = json.loads(
            (PROJECT_ROOT / "sample_data" / "season_policies.json").read_text(encoding="utf-8")
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_cli_demo_subcommand_outputs_valid_json(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli.main(["demo", "--top-k", "6"])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["mode"], "demo")
        self.assertTrue(payload["cached_second_call_hit"])
        self.assertFalse(payload["after_publish_cache_hit"])
        self.assertEqual(payload["published_version"], 2)
        self.assertNotEqual(payload["initial_policy_hash"], payload["published_policy_hash"])
        self.assertEqual(len(payload["initial_receipt"]["ranked_voyages"]), 6)

    def test_cli_degraded_subcommand_handles_dirty_inputs_and_fallback(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli.main(["degraded", "--top-k", "4"])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["mode"], "degraded")
        self.assertTrue(payload["degraded_storage"])
        receipt = payload["receipt"]
        self.assertTrue(receipt["degraded_mode"])
        blocked_codes = {item["reason_code"] for item in receipt["blocked_items"]}
        self.assertIn("OOD_ENERGY_REJECTED", blocked_codes)
        self.assertIn("CERT_BELOW_MINIMUM", blocked_codes)
        self.assertIn("DEPARTURE_EXPIRED", blocked_codes)
        self.assertTrue(len(receipt["ranked_voyages"]) >= 1)

    def test_http_dispatch_full_lifecycle_and_conflict_handling(self) -> None:
        app = create_app(
            db_path=self.db_path,
            receipt_dir=self.receipt_dir,
            seed_policy_path=DEFAULT_POLICY_FILE,
        )
        st, health = app.dispatch("GET", "/healthz")
        self.assertEqual(st, 200)
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["active_version"], 1)

        st_routes, routes_body = app.dispatch("GET", "/routes")
        self.assertEqual(st_routes, 200)
        paths = {r["path"] for r in routes_body["routes"]}
        self.assertIn("/api/charters/rank", paths)
        self.assertIn("/api/season/publish", paths)

        st_rank, rank_body = app.dispatch(
            "POST",
            "/api/charters/rank",
            {
                "request": self.sample_bundle["request"],
                "candidates": self.sample_bundle["candidates"],
                "top_k": 6,
            },
        )
        self.assertEqual(st_rank, 200)
        self.assertEqual(len(rank_body["ranked_voyages"]), 6)
        self.assertEqual(rank_body["quota_allocation"]["conserved_total"], 6)

        # Publish v2 cleanly
        st_pub, pub_body = app.dispatch(
            "POST",
            "/api/season/publish",
            {"policy": self.v2_policy, "expected_version": 1},
        )
        self.assertEqual(st_pub, 200)
        self.assertEqual(pub_body["snapshot"]["version_id"], 2)

        # Stale expected_version=1 must fail with 409 Conflict
        st_stale, stale_body = app.dispatch(
            "POST",
            "/api/season/publish",
            {"policy": self.v2_policy, "expected_version": 1},
        )
        self.assertEqual(st_stale, 409)
        self.assertEqual(stale_body["error_code"], "ERR_POLICY_STALE_VERSION")

        # Rollback back to v1
        st_rb, rb_body = app.dispatch(
            "POST",
            "/api/season/rollback",
            {"target_version": 1, "expected_version": 2},
        )
        self.assertEqual(st_rb, 200)
        self.assertEqual(rb_body["snapshot"]["version_id"], 3)

        st_rcpt, rcpt_body = app.dispatch("GET", "/api/voyage/receipts?limit=5")
        self.assertEqual(st_rcpt, 200)
        self.assertGreaterEqual(rcpt_body["count"], 1)

    def test_cross_three_module_policy_hash_invalidation_propagation(self) -> None:
        app = create_app(
            db_path=self.db_path,
            receipt_dir=self.receipt_dir,
            seed_policy_path=DEFAULT_POLICY_FILE,
        )
        # Warm caches in M3 (dive_fine_scorer), M4 (reef_diversity_mmr), M5 (tide_urgency_guard), and M7
        first = app.rank_charters(
            raw_request=self.sample_bundle["request"],
            raw_candidates=self.sample_bundle["candidates"],
            top_k=6,
        )
        second = app.rank_charters(
            raw_request=self.sample_bundle["request"],
            raw_candidates=self.sample_bundle["candidates"],
            top_k=6,
        )
        self.assertFalse(first["stage_cache"]["dive_fine_scorer"])
        self.assertTrue(second["stage_cache"]["dive_fine_scorer"])
        self.assertTrue(second["stage_cache"]["tide_urgency_guard"])
        self.assertTrue(second["stage_cache"]["reef_diversity_mmr"])
        self.assertTrue(second["stage_cache"]["voyage_rank_receipt"])

        pub_report = app.publish_season(policy_data=self.v2_policy, expected_version=1)
        self.assertEqual(pub_report["evicted_entries_by_module"]["dive_fine_scorer"], 1)
        self.assertEqual(pub_report["evicted_entries_by_module"]["reef_diversity_mmr"], 1)
        self.assertEqual(pub_report["evicted_entries_by_module"]["tide_urgency_guard"], 1)

        third = app.rank_charters(
            raw_request=self.sample_bundle["request"],
            raw_candidates=self.sample_bundle["candidates"],
            top_k=6,
        )
        self.assertFalse(third["stage_cache"]["dive_fine_scorer"])
        self.assertFalse(third["stage_cache"]["tide_urgency_guard"])
        self.assertFalse(third["stage_cache"]["reef_diversity_mmr"])
        # Under v2 policy, komodo-north is newly closed so CH-KOMODO-03 must be blocked!
        blocked_ids = {item["charter_id"]: item["reason_code"] for item in third["blocked_items"]}
        self.assertEqual(blocked_ids.get("CH-KOMODO-03"), "SEASON_CLOSURE_BLOCKED")

    def test_readonly_storage_fallback_using_file_blocker(self) -> None:
        blocker = self.tmp_dir / "wal_blocker_file"
        blocker.write_text("regular-file-blocker", encoding="utf-8")
        app = create_app(
            db_path=blocker / "db" / "charter.sqlite3",
            receipt_dir=blocker / "receipts",
            seed_policy_path=DEFAULT_POLICY_FILE,
        )
        self.assertTrue(app.policy_service.degraded_storage)
        res = app.rank_charters(
            raw_request=self.sample_bundle["request"],
            raw_candidates=self.sample_bundle["candidates"],
            top_k=5,
        )
        self.assertTrue(res["degraded_mode"])
        self.assertTrue(Path(res["receipt_path"]).is_file())
        self.assertEqual(len(res["ranked_voyages"]), 5)

    def test_cli_stateful_commands_rank_publish_rollback_inspect(self) -> None:
        base_args = [
            "--db-path",
            str(self.db_path),
            "--receipt-dir",
            str(self.receipt_dir),
            "--policy-path",
            str(DEFAULT_POLICY_FILE),
        ]
        for cmd in (
            base_args + ["rank-charters", "--top-k", "5"],
            base_args + [
                "publish-season",
                "--policy-file",
                str(PROJECT_ROOT / "sample_data" / "season_policies.json"),
                "--expected-version",
                "1",
            ],
            base_args + ["rollback-season", "--target-version", "1", "--expected-version", "2"],
            base_args + ["inspect-receipts", "--limit", "5"],
        ):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(cmd)
            self.assertEqual(rc, 0)
            parsed = json.loads(buf.getvalue())
            self.assertIsInstance(parsed, dict)


if __name__ == "__main__":
    unittest.main()
