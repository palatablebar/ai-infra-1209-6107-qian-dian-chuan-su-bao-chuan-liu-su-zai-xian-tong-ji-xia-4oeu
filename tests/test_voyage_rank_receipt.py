"""Unit tests for voyage_rank_receipt assembly, atomic JSON dump, and policy-bound caching."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from diving_charter_rank.charter_feature_norm import CharterFeatureNormService
from diving_charter_rank.core.charter_wal_db import CharterWalDatabase
from diving_charter_rank.dive_fine_scorer import DiveFineScorerService
from diving_charter_rank.diver_pref_parser import DiverPrefParserService
from diving_charter_rank.reef_diversity_mmr import ReefDiversityMmrService
from diving_charter_rank.season_policy_store import SeasonPolicyStoreService
from diving_charter_rank.tide_urgency_guard import TideUrgencyGuardService
from diving_charter_rank.voyage_rank_receipt import VoyageRankReceiptService


class TestVoyageRankReceipt(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="test_voyage_receipt_")
        self.tmp_dir = Path(self._tmp.name)
        self.db = CharterWalDatabase(self.tmp_dir / "receipts_wal.sqlite3")
        self.receipt_dir = self.tmp_dir / "receipts"
        self.policy_store = SeasonPolicyStoreService(
            self.db,
            seed_payload={
                "policy_name": "receipt-seed",
                "temperature": 1.3,
                "closed_zones": [
                    {
                        "zone_id": "tubbataha-atoll",
                        "start_iso": "2026-06-01T00:00:00Z",
                        "end_iso": "2027-03-01T00:00:00Z",
                        "reason": "Off-season closure",
                    }
                ],
            },
        )
        self.pref = DiverPrefParserService()
        self.norm = CharterFeatureNormService()
        self.scorer = DiveFineScorerService()
        self.tide = TideUrgencyGuardService()
        self.mmr = ReefDiversityMmrService()
        self.receipts = VoyageRankReceiptService(self.db, receipt_dir=self.receipt_dir)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _run_pipeline_parts(self, candidates: list[dict], top_k: int = 3):
        policy = self.policy_store.active_policy()
        profile = self.pref.parse_request(
            {"request_id": "req-rcpt-1", "diver_id": "diver-z", "cert_level": "AOW", "now_iso": "2026-11-20T06:00:00Z"}
        )
        norm_batch = self.norm.normalize_candidates(candidates)
        fine = self.scorer.score_candidates(profile, norm_batch.vectors, policy)
        tide = self.tide.evaluate_candidates(fine.eligible_candidates, policy, now_iso=profile.now_iso, party_size=1)
        mmr = self.mmr.rerank([v.as_updated_candidate() for v in tide.approved_voyages], policy, top_k=top_k)
        return profile, policy, fine, tide, mmr

    def _sample_candidates(self) -> list[dict]:
        return [
            {
                "charter_id": "CH-1",
                "vessel_name": "MV Wall One",
                "operator_id": "OP-1",
                "zone_id": "raja-ampat",
                "reef_style": "coral_wall",
                "min_cert_level": "AOW",
                "max_depth_m": 24.0,
                "vessel_age_years": 3.0,
                "nitrox_blend_pct": 32.0,
                "visibility_meters": 28.0,
                "price_per_dive_cny": 820.0,
                "guide_ratio": 0.25,
                "total_berths": 14,
                "booked_berths": 10,
                "min_berths_to_sail": 8,
                "departure_iso": "2026-11-21T12:00:00Z",
                "tide_window_start_iso": "2026-11-21T11:00:00Z",
                "tide_window_end_iso": "2026-11-21T15:00:00Z",
                "current_knots": 1.1,
                "raw_logits": [2.5, 0.9, -0.4],
            },
            {
                "charter_id": "CH-2-CLOSED",
                "vessel_name": "MV Closed Atoll",
                "operator_id": "OP-2",
                "zone_id": "tubbataha-atoll",
                "reef_style": "wreck",
                "min_cert_level": "AOW",
                "max_depth_m": 26.0,
                "vessel_age_years": 4.0,
                "nitrox_blend_pct": 32.0,
                "visibility_meters": 30.0,
                "price_per_dive_cny": 900.0,
                "guide_ratio": 0.25,
                "total_berths": 14,
                "booked_berths": 10,
                "min_berths_to_sail": 8,
                "departure_iso": "2026-11-21T14:00:00Z",
                "tide_window_start_iso": "2026-11-21T13:00:00Z",
                "tide_window_end_iso": "2026-11-21T17:00:00Z",
                "current_knots": 1.0,
                "raw_logits": [2.8, 1.0, -0.3],
            },
            {
                "charter_id": "CH-3",
                "vessel_name": "MV Drift Wing",
                "operator_id": "OP-3",
                "zone_id": "komodo-north",
                "reef_style": "drift",
                "min_cert_level": "AOW",
                "max_depth_m": 25.0,
                "vessel_age_years": 5.0,
                "nitrox_blend_pct": 32.0,
                "visibility_meters": 25.0,
                "price_per_dive_cny": 860.0,
                "guide_ratio": 0.33,
                "total_berths": 12,
                "booked_berths": 9,
                "min_berths_to_sail": 6,
                "departure_iso": "2026-11-21T18:00:00Z",
                "tide_window_start_iso": "2026-11-21T17:00:00Z",
                "tide_window_end_iso": "2026-11-21T21:00:00Z",
                "current_knots": 1.3,
                "raw_logits": [2.3, 0.8, -0.5],
            },
        ]

    def test_receipt_combines_ranked_voyages_and_blocked_reasons(self) -> None:
        parts = self._run_pipeline_parts(self._sample_candidates(), top_k=2)
        receipt = self.receipts.issue_receipt(*parts)
        self.assertEqual(len(receipt.ranked_voyages), 2)
        self.assertTrue(any(b.reason_code == "SEASON_CLOSURE_BLOCKED" for b in receipt.blocked_items))
        self.assertEqual(receipt.policy_version, 1)

    def test_atomic_json_written_with_no_temp_residue(self) -> None:
        parts = self._run_pipeline_parts(self._sample_candidates(), top_k=2)
        receipt = self.receipts.issue_receipt(*parts)
        written = Path(receipt.receipt_path)
        self.assertTrue(written.is_file())
        parsed = json.loads(written.read_text(encoding="utf-8"))
        self.assertEqual(parsed["receipt_id"], receipt.receipt_id)
        self.assertEqual(parsed["policy_hash"], receipt.policy_hash)
        leftover_tmp = list(self.receipt_dir.glob("*.tmp"))
        self.assertEqual(leftover_tmp, [])

    def test_receipt_persisted_and_queryable_from_wal_ledger(self) -> None:
        parts = self._run_pipeline_parts(self._sample_candidates(), top_k=2)
        receipt = self.receipts.issue_receipt(*parts)
        records = self.receipts.list_recent_receipts(limit=5)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["receipt_id"], receipt.receipt_id)
        self.assertEqual(records[0]["policy_hash"], receipt.policy_hash)

    def test_policy_hash_cache_hit_and_invalidation(self) -> None:
        parts = self._run_pipeline_parts(self._sample_candidates(), top_k=2)
        first = self.receipts.issue_receipt(*parts)
        second = self.receipts.issue_receipt(*parts)
        self.assertFalse(first.cache_hit)
        self.assertTrue(second.cache_hit)

        pub = self.policy_store.publish({"policy_name": "v2", "temperature": 1.8}, expected_version=1)
        evicted = self.receipts.invalidate_policy(pub.snapshot)
        self.assertEqual(evicted, 1)
        parts_v2 = self._run_pipeline_parts(self._sample_candidates(), top_k=2)
        third = self.receipts.issue_receipt(*parts_v2)
        self.assertFalse(third.cache_hit)
        self.assertEqual(third.policy_hash, pub.snapshot.policy_hash)

    def test_homogeneous_pool_records_unavoidable_streak_event(self) -> None:
        same_style = [self._sample_candidates()[0], dict(self._sample_candidates()[0], charter_id="CH-1B")]
        parts = self._run_pipeline_parts(same_style, top_k=2)
        receipt = self.receipts.issue_receipt(*parts)
        codes = {ev["reason_code"] for ev in receipt.diversity_events}
        self.assertIn("UNAVOIDABLE_REEF_STREAK", codes)

    def test_readonly_receipt_dir_blocker_falls_back_cleanly(self) -> None:
        blocker = self.tmp_dir / "receipt_dir_blocker"
        blocker.write_text("blocker", encoding="utf-8")
        degraded_service = VoyageRankReceiptService(self.db, receipt_dir=blocker / "nested")
        parts = self._run_pipeline_parts(self._sample_candidates(), top_k=2)
        receipt = degraded_service.issue_receipt(*parts)
        self.assertTrue(receipt.degraded_mode)
        self.assertTrue(Path(receipt.receipt_path).is_file())
        self.assertTrue(len(receipt.fallback_notes) >= 1)


if __name__ == "__main__":
    unittest.main()
