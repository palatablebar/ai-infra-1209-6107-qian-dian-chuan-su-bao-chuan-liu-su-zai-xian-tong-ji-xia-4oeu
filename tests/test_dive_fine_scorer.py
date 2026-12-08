"""Unit tests for dive_fine_scorer shifted softmax, calibration, OOD rejection, and batch invariance."""

from __future__ import annotations

import math
import unittest

from diving_charter_rank.charter_feature_norm import CharterFeatureNormService
from diving_charter_rank.dive_fine_scorer import BatchScoringItem, DiveFineScorerService
from diving_charter_rank.diver_pref_parser import DiverPrefParserService
from diving_charter_rank.season_policy_store.contracts import (
    SeasonPolicyPayload,
    SeasonPolicySnapshot,
)


def _snapshot(policy_hash: str = "hash-v1", temp: float = 1.35, ood_thresh: float = 6.5) -> SeasonPolicySnapshot:
    return SeasonPolicySnapshot(
        version_id=1,
        parent_version=0,
        policy_hash=policy_hash,
        content_digest=policy_hash,
        status="active",
        action="bootstrap",
        notes="test",
        created_at="2026-11-20T00:00:00Z",
        payload=SeasonPolicyPayload.from_dict(
            {"temperature": temp, "ood_energy_threshold": ood_thresh}
        ),
    )


def _cand_dict(
    cid: str,
    logits: list[float],
    cert: str = "AOW",
    age: float = 4.0,
    vis: float = 25.0,
    is_padding: bool = False,
) -> dict:
    return {
        "charter_id": cid,
        "vessel_name": f"MV {cid}",
        "operator_id": "OP-1",
        "zone_id": "raja-ampat",
        "reef_style": "coral_wall",
        "min_cert_level": cert,
        "max_depth_m": 25.0,
        "vessel_age_years": age,
        "nitrox_blend_pct": 32.0,
        "visibility_meters": vis,
        "price_per_dive_cny": 820.0,
        "guide_ratio": 0.25,
        "total_berths": 14,
        "booked_berths": 10,
        "min_berths_to_sail": 8,
        "departure_iso": "2026-11-22T02:00:00Z",
        "tide_window_start_iso": "2026-11-22T01:00:00Z",
        "tide_window_end_iso": "2026-11-22T05:00:00Z",
        "current_knots": 1.1,
        "raw_logits": logits,
        "is_padding": is_padding,
    }


class TestDiveFineScorer(unittest.TestCase):
    def setUp(self) -> None:
        self.pref = DiverPrefParserService()
        self.norm = CharterFeatureNormService()
        self.scorer = DiveFineScorerService()

    def test_shifted_softmax_and_logsumexp_handle_extreme_500_logits(self) -> None:
        high_logits = [500.0, 499.0, -500.0]
        probs = self.scorer.compute_stable_softmax(high_logits, temperature=1.0)
        self.assertTrue(all(math.isfinite(p) for p in probs))
        self.assertAlmostEqual(sum(probs), 1.0, places=10)
        self.assertGreater(probs[0], probs[1])
        self.assertEqual(probs[2], 0.0)

        neg_logits = [-500.0, -501.0, -502.0]
        neg_probs = self.scorer.compute_stable_softmax(neg_logits, temperature=1.2)
        self.assertTrue(all(math.isfinite(p) for p in neg_probs))
        self.assertAlmostEqual(sum(neg_probs), 1.0, places=10)

        lse = self.scorer.compute_logsumexp([500.0, 500.0])
        self.assertTrue(math.isfinite(lse))
        self.assertAlmostEqual(lse, 500.0 + math.log(2.0), places=8)

    def test_temperature_calibration_reduces_ece(self) -> None:
        # Deliberately overconfident logits where T > 1 dramatically improves calibration
        logits = [6.0, 5.5, 4.8, 4.2, -5.2, -4.6, 3.8, -3.5, 5.0, -4.9, 4.0, -4.1]
        labels = [1, 1, 0, 1, 0, 1, 1, 0, 0, 0, 1, 0]
        summary = self.scorer.calibrate_temperature(logits, labels, num_bins=6)
        self.assertGreater(summary.temperature, 1.0)
        self.assertLess(summary.calibrated_ece, summary.raw_ece)

    def test_free_energy_rejects_ood_anomaly_candidate(self) -> None:
        profile = self.pref.parse_request({"request_id": "r-ood", "diver_id": "d1", "cert_level": "AOW"})
        cands = [
            _cand_dict("CH-GOOD-1", [2.6, 0.9, -0.4], age=3.5, vis=28.0),
            _cand_dict("CH-GOOD-2", [2.2, 0.7, -0.5], age=4.5, vis=24.0),
            _cand_dict("CH-OOD-BAD", [-9.5, -9.2, -9.8], age=88.0, vis=0.3),
        ]
        batch = self.norm.normalize_candidates(cands)
        res = self.scorer.score_candidates(profile, batch.vectors, _snapshot())
        by_id = {c.charter_id: c for c in res.scored_candidates}
        self.assertTrue(by_id["CH-GOOD-1"].eligible)
        self.assertFalse(by_id["CH-OOD-BAD"].eligible)
        self.assertTrue(by_id["CH-OOD-BAD"].ood_rejected)
        self.assertEqual(by_id["CH-OOD-BAD"].block_reason, "OOD_ENERGY_REJECTED")

    def test_batch_invariance_single_vs_mixed_length_padded_batch(self) -> None:
        base_cands = [
            _cand_dict("CH-A", [2.8, 1.1, -0.2], age=3.0, vis=28.0),
            _cand_dict("CH-B", [2.1, 0.8, -0.6], age=5.0, vis=22.0),
            _cand_dict("CH-C", [500.0, 498.0, -500.0], age=4.0, vis=25.0),
        ]
        self.norm.fit_reference(base_cands)

        prof_1 = self.pref.parse_request({"request_id": "req-1", "diver_id": "d1", "cert_level": "AOW"})
        prof_2 = self.pref.parse_request({"request_id": "req-2", "diver_id": "d2", "cert_level": "TECH"})

        vecs_req1 = self.norm.normalize_candidates(base_cands[:2], use_reference=True).vectors
        pad_vec = self.norm.normalize_single(
            _cand_dict("PAD-999", [-999.0, 999.0, 0.0], age=120.0, vis=0.0, is_padding=True)
        )
        vecs_req1_padded = vecs_req1 + (pad_vec, pad_vec)
        vecs_req2 = self.norm.normalize_candidates(base_cands, use_reference=True).vectors

        policy = _snapshot()
        single_res = self.scorer.score_candidates(prof_1, vecs_req1, policy, use_cache=False)
        batch_res = self.scorer.score_batch(
            [
                BatchScoringItem(profile=prof_1, vectors=vecs_req1_padded),
                BatchScoringItem(profile=prof_2, vectors=vecs_req2),
            ],
            policy=policy,
        )
        req1_from_batch = batch_res[0]
        self.assertEqual(len(single_res.scored_candidates), len(req1_from_batch.scored_candidates))
        for left, right in zip(single_res.scored_candidates, req1_from_batch.scored_candidates):
            self.assertEqual(left.charter_id, right.charter_id)
            self.assertEqual(left.raw_score, right.raw_score)
            self.assertEqual(left.calibrated_score, right.calibrated_score)
            self.assertEqual(left.free_energy, right.free_energy)

    def test_certification_below_minimum_blocked(self) -> None:
        profile = self.pref.parse_request({"request_id": "r-cert", "diver_id": "d-ow", "cert_level": "OW"})
        batch = self.norm.normalize_candidates([_cand_dict("CH-TECH", [2.9, 1.0, -0.1], cert="TECH")])
        res = self.scorer.score_candidates(profile, batch.vectors, _snapshot())
        self.assertEqual(len(res.eligible_candidates), 0)
        self.assertEqual(res.rejected_candidates[0].block_reason, "CERT_BELOW_MINIMUM")

    def test_policy_hash_cache_hit_and_invalidation(self) -> None:
        profile = self.pref.parse_request({"request_id": "r-cache", "diver_id": "d1", "cert_level": "AOW"})
        batch = self.norm.normalize_candidates([_cand_dict("CH-1", [2.4, 0.8, -0.3])])
        p1 = _snapshot(policy_hash="hash-v1", temp=1.2)
        p2 = _snapshot(policy_hash="hash-v2", temp=2.0)

        first = self.scorer.score_candidates(profile, batch.vectors, p1)
        second = self.scorer.score_candidates(profile, batch.vectors, p1)
        self.assertFalse(first.cache_hit)
        self.assertTrue(second.cache_hit)

        evicted = self.scorer.invalidate_policy(p2)
        self.assertEqual(evicted, 1)
        third = self.scorer.score_candidates(profile, batch.vectors, p2)
        self.assertFalse(third.cache_hit)
        self.assertEqual(third.policy_hash, "hash-v2")
        self.assertNotEqual(
            first.scored_candidates[0].calibrated_score,
            third.scored_candidates[0].calibrated_score,
        )


if __name__ == "__main__":
    unittest.main()
