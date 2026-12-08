"""Unit tests for reef_diversity_mmr Hamilton quota conservation and sliding-window MMR."""

from __future__ import annotations

import unittest

from diving_charter_rank.dive_fine_scorer.contracts import ScoredCharterCandidate
from diving_charter_rank.reef_diversity_mmr import ReefDiversityMmrService
from diving_charter_rank.season_policy_store.contracts import (
    SeasonPolicyPayload,
    SeasonPolicySnapshot,
)


def _policy(
    policy_hash: str = "mmr-v1",
    weights: dict[str, float] | None = None,
    max_reef: int = 1,
    max_op: int = 1,
) -> SeasonPolicySnapshot:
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
            {
                "reef_quota_weights": weights
                or {"coral_wall": 0.34, "wreck": 0.33, "drift": 0.22, "macro": 0.11},
                "max_consecutive_reef": max_reef,
                "max_consecutive_operator": max_op,
                "mmr_lambda": 0.65,
            }
        ),
    )


def _scored(
    cid: str,
    reef: str,
    op: str,
    score: float,
    zone: str = "zone-a",
) -> ScoredCharterCandidate:
    return ScoredCharterCandidate(
        charter_id=cid,
        vessel_name=f"MV {cid}",
        operator_id=op,
        zone_id=zone,
        reef_style=reef,
        min_cert_level="AOW",
        max_depth_m=25.0,
        price_per_dive_cny=850.0,
        total_berths=14,
        booked_berths=10,
        min_berths_to_sail=8,
        departure_iso="2026-11-22T02:00:00Z",
        tide_window_start_iso="2026-11-22T01:00:00Z",
        tide_window_end_iso="2026-11-22T05:00:00Z",
        current_knots=1.0,
        raw_score=score,
        calibrated_score=score,
        softmax_prob=score,
        free_energy=-1.0,
        ood_rejected=False,
        eligible=True,
        block_reason=None,
        feature_vector={},
        policy_hash="mmr-v1",
    )


class TestReefDiversityMmr(unittest.TestCase):
    def setUp(self) -> None:
        self.service = ReefDiversityMmrService(window_size=3)

    def test_hamilton_quota_conserves_exact_top_k_across_edge_cases(self) -> None:
        tricky_weights = {"coral_wall": 0.333, "wreck": 0.333, "drift": 0.334}
        for top_k in (1, 2, 3, 5, 7, 10, 13):
            alloc = self.service.compute_quotas(tricky_weights, top_k=top_k)
            self.assertEqual(alloc.conserved_total, top_k)
            self.assertEqual(sum(alloc.quotas.values()), top_k)
            self.assertTrue(all(v >= 0 for v in alloc.quotas.values()))

    def test_hamilton_tie_break_is_deterministic(self) -> None:
        equal_weights = {"coral_wall": 0.25, "drift": 0.25, "macro": 0.25, "wreck": 0.25}
        alloc = self.service.compute_quotas(equal_weights, top_k=6)
        self.assertEqual(sum(alloc.quotas.values()), 6)
        # Lexicographical tie-break awards +1 to coral_wall and drift
        self.assertEqual(alloc.quotas["coral_wall"], 2)
        self.assertEqual(alloc.quotas["drift"], 2)
        self.assertEqual(alloc.quotas["macro"], 1)
        self.assertEqual(alloc.quotas["wreck"], 1)

    def test_no_consecutive_same_reef_or_operator_when_diverse_pool(self) -> None:
        pool = [
            _scored("C1", "coral_wall", "OP-A", 0.95, "z1"),
            _scored("C2", "coral_wall", "OP-A", 0.93, "z2"),
            _scored("C3", "coral_wall", "OP-B", 0.91, "z3"),
            _scored("C4", "wreck", "OP-B", 0.88, "z4"),
            _scored("C5", "drift", "OP-C", 0.85, "z5"),
            _scored("C6", "macro", "OP-D", 0.82, "z6"),
            _scored("C7", "wreck", "OP-E", 0.80, "z7"),
        ]
        res = self.service.rerank(pool, _policy(), top_k=6)
        self.assertEqual(len(res.slots), 6)
        for idx in range(1, len(res.slots)):
            self.assertNotEqual(res.slots[idx].candidate.reef_style, res.slots[idx - 1].candidate.reef_style)
            self.assertNotEqual(res.slots[idx].candidate.operator_id, res.slots[idx - 1].candidate.operator_id)
        self.assertTrue(any(ev.reason_code == "REEF_STREAK_DEFERRED" for ev in res.adjustments))

    def test_quota_spillover_fills_slots_when_style_exhausted(self) -> None:
        pool = [
            _scored("C1", "coral_wall", "OP-1", 0.94),
            _scored("C2", "wreck", "OP-2", 0.90),
            _scored("C3", "coral_wall", "OP-3", 0.86),
            _scored("C4", "wreck", "OP-4", 0.84),
            _scored("C5", "coral_wall", "OP-5", 0.80),
        ]
        res = self.service.rerank(pool, _policy(), top_k=5)
        self.assertEqual(len(res.slots), 5)
        self.assertTrue(any(slot.spillover_filled for slot in res.slots))
        self.assertTrue(any(ev.reason_code == "QUOTA_SPILLOVER_FILLED" for ev in res.adjustments))

    def test_empty_or_zero_top_k_returns_empty_safely(self) -> None:
        res_empty = self.service.rerank([], _policy(), top_k=5)
        self.assertEqual(len(res_empty.slots), 0)
        res_zero = self.service.rerank([_scored("C1", "drift", "OP-1", 0.9)], _policy(), top_k=0)
        self.assertEqual(len(res_zero.slots), 0)
        self.assertEqual(res_zero.quota_allocation.conserved_total, 0)

    def test_policy_hash_cache_hit_and_invalidation(self) -> None:
        pool = [
            _scored("C1", "coral_wall", "OP-1", 0.92),
            _scored("C2", "wreck", "OP-2", 0.89),
            _scored("C3", "drift", "OP-3", 0.85),
            _scored("C4", "macro", "OP-4", 0.81),
        ]
        p1 = _policy(policy_hash="mmr-v1", weights={"coral_wall": 0.6, "wreck": 0.2, "drift": 0.1, "macro": 0.1})
        p2 = _policy(policy_hash="mmr-v2", weights={"coral_wall": 0.1, "wreck": 0.6, "drift": 0.2, "macro": 0.1})

        r1 = self.service.rerank(pool, p1, top_k=4)
        r2 = self.service.rerank(pool, p1, top_k=4)
        self.assertFalse(r1.cache_hit)
        self.assertTrue(r2.cache_hit)

        evicted = self.service.invalidate_policy(p2)
        self.assertEqual(evicted, 1)
        r3 = self.service.rerank(pool, p2, top_k=4)
        self.assertFalse(r3.cache_hit)
        self.assertEqual(r3.policy_hash, "mmr-v2")
        self.assertNotEqual(r1.quota_allocation.quotas, r3.quota_allocation.quotas)


if __name__ == "__main__":
    unittest.main()
