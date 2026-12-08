"""Unit tests for tide_urgency_guard half-open closure gates, berth urgency, and slack-tide lift."""

from __future__ import annotations

import unittest

from diving_charter_rank.dive_fine_scorer.contracts import ScoredCharterCandidate
from diving_charter_rank.season_policy_store.contracts import (
    SeasonPolicyPayload,
    SeasonPolicySnapshot,
)
from diving_charter_rank.tide_urgency_guard import TideUrgencyGuardService


def _policy(policy_hash: str = "tide-v1", closed_zones: list[dict] | None = None) -> SeasonPolicySnapshot:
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
                "urgency_horizon_hours": 72.0,
                "urgency_max_boost": 0.24,
                "confirmed_sail_boost": 0.12,
                "slack_tide_bonus": 0.15,
                "closed_zones": closed_zones
                if closed_zones is not None
                else [
                    {
                        "zone_id": "similan-north",
                        "start_iso": "2026-11-21T00:00:00Z",
                        "end_iso": "2026-11-23T00:00:00Z",
                        "reason": "Monsoon closure",
                    }
                ],
            }
        ),
    )


def _cand(
    cid: str,
    zone: str = "raja-ampat",
    dep: str = "2026-11-21T12:00:00Z",
    tide_start: str = "2026-11-21T11:00:00Z",
    tide_end: str = "2026-11-21T15:00:00Z",
    total_berths: int = 12,
    booked_berths: int = 9,
    min_sail: int = 8,
    score: float = 0.72,
) -> ScoredCharterCandidate:
    return ScoredCharterCandidate(
        charter_id=cid,
        vessel_name=f"MV {cid}",
        operator_id="OP-1",
        zone_id=zone,
        reef_style="coral_wall",
        min_cert_level="AOW",
        max_depth_m=24.0,
        price_per_dive_cny=850.0,
        total_berths=total_berths,
        booked_berths=booked_berths,
        min_berths_to_sail=min_sail,
        departure_iso=dep,
        tide_window_start_iso=tide_start,
        tide_window_end_iso=tide_end,
        current_knots=1.1,
        raw_score=score,
        calibrated_score=score,
        softmax_prob=score,
        free_energy=-1.0,
        ood_rejected=False,
        eligible=True,
        block_reason=None,
        feature_vector={},
        policy_hash="tide-v1",
    )


class TestTideUrgencyGuard(unittest.TestCase):
    def setUp(self) -> None:
        self.service = TideUrgencyGuardService()
        self.now_iso = "2026-11-20T06:00:00Z"

    def test_seasonal_closure_uses_half_open_boundary_semantics(self) -> None:
        # Closure is [2026-11-21T00:00:00Z, 2026-11-23T00:00:00Z)
        at_start = _cand("CH-AT-START", zone="similan-north", dep="2026-11-21T00:00:00Z")
        at_end = _cand("CH-AT-END", zone="similan-north", dep="2026-11-23T00:00:00Z")
        res = self.service.evaluate_candidates([at_start, at_end], _policy(), now_iso=self.now_iso)
        blocked_ids = {b.charter_id: b.reason_code for b in res.blocked_voyages}
        approved_ids = [v.candidate.charter_id for v in res.approved_voyages]
        self.assertEqual(blocked_ids.get("CH-AT-START"), "SEASON_CLOSURE_BLOCKED")
        self.assertIn("CH-AT-END", approved_ids)

    def test_sold_out_and_party_size_capacity_blocking(self) -> None:
        almost_full = _cand("CH-ONE-SEAT", total_berths=10, booked_berths=9)
        res_party_two = self.service.evaluate_candidates(
            [almost_full], _policy(), now_iso=self.now_iso, party_size=2
        )
        self.assertEqual(len(res_party_two.approved_voyages), 0)
        self.assertEqual(res_party_two.blocked_voyages[0].reason_code, "SOLD_OUT_BLOCKED")

        res_party_one = self.service.evaluate_candidates(
            [almost_full], _policy(), now_iso=self.now_iso, party_size=1
        )
        self.assertEqual(len(res_party_one.approved_voyages), 1)
        self.assertEqual(res_party_one.approved_voyages[0].remaining_berths, 1)

    def test_expired_departure_blocked(self) -> None:
        expired = _cand("CH-PAST", dep="2026-11-19T22:00:00Z")
        res = self.service.evaluate_candidates([expired], _policy(), now_iso=self.now_iso)
        self.assertEqual(len(res.approved_voyages), 0)
        self.assertEqual(res.blocked_voyages[0].reason_code, "DEPARTURE_EXPIRED")

    def test_slack_tide_window_outscores_off_window_departure(self) -> None:
        in_slack = _cand(
            "CH-SLACK",
            dep="2026-11-22T02:00:00Z",
            tide_start="2026-11-22T01:00:00Z",
            tide_end="2026-11-22T05:00:00Z",
        )
        off_slack = _cand(
            "CH-OFF",
            dep="2026-11-22T14:00:00Z",
            tide_start="2026-11-22T01:00:00Z",
            tide_end="2026-11-22T05:00:00Z",
        )
        res = self.service.evaluate_candidates([in_slack, off_slack], _policy(), now_iso=self.now_iso)
        by_id = {v.candidate.charter_id: v for v in res.approved_voyages}
        self.assertTrue(by_id["CH-SLACK"].in_slack_tide_window)
        self.assertFalse(by_id["CH-OFF"].in_slack_tide_window)
        self.assertGreater(by_id["CH-SLACK"].final_tide_score, by_id["CH-OFF"].final_tide_score)

    def test_confirmed_near_departure_receives_higher_urgency_boost(self) -> None:
        urgent = _cand(
            "CH-SOON",
            dep="2026-11-20T18:00:00Z",
            tide_start="2026-11-20T17:00:00Z",
            tide_end="2026-11-20T21:00:00Z",
            total_berths=12,
            booked_berths=10,
            min_sail=8,
        )
        far_unconfirmed = _cand(
            "CH-FAR",
            dep="2026-11-28T18:00:00Z",
            tide_start="2026-11-28T17:00:00Z",
            tide_end="2026-11-28T21:00:00Z",
            total_berths=12,
            booked_berths=2,
            min_sail=8,
        )
        res = self.service.evaluate_candidates([urgent, far_unconfirmed], _policy(), now_iso=self.now_iso)
        self.assertEqual(res.approved_voyages[0].candidate.charter_id, "CH-SOON")
        self.assertTrue(res.approved_voyages[0].confirmed_to_sail)
        self.assertFalse(res.approved_voyages[1].confirmed_to_sail)
        self.assertGreater(res.approved_voyages[0].urgency_boost, res.approved_voyages[1].urgency_boost)

    def test_policy_hash_cache_invalidation_applies_new_closure_zone(self) -> None:
        cand = _cand("CH-KOMODO", zone="komodo-north", dep="2026-11-21T12:00:00Z")
        p1 = _policy(policy_hash="tide-v1", closed_zones=[])
        p2 = _policy(
            policy_hash="tide-v2",
            closed_zones=[
                {
                    "zone_id": "komodo-north",
                    "start_iso": "2026-11-20T00:00:00Z",
                    "end_iso": "2026-11-25T00:00:00Z",
                    "reason": "Swell alert",
                }
            ],
        )
        first = self.service.evaluate_candidates([cand], p1, now_iso=self.now_iso)
        second = self.service.evaluate_candidates([cand], p1, now_iso=self.now_iso)
        self.assertFalse(first.cache_hit)
        self.assertTrue(second.cache_hit)
        self.assertEqual(len(first.approved_voyages), 1)

        evicted = self.service.invalidate_policy(p2)
        self.assertEqual(evicted, 1)
        third = self.service.evaluate_candidates([cand], p2, now_iso=self.now_iso)
        self.assertFalse(third.cache_hit)
        self.assertEqual(len(third.approved_voyages), 0)
        self.assertEqual(third.blocked_voyages[0].reason_code, "SEASON_CLOSURE_BLOCKED")


if __name__ == "__main__":
    unittest.main()
