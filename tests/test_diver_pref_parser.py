"""Unit tests for diver_pref_parser certification and order-independent rule arbitration."""

from __future__ import annotations

import itertools
import unittest

from diving_charter_rank.diver_pref_parser import (
    DiverPrefParserService,
    DiverPrefRequest,
    PrefRule,
    normalize_cert_level,
)


class TestDiverPrefParser(unittest.TestCase):
    def setUp(self) -> None:
        self.service = DiverPrefParserService()

    def test_rule_arbitration_order_independent_across_permutations(self) -> None:
        rules = [
            PrefRule("R-DEFAULT-DEPTH", "max_depth_m", 10, "cap", 35.0, "seasonal_default"),
            PrefRule("R-DIVER-DEPTH", "max_depth_m", 40, "cap", 29.0, "diver_explicit"),
            PrefRule("R-SAFETY-DEPTH", "max_depth_m", 100, "cap", 24.0, "safety_regulation"),
            PrefRule("R-CLUB-BUDGET", "budget_cap_cny", 75, "cap", 1100.0, "club_charter_contract"),
            PrefRule("R-DIVER-BUDGET", "budget_cap_cny", 45, "cap", 900.0, "diver_explicit"),
        ]
        baseline = self.service.parse_request(
            DiverPrefRequest("req-perm", "diver-1", "AOW", party_size=2, rules=tuple(rules))
        )
        self.assertEqual(baseline.max_depth_m, 24.0)
        self.assertEqual(baseline.budget_cap_cny, 1100.0)
        self.assertEqual(len(baseline.conflicts), 2)

        for subset_perm in list(itertools.permutations(rules))[:24]:
            profile = self.service.parse_request(
                DiverPrefRequest("req-perm", "diver-1", "AOW", party_size=2, rules=subset_perm)
            )
            self.assertEqual(profile.to_dict(), baseline.to_dict())

    def test_certification_hard_cap_clamps_ow_depth(self) -> None:
        raw = {
            "request_id": "req-ow-clamp",
            "diver_id": "diver-ow",
            "cert_level": "Open Water",
            "rules": [
                {
                    "rule_id": "R-DEEP-WISH",
                    "field_name": "max_depth_m",
                    "priority": 60,
                    "operator": "cap",
                    "value": 34.0,
                    "source": "diver_explicit",
                }
            ],
        }
        profile = self.service.parse_request(raw)
        self.assertEqual(profile.cert_level, "OW")
        self.assertEqual(profile.max_depth_m, 18.0)
        self.assertTrue(profile.safety_clamped)
        self.assertTrue(any(c.winning_rule_id == "CERT-HARD-CAP-OW" for c in profile.conflicts))

    def test_reef_allow_and_deny_overlap_priority(self) -> None:
        rules = (
            PrefRule("R-ALLOW-ALL", "reef_styles", 50, "allow_set", ["coral_wall", "wreck", "drift"]),
            PrefRule("R-DENY-WRECK", "reef_styles", 80, "deny_set", ["wreck"], "club_charter_contract"),
        )
        profile = self.service.parse_request(
            DiverPrefRequest("req-reef", "diver-2", "AOW", rules=rules)
        )
        self.assertIn("coral_wall", profile.allowed_reef_styles)
        self.assertNotIn("wreck", profile.allowed_reef_styles)
        self.assertIn("wreck", profile.denied_reef_styles)
        self.assertTrue(any(c.field_name == "reef_styles.overlap" for c in profile.conflicts))

    def test_equal_priority_tie_break_is_deterministic(self) -> None:
        r_a = PrefRule("R-ALPHA", "budget_cap_cny", 50, "cap", 950.0, "diver_explicit")
        r_b = PrefRule("R-BETA", "budget_cap_cny", 50, "cap", 1250.0, "diver_explicit")
        p1 = self.service.parse_request(DiverPrefRequest("req-tie", "d1", "AOW", rules=(r_a, r_b)))
        p2 = self.service.parse_request(DiverPrefRequest("req-tie", "d1", "AOW", rules=(r_b, r_a)))
        self.assertEqual(p1.budget_cap_cny, p2.budget_cap_cny)
        self.assertEqual(p1.budget_cap_cny, 950.0)
        self.assertEqual(p1.conflicts, p2.conflicts)

    def test_cert_alias_normalization_and_eligibility(self) -> None:
        self.assertEqual(normalize_cert_level("eanx"), "NITROX")
        self.assertEqual(normalize_cert_level("trimix"), "TECH")
        self.assertEqual(normalize_cert_level("unknown-level"), "OW")
        self.assertTrue(self.service.check_cert_eligibility("TECH", "AOW"))
        self.assertFalse(self.service.check_cert_eligibility("OW", "AOW"))
        self.assertEqual(self.service.cert_depth_limit("NITROX"), 32.0)

    def test_dirty_values_and_metrics_tracking(self) -> None:
        raw = {
            "request_id": "req-dirty",
            "diver_id": "diver-3",
            "cert_level": "AOW",
            "party_size": "invalid",
            "rules": [
                {"rule_id": "R-NAN", "field_name": "budget_cap_cny", "priority": 30, "value": "NaN"},
                {"rule_id": "R-NITROX-STR", "field_name": "prefer_nitrox", "priority": 30, "value": "yes"},
            ],
        }
        profile = self.service.parse_request(raw)
        self.assertEqual(profile.party_size, 1)
        self.assertEqual(profile.budget_cap_cny, 1500.0)
        self.assertTrue(profile.prefer_nitrox)
        metrics = self.service.metrics()
        self.assertEqual(metrics["resolved_requests"], 1)


if __name__ == "__main__":
    unittest.main()
