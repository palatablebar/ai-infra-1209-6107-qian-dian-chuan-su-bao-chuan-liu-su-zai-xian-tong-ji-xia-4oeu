"""Unit tests for charter_feature_norm Welford single-pass scaling and constant column safety."""

from __future__ import annotations

import math
import unittest

from diving_charter_rank.charter_feature_norm import (
    CharterCandidate,
    CharterFeatureNormService,
)
from diving_charter_rank.charter_feature_norm.feature_scaler import WelfordRunningAccumulator


def _make_candidate(
    cid: str,
    price: float | None = 850.0,
    nitrox: float | None = 32.0,
    age: float | None = 4.0,
    vis: float | None = 25.0,
    is_padding: bool = False,
) -> CharterCandidate:
    return CharterCandidate.from_dict(
        {
            "charter_id": cid,
            "vessel_name": f"Vessel {cid}",
            "operator_id": "OP-TEST",
            "zone_id": "raja-ampat",
            "reef_style": "coral_wall",
            "min_cert_level": "AOW",
            "max_depth_m": 25.0,
            "vessel_age_years": age,
            "nitrox_blend_pct": nitrox,
            "visibility_meters": vis,
            "price_per_dive_cny": price,
            "guide_ratio": 0.25,
            "total_berths": 12,
            "booked_berths": 8,
            "min_berths_to_sail": 6,
            "departure_iso": "2026-11-22T02:00:00Z",
            "tide_window_start_iso": "2026-11-22T01:00:00Z",
            "tide_window_end_iso": "2026-11-22T05:00:00Z",
            "current_knots": 1.2,
            "raw_logits": [2.0, 0.5, -0.5],
            "is_padding": is_padding,
        }
    )


class TestCharterFeatureNorm(unittest.TestCase):
    def setUp(self) -> None:
        self.service = CharterFeatureNormService()

    def test_welford_prevents_high_offset_variance_cancellation(self) -> None:
        base = 1e8
        eps_series = [base + 0.001, base + 0.002, base + 0.003, base + 0.004]
        stats = self.service.summarize_series(eps_series, field_name="price_per_dive_cny")
        # True population variance of [1, 2, 3, 4] * 1e-3 is 1.25e-6
        expected_var = 1.25e-6
        self.assertGreater(stats.variance, 0.0)
        self.assertAlmostEqual(stats.variance, expected_var, places=9)
        self.assertAlmostEqual(stats.std, math.sqrt(expected_var), places=6)
        self.assertFalse(stats.is_constant)

    def test_constant_column_avoids_division_by_zero(self) -> None:
        cands = [
            _make_candidate("C1", price=100000.001, nitrox=32.0, age=3.0),
            _make_candidate("C2", price=100000.003, nitrox=32.0, age=5.0),
            _make_candidate("C3", price=100000.005, nitrox=32.0, age=7.0),
        ]
        batch = self.service.normalize_candidates(cands)
        self.assertIn("nitrox_blend_pct", batch.zero_variance_columns)
        self.assertTrue(batch.column_stats["nitrox_blend_pct"].is_constant)
        for vec in batch.vectors:
            self.assertEqual(vec.z_features["nitrox_blend_pct"], 0.0)
            self.assertTrue(all(math.isfinite(v) for v in vec.z_features.values()))
            self.assertIn("nitrox_blend_pct", vec.zero_variance_fields)

    def test_missing_and_non_finite_values_imputed_cleanly(self) -> None:
        cands = [
            _make_candidate("C1", age=4.0, vis=20.0),
            _make_candidate("C2", age=None, vis=float("nan")),
            _make_candidate("C3", age=8.0, vis=30.0),
        ]
        batch = self.service.normalize_candidates(cands)
        self.assertEqual(batch.total_imputed_values, 2)
        c2_vec = batch.vectors[1]
        self.assertIn("vessel_age_years", c2_vec.imputed_fields)
        self.assertIn("visibility_meters", c2_vec.imputed_fields)
        self.assertAlmostEqual(c2_vec.raw_filled["vessel_age_years"], 6.0, places=6)
        self.assertAlmostEqual(c2_vec.raw_filled["visibility_meters"], 25.0, places=6)
        self.assertAlmostEqual(c2_vec.z_features["vessel_age_years"], 0.0, places=6)

    def test_parallel_welford_merge_matches_single_pass(self) -> None:
        values = [1e5 + 0.01 * i for i in range(1, 21)]
        full = WelfordRunningAccumulator("price_per_dive_cny")
        for val in values:
            full.update(val)

        left = WelfordRunningAccumulator("price_per_dive_cny")
        right = WelfordRunningAccumulator("price_per_dive_cny")
        for val in values[:8]:
            left.update(val)
        for val in values[8:]:
            right.update(val)
        merged_stats = left.merge(right).finalize()
        full_stats = full.finalize()

        self.assertAlmostEqual(merged_stats.mean, full_stats.mean, places=10)
        self.assertAlmostEqual(merged_stats.variance, full_stats.variance, places=10)

    def test_padding_candidates_excluded_from_fitted_statistics(self) -> None:
        real_cands = [
            _make_candidate("C1", age=2.0),
            _make_candidate("C2", age=6.0),
        ]
        pad = _make_candidate("PAD-1", age=999.0, is_padding=True)
        batch_clean = self.service.normalize_candidates(real_cands)
        batch_padded = self.service.normalize_candidates(real_cands + [pad])
        self.assertAlmostEqual(
            batch_clean.column_stats["vessel_age_years"].mean,
            batch_padded.column_stats["vessel_age_years"].mean,
            places=10,
        )
        self.assertAlmostEqual(
            batch_clean.column_stats["vessel_age_years"].std,
            batch_padded.column_stats["vessel_age_years"].std,
            places=10,
        )

    def test_reference_stats_lock_and_metrics(self) -> None:
        base_cands = [_make_candidate("C1", age=2.0), _make_candidate("C2", age=8.0)]
        self.service.fit_reference(base_cands)
        single = self.service.normalize_single(_make_candidate("C3", age=5.0))
        self.assertAlmostEqual(single.z_features["vessel_age_years"], 0.0, places=6)
        metrics = self.service.metrics()
        self.assertTrue(metrics["has_reference_stats"])
        self.assertEqual(metrics["vectors_normalized"], 1)


if __name__ == "__main__":
    unittest.main()
