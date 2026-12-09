"""Tests for buoy-measured current replay, confidence-gated warnings, and score correction.

Covers the acceptance properties from the task:
- constant / near-zero readings never produce non-finite or unbounded scores;
- whole-batch and chunked replay are exactly equivalent;
- one broken probe cannot change assessments/scores of sibling sites in the same reef area;
- warning timing is governed by reading confidence (early for credible surges, delayed for
  low-confidence streams, immediate critical for credible extremes);
- the ranking receipt records whether a warning fired and the supporting basis;
- 10k-observation replay is fast and memory-light.
"""

from __future__ import annotations

import io
import json
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from diving_charter_rank import cli
from diving_charter_rank.buoy_current_guard import (
    BuoyCurrentConfig,
    BuoyCurrentGuardService,
    BuoyReplayEngine,
    compare_batch_and_chunks,
    generate_buoy_dataset,
    replay_in_chunks,
    replay_observations,
)
from diving_charter_rank.buoy_current_guard.scenarios import (
    _isolation_dataset,
    _surge_series,
    run_fault_replay,
)
from diving_charter_rank.server import DEFAULT_POLICY_FILE, PROJECT_ROOT, create_app

SAMPLE_BUOY = PROJECT_ROOT / "sample_data" / "buoy_observations.json"
SAMPLE_FAULT = PROJECT_ROOT / "sample_data" / "buoy_fault_scenario.json"
SAMPLE_CANDIDATES = PROJECT_ROOT / "sample_data" / "charter_candidates.json"


def _assert_finite_bounded(testcase: unittest.TestCase, result) -> None:
    for site in result.assessments:
        for value in (
            site.mean_speed_knots,
            site.std_speed_knots,
            site.confidence,
            site.evidence_score,
            site.correction_factor,
        ):
            testcase.assertTrue(value is None or (isinstance(value, float) and math_isfinite(value)),
                            f"non-finite statistic for {site.site_id}: {value!r}")
        testcase.assertGreaterEqual(site.correction_factor, BuoyCurrentConfig().correction_floor - 1e-12)
        testcase.assertLessEqual(site.correction_factor, BuoyCurrentConfig().correction_ceiling + 1e-12)


def math_isfinite(value: float) -> bool:
    import math

    return math.isfinite(value)


class TestFinitenessAndBounds(unittest.TestCase):
    def test_long_constant_stream_keeps_scores_finite_and_bounded(self) -> None:
        readings = [
            {"probe_id": "P-C", "site_id": "S-C", "reef_zone": "R", "timestamp": f"2026-11-20T00:{i:02d}:00Z",
             "current_speed_knots": 0.5, "confidence": 1.0}
            for i in range(120)
        ]
        result = replay_observations(readings)
        _assert_finite_bounded(self, result)
        site = result.assessment_by_site("S-C")
        self.assertIsNotNone(site)
        # A long exact-frozen probe is quarantined and its correction is exactly neutral.
        self.assertEqual(site.status, "probe_fault")
        self.assertEqual(site.correction_factor, 1.0)
        self.assertFalse(site.warning)

        from diving_charter_rank.buoy_current_guard import correct_scores_by_charter

        corrections = correct_scores_by_charter(
            {"CH-1": 1.1, "CH-2": 0.0, "CH-3": 1.5},
            result,
            site_hint_by_charter={"CH-1": "S-C", "CH-2": "S-C", "CH-3": "S-C"},
        )
        for correction in corrections.values():
            self.assertTrue(math_isfinite(correction.corrected_score))
            self.assertGreaterEqual(correction.corrected_score, 0.0)
            self.assertLessEqual(correction.corrected_score, 1.5)

    def test_exact_zero_and_near_zero_streams_are_safe(self) -> None:
        zeros = [
            {"probe_id": "P-Z", "site_id": "S-Z", "reef_zone": "R", "current_speed_knots": 0.0, "confidence": 1.0}
            for _ in range(6)
        ]
        result = replay_observations(zeros)
        site = result.assessment_by_site("S-Z")
        self.assertEqual(site.status, "ok")
        self.assertEqual(site.std_speed_knots, 0.0)
        self.assertGreaterEqual(site.correction_factor, 1.0)
        self.assertLessEqual(site.correction_factor, 1.06)
        self.assertFalse(result.warning)

        near = [
            {"probe_id": "P-N", "site_id": "S-N", "reef_zone": "R",
             "current_speed_knots": round(0.02 + 0.015 * (i % 3), 4), "confidence": 0.98}
            for i in range(20)
        ]
        near_result = replay_observations(near)
        _assert_finite_bounded(self, near_result)
        self.assertEqual(near_result.assessment_by_site("S-N").status, "ok")

    def test_garbage_readings_never_raise_or_produce_nan(self) -> None:
        weird_values = [None, float("nan"), float("inf"), -3.0, "not-a-number", "", 2.0]
        readings = []
        for i, value in enumerate(weird_values):
            readings.append(
                {"probe_id": "P-G", "site_id": "S-G", "reef_zone": "R",
                 "timestamp": f"t{i}", "current_speed_knots": value, "confidence": 0.5}
            )
        result = replay_observations(readings)
        _assert_finite_bounded(self, result)
        # The finite valid reading still yields a usable bounded factor.
        site = result.assessment_by_site("S-G")
        self.assertIn(site.status, ("ok", "probe_fault"))
        self.assertTrue(all(math_isfinite(v) for v in (site.mean_speed_knots, site.std_speed_knots, site.correction_factor)))

    def test_custom_config_clamps_and_floors(self) -> None:
        config = BuoyCurrentConfig(
            comfortable_speed_knots=1.0,
            penalty_full_speed_knots=2.0,
            correction_floor=0.5,
            correction_ceiling=1.1,
        )
        readings = [
            {"probe_id": "P-X", "site_id": "S-X", "reef_zone": "R",
             "current_speed_knots": 9.9, "confidence": 1.0}
            for _ in range(5)
        ]
        result = replay_observations(readings, config)
        site = result.assessment_by_site("S-X")
        self.assertGreaterEqual(site.correction_factor, 0.5 - 1e-9)
        self.assertLessEqual(site.correction_factor, 1.1 + 1e-9)


class TestBatchChunkEquivalence(unittest.TestCase):
    def test_batch_and_chunked_replay_identical_across_chunk_sizes(self) -> None:
        observations = generate_buoy_dataset(3000, seed=7)
        batch = replay_observations(observations).to_dict()
        for chunk_size in (1, 2, 7, 64, 256, 10_000):
            chunked = replay_in_chunks(observations, chunk_size=chunk_size).to_dict()
            self.assertEqual(batch["sites"], chunked["sites"], f"site payload differs at chunk={chunk_size}")
            self.assertEqual(batch["warning"], chunked["warning"])
            self.assertEqual(batch["warning_code"], chunked["warning_code"])
            self.assertEqual(batch["probe_faults"], chunked["probe_faults"])

    def test_compare_helper_reports_consistent(self) -> None:
        observations = generate_buoy_dataset(1200, seed=11)
        report = compare_batch_and_chunks(observations, chunk_size=37)
        self.assertTrue(report["consistent"])
        self.assertEqual(report["batch_site_factors"], report["chunk_site_factors"])

    def test_one_engine_fed_in_chunks_matches_one_shot(self) -> None:
        observations = _surge_series(0.95) + _isolation_dataset(fault_a=False)[:25]
        one_shot = replay_observations(observations)
        engine = BuoyReplayEngine()
        for start in range(0, len(observations), 5):
            engine.feed_many(observations[start : start + 5])
        chunked = engine.result()
        self.assertEqual(
            [a.to_dict() for a in one_shot.assessments],
            [a.to_dict() for a in chunked.assessments],
        )

    def test_service_chunk_verification(self) -> None:
        service = BuoyCurrentGuardService()
        observations = generate_buoy_dataset(500, seed=3)
        result = service.replay(observations)
        verification = service.verify_chunk_equivalence(observations, chunk_size=13)
        self.assertTrue(verification["consistent"])
        self.assertEqual(result.observation_count, 500)


class TestProbeFaultIsolation(unittest.TestCase):
    def test_broken_probe_leaves_sibling_sites_untouched(self) -> None:
        healthy = replay_observations(_isolation_dataset(fault_a=False))
        faulted = replay_observations(_isolation_dataset(fault_a=True))

        healthy_b = healthy.assessment_by_site("S-B").to_dict()
        faulted_b = faulted.assessment_by_site("S-B").to_dict()
        healthy_c = healthy.assessment_by_site("S-C").to_dict()
        faulted_c = faulted.assessment_by_site("S-C").to_dict()
        self.assertEqual(healthy_b, faulted_b)
        self.assertEqual(healthy_c, faulted_c)

        from diving_charter_rank.buoy_current_guard import correct_scores_by_charter

        scores = {"CH-B": 0.92, "CH-C": 1.05}
        hints = {"CH-B": "S-B", "CH-C": "S-C"}
        zones = {"CH-B": "R-ISO", "CH-C": "R-ISO"}
        before = correct_scores_by_charter(scores, healthy, hints, zones)
        after = correct_scores_by_charter(scores, faulted, hints, zones)
        for charter_id in scores:
            self.assertEqual(before[charter_id].factor, after[charter_id].factor)
            self.assertEqual(before[charter_id].corrected_score, after[charter_id].corrected_score)

        broken = faulted.assessment_by_site("S-A")
        self.assertEqual(broken.status, "probe_fault")
        self.assertEqual(broken.correction_factor, 1.0)
        self.assertFalse(broken.warning)
        self.assertTrue(faulted.probe_faults)

    def test_combined_replay_matches_independent_site_replay(self) -> None:
        dataset = _isolation_dataset(fault_a=True)
        combined = replay_observations(dataset)
        for site_id in ("S-B", "S-C"):
            solo = replay_observations([r for r in dataset if r["site_id"] == site_id])
            self.assertEqual(
                combined.assessment_by_site(site_id).to_dict(),
                solo.assessment_by_site(site_id).to_dict(),
            )

    def test_fault_sample_file_replays_with_isolation_report(self) -> None:
        payload = json.loads(SAMPLE_FAULT.read_text(encoding="utf-8"))
        result = replay_observations(payload["observations"])
        self.assertTrue(any(f["site_id"] == "site-iso-a" for f in result.probe_faults))
        self.assertFalse(result.assessment_by_site("site-iso-b").warning)
        self.assertFalse(result.assessment_by_site("site-iso-c").warning)
        # Sibling factors are non-neutral but finite and unchanged by the A fault.
        for site_id in ("site-iso-b", "site-iso-c"):
            site = result.assessment_by_site(site_id)
            self.assertTrue(math_isfinite(site.correction_factor))


class TestConfidenceWarningTiming(unittest.TestCase):
    def test_high_confidence_surge_warns_early_with_basis(self) -> None:
        result = replay_observations(_surge_series(0.95))
        site = result.assessment_by_site("S-CONF")
        self.assertTrue(site.warning)
        self.assertIn(site.warning_code, ("CURRENT_SURGE_WARNING", "CURRENT_CRITICAL_WARNING"))
        self.assertIsNotNone(site.first_warning_ordinal)
        self.assertLessEqual(site.first_warning_ordinal, 9)
        self.assertTrue(any("WARNING BASIS" in line for line in site.basis))
        # The crossing trigger is preserved as structured evidence on the assessment.
        self.assertTrue(site.evidence)
        self.assertTrue(any(item.get("code") == site.warning_code for item in site.evidence))
        # Report-level receipt-style fields.
        payload = result.to_dict()
        self.assertIn("warning", payload)
        self.assertIn("basis", payload)
        self.assertTrue(payload["warning"])
        self.assertTrue(payload["basis"])

    def test_low_confidence_waits_for_more_confirmations(self) -> None:
        high = replay_observations(_surge_series(0.95)).assessment_by_site("S-CONF")
        low_short = replay_observations(_surge_series(0.15)).assessment_by_site("S-CONF")
        self.assertTrue(high.warning)
        # The low-confidence stream either has not warned in the short window or warns strictly later.
        self.assertTrue(
            not low_short.warning
            or (
                low_short.first_warning_ordinal is not None
                and high.first_warning_ordinal is not None
                and low_short.first_warning_ordinal > high.first_warning_ordinal
            )
        )
        low_long = replay_observations(_surge_series(0.15, broken=True)).assessment_by_site("S-CONF")
        self.assertTrue(low_long.warning)
        self.assertGreater(low_long.first_warning_ordinal, high.first_warning_ordinal)

    def test_single_credible_extreme_is_critical_but_low_confidence_spike_is_not(self) -> None:
        extreme = [
            {"probe_id": "P-EXT", "site_id": "S-EXT", "reef_zone": "R", "timestamp": f"t{i}",
             "current_speed_knots": 0.6, "confidence": 0.99}
            for i in range(3)
        ]
        extreme.append({"probe_id": "P-EXT", "site_id": "S-EXT", "reef_zone": "R", "timestamp": "t3",
                        "current_speed_knots": 3.3, "confidence": 0.98})
        high = replay_observations(extreme).assessment_by_site("S-EXT")
        self.assertTrue(high.warning)
        self.assertEqual(high.warning_code, "CURRENT_CRITICAL_WARNING")
        self.assertEqual(high.first_warning_ordinal, 4)

        glitch = [dict(record) for record in extreme]
        glitch[-1]["confidence"] = 0.1
        low = replay_observations(glitch).assessment_by_site("S-EXT")
        self.assertFalse(low.warning and low.warning_code == "CURRENT_CRITICAL_WARNING")

    def test_benign_oscillation_does_not_false_alarm(self) -> None:
        readings = [
            {"probe_id": "P-BENIGN", "site_id": "S-BENIGN", "reef_zone": "R", "timestamp": f"t{i}",
             "current_speed_knots": round(1.10 + 0.08 * ((i * 7) % 5) / 4.0, 3), "confidence": 0.9}
            for i in range(40)
        ]
        site = replay_observations(readings).assessment_by_site("S-BENIGN")
        self.assertFalse(site.warning)
        self.assertIn(site.alert_level, ("none", "watch"))


class TestCorrectionDirectionAndBounds(unittest.TestCase):
    def test_strong_current_penalises_calm_bonus(self) -> None:
        config = BuoyCurrentConfig()
        strong = replay_observations(
            [{"probe_id": "P", "site_id": "S", "reef_zone": "R",
              "current_speed_knots": 2.6, "confidence": 1.0} for _ in range(3)]
        ).assessment_by_site("S")
        calm = replay_observations(
            [{"probe_id": "P", "site_id": "S", "reef_zone": "R",
              "current_speed_knots": 0.2, "confidence": 1.0} for _ in range(3)]
        ).assessment_by_site("S")
        self.assertLess(strong.correction_factor, 1.0)
        self.assertGreater(calm.correction_factor, 1.0)
        self.assertGreater(strong.correction_factor, config.correction_floor - 1e-9)

    def test_low_confidence_blends_correction_toward_neutral(self) -> None:
        high = replay_observations(
            [{"probe_id": "P", "site_id": "S", "reef_zone": "R",
              "current_speed_knots": 2.6, "confidence": 1.0} for _ in range(3)]
        ).assessment_by_site("S")
        low = replay_observations(
            [{"probe_id": "P", "site_id": "S", "reef_zone": "R",
              "current_speed_knots": 2.6, "confidence": 0.1} for _ in range(3)]
        ).assessment_by_site("S")
        self.assertGreater(low.correction_factor, high.correction_factor)
        self.assertAlmostEqual(low.correction_factor, 1.0, delta=0.02)


class TestAppAndHttpIntegration(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="test_buoy_e2e_")
        self.tmp = Path(self._tmp.name)
        self.app = create_app(
            db_path=self.tmp / "buoy_wal.sqlite3",
            receipt_dir=self.tmp / "receipts",
            seed_policy_path=DEFAULT_POLICY_FILE,
        )
        self.bundle = json.loads(SAMPLE_CANDIDATES.read_text(encoding="utf-8"))
        self.buoy_bundle = json.loads(SAMPLE_BUOY.read_text(encoding="utf-8"))
        self.fault_bundle = json.loads(SAMPLE_FAULT.read_text(encoding="utf-8"))

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_rank_receipt_contains_buoy_warning_and_basis(self) -> None:
        receipt = self.app.rank_charters(
            raw_request=self.bundle["request"],
            raw_candidates=self.bundle["candidates"],
            top_k=6,
            buoy_observations=self.buoy_bundle["observations"],
        )
        self.assertIn("buoy_current", receipt)
        buoy = receipt["buoy_current"]
        self.assertIsInstance(buoy["warning"], bool)
        self.assertTrue(buoy["warning"])
        self.assertEqual(buoy["warning_code"], "CURRENT_SURGE_WARNING")
        self.assertTrue(buoy["basis"])
        # The Raja candidate joins the multi-site reef rollup and carries correction audit.
        raja = next(v for v in receipt["ranked_voyages"] if v["charter_id"] == "CH-RAJA-01")
        self.assertIsNotNone(raja["buoy_factor"])
        self.assertTrue(raja["buoy_warning"])
        self.assertIsNotNone(raja["buoy_corrected_score"])
        # Receipt JSON was atomically persisted with the buoy section.
        receipt_path = Path(receipt["receipt_path"])
        self.assertTrue(receipt_path.is_file())
        persisted = json.loads(receipt_path.read_text(encoding="utf-8"))
        self.assertIn("buoy_current", persisted)
        self.assertTrue(persisted["buoy_current"]["warning"])

    def test_buoy_input_isolated_in_receipt_cache(self) -> None:
        first = self.app.rank_charters(
            raw_request=self.bundle["request"], raw_candidates=self.bundle["candidates"], top_k=6,
            buoy_observations=self.buoy_bundle["observations"],
        )
        self.assertFalse(first["stage_cache"]["voyage_rank_receipt"])
        second = self.app.rank_charters(
            raw_request=self.bundle["request"], raw_candidates=self.bundle["candidates"], top_k=6,
            buoy_observations=self.buoy_bundle["observations"],
        )
        self.assertTrue(second["stage_cache"]["voyage_rank_receipt"])
        self.assertEqual(second["buoy_current"]["warning_code"], first["buoy_current"]["warning_code"])

        faulted = self.app.rank_charters(
            raw_request=self.bundle["request"], raw_candidates=self.bundle["candidates"], top_k=6,
            buoy_observations=self.fault_bundle["observations"],
        )
        # Different buoy fingerprint must not serve the cached healthy receipt.
        self.assertFalse(faulted["stage_cache"]["voyage_rank_receipt"])
        self.assertTrue(faulted["buoy_current"]["probe_faults"])

    def test_http_buoy_replay_route_and_rank_payload(self) -> None:
        status, body = self.app.dispatch(
            "POST", "/api/buoy/replay",
            {"observations": self.buoy_bundle["observations"], "chunk_size": 48, "verify_chunks": True},
        )
        self.assertEqual(status, 200)
        self.assertTrue(body["warning"])
        self.assertTrue(body["chunk_verification"]["consistent"])

        status_bad, bad_body = self.app.dispatch("POST", "/api/buoy/replay", {"observations": "nope"})
        self.assertEqual(status_bad, 400)
        self.assertEqual(bad_body["error_code"], "ERR_INVALID_BUOY_PAYLOAD")

        status_rank, rank_body = self.app.dispatch(
            "POST", "/api/charters/rank",
            {
                "request": self.bundle["request"],
                "candidates": self.bundle["candidates"],
                "top_k": 6,
                "buoy_observations": self.buoy_bundle["observations"],
            },
        )
        self.assertEqual(status_rank, 200)
        self.assertIn("buoy_current", rank_body)
        routes = {r["path"] for r in self.app.dispatch("GET", "/routes")[1]["routes"]}
        self.assertIn("/api/buoy/replay", routes)

    def test_no_buoy_input_keeps_legacy_receipt_shape(self) -> None:
        receipt = self.app.rank_charters(
            raw_request=self.bundle["request"], raw_candidates=self.bundle["candidates"], top_k=6,
        )
        self.assertIsNone(receipt["buoy_current"])
        for voyage in receipt["ranked_voyages"]:
            self.assertIsNone(voyage["buoy_factor"])


class TestCliCommands(unittest.TestCase):
    def _run_cli(self, args: list[str]) -> tuple[int, dict]:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli.main(args)
        return code, json.loads(buf.getvalue())

    def test_buoy_replay_cli_on_sample_file(self) -> None:
        code, payload = self._run_cli(
            ["buoy-replay", "--observations", str(SAMPLE_BUOY), "--chunk-size", "48"]
        )
        self.assertEqual(code, 0)
        self.assertEqual(payload["observation_count"], 360)
        self.assertTrue(payload["warning"])
        self.assertTrue(payload["chunk_verification"]["consistent"])

    def test_fault_replay_cli_all_scenarios_pass(self) -> None:
        code, payload = self._run_cli(["fault-replay"])
        self.assertEqual(code, 0, json.dumps(payload, ensure_ascii=False)[:1000])
        self.assertTrue(payload["all_passed"])
        self.assertGreaterEqual(payload["scenario_count"], 4)

    def test_fuzz_alias_runs(self) -> None:
        code, payload = self._run_cli(["fuzz", "--fuzz-iterations", "40"])
        self.assertEqual(code, 0)
        self.assertTrue(payload["all_passed"])
        self.assertTrue(payload["fuzz"]["passed"])
        self.assertEqual(payload["fuzz"]["failure_count"], 0)

    def test_bench_cli_small_count_reports_budget(self) -> None:
        code, payload = self._run_cli(["bench", "--count", "1000"])
        self.assertEqual(code, 0)
        self.assertEqual(payload["observation_count"], 1000)
        self.assertIn("time_ratio_replay_over_rank", payload)
        self.assertIn("peak_memory_kb", payload)
        self.assertTrue(payload["passes_time_budget"])
        self.assertTrue(payload["passes_memory_budget"])

    def test_rank_cli_with_buoy_file(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_buoy_cli_") as tmp:
            tmp_path = Path(tmp)
            args = [
                "--db-path", str(tmp_path / "cli.sqlite3"),
                "--receipt-dir", str(tmp_path / "receipts"),
                "rank-charters",
                "--candidates", str(SAMPLE_CANDIDATES),
                "--buoy-file", str(SAMPLE_BUOY),
                "--top-k", "5",
            ]
            code, payload = self._run_cli(args)
            self.assertEqual(code, 0)
            self.assertIn("buoy_current", payload)
            self.assertTrue(payload["buoy_current"]["warning"])
            self.assertEqual(len(payload["ranked_voyages"]), 5)


class TestTenThousandObservationPerformance(unittest.TestCase):
    def test_10k_replay_is_fast_and_equivalent(self) -> None:
        observations = generate_buoy_dataset(10_000, seed=2611)
        started = time.perf_counter()
        result = replay_observations(observations)
        elapsed = time.perf_counter() - started
        self.assertLess(elapsed, 2.0, f"10k replay took {elapsed:.3f}s")
        self.assertEqual(result.observation_count, 10_000)
        _assert_finite_bounded(self, result)
        comparison = compare_batch_and_chunks(observations, chunk_size=257)
        self.assertTrue(comparison["consistent"])


if __name__ == "__main__":
    unittest.main()
