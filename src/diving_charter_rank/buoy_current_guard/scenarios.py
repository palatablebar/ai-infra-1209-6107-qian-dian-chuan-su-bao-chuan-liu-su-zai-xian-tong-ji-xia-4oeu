"""Deterministic dataset generation, performance benchmarking, and adversarial fault replay.

This module powers the ``bench`` and ``fault-replay`` CLI subcommands (and the unit tests).
Everything is deterministic with a fixed seed so the 10k-observation budget and the fault
isolation invariants can be re-checked anywhere.
"""

from __future__ import annotations

import math
import os
import platform
import random
import statistics
import tempfile
import time
import tracemalloc
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

from diving_charter_rank.buoy_current_guard.contracts import BuoyCurrentConfig
from diving_charter_rank.buoy_current_guard.engine import (
    compare_batch_and_chunks,
    replay_in_chunks,
    replay_observations,
)
from diving_charter_rank.buoy_current_guard.corrector import correct_scores_by_charter

BASE_TS = datetime(2026, 11, 20, 0, 0, 0, tzinfo=timezone.utc)


def _iso(offset_seconds: int) -> str:
    return (BASE_TS + timedelta(seconds=offset_seconds)).strftime("%Y-%m-%dT%H:%M:%SZ")


# (site_id, probe_id, reef_zone, pattern, base, amplitude, confidence)
DATASET_SITES: tuple[tuple[str, str, str, str, float, float, float], ...] = (
    ("site-raja-blue", "PROBE-RAJA-01", "reef-raja-ampat", "surge", 0.80, 0.08, 0.96),
    ("site-raja-manta", "PROBE-RAJA-02", "reef-raja-ampat", "calm", 0.55, 0.05, 0.95),
    ("site-coron-wreck", "PROBE-CORON-01", "reef-coron-bay", "moderate", 1.30, 0.15, 0.88),
    ("site-coron-pass", "PROBE-CORON-02", "reef-coron-bay", "calm", 0.70, 0.06, 0.94),
    ("site-komodo-drift", "PROBE-KOM-01", "reef-komodo-north", "variable", 1.60, 0.20, 0.90),
    ("site-komodo-bay", "PROBE-KOM-02", "reef-komodo-north", "near_zero", 0.05, 0.03, 0.97),
)


def _pattern_speed(pattern: str, i: int, m: int, rng: random.Random, base: float, amp: float) -> float:
    noise = rng.uniform(-amp, amp)
    if pattern == "surge":
        ramp_start = int(m * 0.72)
        if i >= ramp_start:
            progress = (i - ramp_start) / max(1, m - ramp_start - 1)
            return max(0.0, base + 1.75 * progress + noise * 0.6)
        return max(0.0, base + 0.08 * math.sin(i / 2.0) + noise)
    if pattern == "near_zero":
        return max(0.0, base + rng.uniform(-amp, amp))
    if pattern == "variable":
        return max(0.0, base + amp * math.sin(i / 1.7) + noise)
    if pattern == "moderate":
        return max(0.0, base + amp * math.sin(i / 3.0) + noise)
    return max(0.0, base + amp * math.sin(i / 2.4) + noise)  # calm


def generate_buoy_dataset(count: int = 10_000, seed: int = 2611) -> list[dict[str, Any]]:
    """Generate ``count`` deterministic buoy readings spread over six sites / three reef areas."""
    count = max(1, int(count))
    rng = random.Random(seed)
    sites = DATASET_SITES
    per_site, remainder = divmod(count, len(sites))
    observations: list[dict[str, Any]] = []
    ordinal = 0
    for site_index, (site_id, probe_id, reef_zone, pattern, base, amp, conf) in enumerate(sites):
        m = per_site + (1 if site_index < remainder else 0)
        for i in range(m):
            speed = _pattern_speed(pattern, i, m, rng, base, amp)
            observations.append(
                {
                    "observation_id": f"OBS-{ordinal:06d}",
                    "probe_id": probe_id,
                    "site_id": site_id,
                    "reef_zone": reef_zone,
                    "timestamp": _iso(ordinal * 300),
                    "current_speed_knots": round(speed, 3),
                    "confidence": round(min(1.0, max(0.0, conf + rng.uniform(-0.03, 0.02))), 3),
                    "quality": "good",
                }
            )
            ordinal += 1
    return observations


def _time_call(fn: Callable[[], Any], repeats: int, warmup: int = 1) -> tuple[list[float], Any]:
    for _ in range(warmup):
        value = fn()
    samples: list[float] = []
    last = value
    for _ in range(repeats):
        start = time.perf_counter()
        last = fn()
        samples.append((time.perf_counter() - start) * 1000.0)
    samples.sort()
    return samples, last


def _trace_peak_kb(fn: Callable[[], Any]) -> tuple[float, Any]:
    tracemalloc.start()
    try:
        value = fn()
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return peak / 1024.0, value


def run_benchmark(
    observation_count: int = 10_000,
    rank_repeats: int = 15,
    replay_repeats: int = 25,
    time_budget_ratio: float = 0.70,
) -> dict[str, Any]:
    """Compare 10k-observation replay against the current in-process same-batch charter ranking."""
    from diving_charter_rank.server import DEFAULT_POLICY_FILE, PROJECT_ROOT, create_app

    observations = generate_buoy_dataset(observation_count)
    replay_samples, replay_result = _time_call(
        lambda: replay_observations(observations), repeats=replay_repeats, warmup=2
    )
    replay_dict = replay_result.to_dict()  # include serialisation cost awareness separately
    replay_dict_ms, _ = _time_call(lambda: replay_result.to_dict(), repeats=replay_repeats, warmup=1)

    bundle_path = PROJECT_ROOT / "sample_data" / "charter_candidates.json"
    bundle = json_load(bundle_path)
    tmp_dir = Path(tempfile.mkdtemp(prefix="buoy_bench_rank_"))
    app = create_app(
        db_path=tmp_dir / "bench_wal.sqlite3",
        receipt_dir=tmp_dir / "receipts",
        seed_policy_path=DEFAULT_POLICY_FILE,
    )
    rank_samples, _ = _time_call(
        lambda: app.rank_charters(
            raw_request=bundle["request"], raw_candidates=bundle["candidates"], top_k=6, use_cache=False
        ),
        repeats=rank_repeats,
        warmup=1,
    )

    replay_peak_kb, _ = _trace_peak_kb(lambda: replay_observations(observations))
    rank_peak_kb, _ = _trace_peak_kb(
        lambda: app.rank_charters(
            raw_request=bundle["request"], raw_candidates=bundle["candidates"], top_k=6, use_cache=False
        )
    )

    replay_median = statistics.median(replay_samples)
    rank_median = statistics.median(rank_samples)
    ratio = replay_median / rank_median if rank_median > 0 else float("inf")
    memory_ratio = replay_peak_kb / rank_peak_kb if rank_peak_kb > 0 else float("inf")
    return {
        "mode": "buoy-replay-bench",
        "observation_count": observation_count,
        "replay_ms": {
            "min": round(replay_samples[0], 4),
            "median": round(replay_median, 4),
            "max": round(replay_samples[-1], 4),
            "to_dict_median": round(statistics.median(replay_dict_ms), 4),
            "repeats": replay_repeats,
        },
        "rank_same_batch_ms": {
            "min": round(rank_samples[0], 4),
            "median": round(rank_median, 4),
            "max": round(rank_samples[-1], 4),
            "candidate_count": len(bundle["candidates"]),
            "repeats": rank_repeats,
        },
        "time_ratio_replay_over_rank": round(ratio, 4),
        "time_budget_ratio": time_budget_ratio,
        "passes_time_budget": ratio <= time_budget_ratio,
        "peak_memory_kb": {
            "replay": round(replay_peak_kb, 1),
            "rank_same_batch": round(rank_peak_kb, 1),
            "ratio": round(memory_ratio, 4),
        },
        "passes_memory_budget": replay_peak_kb <= rank_peak_kb * 1.05,
        "replay_warning": replay_result.warning,
        "replay_alert_level": replay_result.alert_level,
        "site_count": replay_result.site_count,
        "python": platform.python_version(),
        "platform": platform.platform(),
    }


def json_load(path: Path) -> dict[str, Any]:
    import json

    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Fault-replay / adversarial invariant scenarios
# ---------------------------------------------------------------------------


def _check(name: str, ok: bool, detail: str = "") -> dict[str, Any]:
    return {"name": name, "ok": bool(ok), "detail": detail}


def _all_finite_assessments(result) -> bool:
    for site in result.assessments:
        for value in (
            site.mean_speed_knots,
            site.std_speed_knots,
            site.confidence,
            site.evidence_score,
            site.correction_factor,
        ):
            if value is not None and not math.isfinite(float(value)):
                return False
        if not (BuoyCurrentConfig().correction_floor - 1e-12 <= site.correction_factor <= BuoyCurrentConfig().correction_ceiling + 1e-12):
            return False
    return True


def scenario_constant_and_zero() -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    # Long exact-constant stream (also exercises stuck-quarantine path) -- scores must stay finite.
    constant = [
        {"probe_id": "P-CONST", "site_id": "S-CONST", "reef_zone": "R-FLAT", "seq": i,
         "timestamp": _iso(i * 60), "current_speed_knots": 0.5, "confidence": 1.0}
        for i in range(120)
    ]
    result = replay_observations(constant)
    checks.append(_check("long_constant_report_finite", _all_finite_assessments(result),
                         f"factor={result.assessment_by_site('S-CONST').correction_factor:.6f} "
                         f"status={result.assessment_by_site('S-CONST').status}"))
    scores = {"CH-C1": 1.1, "CH-C2": 0.4}
    corrections = correct_scores_by_charter(
        scores, result, site_hint_by_charter={"CH-C1": "S-CONST", "CH-C2": "S-CONST"}
    )
    finite = all(math.isfinite(c.corrected_score) and 0.0 <= c.corrected_score <= 1.5 for c in corrections.values())
    checks.append(_check("constant_scores_finite_bounded", finite,
                         ", ".join(f"{k}:{c.corrected_score:.4f}" for k, c in corrections.items())))

    # Exact zero stream (short, no stuck latch) -> calm factor must be finite and >= neutral.
    zeros = [
        {"probe_id": "P-ZERO", "site_id": "S-ZERO", "reef_zone": "R-FLAT",
         "timestamp": _iso(i * 60), "current_speed_knots": 0.0, "confidence": 1.0}
        for i in range(6)
    ]
    zero_result = replay_observations(zeros)
    z = zero_result.assessment_by_site("S-ZERO")
    checks.append(_check("near_zero_no_division_and_calm",
                         z is not None and math.isfinite(z.correction_factor) and z.correction_factor >= 1.0,
                         f"factor={z.correction_factor:.6f} std={z.std_speed_knots:.6f}"))

    # Near-zero jittered stream.
    near = [
        {"probe_id": "P-NEAR", "site_id": "S-NEAR", "reef_zone": "R-FLAT",
         "timestamp": _iso(i * 60), "current_speed_knots": round(0.02 + 0.015 * math.sin(i), 4),
         "confidence": 0.98}
        for i in range(20)
    ]
    near_result = replay_observations(near)
    n = near_result.assessment_by_site("S-NEAR")
    checks.append(_check("near_zero_jitter_finite", n is not None and math.isfinite(n.correction_factor)
                         and n.status == "ok", f"factor={n.correction_factor:.6f} status={n.status}"))

    # Chunk equivalence for the constant/zero bundle.
    bundle = constant + zeros + near
    eq = compare_batch_and_chunks(bundle, chunk_size=13)
    checks.append(_check("constant_zero_chunk_equivalence", eq["consistent"],
                         f"chunk_size=13 consistent={eq['consistent']}"))
    passed = all(c["ok"] for c in checks)
    return {"name": "constant_and_near_zero_finiteness", "passed": passed, "checks": checks}


def scenario_chunk_equivalence() -> dict[str, Any]:
    rng = random.Random(4242)
    observations: list[dict[str, Any]] = []
    sites = [("S1", "P1", "R1"), ("S2", "P2", "R1"), ("S3", "P3", "R2"), ("S4", "P4", "R2")]
    for i in range(2000):
        sid, pid, rz = sites[i % len(sites)]
        wave = 1.2 + 0.9 * math.sin(i / 23.0) + rng.uniform(-0.25, 0.25)
        observations.append(
            {"probe_id": pid, "site_id": sid, "reef_zone": rz, "timestamp": _iso(i * 120),
             "current_speed_knots": round(max(0.0, wave), 3),
             "confidence": round(rng.uniform(0.2, 1.0), 3)}
        )
    checks: list[dict[str, Any]] = []
    for chunk_size in (1, 7, 37, 256, 5000):
        eq = compare_batch_and_chunks(observations, chunk_size=chunk_size)
        checks.append(_check(f"chunk_size_{chunk_size}_identical", eq["consistent"],
                             f"warning batch={eq['batch_warning']} chunk={eq['chunk_warning']}"))
    # Direct engine API: feeding chunks one-by-one must equal the whole-batch report.
    batch = replay_observations(observations)
    one_by_one = replay_in_chunks(observations, chunk_size=1)
    checks.append(_check("chunk_size_1_payload_equal",
                         batch.to_dict()["sites"] == one_by_one.to_dict()["sites"], ""))
    passed = all(c["ok"] for c in checks)
    return {"name": "batch_vs_chunk_replay_equivalence", "passed": passed, "checks": checks}


def _surge_series(confidence: float, calm_n: int = 6, ramp_n: int = 8, broken: bool = False) -> list[dict[str, Any]]:
    obs: list[dict[str, Any]] = []
    idx = 0
    for i in range(calm_n):
        obs.append({"probe_id": "P-CONF", "site_id": "S-CONF", "reef_zone": "R-CONF",
                    "timestamp": _iso(idx * 60), "current_speed_knots": round(0.7 + 0.03 * math.sin(i), 3),
                    "confidence": confidence})
        idx += 1
    for i in range(ramp_n):
        speed = 0.9 + (2.5 - 0.9) * (i / max(1, ramp_n - 1))
        obs.append({"probe_id": "P-CONF", "site_id": "S-CONF", "reef_zone": "R-CONF",
                    "timestamp": _iso(idx * 60), "current_speed_knots": round(speed, 3),
                    "confidence": confidence})
        idx += 1
    if broken:
        for i in range(18):
            speed = 2.4 + 0.15 * math.sin(i)
            obs.append({"probe_id": "P-CONF", "site_id": "S-CONF", "reef_zone": "R-CONF",
                        "timestamp": _iso(idx * 60), "current_speed_knots": round(speed, 3),
                        "confidence": confidence})
            idx += 1
    return obs


def scenario_confidence_timing() -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    high = replay_observations(_surge_series(0.95))
    h = high.assessment_by_site("S-CONF")
    checks.append(_check("high_confidence_surge_warns_early",
                         h.warning and h.first_warning_ordinal is not None and h.first_warning_ordinal <= 9,
                         f"level={h.alert_level} code={h.warning_code} first_seq={h.first_warning_ordinal} "
                         f"evidence={h.evidence_score:.3f} factor={h.correction_factor:.4f}"))
    checks.append(_check("warning_has_written_basis", bool(h.basis) and any("WARNING BASIS" in line for line in h.basis),
                         h.basis[-1] if h.basis else ""))
    checks.append(_check("high_conf_correction_is_bounded_penalty",
                         h.correction_factor < 1.0 and h.correction_factor >= 0.80,
                         f"factor={h.correction_factor:.4f}"))

    low_short = replay_observations(_surge_series(0.15))
    ls = low_short.assessment_by_site("S-CONF")
    checks.append(_check("low_confidence_short_series_waits",
                         (not ls.warning) or (ls.first_warning_ordinal is not None and h.first_warning_ordinal is not None
                                              and ls.first_warning_ordinal > h.first_warning_ordinal),
                         f"low warning={ls.warning} first_seq={ls.first_warning_ordinal} evidence={ls.evidence_score:.3f} "
                         f"conf_mass={ls.confident_confirmations:.3f}"))

    low_long = replay_observations(_surge_series(0.15, broken=True))
    ll = low_long.assessment_by_site("S-CONF")
    checks.append(_check("low_confidence_extended_series_eventually_warns",
                         ll.warning and ll.first_warning_ordinal is not None and ll.first_warning_ordinal > (h.first_warning_ordinal or 0),
                         f"level={ll.alert_level} first_seq={ll.first_warning_ordinal} evidence={ll.evidence_score:.3f}"))

    # A single credible extreme reading must be able to raise the critical warning immediately.
    extreme = [
        {"probe_id": "P-EXT", "site_id": "S-EXT", "reef_zone": "R-EXT",
         "timestamp": _iso(i * 60), "current_speed_knots": 0.6, "confidence": 0.99}
        for i in range(3)
    ]
    extreme.append({"probe_id": "P-EXT", "site_id": "S-EXT", "reef_zone": "R-EXT",
                    "timestamp": _iso(4 * 60), "current_speed_knots": 3.3, "confidence": 0.98})
    er = replay_observations(extreme).assessment_by_site("S-EXT")
    checks.append(_check("single_high_confidence_extreme_critical",
                         er.warning and er.warning_code == "CURRENT_CRITICAL_WARNING",
                         f"level={er.alert_level} code={er.warning_code} first_seq={er.first_warning_ordinal}"))

    # A single low-confidence spike must not trigger the critical path.
    glitch = [dict(r) for r in extreme]
    glitch[-1]["confidence"] = 0.1
    gr = replay_observations(glitch).assessment_by_site("S-EXT")
    checks.append(_check("low_confidence_spike_no_critical",
                         not (gr.warning and gr.warning_code == "CURRENT_CRITICAL_WARNING"),
                         f"warning={gr.warning} code={gr.warning_code} level={gr.alert_level}"))

    passed = all(c["ok"] for c in checks)
    return {"name": "confidence_driven_warning_timing", "passed": passed, "checks": checks}


def _isolation_dataset(fault_a: bool) -> list[dict[str, Any]]:
    obs: list[dict[str, Any]] = []
    # Each probe keeps its own time axis starting at the same base instant, so timestamps of
    # sibling sites are identical whether or not probe A is faulted.
    if fault_a:
        for i in range(6):
            obs.append({"probe_id": "P-A", "site_id": "S-A", "reef_zone": "R-ISO",
                        "timestamp": _iso(i * 60), "current_speed_knots": None,
                        "confidence": 0.0, "status": "fault"})
        for j, bad in enumerate((float("nan"), "sensor_error", -999.0, None)):
            obs.append({"probe_id": "P-A", "site_id": "S-A", "reef_zone": "R-ISO",
                        "timestamp": _iso((6 + j) * 60), "current_speed_knots": bad,
                        "confidence": 0.0, "status": "broken"})
    else:
        for i in range(20):
            speed = 0.8 + 1.8 * (i / 19.0) + 0.05 * math.sin(i)
            obs.append({"probe_id": "P-A", "site_id": "S-A", "reef_zone": "R-ISO",
                        "timestamp": _iso(i * 60), "current_speed_knots": round(speed, 3),
                        "confidence": 0.95})
    # Site B / P-B: calm, slightly varying (never an exact long run).
    for i in range(30):
        obs.append({"probe_id": "P-B", "site_id": "S-B", "reef_zone": "R-ISO",
                    "timestamp": _iso(i * 60), "current_speed_knots": round(0.70 + 0.01 * (i % 3), 3),
                    "confidence": 0.96})
    # Site C / P-C: moderate variable (benign oscillation must not raise a surge warning).
    for i in range(30):
        obs.append({"probe_id": "P-C", "site_id": "S-C", "reef_zone": "R-ISO",
                    "timestamp": _iso(i * 60), "current_speed_knots": round(1.10 + 0.08 * ((i * 7) % 5) / 4.0, 3),
                    "confidence": 0.9})
    return obs


def scenario_probe_fault_isolation() -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    healthy = replay_observations(_isolation_dataset(fault_a=False))
    faulted = replay_observations(_isolation_dataset(fault_a=True))

    hb = healthy.assessment_by_site("S-B").to_dict()
    hc = healthy.assessment_by_site("S-C").to_dict()
    fb = faulted.assessment_by_site("S-B").to_dict()
    fc = faulted.assessment_by_site("S-C").to_dict()
    checks.append(_check("sibling_site_B_assessment_unchanged", hb == fb,
                         f"factor {hb['correction_factor']} -> {fb['correction_factor']}"))
    checks.append(_check("sibling_site_C_assessment_unchanged", hc == fc,
                         f"factor {hc['correction_factor']} -> {fc['correction_factor']}"))
    checks.append(_check("benign_oscillation_no_false_surge",
                         hc["warning"] is False and hc["alert_level"] in ("none", "watch"),
                         f"C level={hc['alert_level']} warning={hc['warning']} evidence={hc['evidence_score']:.3f}"))

    base_scores = {"CH-B": 0.92, "CH-C": 1.05}
    hints = {"CH-B": "S-B", "CH-C": "S-C"}
    zones = {"CH-B": "R-ISO", "CH-C": "R-ISO"}
    hc_map = correct_scores_by_charter(base_scores, healthy, hints, zones)
    fc_map = correct_scores_by_charter(base_scores, faulted, hints, zones)
    scores_same = all(
        hc_map[k].corrected_score == fc_map[k].corrected_score and hc_map[k].factor == fc_map[k].factor
        for k in base_scores
    )
    checks.append(_check("sibling_charter_scores_unchanged", scores_same,
                         ", ".join(f"{k}:{hc_map[k].corrected_score:.6f}->{fc_map[k].corrected_score:.6f}" for k in base_scores)))

    fa = faulted.assessment_by_site("S-A")
    checks.append(_check("broken_probe_quarantined_neutral",
                         fa.status == "probe_fault" and fa.correction_factor == 1.0 and not fa.warning,
                         f"status={fa.status} codes={fa.fault_codes} factor={fa.correction_factor}"))
    checks.append(_check("fault_recorded_in_report_basis",
                         bool(faulted.probe_faults) and any("S-A" in f["site_id"] for f in faulted.probe_faults),
                         str(faulted.probe_faults[0]["fault_codes"] if faulted.probe_faults else None)))

    # Independent per-site replay must agree with the combined replay (no cross-site coupling).
    b_only = replay_observations([r for r in _isolation_dataset(fault_a=True) if r["site_id"] == "S-B"])
    checks.append(_check("independent_site_replay_matches_combined",
                         b_only.assessment_by_site("S-B").to_dict() == fb, ""))

    # Same reef area rollup must be derivable without mutating siblings.
    rollup = faulted.assessment_for_key("R-ISO", zone_id="R-ISO")
    checks.append(_check("reef_zone_rollup_excludes_faulted_probe_view",
                         rollup is not None and rollup.site_id == "__zone__:R-ISO",
                         f"rollup factor={rollup.correction_factor if rollup else None}"))
    passed = all(c["ok"] for c in checks)
    return {"name": "single_probe_fault_isolation", "passed": passed, "checks": checks}


def scenario_performance_budget() -> dict[str, Any]:
    bench = run_benchmark(observation_count=10_000)
    checks = [
        _check("10k_replay_within_70pct_of_rank", bench["passes_time_budget"],
               f"ratio={bench['time_ratio_replay_over_rank']} "
               f"replay_median={bench['replay_ms']['median']}ms rank_median={bench['rank_same_batch_ms']['median']}ms "
               f"budget<= {bench['time_budget_ratio']}"),
        _check("replay_peak_memory_not_above_rank", bench["passes_memory_budget"],
               f"replay_peak={bench['peak_memory_kb']['replay']}KB rank_peak={bench['peak_memory_kb']['rank_same_batch']}KB "
               f"ratio={bench['peak_memory_kb']['ratio']}"),
    ]
    return {"name": "ten_thousand_observation_perf_budget", "passed": all(c["ok"] for c in checks),
            "checks": checks, "benchmark": bench}


def run_fault_replay(include_perf: bool = True) -> dict[str, Any]:
    scenarios = [
        scenario_constant_and_zero(),
        scenario_chunk_equivalence(),
        scenario_confidence_timing(),
        scenario_probe_fault_isolation(),
    ]
    if include_perf:
        scenarios.append(scenario_performance_budget())
    return {
        "mode": "fault-replay",
        "all_passed": all(s["passed"] for s in scenarios),
        "scenario_count": len(scenarios),
        "scenarios": scenarios,
    }


def run_fuzz(iterations: int = 200, seed: int = 99173) -> dict[str, Any]:
    """Randomised adversarial replay: no crashes, finite bounded outputs, chunk invariance."""
    rng = random.Random(seed)
    weird_speeds = [0.0, 0.0001, 1.5, 2.9, 9.9, -3.0, float("nan"), float("inf"), "abc", None, "1.2"]
    failures: list[dict[str, Any]] = []
    for it in range(iterations):
        site_count = rng.randint(1, 5)
        chunk = rng.choice([1, 2, 3, 7, 32, 10000])
        observations: list[dict[str, Any]] = []
        for i in range(rng.randint(1, 120)):
            site = f"S{rng.randrange(site_count)}"
            speed = rng.choice(weird_speeds) if rng.random() < 0.25 else round(rng.uniform(0, 3.5), 3)
            rec = {
                "probe_id": f"P-{site}",
                "site_id": site,
                "reef_zone": f"R{rng.randrange(max(1, site_count // 2))}",
                "timestamp": _iso(i * 60),
                "current_speed_knots": speed,
                "confidence": round(rng.uniform(0, 1), 3),
            }
            if rng.random() < 0.1:
                rec["status"] = rng.choice(["good", "fault", "broken", "online"])
            observations.append(rec)
        try:
            batch = replay_observations(observations)
            chunked = replay_in_chunks(observations, chunk_size=chunk)
            if not _all_finite_assessments(batch):
                failures.append({"iteration": it, "issue": "non-finite or out-of-range assessment"})
            b_dict = batch.to_dict()
            c_dict = chunked.to_dict()
            for key in ("chunk_consistent", "chunk_check"):
                b_dict.pop(key, None)
                c_dict.pop(key, None)
            if b_dict != c_dict:
                failures.append({"iteration": it, "issue": f"chunk mismatch at chunk_size={chunk}"})
        except Exception as exc:  # noqa: BLE001 - fuzz must report rather than crash the CLI
            failures.append({"iteration": it, "issue": f"{type(exc).__name__}: {exc}"})
    return {
        "mode": "fuzz",
        "iterations": iterations,
        "seed": seed,
        "failure_count": len(failures),
        "passed": not failures,
        "failures": failures[:20],
    }
