#!/usr/bin/env python3
"""Generate deterministic buoy observation sample bundles for the buoy_current_guard module.

Writes:
  sample_data/buoy_observations.json      healthy multi-site log with a developing surge
  sample_data/buoy_fault_scenario.json    one broken probe + two healthy sibling sites

Run from the repository root:  python3 scripts/generate_buoy_samples.py
The script is stdlib-only and deterministic (fixed seed / formulas, no randomness needed).
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DIR = ROOT / "sample_data"
BASE_TS = datetime(2026, 11, 20, 0, 0, 0, tzinfo=timezone.utc)


def iso(minutes: int) -> str:
    return (BASE_TS + timedelta(minutes=minutes)).strftime("%Y-%m-%dT%H:%M:%SZ")


def series(
    probe_id: str,
    site_id: str,
    reef_zone: str,
    speeds: list[float],
    confidence: float,
    start_minute: int = 0,
    step_minutes: int = 10,
    status: str = "good",
) -> list[dict]:
    return [
        {
            "observation_id": f"{probe_id}-{i:04d}",
            "probe_id": probe_id,
            "site_id": site_id,
            "reef_zone": reef_zone,
            "timestamp": iso(start_minute + i * step_minutes),
            "current_speed_knots": round(max(0.0, speed), 3),
            "confidence": confidence,
            "quality": status,
        }
        for i, speed in enumerate(speeds)
    ]


def build_healthy_bundle() -> dict:
    observations: list[dict] = []

    # Raja Ampat central reef: two dive sites / two probes in the SAME reef area.
    # Blue Corner probe records a clear late undercurrent surge (high credibility -> early warning).
    raja_blue = [0.7 + 0.04 * ((i * 5) % 3) for i in range(24)]
    for i in range(12):  # ramp over the last 12 readings
        raja_blue.append(0.9 + 1.7 * (i / 11.0))
    observations += series("PROBE-RAJA-01", "site-raja-blue-corner", "raja-ampat-central", raja_blue, 0.96)

    # Manta pass sibling site stays calm; its score must be unaffected by the Blue Corner surge.
    raja_manta = [0.55 + 0.03 * ((i * 3) % 4) / 3.0 for i in range(36)]
    observations += series("PROBE-RAJA-02", "site-raja-manta-pass", "raja-ampat-central", raja_manta, 0.95)

    # Coron bay wreck site: moderate steady current.
    coron = [1.25 + 0.12 * ((i * 7) % 5) / 4.0 for i in range(36)]
    observations += series("PROBE-CORON-01", "site-coron-irako", "coron-bay", coron, 0.9)

    # Komodo north drift site: strong variable drift.
    komodo = [1.5 + 0.35 * ((i * 11) % 7) / 6.0 for i in range(36)]
    observations += series("PROBE-KOM-01", "site-komodo-batu-bolong", "komodo-north", komodo, 0.92)

    # Lembeh macro strait: near-calm.
    lembeh = [0.35 + 0.05 * ((i * 2) % 3) for i in range(36)]
    observations += series("PROBE-LEMBEH-01", "site-lembeh-critter", "lembeh-strait", lembeh, 0.97)

    # Palau drop: moderate.
    palau = [1.35 + 0.1 * ((i * 4) % 5) / 4.0 for i in range(36)]
    observations += series("PROBE-PALAU-01", "site-palau-blue-corner", "palau-drop", palau, 0.93)

    # Chuuk lagoon: calm with slight variation (pattern must never be a long exact constant).
    chuuk = [0.6 + 0.05 * ((i * 5) % 4) / 3.0 for i in range(36)]
    observations += series("PROBE-CHUUK-01", "site-chuuk-fujikawa", "chuuk-lagoon", chuuk, 0.94)

    # Sipadan shelf drift: moderate-strong.
    sipadan = [1.4 + 0.18 * ((i * 5) % 6) / 5.0 for i in range(36)]
    observations += series("PROBE-SIP-01", "site-sipadan-barracuda", "sipadan-shelf", sipadan, 0.91)

    # Tubbataha atoll: mild (zone is seasonally closed at departure time in the baseline policy).
    tubbataha = [1.1 + 0.08 * ((i * 3) % 4) / 3.0 for i in range(36)]
    observations += series("PROBE-TUB-01", "site-tubbataha-sulu", "tubbataha-atoll", tubbataha, 0.95)

    # Anilao pass: calm (charter is sold out for the sample party anyway).
    anilao = [0.5 + 0.04 * ((i * 7) % 3) for i in range(36)]
    observations += series("PROBE-ANILAO-01", "site-anilao-nudibranch", "anilao-pass", anilao, 0.96)

    return {
        "bundle_name": "buoy_observations_weekend_20261120",
        "generated_at": "2026-11-20T05:50:00Z",
        "speed_unit": "knots",
        "observations": observations,
    }


def build_fault_bundle() -> dict:
    observations: list[dict] = []
    # Reef R-ISO with three sites; probe P-A is broken (fault markers + non-finite/stuck readings).
    for i in range(6):
        observations.append(
            {
                "observation_id": f"P-A-{i:03d}",
                "probe_id": "PROBE-ISO-A",
                "site_id": "site-iso-a",
                "reef_zone": "reef-iso",
                "timestamp": iso(i * 10),
                "current_speed_knots": None,
                "confidence": 0.0,
                "quality": "fault",
                "status": "fault",
            }
        )
    for j, bad in enumerate((float("nan"), "sensor_error", -999.0, None)):
        observations.append(
            {
                "observation_id": f"P-A-BAD-{j}",
                "probe_id": "PROBE-ISO-A",
                "site_id": "site-iso-a",
                "reef_zone": "reef-iso",
                "timestamp": iso((6 + j) * 10),
                "current_speed_knots": bad,
                "confidence": 0.0,
                "quality": "broken",
                "status": "broken",
            }
        )
    # Healthy sibling B: calm, slightly varying (no exact long run).
    observations += series(
        "PROBE-ISO-B", "site-iso-b", "reef-iso",
        [0.70 + 0.01 * (i % 3) for i in range(30)], 0.96, start_minute=0,
    )
    # Healthy sibling C: moderate oscillation.
    observations += series(
        "PROBE-ISO-C", "site-iso-c", "reef-iso",
        [1.10 + 0.08 * ((i * 7) % 5) / 4.0 for i in range(30)], 0.9, start_minute=0,
    )
    return {
        "bundle_name": "buoy_fault_isolation_reef_iso",
        "generated_at": "2026-11-20T06:00:00Z",
        "speed_unit": "knots",
        "observations": observations,
    }


def main() -> int:
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    healthy = build_healthy_bundle()
    fault = build_fault_bundle()
    (SAMPLE_DIR / "buoy_observations.json").write_text(
        json.dumps(healthy, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (SAMPLE_DIR / "buoy_fault_scenario.json").write_text(
        json.dumps(fault, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"Wrote {SAMPLE_DIR / 'buoy_observations.json'} "
        f"({len(healthy['observations'])} observations) and "
        f"{SAMPLE_DIR / 'buoy_fault_scenario.json'} ({len(fault['observations'])} observations)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
