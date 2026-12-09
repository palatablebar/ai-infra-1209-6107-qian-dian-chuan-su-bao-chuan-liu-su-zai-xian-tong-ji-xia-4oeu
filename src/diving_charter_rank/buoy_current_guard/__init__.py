"""Buoy-measured current correction, confidence-gated undercurrent warning, and deterministic replay.

Public facade for the eighth business sub-package.  Typical usage::

    from diving_charter_rank.buoy_current_guard import (
        BuoyCurrentGuardService,
        replay_observations,
        compare_batch_and_chunks,
    )

    report = replay_observations(buoy_readings)
    assert report.warning in (True, False)
    print(report.basis)
"""

from __future__ import annotations

from diving_charter_rank.buoy_current_guard.contracts import (
    CODE_CRITICAL,
    CODE_NONE,
    CODE_PROBE_FAULT,
    CODE_SURGE,
    LEVEL_CRITICAL,
    LEVEL_NONE,
    LEVEL_WARNING,
    LEVEL_WATCH,
    STATUS_NO_DATA,
    STATUS_OK,
    STATUS_PROBE_FAULT,
    BuoyCorrection,
    BuoyCurrentConfig,
    BuoyReplayResult,
    SiteCurrentAssessment,
    build_zone_rollup,
)
from diving_charter_rank.buoy_current_guard.corrector import (
    build_correction,
    candidate_site_hint,
    correct_scores_by_charter,
    correct_scored_candidates,
    replay_and_correct,
    resolve_assessment,
)
from diving_charter_rank.buoy_current_guard.engine import (
    BuoyReplayEngine,
    clamp,
    compare_batch_and_chunks,
    correct_score_value,
    correction_factor_for_speed,
    extract_observations,
    parse_speed_knots,
    replay_batches,
    replay_buoy_log,
    replay_buoy_observations,
    replay_chunked,
    replay_in_chunks,
    replay_observations,
)
from diving_charter_rank.buoy_current_guard.scenarios import (
    generate_buoy_dataset,
    run_benchmark,
    run_fault_replay,
    run_fuzz,
)
from diving_charter_rank.buoy_current_guard.service import BuoyCurrentGuardService

__all__ = [
    # contracts / vocabulary
    "BuoyCurrentConfig",
    "BuoyReplayResult",
    "SiteCurrentAssessment",
    "BuoyCorrection",
    "build_zone_rollup",
    "STATUS_OK",
    "STATUS_NO_DATA",
    "STATUS_PROBE_FAULT",
    "LEVEL_NONE",
    "LEVEL_WATCH",
    "LEVEL_WARNING",
    "LEVEL_CRITICAL",
    "CODE_NONE",
    "CODE_SURGE",
    "CODE_CRITICAL",
    "CODE_PROBE_FAULT",
    # engine / replay
    "BuoyReplayEngine",
    "replay_observations",
    "replay_buoy_observations",
    "replay_buoy_log",
    "replay_in_chunks",
    "replay_chunked",
    "replay_batches",
    "compare_batch_and_chunks",
    "extract_observations",
    "parse_speed_knots",
    "correction_factor_for_speed",
    "correct_score_value",
    "clamp",
    # correction
    "correct_scored_candidates",
    "correct_scores_by_charter",
    "replay_and_correct",
    "resolve_assessment",
    "candidate_site_hint",
    "build_correction",
    # service / scenarios
    "BuoyCurrentGuardService",
    "generate_buoy_dataset",
    "run_benchmark",
    "run_fault_replay",
    "run_fuzz",
]
