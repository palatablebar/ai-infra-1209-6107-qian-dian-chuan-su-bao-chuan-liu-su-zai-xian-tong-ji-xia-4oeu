"""Convenience alias module for the buoy current correction capability.

The canonical implementation lives in :mod:`diving_charter_rank.buoy_current_guard`; this
module re-exports its public surface so callers can import the feature under the shorter
``diving_charter_rank.buoy_current`` name.
"""

from __future__ import annotations

from diving_charter_rank.buoy_current_guard import (
    BuoyCorrection,
    BuoyCurrentConfig,
    BuoyCurrentGuardService,
    BuoyReplayEngine,
    BuoyReplayResult,
    SiteCurrentAssessment,
    compare_batch_and_chunks,
    correct_scores_by_charter,
    correct_scored_candidates,
    generate_buoy_dataset,
    replay_in_chunks,
    replay_observations,
    run_benchmark,
    run_fault_replay,
    run_fuzz,
)

# Domain-oriented aliases.
BuoyCurrentCorrectionService = BuoyCurrentGuardService
BuoyCurrentReplayEngine = BuoyReplayEngine
BuoyReplayer = BuoyReplayEngine
replay_buoy_current = replay_observations
correct_buoy_scores = correct_scores_by_charter

__all__ = [
    "BuoyCorrection",
    "BuoyCurrentConfig",
    "BuoyCurrentGuardService",
    "BuoyCurrentCorrectionService",
    "BuoyReplayEngine",
    "BuoyCurrentReplayEngine",
    "BuoyReplayer",
    "BuoyReplayResult",
    "SiteCurrentAssessment",
    "replay_observations",
    "replay_buoy_current",
    "replay_in_chunks",
    "compare_batch_and_chunks",
    "correct_scored_candidates",
    "correct_scores_by_charter",
    "correct_buoy_scores",
    "generate_buoy_dataset",
    "run_benchmark",
    "run_fault_replay",
    "run_fuzz",
]
