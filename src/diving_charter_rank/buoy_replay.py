"""Replay-oriented alias module for buoy observation logs.

Canonical implementation: :mod:`diving_charter_rank.buoy_current_guard`.
"""

from __future__ import annotations

from diving_charter_rank.buoy_current_guard import (
    BuoyCurrentConfig,
    BuoyReplayEngine,
    BuoyReplayResult,
    compare_batch_and_chunks,
    extract_observations,
    replay_chunked,
    replay_in_chunks,
    replay_observations,
)
from diving_charter_rank.buoy_current_guard.engine import replay_batches, replay_buoy_log, replay_buoy_observations

BuoyLogReplayer = BuoyReplayEngine
replay_buoy_log_file = replay_observations

__all__ = [
    "BuoyCurrentConfig",
    "BuoyReplayEngine",
    "BuoyLogReplayer",
    "BuoyReplayResult",
    "replay_observations",
    "replay_buoy_observations",
    "replay_buoy_log",
    "replay_in_chunks",
    "replay_chunked",
    "replay_batches",
    "compare_batch_and_chunks",
    "extract_observations",
]
