"""Service facade for buoy current replay and charter score correction."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from diving_charter_rank.buoy_current_guard.contracts import (
    BuoyCorrection,
    BuoyCurrentConfig,
    BuoyReplayResult,
)
from diving_charter_rank.buoy_current_guard.corrector import correct_scored_candidates
from diving_charter_rank.buoy_current_guard.engine import (
    compare_batch_and_chunks,
    extract_observations,
    replay_in_chunks,
    replay_observations,
)
from diving_charter_rank.dive_fine_scorer.contracts import ScoredCharterCandidate


class BuoyCurrentGuardService:
    """Replay buoy observations per site and correct charter ranking scores with confidence.

    The service is stateless across requests apart from lightweight counters; each replay builds
    its own per-site incremental engine, which keeps concurrent requests and chunked replays
    isolated and makes batch/chunk equivalence a structural property.
    """

    def __init__(self, config: BuoyCurrentConfig | Mapping[str, Any] | None = None) -> None:
        self.default_config = BuoyCurrentConfig.coerce(config)
        self.replay_count = 0
        self.observation_count_total = 0
        self.correction_count = 0

    def _config(self, config: BuoyCurrentConfig | Mapping[str, Any] | None) -> BuoyCurrentConfig:
        return self.default_config if config is None else BuoyCurrentConfig.coerce(config)

    def replay(
        self,
        observations: Any,
        config: BuoyCurrentConfig | Mapping[str, Any] | None = None,
    ) -> BuoyReplayResult:
        """Run the single-pass whole-batch replay."""
        cfg = self._config(config)
        records = extract_observations(observations)
        result = replay_observations(records, cfg)
        self.replay_count += 1
        self.observation_count_total += result.observation_count
        return result

    def replay_chunks(
        self,
        observations: Any,
        chunk_size: int = 64,
        config: BuoyCurrentConfig | Mapping[str, Any] | None = None,
    ) -> BuoyReplayResult:
        """Run the chunked replay through one shared engine."""
        cfg = self._config(config)
        records = extract_observations(observations)
        result = replay_in_chunks(records, chunk_size=chunk_size, config=cfg)
        self.replay_count += 1
        self.observation_count_total += result.observation_count
        return result

    def verify_chunk_equivalence(
        self,
        observations: Any,
        chunk_size: int = 64,
        config: BuoyCurrentConfig | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Compare whole-batch and chunked replay payloads."""
        cfg = self._config(config)
        records = extract_observations(observations)
        return compare_batch_and_chunks(records, chunk_size=chunk_size, config=cfg)

    def correct_candidates(
        self,
        candidates: Sequence[ScoredCharterCandidate],
        raw_candidates: Sequence[Mapping[str, Any]] | None,
        result: BuoyReplayResult,
        config: BuoyCurrentConfig | Mapping[str, Any] | None = None,
    ) -> tuple[list[ScoredCharterCandidate], dict[str, BuoyCorrection]]:
        """Apply the replay correction to tide-weighted scored candidates."""
        cfg = self._config(config)
        corrected, corrections = correct_scored_candidates(candidates, raw_candidates, result, cfg)
        self.correction_count += len(corrections)
        return corrected, corrections

    def report_dict(self, result: BuoyReplayResult) -> dict[str, Any]:
        return result.to_dict()

    def stats(self) -> dict[str, Any]:
        return {
            "replay_count": self.replay_count,
            "observation_count_total": self.observation_count_total,
            "correction_count": self.correction_count,
            "default_config": self.default_config.to_dict(),
        }
