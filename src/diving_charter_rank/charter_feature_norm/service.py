"""Service facade for Welford robust charter feature normalization."""

from __future__ import annotations

from typing import Any, Iterable

from diving_charter_rank.charter_feature_norm.contracts import (
    NUMERIC_FEATURE_FIELDS,
    CharterCandidate,
    FeatureColumnStats,
    NormalizedCharterVector,
    NormalizedFeatureBatch,
)
from diving_charter_rank.charter_feature_norm.feature_scaler import (
    compute_welford_column_stats,
    fit_charter_feature_stats,
    normalize_charter_batch,
    transform_charter_candidate,
)


class CharterFeatureNormService:
    """Manages Welford feature scaling and fixed baseline reference statistics."""

    def __init__(self, clip_z: float = 8.0) -> None:
        self._clip_z = clip_z
        self._reference_stats: dict[str, FeatureColumnStats] | None = None
        self._batches_processed = 0
        self._vectors_normalized = 0

    @property
    def reference_stats(self) -> dict[str, FeatureColumnStats] | None:
        return dict(self._reference_stats) if self._reference_stats is not None else None

    def coerce_candidates(
        self, raw_candidates: Iterable[CharterCandidate | dict[str, Any]]
    ) -> list[CharterCandidate]:
        return [
            item if isinstance(item, CharterCandidate) else CharterCandidate.from_dict(item)
            for item in raw_candidates
        ]

    def fit_reference(
        self, raw_candidates: Iterable[CharterCandidate | dict[str, Any]]
    ) -> dict[str, FeatureColumnStats]:
        """Fit persistent reference Welford stats for batch-invariant scoring."""
        candidates = self.coerce_candidates(raw_candidates)
        self._reference_stats = fit_charter_feature_stats(candidates)
        return dict(self._reference_stats)

    def normalize_candidates(
        self,
        raw_candidates: Iterable[CharterCandidate | dict[str, Any]],
        use_reference: bool = False,
    ) -> NormalizedFeatureBatch:
        """Normalize a candidate list with Welford stats (batch-fitted or reference-locked)."""
        candidates = self.coerce_candidates(raw_candidates)
        stats_override = self._reference_stats if (use_reference and self._reference_stats) else None
        batch = normalize_charter_batch(candidates, fixed_stats=stats_override, clip_z=self._clip_z)
        self._batches_processed += 1
        self._vectors_normalized += len(batch.vectors)
        return batch

    def normalize_single(
        self,
        raw_candidate: CharterCandidate | dict[str, Any],
        column_stats: dict[str, FeatureColumnStats] | None = None,
    ) -> NormalizedCharterVector:
        """Normalize a single candidate against explicit or stored reference stats."""
        cand = (
            raw_candidate
            if isinstance(raw_candidate, CharterCandidate)
            else CharterCandidate.from_dict(raw_candidate)
        )
        stats = column_stats or self._reference_stats
        if stats is None:
            stats = fit_charter_feature_stats([cand])
        self._vectors_normalized += 1
        return transform_charter_candidate(cand, stats, clip_z=self._clip_z)

    def summarize_series(self, values: Iterable[float | None], field_name: str = "series") -> FeatureColumnStats:
        """Expose direct Welford single-pass statistics for diagnostics and telemetry."""
        return compute_welford_column_stats(values, field_name=field_name)

    def metrics(self) -> dict[str, Any]:
        return {
            "tracked_fields": list(NUMERIC_FEATURE_FIELDS),
            "batches_processed": self._batches_processed,
            "vectors_normalized": self._vectors_normalized,
            "has_reference_stats": self._reference_stats is not None,
        }
