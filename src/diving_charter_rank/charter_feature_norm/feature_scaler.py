"""Welford single-pass running statistics and zero-variance safe feature scaler."""

from __future__ import annotations

import math
from typing import Iterable

from diving_charter_rank.charter_feature_norm.contracts import (
    NUMERIC_FEATURE_FIELDS,
    CharterCandidate,
    FeatureColumnStats,
    NormalizedCharterVector,
    NormalizedFeatureBatch,
)

VARIANCE_EPSILON = 1e-12
DEFAULT_IMPUTE_PRIORS: dict[str, float] = {
    "vessel_age_years": 5.0,
    "nitrox_blend_pct": 32.0,
    "visibility_meters": 22.0,
    "price_per_dive_cny": 850.0,
    "guide_ratio": 0.25,
    "berth_occupancy_ratio": 0.65,
}


class WelfordRunningAccumulator:
    """Numerically stable single-pass mean and variance accumulator (Welford's method)."""

    def __init__(self, field_name: str) -> None:
        self.field_name = field_name
        self.count = 0
        self.missing_count = 0
        self.mean = 0.0
        self.m2 = 0.0
        self.min_value = float("inf")
        self.max_value = float("-inf")

    def update(self, value: float | None) -> None:
        if value is None or not math.isfinite(value):
            self.missing_count += 1
            return
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        delta2 = value - self.mean
        self.m2 += delta * delta2
        if value < self.min_value:
            self.min_value = value
        if value > self.max_value:
            self.max_value = value

    def merge(self, other: WelfordRunningAccumulator) -> WelfordRunningAccumulator:
        """Parallel-safe Chan's merge of two Welford accumulators without cancellation."""
        merged = WelfordRunningAccumulator(self.field_name)
        merged.missing_count = self.missing_count + other.missing_count
        if self.count == 0:
            merged.count = other.count
            merged.mean = other.mean
            merged.m2 = other.m2
            merged.min_value = other.min_value
            merged.max_value = other.max_value
            return merged
        if other.count == 0:
            merged.count = self.count
            merged.mean = self.mean
            merged.m2 = self.m2
            merged.min_value = self.min_value
            merged.max_value = self.max_value
            return merged

        total = self.count + other.count
        delta = other.mean - self.mean
        merged.count = total
        merged.mean = self.mean + delta * (other.count / total)
        merged.m2 = self.m2 + other.m2 + (delta * delta) * (self.count * other.count / total)
        merged.min_value = min(self.min_value, other.min_value)
        merged.max_value = max(self.max_value, other.max_value)
        return merged

    def finalize(self, sample_ddof: int = 0) -> FeatureColumnStats:
        prior = DEFAULT_IMPUTE_PRIORS.get(self.field_name, 0.0)
        if self.count == 0:
            return FeatureColumnStats(
                field_name=self.field_name,
                count=0,
                mean=prior,
                variance=0.0,
                std=0.0,
                min_value=prior,
                max_value=prior,
                is_constant=True,
                missing_count=self.missing_count,
            )

        denom = max(1, self.count - sample_ddof) if self.count > sample_ddof else 1
        variance = max(0.0, self.m2 / denom)
        std = math.sqrt(variance)
        is_constant = variance <= VARIANCE_EPSILON or std <= math.sqrt(VARIANCE_EPSILON)
        return FeatureColumnStats(
            field_name=self.field_name,
            count=self.count,
            mean=self.mean,
            variance=0.0 if is_constant else variance,
            std=0.0 if is_constant else std,
            min_value=self.min_value,
            max_value=self.max_value,
            is_constant=is_constant,
            missing_count=self.missing_count,
        )


def compute_welford_column_stats(
    values: Iterable[float | None],
    field_name: str = "series",
    sample_ddof: int = 0,
) -> FeatureColumnStats:
    """Compute single-pass Welford statistics over an arbitrary numeric stream."""
    acc = WelfordRunningAccumulator(field_name)
    for val in values:
        acc.update(val)
    return acc.finalize(sample_ddof=sample_ddof)


def fit_charter_feature_stats(
    candidates: Iterable[CharterCandidate],
    sample_ddof: int = 0,
) -> dict[str, FeatureColumnStats]:
    """Fit Welford statistics for every numeric charter feature ignoring padding entries."""
    accumulators = {field: WelfordRunningAccumulator(field) for field in NUMERIC_FEATURE_FIELDS}
    for cand in candidates:
        if cand.is_padding:
            continue
        for field in NUMERIC_FEATURE_FIELDS:
            accumulators[field].update(cand.numeric_value(field))
    return {field: acc.finalize(sample_ddof=sample_ddof) for field, acc in accumulators.items()}


def transform_charter_candidate(
    candidate: CharterCandidate,
    column_stats: dict[str, FeatureColumnStats],
    clip_z: float = 8.0,
) -> NormalizedCharterVector:
    """Normalize a single candidate against pre-fitted Welford column stats."""
    z_features: dict[str, float] = {}
    raw_filled: dict[str, float] = {}
    imputed_fields: list[str] = []
    zero_var_fields: list[str] = []

    for field in NUMERIC_FEATURE_FIELDS:
        stats = column_stats[field]
        raw_val = candidate.numeric_value(field)
        if raw_val is None or not math.isfinite(raw_val):
            filled = stats.mean
            imputed_fields.append(field)
        else:
            filled = raw_val
        raw_filled[field] = filled

        if stats.is_constant or stats.std <= 0.0:
            z_val = 0.0
            zero_var_fields.append(field)
        else:
            z_raw = (filled - stats.mean) / stats.std
            z_val = max(-clip_z, min(clip_z, z_raw))
        z_features[field] = z_val

    return NormalizedCharterVector(
        candidate=candidate,
        z_features=z_features,
        raw_filled=raw_filled,
        imputed_fields=tuple(imputed_fields),
        zero_variance_fields=tuple(zero_var_fields),
    )


def normalize_charter_batch(
    candidates: list[CharterCandidate],
    fixed_stats: dict[str, FeatureColumnStats] | None = None,
    clip_z: float = 8.0,
) -> NormalizedFeatureBatch:
    """Fit (unless fixed_stats supplied) and normalize all candidates in one robust pass."""
    stats = fixed_stats if fixed_stats is not None else fit_charter_feature_stats(candidates)
    vectors = tuple(transform_charter_candidate(c, stats, clip_z=clip_z) for c in candidates)
    zero_var_cols = tuple(sorted(name for name, col in stats.items() if col.is_constant))
    total_imputed = sum(len(vec.imputed_fields) for vec in vectors)
    return NormalizedFeatureBatch(
        vectors=vectors,
        column_stats=stats,
        zero_variance_columns=zero_var_cols,
        total_imputed_values=total_imputed,
    )
