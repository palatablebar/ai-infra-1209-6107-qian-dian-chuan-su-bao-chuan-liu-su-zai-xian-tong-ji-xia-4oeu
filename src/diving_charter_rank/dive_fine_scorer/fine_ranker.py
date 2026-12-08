"""Numerically stable shifted LogSumExp/Softmax, temperature calibration, OOD & batch-invariant ranker."""

from __future__ import annotations

import math
from typing import Sequence

from diving_charter_rank.charter_feature_norm.contracts import (
    NUMERIC_FEATURE_FIELDS,
    NormalizedCharterVector,
)
from diving_charter_rank.dive_fine_scorer.contracts import (
    BatchScoringItem,
    CalibrationSummary,
    FineScoreBatchResult,
    ScoredCharterCandidate,
)
from diving_charter_rank.diver_pref_parser.contracts import (
    CERT_RANK_ORDER,
    DiverPrefProfile,
    normalize_cert_level,
)
from diving_charter_rank.season_policy_store.contracts import SeasonPolicySnapshot

# Fixed canonical weights ordered identically to NUMERIC_FEATURE_FIELDS for deterministic math.fsum
CANONICAL_FEATURE_WEIGHTS: dict[str, float] = {
    "vessel_age_years": -0.18,
    "nitrox_blend_pct": 0.14,
    "visibility_meters": 0.30,
    "price_per_dive_cny": -0.22,
    "guide_ratio": 0.20,
    "berth_occupancy_ratio": 0.12,
}


def shifted_logsumexp(logits: Sequence[float]) -> float:
    """Compute log(sum(exp(x_i))) via max-shift to prevent overflow/underflow on +/-500 logits."""
    if not logits:
        return float("-inf")
    max_val = max(logits)
    if not math.isfinite(max_val):
        return max_val
    shifted_sum = math.fsum(math.exp(x - max_val) for x in logits)
    return max_val + math.log(max(shifted_sum, 1e-300))


def stable_softmax(logits: Sequence[float], temperature: float = 1.0) -> tuple[float, ...]:
    """Compute max-shifted temperature-scaled softmax probabilities summing to 1.0."""
    if not logits:
        return ()
    temp = max(1e-6, float(temperature))
    scaled = [float(x) / temp for x in logits]
    max_val = max(scaled)
    exps = [math.exp(x - max_val) for x in scaled]
    denom = math.fsum(exps)
    if denom <= 0.0 or not math.isfinite(denom):
        uniform = 1.0 / len(logits)
        return tuple(uniform for _ in logits)
    return tuple(val / denom for val in exps)


def stable_sigmoid(logit: float, temperature: float = 1.0) -> float:
    """Numerically stable temperature-scaled sigmoid compatible with +/-500 logits."""
    scaled = float(logit) / max(1e-6, float(temperature))
    if scaled >= 0.0:
        exp_neg = math.exp(-scaled)
        return 1.0 / (1.0 + exp_neg)
    exp_pos = math.exp(scaled)
    return exp_pos / (1.0 + exp_pos)


def compute_ece(
    probabilities: Sequence[float],
    labels: Sequence[int],
    num_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error across equal-width probability bins."""
    n = min(len(probabilities), len(labels))
    if n == 0:
        return 0.0
    bins = max(1, int(num_bins))
    bucket_probs: list[list[float]] = [[] for _ in range(bins)]
    bucket_labels: list[list[int]] = [[] for _ in range(bins)]
    for prob, label in zip(probabilities[:n], labels[:n]):
        clipped = max(0.0, min(1.0, float(prob)))
        idx = min(bins - 1, int(clipped * bins))
        bucket_probs[idx].append(clipped)
        bucket_labels[idx].append(1 if int(label) > 0 else 0)

    ece_terms: list[float] = []
    for probs, labs in zip(bucket_probs, bucket_labels):
        if not probs:
            continue
        avg_conf = math.fsum(probs) / len(probs)
        avg_acc = math.fsum(labs) / len(labs)
        ece_terms.append((len(probs) / n) * abs(avg_acc - avg_conf))
    return math.fsum(ece_terms)


def fit_optimal_temperature(
    logits: Sequence[float],
    labels: Sequence[int],
    num_bins: int = 10,
) -> CalibrationSummary:
    """Grid-search positive temperature minimizing NLL and reporting raw vs calibrated ECE."""
    n = min(len(logits), len(labels))
    if n == 0:
        return CalibrationSummary(
            temperature=1.0, raw_ece=0.0, calibrated_ece=0.0, num_bins=num_bins, sample_count=0
        )

    raw_probs = [stable_sigmoid(x, 1.0) for x in logits[:n]]
    raw_ece = compute_ece(raw_probs, labels[:n], num_bins=num_bins)

    best_temp = 1.0
    best_nll = float("inf")
    # Coarse-to-fine deterministic log-spaced temperature grid
    candidates = [round(0.25 + 0.1 * step, 3) for step in range(0, 78)]
    for temp in candidates:
        nll_terms: list[float] = []
        for logit, label in zip(logits[:n], labels[:n]):
            p = max(1e-12, min(1.0 - 1e-12, stable_sigmoid(logit, temp)))
            y = 1 if int(label) > 0 else 0
            nll_terms.append(-(y * math.log(p) + (1 - y) * math.log(1.0 - p)))
        nll = math.fsum(nll_terms) / n
        if nll < best_nll:
            best_nll = nll
            best_temp = temp

    cal_probs = [stable_sigmoid(x, best_temp) for x in logits[:n]]
    cal_ece = compute_ece(cal_probs, labels[:n], num_bins=num_bins)
    return CalibrationSummary(
        temperature=best_temp,
        raw_ece=raw_ece,
        calibrated_ece=cal_ece,
        num_bins=num_bins,
        sample_count=n,
    )


def compute_free_energy(
    raw_logits: Sequence[float],
    z_features: dict[str, float],
    temperature: float,
) -> float:
    """Combine Helmholtz free energy over class logits with standardized feature anomaly energy."""
    temp = max(1e-6, float(temperature))
    scaled_logits = [float(x) / temp for x in raw_logits] if raw_logits else [0.0]
    logit_energy = -temp * shifted_logsumexp(scaled_logits)
    # Cap positive extreme logit energy contribution so high-confidence extreme logits stay in-distribution
    bounded_logit_energy = max(-8.0, min(20.0, logit_energy))
    feature_sq = math.fsum(
        z_features.get(field, 0.0) * z_features.get(field, 0.0)
        for field in NUMERIC_FEATURE_FIELDS
    )
    feature_energy = math.sqrt(feature_sq / len(NUMERIC_FEATURE_FIELDS))
    return bounded_logit_energy + 1.35 * feature_energy


def _score_single_vector_isolated(
    profile: DiverPrefProfile,
    vector: NormalizedCharterVector,
    policy: SeasonPolicySnapshot,
) -> ScoredCharterCandidate:
    """Strictly isolated per-candidate scoring kernel (zero cross-item or padding leakage)."""
    cand = vector.candidate
    temperature = policy.payload.temperature
    ood_threshold = policy.payload.ood_energy_threshold

    probs = stable_softmax(cand.raw_logits, temperature=temperature)
    primary_prob = probs[0] if probs else 0.5

    # Canonical sorted dot product over fixed feature fields using math.fsum
    feature_terms: list[float] = []
    for field in NUMERIC_FEATURE_FIELDS:
        weight = CANONICAL_FEATURE_WEIGHTS[field]
        if field == "nitrox_blend_pct" and profile.prefer_nitrox:
            weight *= 1.45
        feature_terms.append(weight * vector.z_features.get(field, 0.0))
    feature_score = math.fsum(feature_terms)

    # Budget fit and depth alignment terms
    price = vector.raw_filled.get("price_per_dive_cny", 850.0)
    budget_penalty = 0.0
    if price > profile.budget_cap_cny:
        over_ratio = min(2.0, (price - profile.budget_cap_cny) / max(100.0, profile.budget_cap_cny))
        budget_penalty = -0.55 * over_ratio

    depth_fit = 0.18 if cand.max_depth_m <= profile.max_depth_m else -0.45
    reef_bonus = 0.12 if cand.reef_style in profile.allowed_reef_styles else -0.30
    if cand.reef_style in profile.denied_reef_styles:
        reef_bonus = -0.60

    logit_margin = (cand.raw_logits[0] - cand.raw_logits[-1]) if len(cand.raw_logits) > 1 else cand.raw_logits[0]
    bounded_margin = max(-12.0, min(12.0, logit_margin))
    raw_score = math.fsum([0.45 * bounded_margin, feature_score, budget_penalty, depth_fit, reef_bonus])

    # Temperature-calibrated probability blending softmax preference and linear feature margin
    margin_prob = stable_sigmoid(raw_score, temperature=temperature)
    calibrated_score = math.fsum([0.55 * primary_prob, 0.45 * margin_prob])

    # Free-energy OOD check
    free_energy = compute_free_energy(cand.raw_logits, vector.z_features, temperature=temperature)
    # Additional domain sanity check for extreme out-of-distribution physical vessel specs
    age_val = vector.raw_filled.get("vessel_age_years", 5.0)
    vis_val = vector.raw_filled.get("visibility_meters", 20.0)
    if age_val > 50.0 or vis_val < 1.0:
        free_energy += 4.5

    block_reason: str | None = None
    ood_rejected = False
    req_cert_rank = CERT_RANK_ORDER[normalize_cert_level(cand.min_cert_level)]
    if profile.cert_rank < req_cert_rank:
        block_reason = "CERT_BELOW_MINIMUM"
    elif free_energy > ood_threshold:
        ood_rejected = True
        block_reason = "OOD_ENERGY_REJECTED"

    return ScoredCharterCandidate(
        charter_id=cand.charter_id,
        vessel_name=cand.vessel_name,
        operator_id=cand.operator_id,
        zone_id=cand.zone_id,
        reef_style=cand.reef_style,
        min_cert_level=normalize_cert_level(cand.min_cert_level),
        max_depth_m=cand.max_depth_m,
        price_per_dive_cny=price,
        total_berths=cand.total_berths,
        booked_berths=cand.booked_berths,
        min_berths_to_sail=cand.min_berths_to_sail,
        departure_iso=cand.departure_iso,
        tide_window_start_iso=cand.tide_window_start_iso,
        tide_window_end_iso=cand.tide_window_end_iso,
        current_knots=cand.current_knots,
        raw_score=raw_score,
        calibrated_score=calibrated_score,
        softmax_prob=primary_prob,
        free_energy=free_energy,
        ood_rejected=ood_rejected,
        eligible=(block_reason is None),
        block_reason=block_reason,
        feature_vector=dict(vector.z_features),
        policy_hash=policy.policy_hash,
    )


def score_request_candidates(
    profile: DiverPrefProfile,
    vectors: Sequence[NormalizedCharterVector],
    policy: SeasonPolicySnapshot,
) -> FineScoreBatchResult:
    """Score all real (non-padding) candidates for a single request with exact determinism."""
    scored: list[ScoredCharterCandidate] = []
    for vec in vectors:
        if vec.candidate.is_padding:
            continue
        scored.append(_score_single_vector_isolated(profile, vec, policy))

    scored.sort(key=lambda item: (-item.calibrated_score, item.charter_id))
    eligible = tuple(item for item in scored if item.eligible)
    rejected = tuple(item for item in scored if not item.eligible)
    return FineScoreBatchResult(
        request_id=profile.request_id,
        policy_hash=policy.policy_hash,
        temperature=policy.payload.temperature,
        ood_energy_threshold=policy.payload.ood_energy_threshold,
        scored_candidates=tuple(scored),
        eligible_candidates=eligible,
        rejected_candidates=rejected,
        cache_hit=False,
    )


def score_mixed_length_batch(
    batch_items: Sequence[BatchScoringItem],
    policy: SeasonPolicySnapshot,
) -> tuple[FineScoreBatchResult, ...]:
    """Batch-invariant scoring across mixed-length padded requests with zero cross-request leakage."""
    return tuple(
        score_request_candidates(item.profile, item.vectors, policy)
        for item in batch_items
    )
