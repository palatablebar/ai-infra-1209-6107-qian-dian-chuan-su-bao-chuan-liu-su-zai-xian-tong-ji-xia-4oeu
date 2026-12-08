"""Policy-hash cached service facade for calibrated fine scoring and OOD filtering."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Sequence

from diving_charter_rank.charter_feature_norm.contracts import NormalizedCharterVector
from diving_charter_rank.dive_fine_scorer.contracts import (
    BatchScoringItem,
    CalibrationSummary,
    FineScoreBatchResult,
)
from diving_charter_rank.dive_fine_scorer.fine_ranker import (
    compute_ece,
    fit_optimal_temperature,
    score_mixed_length_batch,
    score_request_candidates,
    shifted_logsumexp,
    stable_softmax,
)
from diving_charter_rank.diver_pref_parser.contracts import DiverPrefProfile
from diving_charter_rank.season_policy_store.contracts import SeasonPolicySnapshot


class DiveFineScorerService:
    """Stateful cache-aware fine scorer invalidated by policy_hash changes."""

    def __init__(self) -> None:
        self._cache: dict[tuple[str, str], FineScoreBatchResult] = {}
        self._active_policy_hash: str | None = None
        self._invalidation_count = 0
        self._cache_hits = 0
        self._cache_misses = 0

    def _fingerprint_request(
        self,
        profile: DiverPrefProfile,
        vectors: Sequence[NormalizedCharterVector],
    ) -> str:
        payload = {
            "request_id": profile.request_id,
            "cert_rank": profile.cert_rank,
            "max_depth_m": profile.max_depth_m,
            "budget_cap_cny": profile.budget_cap_cny,
            "prefer_nitrox": profile.prefer_nitrox,
            "allowed_reef_styles": list(profile.allowed_reef_styles),
            "denied_reef_styles": list(profile.denied_reef_styles),
            "items": [
                {
                    "id": v.candidate.charter_id,
                    "logits": list(v.candidate.raw_logits),
                    "z": sorted((k, round(val, 8)) for k, val in v.z_features.items()),
                }
                for v in vectors
                if not v.candidate.is_padding
            ],
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()[:16]

    def invalidate_policy(self, snapshot: SeasonPolicySnapshot) -> int:
        """Broadcast callback clearing stale scoring cache entries on policy update."""
        evicted = len(self._cache)
        self._cache.clear()
        self._active_policy_hash = snapshot.policy_hash
        self._invalidation_count += 1
        return evicted

    def _sync_policy_hash(self, policy_hash: str) -> None:
        if self._active_policy_hash is not None and self._active_policy_hash != policy_hash:
            self._cache.clear()
            self._invalidation_count += 1
        self._active_policy_hash = policy_hash

    def score_candidates(
        self,
        profile: DiverPrefProfile,
        vectors: Sequence[NormalizedCharterVector],
        policy: SeasonPolicySnapshot,
        use_cache: bool = True,
    ) -> FineScoreBatchResult:
        """Score candidates for one request, serving from policy-bound cache when valid."""
        self._sync_policy_hash(policy.policy_hash)
        fingerprint = self._fingerprint_request(profile, vectors)
        cache_key = (policy.policy_hash, fingerprint)
        if use_cache and cache_key in self._cache:
            self._cache_hits += 1
            cached = self._cache[cache_key]
            return FineScoreBatchResult(
                request_id=cached.request_id,
                policy_hash=cached.policy_hash,
                temperature=cached.temperature,
                ood_energy_threshold=cached.ood_energy_threshold,
                scored_candidates=cached.scored_candidates,
                eligible_candidates=cached.eligible_candidates,
                rejected_candidates=cached.rejected_candidates,
                cache_hit=True,
            )

        self._cache_misses += 1
        result = score_request_candidates(profile, vectors, policy)
        if use_cache:
            self._cache[cache_key] = result
        return result

    def score_batch(
        self,
        batch_items: Sequence[BatchScoringItem],
        policy: SeasonPolicySnapshot,
    ) -> tuple[FineScoreBatchResult, ...]:
        """Batch-invariant scoring interface for mixed-length padded request batches."""
        self._sync_policy_hash(policy.policy_hash)
        return score_mixed_length_batch(batch_items, policy)

    def calibrate_temperature(
        self, logits: Sequence[float], labels: Sequence[int], num_bins: int = 10
    ) -> CalibrationSummary:
        return fit_optimal_temperature(logits, labels, num_bins=num_bins)

    def evaluate_ece(
        self, probabilities: Sequence[float], labels: Sequence[int], num_bins: int = 10
    ) -> float:
        return compute_ece(probabilities, labels, num_bins=num_bins)

    def compute_stable_softmax(
        self, logits: Sequence[float], temperature: float = 1.0
    ) -> tuple[float, ...]:
        return stable_softmax(logits, temperature=temperature)

    def compute_logsumexp(self, logits: Sequence[float]) -> float:
        return shifted_logsumexp(logits)

    def cache_stats(self) -> dict[str, Any]:
        return {
            "active_policy_hash": self._active_policy_hash,
            "cache_size": len(self._cache),
            "cache_hits": self._cache_hits,
            "cache_misses": self._cache_misses,
            "invalidation_count": self._invalidation_count,
        }
