"""Policy-hash cached service facade for reef diversity MMR reranking."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping, Sequence

from diving_charter_rank.dive_fine_scorer.contracts import ScoredCharterCandidate
from diving_charter_rank.reef_diversity_mmr.contracts import (
    DiversityRerankResult,
    ReefQuotaAllocation,
)
from diving_charter_rank.reef_diversity_mmr.mmr_reranker import (
    allocate_hamilton_quotas,
    rerank_with_sliding_mmr,
)
from diving_charter_rank.season_policy_store.contracts import SeasonPolicySnapshot


class ReefDiversityMmrService:
    """Manages Hamilton slot quota conservation, MMR reranking, and policy-bound caching."""

    def __init__(self, window_size: int = 3) -> None:
        self._window_size = max(1, int(window_size))
        self._cache: dict[tuple[str, str], DiversityRerankResult] = {}
        self._active_policy_hash: str | None = None
        self._invalidation_count = 0
        self._cache_hits = 0
        self._cache_misses = 0

    def _fingerprint_pool(
        self, candidates: Sequence[ScoredCharterCandidate], top_k: int
    ) -> str:
        payload = {
            "top_k": top_k,
            "window": self._window_size,
            "items": [
                (
                    c.charter_id,
                    c.reef_style,
                    c.operator_id,
                    round(c.calibrated_score, 8),
                    c.eligible,
                )
                for c in candidates
            ],
        }
        encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()[:16]

    def invalidate_policy(self, snapshot: SeasonPolicySnapshot) -> int:
        """Broadcast callback clearing stale rerank cache entries when policy changes."""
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

    def compute_quotas(
        self, weights: Mapping[str, float], top_k: int
    ) -> ReefQuotaAllocation:
        """Compute exact largest-remainder slot allocation summing to top_k."""
        return allocate_hamilton_quotas(weights, top_k=top_k)

    def rerank(
        self,
        candidates: Sequence[ScoredCharterCandidate],
        policy: SeasonPolicySnapshot,
        top_k: int,
        use_cache: bool = True,
    ) -> DiversityRerankResult:
        """Run sliding-window MMR diversity reranking with policy-hash cache protection."""
        self._sync_policy_hash(policy.policy_hash)
        fingerprint = self._fingerprint_pool(candidates, top_k=top_k)
        cache_key = (policy.policy_hash, fingerprint)
        if use_cache and cache_key in self._cache:
            self._cache_hits += 1
            cached = self._cache[cache_key]
            return DiversityRerankResult(
                policy_hash=cached.policy_hash,
                top_k=cached.top_k,
                quota_allocation=cached.quota_allocation,
                slots=cached.slots,
                adjustments=cached.adjustments,
                cache_hit=True,
            )

        self._cache_misses += 1
        result = rerank_with_sliding_mmr(
            candidates=candidates,
            policy=policy,
            top_k=top_k,
            window_size=self._window_size,
        )
        if use_cache:
            self._cache[cache_key] = result
        return result

    def cache_stats(self) -> dict[str, Any]:
        return {
            "active_policy_hash": self._active_policy_hash,
            "cache_size": len(self._cache),
            "cache_hits": self._cache_hits,
            "cache_misses": self._cache_misses,
            "invalidation_count": self._invalidation_count,
        }
