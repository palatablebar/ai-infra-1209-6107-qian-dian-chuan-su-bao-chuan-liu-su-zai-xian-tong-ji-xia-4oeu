"""Policy-hash cached service facade for tide window weighting and seasonal closure guard."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Sequence

from diving_charter_rank.dive_fine_scorer.contracts import ScoredCharterCandidate
from diving_charter_rank.reef_diversity_mmr.contracts import DiversifiedCharterSlot
from diving_charter_rank.season_policy_store.contracts import SeasonPolicySnapshot
from diving_charter_rank.tide_urgency_guard.contracts import TideGuardResult
from diving_charter_rank.tide_urgency_guard.tide_window import (
    evaluate_diversified_slots,
    evaluate_tide_and_closures,
)


class TideUrgencyGuardService:
    """Stateful cache-aware tide and seasonal closure guard invalidated on policy_hash updates."""

    def __init__(self) -> None:
        self._cache: dict[tuple[str, str], TideGuardResult] = {}
        self._active_policy_hash: str | None = None
        self._invalidation_count = 0
        self._cache_hits = 0
        self._cache_misses = 0

    def _fingerprint(
        self,
        candidates: Sequence[ScoredCharterCandidate],
        now_iso: str,
        party_size: int,
    ) -> str:
        payload = {
            "now_iso": now_iso,
            "party_size": party_size,
            "items": [
                (
                    c.charter_id,
                    c.zone_id,
                    c.departure_iso,
                    c.booked_berths,
                    c.total_berths,
                    round(c.calibrated_score, 8),
                    c.eligible,
                )
                for c in candidates
            ],
        }
        encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()[:16]

    def invalidate_policy(self, snapshot: SeasonPolicySnapshot) -> int:
        """Broadcast callback evicting cached tide/closure evaluations on policy mutation."""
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

    def evaluate_candidates(
        self,
        candidates: Sequence[ScoredCharterCandidate],
        policy: SeasonPolicySnapshot,
        now_iso: str,
        party_size: int = 1,
        use_cache: bool = True,
    ) -> TideGuardResult:
        """Evaluate seasonal closures, berth confirmation, and slack tide boosts with caching."""
        self._sync_policy_hash(policy.policy_hash)
        fp = self._fingerprint(candidates, now_iso=now_iso, party_size=party_size)
        cache_key = (policy.policy_hash, fp)
        if use_cache and cache_key in self._cache:
            self._cache_hits += 1
            cached = self._cache[cache_key]
            return TideGuardResult(
                policy_hash=cached.policy_hash,
                now_iso=cached.now_iso,
                party_size=cached.party_size,
                approved_voyages=cached.approved_voyages,
                blocked_voyages=cached.blocked_voyages,
                cache_hit=True,
            )

        self._cache_misses += 1
        result = evaluate_tide_and_closures(
            candidates=candidates,
            policy=policy,
            now_iso=now_iso,
            party_size=party_size,
        )
        if use_cache:
            self._cache[cache_key] = result
        return result

    def evaluate_slots(
        self,
        slots: Sequence[DiversifiedCharterSlot],
        policy: SeasonPolicySnapshot,
        now_iso: str,
        party_size: int = 1,
    ) -> TideGuardResult:
        """Evaluate tide and closure rules directly on diversified MMR slots."""
        self._sync_policy_hash(policy.policy_hash)
        return evaluate_diversified_slots(
            slots=slots,
            policy=policy,
            now_iso=now_iso,
            party_size=party_size,
        )

    def cache_stats(self) -> dict[str, Any]:
        return {
            "active_policy_hash": self._active_policy_hash,
            "cache_size": len(self._cache),
            "cache_hits": self._cache_hits,
            "cache_misses": self._cache_misses,
            "invalidation_count": self._invalidation_count,
        }
