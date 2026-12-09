"""Policy-hash bound receipt caching and SQLite WAL ledger inspection service."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from diving_charter_rank.core.charter_wal_db import CharterWalDatabase, compute_digest
from diving_charter_rank.dive_fine_scorer.contracts import FineScoreBatchResult
from diving_charter_rank.diver_pref_parser.contracts import DiverPrefProfile
from diving_charter_rank.reef_diversity_mmr.contracts import DiversityRerankResult
from diving_charter_rank.season_policy_store.contracts import SeasonPolicySnapshot
from diving_charter_rank.tide_urgency_guard.contracts import TideGuardResult
from diving_charter_rank.voyage_rank_receipt.contracts import VoyageRankReceipt
from diving_charter_rank.voyage_rank_receipt.rank_receipt import assemble_voyage_receipt


class VoyageRankReceiptService:
    """Caches and persists final liveaboard ranking receipts keyed by policy_hash."""

    def __init__(self, db: CharterWalDatabase, receipt_dir: str | Path) -> None:
        self._db = db
        self._receipt_dir = Path(receipt_dir)
        self._cache: dict[tuple[str, str], VoyageRankReceipt] = {}
        self._active_policy_hash: str | None = None
        self._invalidation_count = 0
        self._cache_hits = 0
        self._cache_misses = 0

    def invalidate_policy(self, snapshot: SeasonPolicySnapshot) -> int:
        """Evict receipt cache entries bound to superseded policy hashes."""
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

    def issue_receipt(
        self,
        profile: DiverPrefProfile,
        policy: SeasonPolicySnapshot,
        fine_result: FineScoreBatchResult,
        tide_result: TideGuardResult,
        diversity_result: DiversityRerankResult,
        request_fingerprint: str | None = None,
        extra_fallback_notes: list[str] | None = None,
        use_cache: bool = True,
        buoy_report: dict[str, Any] | None = None,
        buoy_adjustments: dict[str, dict[str, Any]] | None = None,
        extra_fingerprint: Any = None,
    ) -> VoyageRankReceipt:
        """Issue or retrieve a policy-bound VoyageRankReceipt and persist it atomically."""
        self._sync_policy_hash(policy.policy_hash)
        req_key = request_fingerprint or compute_digest(
            {
                "request_id": profile.request_id,
                "diver_id": profile.diver_id,
                "now_iso": profile.now_iso,
                "top_k": diversity_result.top_k,
                "slots": [s.candidate.charter_id for s in diversity_result.slots],
                "blocked": [b.charter_id for b in tide_result.blocked_voyages],
                "buoy": extra_fingerprint,
            },
            length=16,
        )
        cache_key = (policy.policy_hash, req_key)
        if use_cache and cache_key in self._cache:
            self._cache_hits += 1
            cached = self._cache[cache_key]
            return VoyageRankReceipt(
                receipt_id=cached.receipt_id,
                request_id=cached.request_id,
                diver_id=cached.diver_id,
                cert_level=cached.cert_level,
                max_depth_m=cached.max_depth_m,
                policy_version=cached.policy_version,
                policy_hash=cached.policy_hash,
                top_k=cached.top_k,
                ranked_voyages=cached.ranked_voyages,
                blocked_items=cached.blocked_items,
                diversity_events=cached.diversity_events,
                quota_allocation=cached.quota_allocation,
                conflict_decisions=cached.conflict_decisions,
                degraded_mode=cached.degraded_mode,
                fallback_notes=cached.fallback_notes,
                receipt_path=cached.receipt_path,
                created_at=cached.created_at,
                cache_hit=True,
                buoy_current=cached.buoy_current,
            )

        self._cache_misses += 1
        receipt = assemble_voyage_receipt(
            profile=profile,
            policy=policy,
            fine_result=fine_result,
            tide_result=tide_result,
            diversity_result=diversity_result,
            receipt_dir=self._receipt_dir,
            db=self._db,
            extra_fallback_notes=extra_fallback_notes,
            buoy_report=buoy_report,
            buoy_adjustments=buoy_adjustments,
        )
        if use_cache:
            self._cache[cache_key] = receipt
        return receipt

    def list_recent_receipts(self, limit: int = 20) -> list[dict[str, Any]]:
        """Query recent persisted ranking receipts from SQLite WAL ledger."""
        return self._db.list_receipt_records(limit=limit)

    def cache_stats(self) -> dict[str, Any]:
        return {
            "active_policy_hash": self._active_policy_hash,
            "cache_size": len(self._cache),
            "cache_hits": self._cache_hits,
            "cache_misses": self._cache_misses,
            "invalidation_count": self._invalidation_count,
        }
