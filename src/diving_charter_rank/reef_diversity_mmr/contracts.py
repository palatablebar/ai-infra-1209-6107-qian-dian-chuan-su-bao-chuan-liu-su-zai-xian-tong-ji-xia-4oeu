"""Public contracts for Hamilton slot quota allocation and sliding-window MMR reranking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from diving_charter_rank.dive_fine_scorer.contracts import ScoredCharterCandidate


@dataclass(frozen=True)
class ReefQuotaAllocation:
    """Largest-remainder conserved top-K slot distribution across reef styles."""

    top_k: int
    quotas: dict[str, int]
    raw_shares: dict[str, float]
    remainders: dict[str, float]
    conserved_total: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "top_k": self.top_k,
            "quotas": dict(self.quotas),
            "raw_shares": {k: round(v, 6) for k, v in self.raw_shares.items()},
            "remainders": {k: round(v, 6) for k, v in self.remainders.items()},
            "conserved_total": self.conserved_total,
        }


@dataclass(frozen=True)
class DiversityAdjustmentEvent:
    """Audit event recording consecutive-streak deferral or quota spillover."""

    slot_index: int
    charter_id: str
    reason_code: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot_index": self.slot_index,
            "charter_id": self.charter_id,
            "reason_code": self.reason_code,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class DiversifiedCharterSlot:
    """One slot in the diversity-reranked liveaboard charter sequence."""

    slot_index: int
    candidate: ScoredCharterCandidate
    mmr_score: float
    max_window_similarity: float
    quota_bucket: str
    spillover_filled: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot_index": self.slot_index,
            "charter_id": self.candidate.charter_id,
            "vessel_name": self.candidate.vessel_name,
            "operator_id": self.candidate.operator_id,
            "zone_id": self.candidate.zone_id,
            "reef_style": self.candidate.reef_style,
            "calibrated_score": round(self.candidate.calibrated_score, 6),
            "mmr_score": round(self.mmr_score, 6),
            "max_window_similarity": round(self.max_window_similarity, 6),
            "quota_bucket": self.quota_bucket,
            "spillover_filled": self.spillover_filled,
        }


@dataclass(frozen=True)
class DiversityRerankResult:
    """Complete MMR reranked charter list with conserved quota and adjustment trace."""

    policy_hash: str
    top_k: int
    quota_allocation: ReefQuotaAllocation
    slots: tuple[DiversifiedCharterSlot, ...]
    adjustments: tuple[DiversityAdjustmentEvent, ...]
    cache_hit: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_hash": self.policy_hash,
            "top_k": self.top_k,
            "selected_count": len(self.slots),
            "cache_hit": self.cache_hit,
            "quota_allocation": self.quota_allocation.to_dict(),
            "slots": [s.to_dict() for s in self.slots],
            "adjustments": [a.to_dict() for a in self.adjustments],
        }
