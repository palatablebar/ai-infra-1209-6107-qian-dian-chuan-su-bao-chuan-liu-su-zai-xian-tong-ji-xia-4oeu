"""Reef-style Hamilton quota conservation and sliding-window MMR diversity reranking."""

from diving_charter_rank.reef_diversity_mmr.contracts import (
    DiversityAdjustmentEvent,
    DiversityRerankResult,
    DiversifiedCharterSlot,
    ReefQuotaAllocation,
)
from diving_charter_rank.reef_diversity_mmr.service import ReefDiversityMmrService

__all__ = [
    "ReefQuotaAllocation",
    "DiversityAdjustmentEvent",
    "DiversifiedCharterSlot",
    "DiversityRerankResult",
    "ReefDiversityMmrService",
]
