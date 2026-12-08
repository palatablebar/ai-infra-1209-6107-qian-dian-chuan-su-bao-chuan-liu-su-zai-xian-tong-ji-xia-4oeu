"""Public contracts for temperature-calibrated fine charter scoring and OOD filtering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from diving_charter_rank.charter_feature_norm.contracts import NormalizedCharterVector
from diving_charter_rank.diver_pref_parser.contracts import DiverPrefProfile


@dataclass(frozen=True)
class ScoredCharterCandidate:
    """Fine-ranked charter candidate with calibrated probability and OOD energy diagnostics."""

    charter_id: str
    vessel_name: str
    operator_id: str
    zone_id: str
    reef_style: str
    min_cert_level: str
    max_depth_m: float
    price_per_dive_cny: float
    total_berths: int
    booked_berths: int
    min_berths_to_sail: int
    departure_iso: str
    tide_window_start_iso: str
    tide_window_end_iso: str
    current_knots: float
    raw_score: float
    calibrated_score: float
    softmax_prob: float
    free_energy: float
    ood_rejected: bool
    eligible: bool
    block_reason: str | None
    feature_vector: dict[str, float]
    policy_hash: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "charter_id": self.charter_id,
            "vessel_name": self.vessel_name,
            "operator_id": self.operator_id,
            "zone_id": self.zone_id,
            "reef_style": self.reef_style,
            "min_cert_level": self.min_cert_level,
            "max_depth_m": self.max_depth_m,
            "price_per_dive_cny": self.price_per_dive_cny,
            "raw_score": round(self.raw_score, 6),
            "calibrated_score": round(self.calibrated_score, 6),
            "softmax_prob": round(self.softmax_prob, 6),
            "free_energy": round(self.free_energy, 6),
            "ood_rejected": self.ood_rejected,
            "eligible": self.eligible,
            "block_reason": self.block_reason,
            "policy_hash": self.policy_hash,
        }


@dataclass(frozen=True)
class CalibrationSummary:
    """Expected Calibration Error (ECE) evaluation before and after temperature scaling."""

    temperature: float
    raw_ece: float
    calibrated_ece: float
    num_bins: int
    sample_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "temperature": round(self.temperature, 4),
            "raw_ece": round(self.raw_ece, 6),
            "calibrated_ece": round(self.calibrated_ece, 6),
            "num_bins": self.num_bins,
            "sample_count": self.sample_count,
        }


@dataclass(frozen=True)
class FineScoreBatchResult:
    """Output of fine ranking for a single diver request."""

    request_id: str
    policy_hash: str
    temperature: float
    ood_energy_threshold: float
    scored_candidates: tuple[ScoredCharterCandidate, ...]
    eligible_candidates: tuple[ScoredCharterCandidate, ...]
    rejected_candidates: tuple[ScoredCharterCandidate, ...]
    cache_hit: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "policy_hash": self.policy_hash,
            "temperature": self.temperature,
            "ood_energy_threshold": self.ood_energy_threshold,
            "eligible_count": len(self.eligible_candidates),
            "rejected_count": len(self.rejected_candidates),
            "cache_hit": self.cache_hit,
            "scored_candidates": [c.to_dict() for c in self.scored_candidates],
        }


@dataclass(frozen=True)
class BatchScoringItem:
    """One diver request paired with normalized candidate vectors for mixed-length batching."""

    profile: DiverPrefProfile
    vectors: tuple[NormalizedCharterVector, ...]
