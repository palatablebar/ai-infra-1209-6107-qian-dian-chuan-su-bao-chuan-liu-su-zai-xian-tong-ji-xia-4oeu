"""Public contracts for tide window weighting, closure blocking, and berth departure urgency."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from diving_charter_rank.dive_fine_scorer.contracts import ScoredCharterCandidate


@dataclass(frozen=True)
class BlockedVoyageRecord:
    """Audit record for a charter blocked by closure, sold-out capacity, or expired departure."""

    charter_id: str
    vessel_name: str
    zone_id: str
    reef_style: str
    reason_code: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "charter_id": self.charter_id,
            "vessel_name": self.vessel_name,
            "zone_id": self.zone_id,
            "reef_style": self.reef_style,
            "reason_code": self.reason_code,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class TideWeightedVoyage:
    """Surviving charter candidate annotated with tide alignment and berth urgency multipliers."""

    candidate: ScoredCharterCandidate
    remaining_berths: int
    confirmed_to_sail: bool
    hours_to_departure: float
    in_slack_tide_window: bool
    tide_window_factor: float
    urgency_boost: float
    sail_confirmation_boost: float
    final_tide_score: float

    def as_updated_candidate(self) -> ScoredCharterCandidate:
        """Return a ScoredCharterCandidate whose calibrated_score reflects tide and urgency weighting."""
        c = self.candidate
        return ScoredCharterCandidate(
            charter_id=c.charter_id,
            vessel_name=c.vessel_name,
            operator_id=c.operator_id,
            zone_id=c.zone_id,
            reef_style=c.reef_style,
            min_cert_level=c.min_cert_level,
            max_depth_m=c.max_depth_m,
            price_per_dive_cny=c.price_per_dive_cny,
            total_berths=c.total_berths,
            booked_berths=c.booked_berths,
            min_berths_to_sail=c.min_berths_to_sail,
            departure_iso=c.departure_iso,
            tide_window_start_iso=c.tide_window_start_iso,
            tide_window_end_iso=c.tide_window_end_iso,
            current_knots=c.current_knots,
            raw_score=c.raw_score,
            calibrated_score=self.final_tide_score,
            softmax_prob=c.softmax_prob,
            free_energy=c.free_energy,
            ood_rejected=c.ood_rejected,
            eligible=c.eligible,
            block_reason=c.block_reason,
            feature_vector=dict(c.feature_vector),
            policy_hash=c.policy_hash,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "charter_id": self.candidate.charter_id,
            "vessel_name": self.candidate.vessel_name,
            "zone_id": self.candidate.zone_id,
            "reef_style": self.candidate.reef_style,
            "remaining_berths": self.remaining_berths,
            "confirmed_to_sail": self.confirmed_to_sail,
            "hours_to_departure": round(self.hours_to_departure, 2),
            "in_slack_tide_window": self.in_slack_tide_window,
            "tide_window_factor": round(self.tide_window_factor, 6),
            "urgency_boost": round(self.urgency_boost, 6),
            "sail_confirmation_boost": round(self.sail_confirmation_boost, 6),
            "final_tide_score": round(self.final_tide_score, 6),
        }


@dataclass(frozen=True)
class TideGuardResult:
    """Result of evaluating tide windows, seasonal closures, and berth departure urgency."""

    policy_hash: str
    now_iso: str
    party_size: int
    approved_voyages: tuple[TideWeightedVoyage, ...]
    blocked_voyages: tuple[BlockedVoyageRecord, ...]
    cache_hit: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_hash": self.policy_hash,
            "now_iso": self.now_iso,
            "party_size": self.party_size,
            "approved_count": len(self.approved_voyages),
            "blocked_count": len(self.blocked_voyages),
            "cache_hit": self.cache_hit,
            "approved_voyages": [v.to_dict() for v in self.approved_voyages],
            "blocked_voyages": [b.to_dict() for b in self.blocked_voyages],
        }
