"""Public contracts for final liveaboard charter ranking receipts and audit ledgers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class FinalRankedVoyage:
    """One ranked liveaboard charter entry in the final customer-facing receipt."""

    rank: int
    charter_id: str
    vessel_name: str
    operator_id: str
    zone_id: str
    reef_style: str
    min_cert_level: str
    max_depth_m: float
    price_per_dive_cny: float
    departure_iso: str
    remaining_berths: int
    confirmed_to_sail: bool
    in_slack_tide_window: bool
    calibrated_score: float
    tide_weighted_score: float
    mmr_score: float
    spillover_filled: bool
    buoy_site_id: str | None = None
    buoy_probe_id: str | None = None
    buoy_measured_knots: float | None = None
    buoy_confidence: float | None = None
    buoy_factor: float | None = None
    buoy_corrected_score: float | None = None
    buoy_warning: bool = False
    buoy_warning_code: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "charter_id": self.charter_id,
            "vessel_name": self.vessel_name,
            "operator_id": self.operator_id,
            "zone_id": self.zone_id,
            "reef_style": self.reef_style,
            "min_cert_level": self.min_cert_level,
            "max_depth_m": self.max_depth_m,
            "price_per_dive_cny": self.price_per_dive_cny,
            "departure_iso": self.departure_iso,
            "remaining_berths": self.remaining_berths,
            "confirmed_to_sail": self.confirmed_to_sail,
            "in_slack_tide_window": self.in_slack_tide_window,
            "calibrated_score": round(self.calibrated_score, 6),
            "tide_weighted_score": round(self.tide_weighted_score, 6),
            "mmr_score": round(self.mmr_score, 6),
            "spillover_filled": self.spillover_filled,
            "buoy_site_id": self.buoy_site_id,
            "buoy_probe_id": self.buoy_probe_id,
            "buoy_measured_knots": (
                None if self.buoy_measured_knots is None else round(self.buoy_measured_knots, 6)
            ),
            "buoy_confidence": (
                None if self.buoy_confidence is None else round(self.buoy_confidence, 6)
            ),
            "buoy_factor": None if self.buoy_factor is None else round(self.buoy_factor, 6),
            "buoy_corrected_score": (
                None if self.buoy_corrected_score is None else round(self.buoy_corrected_score, 6)
            ),
            "buoy_warning": self.buoy_warning,
            "buoy_warning_code": self.buoy_warning_code,
        }


@dataclass(frozen=True)
class BlockedReasonSummary:
    """Unified audit entry for any blocked or deferred charter across the pipeline."""

    charter_id: str
    stage: str
    reason_code: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "charter_id": self.charter_id,
            "stage": self.stage,
            "reason_code": self.reason_code,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class VoyageRankReceipt:
    """Complete immutable ranking receipt bound to policy_hash and persisted atomically."""

    receipt_id: str
    request_id: str
    diver_id: str
    cert_level: str
    max_depth_m: float
    policy_version: int
    policy_hash: str
    top_k: int
    ranked_voyages: tuple[FinalRankedVoyage, ...]
    blocked_items: tuple[BlockedReasonSummary, ...]
    diversity_events: tuple[dict[str, Any], ...]
    quota_allocation: dict[str, Any]
    conflict_decisions: tuple[dict[str, Any], ...]
    degraded_mode: bool
    fallback_notes: tuple[str, ...]
    receipt_path: str
    created_at: str
    cache_hit: bool = False
    buoy_current: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "receipt_id": self.receipt_id,
            "request_id": self.request_id,
            "diver_id": self.diver_id,
            "cert_level": self.cert_level,
            "max_depth_m": self.max_depth_m,
            "policy_version": self.policy_version,
            "policy_hash": self.policy_hash,
            "top_k": self.top_k,
            "selected_count": len(self.ranked_voyages),
            "blocked_count": len(self.blocked_items),
            "ranked_voyages": [v.to_dict() for v in self.ranked_voyages],
            "blocked_items": [b.to_dict() for b in self.blocked_items],
            "diversity_events": list(self.diversity_events),
            "quota_allocation": dict(self.quota_allocation),
            "conflict_decisions": list(self.conflict_decisions),
            "degraded_mode": self.degraded_mode,
            "fallback_notes": list(self.fallback_notes),
            "receipt_path": self.receipt_path,
            "created_at": self.created_at,
            "cache_hit": self.cache_hit,
            "buoy_current": self.buoy_current,
        }
