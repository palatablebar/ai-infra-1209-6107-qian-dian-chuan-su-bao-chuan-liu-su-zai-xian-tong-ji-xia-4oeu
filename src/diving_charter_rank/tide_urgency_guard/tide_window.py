"""Half-open seasonal closure gate, slack-tide scoring, and berth countdown urgency logic."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Sequence

from diving_charter_rank.dive_fine_scorer.contracts import ScoredCharterCandidate
from diving_charter_rank.reef_diversity_mmr.contracts import DiversifiedCharterSlot
from diving_charter_rank.season_policy_store.contracts import (
    ClosedZoneWindow,
    SeasonPolicySnapshot,
)
from diving_charter_rank.tide_urgency_guard.contracts import (
    BlockedVoyageRecord,
    TideGuardResult,
    TideWeightedVoyage,
)


def parse_utc_timestamp(iso_text: str) -> datetime:
    """Parse ISO-8601 timestamp string into timezone-aware UTC datetime."""
    cleaned = iso_text.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def is_in_half_open_window(target: datetime, start: datetime, end: datetime) -> bool:
    """Return True iff target falls inside half-open interval [start, end)."""
    return start <= target < end


def find_active_closure(
    zone_id: str,
    departure_dt: datetime,
    closed_zones: Sequence[ClosedZoneWindow],
) -> ClosedZoneWindow | None:
    """Check whether zone_id is closed at departure_dt under half-open [start, end) intervals."""
    norm_zone = zone_id.strip().lower()
    for window in closed_zones:
        if window.zone_id.strip().lower() != norm_zone:
            continue
        try:
            start_dt = parse_utc_timestamp(window.start_iso)
            end_dt = parse_utc_timestamp(window.end_iso)
        except ValueError:
            continue
        if is_in_half_open_window(departure_dt, start_dt, end_dt):
            return window
    return None


def compute_tide_window_factor(
    departure_dt: datetime,
    tide_start_iso: str,
    tide_end_iso: str,
    current_knots: float,
    slack_tide_bonus: float,
) -> tuple[bool, float]:
    """Compute slack-tide alignment flag and bounded tide quality multiplier."""
    try:
        win_start = parse_utc_timestamp(tide_start_iso)
        win_end = parse_utc_timestamp(tide_end_iso)
    except ValueError:
        return False, 1.0

    in_window = is_in_half_open_window(departure_dt, win_start, win_end)
    if in_window:
        # Mild current penalty inside slack window when current exceeds 2.0 knots
        current_drag = max(0.0, (current_knots - 2.0) * 0.04)
        factor = 1.0 + max(0.0, slack_tide_bonus - current_drag)
        return True, factor

    # Smooth exponential decay outside slack window based on nearest boundary distance
    if departure_dt < win_start:
        gap_hours = (win_start - departure_dt).total_seconds() / 3600.0
    else:
        gap_hours = (departure_dt - win_end).total_seconds() / 3600.0
    decay = math.exp(-gap_hours / 12.0)
    factor = 0.88 + 0.12 * decay
    return False, factor


def compute_berth_urgency(
    hours_to_departure: float,
    remaining_berths: int,
    total_berths: int,
    booked_berths: int,
    min_berths_to_sail: int,
    party_size: int,
    urgency_horizon_hours: float,
    urgency_max_boost: float,
    confirmed_sail_boost: float,
) -> tuple[bool, float, float]:
    """Compute sail confirmation flag, confirmation lift, and scarcity-weighted countdown boost."""
    confirmed = (booked_berths + party_size) >= min_berths_to_sail
    sail_boost = confirmed_sail_boost if confirmed else -0.05

    if hours_to_departure >= urgency_horizon_hours:
        return confirmed, sail_boost, 0.0

    time_pressure = max(0.0, min(1.0, 1.0 - (hours_to_departure / max(1.0, urgency_horizon_hours))))
    scarcity = max(0.0, min(1.0, 1.0 - (remaining_berths / max(1.0, float(total_berths)))))
    urgency_boost = urgency_max_boost * (0.6 * time_pressure + 0.4 * scarcity)
    if not confirmed:
        urgency_boost *= 0.45
    return confirmed, sail_boost, urgency_boost


def evaluate_tide_and_closures(
    candidates: Sequence[ScoredCharterCandidate],
    policy: SeasonPolicySnapshot,
    now_iso: str,
    party_size: int = 1,
) -> TideGuardResult:
    """Apply seasonal closure hard blocks, berth availability checks, and tide/urgency boosts."""
    now_dt = parse_utc_timestamp(now_iso)
    party = max(1, int(party_size))
    approved: list[TideWeightedVoyage] = []
    blocked: list[BlockedVoyageRecord] = []

    for cand in candidates:
        if not cand.eligible:
            blocked.append(
                BlockedVoyageRecord(
                    charter_id=cand.charter_id,
                    vessel_name=cand.vessel_name,
                    zone_id=cand.zone_id,
                    reef_style=cand.reef_style,
                    reason_code=cand.block_reason or "INELIGIBLE_CANDIDATE",
                    detail="Rejected upstream during fine scoring",
                )
            )
            continue

        try:
            dep_dt = parse_utc_timestamp(cand.departure_iso)
        except ValueError:
            blocked.append(
                BlockedVoyageRecord(
                    charter_id=cand.charter_id,
                    vessel_name=cand.vessel_name,
                    zone_id=cand.zone_id,
                    reef_style=cand.reef_style,
                    reason_code="INVALID_DEPARTURE_TIME",
                    detail=f"Malformed departure timestamp '{cand.departure_iso}'",
                )
            )
            continue

        hours_left = (dep_dt - now_dt).total_seconds() / 3600.0
        if hours_left <= 0.0:
            blocked.append(
                BlockedVoyageRecord(
                    charter_id=cand.charter_id,
                    vessel_name=cand.vessel_name,
                    zone_id=cand.zone_id,
                    reef_style=cand.reef_style,
                    reason_code="DEPARTURE_EXPIRED",
                    detail=f"Departure '{cand.departure_iso}' is earlier than evaluation time '{now_iso}'",
                )
            )
            continue

        closure = find_active_closure(cand.zone_id, dep_dt, policy.payload.closed_zones)
        if closure is not None:
            blocked.append(
                BlockedVoyageRecord(
                    charter_id=cand.charter_id,
                    vessel_name=cand.vessel_name,
                    zone_id=cand.zone_id,
                    reef_style=cand.reef_style,
                    reason_code="SEASON_CLOSURE_BLOCKED",
                    detail=(
                        f"Zone '{cand.zone_id}' closed in [{closure.start_iso}, {closure.end_iso}): "
                        f"{closure.reason}"
                    ),
                )
            )
            continue

        remaining = cand.total_berths - cand.booked_berths
        if remaining < party:
            blocked.append(
                BlockedVoyageRecord(
                    charter_id=cand.charter_id,
                    vessel_name=cand.vessel_name,
                    zone_id=cand.zone_id,
                    reef_style=cand.reef_style,
                    reason_code="SOLD_OUT_BLOCKED",
                    detail=f"Only {max(0, remaining)} berths left; party requires {party}",
                )
            )
            continue

        in_slack, tide_factor = compute_tide_window_factor(
            departure_dt=dep_dt,
            tide_start_iso=cand.tide_window_start_iso,
            tide_end_iso=cand.tide_window_end_iso,
            current_knots=cand.current_knots,
            slack_tide_bonus=policy.payload.slack_tide_bonus,
        )
        confirmed, sail_boost, urgency_boost = compute_berth_urgency(
            hours_to_departure=hours_left,
            remaining_berths=remaining,
            total_berths=cand.total_berths,
            booked_berths=cand.booked_berths,
            min_berths_to_sail=cand.min_berths_to_sail,
            party_size=party,
            urgency_horizon_hours=policy.payload.urgency_horizon_hours,
            urgency_max_boost=policy.payload.urgency_max_boost,
            confirmed_sail_boost=policy.payload.confirmed_sail_boost,
        )

        weighted_score = max(
            0.0,
            min(1.5, cand.calibrated_score * tide_factor + sail_boost + urgency_boost),
        )
        approved.append(
            TideWeightedVoyage(
                candidate=cand,
                remaining_berths=remaining,
                confirmed_to_sail=confirmed,
                hours_to_departure=hours_left,
                in_slack_tide_window=in_slack,
                tide_window_factor=tide_factor,
                urgency_boost=urgency_boost,
                sail_confirmation_boost=sail_boost,
                final_tide_score=weighted_score,
            )
        )

    approved.sort(key=lambda item: (-item.final_tide_score, item.candidate.charter_id))
    return TideGuardResult(
        policy_hash=policy.policy_hash,
        now_iso=now_iso,
        party_size=party,
        approved_voyages=tuple(approved),
        blocked_voyages=tuple(blocked),
        cache_hit=False,
    )


def evaluate_diversified_slots(
    slots: Sequence[DiversifiedCharterSlot],
    policy: SeasonPolicySnapshot,
    now_iso: str,
    party_size: int = 1,
) -> TideGuardResult:
    """Convenience adapter applying tide & closure evaluation to MMR-diversified slots."""
    return evaluate_tide_and_closures(
        candidates=[slot.candidate for slot in slots],
        policy=policy,
        now_iso=now_iso,
        party_size=party_size,
    )
