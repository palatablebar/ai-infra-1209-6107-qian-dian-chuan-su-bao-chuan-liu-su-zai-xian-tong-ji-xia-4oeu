"""Receipt assembly, streak integrity verification, and atomic JSON persistence."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from diving_charter_rank.core.charter_wal_db import (
    CharterWalDatabase,
    atomic_write_json,
    compute_digest,
    utc_now_iso,
)
from diving_charter_rank.dive_fine_scorer.contracts import FineScoreBatchResult
from diving_charter_rank.diver_pref_parser.contracts import DiverPrefProfile
from diving_charter_rank.reef_diversity_mmr.contracts import DiversityRerankResult
from diving_charter_rank.season_policy_store.contracts import SeasonPolicySnapshot
from diving_charter_rank.tide_urgency_guard.contracts import TideGuardResult
from diving_charter_rank.voyage_rank_receipt.contracts import (
    BlockedReasonSummary,
    FinalRankedVoyage,
    VoyageRankReceipt,
)


def detect_consecutive_streak_violations(
    voyages: list[FinalRankedVoyage],
    max_consecutive_reef: int,
    max_consecutive_operator: int,
) -> list[dict[str, Any]]:
    """Inspect final ordered voyages for any unavoidable reef or operator streak breaches."""
    findings: list[dict[str, Any]] = []
    if len(voyages) <= 1:
        return findings

    reef_run = 1
    op_run = 1
    for idx in range(1, len(voyages)):
        prev = voyages[idx - 1]
        cur = voyages[idx]
        if cur.reef_style == prev.reef_style:
            reef_run += 1
            if reef_run > max_consecutive_reef:
                findings.append(
                    {
                        "slot_index": cur.rank,
                        "charter_id": cur.charter_id,
                        "reason_code": "UNAVOIDABLE_REEF_STREAK",
                        "detail": f"Pool homogeneity forced reef '{cur.reef_style}' streak length {reef_run}",
                    }
                )
        else:
            reef_run = 1

        if cur.operator_id == prev.operator_id:
            op_run += 1
            if op_run > max_consecutive_operator:
                findings.append(
                    {
                        "slot_index": cur.rank,
                        "charter_id": cur.charter_id,
                        "reason_code": "UNAVOIDABLE_OPERATOR_STREAK",
                        "detail": f"Pool homogeneity forced operator '{cur.operator_id}' streak length {op_run}",
                    }
                )
        else:
            op_run = 1
    return findings


def assemble_voyage_receipt(
    profile: DiverPrefProfile,
    policy: SeasonPolicySnapshot,
    fine_result: FineScoreBatchResult,
    tide_result: TideGuardResult,
    diversity_result: DiversityRerankResult,
    receipt_dir: str | Path,
    db: CharterWalDatabase,
    extra_fallback_notes: list[str] | None = None,
    buoy_report: dict[str, Any] | None = None,
    buoy_adjustments: dict[str, dict[str, Any]] | None = None,
) -> VoyageRankReceipt:
    """Assemble final ranking receipt, write atomic JSON, and persist summary into SQLite WAL."""
    tide_by_id = {v.candidate.charter_id: v for v in tide_result.approved_voyages}
    fine_by_id = {c.charter_id: c for c in fine_result.scored_candidates}
    buoy_by_id = buoy_adjustments or {}

    ranked: list[FinalRankedVoyage] = []
    for slot in diversity_result.slots:
        cid = slot.candidate.charter_id
        tide_info = tide_by_id.get(cid)
        fine_info = fine_by_id.get(cid)
        base_cal = fine_info.calibrated_score if fine_info is not None else slot.candidate.calibrated_score
        buoy_info = buoy_by_id.get(cid) or {}
        ranked.append(
            FinalRankedVoyage(
                rank=slot.slot_index,
                charter_id=cid,
                vessel_name=slot.candidate.vessel_name,
                operator_id=slot.candidate.operator_id,
                zone_id=slot.candidate.zone_id,
                reef_style=slot.candidate.reef_style,
                min_cert_level=slot.candidate.min_cert_level,
                max_depth_m=slot.candidate.max_depth_m,
                price_per_dive_cny=slot.candidate.price_per_dive_cny,
                departure_iso=slot.candidate.departure_iso,
                remaining_berths=tide_info.remaining_berths if tide_info else max(0, slot.candidate.total_berths - slot.candidate.booked_berths),
                confirmed_to_sail=tide_info.confirmed_to_sail if tide_info else False,
                in_slack_tide_window=tide_info.in_slack_tide_window if tide_info else False,
                calibrated_score=base_cal,
                tide_weighted_score=tide_info.final_tide_score if tide_info else slot.candidate.calibrated_score,
                mmr_score=slot.mmr_score,
                spillover_filled=slot.spillover_filled,
                buoy_site_id=buoy_info.get("site_id") or None,
                buoy_probe_id=buoy_info.get("probe_id") or None,
                buoy_measured_knots=buoy_info.get("measured_knots"),
                buoy_confidence=buoy_info.get("confidence"),
                buoy_factor=buoy_info.get("factor"),
                buoy_corrected_score=buoy_info.get("buoy_corrected_score")
                if buoy_info.get("buoy_corrected_score") is not None
                else buoy_info.get("corrected_score"),
                buoy_warning=bool(buoy_info.get("warning", False)),
                buoy_warning_code=buoy_info.get("warning_code"),
            )
        )

    blocked: list[BlockedReasonSummary] = []
    seen_blocked: set[tuple[str, str]] = set()
    for rej in fine_result.rejected_candidates:
        code = rej.block_reason or "FINE_SCORE_REJECTED"
        key = (rej.charter_id, code)
        if key not in seen_blocked:
            seen_blocked.add(key)
            blocked.append(
                BlockedReasonSummary(
                    charter_id=rej.charter_id,
                    stage="dive_fine_scorer",
                    reason_code=code,
                    detail=f"free_energy={rej.free_energy:.3f}, cert_required={rej.min_cert_level}",
                )
            )
    for blk in tide_result.blocked_voyages:
        key = (blk.charter_id, blk.reason_code)
        if key not in seen_blocked:
            seen_blocked.add(key)
            blocked.append(
                BlockedReasonSummary(
                    charter_id=blk.charter_id,
                    stage="tide_urgency_guard",
                    reason_code=blk.reason_code,
                    detail=blk.detail,
                )
            )

    diversity_events = [ev.to_dict() for ev in diversity_result.adjustments]
    streak_notes = detect_consecutive_streak_violations(
        ranked,
        max_consecutive_reef=policy.payload.max_consecutive_reef,
        max_consecutive_operator=policy.payload.max_consecutive_operator,
    )
    diversity_events.extend(streak_notes)

    created_at = utc_now_iso()
    receipt_digest = compute_digest(
        {
            "request_id": profile.request_id,
            "policy_hash": policy.policy_hash,
            "ranked_ids": [v.charter_id for v in ranked],
            "blocked_ids": [(b.charter_id, b.reason_code) for b in blocked],
        },
        length=12,
    )
    receipt_id = f"rcpt-{policy.version_id}-{receipt_digest}"
    target_file = Path(receipt_dir) / f"{receipt_id}.json"

    fallback_notes = list(extra_fallback_notes or [])
    if db.degraded_mode and db.fallback_reason:
        fallback_notes.append(db.fallback_reason)

    draft_payload = {
        "receipt_id": receipt_id,
        "request_id": profile.request_id,
        "diver_id": profile.diver_id,
        "cert_level": profile.cert_level,
        "max_depth_m": profile.max_depth_m,
        "policy_version": policy.version_id,
        "policy_hash": policy.policy_hash,
        "top_k": diversity_result.top_k,
        "ranked_voyages": [v.to_dict() for v in ranked],
        "blocked_items": [b.to_dict() for b in blocked],
        "diversity_events": diversity_events,
        "quota_allocation": diversity_result.quota_allocation.to_dict(),
        "conflict_decisions": [c.to_dict() for c in profile.conflicts],
        "created_at": created_at,
        "buoy_current": buoy_report,
    }
    written_path, write_degraded, write_reason = atomic_write_json(target_file, draft_payload)
    if write_degraded and write_reason:
        fallback_notes.append(write_reason)

    degraded = bool(db.degraded_mode or write_degraded or profile.safety_clamped)
    receipt = VoyageRankReceipt(
        receipt_id=receipt_id,
        request_id=profile.request_id,
        diver_id=profile.diver_id,
        cert_level=profile.cert_level,
        max_depth_m=profile.max_depth_m,
        policy_version=policy.version_id,
        policy_hash=policy.policy_hash,
        top_k=diversity_result.top_k,
        ranked_voyages=tuple(ranked),
        blocked_items=tuple(blocked),
        diversity_events=tuple(diversity_events),
        quota_allocation=diversity_result.quota_allocation.to_dict(),
        conflict_decisions=tuple(c.to_dict() for c in profile.conflicts),
        degraded_mode=degraded,
        fallback_notes=tuple(fallback_notes),
        receipt_path=str(written_path),
        created_at=created_at,
        cache_hit=False,
        buoy_current=buoy_report,
    )

    db.save_receipt_record(
        {
            "receipt_id": receipt.receipt_id,
            "request_id": receipt.request_id,
            "diver_id": receipt.diver_id,
            "policy_version": receipt.policy_version,
            "policy_hash": receipt.policy_hash,
            "top_k": receipt.top_k,
            "selected_count": len(receipt.ranked_voyages),
            "blocked_count": len(receipt.blocked_items),
            "degraded_mode": receipt.degraded_mode,
            "receipt_path": receipt.receipt_path,
            "payload": receipt.to_dict(),
            "created_at": receipt.created_at,
        }
    )
    return receipt
