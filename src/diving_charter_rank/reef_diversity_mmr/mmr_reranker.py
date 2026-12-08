"""Largest-remainder slot quota conservation and sliding-window MMR charter reranker."""

from __future__ import annotations

import math
from typing import Mapping, Sequence

from diving_charter_rank.dive_fine_scorer.contracts import ScoredCharterCandidate
from diving_charter_rank.reef_diversity_mmr.contracts import (
    DiversityAdjustmentEvent,
    DiversityRerankResult,
    DiversifiedCharterSlot,
    ReefQuotaAllocation,
)
from diving_charter_rank.season_policy_store.contracts import SeasonPolicySnapshot


def allocate_hamilton_quotas(
    weights: Mapping[str, float],
    top_k: int,
) -> ReefQuotaAllocation:
    """Allocate integer display slots using Largest Remainder (Hamilton) conserving exact top_k."""
    k = max(0, int(top_k))
    positive = {
        str(style).strip().lower(): float(val)
        for style, val in weights.items()
        if float(val) > 0.0
    }
    if not positive:
        positive = {"coral_wall": 0.25, "drift": 0.25, "macro": 0.25, "wreck": 0.25}

    total_weight = math.fsum(positive.values())
    if k == 0 or total_weight <= 0.0:
        zeros = {style: 0 for style in sorted(positive)}
        return ReefQuotaAllocation(
            top_k=k,
            quotas=zeros,
            raw_shares={style: 0.0 for style in sorted(positive)},
            remainders={style: 0.0 for style in sorted(positive)},
            conserved_total=0,
        )

    raw_shares: dict[str, float] = {}
    floors: dict[str, int] = {}
    remainders: dict[str, float] = {}
    for style in sorted(positive):
        exact = (positive[style] / total_weight) * k
        raw_shares[style] = exact
        base = int(math.floor(exact))
        floors[style] = base
        remainders[style] = exact - base

    remaining = k - sum(floors.values())
    # Deterministic tie-breaking: highest remainder, then highest weight, then lexicographical style
    ranked_styles = sorted(
        positive.keys(),
        key=lambda s: (-round(remainders[s], 12), -positive[s], s),
    )
    quotas = dict(floors)
    for idx in range(remaining):
        quotas[ranked_styles[idx % len(ranked_styles)]] += 1

    ordered_quotas = {style: quotas[style] for style in sorted(quotas)}
    return ReefQuotaAllocation(
        top_k=k,
        quotas=ordered_quotas,
        raw_shares={style: raw_shares[style] for style in sorted(raw_shares)},
        remainders={style: remainders[style] for style in sorted(remainders)},
        conserved_total=sum(ordered_quotas.values()),
    )


def charter_pair_similarity(
    left: ScoredCharterCandidate,
    right: ScoredCharterCandidate,
) -> float:
    """Compute bounded [0, 1] similarity between two charter candidates across reef/operator/zone/specs."""
    reef_sim = 1.0 if left.reef_style == right.reef_style else 0.0
    operator_sim = 1.0 if left.operator_id == right.operator_id else 0.0
    zone_sim = 1.0 if left.zone_id == right.zone_id else 0.0
    depth_gap = abs(left.max_depth_m - right.max_depth_m) / 40.0
    price_gap = abs(left.price_per_dive_cny - right.price_per_dive_cny) / 800.0
    spec_sim = max(0.0, 1.0 - 0.5 * (min(1.0, depth_gap) + min(1.0, price_gap)))
    return min(1.0, 0.42 * reef_sim + 0.28 * operator_sim + 0.18 * zone_sim + 0.12 * spec_sim)


def _violates_consecutive_cap(
    selected: Sequence[DiversifiedCharterSlot],
    attr_name: str,
    candidate_value: str,
    max_consecutive: int,
) -> bool:
    cap = max(1, int(max_consecutive))
    if len(selected) < cap:
        return False
    tail = selected[-cap:]
    return all(getattr(slot.candidate, attr_name) == candidate_value for slot in tail)


def rerank_with_sliding_mmr(
    candidates: Sequence[ScoredCharterCandidate],
    policy: SeasonPolicySnapshot,
    top_k: int,
    window_size: int = 3,
) -> DiversityRerankResult:
    """Rerank eligible charters using Hamilton quota budgets and sliding-window MMR."""
    k = max(0, int(top_k))
    quota_alloc = allocate_hamilton_quotas(policy.payload.reef_quota_weights, top_k=k)
    remaining_quota = dict(quota_alloc.quotas)

    pool = [c for c in candidates if c.eligible]
    pool.sort(key=lambda item: (-item.calibrated_score, item.charter_id))

    selected: list[DiversifiedCharterSlot] = []
    adjustments: list[DiversityAdjustmentEvent] = []
    lam = policy.payload.mmr_lambda
    max_reef_streak = policy.payload.max_consecutive_reef
    max_op_streak = policy.payload.max_consecutive_operator
    win = max(1, int(window_size))

    target_count = min(k, len(pool))
    for slot_idx in range(1, target_count + 1):
        recent_window = selected[-win:]
        # Phase preference: (1) strict streak + within reef quota, (2) strict streak + spillover,
        # (3) relaxed operator streak + within quota, (4) full fallback avoiding starvation.
        chosen: ScoredCharterCandidate | None = None
        chosen_mmr = 0.0
        chosen_sim = 0.0
        chosen_spillover = False
        deferred_logged: set[tuple[str, str]] = set()

        def _evaluate_candidate(cand: ScoredCharterCandidate) -> tuple[float, float]:
            if not recent_window:
                return cand.calibrated_score, 0.0
            max_sim = max(
                charter_pair_similarity(cand, prev.candidate)
                for prev in recent_window
            )
            mmr_val = lam * cand.calibrated_score - (1.0 - lam) * max_sim
            return mmr_val, max_sim

        # Log deferral reasons for top-ranked candidate if blocked by streak constraints
        if pool:
            top_cand = pool[0]
            if _violates_consecutive_cap(selected, "reef_style", top_cand.reef_style, max_reef_streak):
                key = (top_cand.charter_id, "REEF_STREAK_DEFERRED")
                if key not in deferred_logged:
                    deferred_logged.add(key)
                    adjustments.append(
                        DiversityAdjustmentEvent(
                            slot_index=slot_idx,
                            charter_id=top_cand.charter_id,
                            reason_code="REEF_STREAK_DEFERRED",
                            detail=f"Reef style '{top_cand.reef_style}' hit max consecutive streak {max_reef_streak}",
                        )
                    )
            if _violates_consecutive_cap(selected, "operator_id", top_cand.operator_id, max_op_streak):
                key = (top_cand.charter_id, "OPERATOR_STREAK_DEFERRED")
                if key not in deferred_logged:
                    deferred_logged.add(key)
                    adjustments.append(
                        DiversityAdjustmentEvent(
                            slot_index=slot_idx,
                            charter_id=top_cand.charter_id,
                            reason_code="OPERATOR_STREAK_DEFERRED",
                            detail=f"Operator '{top_cand.operator_id}' hit max consecutive streak {max_op_streak}",
                        )
                    )

        tiers = (
            (True, True, True),    # respect reef streak, operator streak, and remaining quota
            (True, True, False),   # respect both streaks, allow quota spillover
            (True, False, False),  # respect reef streak only
            (False, False, False), # graceful fallback when pool is homogeneous
        )
        for enforce_reef, enforce_op, enforce_quota in tiers:
            best_tuple: tuple[float, float, str] | None = None
            best_cand: ScoredCharterCandidate | None = None
            best_sim = 0.0
            for cand in pool:
                if enforce_reef and _violates_consecutive_cap(
                    selected, "reef_style", cand.reef_style, max_reef_streak
                ):
                    continue
                if enforce_op and _violates_consecutive_cap(
                    selected, "operator_id", cand.operator_id, max_op_streak
                ):
                    continue
                if enforce_quota and remaining_quota.get(cand.reef_style, 0) <= 0:
                    continue
                mmr_val, max_sim = _evaluate_candidate(cand)
                rank_key = (mmr_val, cand.calibrated_score, cand.charter_id)
                if best_tuple is None or (
                    rank_key[0] > best_tuple[0]
                    or (rank_key[0] == best_tuple[0] and rank_key[1] > best_tuple[1])
                    or (
                        rank_key[0] == best_tuple[0]
                        and rank_key[1] == best_tuple[1]
                        and rank_key[2] < best_tuple[2]
                    )
                ):
                    best_tuple = rank_key
                    best_cand = cand
                    best_sim = max_sim
            if best_cand is not None and best_tuple is not None:
                chosen = best_cand
                chosen_mmr = best_tuple[0]
                chosen_sim = best_sim
                chosen_spillover = not enforce_quota and remaining_quota.get(best_cand.reef_style, 0) <= 0
                break

        if chosen is None:
            break

        pool.remove(chosen)
        if remaining_quota.get(chosen.reef_style, 0) > 0:
            remaining_quota[chosen.reef_style] -= 1
        elif chosen_spillover:
            adjustments.append(
                DiversityAdjustmentEvent(
                    slot_index=slot_idx,
                    charter_id=chosen.charter_id,
                    reason_code="QUOTA_SPILLOVER_FILLED",
                    detail=f"Filled slot {slot_idx} with '{chosen.reef_style}' after quota exhaustion in other styles",
                )
            )

        selected.append(
            DiversifiedCharterSlot(
                slot_index=slot_idx,
                candidate=chosen,
                mmr_score=chosen_mmr,
                max_window_similarity=chosen_sim,
                quota_bucket=chosen.reef_style,
                spillover_filled=chosen_spillover,
            )
        )

    return DiversityRerankResult(
        policy_hash=policy.policy_hash,
        top_k=k,
        quota_allocation=quota_alloc,
        slots=tuple(selected),
        adjustments=tuple(adjustments),
        cache_hit=False,
    )
