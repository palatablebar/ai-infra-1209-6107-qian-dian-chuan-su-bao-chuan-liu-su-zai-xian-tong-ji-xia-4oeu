"""Apply buoy replay assessments to charter ranking scores.

The correction is a pure, per-charter function of the resolved site assessment.  It never
crosses site boundaries: a charter is joined to exactly one dive-site/probe assessment via an
explicit ``buoy_site_id``/``dive_site_id`` hint on the raw candidate, or via its ``zone_id``
(reef area) rollup.
"""

from __future__ import annotations

from dataclasses import replace
from collections.abc import Mapping, Sequence
from typing import Any

from diving_charter_rank.buoy_current_guard.contracts import (
    BuoyCorrection,
    BuoyCurrentConfig,
    BuoyReplayResult,
    SiteCurrentAssessment,
)
from diving_charter_rank.buoy_current_guard.engine import (
    correct_score_value,
    correction_factor_for_speed,
    extract_observations,
    replay_observations,
)
from diving_charter_rank.dive_fine_scorer.contracts import ScoredCharterCandidate

SITE_HINT_KEYS = ("buoy_site_id", "dive_site_id", "site_id", "spot_id", "buoy_probe_id", "probe_id")


def candidate_site_hint(raw_candidate: Mapping[str, Any] | None, scored: ScoredCharterCandidate | None = None) -> str | None:
    """Extract the explicit buoy/site join key from a raw candidate dict."""
    if isinstance(raw_candidate, Mapping):
        for key in SITE_HINT_KEYS:
            value = raw_candidate.get(key)
            if value is not None and str(value).strip():
                return str(value).strip()
    return None


def resolve_assessment(
    charter_id: str,
    raw_candidate: Mapping[str, Any] | None,
    scored: ScoredCharterCandidate,
    result: BuoyReplayResult,
) -> SiteCurrentAssessment | None:
    hint = candidate_site_hint(raw_candidate, scored)
    return result.assessment_for_key(hint, zone_id=scored.zone_id)


def build_correction(
    charter_id: str,
    base_score: float,
    assessment: SiteCurrentAssessment | None,
    config: BuoyCurrentConfig,
) -> BuoyCorrection:
    if assessment is None:
        return BuoyCorrection(
            charter_id=charter_id,
            site_id="",
            probe_id="",
            reef_zone="",
            measured_knots=None,
            confidence=0.0,
            factor=1.0,
            pre_score=base_score,
            corrected_score=correct_score_value(base_score, 1.0, config),
            warning=False,
            warning_code=None,
            status="no_buoy_data",
        )
    factor = assessment.correction_factor
    corrected = correct_score_value(base_score, factor, config)
    return BuoyCorrection(
        charter_id=charter_id,
        site_id=assessment.site_id,
        probe_id=assessment.probe_id,
        reef_zone=assessment.reef_zone,
        measured_knots=assessment.robust_speed_knots,
        confidence=assessment.confidence,
        factor=factor,
        pre_score=base_score,
        corrected_score=corrected,
        warning=assessment.warning,
        warning_code=assessment.warning_code,
        status=assessment.status,
    )


def correct_scored_candidates(
    candidates: Sequence[ScoredCharterCandidate],
    raw_candidates: Sequence[Mapping[str, Any]] | None,
    result: BuoyReplayResult,
    config: BuoyCurrentConfig | Mapping[str, Any] | None = None,
) -> tuple[list[ScoredCharterCandidate], dict[str, BuoyCorrection]]:
    """Return buoy-corrected candidates (new frozen instances) and per-charter correction audit."""
    cfg = BuoyCurrentConfig.coerce(config)
    raw_by_id: dict[str, Mapping[str, Any]] = {}
    for raw in raw_candidates or []:
        if isinstance(raw, Mapping) and raw.get("charter_id") is not None:
            raw_by_id[str(raw["charter_id"])] = raw

    corrected: list[ScoredCharterCandidate] = []
    corrections: dict[str, BuoyCorrection] = {}
    for cand in candidates:
        raw = raw_by_id.get(cand.charter_id)
        assessment = resolve_assessment(cand.charter_id, raw, cand, result)
        correction = build_correction(cand.charter_id, cand.calibrated_score, assessment, cfg)
        corrections[cand.charter_id] = correction
        new_score = correction.corrected_score
        if abs(new_score - cand.calibrated_score) > 1e-12:
            cand = replace(cand, calibrated_score=new_score)
        corrected.append(cand)
    return corrected, corrections


def correct_scores_by_charter(
    score_by_charter: Mapping[str, float],
    result: BuoyReplayResult,
    site_hint_by_charter: Mapping[str, str] | None = None,
    zone_by_charter: Mapping[str, str] | None = None,
    config: BuoyCurrentConfig | Mapping[str, Any] | None = None,
) -> dict[str, BuoyCorrection]:
    """Convenience functional API for callers that only hold a score mapping."""
    cfg = BuoyCurrentConfig.coerce(config)
    hints = site_hint_by_charter or {}
    zones = zone_by_charter or {}
    out: dict[str, BuoyCorrection] = {}
    for charter_id, base_score in score_by_charter.items():
        assessment = result.assessment_for_key(hints.get(charter_id), zone_id=zones.get(charter_id))
        out[charter_id] = build_correction(charter_id, float(base_score), assessment, cfg)
    return out


def replay_and_correct(
    observations: Any,
    candidates: Sequence[ScoredCharterCandidate],
    raw_candidates: Sequence[Mapping[str, Any]] | None = None,
    config: BuoyCurrentConfig | Mapping[str, Any] | None = None,
) -> tuple[BuoyReplayResult, list[ScoredCharterCandidate], dict[str, BuoyCorrection]]:
    """One-shot convenience: replay observations then correct the supplied scored candidates."""
    cfg = BuoyCurrentConfig.coerce(config)
    result = replay_observations(extract_observations(observations), cfg)
    corrected, corrections = correct_scored_candidates(candidates, raw_candidates, result, cfg)
    return result, corrected, corrections


__all__ = [
    "candidate_site_hint",
    "resolve_assessment",
    "build_correction",
    "correct_scored_candidates",
    "correct_scores_by_charter",
    "replay_and_correct",
    "correction_factor_for_speed",
]
