"""Public contracts for buoy-measured current replay, confidence-gated warnings, and score correction.

The module is the eighth business sub-package of the charter ranking pipeline.  Buoy/probe
observations are replayed per dive-site (one probe per site is the supported topology); every
site keeps its own incremental state so that a single broken probe can never mutate the
assessment (and therefore the corrected score) of another site in the same reef area.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from collections.abc import Mapping, Sequence
from typing import Any

# Warning / status vocabulary.  Stable string codes are part of the receipt contract.
STATUS_OK = "ok"
STATUS_NO_DATA = "no_data"
STATUS_PROBE_FAULT = "probe_fault"

LEVEL_NONE = "none"
LEVEL_WATCH = "watch"
LEVEL_WARNING = "warning"
LEVEL_CRITICAL = "critical"

CODE_NONE = "NONE"
CODE_SURGE = "CURRENT_SURGE_WARNING"
CODE_CRITICAL = "CURRENT_CRITICAL_WARNING"
CODE_PROBE_FAULT = "PROBE_FAULT"
CODE_NO_DATA = "BUOY_NO_DATA"

KNOTS_PER_MPS = 1.9438444924406048


@dataclass(frozen=True, slots=True)
class BuoyCurrentConfig:
    """Tunable thresholds for the confidence-weighted surge detector and score correction.

    All speed thresholds are expressed in knots after per-record unit normalisation.  Every
    divisor has an explicit floor so constant or near-zero reading streams can never produce
    ``inf``/``nan`` or unbounded scores.
    """

    speed_unit: str = "knots"
    knots_per_mps: float = KNOTS_PER_MPS

    # --- score correction shape (bounded multiplicative factor around 1.0) ---
    comfortable_speed_knots: float = 1.0
    penalty_full_speed_knots: float = 2.6
    max_score_penalty: float = 0.18
    calm_bonus_max: float = 0.03
    correction_floor: float = 0.80
    correction_ceiling: float = 1.06
    score_floor: float = 0.0
    score_ceiling: float = 1.5

    # --- confidence-gated sequential warning ---
    watch_evidence_threshold: float = 0.30
    warn_evidence_threshold: float = 0.60
    evidence_gain_rate: float = 1.0
    evidence_decay: float = 0.12
    anomaly_deadband: float = 0.15
    min_confident_confirmations: float = 1.0
    min_warning_samples: int = 2
    critical_speed_knots: float = 2.8
    critical_min_confidence: float = 0.60
    surge_delta_knots: float = 0.70
    noise_floor_knots: float = 0.12
    ewma_fast_alpha: float = 0.40
    ewma_slow_alpha: float = 0.06
    mad_scale: float = 1.4826

    # --- probe fault isolation ---
    fault_invalid_streak: int = 4
    stuck_min_readings: int = 24
    stuck_variance_epsilon: float = 1e-9
    stuck_confidence_factor: float = 0.10

    # --- audit output bounds (keeps receipts / reports O(sites + ring)) ---
    max_evidence_items: int = 12
    max_basis_items: int = 10

    @classmethod
    def coerce(cls, config: "BuoyCurrentConfig | Mapping[str, Any] | None") -> "BuoyCurrentConfig":
        """Build a config from a dataclass or a loose JSON-friendly mapping, ignoring unknown keys."""
        if config is None:
            return cls()
        if isinstance(config, BuoyCurrentConfig):
            return config
        if isinstance(config, Mapping):
            known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
            kwargs: dict[str, Any] = {}
            for key, value in config.items():
                if key in known and value is not None:
                    kwargs[key] = value
            return cls(**kwargs)
        raise TypeError(f"Unsupported buoy config type: {type(config)!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "speed_unit": self.speed_unit,
            "comfortable_speed_knots": self.comfortable_speed_knots,
            "penalty_full_speed_knots": self.penalty_full_speed_knots,
            "max_score_penalty": self.max_score_penalty,
            "calm_bonus_max": self.calm_bonus_max,
            "correction_floor": self.correction_floor,
            "correction_ceiling": self.correction_ceiling,
            "watch_evidence_threshold": self.watch_evidence_threshold,
            "warn_evidence_threshold": self.warn_evidence_threshold,
            "evidence_gain_rate": self.evidence_gain_rate,
            "evidence_decay": self.evidence_decay,
            "min_confident_confirmations": self.min_confident_confirmations,
            "min_warning_samples": self.min_warning_samples,
            "critical_speed_knots": self.critical_speed_knots,
            "critical_min_confidence": self.critical_min_confidence,
            "surge_delta_knots": self.surge_delta_knots,
            "noise_floor_knots": self.noise_floor_knots,
            "fault_invalid_streak": self.fault_invalid_streak,
            "stuck_min_readings": self.stuck_min_readings,
            "max_evidence_items": self.max_evidence_items,
        }


@dataclass(frozen=True)
class BuoyCorrection:
    """Correction applied to one charter's pre-buoy ranking score."""

    charter_id: str
    site_id: str
    probe_id: str
    reef_zone: str
    measured_knots: float | None
    confidence: float
    factor: float
    pre_score: float
    corrected_score: float
    warning: bool
    warning_code: str | None
    status: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "charter_id": self.charter_id,
            "site_id": self.site_id,
            "probe_id": self.probe_id,
            "reef_zone": self.reef_zone,
            "measured_knots": None if self.measured_knots is None else round(self.measured_knots, 6),
            "confidence": round(self.confidence, 6),
            "factor": round(self.factor, 6),
            "pre_buoy_score": round(self.pre_score, 6),
            "buoy_corrected_score": round(self.corrected_score, 6),
            "warning": self.warning,
            "warning_code": self.warning_code,
            "status": self.status,
        }


@dataclass(frozen=True)
class SiteCurrentAssessment:
    """Final per-dive-site (per-probe) replay assessment and score correction factor."""

    site_id: str
    probe_id: str
    reef_zone: str
    status: str
    fault_codes: tuple[str, ...]
    observation_count: int
    accepted_count: int
    invalid_count: int
    mean_speed_knots: float
    std_speed_knots: float
    latest_speed_knots: float | None
    robust_speed_knots: float | None
    baseline_speed_knots: float | None
    max_speed_knots: float
    confidence: float
    alert_level: str
    warning: bool
    warning_code: str | None
    evidence_score: float
    confident_confirmations: float
    first_warning_ordinal: int | None
    first_warning_at: str | None
    correction_factor: float
    surge_delta_knots: float
    basis: tuple[str, ...] = field(default_factory=tuple)
    evidence: tuple[dict[str, Any], ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        def _r(value: Any, digits: int = 6) -> Any:
            return None if value is None else round(float(value), digits)

        return {
            "site_id": self.site_id,
            "probe_id": self.probe_id,
            "reef_zone": self.reef_zone,
            "status": self.status,
            "fault_codes": list(self.fault_codes),
            "observation_count": self.observation_count,
            "accepted_count": self.accepted_count,
            "invalid_count": self.invalid_count,
            "mean_speed_knots": _r(self.mean_speed_knots),
            "std_speed_knots": _r(self.std_speed_knots),
            "latest_speed_knots": _r(self.latest_speed_knots),
            "robust_speed_knots": _r(self.robust_speed_knots),
            "baseline_speed_knots": _r(self.baseline_speed_knots),
            "max_speed_knots": _r(self.max_speed_knots),
            "confidence": _r(self.confidence),
            "alert_level": self.alert_level,
            "warning": self.warning,
            "warning_triggered": self.warning,
            "warning_code": self.warning_code,
            "evidence_score": _r(self.evidence_score),
            "confident_confirmations": _r(self.confident_confirmations),
            "first_warning_ordinal": self.first_warning_ordinal,
            "first_warning_at": self.first_warning_at,
            "correction_factor": _r(self.correction_factor),
            "surge_delta_knots": _r(self.surge_delta_knots),
            "basis": list(self.basis),
            "evidence": [dict(item) for item in self.evidence],
        }


@dataclass(frozen=True)
class BuoyReplayResult:
    """Deterministic output of replaying a full buoy observation log."""

    observation_count: int
    site_count: int
    assessments: tuple[SiteCurrentAssessment, ...]
    warnings: tuple[dict[str, Any], ...]
    probe_faults: tuple[dict[str, Any], ...]
    warning: bool
    alert_level: str
    warning_code: str | None
    basis: tuple[str, ...]
    config: dict[str, Any]
    chunk_consistent: bool = True
    chunk_check: dict[str, Any] = field(default_factory=dict)

    def assessment_by_site(self, site_id: str) -> SiteCurrentAssessment | None:
        key = str(site_id or "").strip()
        for item in self.assessments:
            if item.site_id == key:
                return item
        return None

    def assessment_by_probe(self, probe_id: str) -> SiteCurrentAssessment | None:
        key = str(probe_id or "").strip()
        for item in self.assessments:
            if item.probe_id == key:
                return item
        return None

    def assessment_for_key(self, key: str | None, zone_id: str | None = None) -> SiteCurrentAssessment | None:
        """Resolve a candidate hint to one site assessment.

        Resolution order: exact site id, exact probe id, then the reef-zone rollup when the
        hint itself is a reef area (or when the candidate only carries ``zone_id``).  Zone
        rollups combine only healthy sites and never mutate per-site state.
        """
        if key:
            found = self.assessment_by_site(key) or self.assessment_by_probe(key)
            if found is not None:
                return found
        zone = str(zone_id or key or "").strip()
        if zone:
            zone_items = [a for a in self.assessments if a.reef_zone == zone]
            if len(zone_items) == 1:
                return zone_items[0]
            if zone_items:
                return build_zone_rollup(zone, zone_items)
        return None

    def correction_map(self) -> dict[str, float]:
        return {a.site_id: a.correction_factor for a in self.assessments}

    def digest_payload(self) -> Any:
        """Canonical, hashable representation used for receipt cache isolation."""
        return {
            "obs": self.observation_count,
            "sites": [
                (
                    a.site_id,
                    a.probe_id,
                    a.status,
                    round(a.mean_speed_knots, 9),
                    round(a.std_speed_knots, 9),
                    round(a.robust_speed_knots or 0.0, 9),
                    round(a.confidence, 9),
                    a.alert_level,
                    a.warning,
                    a.warning_code,
                    round(a.evidence_score, 9),
                    round(a.correction_factor, 9),
                    a.first_warning_ordinal,
                )
                for a in self.assessments
            ],
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "observation_count": self.observation_count,
            "site_count": self.site_count,
            "warning": self.warning,
            "warning_triggered": self.warning,
            "alert_level": self.alert_level,
            "warning_code": self.warning_code,
            "warnings": [dict(w) for w in self.warnings],
            "probe_faults": [dict(f) for f in self.probe_faults],
            "basis": list(self.basis),
            "sites": [a.to_dict() for a in self.assessments],
            "chunk_consistent": self.chunk_consistent,
            "chunk_check": dict(self.chunk_check),
            "config": dict(self.config),
        }


def build_zone_rollup(zone_id: str, items: Sequence[SiteCurrentAssessment]) -> SiteCurrentAssessment:
    """Build a deterministic confidence-weighted zone rollup from independent site assessments.

    The rollup is a read-only view: it never feeds back into per-site state, so a fault at one
    site cannot alter another site's stored assessment.
    """
    healthy = [a for a in items if a.status != STATUS_PROBE_FAULT]
    pool = healthy or list(items)
    weight = math_fsum([max(0.0, a.confidence) for a in pool])
    if weight > 0.0:
        measured = math_fsum([a.robust_speed_knots * a.confidence for a in pool if a.robust_speed_knots is not None]) / weight
        factor = math_fsum([a.correction_factor * a.confidence for a in pool]) / weight
        confidence = math_fsum([a.confidence for a in pool]) / len(pool)
    else:
        measured = None
        factor = 1.0
        confidence = 0.0
    any_warning = any(a.warning for a in pool)
    level = LEVEL_NONE
    code = CODE_NONE
    for candidate_level, candidate_code in (
        (LEVEL_CRITICAL, CODE_CRITICAL),
        (LEVEL_WARNING, CODE_SURGE),
        (LEVEL_WATCH, None),
    ):
        matched = [a for a in pool if a.alert_level == candidate_level]
        if matched:
            level = candidate_level
            if candidate_code:
                code = candidate_code if any(a.warning_code == candidate_code for a in matched) else matched[0].warning_code or candidate_code
            else:
                code = matched[0].warning_code
            break
    return SiteCurrentAssessment(
        site_id=f"__zone__:{zone_id}",
        probe_id="",
        reef_zone=zone_id,
        status=STATUS_OK if healthy else STATUS_PROBE_FAULT,
        fault_codes=tuple(sorted({code for a in items for code in a.fault_codes})),
        observation_count=sum(a.observation_count for a in items),
        accepted_count=sum(a.accepted_count for a in items),
        invalid_count=sum(a.invalid_count for a in items),
        mean_speed_knots=math_fsum([a.mean_speed_knots for a in items]) / max(1, len(items)),
        std_speed_knots=max((a.std_speed_knots for a in items), default=0.0),
        latest_speed_knots=None,
        robust_speed_knots=measured,
        baseline_speed_knots=None,
        max_speed_knots=max((a.max_speed_knots for a in items), default=0.0),
        confidence=confidence,
        alert_level=level,
        warning=any_warning,
        warning_code=code if any_warning else None,
        evidence_score=max((a.evidence_score for a in pool), default=0.0),
        confident_confirmations=math_fsum([a.confident_confirmations for a in pool]),
        first_warning_ordinal=min((a.first_warning_ordinal for a in pool if a.first_warning_ordinal is not None), default=None),
        first_warning_at=None,
        correction_factor=factor,
        surge_delta_knots=max((a.surge_delta_knots for a in items), default=0.0),
        basis=tuple(f"Zone rollup '{zone_id}' over {len(pool)} healthy site(s); confidence-weighted factor={factor:.6f}" ),
        evidence=(),
    )


def math_fsum(values: Sequence[float]) -> float:
    """Local wrapper around math.fsum so the module imports stay explicit."""
    import math

    return math.fsum(values)
