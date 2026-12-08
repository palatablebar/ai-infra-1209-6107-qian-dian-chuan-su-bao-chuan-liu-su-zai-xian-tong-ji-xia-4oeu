"""Public contracts for charter candidate numeric features and Welford statistics."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

NUMERIC_FEATURE_FIELDS: tuple[str, ...] = (
    "vessel_age_years",
    "nitrox_blend_pct",
    "visibility_meters",
    "price_per_dive_cny",
    "guide_ratio",
    "berth_occupancy_ratio",
)


def _optional_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(parsed):
        return None
    return parsed


@dataclass(frozen=True)
class CharterCandidate:
    """Raw liveaboard charter candidate record entering feature normalization."""

    charter_id: str
    vessel_name: str
    operator_id: str
    zone_id: str
    reef_style: str
    min_cert_level: str
    max_depth_m: float
    vessel_age_years: float | None
    nitrox_blend_pct: float | None
    visibility_meters: float | None
    price_per_dive_cny: float | None
    guide_ratio: float | None
    total_berths: int
    booked_berths: int
    min_berths_to_sail: int
    departure_iso: str
    tide_window_start_iso: str
    tide_window_end_iso: str
    current_knots: float
    raw_logits: tuple[float, ...] = field(default_factory=tuple)
    is_padding: bool = False

    @property
    def berth_occupancy_ratio(self) -> float | None:
        if self.total_berths <= 0:
            return None
        return max(0.0, min(1.0, self.booked_berths / float(self.total_berths)))

    def numeric_value(self, field_name: str) -> float | None:
        if field_name == "berth_occupancy_ratio":
            return self.berth_occupancy_ratio
        return getattr(self, field_name, None)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CharterCandidate:
        raw_logits = data.get("raw_logits") or (0.0, 0.0, 0.0)
        parsed_logits: list[float] = []
        for item in raw_logits:
            val = _optional_float(item)
            parsed_logits.append(0.0 if val is None else val)
        if not parsed_logits:
            parsed_logits = [0.0]

        def _safe_int(val: Any, default: int) -> int:
            try:
                return int(val)
            except (TypeError, ValueError):
                return default

        max_depth = _optional_float(data.get("max_depth_m"))
        current_knots = _optional_float(data.get("current_knots"))
        return cls(
            charter_id=str(data.get("charter_id", "CH-UNKNOWN")).strip(),
            vessel_name=str(data.get("vessel_name", "Unnamed Vessel")).strip(),
            operator_id=str(data.get("operator_id", "OP-UNKNOWN")).strip(),
            zone_id=str(data.get("zone_id", "zone-unknown")).strip().lower(),
            reef_style=str(data.get("reef_style", "coral_wall")).strip().lower(),
            min_cert_level=str(data.get("min_cert_level", "OW")).strip().upper(),
            max_depth_m=18.0 if max_depth is None else max_depth,
            vessel_age_years=_optional_float(data.get("vessel_age_years")),
            nitrox_blend_pct=_optional_float(data.get("nitrox_blend_pct")),
            visibility_meters=_optional_float(data.get("visibility_meters")),
            price_per_dive_cny=_optional_float(data.get("price_per_dive_cny")),
            guide_ratio=_optional_float(data.get("guide_ratio")),
            total_berths=max(1, _safe_int(data.get("total_berths", 12), 12)),
            booked_berths=max(0, _safe_int(data.get("booked_berths", 0), 0)),
            min_berths_to_sail=max(1, _safe_int(data.get("min_berths_to_sail", 6), 6)),
            departure_iso=str(data.get("departure_iso", "2026-11-22T00:00:00Z")).strip(),
            tide_window_start_iso=str(data.get("tide_window_start_iso", "2026-11-22T00:00:00Z")).strip(),
            tide_window_end_iso=str(data.get("tide_window_end_iso", "2026-11-22T04:00:00Z")).strip(),
            current_knots=1.0 if current_knots is None else max(0.0, current_knots),
            raw_logits=tuple(parsed_logits),
            is_padding=bool(data.get("is_padding", False)),
        )


@dataclass(frozen=True)
class FeatureColumnStats:
    """Welford online summary statistics for one charter numeric feature."""

    field_name: str
    count: int
    mean: float
    variance: float
    std: float
    min_value: float
    max_value: float
    is_constant: bool
    missing_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "field_name": self.field_name,
            "count": self.count,
            "mean": self.mean,
            "variance": self.variance,
            "std": self.std,
            "min_value": self.min_value,
            "max_value": self.max_value,
            "is_constant": self.is_constant,
            "missing_count": self.missing_count,
        }


@dataclass(frozen=True)
class NormalizedCharterVector:
    """Normalized feature vector for a single liveaboard charter candidate."""

    candidate: CharterCandidate
    z_features: dict[str, float]
    raw_filled: dict[str, float]
    imputed_fields: tuple[str, ...]
    zero_variance_fields: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "charter_id": self.candidate.charter_id,
            "z_features": dict(self.z_features),
            "raw_filled": dict(self.raw_filled),
            "imputed_fields": list(self.imputed_fields),
            "zero_variance_fields": list(self.zero_variance_fields),
        }


@dataclass(frozen=True)
class NormalizedFeatureBatch:
    """Complete normalized batch plus Welford column diagnostics."""

    vectors: tuple[NormalizedCharterVector, ...]
    column_stats: dict[str, FeatureColumnStats]
    zero_variance_columns: tuple[str, ...]
    total_imputed_values: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "vector_count": len(self.vectors),
            "zero_variance_columns": list(self.zero_variance_columns),
            "total_imputed_values": self.total_imputed_values,
            "column_stats": {k: v.to_dict() for k, v in self.column_stats.items()},
        }
