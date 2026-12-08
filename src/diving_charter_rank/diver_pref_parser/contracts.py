"""Public contracts for diver preference parsing and rule conflict arbitration."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

CERT_RANK_ORDER: dict[str, int] = {
    "OW": 1,
    "AOW": 2,
    "NITROX": 3,
    "TECH": 4,
}

CERT_DEPTH_LIMITS_M: dict[str, float] = {
    "OW": 18.0,
    "AOW": 30.0,
    "NITROX": 32.0,
    "TECH": 55.0,
}

CERT_ALIAS_MAP: dict[str, str] = {
    "OPEN_WATER": "OW",
    "OWD": "OW",
    "OW": "OW",
    "ADVANCED_OPEN_WATER": "AOW",
    "AOWD": "AOW",
    "AOW": "AOW",
    "EANX": "NITROX",
    "ENRICHED_AIR": "NITROX",
    "NITROX": "NITROX",
    "TECHNICAL": "TECH",
    "TRIMIX": "TECH",
    "TEC": "TECH",
    "TECH": "TECH",
}


def normalize_cert_level(raw_cert: str | None) -> str:
    """Normalize certification aliases to canonical OW/AOW/NITROX/TECH codes."""
    if not raw_cert:
        return "OW"
    cleaned = str(raw_cert).strip().upper().replace("-", "_").replace(" ", "_")
    return CERT_ALIAS_MAP.get(cleaned, "OW")


@dataclass(frozen=True)
class PrefRule:
    """Explicit preference or safety constraint rule with deterministic priority."""

    rule_id: str
    field_name: str
    priority: int
    operator: str
    value: Any
    source: str = "diver_explicit"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PrefRule:
        return cls(
            rule_id=str(data.get("rule_id", "R-UNNAMED")).strip(),
            field_name=str(data.get("field_name", "")).strip(),
            priority=int(data.get("priority", 0)),
            operator=str(data.get("operator", "exact")).strip().lower(),
            value=data.get("value"),
            source=str(data.get("source", "diver_explicit")).strip(),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "field_name": self.field_name,
            "priority": self.priority,
            "operator": self.operator,
            "value": self.value,
            "source": self.source,
        }


@dataclass(frozen=True)
class DiverPrefRequest:
    """Incoming diver charter search request containing certification and rules."""

    request_id: str
    diver_id: str
    cert_level: str
    party_size: int = 1
    now_iso: str = "2026-11-20T06:00:00Z"
    rules: tuple[PrefRule, ...] = field(default_factory=tuple)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DiverPrefRequest:
        raw_rules = data.get("rules") or []
        parsed_rules = tuple(
            r if isinstance(r, PrefRule) else PrefRule.from_dict(r)
            for r in raw_rules
        )
        party_val = data.get("party_size", 1)
        try:
            party_size = max(1, int(party_val))
        except (TypeError, ValueError):
            party_size = 1
        return cls(
            request_id=str(data.get("request_id", "req-anonymous")).strip(),
            diver_id=str(data.get("diver_id", "diver-unknown")).strip(),
            cert_level=normalize_cert_level(data.get("cert_level")),
            party_size=party_size,
            now_iso=str(data.get("now_iso", "2026-11-20T06:00:00Z")).strip(),
            rules=parsed_rules,
        )


@dataclass(frozen=True)
class ConflictDecision:
    """Audit record describing how conflicting rules on a field were arbitrated."""

    field_name: str
    winning_rule_id: str
    winning_priority: int
    overridden_rule_ids: tuple[str, ...]
    resolved_value: Any
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "field_name": self.field_name,
            "winning_rule_id": self.winning_rule_id,
            "winning_priority": self.winning_priority,
            "overridden_rule_ids": list(self.overridden_rule_ids),
            "resolved_value": self.resolved_value,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class DiverPrefProfile:
    """Canonical arbitrated diver preference profile independent of rule input order."""

    request_id: str
    diver_id: str
    cert_level: str
    cert_rank: int
    party_size: int
    now_iso: str
    max_depth_m: float
    budget_cap_cny: float
    budget_floor_cny: float
    prefer_nitrox: bool
    allowed_reef_styles: tuple[str, ...]
    denied_reef_styles: tuple[str, ...]
    conflicts: tuple[ConflictDecision, ...]
    applied_rule_ids: tuple[str, ...]
    safety_clamped: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "diver_id": self.diver_id,
            "cert_level": self.cert_level,
            "cert_rank": self.cert_rank,
            "party_size": self.party_size,
            "now_iso": self.now_iso,
            "max_depth_m": self.max_depth_m,
            "budget_cap_cny": self.budget_cap_cny,
            "budget_floor_cny": self.budget_floor_cny,
            "prefer_nitrox": self.prefer_nitrox,
            "allowed_reef_styles": list(self.allowed_reef_styles),
            "denied_reef_styles": list(self.denied_reef_styles),
            "conflicts": [c.to_dict() for c in self.conflicts],
            "applied_rule_ids": list(self.applied_rule_ids),
            "safety_clamped": self.safety_clamped,
        }
