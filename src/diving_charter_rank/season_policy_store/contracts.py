"""Public contracts for seasonal marine closure and diversity quota policy versions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

DEFAULT_REEF_WEIGHTS: dict[str, float] = {
    "coral_wall": 0.32,
    "wreck": 0.24,
    "drift": 0.26,
    "macro": 0.18,
}


@dataclass(frozen=True)
class ClosedZoneWindow:
    """Half-open [start_iso, end_iso) seasonal marine closure interval for one dive zone."""

    zone_id: str
    start_iso: str
    end_iso: str
    reason: str = "Seasonal marine closure"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ClosedZoneWindow:
        return cls(
            zone_id=str(data.get("zone_id", "")).strip().lower(),
            start_iso=str(data.get("start_iso", "")).strip(),
            end_iso=str(data.get("end_iso", "")).strip(),
            reason=str(data.get("reason", "Seasonal marine closure")).strip(),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "zone_id": self.zone_id,
            "start_iso": self.start_iso,
            "end_iso": self.end_iso,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class SeasonPolicyPayload:
    """Validated policy configuration governing scoring, MMR diversity, and tide closure."""

    policy_name: str = "autumn-monsoon-baseline"
    version_notes: str = "Baseline seasonal policy"
    temperature: float = 1.35
    ood_energy_threshold: float = 6.5
    mmr_lambda: float = 0.68
    max_consecutive_reef: int = 1
    max_consecutive_operator: int = 1
    reef_quota_weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_REEF_WEIGHTS))
    urgency_horizon_hours: float = 72.0
    urgency_max_boost: float = 0.22
    confirmed_sail_boost: float = 0.12
    slack_tide_bonus: float = 0.14
    closed_zones: tuple[ClosedZoneWindow, ...] = field(default_factory=tuple)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SeasonPolicyPayload:
        raw_weights = data.get("reef_quota_weights") or DEFAULT_REEF_WEIGHTS
        cleaned_weights: dict[str, float] = {}
        for key, val in raw_weights.items():
            try:
                num = float(val)
            except (TypeError, ValueError):
                continue
            if num > 0.0:
                cleaned_weights[str(key).strip().lower()] = num
        if not cleaned_weights:
            cleaned_weights = dict(DEFAULT_REEF_WEIGHTS)
        total_w = sum(cleaned_weights.values())
        normalized_weights = {k: round(v / total_w, 6) for k, v in sorted(cleaned_weights.items())}

        raw_closed = data.get("closed_zones") or []
        closed = tuple(
            item if isinstance(item, ClosedZoneWindow) else ClosedZoneWindow.from_dict(item)
            for item in raw_closed
        )
        return cls(
            policy_name=str(data.get("policy_name", "autumn-monsoon-baseline")).strip(),
            version_notes=str(data.get("version_notes", "Policy revision")).strip(),
            temperature=max(0.05, float(data.get("temperature", 1.35))),
            ood_energy_threshold=max(0.5, float(data.get("ood_energy_threshold", 6.5))),
            mmr_lambda=max(0.0, min(1.0, float(data.get("mmr_lambda", 0.68)))),
            max_consecutive_reef=max(1, int(data.get("max_consecutive_reef", 1))),
            max_consecutive_operator=max(1, int(data.get("max_consecutive_operator", 1))),
            reef_quota_weights=normalized_weights,
            urgency_horizon_hours=max(1.0, float(data.get("urgency_horizon_hours", 72.0))),
            urgency_max_boost=max(0.0, min(1.0, float(data.get("urgency_max_boost", 0.22)))),
            confirmed_sail_boost=max(0.0, min(1.0, float(data.get("confirmed_sail_boost", 0.12)))),
            slack_tide_bonus=max(0.0, min(1.0, float(data.get("slack_tide_bonus", 0.14)))),
            closed_zones=closed,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_name": self.policy_name,
            "version_notes": self.version_notes,
            "temperature": self.temperature,
            "ood_energy_threshold": self.ood_energy_threshold,
            "mmr_lambda": self.mmr_lambda,
            "max_consecutive_reef": self.max_consecutive_reef,
            "max_consecutive_operator": self.max_consecutive_operator,
            "reef_quota_weights": dict(sorted(self.reef_quota_weights.items())),
            "urgency_horizon_hours": self.urgency_horizon_hours,
            "urgency_max_boost": self.urgency_max_boost,
            "confirmed_sail_boost": self.confirmed_sail_boost,
            "slack_tide_bonus": self.slack_tide_bonus,
            "closed_zones": [cz.to_dict() for cz in self.closed_zones],
        }


@dataclass(frozen=True)
class SeasonPolicySnapshot:
    """Immutable active policy snapshot bound to a WAL version_id and policy_hash."""

    version_id: int
    parent_version: int
    policy_hash: str
    content_digest: str
    status: str
    action: str
    notes: str
    created_at: str
    payload: SeasonPolicyPayload

    def to_dict(self) -> dict[str, Any]:
        return {
            "version_id": self.version_id,
            "parent_version": self.parent_version,
            "policy_hash": self.policy_hash,
            "content_digest": self.content_digest,
            "status": self.status,
            "action": self.action,
            "notes": self.notes,
            "created_at": self.created_at,
            "payload": self.payload.to_dict(),
        }


@dataclass(frozen=True)
class PolicyBroadcastReport:
    """Result of publishing or rolling back a seasonal policy and broadcasting invalidation."""

    snapshot: SeasonPolicySnapshot
    invalidated_modules: tuple[str, ...]
    evicted_entries_by_module: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "snapshot": self.snapshot.to_dict(),
            "invalidated_modules": list(self.invalidated_modules),
            "evicted_entries_by_module": dict(self.evicted_entries_by_module),
        }
