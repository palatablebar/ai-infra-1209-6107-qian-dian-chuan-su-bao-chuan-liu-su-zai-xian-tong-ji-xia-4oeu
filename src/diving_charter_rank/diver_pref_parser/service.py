"""Service facade for diver preference parsing and rule conflict arbitration."""

from __future__ import annotations

from typing import Any

from diving_charter_rank.diver_pref_parser.contracts import (
    CERT_DEPTH_LIMITS_M,
    CERT_RANK_ORDER,
    DiverPrefProfile,
    DiverPrefRequest,
    normalize_cert_level,
)
from diving_charter_rank.diver_pref_parser.pref_arbitrator import arbitrate_diver_preferences


class DiverPrefParserService:
    """Stateless-safe facade for resolving diver requests into canonical preference profiles."""

    def __init__(self) -> None:
        self._resolved_count = 0
        self._conflict_count = 0
        self._safety_clamp_count = 0

    def parse_request(self, raw_request: DiverPrefRequest | dict[str, Any]) -> DiverPrefProfile:
        """Parse and arbitrate a raw dictionary or DiverPrefRequest object."""
        req = (
            raw_request
            if isinstance(raw_request, DiverPrefRequest)
            else DiverPrefRequest.from_dict(raw_request)
        )
        profile = arbitrate_diver_preferences(req)
        self._resolved_count += 1
        self._conflict_count += len(profile.conflicts)
        if profile.safety_clamped:
            self._safety_clamp_count += 1
        return profile

    def check_cert_eligibility(self, diver_cert: str, required_cert: str) -> bool:
        """Return True when diver certification meets or exceeds charter minimum requirement."""
        diver_norm = normalize_cert_level(diver_cert)
        req_norm = normalize_cert_level(required_cert)
        return CERT_RANK_ORDER[diver_norm] >= CERT_RANK_ORDER[req_norm]

    def cert_depth_limit(self, diver_cert: str) -> float:
        """Return legal recreational/technical depth ceiling for given certification."""
        return CERT_DEPTH_LIMITS_M[normalize_cert_level(diver_cert)]

    def metrics(self) -> dict[str, int]:
        """Expose parser execution and conflict statistics."""
        return {
            "resolved_requests": self._resolved_count,
            "total_conflicts_arbitrated": self._conflict_count,
            "safety_depth_clamps": self._safety_clamp_count,
        }
