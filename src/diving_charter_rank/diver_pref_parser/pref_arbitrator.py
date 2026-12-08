"""Order-independent multi-rule priority conflict arbitration for diver constraints."""

from __future__ import annotations

from typing import Any

from diving_charter_rank.diver_pref_parser.contracts import (
    CERT_DEPTH_LIMITS_M,
    CERT_RANK_ORDER,
    ConflictDecision,
    DiverPrefProfile,
    DiverPrefRequest,
    PrefRule,
    normalize_cert_level,
)

DEFAULT_REEF_STYLES: tuple[str, ...] = ("coral_wall", "drift", "macro", "wreck")
SOURCE_TIE_WEIGHT: dict[str, int] = {
    "safety_regulation": 40,
    "medical_advisory": 35,
    "club_charter_contract": 25,
    "diver_explicit": 15,
    "seasonal_default": 5,
}
SUPPORTED_FIELDS: frozenset[str] = frozenset(
    {
        "max_depth_m",
        "budget_cap_cny",
        "budget_floor_cny",
        "prefer_nitrox",
        "reef_styles",
    }
)


def _rule_sort_key(rule: PrefRule) -> tuple[int, int, str]:
    """Canonical precedence key independent of declaration order."""
    source_rank = SOURCE_TIE_WEIGHT.get(rule.source, 0)
    return (-rule.priority, -source_rank, rule.rule_id)


def _coerce_float(value: Any, fallback: float) -> float:
    try:
        parsed = float(value)
        if parsed != parsed or parsed in (float("inf"), float("-inf")):
            return fallback
        return parsed
    except (TypeError, ValueError):
        return fallback


def _coerce_bool(value: Any, fallback: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes", "on"}:
            return True
        if lowered in {"false", "0", "no", "off"}:
            return False
    if isinstance(value, (int, float)):
        return bool(value)
    return fallback


def _coerce_style_set(value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        items = [part.strip().lower() for part in value.split(",") if part.strip()]
    elif isinstance(value, (list, tuple, set)):
        items = [str(part).strip().lower() for part in value if str(part).strip()]
    else:
        items = []
    valid = sorted({item for item in items if item in DEFAULT_REEF_STYLES})
    return tuple(valid)


def _resolve_scalar_field(
    field_name: str,
    rules: list[PrefRule],
    default_value: Any,
    caster: Any,
) -> tuple[Any, list[ConflictDecision], list[str]]:
    """Resolve scalar preference field strictly by canonical priority order."""
    if not rules:
        return default_value, [], []

    ordered = sorted(rules, key=_rule_sort_key)
    winner = ordered[0]
    resolved = caster(winner.value, default_value)
    conflicts: list[ConflictDecision] = []

    if len(ordered) > 1:
        distinct_vals = {caster(rule.value, default_value) for rule in ordered}
        overridden = tuple(rule.rule_id for rule in ordered[1:])
        reason = (
            "Higher-priority rule superseded conflicting value"
            if len(distinct_vals) > 1
            else "Higher-priority rule selected among redundant declarations"
        )
        conflicts.append(
            ConflictDecision(
                field_name=field_name,
                winning_rule_id=winner.rule_id,
                winning_priority=winner.priority,
                overridden_rule_ids=overridden,
                resolved_value=resolved,
                reason=reason,
            )
        )
    return resolved, conflicts, [winner.rule_id]


def _resolve_reef_styles(
    rules: list[PrefRule],
) -> tuple[tuple[str, ...], tuple[str, ...], list[ConflictDecision], list[str]]:
    """Arbitrate allow_set and deny_set reef style rules deterministically."""
    if not rules:
        return DEFAULT_REEF_STYLES, (), [], []

    ordered = sorted(rules, key=_rule_sort_key)
    allow_rules = [r for r in ordered if r.operator in {"allow_set", "exact"}]
    deny_rules = [r for r in ordered if r.operator == "deny_set"]

    conflicts: list[ConflictDecision] = []
    applied: list[str] = []

    allowed = set(DEFAULT_REEF_STYLES)
    if allow_rules:
        top_allow = allow_rules[0]
        parsed_allow = _coerce_style_set(top_allow.value)
        if parsed_allow:
            allowed = set(parsed_allow)
            applied.append(top_allow.rule_id)
        if len(allow_rules) > 1:
            conflicts.append(
                ConflictDecision(
                    field_name="reef_styles.allow",
                    winning_rule_id=top_allow.rule_id,
                    winning_priority=top_allow.priority,
                    overridden_rule_ids=tuple(r.rule_id for r in allow_rules[1:]),
                    resolved_value=sorted(allowed),
                    reason="Canonical highest-priority reef allow_set applied",
                )
            )

    denied: set[str] = set()
    if deny_rules:
        top_deny = deny_rules[0]
        parsed_deny = _coerce_style_set(top_deny.value)
        denied = set(parsed_deny)
        applied.append(top_deny.rule_id)
        if len(deny_rules) > 1:
            conflicts.append(
                ConflictDecision(
                    field_name="reef_styles.deny",
                    winning_rule_id=top_deny.rule_id,
                    winning_priority=top_deny.priority,
                    overridden_rule_ids=tuple(r.rule_id for r in deny_rules[1:]),
                    resolved_value=sorted(denied),
                    reason="Canonical highest-priority reef deny_set applied",
                )
            )

    # When both allow and deny compete on the same style, higher priority wins.
    overlap = allowed & denied
    if overlap and allow_rules and deny_rules:
        if _rule_sort_key(deny_rules[0]) < _rule_sort_key(allow_rules[0]):
            allowed -= overlap
            conflicts.append(
                ConflictDecision(
                    field_name="reef_styles.overlap",
                    winning_rule_id=deny_rules[0].rule_id,
                    winning_priority=deny_rules[0].priority,
                    overridden_rule_ids=(allow_rules[0].rule_id,),
                    resolved_value=sorted(allowed),
                    reason="Deny rule outranked allow rule on overlapping reef styles",
                )
            )
        else:
            denied -= overlap
            conflicts.append(
                ConflictDecision(
                    field_name="reef_styles.overlap",
                    winning_rule_id=allow_rules[0].rule_id,
                    winning_priority=allow_rules[0].priority,
                    overridden_rule_ids=(deny_rules[0].rule_id,),
                    resolved_value=sorted(allowed),
                    reason="Allow rule outranked deny rule on overlapping reef styles",
                )
            )
    else:
        allowed -= denied

    if not allowed:
        allowed = set(DEFAULT_REEF_STYLES)
    return tuple(sorted(allowed)), tuple(sorted(denied)), conflicts, sorted(applied)


def arbitrate_diver_preferences(request: DiverPrefRequest) -> DiverPrefProfile:
    """Resolve all diver preference rules into a canonical, order-invariant profile."""
    cert = normalize_cert_level(request.cert_level)
    cert_rank = CERT_RANK_ORDER[cert]
    cert_depth_limit = CERT_DEPTH_LIMITS_M[cert]

    grouped: dict[str, list[PrefRule]] = {name: [] for name in SUPPORTED_FIELDS}
    for rule in request.rules:
        if rule.field_name in grouped:
            grouped[rule.field_name].append(rule)

    conflicts: list[ConflictDecision] = []
    applied_rules: list[str] = []

    raw_depth, depth_conflicts, depth_applied = _resolve_scalar_field(
        "max_depth_m", grouped["max_depth_m"], cert_depth_limit, _coerce_float
    )
    conflicts.extend(depth_conflicts)
    applied_rules.extend(depth_applied)

    safety_clamped = False
    resolved_depth = max(5.0, raw_depth)
    if resolved_depth > cert_depth_limit:
        safety_clamped = True
        conflicts.append(
            ConflictDecision(
                field_name="max_depth_m.cert_cap",
                winning_rule_id=f"CERT-HARD-CAP-{cert}",
                winning_priority=999,
                overridden_rule_ids=tuple(depth_applied),
                resolved_value=cert_depth_limit,
                reason=f"Certification {cert} strictly caps maximum dive depth at {cert_depth_limit:.1f}m",
            )
        )
        resolved_depth = cert_depth_limit

    budget_cap, cap_conflicts, cap_applied = _resolve_scalar_field(
        "budget_cap_cny", grouped["budget_cap_cny"], 1500.0, _coerce_float
    )
    conflicts.extend(cap_conflicts)
    applied_rules.extend(cap_applied)

    budget_floor, floor_conflicts, floor_applied = _resolve_scalar_field(
        "budget_floor_cny", grouped["budget_floor_cny"], 0.0, _coerce_float
    )
    conflicts.extend(floor_conflicts)
    applied_rules.extend(floor_applied)

    budget_cap = max(200.0, budget_cap)
    budget_floor = max(0.0, min(budget_floor, budget_cap))

    prefer_nitrox, nitrox_conflicts, nitrox_applied = _resolve_scalar_field(
        "prefer_nitrox", grouped["prefer_nitrox"], cert in {"NITROX", "TECH"}, _coerce_bool
    )
    conflicts.extend(nitrox_conflicts)
    applied_rules.extend(nitrox_applied)

    allowed_reefs, denied_reefs, reef_conflicts, reef_applied = _resolve_reef_styles(
        grouped["reef_styles"]
    )
    conflicts.extend(reef_conflicts)
    applied_rules.extend(reef_applied)

    sorted_conflicts = tuple(sorted(conflicts, key=lambda c: (c.field_name, -c.winning_priority, c.winning_rule_id)))
    return DiverPrefProfile(
        request_id=request.request_id,
        diver_id=request.diver_id,
        cert_level=cert,
        cert_rank=cert_rank,
        party_size=max(1, request.party_size),
        now_iso=request.now_iso,
        max_depth_m=round(resolved_depth, 2),
        budget_cap_cny=round(budget_cap, 2),
        budget_floor_cny=round(budget_floor, 2),
        prefer_nitrox=prefer_nitrox,
        allowed_reef_styles=allowed_reefs,
        denied_reef_styles=denied_reefs,
        conflicts=sorted_conflicts,
        applied_rule_ids=tuple(sorted(set(applied_rules))),
        safety_clamped=safety_clamped,
    )
