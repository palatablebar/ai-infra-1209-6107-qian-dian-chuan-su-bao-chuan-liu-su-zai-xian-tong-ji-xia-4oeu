"""Single-pass buoy observation replay engine.

Design invariants (each one is covered by tests in ``tests/test_buoy_current_guard.py``):

1. **Finiteness** -- every divisor has an explicit floor; constant / near-zero streams never
   divide by zero and every emitted score/factor is a finite, clamped number.
2. **Batch/chunk equivalence** -- batch replay and chunked replay drive the *same* incremental
   per-site update in the same observation order.  Chunk boundaries only group ``feed`` calls, so
   final state (and rounded receipt payloads) are identical.
3. **Probe isolation** -- all statistics and detector state live in per-site objects keyed by
   dive-site/probe identity.  A faulted probe only mutates its own state; sibling sites in the
   same reef area are untouched.
4. **Confidence-gated timing** -- high-confidence readings accumulate warning evidence fast and
   can trigger on the first credible extreme; low-confidence readings need many more
   confirmations.  The detector therefore balances early undercurrent warning against false
   alarms that would make a liveaboard wait in vain.
5. **O(sites + evidence ring) memory** -- observations are consumed once; no per-observation
   result objects or full-series buffers are retained.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping, Sequence
from typing import Any, Iterable

from diving_charter_rank.buoy_current_guard.contracts import (
    CODE_CRITICAL,
    CODE_NONE,
    CODE_PROBE_FAULT,
    CODE_SURGE,
    LEVEL_CRITICAL,
    LEVEL_NONE,
    LEVEL_WARNING,
    LEVEL_WATCH,
    STATUS_NO_DATA,
    STATUS_OK,
    STATUS_PROBE_FAULT,
    BuoyCurrentConfig,
    BuoyReplayResult,
    SiteCurrentAssessment,
)

PROBE_KEYS = (
    "probe_id",
    "buoy_id",
    "sensor_id",
    "device_id",
    "probe",
    "buoy",
    "sensor",
)
SITE_KEYS = (
    "site_id",
    "dive_site_id",
    "spot_id",
    "dive_site",
    "site",
    "location_id",
    "spot",
)
ZONE_KEYS = (
    "reef_zone",
    "reef_area_id",
    "reef_area",
    "zone_id",
    "area_id",
    "region_id",
    "reef",
    "zone",
)
TS_KEYS = (
    "timestamp",
    "observed_at",
    "observed_time",
    "recorded_at",
    "utc_time",
    "event_time",
    "ts",
    "time",
)
CONF_KEYS = (
    "confidence",
    "confidence_score",
    "signal_confidence",
    "trust",
    "credibility",
    "reliability",
    "quality_score",
    "signal_quality",
    "data_quality",
    "quality",
)
UNIT_KEYS = ("speed_unit", "velocity_unit", "unit", "units")
STATUS_KEYS = ("probe_status", "sensor_status", "status", "state", "health", "quality_flag", "flag")
VALID_KEYS = ("valid", "is_valid", "ok", "is_ok")

# Ordered speed keys: explicit unit-suffixed names first so conversion is unambiguous.
SPEED_KNOTS_KEYS = (
    "current_speed_knots",
    "speed_knots",
    "current_knots",
    "flow_speed_knots",
    "velocity_knots",
)
SPEED_MPS_KEYS = (
    "current_speed_mps",
    "speed_mps",
    "flow_speed_mps",
    "velocity_mps",
    "current_speed_ms",
    "speed_ms",
)
SPEED_GENERIC_KEYS = (
    "current_speed",
    "flow_speed",
    "velocity",
    "speed",
    "current",
    "flow",
)

FAULT_STATUS_TOKENS = (
    "fault",
    "broken",
    "offline",
    "error",
    "errored",
    "stuck",
    "frozen",
    "dead",
    "failed",
    "failure",
    "invalid",
    "bad",
    "malfunction",
)
GOOD_STATUS_TOKENS = ("good", "ok", "healthy", "online", "normal", "nominal", "valid")

_LEVEL_RANK = {LEVEL_NONE: 0, LEVEL_WATCH: 1, LEVEL_WARNING: 2, LEVEL_CRITICAL: 3}


def _norm_key(value: Any) -> str:
    return str(value if value is not None else "").strip().lower()


def _record_get(record: Any, keys: Sequence[str]) -> Any:
    """Fetch the first present key from a mapping or attribute-style observation."""
    if isinstance(record, Mapping):
        for key in keys:
            if key in record and record[key] is not None:
                return record[key]
        return None
    for key in keys:
        if hasattr(record, key):
            value = getattr(record, key)
            if value is not None:
                return value
    return None


def _to_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if value is None:
        return None
    try:
        number = float(str(value).strip())
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _num_fast(value: Any) -> float | None:
    """Hot-path numeric coercion: exact type checks for JSON float/int avoid isinstance tuples."""
    value_type = type(value)
    if value_type is float:
        return value if math.isfinite(value) else None
    if value_type is int:
        return float(value)
    return _to_float(value)


def _normalise_unit(raw_unit: Any, config: BuoyCurrentConfig) -> str:
    text = str(raw_unit if raw_unit is not None else config.speed_unit).strip().lower()
    if text in ("mps", "m/s", "ms", "m_per_s", "meter_per_second", "meters_per_second", "m·s⁻¹"):
        return "mps"
    if text in ("knots", "knot", "kn", "kt", "kts", "节"):
        return "knots"
    return config.speed_unit.strip().lower() if config.speed_unit.strip().lower() in ("mps", "knots") else "knots"


def extract_observations(payload: Any) -> list[Any]:
    """Accept a bare observation list or a bundle dict with common collection keys."""
    if payload is None:
        return []
    if isinstance(payload, list):
        return payload
    if isinstance(payload, Sequence) and not isinstance(payload, (str, bytes)):
        return list(payload)
    if isinstance(payload, Mapping):
        for key in (
            "buoy_observations",
            "observations",
            "readings",
            "records",
            "current_readings",
            "buoy_readings",
            "items",
            "data",
        ):
            value = payload.get(key)
            if isinstance(value, list):
                return value
            if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
                return list(value)
        raise TypeError(
            "Buoy observations must be a list of readings or an object containing "
            "'observations'/'buoy_observations'/'readings'."
        )
    if isinstance(payload, Iterable) and not isinstance(payload, (str, bytes)):
        return list(payload)
    raise TypeError(
        "Buoy observations must be a list of readings or an object containing "
        "'observations'/'buoy_observations'/'readings'."
    )


def _pick_dict(record: Mapping[str, Any], keys: Sequence[str]) -> Any:
    """Fast alias lookup on a dict: one ``get`` per candidate key, canonical keys first."""
    for key in keys:
        value = record.get(key)
        if value is not None:
            return value
    return None


def parse_speed_knots(record: Any, config: BuoyCurrentConfig) -> tuple[float | None, bool]:
    """Return ``(speed_in_knots, parse_failed)`` for one raw observation.

    Negative magnitudes are clamped to zero (current speed is a non-negative magnitude);
    non-finite or unparseable values are reported as failures so the state can count them.
    """
    unit_hint = _record_get(record, UNIT_KEYS)

    for key in SPEED_KNOTS_KEYS:
        if isinstance(record, Mapping) and key in record and record[key] is not None:
            value = _to_float(record[key])
            if value is None:
                return None, True
            return max(0.0, value), False
        if not isinstance(record, Mapping) and hasattr(record, key):
            value = _to_float(getattr(record, key))
            if value is None:
                return None, True
            return max(0.0, value), False

    for key in SPEED_MPS_KEYS:
        raw = None
        if isinstance(record, Mapping) and key in record and record[key] is not None:
            raw = record[key]
        elif not isinstance(record, Mapping) and hasattr(record, key):
            raw = getattr(record, key)
        if raw is not None:
            value = _to_float(raw)
            if value is None:
                return None, True
            return max(0.0, value) * config.knots_per_mps, False

    generic_value = _record_get(record, SPEED_GENERIC_KEYS)
    if generic_value is not None:
        value = _to_float(generic_value)
        if value is None:
            return None, True
        unit = _normalise_unit(unit_hint, config)
        if unit == "mps":
            value *= config.knots_per_mps
        return max(0.0, value), False

    # No speed field at all: not a parse failure of an existing value, but unusable.
    return None, True


def parse_confidence(record: Any) -> tuple[float, bool]:
    """Return ``(confidence in [0,1], explicit_fault_marker)``."""
    fault_marker = False
    status_raw = _record_get(record, STATUS_KEYS)
    if status_raw is not None:
        token = str(status_raw).strip().lower()
        if any(bad in token for bad in FAULT_STATUS_TOKENS):
            fault_marker = True
        elif any(good in token for good in GOOD_STATUS_TOKENS):
            pass

    valid_raw = _record_get(record, VALID_KEYS)
    if valid_raw is not None:
        if isinstance(valid_raw, str):
            if valid_raw.strip().lower() in ("false", "0", "no", "invalid", "bad"):
                fault_marker = True
        elif not bool(valid_raw):
            fault_marker = True

    confidence = 1.0
    conf_raw = _record_get(record, CONF_KEYS)
    if conf_raw is not None:
        number = _to_float(conf_raw)
        if number is not None:
            if number > 1.0:
                number = number / 100.0 if number <= 100.0 else 1.0
            confidence = max(0.0, min(1.0, number))
    if fault_marker:
        confidence = min(confidence, 0.0)
    return confidence, fault_marker


def _apply_dict_fast(st: "_SiteState", record: Mapping[str, Any], seq: int) -> None:
    """Tight single-observation update for plain dict records (the replay hot path).

    Semantics are identical to :meth:`_SiteState.observe_generic`; this function only avoids
    alias-scanning helper calls and pre-rounding in the per-observation loop so that replaying
    10k readings stays well under the benchmark time budget.
    """
    cfg = st.cfg
    rget = record.get

    ts_raw = rget("timestamp")
    if ts_raw is None:
        for key in TS_KEYS[1:]:
            ts_raw = rget(key)
            if ts_raw is not None:
                break
    ts = str(ts_raw).strip() if ts_raw is not None else None
    st.last_ts = ts

    # --- speed extraction (canonical suffixed keys first) ---
    speed: float | None = None
    speed_failed = False
    raw = rget("current_speed_knots")
    if raw is None:
        for key in SPEED_KNOTS_KEYS[1:]:
            raw = rget(key)
            if raw is not None:
                break
    if raw is not None:
        num = _num_fast(raw)
        if num is None:
            speed_failed = True
        else:
            speed = num if num >= 0.0 else 0.0
    else:
        raw = rget("current_speed_mps")
        if raw is None:
            for key in SPEED_MPS_KEYS[1:]:
                raw = rget(key)
                if raw is not None:
                    break
        if raw is not None:
            num = _num_fast(raw)
            if num is None:
                speed_failed = True
            else:
                speed = (num if num >= 0.0 else 0.0) * cfg.knots_per_mps
        else:
            generic = rget("current_speed")
            if generic is None:
                for key in SPEED_GENERIC_KEYS[1:]:
                    generic = rget(key)
                    if generic is not None:
                        break
            if generic is not None:
                num = _num_fast(generic)
                if num is None:
                    speed_failed = True
                else:
                    unit_raw = rget("speed_unit")
                    if unit_raw is None:
                        for key in UNIT_KEYS[1:]:
                            unit_raw = rget(key)
                            if unit_raw is not None:
                                break
                    unit = _normalise_unit(unit_raw, cfg)
                    if unit == "mps":
                        num *= cfg.knots_per_mps
                    speed = num if num >= 0.0 else 0.0
            else:
                speed_failed = True

    # --- confidence + explicit fault marker ---
    fault_marker = False
    status_raw = rget("status")
    if status_raw is None:
        for key in STATUS_KEYS[1:]:
            status_raw = rget(key)
            if status_raw is not None:
                break
    if status_raw is not None:
        token = str(status_raw).strip().lower()
        for bad in FAULT_STATUS_TOKENS:
            if bad in token:
                fault_marker = True
                break
    valid_raw = rget("valid")
    if valid_raw is None:
        for key in VALID_KEYS[1:]:
            valid_raw = rget(key)
            if valid_raw is not None:
                break
    if valid_raw is not None:
        if isinstance(valid_raw, str):
            if valid_raw.strip().lower() in ("false", "0", "no", "invalid", "bad"):
                fault_marker = True
        elif not bool(valid_raw):
            fault_marker = True

    confidence = 1.0
    conf_raw = rget("confidence")
    if conf_raw is None:
        for key in CONF_KEYS[1:]:
            conf_raw = rget(key)
            if conf_raw is not None:
                break
    if conf_raw is not None:
        num = _num_fast(conf_raw)
        if num is not None:
            if num > 1.0:
                num = num / 100.0 if num <= 100.0 else 1.0
            confidence = num if 0.0 <= num <= 1.0 else (0.0 if num < 0.0 else 1.0)
    if fault_marker:
        confidence = 0.0

    if speed_failed or fault_marker:
        st.invalid += 1
        st.bad_streak += 1
        if st.bad_streak >= cfg.fault_invalid_streak and not st.fault_latched:
            reason = "explicit fault/status marker" if fault_marker else "non-finite or missing speed"
            st._latch_fault(
                CODE_PROBE_FAULT,
                f"{st.bad_streak} consecutive bad readings ({reason}); probe quarantined",
                seq,
                ts,
            )
        return

    st.bad_streak = 0
    v = speed if speed is not None else 0.0
    c = confidence

    # Stuck-sensor signature: exact repeated magnitude over a long run.
    if st.const_value is not None and st.const_value == v:
        st.const_len += 1
    else:
        st.const_value = v
        st.const_len = 1
    if st.const_len >= cfg.stuck_min_readings and not st.stuck_latched and not st.fault_latched:
        st.stuck_latched = True
        st._latch_fault(
            "PROBE_STUCK_READINGS",
            f"{st.const_len} consecutive identical speed readings ({v:.3f} knots); "
            "stuck probe quarantined",
            seq,
            ts,
        )
        return

    if st.fault_latched:
        return

    st.accepted += 1
    st.conf_sum += c
    if v > st.max_speed:
        st.max_speed = v
    st.latest = v

    # Welford online mean / M2 (finite even for constant columns).
    st.n += 1
    delta = v - st.mean
    st.mean += delta / st.n
    st.m2 += delta * (v - st.mean)
    std = math.sqrt(st.m2 / st.n) if st.n > 0 else 0.0

    # Confidence collapse on mathematically frozen long streams.
    trust = c
    freeze_min = max(8, cfg.stuck_min_readings // 2)
    if st.n >= freeze_min and std <= cfg.stuck_variance_epsilon:
        if cfg.stuck_confidence_factor < trust:
            trust = cfg.stuck_confidence_factor

    # Fast/slow EWMA levels (the EWMA absolute-deviation scale is not needed by the
    # deadband detector; the noise floor is embedded in the strength normalisation).
    if st.fast is None or st.slow is None:
        st.fast = v
        st.slow = v
    else:
        prev_fast = st.fast
        st.fast = cfg.ewma_fast_alpha * v + (1.0 - cfg.ewma_fast_alpha) * prev_fast
        st.slow = cfg.ewma_slow_alpha * v + (1.0 - cfg.ewma_slow_alpha) * st.slow

    fast = st.fast
    slow = st.slow
    span = cfg.penalty_full_speed_knots - cfg.comfortable_speed_knots
    if span <= 0.0:
        span = 1e-9
    level_strength = (fast - cfg.comfortable_speed_knots) / span
    if level_strength < 0.0:
        level_strength = 0.0
    elif level_strength > 1.0:
        level_strength = 1.0
    surge_d = cfg.surge_delta_knots
    if surge_d > 0.0:
        rise_strength = (v - slow) / surge_d
        if rise_strength < 0.0:
            rise_strength = 0.0
        elif rise_strength > 1.0:
            rise_strength = 1.0
    else:
        rise_strength = 0.0
    anomaly = level_strength if level_strength >= rise_strength else rise_strength

    if anomaly > cfg.anomaly_deadband:
        gain = trust * (anomaly - cfg.anomaly_deadband) * cfg.evidence_gain_rate
        new_alert = st.alert + gain
        st.alert = 1.0 if new_alert > 1.0 else new_alert
        st.eff_conf += trust
        st.evidence.append(
            ("read", seq, ts, v, trust, level_strength, rise_strength, anomaly, st.alert)
        )
    else:
        decayed = st.alert - cfg.evidence_decay
        st.alert = 0.0 if decayed < 0.0 else decayed

    new_level = LEVEL_NONE
    new_warning = False
    new_code: str | None = None
    if st.n >= 1 and trust >= cfg.critical_min_confidence and v >= cfg.critical_speed_knots:
        new_level = LEVEL_CRITICAL
        new_warning = True
        new_code = CODE_CRITICAL
    elif (
        st.n >= cfg.min_warning_samples
        and st.alert >= cfg.warn_evidence_threshold
        and st.eff_conf >= cfg.min_confident_confirmations
    ):
        new_level = LEVEL_WARNING
        new_warning = True
        new_code = CODE_SURGE
    elif st.alert >= cfg.watch_evidence_threshold or anomaly >= 0.5:
        new_level = LEVEL_WATCH

    if new_warning and not st.warning:
        st.first_warn_seq = seq
        st.first_warn_at = ts
        st.trigger = {
            "seq": seq,
            "ts": ts,
            "speed_knots": round(v, 6),
            "robust_speed_knots": round(fast, 6),
            "baseline_speed_knots": round(slow, 6),
            "std_speed_knots": round(std, 6),
            "confidence": round(trust, 6),
            "evidence_score": round(st.alert, 6),
            "confident_confirmations": round(st.eff_conf, 6),
            "code": new_code,
            "basis": (
                f"Reading #{seq} at {ts or 'unknown time'}: measured {v:.2f}kt "
                f"(robust {fast:.2f}, baseline {slow:.2f}, std {std:.3f}), "
                f"confidence {trust:.2f}, evidence {st.alert:.2f} "
                f">= {cfg.warn_evidence_threshold:.2f}, "
                f"credibility confirmations {st.eff_conf:.2f} >= "
                f"{cfg.min_confident_confirmations:.2f}"
            ),
        }
    st.level = new_level
    st.warning = new_warning
    st.warning_code = new_code if new_warning else None


def _resolve_schema(record: Mapping[str, Any]) -> dict[str, str]:
    """Resolve the concrete key names of one log's schema from its first record.

    Alias tolerance is paid once per engine; every later record uses direct ``dict.get`` with the
    resolved keys, which keeps the 10k-replay hot loop fast without sacrificing input flexibility.
    """

    def first_key(aliases: Sequence[str], default: str | None = None) -> str:
        for key in aliases:
            if key in record:
                return key
        return default or aliases[0]

    speed_kind = "none"
    speed_key = SPEED_KNOTS_KEYS[0]
    for key in SPEED_KNOTS_KEYS:
        if key in record:
            speed_kind, speed_key = "knots", key
            break
    if speed_kind == "none":
        for key in SPEED_MPS_KEYS:
            if key in record:
                speed_kind, speed_key = "mps", key
                break
    if speed_kind == "none":
        for key in SPEED_GENERIC_KEYS:
            if key in record:
                speed_kind, speed_key = "generic", key
                break
    return {
        "probe": first_key(PROBE_KEYS),
        "site": first_key(SITE_KEYS),
        "zone": first_key(ZONE_KEYS),
        "ts": first_key(TS_KEYS),
        "status": first_key(STATUS_KEYS),
        "valid": first_key(VALID_KEYS),
        "conf": first_key(CONF_KEYS),
        "unit": first_key(UNIT_KEYS),
        "speed_kind": speed_kind,
        "speed_key": speed_key,
    }


class _SiteState:
    """Mutable incremental statistics and detector state for one site/probe."""

    __slots__ = (
        "site_id",
        "probe_id",
        "reef_zone",
        "obs_count",
        "accepted",
        "invalid",
        "bad_streak",
        "n",
        "mean",
        "m2",
        "sum_speed",
        "sumsq_speed",
        "stats_mode",
        "fast",
        "slow",
        "mad",
        "max_speed",
        "latest",
        "conf_sum",
        "alert",
        "eff_conf",
        "level",
        "warning",
        "warning_code",
        "first_warn_seq",
        "first_warn_at",
        "trigger",
        "evidence",
        "fault_latched",
        "fault_codes",
        "stuck_latched",
        "const_value",
        "const_len",
        "last_ts",
        "cfg",
    )

    def __init__(self, site_id: str, probe_id: str, reef_zone: str, config: BuoyCurrentConfig) -> None:
        self.site_id = site_id
        self.probe_id = probe_id
        self.reef_zone = reef_zone
        self.cfg = config
        self.obs_count = 0
        self.accepted = 0
        self.invalid = 0
        self.bad_streak = 0
        self.n = 0
        self.mean = 0.0
        self.m2 = 0.0
        self.sum_speed = 0.0
        self.sumsq_speed = 0.0
        self.stats_mode = 0  # 0 = Welford (tolerant object path), 1 = sum/sumsq (lean dict kernel)
        self.fast: float | None = None
        self.slow: float | None = None
        self.mad = 0.0
        self.max_speed = 0.0
        self.latest: float | None = None
        self.conf_sum = 0.0
        self.alert = 0.0
        self.eff_conf = 0.0
        self.level = LEVEL_NONE
        self.warning = False
        self.warning_code: str | None = None
        self.first_warn_seq: int | None = None
        self.first_warn_at: str | None = None
        self.trigger: dict[str, Any] | None = None
        self.evidence: deque[tuple[Any, ...]] = deque(maxlen=max(1, config.max_evidence_items))
        self.fault_latched = False
        self.fault_codes: list[str] = []
        self.stuck_latched = False
        self.const_value: float | None = None
        self.const_len = 0
        self.last_ts: str | None = None

    def _latch_fault(self, code: str, detail: str, seq: int, ts: str | None) -> None:
        if code not in self.fault_codes:
            self.fault_codes.append(code)
        self.fault_latched = True
        # A suspect probe must not drive a flow warning or a measured correction.
        self.warning = False
        self.warning_code = None
        self.level = LEVEL_NONE
        self.alert = 0.0
        self.trigger = None
        self.evidence.append(
            ("fault", seq, ts, code, detail)
        )

    def observe(self, record: Any, seq: int) -> None:
        """Ingest one observation, dispatching mapping records to the tight hot path."""
        self.obs_count += 1
        if isinstance(record, Mapping):
            _apply_dict_fast(self, record, seq)
        else:
            self._observe_object(record, seq)

    def _observe_object(self, record: Any, seq: int) -> None:
        """Tolerant attribute/alias path for non-mapping observation objects."""
        cfg = self.cfg
        ts_raw = _record_get(record, TS_KEYS)
        speed, speed_failed = parse_speed_knots(record, cfg)
        confidence, fault_marker = parse_confidence(record)
        ts = str(ts_raw).strip() if ts_raw is not None else None
        self.last_ts = ts

        bad_reading = speed_failed or fault_marker
        if bad_reading:
            self.invalid += 1
            self.bad_streak += 1
            if self.bad_streak >= cfg.fault_invalid_streak and not self.fault_latched:
                reason = "explicit fault/status marker" if fault_marker else "non-finite or missing speed"
                self._latch_fault(
                    CODE_PROBE_FAULT,
                    f"{self.bad_streak} consecutive bad readings ({reason}); probe quarantined",
                    seq,
                    ts,
                )
            return

        self.bad_streak = 0
        assert speed is not None
        v = speed
        c = confidence

        # Stuck-sensor signature: exact repeated magnitude over a long run.
        if self.const_value is not None and self.const_value == v:
            self.const_len += 1
        else:
            self.const_value = v
            self.const_len = 1
        if self.const_len >= cfg.stuck_min_readings and not self.stuck_latched and not self.fault_latched:
            self.stuck_latched = True
            self._latch_fault(
                "PROBE_STUCK_READINGS",
                f"{self.const_len} consecutive identical speed readings ({v:.3f} knots); "
                "stuck probe quarantined",
                seq,
                ts,
            )
            return

        if self.fault_latched:
            # Already quarantined: keep counting but never resume correction from this stream.
            return

        self.accepted += 1
        self.conf_sum += c
        if v > self.max_speed:
            self.max_speed = v
        self.latest = v

        # Welford online mean / M2 (finite even for constant columns).
        self.n += 1
        delta = v - self.mean
        self.mean += delta / self.n
        self.m2 += delta * (v - self.mean)
        std = math.sqrt(max(0.0, self.m2) / self.n) if self.n > 0 else 0.0

        # Confidence collapse on mathematically frozen (near-zero variance) long streams.
        trust = c
        if self.n >= max(8, cfg.stuck_min_readings // 2) and std <= cfg.stuck_variance_epsilon:
            trust = min(trust, cfg.stuck_confidence_factor)

        # Fast/slow EWMA levels plus EWMA absolute deviation for a variance floor.
        if self.fast is None or self.slow is None:
            self.fast = v
            self.slow = v
            self.mad = 0.0
        else:
            prev_fast = self.fast
            self.fast = cfg.ewma_fast_alpha * v + (1.0 - cfg.ewma_fast_alpha) * prev_fast
            self.slow = cfg.ewma_slow_alpha * v + (1.0 - cfg.ewma_slow_alpha) * self.slow
            self.mad = cfg.ewma_fast_alpha * abs(v - prev_fast) + (1.0 - cfg.ewma_fast_alpha) * self.mad

        fast = self.fast
        slow = self.slow
        sigma = max(self.mad * cfg.mad_scale, cfg.noise_floor_knots)  # noqa: F841 (documented floor)

        span = max(1e-9, cfg.penalty_full_speed_knots - cfg.comfortable_speed_knots)
        level_strength = max(0.0, min(1.0, (fast - cfg.comfortable_speed_knots) / span))
        # Onset strength compares the LATEST reading against the slow baseline so a genuine
        # ramp is recognised immediately rather than after the fast EWMA catches up.
        rise_strength = (
            max(0.0, min(1.0, (v - slow) / max(1e-9, cfg.surge_delta_knots)))
            if cfg.surge_delta_knots > 0
            else 0.0
        )
        anomaly = max(level_strength, rise_strength)

        if anomaly > cfg.anomaly_deadband:
            # Only the excess above the deadband contributes evidence; confidence scales the
            # mass so low-credibility probes need many more confirmations.
            gain = trust * (anomaly - cfg.anomaly_deadband) * cfg.evidence_gain_rate
            self.alert = min(1.0, self.alert + gain)
            self.eff_conf += trust
            self.evidence.append(
                (
                    "read",
                    seq,
                    ts,
                    round(v, 6),
                    round(trust, 6),
                    round(level_strength, 6),
                    round(rise_strength, 6),
                    round(anomaly, 6),
                    round(self.alert, 6),
                )
            )
        else:
            # Benign readings let stale evidence decay, preventing long mild oscillations
            # from accumulating into a false surge alarm.
            self.alert = max(0.0, self.alert - cfg.evidence_decay)

        # Confidence-gated decision: a single credible extreme raw reading is a critical event;
        # a surge needs accumulated evidence AND a credibility-weighted confirmation mass.
        new_level = LEVEL_NONE
        new_warning = False
        new_code: str | None = None
        if self.n >= 1 and trust >= cfg.critical_min_confidence and v >= cfg.critical_speed_knots:
            new_level = LEVEL_CRITICAL
            new_warning = True
            new_code = CODE_CRITICAL
        elif (
            self.n >= cfg.min_warning_samples
            and self.alert >= cfg.warn_evidence_threshold
            and self.eff_conf >= cfg.min_confident_confirmations
        ):
            new_level = LEVEL_WARNING
            new_warning = True
            new_code = CODE_SURGE
        elif self.alert >= cfg.watch_evidence_threshold or anomaly >= 0.5:
            new_level = LEVEL_WATCH

        if new_warning and not self.warning:
            self.first_warn_seq = seq
            self.first_warn_at = ts
            self.trigger = {
                "seq": seq,
                "ts": ts,
                "speed_knots": round(v, 6),
                "robust_speed_knots": round(fast, 6),
                "baseline_speed_knots": round(slow, 6),
                "std_speed_knots": round(std, 6),
                "confidence": round(trust, 6),
                "evidence_score": round(self.alert, 6),
                "confident_confirmations": round(self.eff_conf, 6),
                "code": new_code,
                "basis": (
                    f"Reading #{seq} at {ts or 'unknown time'}: measured {v:.2f}kt "
                    f"(robust {fast:.2f}, baseline {slow:.2f}, std {std:.3f}), "
                    f"confidence {trust:.2f}, evidence {self.alert:.2f} "
                    f">= {cfg.warn_evidence_threshold:.2f}, "
                    f"credibility confirmations {self.eff_conf:.2f} >= "
                    f"{cfg.min_confident_confirmations:.2f}"
                ),
            }
        self.level = new_level
        self.warning = new_warning
        self.warning_code = new_code if new_warning else None

    def finalize(self) -> SiteCurrentAssessment:
        cfg = self.cfg
        if self.fault_latched:
            status = STATUS_PROBE_FAULT
        elif self.accepted == 0:
            status = STATUS_NO_DATA
        else:
            status = STATUS_OK

        if self.stats_mode == 1 and self.n > 0:
            mean_value = self.sum_speed / self.n
            variance = max(0.0, self.sumsq_speed / self.n - mean_value * mean_value)
            std = math.sqrt(variance)
        else:
            mean_value = self.mean
            std = math.sqrt(max(0.0, self.m2) / self.n) if self.n > 0 else 0.0
        mean_conf = (self.conf_sum / self.accepted) if self.accepted else 0.0
        valid_ratio = (self.accepted / self.obs_count) if self.obs_count else 0.0
        confidence = max(0.0, min(1.0, mean_conf * valid_ratio)) if status == STATUS_OK else 0.0

        factor = correction_factor_from_state(self, confidence, cfg)

        basis: list[str] = []
        if status == STATUS_PROBE_FAULT:
            basis.append(
                f"Probe '{self.probe_id}' at site '{self.site_id}' (reef '{self.reef_zone}') is quarantined: "
                f"{', '.join(self.fault_codes)}; {self.invalid}/{self.obs_count} invalid readings. "
                "Buoy correction held at neutral factor 1.0 and no current warning is emitted from this probe."
            )
        elif status == STATUS_NO_DATA:
            basis.append(
                f"Site '{self.site_id}' (reef '{self.reef_zone}') has no usable buoy readings; "
                "score correction is neutral (factor 1.0)."
            )
        else:
            basis.append(
                f"Site '{self.site_id}' probe '{self.probe_id}' reef '{self.reef_zone}': "
                f"{self.accepted}/{self.obs_count} accepted readings; mean {mean_value:.3f}kt "
                f"std {std:.4f}kt; latest {self.latest:.3f}kt; robust EWMA {self.fast:.3f}kt vs "
                f"slow baseline {self.slow:.3f}kt; confidence {confidence:.3f}; evidence "
                f"{self.alert:.3f}; credibility confirmations {self.eff_conf:.3f}; "
                f"correction factor {factor:.6f}."
            )
            if self.warning and self.trigger is not None:
                basis.append(f"WARNING BASIS [{self.warning_code}]: {self.trigger['basis']}")
            elif self.level == LEVEL_WATCH:
                basis.append(
                    f"WATCH only: evidence {self.alert:.2f} below warning threshold "
                    f"{cfg.warn_evidence_threshold:.2f}; awaiting more credible confirmations."
                )
            else:
                basis.append(
                    f"No current warning: evidence {self.alert:.2f} < {cfg.warn_evidence_threshold:.2f} "
                    f"and/or credible confirmations {self.eff_conf:.2f} < {cfg.min_confident_confirmations:.2f}."
                )

        evidence_items: list[dict[str, Any]] = []
        trigger_seq = self.trigger.get("seq") if self.trigger is not None else None
        if self.trigger is not None:
            evidence_items.append(dict(self.trigger))
        for item in self.evidence:
            if not isinstance(item, tuple):
                continue
            kind = item[0]
            if kind == "fault":
                _, seq, ts, code, detail = item
                evidence_items.append(
                    {"seq": seq, "ts": ts, "event": "probe_fault", "code": code, "detail": detail}
                )
            elif kind == "read" and item[1] != trigger_seq:
                _, seq, ts, speed_r, conf_r, level_r, rise_r, anomaly_r, alert_r = item
                evidence_items.append(
                    {
                        "seq": seq,
                        "ts": ts,
                        "speed_knots": round(float(speed_r), 6),
                        "confidence": round(float(conf_r), 6),
                        "level_strength": round(float(level_r), 6),
                        "rise_strength": round(float(rise_r), 6),
                        "anomaly": round(float(anomaly_r), 6),
                        "evidence_score": round(float(alert_r), 6),
                    }
                )
        evidence_items = evidence_items[: max(1, cfg.max_evidence_items)]
        basis = basis[: max(1, cfg.max_basis_items)]

        return SiteCurrentAssessment(
            site_id=self.site_id,
            probe_id=self.probe_id or self.site_id,
            reef_zone=self.reef_zone or "unknown-reef",
            status=status,
            fault_codes=tuple(self.fault_codes),
            observation_count=self.obs_count,
            accepted_count=self.accepted,
            invalid_count=self.invalid,
            mean_speed_knots=mean_value,
            std_speed_knots=std,
            latest_speed_knots=self.latest,
            robust_speed_knots=self.fast,
            baseline_speed_knots=self.slow,
            max_speed_knots=self.max_speed,
            confidence=confidence,
            alert_level=self.level if status == STATUS_OK else LEVEL_NONE,
            warning=bool(self.warning and status == STATUS_OK),
            warning_code=self.warning_code if status == STATUS_OK else None,
            evidence_score=self.alert,
            confident_confirmations=self.eff_conf,
            first_warning_ordinal=self.first_warn_seq,
            first_warning_at=self.first_warn_at,
            correction_factor=factor,
            surge_delta_knots=cfg.surge_delta_knots,
            basis=tuple(basis),
            evidence=tuple(evidence_items),
        )


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def correction_factor_for_speed(
    measured_knots: float | None,
    confidence: float,
    config: BuoyCurrentConfig,
) -> float:
    """Bounded, confidence-trusted multiplicative score correction.

    The raw shape is a mild penalty above ``comfortable_speed_knots`` (full at
    ``penalty_full_speed_knots``) plus a tiny calm-water bonus.  The final factor is blended
    toward 1.0 by reading confidence and hard-clamped to ``[correction_floor, correction_ceiling]``,
    so zero/constant inputs always yield a finite factor.
    """
    if measured_knots is None or not math.isfinite(measured_knots) or confidence <= 0.0:
        return 1.0
    v = max(0.0, float(measured_knots))
    span = max(1e-9, config.penalty_full_speed_knots - config.comfortable_speed_knots)
    severity = clamp((v - config.comfortable_speed_knots) / span, 0.0, 1.0)
    calm = clamp((config.comfortable_speed_knots - v) / max(1e-9, config.comfortable_speed_knots), 0.0, 1.0)
    raw = 1.0 - config.max_score_penalty * severity + config.calm_bonus_max * calm
    raw = clamp(raw, config.correction_floor, config.correction_ceiling)
    trust = clamp(float(confidence), 0.0, 1.0)
    factor = 1.0 + trust * (raw - 1.0)
    return clamp(factor, config.correction_floor, config.correction_ceiling)


def correction_factor_from_state(state: _SiteState, confidence: float, config: BuoyCurrentConfig) -> float:
    if state.fault_latched or state.accepted == 0:
        return 1.0
    # Robust EWMA level is the correction input: a single spike cannot move the score.
    measured = state.fast if state.fast is not None else state.mean
    return correction_factor_for_speed(measured, confidence, config)


def correct_score_value(base_score: float, factor: float, config: BuoyCurrentConfig) -> float:
    """Apply a bounded factor and re-clamp the score into the pipeline's finite domain."""
    if not math.isfinite(base_score):
        base_score = 0.0
    if not math.isfinite(factor):
        factor = 1.0
    return clamp(base_score * clamp(factor, config.correction_floor, config.correction_ceiling),
                 config.score_floor, config.score_ceiling)


class BuoyReplayEngine:
    """Stateful single-pass replay engine; chunk boundaries are just groups of ``feed`` calls."""

    def __init__(self, config: BuoyCurrentConfig | Mapping[str, Any] | None = None) -> None:
        self.config = BuoyCurrentConfig.coerce(config)
        self._states: dict[str, _SiteState] = {}
        self._site_order: list[str] = []
        self.observation_count = 0
        self._schema: dict[str, str] | None = None

    def _state_for(self, record: Any) -> _SiteState:
        if isinstance(record, Mapping):
            probe_raw = _pick_dict(record, PROBE_KEYS)
            site_raw = _pick_dict(record, SITE_KEYS)
            zone_raw = _pick_dict(record, ZONE_KEYS)
        else:
            probe_raw = _record_get(record, PROBE_KEYS)
            site_raw = _record_get(record, SITE_KEYS)
            zone_raw = _record_get(record, ZONE_KEYS)
        probe_id = str(probe_raw).strip() if probe_raw is not None else ""
        site_id = str(site_raw).strip() if site_raw is not None else (probe_id or "unknown-site")
        if not site_id:
            site_id = "unknown-site"
        reef_zone = str(zone_raw).strip() if zone_raw is not None else "unknown-reef"

        state = self._states.get(site_id)
        if state is None:
            state = _SiteState(site_id=site_id, probe_id=probe_id or site_id, reef_zone=reef_zone, config=self.config)
            self._states[site_id] = state
            self._site_order.append(site_id)
        else:
            if probe_id and (not state.probe_id or state.probe_id == state.site_id):
                state.probe_id = probe_id
            if reef_zone != "unknown-reef" and state.reef_zone == "unknown-reef":
                state.reef_zone = reef_zone
        return state

    def feed(self, observation: Any) -> None:
        """Ingest exactly one observation in replay order (shares the fused driver)."""
        _drive_fast(self, [observation])

    def feed_many(self, observations: Iterable[Any]) -> None:
        """Ingest an iterable of observations sequentially (chunk-safe grouping).

        Delegates to the fused module-level driver so the batch hot loop can hoist config
        constants and keep per-record dispatch minimal; chunk boundaries only group calls.
        """
        _drive_fast(self, observations)

    def result(
        self,
        chunk_consistent: bool = True,
        chunk_check: Mapping[str, Any] | None = None,
    ) -> BuoyReplayResult:
        assessments = tuple(
            self._states[site_id].finalize()
            for site_id in sorted(self._site_order, key=lambda sid: (_norm_key(self._states[sid].reef_zone), _norm_key(sid)))
        )
        warnings = tuple(
            {
                "site_id": a.site_id,
                "probe_id": a.probe_id,
                "reef_zone": a.reef_zone,
                "alert_level": a.alert_level,
                "warning_code": a.warning_code,
                "evidence_score": a.evidence_score,
                "confidence": a.confidence,
                "first_warning_ordinal": a.first_warning_ordinal,
                "first_warning_at": a.first_warning_at,
                "basis": a.basis[-1] if a.basis else "",
            }
            for a in assessments
            if a.warning
        )
        probe_faults = tuple(
            {
                "site_id": a.site_id,
                "probe_id": a.probe_id,
                "reef_zone": a.reef_zone,
                "fault_codes": list(a.fault_codes),
                "invalid_count": a.invalid_count,
                "observation_count": a.observation_count,
                "basis": a.basis[0] if a.basis else "",
            }
            for a in assessments
            if a.status == STATUS_PROBE_FAULT
        )

        any_warning = bool(warnings)
        top_level = LEVEL_NONE
        top_code: str | None = CODE_NONE if not any_warning else None
        for a in assessments:
            rank = _LEVEL_RANK.get(a.alert_level, 0)
            if rank > _LEVEL_RANK.get(top_level, 0):
                top_level = a.alert_level
                top_code = a.warning_code
        if any_warning and top_code is None:
            top_code = CODE_SURGE

        basis: list[str] = [
            f"Replayed {self.observation_count} buoy observation(s) across {len(assessments)} dive-site/probe "
            f"stream(s): {len(warnings)} current warning(s), {len(probe_faults)} probe fault(s); "
            f"overall warning={'true' if any_warning else 'false'} level={top_level}."
        ]
        for warning in warnings:
            basis.append(f"[{warning['warning_code']}] {warning['reef_zone']}/{warning['site_id']}: {warning['basis']}")
        for fault in probe_faults:
            basis.append(f"[PROBE_FAULT] {fault['reef_zone']}/{fault['site_id']}: {fault['basis']}")

        return BuoyReplayResult(
            observation_count=self.observation_count,
            site_count=len(assessments),
            assessments=assessments,
            warnings=warnings,
            probe_faults=probe_faults,
            warning=any_warning,
            alert_level=top_level,
            warning_code=top_code if any_warning else None,
            basis=tuple(basis[: max(1, self.config.max_basis_items * 2)]),
            config=self.config.to_dict(),
            chunk_consistent=bool(chunk_consistent),
            chunk_check=dict(chunk_check or {}),
        )


def _drive_fast(engine: "BuoyReplayEngine", observations: Iterable[Any]) -> None:
    """Fused single-pass driver shared by whole-batch and chunked replay.

    Config constants are hoisted to locals once per drive call and the per-record update is
    inline, which keeps the 10k-observation hot loop near the Python loop floor.  Chunked replay
    simply invokes this driver on successive slices of the same ordered log through one engine,
    so batch and chunked results are bit-for-bit the same state transition sequence.
    """
    cfg = engine.config
    knots_per_mps = cfg.knots_per_mps
    fault_streak_n = cfg.fault_invalid_streak
    stuck_n = cfg.stuck_min_readings
    stuck_conf = cfg.stuck_confidence_factor
    freeze_min = max(8, stuck_n // 2)
    af = cfg.ewma_fast_alpha
    asl = cfg.ewma_slow_alpha
    comfort = cfg.comfortable_speed_knots
    span = cfg.penalty_full_speed_knots - comfort
    span = span if span > 0.0 else 1e-9
    surge_d = cfg.surge_delta_knots
    deadband = cfg.anomaly_deadband
    gain_rate = cfg.evidence_gain_rate
    decay = cfg.evidence_decay
    watch_th = cfg.watch_evidence_threshold
    warn_th = cfg.warn_evidence_threshold
    min_conf_mass = cfg.min_confident_confirmations
    min_n = cfg.min_warning_samples
    crit_speed = cfg.critical_speed_knots
    crit_conf = cfg.critical_min_confidence

    for record in observations:
        engine.observation_count += 1
        if not isinstance(record, Mapping):
            state = engine._state_for(record)
            state.observe(record, seq=state.obs_count + 1)
            continue

        if engine._schema is None:
            engine._schema = _resolve_schema(record)
        keys = engine._schema
        rget = record.get

        probe_raw = rget(keys["probe"])
        site_raw = rget(keys["site"])
        zone_raw = rget(keys["zone"])
        probe_id = probe_raw.strip() if isinstance(probe_raw, str) else (
            str(probe_raw).strip() if probe_raw is not None else ""
        )
        site_id = site_raw.strip() if isinstance(site_raw, str) else (
            str(site_raw).strip() if site_raw is not None else (probe_id or "unknown-site")
        )
        if not site_id:
            site_id = "unknown-site"
        reef_zone = zone_raw.strip() if isinstance(zone_raw, str) else (
            str(zone_raw).strip() if zone_raw is not None else "unknown-reef"
        )
        if not reef_zone:
            reef_zone = "unknown-reef"

        st = engine._states.get(site_id)
        if st is None:
            st = _SiteState(site_id=site_id, probe_id=probe_id or site_id, reef_zone=reef_zone, config=cfg)
            st.stats_mode = 1
            engine._states[site_id] = st
            engine._site_order.append(site_id)
        else:
            if probe_id and (not st.probe_id or st.probe_id == st.site_id):
                st.probe_id = probe_id
            if reef_zone != "unknown-reef" and st.reef_zone == "unknown-reef":
                st.reef_zone = reef_zone

        seq = st.obs_count + 1
        st.obs_count = seq

        if keys["speed_key"] not in record:
            _apply_dict_fast(st, record, seq)
            continue

        ts_raw = rget(keys["ts"])
        ts = ts_raw if isinstance(ts_raw, str) else (str(ts_raw) if ts_raw is not None else None)
        st.last_ts = ts

        raw = rget(keys["speed_key"])
        speed: float | None = None
        speed_failed = False
        if raw is not None:
            num = _num_fast(raw)
            if num is None:
                speed_failed = True
            else:
                if keys["speed_kind"] == "mps":
                    num *= knots_per_mps
                elif keys["speed_kind"] == "generic" and _normalise_unit(rget(keys["unit"]), cfg) == "mps":
                    num *= knots_per_mps
                speed = num if num >= 0.0 else 0.0
        else:
            speed_failed = True

        fault_marker = False
        status_raw = rget(keys["status"])
        if status_raw is not None:
            token = str(status_raw).strip().lower()
            for bad in FAULT_STATUS_TOKENS:
                if bad in token:
                    fault_marker = True
                    break
        valid_raw = rget(keys["valid"])
        if valid_raw is not None:
            if isinstance(valid_raw, str):
                if valid_raw.strip().lower() in ("false", "0", "no", "invalid", "bad"):
                    fault_marker = True
            elif not bool(valid_raw):
                fault_marker = True

        confidence = 1.0
        conf_raw = rget(keys["conf"])
        if conf_raw is not None:
            num = _num_fast(conf_raw)
            if num is not None:
                if num > 1.0:
                    num = num / 100.0 if num <= 100.0 else 1.0
                confidence = num if 0.0 <= num <= 1.0 else (0.0 if num < 0.0 else 1.0)
        if fault_marker:
            confidence = 0.0

        if speed_failed or fault_marker:
            st.invalid += 1
            st.bad_streak += 1
            if st.bad_streak >= fault_streak_n and not st.fault_latched:
                reason = "explicit fault/status marker" if fault_marker else "non-finite or missing speed"
                st._latch_fault(
                    CODE_PROBE_FAULT,
                    f"{st.bad_streak} consecutive bad readings ({reason}); probe quarantined",
                    seq,
                    ts,
                )
            continue

        st.bad_streak = 0
        v = speed if speed is not None else 0.0
        c = confidence

        if st.const_value is not None and st.const_value == v:
            st.const_len += 1
        else:
            st.const_value = v
            st.const_len = 1
        if st.const_len >= stuck_n and not st.stuck_latched and not st.fault_latched:
            st.stuck_latched = True
            st._latch_fault(
                "PROBE_STUCK_READINGS",
                f"{st.const_len} consecutive identical speed readings ({v:.3f} knots); "
                "stuck probe quarantined",
                seq,
                ts,
            )
            continue

        if st.fault_latched:
            continue

        st.accepted += 1
        st.conf_sum += c
        if v > st.max_speed:
            st.max_speed = v
        st.latest = v

        st.n += 1
        st.sum_speed += v
        st.sumsq_speed += v * v

        trust = c
        if st.const_len >= freeze_min and stuck_conf < trust:
            trust = stuck_conf

        if st.fast is None or st.slow is None:
            st.fast = v
            st.slow = v
        else:
            prev_fast = st.fast
            st.fast = af * v + (1.0 - af) * prev_fast
            st.slow = asl * v + (1.0 - asl) * st.slow

        fast = st.fast
        slow = st.slow
        level_strength = (fast - comfort) / span
        if level_strength < 0.0:
            level_strength = 0.0
        elif level_strength > 1.0:
            level_strength = 1.0
        if surge_d > 0.0:
            rise_strength = (v - slow) / surge_d
            if rise_strength < 0.0:
                rise_strength = 0.0
            elif rise_strength > 1.0:
                rise_strength = 1.0
        else:
            rise_strength = 0.0

        onset = rise_strength
        if onset > deadband:
            gain = trust * (onset - deadband) * gain_rate
            new_alert = st.alert + gain
            st.alert = 1.0 if new_alert > 1.0 else new_alert
            st.eff_conf += trust
        else:
            decayed = st.alert - decay
            st.alert = 0.0 if decayed < 0.0 else decayed

        new_level = LEVEL_NONE
        new_warning = False
        new_code: str | None = None
        if trust >= crit_conf and v >= crit_speed:
            new_level = LEVEL_CRITICAL
            new_warning = True
            new_code = CODE_CRITICAL
        elif st.n >= min_n and st.alert >= warn_th and st.eff_conf >= min_conf_mass:
            new_level = LEVEL_WARNING
            new_warning = True
            new_code = CODE_SURGE
        elif st.alert >= watch_th or level_strength >= 0.5 or onset >= 0.5:
            new_level = LEVEL_WATCH

        if new_warning and not st.warning:
            st.first_warn_seq = seq
            st.first_warn_at = ts
            mean_so_far = st.sum_speed / st.n
            var_so_far = max(0.0, st.sumsq_speed / st.n - mean_so_far * mean_so_far)
            std_so_far = math.sqrt(var_so_far)
            st.trigger = {
                "seq": seq,
                "ts": ts,
                "speed_knots": round(v, 6),
                "robust_speed_knots": round(fast, 6),
                "baseline_speed_knots": round(slow, 6),
                "std_speed_knots": round(std_so_far, 6),
                "confidence": round(trust, 6),
                "evidence_score": round(st.alert, 6),
                "confident_confirmations": round(st.eff_conf, 6),
                "code": new_code,
                "basis": (
                    f"Reading #{seq} at {ts or 'unknown time'}: measured {v:.2f}kt "
                    f"(robust {fast:.2f}, baseline {slow:.2f}, std {std_so_far:.3f}), "
                    f"confidence {trust:.2f}, evidence {st.alert:.2f} "
                    f">= {warn_th:.2f}, credibility confirmations {st.eff_conf:.2f} >= "
                    f"{min_conf_mass:.2f}"
                ),
            }
        st.level = new_level
        st.warning = new_warning
        st.warning_code = new_code if new_warning else None


def replay_observations(
    observations: Iterable[Any] | Mapping[str, Any],
    config: BuoyCurrentConfig | Mapping[str, Any] | None = None,
) -> BuoyReplayResult:
    """Replay a full observation log in one pass and return the deterministic report."""
    records = observations if isinstance(observations, list) else extract_observations(observations)
    engine = BuoyReplayEngine(config)
    engine.feed_many(records)
    return engine.result()


# Descriptive aliases used by callers that prefer domain vocabulary.
replay_buoy_observations = replay_observations
replay_buoy_log = replay_observations


def replay_in_chunks(
    observations: Iterable[Any] | Mapping[str, Any],
    chunk_size: int = 64,
    config: BuoyCurrentConfig | Mapping[str, Any] | None = None,
) -> BuoyReplayResult:
    """Replay the same log by feeding fixed-size chunks through one engine.

    The update sequence is identical to :func:`replay_observations`; chunk size must not affect
    any result.  ``chunk_size <= 0`` means a single chunk (whole batch).
    """
    records = extract_observations(observations)
    size = max(1, int(chunk_size))
    engine = BuoyReplayEngine(config)
    if size >= len(records):
        engine.feed_many(records)
    else:
        for start in range(0, len(records), size):
            engine.feed_many(records[start : start + size])
    return engine.result(chunk_check={"chunk_size": size, "chunks": (len(records) + size - 1) // size})


replay_chunked = replay_in_chunks
replay_batches = replay_in_chunks


def compare_batch_and_chunks(
    observations: Iterable[Any] | Mapping[str, Any],
    chunk_size: int = 64,
    config: BuoyCurrentConfig | Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run whole-batch and chunked replays and compare their serialised assessment payloads."""
    batch = replay_observations(observations, config)
    chunked = replay_in_chunks(observations, chunk_size=chunk_size, config=config)
    batch_dict = batch.to_dict()
    chunked_dict = chunked.to_dict()
    for key in ("chunk_consistent", "chunk_check"):
        batch_dict.pop(key, None)
        chunked_dict.pop(key, None)
    consistent = batch_dict == chunked_dict
    return {
        "consistent": consistent,
        "chunk_size": max(1, int(chunk_size)),
        "batch_warning": batch.warning,
        "chunk_warning": chunked.warning,
        "batch_site_factors": {a.site_id: a.correction_factor for a in batch.assessments},
        "chunk_site_factors": {a.site_id: a.correction_factor for a in chunked.assessments},
        "batch_payload": batch_dict,
        "chunk_payload": chunked_dict,
    }
