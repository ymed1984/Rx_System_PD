"""Linearized transport, loaded PIN bandwidth and first 1 dB input search."""

from collections.abc import Callable
from dataclasses import dataclass
from math import hypot, log10, pi, sqrt
from sys import float_info
from typing import Literal

from scipy.optimize import brentq, minimize_scalar

from oma_ber._validation import require_non_negative, require_positive
from oma_ber.transport import (
    OperatingPoint,
    TransportDomainError,
    TransportPD,
    _calibration_edge,
    _power_ceiling_w,
    operating_point,
)


def _coefficients(
    point: OperatingPoint, pd: TransportPD
) -> tuple[float, float, float, float]:
    """Return A, A+b, dimensionless voltage feedback R*B and RC in seconds."""
    if point.pd != pd:
        raise ValueError("point and pd must describe the same transport parameters.")
    r = pd.conditions.rf_resistance_ohm
    a = point.current_charge_derivative_per_s
    return (
        a,
        a + pd.loss_rate_per_s,
        r * point.current_voltage_derivative_siemens,
        r * pd.conditions.total_capacitance_f,
    )


def small_signal_response_a_per_w(
    frequency_hz: float, point: OperatingPoint, pd: TransportPD
) -> complex:
    """Return complex loaded current response in A/W at frequency_hz in Hz.

    Phase in radians is cmath.phase(response). At 0 Hz this uses the RF
    termination, which can differ from the DC bias path.
    """
    require_non_negative(frequency_hz, "frequency_hz")
    a, rate, feedback, rc = _coefficients(point, pd)
    s = 2j * pi * frequency_hz
    # The independent parallel dark branch loads the junction, but does
    # not inject photocarriers into the transport charge balance.
    k = 1 + pd.conditions.rf_resistance_ohm * pd.conditions.dark_conductance_siemens
    denominator = (s + rate) * (k + s * rc) + feedback * (s + pd.loss_rate_per_s)
    return pd.generation_responsivity_a_per_w * a / denominator


def transport_bandwidth_hz(point: OperatingPoint, pd: TransportPD) -> float:
    """Return loaded half-power bandwidth in Hz relative to the local RF gain at 0 Hz."""
    a, rate, feedback, rc = _coefficients(point, pd)
    # |D(jw)|² = d0² + d2*w² + RC²*w⁴. Rationalize the positive
    # half-power root to avoid subtracting nearly equal terms.
    k = 1 + pd.conditions.rf_resistance_ohm * pd.conditions.dark_conductance_siemens
    d0 = rate * k + feedback * pd.loss_rate_per_s
    d2 = (k + feedback) ** 2 + (rate * rc) ** 2 + 2 * feedback * a * rc
    omega = d0 / sqrt(d2 / 2 + hypot(d2 / 2, d0 * rc))
    return omega / (2 * pi)


def small_signal_compression_db(
    frequency_hz: float, point: OperatingPoint, pd: TransportPD
) -> float:
    """Return RF loss in dB relative to low optical input at the same frequency in Hz."""
    require_positive(frequency_hz, "frequency_hz")
    reference = small_signal_response_a_per_w(frequency_hz, operating_point(0, pd), pd)
    actual = small_signal_response_a_per_w(frequency_hz, point, pd)
    return 20 * log10(abs(reference) / abs(actual))


@dataclass(frozen=True)
class CompressionSearch:
    """First 1 dB optical input in W, or None and the reason for stopping.

    last_valid_power_w records the last evaluated valid input in W, including
    when the physical domain ends before the requested search bound.
    """

    input_power_w: float | None
    last_valid_power_w: float
    status: Literal[
        "reached",
        "not_reached",
        "calibration_limit",
        "power_limit",
        "out_of_range",
        "not_converged",
    ]
    detail: str | None = None


def _first_1db(
    compression: Callable[[float], float], stop: CompressionSearch
) -> CompressionSearch:
    """Scan from 0 W, refining a rising crossing or an interior tangent."""
    left, left_db, prev, prev_db = 0.0, 0.0, 0.0, 0.0
    # Quadratic spacing puts additional probes near the low-input reference.
    segments = 128
    limit = stop.last_valid_power_w
    boundary = None
    high = limit
    index = 1
    try:
        while index <= segments:
            if boundary is None:
                power = limit * (index / segments) ** 2
            else:
                # A crossing can lie between the last sample and the
                # physical boundary. Bisect until no valid gap remains.
                power = prev + (high - prev) / 2
                if power == prev or power == high:
                    return CompressionSearch(None, prev, "out_of_range", boundary)
            try:
                db = compression(power)
            except TransportDomainError as exc:
                boundary, high = str(exc), power
                continue

            if db >= 1 - 1e-12:
                root = _refine_1db(compression, prev, power, db)
                return CompressionSearch(root, root, "reached")
            if prev_db > max(left_db, db):
                peak = minimize_scalar(
                    lambda x: -compression(left + x * (power - left)),
                    bounds=(0, 1),
                    method="bounded",
                    options={"xatol": 1e-12},
                )
                if not peak.success:
                    raise RuntimeError("Could not resolve the compression maximum.")
                if -peak.fun >= 1 - 1e-12:
                    top = left + peak.x * (power - left)
                    root = _refine_1db(compression, left, top, -peak.fun)
                    return CompressionSearch(root, root, "reached")
            left, left_db, prev, prev_db = prev, prev_db, power, db
            if boundary is None:
                index += 1
    except RuntimeError as exc:
        return CompressionSearch(None, prev, "not_converged", str(exc))
    return stop


def _refine_1db(
    compression: Callable[[float], float], left: float, right: float, right_db: float
) -> float:
    """Refine the first crossing between two optical inputs in W."""
    if abs(right_db - 1) <= 1e-12:
        return right
    return brentq(
        lambda p: compression(p) - 1, left, right, xtol=float_info.min, rtol=1e-12
    )


def find_transport_1db(
    pd: TransportPD,
    *,
    max_power_w: float,
    frequency_hz: float | None = None,
    calibration_limit_w: float | None = None,
    power_limit_w: float | None = None,
) -> CompressionSearch:
    """Find the first 1 dB optical input from zero through max_power_w in W.

    Omit frequency_hz for static DC compression. Positive frequency in Hz
    selects small-signal RF at average optical input in W. Optional limits
    are the calibrated input range and the device rating, both in W.
    """
    require_positive(max_power_w, "max_power_w")
    if frequency_hz is not None:
        require_positive(frequency_hz, "frequency_hz")
    stop = CompressionSearch(None, max_power_w, "not_reached")
    if calibration_limit_w is not None:
        require_positive(calibration_limit_w, "calibration_limit_w")
        if calibration_limit_w <= stop.last_valid_power_w:
            stop = CompressionSearch(None, calibration_limit_w, "calibration_limit")
    if _calibration_edge(pd):
        ceiling = _power_ceiling_w(pd)
        if ceiling is not None and ceiling <= stop.last_valid_power_w:
            stop = CompressionSearch(None, ceiling, "calibration_limit")
    if power_limit_w is not None:
        require_positive(power_limit_w, "power_limit_w")
        if power_limit_w <= stop.last_valid_power_w:
            stop = CompressionSearch(None, power_limit_w, "power_limit")

    def compression(power_w: float) -> float:
        point = operating_point(power_w, pd)
        if frequency_hz is None:
            return point.dc_compression_db
        return small_signal_compression_db(frequency_hz, point, pd)

    return _first_1db(compression, stop)
