"""Top-level OMA-to-BER calculations and OMA sweeps."""

from collections.abc import Callable
from dataclasses import dataclass
from math import ceil, isclose, log10
from typing import Any, Literal

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from oma_ber._validation import require_finite
from oma_ber.bandwidth import (
    _validate_bandwidth_inputs,
    effective_bandwidth_hz,
    nrz_bandwidth_gain,
)
from oma_ber.ber import ber_from_gaussian_levels
from oma_ber.modulation import nrz_levels_from_oma_er
from oma_ber.noise import total_noise_rms_a
from oma_ber.photodiode import Photodiode
from oma_ber.receiver import Receiver
from oma_ber.saturation import (
    _modulation_gain,
    _oma_power_limit,
    input_power_margins_db,
    photocurrent_a,
)
from oma_ber.units import dbm_to_watt, watt_to_dbm


def calculate_ber_from_oma(
    oma_dbm: float,
    er_db: float,
    pd: Photodiode,
    rx: Receiver,
    optimize_threshold: bool = True,
) -> dict[str, Any]:
    """Calculate NRZ/OOK BER from OMA in dBm and ER in dB.

    The returned optical powers are in W, currents and RMS noise values are in A,
    and threshold_a is the receiver decision threshold in A.
    The default minimizes BER between the two means. Set optimize_threshold
    to False for the midpoint. Very small BER values can underflow to zero.
    Optical margins and modulation current compression are in dB. Optical
    ratings are reported without clipping the signal or changing the BER.

    i0_a, i1_a and delta_i_a describe DC photocurrent. With symbol_rate_baud
    set, the decision levels mu0_a and mu1_a are closer together by the
    one-pole amplitude gain at half the baud rate. effective_delta_i_a
    is their separation in A. The PD bandwidth is in Hz and its signal
    penalty in dB uses 20 log10 of the current amplitude ratio.
    """
    require_finite(oma_dbm, "oma_dbm")
    try:
        oma_w = dbm_to_watt(float(oma_dbm))
    except OverflowError as exc:
        raise ValueError("oma_dbm exceeds the representable power range.") from exc
    levels = nrz_levels_from_oma_er(oma_w=oma_w, er_db=er_db)

    _validate_bandwidth_inputs(pd, rx)
    bandwidth_hz = pd.bandwidth_3db_hz
    bandwidth_gain = 1.0
    if rx.symbol_rate_baud is not None:
        bandwidth_hz = effective_bandwidth_hz(levels.pavg_w, pd)
        bandwidth_gain = nrz_bandwidth_gain(bandwidth_hz, rx.symbol_rate_baud)

    i0_a = photocurrent_a(levels.p0_w, pd)
    i1_a = photocurrent_a(levels.p1_w, pd)

    sigma0_a = total_noise_rms_a(
        optical_power_w=levels.p0_w,
        photocurrent_a=i0_a,
        pd=pd,
        rx=rx,
    )
    sigma1_a = total_noise_rms_a(
        optical_power_w=levels.p1_w,
        photocurrent_a=i1_a,
        pd=pd,
        rx=rx,
    )
    if pd.saturation_model == "linear":
        delta_i_a = i1_a - i0_a
        compression_db = 0.0
    else:
        gain = _modulation_gain(levels, pd)
        delta_i_a = pd.responsivity_a_per_w * oma_w * gain
        compression_db = -20 * log10(gain) if gain else float("inf")

    # Only the modulation current is attenuated. Preserve the mean and use
    # the DC photocurrents above for shot noise and the static slope for RIN.
    effective_delta_a = delta_i_a * bandwidth_gain
    inward_a = (delta_i_a - effective_delta_a) / 2
    mu0_a = i0_a + inward_a
    # Reconstruct the upper decision level in the same coordinates as
    # the threshold so rounding cannot put the threshold above mu1_a.
    mu1_a = i1_a if rx.symbol_rate_baud is None else mu0_a + effective_delta_a
    # In deep compression both means can round to the same float. Solve
    # relative to the low level, preserving the original linear path.
    translated = pd.saturation_model == "static_1db" or rx.symbol_rate_baud is not None
    offset_a = mu0_a if translated else 0.0
    if effective_delta_a == 0 and translated:
        ber_result = {"threshold_a": 0.0, "q_rx": 0.0, "ber": 0.5, "ber_from_q": 0.5}
    else:
        ber_result = ber_from_gaussian_levels(
            mu0_a=0.0 if translated else mu0_a,
            mu1_a=effective_delta_a if translated else mu1_a,
            sigma0_a=sigma0_a,
            sigma1_a=sigma1_a,
            optimize_threshold=optimize_threshold,
        )

    return {
        "oma_dbm": oma_dbm,
        "oma_w": oma_w,
        "er_db": er_db,
        "p0_w": levels.p0_w,
        "p1_w": levels.p1_w,
        "pavg_w": levels.pavg_w,
        "i0_a": i0_a,
        "i1_a": i1_a,
        "delta_i_a": delta_i_a,
        "effective_bandwidth_hz": bandwidth_hz,
        "bandwidth_gain": bandwidth_gain,
        "bandwidth_penalty_db": -20 * log10(bandwidth_gain)
        if bandwidth_gain
        else float("inf"),
        "effective_delta_i_a": effective_delta_a,
        "mu0_a": mu0_a,
        "mu1_a": mu1_a,
        "sigma0_a": sigma0_a,
        "sigma1_a": sigma1_a,
        "modulation_compression_db": compression_db,
        **input_power_margins_db(levels, pd),
        "threshold_a": ber_result["threshold_a"] + offset_a,
        "q_rx": ber_result["q_rx"],
        "ber": ber_result["ber"],
        "ber_from_q": ber_result["ber_from_q"],
    }


def sweep_oma(
    oma_dbm_values: np.ndarray,
    er_db: float,
    pd: Photodiode,
    rx: Receiver,
) -> list[dict[str, Any]]:
    """Calculate BER results for an array of OMA values in dBm."""
    _validate_bandwidth_inputs(pd, rx)
    require_finite(oma_dbm_values, "oma_dbm_values")
    require_finite(er_db, "er_db")
    return [
        calculate_ber_from_oma(
            oma_dbm=float(oma_dbm),
            er_db=er_db,
            pd=pd,
            rx=rx,
        )
        for oma_dbm in oma_dbm_values
    ]


_UpperSource = Literal["ber", "search", "power_limit", "saturation", "bandwidth_data"]


@dataclass(frozen=True)
class OMAInterval:
    """Closed PD-input OMA range [dBm] meeting BER and optical input ratings.

    Endpoints can be a BER crossing, a search bound, a separate optical
    rating, the last bandwidth calibration point or the static compression
    point when requested. A search or data bound is not a BER crossing.
    """

    lower_dbm: float
    upper_dbm: float
    lower_source: Literal["ber", "search"]
    upper_source: _UpperSource

    @property
    def width_db(self) -> float:
        """Return the span of the reported interval in dB."""
        return self.upper_dbm - self.lower_dbm


def _sample_ber(
    ber: Callable[[float], float],
    lower_dbm: float,
    upper_dbm: float,
) -> list[tuple[float, float]]:
    """Bracket extrema, including narrow dips between samples and near the ends."""
    # The grid locates candidate extrema only. Root accuracy is independent
    # of this step. Refine in local dB coordinates for near-tangent targets.
    # Reject out-of-range inputs before allocating a grid proportional to
    # the requested span in dB.
    samples = {lower_dbm: ber(lower_dbm), upper_dbm: ber(upper_dbm)}
    max_step_db = 0.25
    count = max(3, ceil((upper_dbm - lower_dbm) / max_step_db) + 1)
    grid = np.linspace(lower_dbm, upper_dbm, count).tolist()
    samples.update((x, ber(x)) for x in grid[1:-1])
    for i, x in enumerate(grid):
        left = grid[max(0, i - 1)]
        right = grid[min(count - 1, i + 1)]
        a, b, c = samples[left], samples[x], samples[right]
        if b <= min(a, c) and b < max(a, c) and b > 0:
            sign = 1
        elif b >= max(a, c) and b > min(a, c) and b < 0.5:
            sign = -1
        else:
            continue
        result = minimize_scalar(
            lambda shift: sign * ber(x + shift),
            bounds=(left - x, right - x),
            method="bounded",
            options={"xatol": 1e-10},
        )
        if not result.success:
            raise ValueError("Could not resolve the BER extremum in the OMA search.")
        if result.fun < sign * b:
            samples[float(x + result.x)] = float(sign * result.fun)
    return sorted(samples.items())


def _search_oma(
    target_ber: float,
    er_db: float,
    pd: Photodiode,
    rx: Receiver,
    oma_dbm_min: float,
    oma_dbm_max: float,
    limit_to_saturation: bool,
) -> tuple[list[OMAInterval], float | None]:
    require_finite(target_ber, "target_ber")
    require_finite(oma_dbm_min, "oma_dbm_min")
    require_finite(oma_dbm_max, "oma_dbm_max")
    if not 0 < target_ber < 0.5:
        raise ValueError("target_ber must be between 0 and 0.5.")
    if oma_dbm_min >= oma_dbm_max:
        raise ValueError("oma_dbm_min must be smaller than oma_dbm_max.")

    _validate_bandwidth_inputs(pd, rx)
    upper_bound: _UpperSource = "search"
    limit = _oma_power_limit(er_db, pd, limit_to_saturation=limit_to_saturation)
    if limit is not None and limit[0] <= oma_dbm_max:
        oma_dbm_max, upper_bound = limit
    # Each point is specified at average PD power. Convert to OMA using
    # this ER and include every knot, even across a sub-grid bandwidth drop.
    knots_dbm = []
    if pd.bandwidth_curve:
        avg_per_oma = nrz_levels_from_oma_er(1.0, er_db).pavg_w
        knots_dbm = [
            watt_to_dbm(point.average_power_w / avg_per_oma)
            for point in pd.bandwidth_curve
        ]
        if knots_dbm[-1] < oma_dbm_max or (
            knots_dbm[-1] == oma_dbm_max and upper_bound == "search"
        ):
            oma_dbm_max, upper_bound = knots_dbm[-1], "bandwidth_data"
    if oma_dbm_max < oma_dbm_min:
        # Equivalent conversions from Pavg to OMA can round in opposite
        # directions. Preserve a single feasible point at a closed boundary.
        if not isclose(oma_dbm_max, oma_dbm_min, rel_tol=0, abs_tol=1e-12):
            return [], None
        oma_dbm_max = oma_dbm_min

    def ber(x: float) -> float:
        return calculate_ber_from_oma(x, er_db, pd, rx)["ber"]

    if oma_dbm_max == oma_dbm_min:
        points = [(oma_dbm_min, ber(oma_dbm_min))]
    elif pd.saturation_model == "static_1db" or knots_dbm:
        # Refine extrema within each smooth segment separately. A corner
        # itself may be the only feasible point or split two BER windows.
        bounds = [
            oma_dbm_min,
            *(x for x in knots_dbm if oma_dbm_min < x < oma_dbm_max),
            oma_dbm_max,
        ]
        points = []
        for lower, upper in zip(bounds, bounds[1:]):
            segment = _sample_ber(ber, lower, upper)
            points.extend(segment[1:] if points else segment)
        # Allow for rounding at a tangency without accepting BER = 0.5
        # when the target is very close to random decisions.
        tolerance = 1e-12 * min(target_ber, 0.5 - target_ber)
        points = [
            (x, target_ber if abs(y - target_ber) <= tolerance else y)
            for x, y in points
        ]
    else:
        # A linear PD with constant gain needs only the endpoints.
        points = [(oma_dbm_min, ber(oma_dbm_min)), (oma_dbm_max, ber(oma_dbm_max))]

    def crossing(index: int) -> float:
        x = brentq(
            lambda power: ber(power) - target_ber,
            points[index][0],
            points[index + 1][0],
            # A steep bandwidth transition can amplify dBm rounding in BER.
            xtol=1e-14,
        )
        if not isclose(ber(x), target_ber, rel_tol=1e-6):
            raise ValueError("Cannot resolve target_ber at floating-point precision.")
        return float(x)

    intervals = []
    start = None
    lower_source: Literal["ber", "search"]
    upper_source: _UpperSource
    for i, (x, value) in enumerate(points):
        at_target = value == target_ber
        if value > target_ber:
            continue
        if start is None:
            start = x if i == 0 or at_target else crossing(i - 1)
            lower_source = "search" if i == 0 and not at_target else "ber"
        if i == len(points) - 1:
            end = x
            upper_source = "ber" if at_target else upper_bound
        elif points[i + 1][1] > target_ber:
            end = x if at_target else crossing(i)
            upper_source = "ber"
        else:
            continue
        intervals.append(OMAInterval(start, end, lower_source, upper_source))
        start = None
    return intervals, min(value for _, value in points)


def oma_intervals_dbm(
    target_ber: float,
    er_db: float,
    pd: Photodiode,
    rx: Receiver,
    oma_dbm_min: float = -40.0,
    oma_dbm_max: float = 10.0,
    *,
    limit_to_saturation: bool = False,
) -> list[OMAInterval]:
    """Return PD-input OMA intervals in dBm meeting BER and ratings at ER in dB.

    A PD bandwidth curve limits the search to its calibrated power range.
    An empty list indicates no solution in the search range. Select
    limit_to_saturation to also require P1 at or below the static 1 dB point.
    """
    intervals, _ = _search_oma(
        target_ber, er_db, pd, rx, oma_dbm_min, oma_dbm_max, limit_to_saturation
    )
    return intervals


def required_oma_dbm(
    target_ber: float,
    er_db: float,
    pd: Photodiode,
    rx: Receiver,
    oma_dbm_min: float = -40.0,
    oma_dbm_max: float = 10.0,
    *,
    limit_to_saturation: bool = False,
) -> float:
    """Find the lowest PD-input OMA in dBm meeting BER and ratings at ER in dB.

    Return the lower bound if it already meets the target. Raise ValueError
    if there is no feasible OMA within the search and calibration ranges. Select
    limit_to_saturation to also require P1 at or below the static 1 dB point.
    """
    intervals, best_ber = _search_oma(
        target_ber, er_db, pd, rx, oma_dbm_min, oma_dbm_max, limit_to_saturation
    )
    if intervals:
        return intervals[0].lower_dbm
    if best_ber is None:
        reason = "optical input limits exclude the search range"
        if pd.bandwidth_curve:
            reason = "search range outside the bandwidth data or optical input limits"
    else:
        reason = f"minimum BER within the allowed range is {best_ber:g}"
    raise ValueError(
        f"target_ber={target_ber:g} cannot be reached between "
        f"{oma_dbm_min:g} dBm and {oma_dbm_max:g} dBm; {reason}."
    )
