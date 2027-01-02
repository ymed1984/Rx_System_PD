"""Top-level OMA-to-BER calculations and OMA sweeps."""

from dataclasses import dataclass
from math import isclose, log10
from typing import Any, Literal

import numpy as np

from oma_ber._oma_domain import SearchInterval, _join, _segments
from oma_ber._oma_solver import _Unresolved, _grid, _validate_target_ber, _windows
from oma_ber._validation import require_finite
from oma_ber.bandwidth import effective_bandwidth_hz, nrz_bandwidth_gain
from oma_ber.modulation import nrz_levels_from_oma_er
from oma_ber.noise import total_noise_rms_a
from oma_ber.photodiode import Photodiode
from oma_ber.receiver import Receiver
from oma_ber.rx_analysis import _decision
from oma_ber.saturation import (
    _modulation_gain,
    _oma_power_limit,
    input_power_margins_db,
    photocurrent_a,
)
from oma_ber.units import dbm_to_watt, watt_to_dbm


def _validate_bandwidth_inputs(pd: Photodiode, rx: Receiver) -> None:
    if pd.bandwidth_curve and rx.symbol_rate_baud is None:
        raise ValueError("BER with bandwidth_curve requires symbol_rate_baud.")
    if rx.symbol_rate_baud is not None and pd.bandwidth_3db_hz is None:
        raise ValueError("BER with symbol_rate_baud requires bandwidth_3db_hz.")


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

    # Preserve the legacy linear path and its rounding when no rate was set.
    decision = _decision(
        i0_a=i0_a,
        delta_i_a=delta_i_a,
        bandwidth_gain=bandwidth_gain,
        sigma0_a=sigma0_a,
        sigma1_a=sigma1_a,
        optimize_threshold=optimize_threshold,
        legacy_mu1_a=i1_a if rx.symbol_rate_baud is None else None,
        relative=pd.saturation_model == "static_1db" or rx.symbol_rate_baud is not None,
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
        "effective_delta_i_a": decision["effective_delta_i_a"],
        "mu0_a": decision["mu0_a"],
        "mu1_a": decision["mu1_a"],
        "sigma0_a": sigma0_a,
        "sigma1_a": sigma1_a,
        "modulation_compression_db": compression_db,
        **input_power_margins_db(levels, pd),
        "threshold_a": decision["threshold_a"],
        "q_rx": decision["q_rx"],
        "ber": decision["ber"],
        "ber_from_q": decision["ber_from_q"],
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


def _search_oma(
    target_ber: float,
    er_db: float,
    pd: Photodiode,
    rx: Receiver,
    oma_dbm_min: float,
    oma_dbm_max: float,
    limit_to_saturation: bool,
) -> tuple[list[OMAInterval], float | None]:
    _validate_target_ber(target_ber)
    require_finite(oma_dbm_min, "oma_dbm_min")
    require_finite(oma_dbm_max, "oma_dbm_max")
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

    # Legacy declarations above have no acquisition connection. Keep their
    # original W-based priority and rounding, sharing the scalar solver only.
    span = SearchInterval(oma_dbm_min, oma_dbm_max)
    refine = pd.saturation_model == "static_1db" or bool(knots_dbm)
    pieces = []
    if refine:
        # Reject unrepresentable powers before allocating a grid for this span.
        ber(oma_dbm_min)
        ber(oma_dbm_max)
    best = 0.5
    for segment in _segments(span, tuple(knots_dbm)):
        try:
            grid = (
                _grid(segment, 0.25)
                if refine
                else [segment.lower_dbm, segment.upper_dbm]
            )
            windows, minimum = _windows(
                segment, grid, ber, target_ber, "ber", refine=refine
            )
        except _Unresolved as exc:
            raise ValueError(str(exc)) from exc
        pieces.extend(windows)
        best = min(best, minimum)
    return [
        OMAInterval(
            s.lower_dbm,
            s.upper_dbm,
            "ber" if "ber" in s.lower_reasons else "search",
            "ber" if "ber" in s.upper_reasons else upper_bound,
        )
        for s in _join(pieces)
    ], best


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

    Require 1e-290 <= target_ber < 0.5 before any OMA evaluation.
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

    Require 1e-290 <= target_ber < 0.5 before any OMA evaluation.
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
