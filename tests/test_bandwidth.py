"""Power-dependent PD bandwidth, modulation amplitude and BER windows."""

from dataclasses import replace
from math import inf, log10, nan, sqrt

import numpy as np
import pytest

from oma_ber import (
    BandwidthPoint,
    Photodiode,
    Receiver,
    ber_for_threshold,
    calculate_ber_from_oma,
    effective_bandwidth_hz,
    nrz_bandwidth_gain,
    nrz_levels_from_oma_er,
    oma_intervals_dbm,
    required_oma_dbm,
    sweep_oma,
    watt_to_dbm,
)

ER_DB = 6.0
TARGET = 1e-12
STATIC = Photodiode(
    0.8,
    1e-9,
    bandwidth_3db_hz=40e9,
    saturation_model="static_1db",
    saturation_power_w=100e-6,
)
CURVE = (
    BandwidthPoint(10e-6, 40e9),
    BandwidthPoint(50e-6, 32e9),
    BandwidthPoint(100e-6, 20e9),
    BandwidthPoint(200e-6, 10e9),
    BandwidthPoint(500e-6, 6e9),
    BandwidthPoint(1e-3, 4e9),
)
PD = replace(STATIC, bandwidth_curve=CURVE)
RX = Receiver(25e9, 10e-12, -150, symbol_rate_baud=50e9)
DC = replace(RX, symbol_rate_baud=None)


@pytest.mark.parametrize("bad", [0.0, -1.0, inf, -inf, nan])
def test_validate_bandwidth_and_rate(bad: float) -> None:
    with pytest.raises(ValueError, match="average_power_w"):
        BandwidthPoint(bad, 20e9)
    with pytest.raises(ValueError, match="bandwidth_3db_hz"):
        BandwidthPoint(1e-4, bad)
    with pytest.raises(ValueError, match="symbol_rate_baud"):
        replace(RX, symbol_rate_baud=bad)
    with pytest.raises(ValueError, match="symbol_rate_baud"):
        nrz_bandwidth_gain(40e9, bad)
    with pytest.raises(ValueError, match="bandwidth_3db_hz"):
        nrz_bandwidth_gain(bad, 50e9)
    if bad != 0:
        with pytest.raises(ValueError, match="average_power_w"):
            effective_bandwidth_hz(bad, PD)


def test_curve_requires_a_valid_anchor_and_ordered_points() -> None:
    with pytest.raises(ValueError, match="bandwidth_3db_hz"):
        replace(PD, bandwidth_3db_hz=None)
    for invalid in (
        (CURVE[0], CURVE[0]),
        (CURVE[2], CURVE[1]),
        (BandwidthPoint(1e-4, 42e9),),
        (CURVE[2], BandwidthPoint(1e-3, 22e9)),
        ((1e-4, 20e9),),
        [CURVE[0]],
    ):
        with pytest.raises(ValueError, match="bandwidth_curve"):
            replace(PD, bandwidth_curve=invalid)


def test_missing_rate_or_bandwidth_is_never_silently_ignored() -> None:
    no_bandwidth = replace(STATIC, bandwidth_3db_hz=None)
    with pytest.raises(ValueError, match="bandwidth_3db_hz"):
        effective_bandwidth_hz(0.0, no_bandwidth)
    for pd, rx, field in (
        (PD, DC, "symbol_rate_baud"),
        (no_bandwidth, RX, "bandwidth_3db_hz"),
    ):
        with pytest.raises(ValueError, match=field):
            calculate_ber_from_oma(-15, ER_DB, pd, rx)
        with pytest.raises(ValueError, match=field):
            sweep_oma(np.array([]), ER_DB, pd, rx)
        with pytest.raises(ValueError, match=field):
            oma_intervals_dbm(TARGET, ER_DB, pd, rx)


def test_interpolate_in_watts_and_hz_with_no_extrapolation() -> None:
    assert effective_bandwidth_hz(0.0, PD) == 40e9
    assert effective_bandwidth_hz(10e-3, STATIC) == 40e9
    for point in CURVE:
        assert (
            effective_bandwidth_hz(point.average_power_w, PD) == point.bandwidth_3db_hz
        )
    assert effective_bandwidth_hz(75e-6, PD) == pytest.approx(26e9)
    assert effective_bandwidth_hz(
        25e-6, replace(PD, bandwidth_curve=CURVE[1:])
    ) == pytest.approx(36e9)
    assert np.all(
        np.diff([effective_bandwidth_hz(p, PD) for p in np.linspace(0, 1e-3, 301)]) <= 0
    )
    with pytest.raises(ValueError, match="exceeds.*bandwidth_curve"):
        effective_bandwidth_hz(1.01e-3, PD)
    with pytest.raises(ValueError, match="average_power_w"):
        sweep_oma(np.array([-15, 1]), ER_DB, PD, RX)


def test_nyquist_gain_and_db_convention() -> None:
    # The 3 dB frequency equals half the NRZ symbol rate.
    rx = replace(RX, symbol_rate_baud=80e9)
    result = calculate_ber_from_oma(-15, ER_DB, STATIC, rx)
    assert result["bandwidth_gain"] == pytest.approx(1 / sqrt(2))
    assert result["bandwidth_penalty_db"] == pytest.approx(10 * log10(2))
    assert nrz_bandwidth_gain(40e9, 1.0) == pytest.approx(1.0)
    assert nrz_bandwidth_gain(40e9, 100e9) < nrz_bandwidth_gain(40e9, 50e9)


def test_no_rate_keeps_the_phase_two_baseline() -> None:
    result = calculate_ber_from_oma(-15, ER_DB, STATIC, DC)
    assert result["bandwidth_gain"] == 1
    assert result["bandwidth_penalty_db"] == 0
    assert result["delta_i_a"] == result["effective_delta_i_a"]
    assert (result["mu0_a"], result["mu1_a"]) == (result["i0_a"], result["i1_a"])
    assert required_oma_dbm(TARGET, ER_DB, STATIC, DC) == pytest.approx(
        -15.306404270, abs=1e-8
    )
    assert required_oma_dbm(
        TARGET, ER_DB, replace(STATIC, bandwidth_3db_hz=1e9), DC
    ) == required_oma_dbm(TARGET, ER_DB, STATIC, DC)


@pytest.mark.parametrize("er_db", [3.0, 6.0, 10.0])
def test_average_power_sets_bandwidth_independently_of_er(er_db: float) -> None:
    oma_dbm = watt_to_dbm(75e-6 / nrz_levels_from_oma_er(1, er_db).pavg_w)
    result = calculate_ber_from_oma(oma_dbm, er_db, PD, RX)
    assert result["pavg_w"] == pytest.approx(75e-6)
    assert result["effective_bandwidth_hz"] == pytest.approx(26e9)
    assert result["bandwidth_gain"] == pytest.approx(26 / sqrt(26**2 + 25**2))


@pytest.mark.parametrize("rin", [None, -150.0])
def test_only_decision_swing_is_attenuated(rin: float | None) -> None:
    rx = replace(RX, rin_db_per_hz=rin)
    ref = calculate_ber_from_oma(-4, ER_DB, STATIC, replace(rx, symbol_rate_baud=None))
    row = calculate_ber_from_oma(-4, ER_DB, PD, rx)
    for key in (
        "p0_w",
        "p1_w",
        "i0_a",
        "i1_a",
        "delta_i_a",
        "sigma0_a",
        "sigma1_a",
        "modulation_compression_db",
        "input_margin_db",
        "saturation_margin_db",
    ):
        assert row[key] == ref[key]
    d = ref["delta_i_a"] * row["bandwidth_gain"]
    assert row["effective_delta_i_a"] == pytest.approx(d)
    assert row["mu1_a"] - row["mu0_a"] == pytest.approx(d)
    assert row["mu1_a"] + row["mu0_a"] == pytest.approx(ref["i1_a"] + ref["i0_a"])
    assert row["q_rx"] == pytest.approx(ref["q_rx"] * row["bandwidth_gain"])
    assert row["i0_a"] < row["mu0_a"] < row["threshold_a"] < row["mu1_a"] < row["i1_a"]
    assert row["ber"] == pytest.approx(
        ber_for_threshold(
            row["mu0_a"],
            row["mu1_a"],
            row["sigma0_a"],
            row["sigma1_a"],
            row["threshold_a"],
        ),
        rel=1e-10,
        abs=0,
    )
    mid = calculate_ber_from_oma(-4, ER_DB, PD, rx, optimize_threshold=False)
    assert mid["threshold_a"] == pytest.approx((ref["i0_a"] + ref["i1_a"]) / 2)
    assert ref["ber"] < row["ber"] <= mid["ber"]


# Reference values from independent bisection of the Gaussian density
# crossing and both OMA roots using math.erfc, as in the execution plan.
@pytest.mark.parametrize(
    ("pd", "rate", "lower", "upper"),
    [
        (STATIC, 50e9, -14.514721654, -1.380753297),
        (PD, 50e9, -14.352615754, -5.623028096),
        (PD, 100e9, -12.087758472, -8.656314937),
    ],
)
def test_ber_windows_round_trip(
    pd: Photodiode, rate: float, lower: float, upper: float
) -> None:
    rx = replace(RX, symbol_rate_baud=rate)
    (window,) = oma_intervals_dbm(TARGET, ER_DB, pd, rx)
    assert window.lower_source == window.upper_source == "ber"
    assert window.lower_dbm == pytest.approx(lower, abs=1e-7)
    assert window.upper_dbm == pytest.approx(upper, abs=1e-7)
    assert required_oma_dbm(TARGET, ER_DB, pd, rx) == window.lower_dbm
    for boundary in (window.lower_dbm, window.upper_dbm):
        assert calculate_ber_from_oma(boundary, ER_DB, pd, rx)["ber"] == pytest.approx(
            TARGET, rel=1e-6, abs=0
        )


def test_degradation_can_prevent_any_solution() -> None:
    rx = replace(RX, symbol_rate_baud=125e9)
    assert not oma_intervals_dbm(TARGET, ER_DB, PD, rx)
    with pytest.raises(ValueError, match="minimum BER"):
        required_oma_dbm(TARGET, ER_DB, PD, rx)


def test_data_boundary_is_distinct_from_ber_and_physical_limits() -> None:
    pd = replace(PD, bandwidth_curve=CURVE[:3])
    (window,) = oma_intervals_dbm(TARGET, ER_DB, pd, RX)
    assert window.upper_source == "bandwidth_data"
    end = calculate_ber_from_oma(window.upper_dbm, ER_DB, pd, RX)
    assert end["pavg_w"] == pytest.approx(100e-6)
    assert end["ber"] < TARGET
    assert not oma_intervals_dbm(TARGET, ER_DB, pd, RX, oma_dbm_min=-9.0)
    (sat,) = oma_intervals_dbm(TARGET, ER_DB, pd, RX, limit_to_saturation=True)
    assert sat.upper_source == "saturation"
    (rated,) = oma_intervals_dbm(
        TARGET,
        ER_DB,
        replace(pd, max_average_power_w=50e-6),
        RX,
        limit_to_saturation=True,
    )
    assert rated.upper_source == "power_limit"
    assert rated.upper_dbm < sat.upper_dbm < window.upper_dbm


def test_last_measured_power_can_equal_the_search_start() -> None:
    pd = replace(PD, bandwidth_curve=CURVE[:3])
    # Independent ER conversion can round one ulp above the internal bound.
    er = 10.0
    lower = watt_to_dbm(2 * 100e-6 * (er - 1) / (er + 1))
    (point,) = oma_intervals_dbm(TARGET, 10.0, pd, RX, oma_dbm_min=lower)
    assert point.lower_dbm == point.upper_dbm == lower
    assert point.upper_source == "bandwidth_data"
    with pytest.raises(ValueError, match="bandwidth data"):
        required_oma_dbm(TARGET, 10.0, pd, RX, oma_dbm_min=lower + 1e-6)


def test_deep_saturation_keeps_the_threshold_between_decision_levels() -> None:
    pd = replace(PD, saturation_power_w=1e-6)
    row = calculate_ber_from_oma(-10, ER_DB, pd, RX)
    assert row["mu0_a"] <= row["threshold_a"] <= row["mu1_a"]
    assert row["ber"] == pytest.approx(0.49978055196380666, abs=1e-14)


@pytest.mark.parametrize("drop_end_w", [50.01e-6, 50.0001e-6])
def test_abrupt_bandwidth_drop_can_split_a_linear_pd_window(drop_end_w: float) -> None:
    # The transition is narrower than 0.001 dB in both cases.
    pd = replace(
        PD,
        saturation_model="linear",
        bandwidth_curve=(
            BandwidthPoint(50e-6, 40e9),
            BandwidthPoint(drop_end_w, 8e9),
            BandwidthPoint(200e-6, 8e9),
        ),
    )
    a, b = oma_intervals_dbm(TARGET, ER_DB, pd, RX)
    assert a.upper_source == b.lower_source == "ber"
    assert b.upper_source == "bandwidth_data"
    assert a.upper_dbm < b.lower_dbm
    assert required_oma_dbm(TARGET, ER_DB, pd, RX) == a.lower_dbm
    for x in (a.lower_dbm, a.upper_dbm, b.lower_dbm):
        assert calculate_ber_from_oma(x, ER_DB, pd, RX)["ber"] == pytest.approx(
            TARGET, rel=1e-6, abs=0
        )
    assert (
        calculate_ber_from_oma((a.upper_dbm + b.lower_dbm) / 2, ER_DB, pd, RX)["ber"]
        > TARGET
    )
