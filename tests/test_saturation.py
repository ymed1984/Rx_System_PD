"""Static compression, optical ratings and BER windows of an NRZ/OOK receiver."""

from dataclasses import replace
from math import inf, log10, nan, sqrt

import numpy as np
import pytest

from oma_ber import (
    Photodiode,
    Q_E,
    Receiver,
    calculate_ber_from_oma,
    dbm_to_watt,
    differential_responsivity_a_per_w,
    input_power_margins_db,
    nrz_levels_from_oma_er,
    oma_intervals_dbm,
    oma_power_limit_dbm,
    photocurrent_a,
    required_oma_dbm,
    saturation_levels,
    sweep_oma,
    watt_to_dbm,
)

LINEAR = Photodiode(0.8, 1e-9, bandwidth_3db_hz=40e9)
PD = replace(LINEAR, saturation_model="static_1db", saturation_power_w=1e-4)
RX = Receiver(25e9, 10e-12, -150)
ER_DB = 6.0
TARGET = 1e-12


@pytest.mark.parametrize("value", [0.0, -1.0, nan, inf, -inf])
@pytest.mark.parametrize(
    "field", ["saturation_power_w", "max_level1_power_w", "max_average_power_w"]
)
def test_invalid_powers(field: str, value: float) -> None:
    with pytest.raises(ValueError, match=field):
        replace(PD, **{field: value})


def test_model_validation() -> None:
    with pytest.raises(ValueError, match="saturation_model"):
        replace(PD, saturation_model="unknown")
    with pytest.raises(ValueError, match="saturation_power_w"):
        replace(PD, saturation_power_w=None)
    with pytest.raises(ValueError, match="er_db"):
        saturation_levels(0.0, PD)
    for bad in (-1.0, nan, inf):
        with pytest.raises(ValueError, match="optical_power_w"):
            photocurrent_a(bad, PD)
        with pytest.raises(ValueError, match="optical_power_w"):
            differential_responsivity_a_per_w(bad, PD)


def test_invalid_search_power_is_rejected_before_sampling() -> None:
    with pytest.raises(ValueError, match="oma_dbm"):
        oma_intervals_dbm(TARGET, ER_DB, PD, RX, oma_dbm_max=1e10)


def test_legacy_saturation_parameter_does_not_enable_compression() -> None:
    legacy = replace(LINEAR, saturation_power_w=1e-6)
    assert saturation_levels(ER_DB, legacy) is None
    assert oma_power_limit_dbm(ER_DB, legacy) is None
    values = np.array([-24.0, -17.0, -10.0])
    assert sweep_oma(values, ER_DB, legacy, RX) == sweep_oma(values, ER_DB, LINEAR, RX)
    assert required_oma_dbm(TARGET, ER_DB, legacy, RX) == pytest.approx(
        -15.419616795, abs=1e-6
    )


@pytest.mark.parametrize("er_db", [3.0, 6.0, 10.0, 20.0])
def test_one_compression_point_sets_all_power_levels_and_margins(er_db: float) -> None:
    pc_w = 1e-4
    inv_er = 10 ** (-er_db / 10)
    levels = saturation_levels(er_db, PD)
    assert levels is not None
    assert levels.p1_w == pytest.approx(pc_w)
    assert levels.p0_w == pytest.approx(pc_w * inv_er)
    assert levels.pavg_w == pytest.approx(pc_w * (1 + inv_er) / 2)
    assert levels.oma_w == pytest.approx(pc_w * (1 - inv_er))
    limit_dbm = watt_to_dbm(levels.oma_w)
    assert oma_power_limit_dbm(er_db, PD) == pytest.approx(limit_dbm)
    assert oma_power_limit_dbm(er_db, PD, limit_to_saturation=False) is None
    for shift_db in (-3.0, 0.0, 2.0):
        result = calculate_ber_from_oma(limit_dbm + shift_db, er_db, PD, RX)
        for key in (
            "level1_margin_db",
            "average_margin_db",
            "input_margin_db",
            "saturation_margin_db",
        ):
            assert result[key] == pytest.approx(-shift_db, abs=1e-12)


def test_ratings_tighten_limits_without_changing_photocurrents() -> None:
    avg = replace(LINEAR, max_average_power_w=1e-3)
    both = replace(avg, max_level1_power_w=1e-3)
    assert oma_power_limit_dbm(ER_DB, avg) == pytest.approx(0.780796245)
    assert oma_power_limit_dbm(ER_DB, both) == pytest.approx(-1.256275775)
    levels = nrz_levels_from_oma_er(1e-3, ER_DB)
    margins = input_power_margins_db(levels, both)
    assert margins["average_margin_db"] == pytest.approx(0.780796245)
    assert margins["level1_margin_db"] == pytest.approx(-1.256275775)
    assert margins["input_margin_db"] == margins["level1_margin_db"]
    assert margins["saturation_margin_db"] is None
    limited = replace(PD, max_average_power_w=5e-5)
    ref = calculate_ber_from_oma(-10, ER_DB, PD, RX)
    result = calculate_ber_from_oma(-10, ER_DB, limited, RX)
    assert result["input_margin_db"] < result["saturation_margin_db"] < 0
    for key in ("p0_w", "p1_w", "i0_a", "i1_a", "delta_i_a", "ber"):
        assert result[key] == ref[key]
    (window,) = oma_intervals_dbm(TARGET, ER_DB, limited, RX, limit_to_saturation=True)
    assert window.upper_source == "power_limit"
    assert window.upper_dbm == pytest.approx(oma_power_limit_dbm(ER_DB, limited))


def test_loose_ratings_do_not_move_the_pd_compression_point() -> None:
    rated = replace(PD, max_average_power_w=1e-4, max_level1_power_w=2e-4)
    assert saturation_levels(ER_DB, rated) == saturation_levels(ER_DB, PD)
    limit = oma_power_limit_dbm(ER_DB, PD)
    assert oma_power_limit_dbm(ER_DB, rated) == limit
    (window,) = oma_intervals_dbm(TARGET, ER_DB, rated, RX, limit_to_saturation=True)
    assert window.upper_dbm == limit
    assert window.upper_source == "saturation"
    (above_pc,) = oma_intervals_dbm(TARGET, ER_DB, rated, RX)
    assert above_pc.upper_source == "power_limit"
    assert above_pc.upper_dbm > window.upper_dbm


def test_static_response_and_compression_definition() -> None:
    assert photocurrent_a(0.0, PD) == 0.0
    assert differential_responsivity_a_per_w(0.0, PD) == 0.8
    assert photocurrent_a(1e-12, PD) == pytest.approx(0.8e-12, rel=1e-12, abs=0)
    assert 20 * log10(photocurrent_a(1e-4, PD) / 0.8e-4) == pytest.approx(-1.0)
    assert photocurrent_a(1e3, PD) == pytest.approx(
        0.8e-4 / sqrt(10**0.1 - 1), rel=1e-12, abs=0
    )
    result = calculate_ber_from_oma(-11.25627577491815, ER_DB, PD, RX)
    assert result["modulation_compression_db"] == pytest.approx(1.335539293)
    assert result["delta_i_a"] == pytest.approx(
        result["i1_a"] - result["i0_a"], rel=1e-12
    )
    assert result["i0_a"] < result["threshold_a"] < result["i1_a"]


@pytest.mark.parametrize("power_w", [1e-6, 1e-4, 1e-3])
def test_local_slope_matches_numerical_derivative(power_w: float) -> None:
    step_w = power_w * 1e-5
    slope = (
        photocurrent_a(power_w + step_w, PD) - photocurrent_a(power_w - step_w, PD)
    ) / (2 * step_w)
    assert differential_responsivity_a_per_w(power_w, PD) == pytest.approx(
        slope, rel=1e-8
    )


@pytest.mark.parametrize("rin_db_per_hz", [None, -130.0])
def test_noise_uses_compressed_current_and_local_rin_slope(
    rin_db_per_hz: float | None,
) -> None:
    rx = replace(RX, rin_db_per_hz=rin_db_per_hz)
    result = calculate_ber_from_oma(-8.0, ER_DB, PD, rx, optimize_threshold=False)
    assert result["threshold_a"] == pytest.approx((result["i0_a"] + result["i1_a"]) / 2)
    for level in (0, 1):
        power = result[f"p{level}_w"]
        u = 1 + (10**0.1 - 1) * (power / 1e-4) ** 2
        current = 0.8 * power / sqrt(u)
        shot_psd = 2 * Q_E * (current + 1e-9)
        rin_psd = 0.0 if rin_db_per_hz is None else (0.8 * power / u**1.5) ** 2 * 1e-13
        assert result[f"i{level}_a"] == pytest.approx(current, rel=1e-12, abs=0)
        assert result[f"sigma{level}_a"] == pytest.approx(
            sqrt(25e9 * (shot_psd + 1e-22 + rin_psd)), rel=1e-12, abs=0
        )


def test_deep_saturation_retains_small_signal_when_currents_round_together() -> None:
    row = calculate_ber_from_oma(
        -10.0, ER_DB, replace(PD, saturation_power_w=1e-17), RX
    )
    assert row["i0_a"] == row["i1_a"]
    assert row["delta_i_a"] > 0
    assert row["ber"] == row["ber_from_q"] == 0.5


# Fixed reference roots from the independent calculation in the design document.
@pytest.mark.parametrize(
    ("pc_dbm", "lower", "upper"),
    [
        (0, -15.418524, 10.0),
        (-10, -15.306404, -0.870367),
        (-15, -13.284380, -11.032038),
    ],
)
def test_static_ber_window_and_required_oma(
    pc_dbm: float, lower: float, upper: float
) -> None:
    pd = replace(PD, saturation_power_w=dbm_to_watt(pc_dbm))
    (window,) = oma_intervals_dbm(TARGET, ER_DB, pd, RX)
    assert window.lower_dbm == pytest.approx(lower, abs=1e-5)
    assert window.upper_dbm == pytest.approx(upper, abs=1e-5)
    assert window.lower_source == "ber"
    assert window.upper_source == ("search" if upper == 10 else "ber")
    assert window.width_db == pytest.approx(upper - lower, abs=1e-5)
    assert required_oma_dbm(TARGET, ER_DB, pd, RX) == window.lower_dbm
    for x in (window.lower_dbm, window.upper_dbm):
        if x < 10:
            assert calculate_ber_from_oma(x, ER_DB, pd, RX)["ber"] == pytest.approx(
                TARGET, rel=1e-6, abs=0
            )


def test_window_can_stop_at_compression_point_or_search_bound() -> None:
    (window,) = oma_intervals_dbm(TARGET, ER_DB, PD, RX, limit_to_saturation=True)
    assert window.upper_dbm == pytest.approx(-11.256275775)
    assert window.upper_source == "saturation"
    assert window.width_db == pytest.approx(4.050128495)
    (clipped,) = oma_intervals_dbm(TARGET, ER_DB, PD, RX, -14, -5)
    assert (clipped.lower_dbm, clipped.upper_dbm) == (-14, -5)
    assert clipped.lower_source == clipped.upper_source == "search"
    (overload,) = oma_intervals_dbm(TARGET, ER_DB, PD, RX, -5, 2)
    assert overload.lower_source == "search" and overload.upper_source == "ber"
    assert required_oma_dbm(TARGET, ER_DB, PD, RX, -5, 2) == -5


def test_compression_point_at_the_search_start_is_included() -> None:
    levels = saturation_levels(10.0, PD)
    assert levels is not None
    lower_dbm = watt_to_dbm(levels.oma_w)
    (point,) = oma_intervals_dbm(
        TARGET, 10.0, PD, RX, oma_dbm_min=lower_dbm, limit_to_saturation=True
    )
    assert point.lower_dbm == point.upper_dbm == lower_dbm
    assert point.upper_source == "saturation"


def test_ber_rounded_to_half_cannot_meet_a_target_below_half() -> None:
    target = 0.5 - 1e-14
    assert calculate_ber_from_oma(-180, ER_DB, PD, RX)["ber"] > target
    assert oma_intervals_dbm(target, ER_DB, PD, RX, -200, -180) == []


def test_infeasible_ber_and_excluded_search_range_are_distinguished() -> None:
    pd = replace(PD, saturation_power_w=dbm_to_watt(-16))
    assert oma_intervals_dbm(TARGET, ER_DB, pd, RX) == []
    with pytest.raises(ValueError, match="minimum BER.*2.94602e-09"):
        required_oma_dbm(TARGET, ER_DB, pd, RX)
    with pytest.raises(ValueError, match="limits exclude"):
        required_oma_dbm(TARGET, ER_DB, PD, RX, 0, 10, limit_to_saturation=True)
    pd = replace(PD, saturation_power_w=dbm_to_watt(-15))
    assert oma_intervals_dbm(TARGET, ER_DB, pd, RX, limit_to_saturation=True) == []


def test_narrow_and_tangent_windows_between_grid_samples() -> None:
    pd = replace(PD, saturation_power_w=dbm_to_watt(-15))
    minimum = 1.8900331857020146e-13
    (touch,) = oma_intervals_dbm(minimum, ER_DB, pd, RX)
    assert touch.lower_dbm == pytest.approx(-12.143858, abs=1e-5)
    assert touch.width_db == 0
    (narrow,) = oma_intervals_dbm(minimum * (1 + 1e-7), ER_DB, pd, RX)
    assert 0 < narrow.width_db < 0.001
    assert narrow.lower_dbm < touch.lower_dbm < narrow.upper_dbm
    assert not oma_intervals_dbm(minimum * (1 - 1e-7), ER_DB, pd, RX)


def test_fixed_compression_current_and_fixed_optical_power_differ() -> None:
    base = required_oma_dbm(TARGET, ER_DB, PD, RX)
    for value in np.linspace(0.3, 1.1, 17):
        same_power = replace(PD, responsivity_a_per_w=float(value))
        same_current = replace(same_power, saturation_power_w=1e-4 * 0.8 / value)
        expected = base + 10 * log10(0.8 / value)
        assert required_oma_dbm(TARGET, ER_DB, same_current, RX) == pytest.approx(
            expected, abs=1e-6
        )
        fixed_pc = required_oma_dbm(TARGET, ER_DB, same_power, RX)
        if value < 0.8:
            assert fixed_pc > expected
        elif value > 0.8:
            assert fixed_pc < expected
        else:
            assert fixed_pc == pytest.approx(expected)
