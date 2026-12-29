"""RF tone normalization, saturation and power-dependent bandwidth."""

from dataclasses import replace
from math import hypot, log10, sqrt

import numpy as np
import pytest

from oma_ber import (
    BandwidthPoint,
    Photodiode,
    RFResponse,
    rf_1db_input_power_w,
    rf_response,
    watt_to_dbm,
)

LINEAR = Photodiode(0.9, 1e-9, bandwidth_3db_hz=80e9)
PD = replace(LINEAR, saturation_model="static_1db", saturation_power_w=1e-3)
DEPTH = (10**0.6 - 1) / (10**0.6 + 1)


def test_linear_tone_peak_rms_and_reference_at_the_same_frequency() -> None:
    response = rf_response(1e-3, 80e9, 0.4, LINEAR, load_ohm=75)
    peak_a = 0.9 * 1e-3 * 0.4 / sqrt(2)
    assert response.peak_current_a == pytest.approx(peak_a)
    assert response.output_power_w == pytest.approx(75 * peak_a**2 / 2)
    assert response.linear_output_power_w == response.output_power_w
    assert response.compression_db == 0
    assert rf_1db_input_power_w(80e9, 0.4, LINEAR) is None
    assert rf_response(0, 80e9, 1, PD) == RFResponse(0, 0, 0, 0)


@pytest.mark.parametrize("depth", [0.1, DEPTH, 1.0])
@pytest.mark.parametrize("power_w", [2e-5, 1e-3, 4e-3])
def test_fundamental_matches_direct_cosine_projection(
    power_w: float, depth: float
) -> None:
    # Independent check using the actual current samples, including DC.
    cosine = np.cos(2 * np.pi * np.arange(4096) / 4096)
    optical_w = power_w * (1 + depth * cosine)
    current_a = 0.9 * optical_w / np.sqrt(1 + (10**0.1 - 1) * (optical_w / 1e-3) ** 2)
    peak_a = 2 * np.mean(current_a * cosine) * 80 / hypot(80, 50)
    result = rf_response(power_w, 50e9, depth, PD)
    assert result.peak_current_a == pytest.approx(peak_a, rel=1e-10, abs=0)
    assert result.compression_db == pytest.approx(
        10 * log10(result.linear_output_power_w / result.output_power_w), abs=1e-11
    )


def test_infinitesimal_tone_measures_the_slope() -> None:
    # At static Pc the slope scales as the cube of the static current ratio.
    assert rf_response(1e-3, 50e9, 1e-12, PD).compression_db == pytest.approx(3.0)
    ratio = sqrt((10 ** (1 / 30) - 1) / (10**0.1 - 1))
    assert rf_1db_input_power_w(50e9, 1e-12, PD) == pytest.approx(ratio * 1e-3)


def test_fixed_bandwidth_changes_power_but_cancels_from_compression() -> None:
    power_w = rf_1db_input_power_w(50e9, DEPTH, PD)
    assert power_w is not None
    assert power_w == pytest.approx(0.539569511232e-3, rel=1e-9)
    assert rf_1db_input_power_w(80e9, DEPTH, PD) == pytest.approx(power_w)
    at_50 = rf_response(power_w, 50e9, DEPTH, PD)
    at_80 = rf_response(power_w, 80e9, DEPTH, PD)
    assert at_50.compression_db == pytest.approx(1)
    assert at_80.compression_db == pytest.approx(1)
    assert watt_to_dbm(at_50.output_power_w) == pytest.approx(-29.18590944)
    assert watt_to_dbm(at_80.output_power_w) == pytest.approx(-30.76410907)


def test_bandwidth_loss_adds_to_static_compression_without_extrapolation() -> None:
    curve = (BandwidthPoint(0.5e-3, 40e9),)
    dynamic = replace(PD, bandwidth_curve=curve)
    variable = replace(LINEAR, bandwidth_curve=curve)
    static_db = rf_response(0.5e-3, 80e9, DEPTH, PD).compression_db
    loss_db = 10 * log10(5 / 2)
    assert rf_response(0.5e-3, 80e9, DEPTH, dynamic).compression_db == pytest.approx(
        static_db + loss_db
    )
    assert rf_response(0.5e-3, 80e9, DEPTH, variable).compression_db == pytest.approx(
        loss_db
    )
    assert rf_1db_input_power_w(80e9, DEPTH, dynamic) < rf_1db_input_power_w(
        80e9, DEPTH, variable
    )
    assert rf_1db_input_power_w(1e9, DEPTH, dynamic) is None
    with pytest.raises(ValueError, match="bandwidth_curve"):
        rf_response(0.51e-3, 80e9, DEPTH, dynamic)


def test_root_can_be_at_last_calibration_point() -> None:
    end_hz = 80e9 / sqrt(2 * 10**0.1 - 1)
    pd = replace(LINEAR, bandwidth_curve=(BandwidthPoint(1e-6, end_hz),))
    assert rf_1db_input_power_w(80e9, DEPTH, pd) == 1e-6


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("average_power_w", -1e-6),
        ("frequency_hz", 0),
        ("frequency_hz", float("inf")),
        ("modulation_depth", 0),
        ("modulation_depth", 1.01),
        ("modulation_depth", float("nan")),
        ("load_ohm", -50),
    ],
)
def test_invalid_rf_inputs(name: str, value: float) -> None:
    settings = dict(average_power_w=1e-4, frequency_hz=50e9, modulation_depth=0.5)
    settings[name] = value
    with pytest.raises(ValueError, match=name):
        rf_response(pd=PD, **settings)
    if name in ("frequency_hz", "modulation_depth"):
        with pytest.raises(ValueError, match=name):
            rf_1db_input_power_w(
                settings["frequency_hz"], settings["modulation_depth"], LINEAR
            )


def test_missing_bandwidth() -> None:
    with pytest.raises(ValueError, match="bandwidth_3db_hz"):
        rf_1db_input_power_w(50e9, DEPTH, Photodiode(0.9, 0))
