"""Loaded small-signal response, thresholds, tangency and domain boundaries."""

from cmath import phase
from dataclasses import replace
from math import pi

import numpy as np
import pytest

from oma_ber import (
    TransportPD,
    find_transport_1db,
    operating_point,
    small_signal_compression_db,
    small_signal_response_a_per_w,
    transport_bandwidth_hz,
)
from oma_ber import transport_rf


@pytest.mark.parametrize("power_w", [0, 0.2e-3, 1e-3])
def test_linearization_against_node_equations(
    transport_pd: TransportPD, power_w: float
) -> None:
    pd = transport_pd
    pt = operating_point(power_w, pd)
    a = pt.current_charge_derivative_per_s
    b = pt.current_voltage_derivative_siemens
    cfg = pd.conditions
    r = cfg.rf_resistance_ohm
    bw = transport_bandwidth_hz(pt, pd)
    for frequency in (0, 25e9, 50e9, 80e9, bw):
        s = 2j * pi * frequency
        matrix = np.array(
            [
                [s + pd.loss_rate_per_s + a, b],
                [a, s * cfg.total_capacitance_f + 1 / r + b],
            ]
        )
        _, dv = np.linalg.solve(matrix, [pd.generation_responsivity_a_per_w, 0])
        response = small_signal_response_a_per_w(frequency, pt, pd)
        assert response == pytest.approx(-dv / r, rel=1e-10)
        if frequency:
            assert -pi < phase(response) < 0
        if power_w == 0:
            assert response == pytest.approx(
                pd.responsivity_a_per_w
                / (
                    (1 + s / (a + pd.loss_rate_per_s))
                    * (1 + s * r * cfg.total_capacitance_f)
                )
            )
    h0 = small_signal_response_a_per_w(0, pt, pd)
    assert abs(small_signal_response_a_per_w(bw, pt, pd) / h0) ** 2 == pytest.approx(
        0.5, rel=1e-10
    )


def test_dc_path_can_differ_from_rf_termination(transport_pd: TransportPD) -> None:
    cfg = transport_pd.conditions
    same = replace(
        transport_pd,
        conditions=replace(cfg, dc_path_resistance_ohm=cfg.rf_resistance_ohm),
    )
    for pd in (same, transport_pd):
        pt = operating_point(1e-3, pd)
        response = small_signal_response_a_per_w(0, pt, pd)
        if pd == same:
            assert response == pytest.approx(pt.differential_responsivity_a_per_w)
        else:
            assert response.real < pt.differential_responsivity_a_per_w


def test_lossless_collection_can_still_lose_bandwidth(
    transport_pd: TransportPD,
) -> None:
    pd = replace(transport_pd, loss_rate_per_s=0)
    dark = operating_point(0, pd)
    pt = operating_point(0.5e-3, pd)
    assert pt.dc_compression_db == 0
    assert transport_bandwidth_hz(pt, pd) < transport_bandwidth_hz(dark, pd)
    assert small_signal_compression_db(50e9, dark, pd) == 0
    assert small_signal_compression_db(50e9, pt, pd) > 1


def test_linear_limit_with_negligible_voltage_feedback(
    transport_pd: TransportPD,
) -> None:
    cfg = replace(
        transport_pd.conditions, dc_path_resistance_ohm=0, series_resistance_ohm=0
    )
    pd = replace(transport_pd, conditions=cfg, screening_v_per_c=0)
    pt = operating_point(1e-3, pd)
    assert small_signal_compression_db(50e9, pt, pd) > 0
    stiff = replace(pd, conditions=replace(cfg, load_ohm=1e-10))
    assert small_signal_compression_db(
        50e9, operating_point(1e-3, stiff), stiff
    ) == pytest.approx(0, abs=1e-11)


def test_search_limits_and_closed_endpoint(transport_pd: TransportPD) -> None:
    pd = transport_pd
    for options, status, power in [
        ({}, "not_reached", 0.8e-3),
        (dict(calibration_limit_w=0.4e-3), "calibration_limit", 0.4e-3),
        (dict(calibration_limit_w=0.4e-3, power_limit_w=0.2e-3), "power_limit", 0.2e-3),
    ]:
        result = find_transport_1db(pd, max_power_w=0.8e-3, **options)
        assert result.status == status and result.input_power_w is None
        assert result.last_valid_power_w == power
    assert (
        find_transport_1db(pd, max_power_w=2e-3, calibration_limit_w=1e-3).input_power_w
        == 1e-3
    )


def test_physical_limit_may_follow_a_crossing(transport_pd: TransportPD) -> None:
    pd = replace(
        transport_pd,
        loss_rate_per_s=0,
        screening_v_per_c=0,
        generation_responsivity_a_per_w=1,
    )
    result = find_transport_1db(pd, max_power_w=1.0)
    assert result.status == "out_of_range" and result.input_power_w is None
    assert result.last_valid_power_w == pytest.approx(0.15)
    assert result.detail and "reverse bias" in result.detail
    # The very first coarse step can already be outside the domain.
    rf = find_transport_1db(pd, max_power_w=5000, frequency_hz=50e9)
    assert rf.input_power_w is not None and rf.input_power_w < 0.15
    assert small_signal_compression_db(
        50e9, operating_point(rf.input_power_w, pd), pd
    ) == pytest.approx(1)


@pytest.mark.parametrize("height", [1.0, 1.00001, 1.2])
def test_refine_tangent_or_first_crossing(
    transport_pd: TransportPD, monkeypatch: pytest.MonkeyPatch, height: float
) -> None:
    center = 0.413

    def peak(freq, point, pd):
        return height - ((point.optical_power_w * 1e3 - center) / center) ** 2 * height

    monkeypatch.setattr(transport_rf, "small_signal_compression_db", peak)
    first = find_transport_1db(transport_pd, max_power_w=1e-3, frequency_hz=50e9)
    assert first.input_power_w == pytest.approx(
        center * (1 - np.sqrt(1 - 1 / height)) * 1e-3, abs=1e-11
    )


def test_solver_failure_is_not_a_missing_crossing(
    transport_pd: TransportPD, monkeypatch: pytest.MonkeyPatch
) -> None:
    def failed(*args, **kwargs):
        raise RuntimeError("iteration limit")

    monkeypatch.setattr(transport_rf, "brentq", failed)
    result = find_transport_1db(transport_pd, max_power_w=2e-3, frequency_hz=50e9)
    assert result.status == "not_converged" and result.detail == "iteration limit"
    assert result.input_power_w is None and 0 < result.last_valid_power_w < 0.330084e-3


def test_invalid_rf_settings(transport_pd: TransportPD) -> None:
    pt = operating_point(1e-3, transport_pd)
    with pytest.raises(ValueError, match="point and pd"):
        transport_bandwidth_hz(pt, replace(transport_pd, loss_rate_per_s=0))
    with pytest.raises(ValueError, match="frequency_hz"):
        small_signal_response_a_per_w(-1, pt, transport_pd)
    with pytest.raises(ValueError, match="frequency_hz"):
        small_signal_compression_db(0, pt, transport_pd)
    for key in ("max_power_w", "frequency_hz", "calibration_limit_w", "power_limit_w"):
        args = {"max_power_w": 1e-3, key: float("nan")}
        with pytest.raises(ValueError, match=key):
            find_transport_1db(transport_pd, **args)
