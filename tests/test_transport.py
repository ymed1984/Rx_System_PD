"""DC charge balance, reverse-bias domain and local slope of the Level 2 PD."""

from dataclasses import replace
from math import inf, nan

import pytest

from oma_ber import (
    TransportConditions,
    TransportDomainError,
    TransportPD,
    operating_point,
)


def test_dark_point(transport_pd: TransportPD) -> None:
    cfg = replace(transport_pd.conditions, dark_current_a=5e-6)
    pd = replace(transport_pd, conditions=cfg)
    point = operating_point(0, pd)
    assert point.charge_c == point.photocurrent_a == point.dc_compression_db == 0
    assert point.junction_bias_v == pytest.approx(1.5 - 5e-6 * 10)
    assert point.field_v_per_m == pytest.approx((2 - 5e-6 * 10) / 400e-9)
    assert point.differential_responsivity_a_per_w == pd.responsivity_a_per_w


@pytest.mark.parametrize("power_w", [1e-12, 1e-6, 5e-4, 1e-3, 3e-3, 0.2])
@pytest.mark.parametrize("beta", [1.0, 1.6, 2.0])
def test_balance_and_dc_derivative(
    transport_pd: TransportPD, power_w: float, beta: float
) -> None:
    cfg = replace(transport_pd.conditions, velocity_exponent=beta, dark_current_a=2e-9)
    pd = replace(transport_pd, conditions=cfg)
    point = operating_point(power_w, pd)
    g = pd.generation_responsivity_a_per_w * power_w
    assert point.photocurrent_a + pd.loss_rate_per_s * point.charge_c == pytest.approx(
        g, rel=1e-9, abs=0
    )
    assert point.photocurrent_a == pytest.approx(
        point.charge_c * point.extraction_rate_per_s, rel=1e-10, abs=0
    )
    assert point.photocurrent_a / g == pytest.approx(point.collection_efficiency)
    assert 0 < point.collection_efficiency <= 1
    assert point.junction_bias_v == pytest.approx(
        cfg.dark_bias_v - point.photocurrent_a * cfg.dc_path_resistance_ohm
    )
    h = power_w * 1e-5
    above = operating_point(power_w + h, pd).photocurrent_a
    below = operating_point(power_w - h, pd).photocurrent_a
    assert point.differential_responsivity_a_per_w == pytest.approx(
        (above - below) / (2 * h), rel=1e-5, abs=1e-12
    )


def test_no_screening_and_series_drop(transport_pd: TransportPD) -> None:
    resistive = replace(transport_pd, screening_v_per_c=0)
    ideal = replace(
        resistive,
        conditions=replace(
            resistive.conditions, dc_path_resistance_ohm=0, series_resistance_ohm=0
        ),
    )
    point = operating_point(1e-3, ideal)
    assert point.photocurrent_a == pytest.approx(0.9e-3)
    assert point.dc_compression_db == pytest.approx(0, abs=1e-12)
    dropped = operating_point(1e-3, resistive)
    assert 0 < dropped.junction_bias_v < point.junction_bias_v
    assert 0 < dropped.photocurrent_a < point.photocurrent_a
    assert dropped.dc_compression_db > 0
    with pytest.raises(TransportDomainError, match="reverse bias"):
        operating_point(0.2, resistive)


def test_lossless_limit_and_no_finite_solution(transport_pd: TransportPD) -> None:
    cfg = replace(
        transport_pd.conditions, dc_path_resistance_ohm=0, series_resistance_ohm=0
    )
    pd = replace(
        transport_pd,
        conditions=cfg,
        loss_rate_per_s=0,
        generation_responsivity_a_per_w=1.0,
    )
    limit_w = (
        cfg.mobility_m2_per_v_s
        * (cfg.bias_v + cfg.built_in_voltage_v) ** 2
        / (pd.extraction_length_m * cfg.field_distance_m * pd.screening_v_per_c)
    )
    for power in [limit_w * 0.1, limit_w * (1 - 1e-7)]:
        point = operating_point(power, pd)
        assert point.photocurrent_a == pytest.approx(power)
        assert point.differential_responsivity_a_per_w == 1
        assert point.collection_efficiency == 1
        assert point.dc_compression_db == 0
    with pytest.raises(TransportDomainError, match="finite charge"):
        operating_point(limit_w, pd)


def test_lossless_reverse_bias_boundary(transport_pd: TransportPD) -> None:
    pd = replace(
        transport_pd,
        screening_v_per_c=0,
        loss_rate_per_s=0,
        generation_responsivity_a_per_w=1,
    )
    assert operating_point(0.1, pd).photocurrent_a == pytest.approx(0.1)
    with pytest.raises(TransportDomainError, match="reverse bias"):
        operating_point(0.15, pd)


@pytest.mark.parametrize(
    "field,value",
    [
        ("bias_v", 0),
        ("wavelength_m", nan),
        ("field_distance_m", 0),
        ("dc_path_resistance_ohm", 5),
        ("series_resistance_ohm", -1),
        ("load_ohm", 0),
        ("dark_current_a", -1),
        ("built_in_voltage_v", -1),
        ("total_capacitance_f", inf),
        ("mobility_m2_per_v_s", 0),
        ("velocity_exponent", 0),
        ("saturation_velocity_m_per_s", 0),
    ],
)
def test_invalid_conditions(
    transport_conditions: TransportConditions, field: str, value: float
) -> None:
    with pytest.raises(ValueError, match=field):
        replace(transport_conditions, **{field: value})


@pytest.mark.parametrize(
    "field,value",
    [
        ("generation_responsivity_a_per_w", 0),
        ("generation_responsivity_a_per_w", 1.26),
        ("extraction_length_m", nan),
        ("screening_v_per_c", -1),
        ("loss_rate_per_s", inf),
    ],
)
def test_invalid_pd(transport_pd: TransportPD, field: str, value: float) -> None:
    with pytest.raises(ValueError, match=field):
        replace(transport_pd, **{field: value})


def test_invalid_input_or_dark_drop(transport_pd: TransportPD) -> None:
    with pytest.raises(ValueError, match="bias_v"):
        replace(transport_pd.conditions, dark_current_a=0.15)
    for p in [-1e-12, nan, inf]:
        with pytest.raises(ValueError, match="optical_power_w"):
            operating_point(p, transport_pd)


def test_small_remaining_reverse_voltage(transport_pd: TransportPD) -> None:
    # A large DC drop leaves a very small positive voltage. Solving for
    # absolute charge and subtracting the boundary charge loses precision.
    cfg = replace(
        transport_pd.conditions,
        built_in_voltage_v=0,
        bias_v=0.1,
        dc_path_resistance_ohm=2500,
        field_distance_m=50e-9,
    )
    pd = replace(
        transport_pd,
        conditions=cfg,
        screening_v_per_c=0,
        extraction_length_m=10e-9,
        loss_rate_per_s=1e8,
    )
    pt = operating_point(0.035, pd)
    assert 0 < pt.junction_bias_v < 1e-7
    assert pt.junction_bias_v == pytest.approx(
        cfg.bias_v - pt.photocurrent_a * 2500, abs=1e-12
    )
