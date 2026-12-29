"""Conditional inversion and the two synthetic PD designs in the Level 2 note."""

from dataclasses import replace
from math import pi
from importlib import import_module
from pathlib import Path

import pytest

from oma_ber import (
    TransportConditions,
    TransportTargets,
    calibrate_transport_pd,
    find_transport_1db,
    operating_point,
    transport_bandwidth_hz,
)


@pytest.mark.parametrize(
    "loss_ps,length_nm,bandwidth_ghz,crossings_mw",
    [
        (8, 75.540908766, 62.376146, (0.445303, 0.330084, 0.243930)),
        (20, 67.281800226, 47.450868, (0.409500, 0.262325, 0.177626)),
    ],
)
def test_two_distinct_solutions(
    transport_conditions: TransportConditions,
    transport_targets: TransportTargets,
    loss_ps: float,
    length_nm: float,
    bandwidth_ghz: float,
    crossings_mw: tuple[float, ...],
) -> None:
    pd = calibrate_transport_pd(
        transport_conditions, transport_targets, loss_rate_per_s=1 / (loss_ps * 1e-12)
    )
    assert pd.extraction_length_m == pytest.approx(length_nm * 1e-9, rel=1e-9, abs=0)
    from_length = calibrate_transport_pd(
        transport_conditions,
        transport_targets,
        extraction_length_m=pd.extraction_length_m,
    )
    assert from_length.loss_rate_per_s == pytest.approx(pd.loss_rate_per_s)
    assert from_length.screening_v_per_c == pytest.approx(pd.screening_v_per_c)
    assert from_length.generation_responsivity_a_per_w == pytest.approx(
        pd.generation_responsivity_a_per_w
    )
    assert pd.responsivity_a_per_w == pytest.approx(0.9, rel=1e-6)
    assert transport_bandwidth_hz(operating_point(0, pd), pd) == pytest.approx(
        80e9, rel=1e-6
    )
    assert transport_bandwidth_hz(operating_point(0.5e-3, pd), pd) == pytest.approx(
        bandwidth_ghz * 1e9
    )
    at_dc = operating_point(1e-3, pd)
    assert at_dc.photocurrent_a == pytest.approx(0.9e-3 * 10 ** (-1 / 20), rel=1e-6)
    assert at_dc.dc_compression_db == pytest.approx(1.0)
    assert find_transport_1db(pd, max_power_w=1.5e-3).input_power_w == pytest.approx(
        1e-3
    )
    for freq, mw in zip((25e9, 50e9, 80e9), crossings_mw, strict=True):
        crossing = find_transport_1db(pd, max_power_w=2e-3, frequency_hz=freq)
        assert crossing.status == "reached"
        assert crossing.input_power_w == pytest.approx(mw * 1e-3, abs=1e-9, rel=0)


def test_nonunit_exponent_and_dark_drop(
    transport_conditions: TransportConditions, transport_targets: TransportTargets
) -> None:
    cfg = replace(transport_conditions, velocity_exponent=1.7, dark_current_a=1e-6)
    pd = calibrate_transport_pd(cfg, transport_targets, loss_rate_per_s=1e11)
    assert operating_point(1e-3, pd).dc_compression_db == pytest.approx(1.0)
    assert pd.responsivity_a_per_w == pytest.approx(0.9)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({}, "exactly one"),
        ({"loss_rate_per_s": 1e11, "extraction_length_m": 100e-9}, "exactly one"),
        ({"loss_rate_per_s": 0}, "loss_rate"),
        ({"loss_rate_per_s": 1e12}, "extraction rate"),
        ({"loss_rate_per_s": 2.5e11}, "PIN limit"),
        ({"extraction_length_m": 1e-9}, "loss_rate"),
        ({"extraction_length_m": float("inf")}, "extraction_length"),
    ],
)
def test_reject_missing_or_inconsistent_inputs(
    transport_conditions: TransportConditions,
    transport_targets: TransportTargets,
    kwargs: dict[str, float],
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        calibrate_transport_pd(transport_conditions, transport_targets, **kwargs)


def test_inconsistent_circuit(
    transport_conditions: TransportConditions, transport_targets: TransportTargets
) -> None:
    pd = transport_conditions
    for change, match in [
        (dict(total_capacitance_f=1 / (2 * pi * 80e9 * 60)), "total_capacitance_f"),
        (dict(total_capacitance_f=50e-15), "total_capacitance_f"),
        (dict(dc_path_resistance_ohm=2000), "junction bias"),
        (
            dict(built_in_voltage_v=0.1, dc_path_resistance_ohm=1800),
            "screening_v_per_c",
        ),
    ]:
        with pytest.raises(ValueError, match=match):
            calibrate_transport_pd(
                replace(pd, **change), transport_targets, loss_rate_per_s=1 / 8e-12
            )


def test_invalid_targets(transport_targets: TransportTargets) -> None:
    for name in ("dc_1db_input_power_w", "responsivity_a_per_w", "bandwidth_3db_hz"):
        with pytest.raises(ValueError, match=name):
            replace(transport_targets, **{name: 0})


def test_transport_example(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    example = import_module("examples.12_pd_transport")
    example.main()
    output = capsys.readouterr().out
    assert output.count("DC at 1 mW: 0.802126 mA, 1.000 dB compression") == 2
    assert "50 GHz | RF 1 dB input 0.330084 mW" in output
    assert "50 GHz | RF 1 dB input 0.262325 mW" in output
