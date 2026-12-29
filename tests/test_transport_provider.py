"""E single-point acceptance, T03/T06/T07/T11 and H04 failure categories."""

from dataclasses import replace
from importlib import import_module
from math import erfc, hypot, inf, nan, pi, sqrt
from pathlib import Path

import pytest

import oma_ber as ob
import oma_ber.transport_provider as provider_module

# Receiver requirements are specified separately from the calibration.
EXPECTED = ob.Connection(
    optical_plane="PD input",
    electrical_plane="load current",
    circuit_id="20fF",
    bias_v=1.5,
    dc_path_resistance_ohm=10,
    series_resistance_ohm=10,
    load_ohm=50,
    temperature_k=300,
    wavelength_m=1550e-9,
)
RX = ob.Receiver(50e9, 10e-12, -150.0, symbol_rate_baud=100e9)
LEVELS = ob.nrz_levels_from_average_er(0.5e-3, 6)


@pytest.fixture(params=[("A", 8e-12), ("B", 20e-12)])
def device(request, transport_conditions, transport_targets):
    name, lifetime = request.param
    pd = ob.calibrate_transport_pd(
        transport_conditions, transport_targets, loss_rate_per_s=1 / lifetime
    )
    return name, pd


def provider_for(pd: ob.TransportPD, **changes: float) -> ob.TransportPDProvider:
    # Only circuit conditions change. Never refit the transport coefficients.
    return ob.TransportPDProvider(
        replace(pd, conditions=replace(pd.conditions, **changes)),
        replace(EXPECTED, **changes),
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("load_ohm", 75),
        ("bias_v", 1.8),
        ("wavelength_m", 1310e-9),
        ("dc_path_resistance_ohm", 60),
        ("series_resistance_ohm", 5),
    ],
)
def test_t03_provider_checks_acquisition_conditions(transport_pd, field, value):
    with pytest.raises(ValueError, match=field):
        ob.TransportPDProvider(transport_pd, replace(EXPECTED, **{field: value}))


def test_t03_load_requires_new_response_and_both_rx_checks(transport_pd):
    base = provider_for(transport_pd).evaluate(LEVELS, frequency_hz=50e9)
    other = provider_for(transport_pd, load_ohm=75).evaluate(LEVELS, frequency_hz=50e9)
    assert base.delta_i_a == other.delta_i_a
    assert abs(base.response.response_a_per_w) == pytest.approx(
        0.636835960586, rel=1e-9
    )
    assert abs(other.response.response_a_per_w) == pytest.approx(
        0.599403341315, rel=1e-9
    )
    for fn in (ob.receiver_noise_budget, ob.evaluate_receiver):
        for field, value in (
            ("load_ohm", 75),
            ("temperature_k", 310),
            ("circuit_id", "30fF"),
            ("optical_plane", "tx"),
            ("electrical_plane", "junction"),
        ):
            with pytest.raises(ValueError, match=field):
                fn(base, RX, expected=replace(EXPECTED, **{field: value}))
        fn(other, RX, expected=replace(EXPECTED, load_ohm=75))
    with pytest.raises(ValueError, match="load_ohm"):
        replace(base, response=other.response)
    with pytest.raises(ValueError, match="average_power_w"):
        replace(base, response=replace(base.response, average_power_w=LEVELS.p1_w))
    with pytest.raises(ValueError, match="frequency_hz"):
        ob.evaluate_receiver(
            base, replace(RX, symbol_rate_baud=160e9), expected=EXPECTED
        )


def test_t03_t06_manual_loaded_case_and_single_gain(transport_pd):
    case = provider_for(transport_pd).evaluate(LEVELS, frequency_hz=50e9)

    def manual_point(power_w):
        p = ob.operating_point(power_w, transport_pd)
        return ob.PDLevel(
            optical_power_w=power_w,
            photocurrent_a=p.photocurrent_a,
            dark_current_a=0,
            differential_responsivity_a_per_w=p.differential_responsivity_a_per_w,
            connection=EXPECTED,
        )

    p0, p1 = manual_point(LEVELS.p0_w), manual_point(LEVELS.p1_w)
    avg = ob.operating_point(0.5e-3, transport_pd)
    h = ob.small_signal_response_a_per_w(50e9, avg, transport_pd)
    manual = ob.PDCase(
        levels=LEVELS,
        level0=p0,
        level1=p1,
        delta_i_a=p1.photocurrent_a - p0.photocurrent_a,
        reference_responsivity_a_per_w=0.9,
        source="manual",
        response=ob.PDResponse(
            average_power_w=0.5e-3,
            frequency_hz=50e9,
            bandwidth_3db_hz=None,
            connection=EXPECTED,
            response_a_per_w=h,
            dc_slope_a_per_w=avg.differential_responsivity_a_per_w,
        ),
    )
    assert case.response.applied_poles == ("transport", "rc")
    assert case.response.bandwidth_3db_hz == pytest.approx(62.37614605388e9, rel=1e-9)
    assert case.response.dc_slope_a_per_w == pytest.approx(0.809606481669, rel=1e-9)
    assert h == pytest.approx(0.381761480297 - 0.509723663231j, rel=1e-9)
    r = ob.evaluate_receiver(case, RX, expected=EXPECTED)
    assert r == ob.evaluate_receiver(manual, RX, expected=EXPECTED)
    assert r.signal_method == "loaded_complex"
    assert r.bandwidth_gain == pytest.approx(0.786599385016, rel=1e-9)
    assert r.effective_delta_i_a == pytest.approx(379.8521649615e-6, rel=1e-9, abs=0)
    assert r.mu0_a + r.mu1_a == pytest.approx(
        p0.photocurrent_a + p1.photocurrent_a, rel=1e-12
    )
    assert r.ber_underflow and r.ber_from_q_underflow
    # The RF half-power bandwidth is not another filter.
    assert replace(case.response, bandwidth_3db_hz=1e9).signal_gain == r.bandwidth_gain

    class RepeatedRC(ob.PDResponse):
        applied_poles = ("transport", "rc", "rc")

    repeated = RepeatedRC(**vars(case.response))
    with pytest.raises(ValueError, match="applied_poles"):
        ob.evaluate_receiver(replace(case, response=repeated), RX, expected=EXPECTED)


def test_t06_dc_path_rf_zero_and_omission(device):
    name, pd = device
    provider = provider_for(pd)
    dark = provider.evaluate_dc(0)
    assert dark.photocurrent_a == dark.dark_current_a == 0
    assert dark.differential_responsivity_a_per_w == pytest.approx(0.9)
    skipped = provider.evaluate(LEVELS)
    zero = provider.evaluate(LEVELS, frequency_hz=0)
    same = provider_for(pd, dc_path_resistance_ohm=60).evaluate(LEVELS, frequency_hz=0)
    assert same.response.signal_gain == pytest.approx(1.0, rel=1e-12)
    assert zero.response.signal_gain == pytest.approx(
        {"A": 0.998304419697, "B": 0.998663293592}[name], rel=1e-9
    )
    assert (
        skipped.response.signal_gain == 1 and skipped.response.response_a_per_w is None
    )
    assert skipped.response.applied_poles == ()
    assert skipped.level0 == zero.level0 and skipped.level1 == zero.level1
    assert ob.receiver_noise_budget(
        skipped, RX, expected=EXPECTED
    ) == ob.receiver_noise_budget(zero, RX, expected=EXPECTED)
    dc = replace(RX, symbol_rate_baud=None)
    assert (
        ob.evaluate_receiver(skipped, dc, expected=EXPECTED).effective_delta_i_a
        == skipped.delta_i_a
    )
    for case, rx in ((zero, RX), (zero, dc), (skipped, RX)):
        with pytest.raises(ValueError, match="frequency_hz"):
            ob.evaluate_receiver(case, rx, expected=EXPECTED)


def test_t06_low_input_two_poles_and_small_swing_limit(device):
    _, pd = device
    provider = provider_for(pd)
    weak = provider.evaluate(ob.nrz_levels_from_oma_er(1e-16, 6), frequency_hz=50e9)
    w = 2 * pi * 50e9
    rc = pd.conditions.rf_resistance_ohm * pd.conditions.total_capacitance_f
    rate = pd.dark_extraction_rate_per_s + pd.loss_rate_per_s
    assert weak.response.signal_gain == pytest.approx(
        1 / hypot(1, w * rc) / hypot(1, w / rate), rel=1e-10
    )
    assert weak.response.signal_gain == pytest.approx(0.860590522170, rel=1e-9)
    assert weak.delta_i_a == pytest.approx(0.9e-16, rel=1e-10, abs=0)
    for er in (1e-5, 1e-9, 1e-14, 1e-15):
        levels = ob.nrz_levels_from_average_er(0.5e-3, er)
        case = provider.evaluate(levels, frequency_hz=50e9)
        r = ob.evaluate_receiver(case, RX, expected=EXPECTED)
        assert r.q_rx > 0 and case.delta_i_a > 0
        assert case.delta_i_a / levels.oma_w == pytest.approx(
            case.response.dc_slope_a_per_w, rel=1e-9
        )
        assert r.effective_delta_i_a / levels.oma_w == pytest.approx(
            abs(case.response.response_a_per_w), rel=1e-9
        )
        assert r.mu0_a <= r.threshold_a <= r.mu1_a


def test_t06_loaded_metadata_and_zero_slope(transport_pd):
    case = provider_for(transport_pd).evaluate(LEVELS, frequency_hz=50e9)
    for change in (
        dict(response_a_per_w=None),
        dict(dc_slope_a_per_w=None),
        dict(dc_slope_a_per_w=-1),
        dict(frequency_hz=None),
        dict(has_bandwidth_curve=True),
        dict(response_a_per_w=complex(nan, 0)),
        dict(response_a_per_w=complex(0, inf)),
    ):
        with pytest.raises(ValueError):
            replace(case.response, **change)
    flat = replace(case, response=replace(case.response, dc_slope_a_per_w=0))
    with pytest.raises(ob.NRZDomainError, match="dc_slope"):
        ob.evaluate_receiver(flat, RX, expected=EXPECTED)
    assert flat.response.response_a_per_w == case.response.response_a_per_w


def test_t07_t11_reference_ber_differential_rin_and_calibration(device):
    name, pd = device
    provider = provider_for(pd)
    trial = ob.OpticalInput(
        source_plane="pd", purpose="NRZ", oma_w=ob.dbm_to_watt(-8), er_db=6
    )
    case = provider.evaluate(trial, frequency_hz=50e9)
    assert case.optical_input == trial and case.static_p1_margin_db is None
    assert case.level0 == provider.evaluate_dc(trial.levels.p0_w)
    assert case.level1 == provider.evaluate_dc(trial.levels.p1_w)
    opt = ob.evaluate_receiver(case, RX, expected=EXPECTED)
    mid = ob.evaluate_receiver(case, RX, expected=EXPECTED, optimize_threshold=False)
    expected = {
        "A": (
            21.29527021234,
            6.23056879931e-101,
            1.25065793166e-80,
            6.27900204283e-101,
            0.330084e-3,
        ),
        "B": (
            21.09010505169,
            4.86349700003e-99,
            6.15418062026e-79,
            4.90218199537e-99,
            0.262325e-3,
        ),
    }[name]
    assert (opt.q_rx, opt.ber, mid.ber, opt.ber_from_q) == pytest.approx(
        expected[:4], rel=1e-6, abs=0
    )
    assert opt.ber < mid.ber and opt.mu0_a < opt.threshold_a < mid.threshold_a
    sigmas = []
    for point, noise in (
        (case.level0, opt.noise_budget.level0),
        (case.level1, opt.noise_budget.level1),
    ):
        p = point.optical_power_w
        step = p * 1e-5
        slope = (
            ob.operating_point(p + step, pd).photocurrent_a
            - ob.operating_point(p - step, pd).photocurrent_a
        ) / (2 * step)
        assert noise.rin_rms_a == pytest.approx(
            slope * p * sqrt(1e-15 * 50e9), rel=1e-8, abs=0
        )
        assert noise.dark_shot_rms_a == 0
        sigmas.append(
            sqrt(
                50e9
                * (2 * ob.Q_E * point.photocurrent_a + 1e-22 + (p * slope) ** 2 * 1e-15)
            )
        )
    for r in (opt, mid):
        z0 = (r.threshold_a - r.mu0_a) / sigmas[0]
        z1 = (r.mu1_a - r.threshold_a) / sigmas[1]
        assert r.ber == pytest.approx(
            (erfc(z0 / sqrt(2)) + erfc(z1 / sqrt(2))) / 4, rel=1e-6, abs=0
        )
    rf = ob.find_transport_1db(pd, frequency_hz=50e9, max_power_w=1.5e-3)
    assert rf.input_power_w == pytest.approx(expected[4], abs=1e-9, rel=0)
    assert provider.pd == pd


def test_fixed_dark_drop_and_endpoint_noise(transport_pd):
    pd = replace(
        transport_pd, conditions=replace(transport_pd.conditions, dark_current_a=1e-6)
    )
    provider = provider_for(pd)
    dark = provider.evaluate_dc(0.0)
    assert dark.total_current_a == 1e-6 and dark.photocurrent_a == 0
    case = provider.evaluate(LEVELS, frequency_hz=50e9)
    budget = ob.receiver_noise_budget(case, RX, expected=EXPECTED)
    for point, terms in ((case.level0, budget.level0), (case.level1, budget.level1)):
        raw = ob.operating_point(point.optical_power_w, pd)
        assert raw.junction_bias_v == pytest.approx(
            1.5 - 10 * point.total_current_a, abs=1e-12, rel=0
        )
        assert raw.photocurrent_a + pd.loss_rate_per_s * raw.charge_c == pytest.approx(
            pd.generation_responsivity_a_per_w * point.optical_power_w, rel=1e-9, abs=0
        )
        assert terms.dark_shot_rms_a == pytest.approx(
            sqrt(2 * ob.Q_E * 1e-6 * 50e9), rel=1e-12, abs=0
        )
        assert terms.photo_shot_rms_a == pytest.approx(
            sqrt(2 * ob.Q_E * raw.photocurrent_a * 50e9), rel=1e-12, abs=0
        )


def test_h04_nrz_limit_keeps_rf_and_noise(device):
    name, pd = device
    provider = provider_for(pd, dc_path_resistance_ohm=500)
    expected = replace(EXPECTED, dc_path_resistance_ohm=500)
    rx = replace(RX, symbol_rate_baud=2e9)
    boundary_w = {"A": 8.110663694e-6, "B": 18.880586445e-6}[name]
    low = provider.evaluate(
        ob.nrz_levels_from_average_er(boundary_w * (1 - 1e-7), 6), frequency_hz=1e9
    )
    assert ob.evaluate_receiver(low, rx, expected=expected).bandwidth_gain < 1
    high = provider.evaluate(
        ob.nrz_levels_from_average_er(boundary_w * (1 + 1e-7), 6), frequency_hz=1e9
    )
    with pytest.raises(ob.NRZDomainError):
        ob.evaluate_receiver(high, rx, expected=expected)
    case = provider.evaluate(LEVELS, frequency_hz=1e9)
    assert case.response.signal_gain == pytest.approx(
        {"A": 1.021086221946, "B": 1.018971956511}[name], rel=1e-9
    )
    with pytest.raises(ob.NRZDomainError, match="signal_gain") as error:
        ob.evaluate_receiver(case, rx, expected=expected)
    assert error.value.response is case.response
    assert abs(case.response.response_a_per_w) > 0
    assert ob.receiver_noise_budget(case, rx, expected=expected).level0.total_rms_a > 0


def test_h04_physical_limit_records_first_failed_input(device):
    name, pd = device
    # Stress the DC path only. A and B retain the example 12 coefficients.
    provider = provider_for(pd, dc_path_resistance_ohm=50000)
    last = provider.evaluate(ob.nrz_levels_from_average_er(20e-6, 6), frequency_hz=80e9)
    assert last.response.signal_gain < 1
    limit = {"A": 40.409930026e-6, "B": 37.261104136e-6}[name]
    # At Vj = 0 and velocity exponent 1 the velocity law can be inverted
    # independently using the limiting current and the built-in field.
    cfg = provider.pd.conditions
    current = cfg.dark_bias_v / cfg.dc_path_resistance_ohm
    u = cfg.built_in_voltage_v
    k = current * pd.extraction_length_m / (cfg.mobility_m2_per_v_s * u**2)
    charge = (
        k
        * (
            cfg.field_distance_m * u
            + cfg.mobility_m2_per_v_s * u**2 / cfg.saturation_velocity_m_per_s
        )
        / (1 - k * cfg.field_distance_m * pd.screening_v_per_c)
    )
    assert (
        current + pd.loss_rate_per_s * charge
    ) / pd.generation_responsivity_a_per_w == pytest.approx(limit, rel=1e-9, abs=0)
    inside = provider.evaluate(
        ob.nrz_levels_from_p1_er(limit * (1 - 1e-7), 6), frequency_hz=80e9
    )
    assert inside.response.signal_gain < 1
    with pytest.raises(ob.TransportPointError, match="level1.*reverse bias"):
        provider.evaluate(
            ob.nrz_levels_from_p1_er(limit * (1 + 1e-7), 6), frequency_hz=80e9
        )
    for avg, stage, key in (
        (26e-6, "level1", "p1_w"),
        (45e-6, "average", "pavg_w"),
        (110e-6, "level0", "p0_w"),
    ):
        levels = ob.nrz_levels_from_average_er(avg, 6)
        with pytest.raises(ob.TransportPointError, match="reverse bias") as error:
            provider.evaluate(levels, frequency_hz=80e9)
        assert error.value.stage == stage
        assert error.value.optical_power_w == getattr(levels, key)
    # With RF skipped the invalid high endpoint still cannot be used.
    with pytest.raises(ob.TransportPointError, match="level1"):
        provider.evaluate(ob.nrz_levels_from_average_er(45e-6, 6))


@pytest.mark.parametrize(
    "stage,power_w",
    [("level0", LEVELS.p0_w), ("average", LEVELS.pavg_w), ("level1", LEVELS.p1_w)],
)
def test_h04_unresolved_point_is_not_a_physical_boundary(
    transport_pd, monkeypatch, stage, power_w
):
    def fail_at_input(power, pd):
        if power == power_w:
            raise RuntimeError("solver did not converge")
        return ob.operating_point(power, pd)

    monkeypatch.setattr(provider_module, "operating_point", fail_at_input)
    with pytest.raises(ob.TransportConvergenceError, match="did not converge") as error:
        provider_for(transport_pd).evaluate(LEVELS, frequency_hz=50e9)
    assert error.value.stage == stage and error.value.optical_power_w == power_w
    assert not isinstance(error.value, ob.TransportDomainError)


def test_h04_unresolved_quadrature_never_uses_subtracted_swing(
    transport_pd, monkeypatch
):
    monkeypatch.setattr(
        provider_module,
        "quad",
        lambda *args, **kwargs: (1.0, 1.0, {}, "quadrature failed"),
    )
    with pytest.raises(
        ob.TransportConvergenceError, match="quadrature failed"
    ) as error:
        provider_for(transport_pd).evaluate(
            ob.nrz_levels_from_average_er(0.5e-3, 1e-12)
        )
    assert error.value.stage == "swing"


def test_h04_nonfinite_rf_is_unresolved(transport_pd):
    with pytest.raises(ob.TransportConvergenceError, match="average") as error:
        provider_for(transport_pd).evaluate(LEVELS, frequency_hz=1e308)
    assert error.value.optical_power_w == LEVELS.pavg_w


def test_invalid_provider_and_inputs(transport_pd):
    for pd, connection in ((None, EXPECTED), (transport_pd, None)):
        with pytest.raises(ValueError):
            ob.TransportPDProvider(pd, connection)
    provider = provider_for(transport_pd)
    for bad in (-1.0, nan, inf):
        with pytest.raises(ValueError, match="frequency_hz"):
            provider.evaluate(LEVELS, frequency_hz=bad)
        with pytest.raises(ValueError, match="optical_power_w"):
            provider.evaluate_dc(bad)
    with pytest.raises(ValueError, match="pavg_w"):
        provider.evaluate(replace(LEVELS, pavg_w=LEVELS.p0_w))


def test_example_16(monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    example = import_module("examples.16_transport_receiver")
    assert capsys.readouterr().out == ""
    example.main()
    output = capsys.readouterr().out
    assert output.count("BER アンダーフロー") == 2
    assert "BER 6.230569e-101" in output and "BER 4.863497e-99" in output
    assert output.count("NRZ 近似の適用外") == 2


def test_t11_example_13_fit_is_reused_at_unused_bias(device, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    example = import_module("examples.13_fit_pd_transport")
    name, truth = device
    samples = example.synthetic_samples(truth, {"A": 1201, "B": 1202}[name])
    assert {s.bias_v for s in samples} == {1.2, 1.8}
    result = ob.fit_transport_pd(samples, example.starting_devices())
    assert result.rank == 4 and len(result.trials) == 3
    assert result.pd.conditions.bias_v == EXPECTED.bias_v == 1.5
    provider = ob.TransportPDProvider(result.pd, connection=EXPECTED)
    trial = ob.nrz_levels_from_oma_er(ob.dbm_to_watt(-8), 6)
    first = provider.evaluate(trial, frequency_hz=50e9)
    provider.evaluate(LEVELS, frequency_hz=50e9)
    assert provider.evaluate(trial, frequency_hz=50e9) == first
    rx = ob.evaluate_receiver(first, RX, expected=EXPECTED)
    assert rx.q_rx == pytest.approx({"A": 21.30055, "B": 21.09074}[name], rel=1e-5)
    assert provider.pd is result.pd
