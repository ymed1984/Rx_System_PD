"""G, T10/T11. Independent DC and RF checks for a parallel dark branch."""

from dataclasses import replace
from importlib import import_module
from math import pi, sqrt
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import root

import oma_ber as ob

RX = ob.Receiver(50e9, 10e-12, -150, 100e9)
LEVELS = ob.nrz_levels_from_oma_er(ob.dbm_to_watt(-8), 6)


def law(gd=1e-3, *, minimum=0.0, intercept=1e-6):
    return ob.DarkCurrentModel(
        device_id="A",
        source="linear",
        temperature_k=300,
        voltages_v=(minimum, 2.0),
        currents_a=(intercept + gd * minimum, intercept + gd * 2),
    )


def coupled(pd, model, **changes):
    cfg = replace(pd.conditions, dark_current_a=None, dark_source=model, **changes)
    return replace(pd, conditions=cfg)


def provider(pd, acquisition):
    c = pd.conditions
    return ob.TransportPDProvider(
        pd,
        replace(
            acquisition.connection,
            dc_path_resistance_ohm=c.dc_path_resistance_ohm,
            series_resistance_ohm=c.series_resistance_ohm,
            load_ohm=c.load_ohm,
        ),
    )


@pytest.fixture(params=[8e-12, 20e-12], ids=["A", "B"])
def device(request, transport_conditions, transport_targets):
    return ob.calibrate_transport_pd(
        transport_conditions, transport_targets, loss_rate_per_s=1 / request.param
    )


def independent_solution(pd, power):
    # Direct 2x2 nonlinear solve, unknown mobile charge [fC] and Vj [V].
    # No use of equivalent resistance, operating_point or its field helpers.
    cfg = pd.conditions
    gen = pd.generation_responsivity_a_per_w * power

    def residual(z):
        charge, v = z[0] * 1e-15, z[1]
        u = cfg.built_in_voltage_v + v
        e = u**2 / (cfg.field_distance_m * (u + pd.screening_v_per_c * charge))
        drift = cfg.mobility_m2_per_v_s * e
        beta = cfg.velocity_exponent
        speed = drift / (1 + (drift / cfg.saturation_velocity_m_per_s) ** beta) ** (
            1 / beta
        )
        photo = charge * speed / pd.extraction_length_m
        total = photo + 1e-6 + 1e-3 * v
        return (
            (photo + pd.loss_rate_per_s * charge - gen) * 1e3,
            v + cfg.dc_path_resistance_ohm * total - cfg.bias_v,
        )

    solution = root(residual, (gen * 2e3, 1.4), tol=1e-12)
    assert np.linalg.norm(residual(solution.x)) < 1e-11
    return solution.x[0] * 1e-15, solution.x[1]


@pytest.mark.parametrize("rd", [0, 10, 60, 200])
def test_t10_independent_charge_voltage_derivative_and_rf_matrix(device, rd):
    pd = coupled(
        device, law(), dc_path_resistance_ohm=rd, series_resistance_ohm=10 if rd else 0
    )
    cfg = pd.conditions
    dark = ob.operating_point(0, pd)
    assert dark.charge_c == dark.photocurrent_a == dark.dark_subtracted_current_a == 0
    assert dark.junction_bias_v == pytest.approx((1.5 - rd * 1e-6) / (1 + rd * 1e-3))
    assert dark.differential_responsivity_a_per_w == pytest.approx(
        pd.responsivity_a_per_w
    )
    for power in (20e-6, 0.5e-3, 1e-3):
        x = ob.operating_point(power, pd)
        q, v = independent_solution(pd, power)
        assert x.charge_c == pytest.approx(q, rel=1e-11, abs=0)
        assert x.junction_bias_v == pytest.approx(v, rel=1e-12)
        assert x.total_current_a == pytest.approx(
            x.photocurrent_a + 1e-6 + 1e-3 * v, rel=1e-12, abs=0
        )
        assert x.junction_bias_v + rd * x.total_current_a == pytest.approx(
            1.5, rel=1e-13
        )
        assert x.photocurrent_a + pd.loss_rate_per_s * x.charge_c == pytest.approx(
            pd.generation_responsivity_a_per_w * power, rel=1e-13, abs=0
        )
        assert x.dark_subtracted_current_a == pytest.approx(
            x.total_current_a - dark.total_current_a, rel=1e-12, abs=0
        )
        dp = power * 1e-5
        slope = (
            ob.operating_point(power + dp, pd).total_current_a
            - ob.operating_point(power - dp, pd).total_current_a
        ) / (2 * dp)
        assert x.differential_responsivity_a_per_w == pytest.approx(slope, rel=2e-8)
        a, b = x.current_charge_derivative_per_s, x.current_voltage_derivative_siemens
        r = cfg.series_resistance_ohm + cfg.load_ohm
        bw = ob.transport_bandwidth_hz(x, pd)
        h0 = ob.small_signal_response_a_per_w(0, x, pd)
        if r == rd:
            assert h0.real == pytest.approx(slope, rel=2e-8)
        else:
            assert h0.real != pytest.approx(slope, rel=1e-4)
        for f in (0, 50e9, bw):
            s = 2j * pi * f
            # Linear charge balance and junction KCL for a 1 W perturbation.
            matrix = [
                [(s + a + pd.loss_rate_per_s) * 1e-12, -r * b],
                [-a * 1e-12, 1 + r * (1e-3 + b + s * cfg.total_capacitance_f)],
            ]
            _, ref = np.linalg.solve(matrix, [pd.generation_responsivity_a_per_w, 0])
            h = ob.small_signal_response_a_per_w(f, x, pd)
            assert h == pytest.approx(ref, rel=1e-12)
        assert abs(ob.small_signal_response_a_per_w(bw, x, pd) / h0) == pytest.approx(
            1 / sqrt(2), rel=1e-13
        )


def test_t10_linear_limit_matches_f_junction_table(transport_pd, acquisition):
    connection = replace(acquisition.connection, dc_path_resistance_ohm=60)
    table = ob.DarkIVTable(
        acquisition=replace(acquisition, connection=connection),
        voltage_plane="junction",
        current_sign="reverse_negative",
        voltages_v=(0, 1, 2),
        currents_a=(-1e-6, -1.001e-3, -2.001e-3),
    )
    pd = coupled(
        replace(
            transport_pd,
            loss_rate_per_s=0,
            screening_v_per_c=0,
            generation_responsivity_a_per_w=0.9,
        ),
        table.junction_model(1),
        dc_path_resistance_ohm=60,
    )
    p = ob.TransportPDProvider(pd, connection)
    levels = ob.nrz_levels_from_oma_er(1e-3, 6)
    case = p.evaluate(levels, frequency_hz=0)
    assert case.delta_i_a == pytest.approx(0.9e-3 / 1.06, rel=1e-13)
    assert case.response.signal_gain == pytest.approx(1)
    for level in (case.level0, case.level1):
        ref = table.solve_linear_dc(level.optical_power_w, 0.9)
        assert level.total_current_a == pytest.approx(ref.total_current_a)
        assert level.decision_current_a == pytest.approx(ref.dark_subtracted_current_a)
        assert level.differential_responsivity_a_per_w == pytest.approx(
            ref.dc_slope_a_per_w
        )
        assert level.dark_point.junction_bias_v == pytest.approx(ref.junction_bias_v)
        assert level.dark_point.area_current_a is None
    with pytest.raises(ValueError, match="already includes"):
        replace(table, voltage_plane="terminal").junction_model()
    for segment in (-1, 2, True):
        with pytest.raises(ValueError):
            table.junction_model(segment)


def test_t10_t11_constant_branch_returns_fixed_results(device, acquisition):
    fixed = replace(device, conditions=replace(device.conditions, dark_current_a=1e-6))
    branch = coupled(device, law(0))
    direct, other = provider(fixed, acquisition), provider(branch, acquisition)
    assert direct.range_for_er(6, frequency_hz=50e9) == other.range_for_er(
        6, frequency_hz=50e9
    )
    for levels in (LEVELS, ob.nrz_levels_from_average_er(0.5e-3, 6)):
        x = direct.evaluate(levels, frequency_hz=50e9)
        y = other.evaluate(levels, frequency_hz=50e9)
        assert x.delta_i_a == y.delta_i_a
        assert x.response == y.response
        assert ob.evaluate_receiver(
            x, RX, expected=direct.connection
        ) == ob.evaluate_receiver(y, RX, expected=other.connection)
    expected = 0.330084 if device.loss_rate_per_s == 1 / 8e-12 else 0.262325
    zero = coupled(device, law(0, intercept=0))
    answer = ob.find_transport_1db(zero, max_power_w=1e-3, frequency_hz=50e9)
    assert answer.input_power_w * 1e3 == pytest.approx(expected, abs=5e-7)


def test_t10_decision_noise_and_small_swing(device, acquisition):
    pd = coupled(device, law(), dc_path_resistance_ohm=60)
    p = provider(pd, acquisition)
    case = p.evaluate(LEVELS, frequency_hz=50e9)
    rx = ob.evaluate_receiver(case, RX, expected=p.connection)
    low, high = case.level0, case.level1
    baseline = p.evaluate_dc(0).total_current_a
    pure = high.photocurrent_a - low.photocurrent_a
    assert high.dark_current_a < low.dark_current_a < baseline
    assert case.delta_i_a == pytest.approx(pure / 1.06)
    assert case.delta_i_a == pytest.approx(high.total_current_a - low.total_current_a)
    assert rx.mu0_a == pytest.approx(
        low.total_current_a - baseline + (case.delta_i_a - rx.effective_delta_i_a) / 2
    )
    assert rx.noise_budget.pd_noise_transfer == 1.0
    for level, terms in [(low, rx.noise_budget.level0), (high, rx.noise_budget.level1)]:
        assert terms.dark_shot_rms_a == pytest.approx(
            sqrt(2 * ob.Q_E * level.dark_current_a * 50e9), rel=1e-13, abs=0
        )
        assert terms.photo_shot_rms_a == pytest.approx(
            sqrt(2 * ob.Q_E * level.photocurrent_a * 50e9), rel=1e-13, abs=0
        )
        assert terms.rin_rms_a == pytest.approx(
            level.differential_responsivity_a_per_w
            * level.optical_power_w
            * sqrt(1e-15 * 50e9),
            rel=1e-13,
            abs=0,
        )
    with pytest.raises(ValueError, match="delta_i_a"):
        replace(case, delta_i_a=pure)
    with pytest.raises(ValueError, match="same dark"):
        replace(case, level1=replace(high, dark_point=None))
    with pytest.raises(ValueError, match="dark_point"):
        replace(high, dark_current_a=low.dark_current_a)
    tiny = ob.nrz_levels_from_average_er(1e-4, 1e-12)
    result = p.evaluate(tiny)
    assert result.delta_i_a / tiny.oma_w == pytest.approx(
        p.evaluate_dc(1e-4).differential_responsivity_a_per_w, rel=1e-12
    )


def test_t08c_not_reached_at_included_calibration_edge(device, acquisition):
    pd = coupled(device, law(1e-4, minimum=1.495))
    p = provider(pd, acquisition)
    result = ob.receiver_oma_intervals_dbm(
        1e-12,
        6,
        p,
        RX,
        -20,
        1,
        expected=acquisition.connection,
        limit_to_saturation=True,
    )
    assert result.status == "completed"
    (window,) = result.intervals
    assert window.upper_closed and window.upper_reasons == {"calibration"}
    (edge,) = result.pd_range.level1.intervals
    assert (
        edge.upper_closed and ob.operating_point(edge.upper_w, pd).dc_compression_db < 1
    )
    diag = ob.static_p1_diagnostics(
        ob.nrz_levels_from_p1_er(edge.upper_w, 6),
        p,
        expected=acquisition.connection,
        frequency_hz=50e9,
    )
    assert diag.pd_range == result.pd_range
    assert diag.pd_range.static_p1_status == "not_reached"
    assert diag.pd_range.static_p1_w is diag.static_p1_margin_db is None


def test_t10_closed_calibration_and_open_physical_limit(device, acquisition):
    pd = coupled(device, law(1e-4, minimum=1.49))
    p = provider(pd, acquisition)
    domain = p.range_for_er(6, frequency_hz=50e9)
    top = domain.level1.intervals[0]
    assert top.upper_reason == "calibration" and top.upper_closed
    assert p.evaluate_dc(top.upper_w).dark_point.junction_bias_v == pytest.approx(1.49)
    assert ob.operating_point(
        domain.static_p1_w, pd
    ).dc_compression_db == pytest.approx(1)
    with pytest.raises(ob.TransportPointError, match="calibration"):
        p.evaluate_dc(top.upper_w * (1 + 1e-6))
    result = ob.receiver_oma_intervals_dbm(
        1e-12, 6, p, RX, -20, 1, expected=p.connection
    )
    assert result.status == "completed"
    assert result.intervals[0].upper_reasons == {"calibration"}
    assert result.intervals[0].upper_closed
    assert ob.nrz_levels_from_oma_er(
        ob.dbm_to_watt(result.intervals[0].upper_dbm), 6
    ).p1_w == pytest.approx(top.upper_w)
    lossless = replace(coupled(device, law()), loss_rate_per_s=0, screening_v_per_c=0)
    data = provider(lossless, acquisition).range_for_er(6).level1.intervals[0]
    assert data.upper_reason == "physical_limit" and not data.upper_closed
    assert data.upper_w == pytest.approx(
        (1.5 / 10 - 1e-6) / device.generation_responsivity_a_per_w
    )
    assert ob.operating_point(data.upper_w * (1 - 1e-8), lossless).junction_bias_v > 0
    with pytest.raises(ob.TransportDomainError):
        ob.operating_point(data.upper_w * (1 + 1e-8), lossless)


def test_t10_reject_double_sources_and_incompatible_conditions(
    transport_pd, acquisition, transport_targets
):
    cfg = transport_pd.conditions
    for invalid in (
        dict(dark_source=law()),
        dict(dark_current_a=None),
        dict(dark_current_a=1e-9, dark_source=law()),
        dict(dark_current_a=None, dark_source="unset"),
    ):
        with pytest.raises(ValueError):
            replace(cfg, **invalid)
    with pytest.raises(ValueError, match="bias_v"):
        coupled(transport_pd, law(intercept=0.2))
    with pytest.raises(ValueError, match="calibrated"):
        coupled(transport_pd, law(minimum=1.499))
    pd = coupled(transport_pd, law())
    with pytest.raises(ValueError, match="temperature"):
        ob.TransportPDProvider(pd, replace(acquisition.connection, temperature_k=330))
    with pytest.raises(ValueError, match="fixed"):
        ob.calibrate_transport_pd(
            pd.conditions, transport_targets, loss_rate_per_s=pd.loss_rate_per_s
        )
    sample = ob.TransportSample(
        bias_v=1.5,
        average_power_w=1e-3,
        photocurrent_a=1e-3,
        sigma_current_a=1e-6,
        responses=(
            ob.TransportResponse(
                frequency_hz=50e9,
                response_a_per_w=0.5 - 0.2j,
                sigma_real_a_per_w=1e-3,
                sigma_imag_a_per_w=1e-3,
            ),
        ),
    )
    with pytest.raises(ValueError, match="fixed"):
        ob.fit_transport_pd([sample], [pd])


@pytest.mark.parametrize("name,expected", [("A", -13.403937), ("B", -13.397425)])
def test_t11_unseen_geometry_propagates_to_oma(name, expected, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    demo = import_module("examples.20_dark_current_physics")
    pd = demo.devices()[name]
    model = demo.branch(name, 300)
    predicted = ob.TransportPDProvider(coupled(pd, model), demo.EXPECTED)
    truth = replace(law(14.8e-6, intercept=12.4e-6), device_id=name)
    reference = ob.TransportPDProvider(coupled(pd, truth), demo.EXPECTED)
    assert demo.sensitivity_dbm(predicted) == pytest.approx(expected, abs=5e-7)
    assert demo.sensitivity_dbm(predicted) == pytest.approx(
        demo.sensitivity_dbm(reference), abs=1e-10
    )


def test_t10_arithmetic_roundoff_does_not_close_the_physical_boundary(
    transport_pd, acquisition
):
    pd = replace(
        coupled(transport_pd, law(1e-4)), loss_rate_per_s=0, screening_v_per_c=0
    )
    p = provider(pd, acquisition)
    bound = p.range_for_er(6).level1.intervals[0]
    assert not bound.upper_closed
    with pytest.raises(ob.TransportPointError, match="physical_limit"):
        p.evaluate_dc(bound.upper_w)
    # The calibration edge at a positive voltage is included, including in RF compression searches.
    limited = coupled(transport_pd, law(1e-4, minimum=1.498))
    limit = provider(limited, acquisition).range_for_er(6).level1.intervals[0].upper_w
    for hz in (None, 50e9):
        search = ob.find_transport_1db(limited, max_power_w=1e-3, frequency_hz=hz)
        assert (
            search.status == "calibration_limit" and search.last_valid_power_w == limit
        )


def test_t10_only_matching_illuminated_psd_replaces_both_shot_sources(
    transport_pd, acquisition
):
    p = provider(coupled(transport_pd, law()), acquisition)
    case = p.evaluate(LEVELS, frequency_hz=50e9)
    dark = ob.CurrentPSD(
        acquisition=acquisition,
        optical_power_w=0,
        components="dark",
        dark_invariant=True,
        plane="pd_current",
        floor="removed",
        unit="A^2/Hz",
        sidedness="one",
        independent=True,
        dc_excluded=True,
        frequencies_hz=(0, 50e9),
        densities_a2_per_hz=(1e-24,) * 2,
    )
    with pytest.raises(ValueError, match="invariant"):
        ob.evaluate_receiver(
            case,
            RX,
            expected=p.connection,
            measured_psd=ob.MeasuredPSD(level0=dark, level1=dark),
        )

    def spectrum(level, role):
        return replace(
            dark,
            optical_power_w=level.optical_power_w,
            level=role,
            components="photo_dark",
            dark_invariant=False,
            densities_a2_per_hz=(2 * ob.Q_E * level.total_current_a,) * 2,
        )

    pair = ob.MeasuredPSD(
        level0=spectrum(case.level0, "P0"), level1=spectrum(case.level1, "P1")
    )
    measured = ob.evaluate_receiver(case, RX, expected=p.connection, measured_psd=pair)
    white = ob.evaluate_receiver(case, RX, expected=p.connection)
    assert measured.q_rx == pytest.approx(white.q_rx, rel=1e-13)
    assert measured.noise_budget.level1.dark_shot_rms_a is None
