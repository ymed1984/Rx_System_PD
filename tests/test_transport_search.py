"""E inverse acceptance for fixed-coefficient synthetic PDs (T06–T09)."""

from dataclasses import replace
from importlib import import_module
from math import erfc, log10, pi, sqrt, ulp
from pathlib import Path

import pytest

import oma_ber as ob
import oma_ber.transport_provider as terminal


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
TARGET = 1e-12
ER = 6.0


@pytest.fixture(params=[("A", 8e-12), ("B", 20e-12)])
def device(request, transport_conditions, transport_targets):
    name, lifetime = request.param
    return name, ob.calibrate_transport_pd(
        transport_conditions, transport_targets, loss_rate_per_s=1 / lifetime
    )


def provider(pd, **conditions):
    cfg = replace(pd.conditions, **conditions)
    acquired = ob.Connection(
        optical_plane="PD input",
        electrical_plane="load current",
        circuit_id="20fF",
        bias_v=cfg.bias_v,
        dc_path_resistance_ohm=cfg.dc_path_resistance_ohm,
        series_resistance_ohm=cfg.series_resistance_ohm,
        load_ohm=cfg.load_ohm,
        temperature_k=300,
        wavelength_m=cfg.wavelength_m,
    )
    return ob.TransportPDProvider(replace(pd, conditions=cfg), acquired)


def search(p, rx=RX, expected=EXPECTED, target=TARGET, **kw):
    return ob.receiver_oma_intervals_dbm(target, ER, p, rx, expected=expected, **kw)


def levels(x):
    return ob.nrz_levels_from_oma_er(ob.dbm_to_watt(x), ER)


def check_balance(pd, power_w):
    point = ob.operating_point(power_w, pd)
    cfg = pd.conditions
    assert point.junction_bias_v > 0 and point.charge_c > 0
    assert point.junction_bias_v == pytest.approx(
        cfg.bias_v
        - cfg.dc_path_resistance_ohm * (cfg.dark_current_a + point.photocurrent_a),
        abs=1e-12,
        rel=0,
    )
    assert point.photocurrent_a + pd.loss_rate_per_s * point.charge_c == pytest.approx(
        pd.generation_responsivity_a_per_w * power_w, rel=1e-9, abs=0
    )
    return point


def check_ber_edge(p, x, rx=RX, expected=EXPECTED, target=TARGET):
    # Reconstruct the loaded transfer from the linearized node equations.
    pd = p.pd
    cfg = pd.conditions
    pair = levels(x)
    q0, mean, q1 = [check_balance(pd, w) for w in (pair.p0_w, pair.pavg_w, pair.p1_w)]
    f = rx.symbol_rate_baud / 2
    s = 2j * pi * f
    a = mean.current_charge_derivative_per_s
    b = pd.loss_rate_per_s
    dv = mean.current_voltage_derivative_siemens
    r = cfg.series_resistance_ohm + cfg.load_ohm
    h = (
        pd.generation_responsivity_a_per_w
        * a
        / ((s + a + b) * (1 + s * r * cfg.total_capacitance_f) + r * dv * (s + b))
    )
    gain = abs(h) / mean.differential_responsivity_a_per_w
    case = p.evaluate(pair, frequency_hz=f)
    result = ob.evaluate_receiver(case, rx, expected=expected)
    assert result.bandwidth_gain == pytest.approx(gain, rel=1e-10)
    assert result.effective_delta_i_a == pytest.approx(
        gain * (q1.photocurrent_a - q0.photocurrent_a), rel=1e-9, abs=0
    )
    budget = result.noise_budget
    sigmas = []
    for point, terms in ((q0, budget.level0), (q1, budget.level1)):
        assert terms.dark_shot_rms_a == pytest.approx(
            sqrt(2 * ob.Q_E * cfg.dark_current_a * rx.noise_bandwidth_hz),
            rel=1e-12,
            abs=0,
        )
        slope = point.differential_responsivity_a_per_w
        variance = rx.noise_bandwidth_hz * (
            2 * ob.Q_E * (point.photocurrent_a + cfg.dark_current_a)
            + rx.input_current_noise_density_a_per_sqrt_hz**2
            + (slope * point.optical_power_w) ** 2 * 10 ** (rx.rin_db_per_hz / 10)
        )
        sigmas.append(sqrt(variance))
        assert terms.total_rms_a == pytest.approx(sigmas[-1], rel=1e-10, abs=0)
    gamma = result.threshold_a
    assert result.mu0_a < gamma < result.mu1_a
    tails = (
        erfc((gamma - result.mu0_a) / (sqrt(2) * sigmas[0]))
        + erfc((result.mu1_a - gamma) / (sqrt(2) * sigmas[1]))
    ) / 4
    assert result.ber == pytest.approx(tails, rel=1e-8, abs=0)
    assert tails == pytest.approx(target, rel=1e-6, abs=0)
    assert (
        result.ber
        <= ob.evaluate_receiver(
            case, rx, expected=expected, optimize_threshold=False
        ).ber
    )


def test_t06_t07_t08_two_ber_edges_and_swing_constraint(device):
    name, pd = device
    p = provider(pd)
    lo, hi, compressed = {
        "A": (-13.627556663, 9.783345884, -2.058454550),
        "B": (-13.621413868, 4.058822080, -1.842094618),
    }[name]
    result = search(p)
    assert result.status == "completed" and not result.failures
    assert result.pd_range.static_p1_w == pytest.approx(1e-3, rel=1e-12)
    assert result.pd_range == ob.PDRange(
        static_p1_w=result.pd_range.static_p1_w, static_p1_source="transport_dc"
    )
    (w,) = result.intervals
    assert w.lower_closed and w.upper_closed
    assert w.lower_reasons == w.upper_reasons == {"ber"}
    assert (w.lower_dbm, w.upper_dbm) == pytest.approx((lo, hi), abs=1e-6)
    assert result.required_oma_dbm == w.lower_dbm
    for x in (w.lower_dbm, w.upper_dbm):
        check_ber_edge(p, x)
    for x in (w.lower_dbm - 0.001, w.upper_dbm + 0.001):
        case = p.evaluate(levels(x), frequency_hz=50e9)
        assert ob.evaluate_receiver(case, RX, expected=EXPECTED).ber > TARGET
    clipped = search(p, max_modulation_compression_db=1.0)
    (cap,) = clipped.intervals
    assert cap.lower_dbm == pytest.approx(lo, abs=1e-6)
    assert cap.upper_dbm == pytest.approx(compressed, abs=1e-6)
    assert cap.upper_closed and cap.upper_reasons == {"swing_compression"}
    case = p.evaluate(levels(cap.upper_dbm), frequency_hz=50e9)
    assert case.modulation_compression_db == pytest.approx(1, abs=1e-10)
    assert ob.evaluate_receiver(case, RX, expected=EXPECTED).ber <= TARGET
    tied = search(p, oma_dbm_max=cap.upper_dbm, max_modulation_compression_db=1.0)
    assert tied.intervals[0].upper_reasons == {"search", "swing_compression"}


def test_t06_t08_nrz_boundary_is_closed_and_only_limits_decisions(device):
    name, pd = device
    p = provider(pd, dc_path_resistance_ohm=500)
    spec = replace(EXPECTED, dc_path_resistance_ohm=500)
    rx = replace(RX, symbol_rate_baud=2e9)
    missed = search(p, rx, spec)
    assert missed.status == "completed" and missed.best_ber > TARGET
    assert not missed.intervals and missed.required_oma_dbm is None
    # Relax the target only to expose the independent gain boundary.
    s = search(p, rx, spec, 0.05)
    assert s.status == "completed"
    (w,) = s.intervals
    check_ber_edge(p, w.lower_dbm, rx, spec, 0.05)
    assert w.upper_closed and w.upper_reasons == {"nrz_limit"}
    assert w.upper_dbm == pytest.approx(
        {"A": -20.128640, "B": -16.459049}[name], abs=1e-6
    )
    case = p.evaluate(levels(w.upper_dbm), frequency_hz=1e9)
    assert abs(case.response.signal_gain - 1) <= 8 * ulp(1.0)
    assert ob.evaluate_receiver(case, rx, expected=spec).ber <= 0.05
    outside = p.evaluate(levels(w.upper_dbm + 1e-4), frequency_hz=1e9)
    assert outside.response.signal_gain > 1
    with pytest.raises(ob.NRZDomainError):
        ob.evaluate_receiver(outside, rx, expected=spec)
    assert ob.receiver_noise_budget(outside, rx, expected=spec).level0.total_rms_a > 0
    assert search(p, rx, spec, oma_dbm_min=-15).status == "no_domain"


def test_t08_t09_physical_open_endpoint_and_no_domain(device):
    name, pd = device
    p = provider(pd, dc_path_resistance_ohm=50_000)
    spec = replace(EXPECTED, dc_path_resistance_ohm=50_000)
    rx = replace(RX, symbol_rate_baud=160e9)
    data = p.range_for_er(ER, frequency_hz=80e9)
    assert data.level0 == data.level1 == data.average
    assert data == p.range_for_er(ER, frequency_hz=0)
    assert p.range_for_er(ER).average == ob.PowerDomain()
    (edge,) = data.level1.intervals
    assert not edge.upper_closed and edge.upper_reason == "physical_limit"
    assert edge.upper_w == pytest.approx(
        {"A": 40.409930026e-6, "B": 37.261104136e-6}[name], rel=1e-9, abs=0
    )
    missed = search(p, rx, spec)
    assert (
        missed.status == "completed"
        and not missed.intervals
        and missed.best_ber > TARGET
    )
    s = search(p, rx, spec, 0.05)
    (w,) = s.intervals
    assert s.status == "completed" and not s.unresolved_ranges
    assert w.upper_dbm == pytest.approx(
        {"A": -15.191395, "B": -15.543719}[name], abs=1e-6
    )
    assert not w.upper_closed and w.upper_reasons == {"physical_limit"}
    check_ber_edge(p, w.lower_dbm, rx, spec, 0.05)
    assert s.required_oma_dbm == w.lower_dbm
    inside = levels(w.upper_dbm - 1e-7)
    check_balance(p.pd, inside.p1_w)
    case = p.evaluate(inside, frequency_hz=80e9)
    assert ob.evaluate_receiver(case, rx, expected=spec).ber <= 0.05
    with pytest.raises(ob.TransportPointError, match="level1"):
        p.evaluate(levels(w.upper_dbm + 1e-7), frequency_hz=80e9)
    empty = search(p, rx, spec, oma_dbm_min=w.upper_dbm)
    assert (
        empty.status == "no_domain"
        and empty.best_ber is None
        and empty.evaluations == 0
    )
    assert "physical_limit" in empty.excluded_ranges[0].upper_reasons


@pytest.mark.parametrize("dc_ohm", [0, 10, 50_000])
def test_t08_lossless_finite_charge_and_bias_limits(device, dc_ohm):
    _, base = device
    p = provider(
        replace(base, loss_rate_per_s=0),
        dc_path_resistance_ohm=dc_ohm,
        series_resistance_ohm=0,
    )
    cfg = p.pd.conditions
    limit = p.range_for_er(ER).level1.intervals[0]
    assert not limit.upper_closed
    g = p.pd.generation_responsivity_a_per_w * limit.upper_w
    v = cfg.dark_bias_v - dc_ohm * g
    if dc_ohm == 50_000:
        assert v == pytest.approx(0, abs=1e-12)
    else:
        # Finite-charge bound must be tight while reverse bias is positive.
        assert v > 0
        current_limit = (
            cfg.mobility_m2_per_v_s
            * (cfg.built_in_voltage_v + v) ** 2
            / (p.pd.extraction_length_m * cfg.field_distance_m * p.pd.screening_v_per_c)
        )
        assert g == pytest.approx(current_limit, rel=1e-12, abs=0)
    check_balance(p.pd, limit.upper_w * (1 - 1e-7))
    with pytest.raises(ob.PDPointError):
        p.evaluate_dc(limit.upper_w * (1 + 1e-7))
    s = search(
        p,
        expected=replace(
            EXPECTED, dc_path_resistance_ohm=dc_ohm, series_resistance_ohm=0
        ),
    )
    assert s.status == "completed" and not s.failures
    assert "physical_limit" in s.excluded_ranges[0].lower_reasons
    assert levels(s.excluded_ranges[0].lower_dbm).p1_w == pytest.approx(
        limit.upper_w, rel=1e-12
    )


@pytest.mark.parametrize("exponent", [0.5, 1, 2.5])
@pytest.mark.parametrize("screened", [False, True])
def test_t08_general_velocity_law_and_dark_drop(transport_pd, exponent, screened):
    pd = transport_pd if screened else replace(transport_pd, screening_v_per_c=0)
    p = provider(
        pd,
        velocity_exponent=exponent,
        dark_current_a=1e-6,
        dc_path_resistance_ohm=50_000,
    )
    edge = p.range_for_er(ER).level1.intervals[0]
    assert not edge.upper_closed
    point = check_balance(p.pd, edge.upper_w * (1 - 1e-7))
    assert 0 < point.junction_bias_v < 1e-6
    with pytest.raises(ob.TransportDomainError):
        p.evaluate_dc(edge.upper_w * (1 + 1e-7))


def test_t08_unbounded_domains_and_settings(transport_pd):
    ideal = replace(transport_pd, loss_rate_per_s=0, screening_v_per_c=0)
    assert provider(
        ideal, dc_path_resistance_ohm=0, series_resistance_ohm=0
    ).range_for_er(ER) == ob.PDRange(
        static_p1_source="transport_dc", static_p1_absence="not_applicable"
    )
    zero_builtin = provider(
        transport_pd, built_in_voltage_v=0, dc_path_resistance_ohm=50_000
    )
    assert zero_builtin.range_for_er(ER).level1 == ob.PowerDomain()
    p = provider(transport_pd)
    with pytest.raises(ValueError, match="er_db"):
        p.range_for_er(0)
    with pytest.raises(ValueError, match="frequency_hz"):
        p.range_for_er(ER, frequency_hz=-1)
    with pytest.raises(ValueError, match="dark-current"):
        provider(transport_pd, dc_path_resistance_ohm=50_000, dark_current_a=30e-6)
    with pytest.raises(ValueError, match="load_ohm"):
        search(p, expected=replace(EXPECTED, load_ohm=75))


@pytest.mark.parametrize(
    ("failed", "attribute", "stage"),
    [
        (-20, "p0_w", "level0"),
        (2, "pavg_w", "average"),
    ],
)
@pytest.mark.parametrize("physical", [False, True])
def test_t09_isolated_physical_or_numerical_failure(
    device, monkeypatch, failed, attribute, stage, physical
):
    _, pd = device
    p = provider(pd)
    power_w = getattr(levels(failed), attribute)
    calls = []

    def injected(power, model):
        if power == power_w:
            calls.append(power)
            if physical:
                raise ob.TransportDomainError("no steady state at test point")
            raise RuntimeError("numerical test failure")
        return ob.operating_point(power, model)

    monkeypatch.setattr(terminal, "operating_point", injected)
    s = search(p)
    assert s.status == "partial" and calls == [power_w]
    (issue,) = s.failures
    assert issue.stage == stage and issue.failed_oma_dbm == failed
    assert issue.optical_power_w == power_w
    assert issue.last_valid_dbm == failed - 0.25
    assert s.unresolved_ranges[0].lower_dbm == failed - 0.25
    assert s.unresolved_ranges[-1].upper_dbm == failed + 0.25
    if physical:
        # The single known invalid point is excluded from both unknown sides.
        (point,) = s.excluded_ranges
        assert point.lower_dbm == point.upper_dbm == failed
        assert point.lower_closed and point.upper_closed
        assert point.lower_reasons == point.upper_reasons == {"physical_limit"}
        a, b = s.unresolved_ranges
        assert a.upper_dbm == b.lower_dbm == failed
        assert not a.upper_closed and not b.lower_closed
        assert "no steady state" in issue.detail
    else:
        assert "numerical test failure" in issue.detail
        assert not s.excluded_ranges and len(s.unresolved_ranges) == 1
    check_ber_edge(p, s.intervals[0].lower_dbm)
    if failed < -14:
        assert len(s.intervals) == 1 and s.required_oma_dbm is s.infimum_oma_dbm is None
    else:
        left, right = s.intervals
        assert s.required_oma_dbm == left.lower_dbm
        assert left.upper_dbm == failed - 0.25 and right.lower_dbm == failed + 0.25
        assert left.upper_reasons == right.lower_reasons == {"unresolved"}
        check_ber_edge(p, right.upper_dbm)


@pytest.mark.parametrize("physical", [False, True])
def test_t09_same_failed_power_at_two_different_omas(device, monkeypatch, physical):
    name, pd = device
    p = provider(pd)
    # ER = 6 dB. P1 at 2 dBm and P0 at 8 dBm are the same power.
    bad_w = levels(2).p1_w

    def injected(power, model):
        if abs(power / bad_w - 1) < 1e-13:
            if physical:
                raise ob.TransportDomainError("no solution")
            raise RuntimeError("not converged")
        return ob.operating_point(power, model)

    monkeypatch.setattr(terminal, "operating_point", injected)
    s = search(p)
    assert s.status == "partial" and s.required_oma_dbm == s.intervals[0].lower_dbm
    assert [(e.failed_oma_dbm, e.stage, e.last_valid_dbm) for e in s.failures] == [
        (2, "level1", 1.75),
        (8, "level0", 7.75),
    ]
    for issue in s.failures:
        assert issue.optical_power_w == pytest.approx(bad_w, rel=1e-13)
    assert len(s.intervals) == (3 if name == "A" else 2)
    assert len(s.unresolved_ranges) == (4 if physical else 2)
    assert [w.lower_dbm for w in s.excluded_ranges] == ([2, 8] if physical else [])
    check_ber_edge(p, s.intervals[-1].upper_dbm)


def test_t09_budget_and_first_candidate_failure(device, monkeypatch):
    _, pd = device
    p = provider(pd)
    limited = search(p, max_evaluations=205)
    assert limited.status == "partial" and limited.evaluations == 205
    assert limited.failures[0].stage == "budget" and limited.required_oma_dbm is None

    def missing_first(power, model):
        if power == levels(-40).p0_w:
            raise RuntimeError("first point")
        return ob.operating_point(power, model)

    monkeypatch.setattr(terminal, "operating_point", missing_first)
    s = search(p)
    assert s.status == "partial" and s.failures[0].last_valid_dbm is None
    assert s.intervals and s.required_oma_dbm is None
    assert s.unresolved_ranges[0].lower_closed


def test_t07_t08_fixed_transport_dark_sweep_and_noise_only_control(device, monkeypatch):
    name, pd = device
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    example = import_module("examples.18_transport_oma_search")
    actual = []
    controls = []
    old = []
    expected = {
        "A": [
            -13.6275566627,
            -13.6275499665,
            -13.6208708570,
            -13.5616134764,
            -13.0442748033,
        ],
        "B": [
            -13.6214138676,
            -13.6214071608,
            -13.6147174500,
            -13.5553649678,
            -13.0371095434,
        ],
    }[name]
    incident = levels(-8)
    base = provider(pd).evaluate(incident, frequency_hz=50e9)
    for dark in (0, 1e-9, 1e-6, 1e-5, 1e-4):
        normal = example.transport_search(pd, dark)
        compensated = example.transport_search(pd, dark, compensate_drop=True)
        assert normal.status == compensated.status == "completed"
        actual.append(normal.required_oma_dbm)
        controls.append(compensated.required_oma_dbm)
        # Use original coefficients independently of the example's implementation.
        p = provider(pd, dark_current_a=dark)
        check_ber_edge(p, actual[-1])
        check_ber_edge(p, normal.intervals[0].upper_dbm)
        assert p.pd.conditions.dark_bias_v == pytest.approx(
            1.5 - 10 * dark, abs=1e-14, rel=0
        )
        adjusted = provider(pd, dark_current_a=dark, bias_v=1.5 + 10 * dark)
        check_ber_edge(
            adjusted, controls[-1], expected=replace(EXPECTED, bias_v=1.5 + 10 * dark)
        )
        control = adjusted.evaluate(incident, frequency_hz=50e9)
        assert control.delta_i_a == pytest.approx(base.delta_i_a, rel=1e-12, abs=0)
        assert control.response.signal_gain == pytest.approx(
            base.response.signal_gain, rel=1e-12
        )
        if dark:
            assert p.evaluate(incident, frequency_hz=50e9).delta_i_a < base.delta_i_a
            assert actual[-1] > controls[-1]
        fixed = ob.Photodiode(
            0.9, dark, 80e9, saturation_model="static_1db", saturation_power_w=1e-3
        )
        old.append(ob.required_oma_dbm(TARGET, ER, fixed, RX))
    assert actual == pytest.approx(expected, abs=1e-8)
    assert old[-1] - old[0] == pytest.approx(0.576747088, abs=1e-8)
    assert actual[-1] - controls[-1] == pytest.approx(
        {"A": 0.000215287, "B": 0.000185260}[name], abs=1e-9
    )
    assert actual[-1] - actual[0] > old[-1] - old[0] > 0


def test_example_18_calibrates_each_device_once(monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    demo = import_module("examples._transport_demo")
    example = import_module("examples.18_transport_oma_search")
    calibrated = []

    def calibrate(*args, **kw):
        model = ob.calibrate_transport_pd(*args, **kw)
        calibrated.append(model)
        return model

    monkeypatch.setattr(demo, "calibrate_transport_pd", calibrate)
    example.main()
    assert [p.loss_rate_per_s for p in calibrated] == [1 / 8e-12, 1 / 20e-12]
    assert all(p.conditions.dark_current_a == 0 for p in calibrated)
    out = capsys.readouterr().out
    assert "9.783345884" in out and "4.058822080" in out
    assert "0.000215287" in out and "0.000185260" in out


def test_t03c_bare_point_does_not_solve_for_compression(device, monkeypatch):
    _, pd = device
    p = provider(pd)

    def unexpected_solve(pd):
        pytest.fail("A single point must not solve for static compression")

    monkeypatch.setattr(terminal, "_static_p1_reference", unexpected_solve)
    case = p.evaluate(levels(-8), frequency_hz=50e9)
    assert case.static_p1_margin_db is None


def test_t03c_transport_diagnostics_match_inverse_at_actual_bias_and_load(device):
    _, pd = device
    for r in (10, 500):
        p = provider(pd, dc_path_resistance_ohm=r)
        expected = replace(EXPECTED, dc_path_resistance_ohm=r)
        pair = levels(-8)
        diag = ob.static_p1_diagnostics(pair, p, expected=expected, frequency_hz=50e9)
        s = search(p, expected=expected, limit_to_saturation=True)
        assert diag.pd_range == s.pd_range
        assert diag.pd_range.static_p1_status == "known"
        assert diag.pd_range.static_p1_source == "transport_dc"
        pc_w = diag.pd_range.static_p1_w
        assert pc_w == pytest.approx(
            levels(s.intervals[0].upper_dbm).p1_w, rel=1e-12, abs=0
        )
        assert diag.static_p1_margin_db == pytest.approx(
            10 * log10(pc_w / pair.p1_w), abs=1e-12
        )
        assert ob.operating_point(pc_w, p.pd).dc_compression_db == pytest.approx(1)
        if r == 10:
            assert pc_w == pytest.approx(1e-3, rel=1e-12, abs=0)
            assert diag.static_p1_margin_db == pytest.approx(6.743724225082, abs=1e-10)
        else:
            assert pc_w < 1e-3
            with pytest.raises(ValueError, match="dc_path_resistance_ohm"):
                ob.static_p1_diagnostics(pair, p, expected=EXPECTED, frequency_hz=50e9)


def test_t08c_not_reached_only_within_verified_domain(
    transport_conditions, transport_targets
):
    # B reaches the open bias limit before 1 dB at this DC resistance.
    pd = ob.calibrate_transport_pd(
        transport_conditions, transport_targets, loss_rate_per_s=1 / 20e-12
    )
    p = provider(pd, dc_path_resistance_ohm=50_000)
    expected = replace(EXPECTED, dc_path_resistance_ohm=50_000)
    s = search(p, expected=expected, target=1e-3, limit_to_saturation=True)
    assert s.status == "completed" and s.limit_to_saturation
    assert s.intervals == search(p, expected=expected, target=1e-3).intervals
    (w,) = s.intervals
    assert not w.upper_closed and w.upper_reasons == {"physical_limit"}
    (edge,) = s.pd_range.level1.intervals
    assert not edge.upper_closed
    assert levels(w.upper_dbm).p1_w == pytest.approx(edge.upper_w, rel=1e-12, abs=0)
    assert ob.operating_point(edge.upper_w * (1 - 1e-6), p.pd).dc_compression_db < 1
    diag = ob.static_p1_diagnostics(
        levels(-16), p, expected=expected, frequency_hz=50e9
    )
    assert diag.pd_range == s.pd_range
    assert diag.pd_range.static_p1_status == "not_reached"
    assert diag.pd_range.static_p1_w is diag.static_p1_margin_db is None
    for power in (edge.upper_w, edge.upper_w * 2):
        pair = ob.nrz_levels_from_p1_er(power, ER)
        with pytest.raises(ValueError, match="outside.*level1"):
            ob.static_p1_diagnostics(pair, p, expected=expected, frequency_hz=50e9)
    assert (
        search(p, expected=expected, limit_to_saturation=True, oma_dbm_min=-15).status
        == "no_domain"
    )


def test_t08c_failed_static_solve_is_not_a_nonbinding_limit(transport_pd, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("static crossing failed")

    monkeypatch.setattr("oma_ber.transport.brentq", fail)
    with pytest.raises(RuntimeError, match="static crossing failed"):
        search(provider(transport_pd), limit_to_saturation=True)


def test_t08_static_reference_is_optional_and_depends_on_actual_conditions(device):
    name, pd = device
    p = provider(pd)
    s = search(p, limit_to_saturation=True)
    (w,) = s.intervals
    assert w.upper_dbm == pytest.approx(-1.256275775, abs=1e-6)
    assert w.upper_reasons == {"static_p1"}
    for dark, r in ((0, 10), (100e-6, 10), (0, 500), (0, 50_000)):
        changed = provider(pd, dark_current_a=dark, dc_path_resistance_ohm=r)
        data = changed.range_for_er(ER, frequency_hz=50e9)
        pc = data.static_p1_w
        reference = ob.find_transport_1db(changed.pd, max_power_w=1e-2)
        assert data.max_level1_power_w is data.max_average_power_w is None
        if r == 50_000 and name == "B":
            assert reference.status == "out_of_range" and pc is None
        else:
            assert pc == pytest.approx(reference.input_power_w, rel=1e-10, abs=0)
            assert ob.operating_point(
                pc, changed.pd
            ).dc_compression_db == pytest.approx(1, abs=1e-10)
            if dark or r != 10:
                assert pc < 1e-3


def test_t08_explicit_ratings_and_singleton_do_not_clip_points(device):
    _, pd = device
    p = provider(pd)
    pair = ob.nrz_levels_from_p1_er(1e-3, ER)
    rated = replace(p, max_level1_power_w=pair.p1_w, max_average_power_w=pair.pavg_w)
    start = ob.watt_to_dbm(pair.oma_w)
    s = search(rated, limit_to_saturation=True, oma_dbm_min=start)
    (w,) = s.intervals
    assert w.lower_dbm == w.upper_dbm == s.required_oma_dbm == start
    assert w.lower_reasons == {"search"}
    assert w.upper_reasons == {"level1_rating", "average_rating", "static_p1"}
    unrestricted = p.evaluate(levels(0), frequency_hz=50e9)
    over = rated.evaluate(levels(0), frequency_hz=50e9)
    assert over.level1_rating_margin_db < 0 and over.average_rating_margin_db < 0
    assert over.delta_i_a == unrestricted.delta_i_a
    assert search(rated, oma_dbm_min=0).status == "no_domain"
    with pytest.raises(ValueError, match="max_average_power_w"):
        replace(p, max_average_power_w=0)
    with pytest.raises(ValueError, match="max_level1_power_w"):
        replace(p, max_level1_power_w=-1)


def test_t08_transport_tangent_and_close_crossings(device):
    name, pd = device
    p = provider(pd)
    # Raise TIA noise only for this test so the local minimum is representable.
    rx = replace(RX, input_current_noise_density_a_per_sqrt_hz=1e-9)
    x, target = {
        "A": (1.224762074, 0.11408602940237339),
        "B": (-1.225864402, 0.21502563910238723),
    }[name]
    touch = search(p, rx, target=target)
    (point,) = touch.intervals
    assert touch.status == "completed" and point.width_db == 0
    assert point.lower_reasons == point.upper_reasons == {"ber"}
    assert touch.required_oma_dbm == pytest.approx(x, abs=1e-6)
    check_ber_edge(p, point.lower_dbm, rx, target=target)
    (narrow,) = search(p, rx, target=target * (1 + 1e-7)).intervals
    assert 0 < narrow.width_db < 0.003
    assert narrow.lower_dbm < x < narrow.upper_dbm
    assert not search(p, rx, target=target * (1 - 1e-7)).intervals


def test_t08_t09_declared_gap_in_transport_data_is_not_probed(device, monkeypatch):
    _, pd = device
    p = provider(pd)
    a, b = levels(-9).pavg_w, levels(-7).pavg_w
    domain = ob.PowerDomain((ob.PowerInterval(upper_w=a), ob.PowerInterval(lower_w=b)))
    data = replace(p.range_for_er(ER, frequency_hz=50e9), average=domain)
    # Synthetic availability mask only. No assumption about measured PD data.
    monkeypatch.setattr(
        terminal.TransportPDProvider, "range_for_er", lambda *args, **kw: data
    )
    original = terminal.TransportPDProvider._response

    def check_mean(self, power_w, frequency_hz):
        assert power_w <= a * (1 + 1e-12) or power_w >= b * (1 - 1e-12)
        return original(self, power_w, frequency_hz)

    monkeypatch.setattr(terminal.TransportPDProvider, "_response", check_mean)
    s = search(p)
    assert s.status == "completed" and not s.unresolved_ranges
    left, right = s.intervals
    assert (left.upper_dbm, right.lower_dbm) == pytest.approx((-9, -7), abs=1e-12)
    assert left.upper_reasons == right.lower_reasons == {"calibration"}
    assert left.upper_closed and right.lower_closed
    assert s.required_oma_dbm == left.lower_dbm
    check_ber_edge(p, left.lower_dbm)
    check_ber_edge(p, right.upper_dbm)


def test_t06_t07_no_signal_filter_linear_limit(transport_pd):
    ideal = replace(transport_pd, loss_rate_per_s=0, screening_v_per_c=0)
    p = provider(ideal, dc_path_resistance_ohm=0, series_resistance_ohm=0)
    rx = replace(RX, symbol_rate_baud=None)
    spec = replace(EXPECTED, dc_path_resistance_ohm=0, series_resistance_ohm=0)
    s = search(p, rx, spec)
    reference = ob.Photodiode(ideal.generation_responsivity_a_per_w, 0)
    assert s.required_oma_dbm == pytest.approx(
        ob.required_oma_dbm(TARGET, ER, reference, rx), abs=1e-8
    )
    (row,) = ob.receiver_sweep_oma([s.required_oma_dbm], ER, p, rx, expected=spec)
    assert row.result.ber == pytest.approx(TARGET, rel=1e-6, abs=0)
    assert row.result.bandwidth_gain == 1 and row.case.response.method == "none"
