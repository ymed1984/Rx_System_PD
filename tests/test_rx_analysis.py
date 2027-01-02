"""Three-layer plan T03–T07, static PD and independent white sources."""

from collections.abc import Callable
from dataclasses import astuple, replace
from importlib import import_module
from math import erfc, sqrt
from pathlib import Path

import pytest
from scipy.optimize import brentq

import oma_ber as ob


# Two specifications with equal values: acquisition and RX requirements.
def connection() -> ob.Connection:
    return ob.Connection(
        optical_plane="PD input",
        electrical_plane="load current",
        circuit_id="test",
        bias_v=1.5,
        dc_path_resistance_ohm=10,
        series_resistance_ohm=10,
        load_ohm=50,
        temperature_k=300,
        wavelength_m=1550e-9,
    )


EXPECTED = connection()
PD = ob.Photodiode(
    0.9, 1e-9, 80e9, saturation_model="static_1db", saturation_power_w=1e-3
)
RX = ob.Receiver(50e9, 10e-12, -150.0, symbol_rate_baud=100e9)
NO_RATE = replace(RX, symbol_rate_baud=None)
LEVELS = ob.nrz_levels_from_oma_er(ob.dbm_to_watt(-8.0), 6.0)
PROVIDER = ob.StaticPDProvider(PD, connection())
CASE = PROVIDER.evaluate(LEVELS, frequency_hz=50e9)


def _r05_case(oma_dbm: float, background_w: float = 100e-6) -> ob.PDCase:
    """Vary TX OMA [dBm] at fixed TX ER [dB] and constant background [W]."""
    trial = ob.OpticalInput(
        source_plane="tx",
        purpose="R05",
        oma_w=ob.dbm_to_watt(oma_dbm),
        er_db=6.0,
        background_power_w=background_w,
    )
    linear = ob.StaticPDProvider(ob.Photodiode(0.9, 1e-9, 80e9), connection())
    return linear.evaluate(trial, frequency_hz=50e9)


def _r05_total(oma_dbm: float) -> float:
    return ob.evaluate_receiver(_r05_case(oma_dbm), RX, expected=EXPECTED).ber


def _r05_signal(oma_dbm: float) -> float:
    # The transmitter fluctuates, the added background is constant.
    return ob.evaluate_receiver(
        _r05_case(oma_dbm), RX, expected=EXPECTED, rin_reference="signal"
    ).ber


def _r05_lower(ber: Callable[[float], float]) -> float:
    # Local sensitivity crossing only. The ER at the PD varies with OMA.
    return brentq(lambda x: ber(x) - 1e-12, -14, -12)


def test_t07a_existing_total_rin_reference() -> None:
    assert _r05_total(-13) == pytest.approx(4.671900e-12, rel=2e-7, abs=0)
    assert _r05_lower(_r05_total) == pytest.approx(-12.852597, abs=5e-7)


def test_t07a_constant_background_signal_only_ber() -> None:
    assert _r05_signal(-13) == pytest.approx(4.036109e-13, rel=2e-7, abs=0)
    assert _r05_signal(-13) < 1e-12 < _r05_total(-13)


def test_t07a_fixed_tx_er_sensitivity_shift() -> None:
    signal = _r05_lower(_r05_signal)
    assert signal == pytest.approx(-13.081156, abs=5e-7)
    assert _r05_lower(_r05_total) - signal == pytest.approx(0.228559, abs=1e-6)


def test_t04a_signal_only_rin_preserves_total_photo_shot() -> None:
    case = _r05_case(-13)
    budget = ob.receiver_noise_budget(
        case, RX, expected=EXPECTED, rin_reference="signal"
    )
    signal = ob.nrz_levels_from_oma_er(ob.dbm_to_watt(-13), 6)
    for level, terms, ps in (
        (case.level0, budget.level0, signal.p0_w),
        (case.level1, budget.level1, signal.p1_w),
    ):
        current = 0.9 * (ps + 100e-6)
        assert level.photocurrent_a == pytest.approx(current, rel=1e-12, abs=0)
        assert terms.photo_shot_rms_a == pytest.approx(
            sqrt(2 * ob.Q_E * current * 50e9), rel=1e-12, abs=0
        )
        assert terms.rin_rms_a == pytest.approx(
            0.9 * ps * sqrt(1e-15 * 50e9), rel=1e-12, abs=0
        )


def test_t07a_zero_background_and_legacy_total() -> None:
    for background in (0.0, 100e-6):
        case = _r05_case(-13, background)
        implicit = ob.evaluate_receiver(case, RX, expected=EXPECTED)
        total = ob.evaluate_receiver(case, RX, expected=EXPECTED, rin_reference="total")
        assert implicit == total
        assert total.noise_budget.rin_reference == "total"
        assert total == ob.evaluate_receiver(
            replace(case, optical_input=None), RX, expected=EXPECTED
        )
        signal = ob.evaluate_receiver(
            case, RX, expected=EXPECTED, rin_reference="signal"
        )
        assert signal.noise_budget.rin_reference == "signal"
        assert signal.noise_budget == ob.receiver_noise_budget(
            case, RX, expected=EXPECTED, rin_reference="signal"
        )
        if background == 0:
            assert signal.noise_budget.level0 == total.noise_budget.level0
            assert signal.noise_budget.level1 == total.noise_budget.level1
            assert signal.threshold_a == total.threshold_a
            assert signal.ber == total.ber
        else:
            assert signal.ber < total.ber


@pytest.mark.parametrize("provider_kind", ["static", "transport", "table"])
def test_t04a_local_slope_at_total_power_only_rin_multiplier_changes(
    provider_kind, acquisition, transport_pd, r07_table
) -> None:
    expected = acquisition.connection
    provider = {
        "static": ob.StaticPDProvider(PD, expected),
        "transport": ob.TransportPDProvider(transport_pd, expected),
        "table": r07_table,
    }[provider_kind]
    trial = ob.OpticalInput(
        source_plane="tx",
        purpose="loss before background",
        p0_w=100e-6,
        p1_w=400e-6,
        losses_db=(3,),
        background_power_w=100e-6,
    )
    case = provider.evaluate(trial, frequency_hz=50e9)
    assert case.optical_input is trial
    assert replace(case, optical_input=None) == provider.evaluate(
        trial.levels, frequency_hz=50e9
    )
    total = ob.evaluate_receiver(case, RX, expected=expected)
    signal = ob.evaluate_receiver(case, RX, expected=expected, rin_reference="signal")
    assert signal.effective_delta_i_a == total.effective_delta_i_a
    assert signal.mu0_a == total.mu0_a and signal.mu1_a == total.mu1_a
    relative_rms = sqrt(1e-15 * 50e9)
    for name, power in (("level0", 100e-6), ("level1", 400e-6)):
        point = getattr(case, name)
        slope = point.differential_responsivity_a_per_w
        ps = power * 10**-0.3
        assert point.optical_power_w == pytest.approx(ps + 100e-6, rel=1e-12, abs=0)
        a = getattr(total.noise_budget, name)
        b = getattr(signal.noise_budget, name)
        assert replace(b, rin_rms_a=a.rin_rms_a) == a
        assert a.rin_rms_a == pytest.approx(
            slope * (ps + 100e-6) * relative_rms, rel=1e-12, abs=0
        )
        assert b.rin_rms_a == pytest.approx(slope * ps * relative_rms, rel=1e-12, abs=0)


@pytest.mark.parametrize("rin_db_per_hz", [None, 0.0, -150.0])
def test_t04a_equal_total_powers_can_have_different_signal_powers(
    rin_db_per_hz,
) -> None:
    # Binary fractions make the two summed optical pairs exactly identical.
    unit = 2**-14
    rx = replace(RX, rin_db_per_hz=rin_db_per_hz)
    direct = ob.OpticalInput(
        source_plane="pd", purpose="all signal", p0_w=2 * unit, p1_w=5 * unit
    )
    mixed = replace(
        direct,
        purpose="constant background",
        p0_w=unit,
        p1_w=4 * unit,
        background_power_w=unit,
    )
    assert direct.levels == mixed.levels
    a, b = (PROVIDER.evaluate(trial) for trial in (direct, mixed))
    total = ob.receiver_noise_budget(a, rx, expected=EXPECTED)
    assert ob.receiver_noise_budget(b, rx, expected=EXPECTED) == total
    budget = ob.receiver_noise_budget(b, rx, expected=EXPECTED, rin_reference="signal")
    for name, ratio in (("level0", 0.5), ("level1", 0.8)):
        original = getattr(total, name).rin_rms_a
        limited = getattr(budget, name).rin_rms_a
        if rin_db_per_hz is None:
            assert original == limited == 0
        else:
            assert original > 0
            assert limited == pytest.approx(original * ratio, rel=1e-12, abs=0)


@pytest.mark.parametrize("evaluate", [ob.receiver_noise_budget, ob.evaluate_receiver])
def test_t04a_unknown_split_or_reference_is_rejected(evaluate) -> None:
    case = _r05_case(-13)
    with pytest.raises(ValueError, match="OpticalInput"):
        evaluate(
            replace(case, optical_input=None),
            RX,
            expected=EXPECTED,
            rin_reference="signal",
        )
    for invalid in (None, "unknown", "tx", False):
        with pytest.raises(ValueError, match="rin_reference"):
            evaluate(case, RX, expected=EXPECTED, rin_reference=invalid)
    with pytest.raises(ValueError, match="optical_input"):
        replace(case, optical_input=replace(case.optical_input, background_power_w=0))


def test_t03_hand_entered_linear_case_and_provider_give_equal_results() -> None:
    levels = ob.nrz_levels_from_p0_p1(1e-5, 2e-5)
    spec = connection()

    def point(power_w: float) -> ob.PDLevel:
        return ob.PDLevel(
            optical_power_w=power_w,
            photocurrent_a=power_w,
            dark_current_a=1e-9,
            differential_responsivity_a_per_w=1.0,
            connection=spec,
        )

    manual = ob.PDCase(
        levels=levels,
        level0=point(1e-5),
        level1=point(2e-5),
        response=ob.PDResponse(
            average_power_w=1.5e-5,
            frequency_hz=50e9,
            bandwidth_3db_hz=80e9,
            connection=spec,
        ),
        delta_i_a=1e-5,
        reference_responsivity_a_per_w=1.0,
        source="manual",
    )
    pd = ob.Photodiode(1.0, 1e-9, 80e9)
    case = ob.StaticPDProvider(pd, spec).evaluate(levels, frequency_hz=50e9)
    assert case.source != manual.source and case.connection is not EXPECTED
    result = ob.evaluate_receiver(case, RX, expected=EXPECTED)
    assert result == ob.evaluate_receiver(manual, RX, expected=EXPECTED)
    assert result.noise_budget == ob.receiver_noise_budget(
        manual, RX, expected=EXPECTED
    )
    assert result.effective_delta_i_a == pytest.approx(1e-5 * 80 / sqrt(80**2 + 50**2))


@pytest.mark.parametrize(
    "field,value",
    [
        ("load_ohm", 75),
        ("optical_plane", "tx"),
        ("electrical_plane", "internal"),
        ("circuit_id", "other"),
        ("bias_v", 1.6),
        ("temperature_k", 310),
        ("wavelength_m", 1310e-9),
        ("dc_path_resistance_ohm", 60),
        ("series_resistance_ohm", 0),
    ],
)
def test_t03_both_apis_reject_wrong_expected_conditions(
    field: str, value: object
) -> None:
    wrong = replace(EXPECTED, **{field: value})
    for fn in (ob.receiver_noise_budget, ob.evaluate_receiver):
        with pytest.raises(ValueError, match=field + " mismatch: expected .*got"):
            fn(CASE, RX, expected=wrong)


def test_t03_no_implicit_expected_or_unknown_conditions() -> None:
    for fn in (ob.receiver_noise_budget, ob.evaluate_receiver):
        with pytest.raises(ValueError, match="expected"):
            fn(CASE, RX)
        with pytest.raises(ValueError, match="expected"):
            fn(CASE, RX, expected=None)
        with pytest.raises(ValueError, match="PDCase"):
            fn(PD, RX, expected=EXPECTED)
        with pytest.raises(ValueError, match="Receiver"):
            fn(CASE, None, expected=EXPECTED)


def test_t04_integrated_sources_match_independent_t00_reference() -> None:
    budget = ob.receiver_noise_budget(CASE, RX, expected=EXPECTED)
    assert budget.noise_bandwidth_hz == 50e9
    assert budget.noise_model == "independent_white_one_sided"
    assert budget.pd_noise_transfer == 1.0
    for terms, photo_na, rin_na, total_ua in (
        (budget.level0, 875.4085991401, 337.9702689647, 2.424990750481),
        (budget.level1, 1741.959749904, 1323.860859982, 3.128425701314),
    ):
        expected = (photo_na * 1e-9, 4.002719867790e-9, 2236.06797750e-9, rin_na * 1e-9)
        assert astuple(terms) == pytest.approx(expected, rel=1e-9, abs=0)
        assert terms.total_rms_a == pytest.approx(total_ua * 1e-6, rel=1e-9, abs=0)
        assert terms.total_rms_a**2 == pytest.approx(
            sum(x * x for x in expected), rel=1e-9, abs=0
        )


def test_t04_dark_bandwidth_and_tia_sweeps_are_independent() -> None:
    dark4 = ob.StaticPDProvider(
        replace(PD, dark_current_a=4e-9), connection()
    ).evaluate(LEVELS, frequency_hz=50e9)
    baseline = ob.receiver_noise_budget(CASE, RX, expected=EXPECTED)
    higher = ob.receiver_noise_budget(dark4, RX, expected=EXPECTED)
    half = ob.receiver_noise_budget(
        CASE, replace(RX, noise_bandwidth_hz=25e9), expected=EXPECTED
    )
    for name in ("level0", "level1"):
        a, b = getattr(baseline, name), getattr(higher, name)
        assert b == replace(a, dark_shot_rms_a=2 * a.dark_shot_rms_a)
        assert astuple(getattr(half, name)) == pytest.approx(
            tuple(v / sqrt(2) for v in astuple(a)), rel=1e-12, abs=0
        )
    for factor in (0, 2):
        rx = replace(RX, input_current_noise_density_a_per_sqrt_hz=factor * 10e-12)
        budget = ob.receiver_noise_budget(CASE, rx, expected=EXPECTED)
        for a, b in (
            (baseline.level0, budget.level0),
            (baseline.level1, budget.level1),
        ):
            assert b == replace(a, tia_rms_a=factor * a.tia_rms_a)
            assert b.tia_rms_a**2 == factor**2 * a.tia_rms_a**2
    assert CASE == PROVIDER.evaluate(LEVELS, frequency_hz=50e9)


def test_t04_rin_zero_db_is_one_per_hz_and_uses_local_slope() -> None:
    for db in (None, 0.0):
        rx = replace(RX, rin_db_per_hz=db)
        budget = ob.receiver_noise_budget(CASE, rx, expected=EXPECTED)
        for terms, point in (
            (budget.level0, CASE.level0),
            (budget.level1, CASE.level1),
        ):
            factor = 0 if db is None else sqrt(50e9)
            assert terms.rin_rms_a == pytest.approx(
                factor
                * point.differential_responsivity_a_per_w
                * point.optical_power_w,
                rel=1e-12,
                abs=0,
            )
    flat = replace(
        CASE, level1=replace(CASE.level1, differential_responsivity_a_per_w=0)
    )
    assert ob.receiver_noise_budget(flat, RX, expected=EXPECTED).level1.rin_rms_a == 0
    with pytest.raises(ValueError, match="rin_db_per_hz"):
        ob.receiver_noise_budget(
            CASE, replace(RX, rin_db_per_hz=4000.0), expected=EXPECTED
        )


@pytest.mark.parametrize(
    "spectrum", [0.0, {}, {"dark": 1e-24}, {"illuminated": 2e-24}, {"system": 3e-24}]
)
def test_t05_never_add_measured_psd_to_white_sources(spectrum: object) -> None:
    for fn in (ob.receiver_noise_budget, ob.evaluate_receiver):
        with pytest.raises(ValueError, match="measured_psd"):
            fn(CASE, RX, expected=EXPECTED, measured_psd=spectrum)


@pytest.mark.parametrize(
    "frequency_hz,rate_baud",
    [(None, 100e9), (0.0, None), (0.0, 100e9), (50e9, None), (50e9, 160e9)],
)
def test_t03_t06_noise_can_ignore_missing_or_irrelevant_signal_response(
    frequency_hz: float | None, rate_baud: float | None
) -> None:
    case = PROVIDER.evaluate(LEVELS, frequency_hz=frequency_hz)
    rx = replace(RX, symbol_rate_baud=rate_baud)
    assert ob.receiver_noise_budget(
        case, rx, expected=EXPECTED
    ) == ob.receiver_noise_budget(CASE, RX, expected=EXPECTED)
    with pytest.raises(ValueError, match="frequency_hz"):
        ob.evaluate_receiver(case, rx, expected=EXPECTED)


def test_t05_unknown_noise_model_is_not_summed_as_white_shot_noise() -> None:
    class MeasuredLevel(ob.PDLevel):
        noise_model = "measured_total"

    measured = MeasuredLevel(
        optical_power_w=LEVELS.p0_w,
        photocurrent_a=CASE.level0.photocurrent_a,
        dark_current_a=PD.dark_current_a,
        differential_responsivity_a_per_w=CASE.level0.differential_responsivity_a_per_w,
        connection=connection(),
    )
    with pytest.raises(ValueError, match="noise_model"):
        ob.evaluate_receiver(replace(CASE, level0=measured), RX, expected=EXPECTED)


def test_t06_no_signal_filtering_and_missing_curve_lookup() -> None:
    dc = PROVIDER.evaluate(LEVELS)
    result = ob.evaluate_receiver(dc, NO_RATE, expected=EXPECTED)
    assert result.frequency_hz is None and result.signal_method == "none"
    assert result.bandwidth_gain == 1
    assert result.effective_delta_i_a == dc.delta_i_a
    assert result.mu0_a == dc.level0.photocurrent_a
    assert result.mu1_a == dc.level1.photocurrent_a
    curved = replace(PD, bandwidth_curve=(ob.BandwidthPoint(1e-5, 50e9),))
    skipped = ob.StaticPDProvider(curved, connection()).evaluate(LEVELS)
    assert (
        ob.receiver_noise_budget(skipped, NO_RATE, expected=EXPECTED)
        == result.noise_budget
    )
    with pytest.raises(ValueError, match="symbol_rate_baud"):
        ob.evaluate_receiver(skipped, NO_RATE, expected=EXPECTED)


def test_t06_one_pole_once_preserves_mean_and_noise() -> None:
    r = ob.evaluate_receiver(CASE, RX, expected=EXPECTED)
    assert r.signal_method == "one_pole" and r.frequency_hz == 50e9
    assert r.bandwidth_gain == pytest.approx(0.8479983040051, rel=1e-12)
    assert r.effective_delta_i_a == pytest.approx(120.0448793865e-6, rel=1e-9, abs=0)
    assert r.mu0_a + r.mu1_a == pytest.approx(
        CASE.level0.photocurrent_a + CASE.level1.photocurrent_a, rel=1e-12, abs=0
    )
    dc = PROVIDER.evaluate(LEVELS)
    assert (
        r.noise_budget
        == ob.evaluate_receiver(dc, NO_RATE, expected=EXPECTED).noise_budget
    )

    class DuplicatePole(ob.PDResponse):
        applied_poles = ("loaded_pd", "loaded_pd")

    repeated = DuplicatePole(
        average_power_w=LEVELS.pavg_w,
        frequency_hz=50e9,
        bandwidth_3db_hz=80e9,
        connection=connection(),
    )
    with pytest.raises(ValueError, match="applied_poles"):
        ob.evaluate_receiver(replace(CASE, response=repeated), RX, expected=EXPECTED)


def test_t06_unrepresentable_swing_is_not_a_valid_zero_signal() -> None:
    response = replace(CASE.response, bandwidth_3db_hz=1e-310)
    assert response.signal_gain > 0 and response.signal_gain * CASE.delta_i_a == 0
    with pytest.raises(ValueError, match="effective_delta_i_a"):
        ob.evaluate_receiver(replace(CASE, response=response), RX, expected=EXPECTED)


def test_t07_threshold_both_error_tails_and_reference_ber() -> None:
    optimal = ob.evaluate_receiver(CASE, RX, expected=EXPECTED)
    mid = ob.evaluate_receiver(CASE, RX, expected=EXPECTED, optimize_threshold=False)
    assert optimal.mu0_a == pytest.approx(58.59007484096e-6, rel=1e-9, abs=0)
    assert optimal.mu1_a == pytest.approx(178.6349542274e-6, rel=1e-9, abs=0)
    assert optimal.threshold_a == pytest.approx(111.0257440966e-6, rel=1e-9, abs=0)
    assert mid.threshold_a == pytest.approx(118.6125145342e-6, rel=1e-9, abs=0)
    assert optimal.threshold_a < mid.threshold_a
    assert optimal.q_rx == pytest.approx(21.61640144017, rel=1e-9)
    assert optimal.ber == pytest.approx(6.245514609032e-104, rel=1e-6, abs=0)
    assert mid.ber == pytest.approx(1.207872039398e-82, rel=1e-6, abs=0)
    assert optimal.ber_from_q == pytest.approx(6.296062320825e-104, rel=1e-6, abs=0)
    assert optimal.ber < optimal.ber_from_q < mid.ber
    for result in (optimal, mid):
        assert not result.ber_underflow and not result.ber_from_q_underflow
        noise = result.noise_budget
        z0 = (result.threshold_a - result.mu0_a) / noise.level0.total_rms_a
        z1 = (result.mu1_a - result.threshold_a) / noise.level1.total_rms_a
        assert result.ber == pytest.approx(
            0.25 * (erfc(z0 / sqrt(2)) + erfc(z1 / sqrt(2))), rel=1e-10, abs=0
        )
        # A coordinate change cannot add dark shot noise or change the decision.
        offset = 1e-3
        shifted = ob.ber_from_gaussian_levels(
            result.mu0_a + offset,
            result.mu1_a + offset,
            noise.level0.total_rms_a,
            noise.level1.total_rms_a,
            optimize_threshold=result is optimal,
        )
        assert shifted["ber"] == pytest.approx(result.ber, rel=1e-10, abs=0)
        assert shifted["threshold_a"] - offset == pytest.approx(
            result.threshold_a, rel=1e-12, abs=0
        )


def test_t07_deep_saturation_relative_decision_and_equal_variances() -> None:
    pd = replace(PD, saturation_power_w=1e-17)
    case = ob.StaticPDProvider(pd, connection()).evaluate(LEVELS, frequency_hz=50e9)
    assert case.level0.photocurrent_a == case.level1.photocurrent_a
    r = ob.evaluate_receiver(case, RX, expected=EXPECTED)
    assert r.mu0_a == r.mu1_a == r.threshold_a
    assert r.noise_budget.level0.total_rms_a == r.noise_budget.level1.total_rms_a
    assert r.effective_delta_i_a > 0 and r.q_rx > 0
    assert r.q_rx == pytest.approx(
        case.delta_i_a
        * case.response.signal_gain
        / (2 * r.noise_budget.level0.total_rms_a),
        rel=1e-12,
        abs=0,
    )
    assert r.ber == r.ber_from_q == 0.5
    legacy = ob.calculate_ber_from_oma(-8.0, 6.0, pd, RX)
    assert r.q_rx == pytest.approx(legacy["q_rx"], rel=1e-12, abs=0)


def test_t07_unfiltered_upper_threshold_uses_the_stable_swing() -> None:
    # Rounding I1 independently used to place the threshold above mu1 here.
    levels = ob.nrz_levels_from_oma_er(ob.dbm_to_watt(-80), 6)
    case = PROVIDER.evaluate(levels)
    result = ob.evaluate_receiver(case, ob.Receiver(50e9, 0), expected=EXPECTED)
    assert result.mu0_a < result.threshold_a == result.mu1_a
    assert result.mu1_a == pytest.approx(case.level1.photocurrent_a, rel=1e-14, abs=0)
    legacy = ob.calculate_ber_from_oma(-80, 6, PD, ob.Receiver(50e9, 0))
    assert legacy["threshold_a"] == legacy["mu1_a"] == legacy["i1_a"]
    assert result.ber == pytest.approx(legacy["ber"], rel=1e-12, abs=0)


def test_t07_endpoint_optimum_and_zero_noise() -> None:
    provider = ob.StaticPDProvider(ob.Photodiode(1, 0), connection())
    levels = ob.nrz_levels_from_oma_er(1e-10, 6)
    case = provider.evaluate(levels)
    rx = ob.Receiver(50e9, 0)
    result = ob.evaluate_receiver(case, rx, expected=EXPECTED)
    assert result.threshold_a == result.mu1_a
    mid = ob.evaluate_receiver(case, rx, expected=EXPECTED, optimize_threshold=False)
    assert result.ber < mid.ber
    # A hand-entered dark-subtracted zero at optical 0 with all other sources off.
    zero = replace(case.level0, photocurrent_a=0.0)
    dead = replace(case, level0=zero, delta_i_a=case.level1.photocurrent_a)
    assert ob.receiver_noise_budget(dead, rx, expected=EXPECTED).level0.total_rms_a == 0
    with pytest.raises(ValueError, match="sigma0_a"):
        ob.evaluate_receiver(dead, rx, expected=EXPECTED)


def test_t07_linear_oma_monotonicity_and_explicit_underflow() -> None:
    provider = ob.StaticPDProvider(ob.Photodiode(0.8, 1e-9), connection())
    rx = ob.Receiver(25e9, 10e-12, -150.0)
    previous = 0.5
    for dbm in (-30.0, -20.0, -17.0, -10.0, -5.0, 0.0):
        levels = ob.nrz_levels_from_oma_er(ob.dbm_to_watt(dbm), 6.0)
        result = ob.evaluate_receiver(provider.evaluate(levels), rx, expected=EXPECTED)
        assert 0 <= result.ber <= previous
        assert result.effective_delta_i_a == 0.8 * levels.oma_w
        previous = result.ber
    assert result.ber == result.ber_from_q == 0
    assert result.ber_underflow and result.ber_from_q_underflow


@pytest.mark.parametrize("optimize", [False, True])
def test_t00_linear_static_and_interpolated_curve_match_legacy(optimize: bool) -> None:
    curve = replace(PD, bandwidth_curve=(ob.BandwidthPoint(1e-3, 20e9),))
    for pd, rx in (
        (ob.Photodiode(0.8, 1e-9), NO_RATE),
        (PD, NO_RATE),
        (PD, RX),
        (curve, RX),
    ):
        provider = ob.StaticPDProvider(pd, connection())
        frequency = None if rx.symbol_rate_baud is None else rx.symbol_rate_baud / 2
        for dbm in (-25.0, -17.0, -8.0):
            legacy = ob.calculate_ber_from_oma(dbm, 6.0, pd, rx, optimize)
            levels = ob.nrz_levels_from_oma_er(ob.dbm_to_watt(dbm), 6.0)
            case = provider.evaluate(levels, frequency_hz=frequency)
            result = ob.evaluate_receiver(
                case, rx, expected=EXPECTED, optimize_threshold=optimize
            )
            for key in (
                "bandwidth_gain",
                "effective_delta_i_a",
                "mu0_a",
                "mu1_a",
                "threshold_a",
                "q_rx",
                "ber",
                "ber_from_q",
            ):
                assert getattr(result, key) == pytest.approx(
                    legacy[key], rel=1e-9, abs=0
                ), key
            for i, terms in enumerate(
                (result.noise_budget.level0, result.noise_budget.level1)
            ):
                assert terms.total_rms_a == pytest.approx(
                    legacy[f"sigma{i}_a"], rel=1e-12, abs=0
                )


def test_example_15(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    example = import_module("examples.15_receiver_analysis")
    assert capsys.readouterr().out == ""
    example.main()
    output = capsys.readouterr().out
    assert "合計 2424.991" in output and "合計 3128.426" in output
    assert "10 pA/√Hz  暗雑音 4.003 nA RMS" in output
    assert output.count("BER 6.245515e-104") == 2
    assert "20 pA/√Hz  暗雑音 4.003 nA RMS" in output
    assert "BER 1.493584e-36" in output
    assert "4 nA  暗雑音 8.005 nA RMS" in output
    assert "総光基準  BER 4.671900e-12" in output
    assert "送信光基準  BER 4.036109e-13" in output
