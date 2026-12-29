"""T00, T08 and T09: constrained RX windows and inverse OMA at the PD input."""

from dataclasses import replace
from importlib import import_module
from math import exp, nan
from pathlib import Path

import pytest

import oma_ber as ob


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


PD = ob.Photodiode(
    0.9, 1e-9, 80e9, saturation_model="static_1db", saturation_power_w=1e-3
)
RX = ob.Receiver(50e9, 10e-12, -150, symbol_rate_baud=100e9)
PROVIDER = ob.StaticPDProvider(PD, connection())
ER = 6.0
TARGET = 1e-12


def search(pd=PD, rx=RX, target=TARGET, **options):
    return ob.receiver_oma_intervals_dbm(
        target,
        ER,
        ob.StaticPDProvider(pd, connection()),
        rx,
        expected=connection(),
        **options,
    )


def levels(x):
    return ob.nrz_levels_from_oma_er(ob.dbm_to_watt(x), ER)


def bounds(window, lo, hi):
    assert (window.lower_dbm, window.upper_dbm) == pytest.approx((lo, hi), abs=1e-8)


def test_sweep_retains_order_repeats_and_rating_margins():
    xs = [-8, -12, -8]
    pd = replace(PD, max_level1_power_w=120e-6)
    provider = ob.StaticPDProvider(pd, connection())
    rows = ob.receiver_sweep_oma(xs, ER, provider, RX, expected=connection())
    assert [row.oma_dbm for row in rows] == xs
    assert rows[0] == rows[-1]
    assert (
        rows[0].case.level1_rating_margin_db < 0 < rows[1].case.level1_rating_margin_db
    )
    for row in rows:
        assert row.case == provider.evaluate(levels(row.oma_dbm), frequency_hz=50e9)
        assert row.result == ob.evaluate_receiver(row.case, RX, expected=connection())
        legacy = ob.calculate_ber_from_oma(row.oma_dbm, ER, pd, RX)
        assert row.result.ber == pytest.approx(legacy["ber"], rel=1e-9, abs=0)


def test_t00_linear_04_and_dormant_saturation_reference():
    pd = ob.Photodiode(0.8, 1e-9, saturation_power_w=1e-6)
    rx = ob.Receiver(25e9, 10e-12, -150)
    s = search(pd, rx, 1e-6, oma_dbm_max=0, limit_to_saturation=True)
    assert s.pd_range.static_p1_w is None
    assert s.required_oma_dbm == pytest.approx(-17.169077139, abs=1e-6)
    assert s.intervals[0].upper_reasons == {"search"}
    assert search(pd, rx, 0.499999).required_oma_dbm == -40


def test_t00_dark_current_penalty_and_round_trip():
    required = []
    for dark_a, expected in (
        (0.0, -13.6035799145),
        (1e-9, -13.6035732891),
        (1e-6, -13.5969648045),
        (10e-6, -13.5383380774),
        (100e-6, -13.0268328267),
    ):
        pd = replace(PD, dark_current_a=dark_a)
        result = search(pd)
        x = result.required_oma_dbm
        assert result.status == "completed" and x == result.infimum_oma_dbm
        assert x == pytest.approx(expected, abs=1e-6)
        assert x == pytest.approx(ob.required_oma_dbm(TARGET, ER, pd, RX), abs=1e-8)
        assert ob.calculate_ber_from_oma(x, ER, pd, RX)["ber"] == pytest.approx(
            TARGET, rel=1e-6, abs=0
        )
        required.append(x)
    assert required[1] - required[0] == pytest.approx(6.6254e-6, abs=1e-8)


@pytest.mark.parametrize(
    ("swing", "static", "upper", "reason"),
    [
        (1.0, False, -1.939812755, "swing_compression"),
        (1.0, True, -1.939812755, "swing_compression"),
        (None, True, -1.256275775, "static_p1"),
        (None, False, 10, "search"),
    ],
)
def test_t08_example_11_three_caps(swing, static, upper, reason):
    s = search(limit_to_saturation=static, max_modulation_compression_db=swing)
    assert s.status == "completed" and not s.unresolved_ranges
    (window,) = s.intervals
    bounds(window, -13.603573289, upper)
    assert window.lower_closed and window.upper_closed
    assert window.lower_reasons == {"ber"} and window.upper_reasons == {reason}
    assert s.required_oma_dbm == window.lower_dbm
    a, b = ob.receiver_sweep_oma(
        [window.lower_dbm, window.upper_dbm], ER, PROVIDER, RX, expected=connection()
    )
    assert a.result.ber == pytest.approx(TARGET, rel=1e-6, abs=0)
    assert b.result.ber <= TARGET
    if swing is not None:
        assert b.case.modulation_compression_db == pytest.approx(swing, abs=1e-10)
        assert b.case.level1.optical_power_w == pytest.approx(0.854371e-3, abs=1e-9)
    elif static:
        assert b.case.static_p1_margin_db == pytest.approx(0, abs=1e-12)
        assert b.case.modulation_compression_db == pytest.approx(1.335539, abs=1e-6)
    else:
        assert b.result.ber == pytest.approx(4.27e-58, rel=0.01, abs=0)


def test_t08_example_10_coincident_ber_rating_and_search(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    example = import_module("examples.10_plot_pd_bandwidth")
    rx = replace(example.RX, symbol_rate_baud=100e9)
    s = search(example.PD, rx)
    assert s.status == "completed" and len(s.knots_dbm) == len(
        example.PD.bandwidth_curve
    )
    (window,) = s.intervals
    bounds(window, -12.087758472, -8.656314937)
    assert window.lower_reasons == window.upper_reasons == {"ber"}
    for x in (window.lower_dbm, window.upper_dbm):
        assert ob.calculate_ber_from_oma(x, ER, example.PD, rx)["ber"] == pytest.approx(
            TARGET, rel=1e-6, abs=0
        )
    pd = replace(example.PD, max_level1_power_w=levels(window.upper_dbm).p1_w)
    tied = search(pd, rx, oma_dbm_max=window.upper_dbm)
    assert tied.intervals[0].upper_reasons == {"ber", "level1_rating", "search"}
    assert tied.required_oma_dbm == pytest.approx(s.required_oma_dbm, abs=1e-8)
    (old,) = ob.oma_intervals_dbm(TARGET, ER, pd, rx, oma_dbm_max=window.upper_dbm)
    assert old.upper_source == "ber"


def test_t08_singleton_closed_and_legacy_priority():
    pd = replace(PD, max_level1_power_w=1e-3)
    start = ob.oma_power_limit_dbm(ER, pd)
    s = search(pd, oma_dbm_min=start, limit_to_saturation=True)
    (point,) = s.intervals
    assert s.status == "completed" and s.evaluations == 1
    assert point.lower_dbm == point.upper_dbm == s.required_oma_dbm == start
    assert point.lower_reasons == {"search"}
    assert point.upper_reasons == {"level1_rating", "static_p1"}
    (old,) = ob.oma_intervals_dbm(TARGET, ER, pd, RX, start, limit_to_saturation=True)
    assert (old.lower_source, old.upper_source) == ("search", "power_limit")


def test_t08_tangent_minimum_and_nearby_targets():
    pd = ob.Photodiode(
        0.8,
        1e-9,
        40e9,
        saturation_model="static_1db",
        saturation_power_w=ob.dbm_to_watt(-15),
    )
    rx = ob.Receiver(25e9, 10e-12, -150)
    minimum = 1.8900331857020146e-13
    (point,) = search(pd, rx, minimum).intervals
    assert point.width_db == 0
    assert point.lower_dbm == pytest.approx(-12.143858, abs=1e-5)
    assert point.lower_reasons == point.upper_reasons == {"ber"}
    (near,) = search(pd, rx, minimum * (1 + 1e-7)).intervals
    assert 0 < near.width_db < 0.001
    assert not search(pd, rx, minimum * (1 - 1e-7)).intervals


def test_t08_split_at_abrupt_drop_and_last_calibration_point():
    pd = ob.Photodiode(
        0.8,
        1e-9,
        40e9,
        bandwidth_curve=(
            ob.BandwidthPoint(50e-6, 40e9),
            ob.BandwidthPoint(50.0001e-6, 8e9),
            ob.BandwidthPoint(200e-6, 8e9),
        ),
    )
    rx = ob.Receiver(25e9, 10e-12, -150, 50e9)
    s = search(pd, rx)
    a, b = s.intervals
    assert s.status == "completed" and a.upper_dbm < b.lower_dbm
    assert a.upper_reasons == b.lower_reasons == {"ber"}
    assert b.upper_closed and b.upper_reasons == {"calibration"}
    assert levels(b.upper_dbm).pavg_w == pytest.approx(200e-6, rel=1e-12)
    for x in (a.lower_dbm, a.upper_dbm, b.lower_dbm):
        assert ob.calculate_ber_from_oma(x, ER, pd, rx)["ber"] == pytest.approx(
            TARGET, rel=1e-6, abs=0
        )
    with pytest.raises(ValueError, match="symbol_rate_baud"):
        search(pd, replace(rx, symbol_rate_baud=None))


def test_t09_empty_and_no_domain_have_different_diagnostics():
    missed = search(oma_dbm_max=-20)
    assert missed.status == "completed" and not missed.intervals
    assert missed.best_ber == pytest.approx(0.0459224, abs=1e-7)
    empty = search(oma_dbm_min=-1, oma_dbm_max=0, limit_to_saturation=True)
    assert empty.status == "no_domain" and not empty.intervals
    assert empty.evaluations == 0 and empty.best_ber is None
    assert "static_p1" in empty.excluded_ranges[0].upper_reasons
    assert missed.required_oma_dbm is empty.required_oma_dbm is None
    with pytest.raises(ValueError, match="minimum BER"):
        ob.required_oma_dbm(TARGET, ER, PD, RX, oma_dbm_max=-20)
    with pytest.raises(ValueError, match="limits exclude"):
        ob.required_oma_dbm(TARGET, ER, PD, RX, -1, 0, limit_to_saturation=True)


class Synthetic:
    """Independent domain, failure and loaded-response fixtures for H04."""

    connection = connection()

    def __init__(
        self, data=ob.PDRange(), *, fail=None, gain=None, slope=None, compression=None
    ):
        self.data = data
        self.fail = fail
        self.gain = gain
        self.slope = slope
        self.compression = compression
        self.trials = []

    def range_for_er(self, er_db, *, frequency_hz):
        assert er_db == ER and frequency_hz == 50e9
        return self.data

    def evaluate(self, levels, *, frequency_hz):
        x = ob.watt_to_dbm(levels.oma_w)
        self.trials.append(x)
        if self.fail and self.fail(x):
            raise ob.TransportConvergenceError(
                "level1", levels.p1_w, "synthetic failure"
            )
        case = PROVIDER.evaluate(levels, frequency_hz=frequency_hz)
        if self.gain:
            slope = self.slope(x) if self.slope else 1.0
            response = replace(
                case.response,
                dc_slope_a_per_w=slope,
                response_a_per_w=complex(self.gain(x) * slope),
            )
            case = replace(case, response=response)
        if self.compression:
            reference = case.delta_i_a * 10 ** (self.compression(x) / 20) / levels.oma_w
            case = replace(case, reference_responsivity_a_per_w=reference)
        return case


def synthetic_search(provider, lo=-16, hi=-2, **options):
    return ob.receiver_oma_intervals_dbm(
        TARGET, ER, provider, RX, lo, hi, expected=connection(), **options
    )


def synthetic_ber(monkeypatch, curve):
    # Only substitute the test curve after actual RX connection and gain checks.
    def evaluate(case, rx, *, expected):
        result = ob.evaluate_receiver(case, rx, expected=expected)
        return replace(result, ber=curve(ob.watt_to_dbm(case.levels.oma_w)))

    monkeypatch.setattr("oma_ber.oma_search.evaluate_receiver", evaluate)


@pytest.fixture
def parabola(monkeypatch):
    # BER <= target exactly on [-13, -3] dBm before additional constraints.
    synthetic_ber(monkeypatch, lambda x: TARGET * (0.5 + (x + 8) ** 2 / 50))


def test_t09_subgrid_valley_with_and_without_a_knot(monkeypatch):
    def dip(x):
        return 1e-9 * (1 + x / 10) * (1 - 0.9999 * exp(-(((x - 0.375) / 0.01) ** 2)))

    synthetic_ber(monkeypatch, dip)
    missed = synthetic_search(Synthetic(), 0, 1)
    assert missed.status == "completed" and not missed.intervals
    assert missed.max_step_db == 0.25 and not missed.width_guaranteed
    assert missed.best_ber == pytest.approx(1e-9, abs=0, rel=1e-10)
    knot = ob.PowerDomain(knots_w=(levels(0.375).p0_w,))
    s = synthetic_search(Synthetic(ob.PDRange(level0=knot)), 0, 1)
    assert s.status == "completed" and s.knots_dbm == pytest.approx((0.375,))
    (window,) = s.intervals
    bounds(window, 0.374706003, 0.375293988)
    assert window.lower_reasons == window.upper_reasons == {"ber"}
    assert s.required_oma_dbm == window.lower_dbm
    for x in (window.lower_dbm, window.upper_dbm):
        assert dip(x) == pytest.approx(TARGET, rel=1e-6, abs=0)
    fine = synthetic_search(Synthetic(), 0, 1, max_step_db=0.01)
    assert fine.required_oma_dbm == pytest.approx(window.lower_dbm, abs=1e-9)


def test_t09_open_calibration_then_closed_window_cannot_supply_minimum(parabola):
    level0 = ob.PowerDomain(
        (
            ob.PowerInterval(levels(-12).p0_w, levels(-10).p0_w, lower_closed=False),
            ob.PowerInterval(levels(-8).p0_w),
        )
    )
    provider = Synthetic(ob.PDRange(level0=level0))
    s = synthetic_search(provider)
    first, second = s.intervals
    bounds(first, -12, -10)
    bounds(second, -8, -3)
    assert s.status == "completed" and not s.unresolved_ranges
    assert not first.lower_closed and first.lower_reasons == {"calibration"}
    assert s.infimum_oma_dbm == pytest.approx(-12) and s.required_oma_dbm is None
    assert min(provider.trials) > -12 and not any(-10 < x < -8 for x in provider.trials)


def test_t09_physical_boundary_open_even_at_two_equal_ratings(parabola):
    p = levels(-4)
    data = ob.PDRange(
        level1=ob.PowerDomain(
            (
                ob.PowerInterval(
                    upper_w=p.p1_w, upper_closed=False, upper_reason="physical_limit"
                ),
            )
        ),
        max_level1_power_w=p.p1_w,
        max_average_power_w=p.pavg_w,
    )
    provider = Synthetic(data)
    s = synthetic_search(provider)
    (window,) = s.intervals
    bounds(window, -13, -4)
    assert not window.upper_closed and window.upper_reasons == {
        "physical_limit",
        "level1_rating",
        "average_rating",
    }
    assert max(provider.trials) < -4
    assert s.required_oma_dbm == pytest.approx(-13)
    empty = synthetic_search(Synthetic(data), -4, -2)
    assert empty.status == "no_domain" and empty.evaluations == 0


def test_t09_known_gap_and_open_point_are_not_bridged(parabola):
    for inner, closed in ((-8, True), (-10, False)):
        data = ob.PDRange(
            average=ob.PowerDomain(
                (
                    ob.PowerInterval(upper_w=levels(-10).pavg_w, upper_closed=closed),
                    ob.PowerInterval(lower_w=levels(inner).pavg_w, lower_closed=closed),
                )
            )
        )
        provider = Synthetic(data)
        result = synthetic_search(provider)
        assert result.status == "completed" and not result.unresolved_ranges
        a, b = result.intervals
        bounds(a, -13, -10)
        bounds(b, inner, -3)
        assert a.upper_reasons == b.lower_reasons == {"calibration"}
        assert a.upper_closed == b.lower_closed == closed
        (gap,) = result.excluded_ranges
        bounds(gap, -10, inner)
        assert gap.lower_closed == gap.upper_closed == (not closed)
        assert result.required_oma_dbm == pytest.approx(-13)
        assert not any(-10 < x < inner for x in provider.trials)


@pytest.mark.parametrize(
    ("failure", "before", "after", "step", "knots"),
    [
        (-15, -16, -14, 1, ()),
        (-2.5, -2.8, -2.2, 0.31, (-2.8, -2.2)),
    ],
)
def test_t09_low_and_high_failure(parabola, failure, before, after, step, knots):
    data = ob.PDRange(
        level1=ob.PowerDomain(knots_w=tuple(levels(x).p1_w for x in knots))
    )
    provider = Synthetic(data, fail=lambda x: abs(x - failure) < 1e-12)
    s = synthetic_search(provider, max_step_db=step)
    assert s.status == "partial" and s.evaluations == len(provider.trials)
    (hole,) = s.unresolved_ranges
    bounds(hole, before, after)
    assert not hole.lower_closed and not hole.upper_closed
    (issue,) = s.failures
    assert issue.failed_oma_dbm == pytest.approx(failure)
    assert issue.last_valid_dbm == pytest.approx(before)
    assert issue.stage == "level1" and "synthetic failure" in issue.detail
    assert issue.optical_power_w == pytest.approx(levels(failure).p1_w, rel=1e-12)
    (window,) = s.intervals
    bounds(window, -13, -3)
    if failure < -13:
        assert s.infimum_oma_dbm is s.required_oma_dbm is None
    else:
        assert s.required_oma_dbm == pytest.approx(-13)


def test_t09_failure_at_start_of_another_domain_has_no_previous_trial(parabola):
    level0 = ob.PowerDomain(
        (
            ob.PowerInterval(upper_w=levels(-14).p0_w),
            ob.PowerInterval(lower_w=levels(-12).p0_w),
        )
    )
    s = synthetic_search(
        Synthetic(ob.PDRange(level0=level0), fail=lambda x: abs(x + 12) < 1e-10)
    )
    assert s.status == "partial" and s.failures[0].last_valid_dbm is None
    assert s.required_oma_dbm is None and s.intervals[0].lower_dbm > -12


def test_t09_failure_inside_a_root_bracket_never_becomes_a_root(parabola):
    s = synthetic_search(
        Synthetic(fail=lambda x: -13.1 < x < -12.9), -15.5, -2.5, max_step_db=1
    )
    assert s.status == "partial"
    assert s.required_oma_dbm is None and s.infimum_oma_dbm is None
    bounds(s.unresolved_ranges[0], -13.5, -12.5)
    assert s.intervals[0].lower_reasons == {"unresolved"}
    assert s.intervals[0].lower_dbm == pytest.approx(-12.5)


def test_t09_no_candidate_and_exhausted_budget_are_not_completed_misses(parabola):
    for s in (
        synthetic_search(Synthetic(fail=lambda x: x < -15), -16, -14),
        synthetic_search(Synthetic(), max_evaluations=58),
        synthetic_search(Synthetic(), max_step_db=1e-20),
    ):
        assert s.status == "partial" and s.unresolved_ranges
        assert s.evaluations <= s.max_evaluations
        assert s.required_oma_dbm is None and not s.intervals
    assert s.failures[0].stage == "budget"


def test_t08_nonmonotone_swing_and_gain_have_separate_endpoints(parabola):
    p = Synthetic(
        gain=lambda x: 1 + (4 - (x + 8) ** 2) / 100,
        compression=lambda x: 1 + ((x + 8) ** 2 - 16) / 32,
    )
    s = synthetic_search(p, max_modulation_compression_db=1)
    assert s.status == "completed"
    a, b = s.intervals
    bounds(a, -12, -10)
    bounds(b, -6, -4)
    assert a.lower_reasons == b.upper_reasons == {"swing_compression"}
    assert a.upper_reasons == b.lower_reasons == {"nrz_limit"}
    assert a.upper_closed and b.lower_closed


def test_t08_gain_tangent_and_zero_slope(parabola):
    touch = synthetic_search(Synthetic(gain=lambda x: 1 + (x + 8.13) ** 2 / 100))
    (point,) = touch.intervals
    assert touch.status == "completed" and point.width_db == 0
    assert point.lower_reasons == point.upper_reasons == {"nrz_limit"}
    assert touch.required_oma_dbm == pytest.approx(-8.13, abs=1e-6)
    cut = synthetic_search(
        Synthetic(gain=lambda x: 0.9, slope=lambda x: max(0.0, -7.1 - x))
    )
    (window,) = cut.intervals
    bounds(window, -13, -7.1)
    assert not window.upper_closed and window.upper_reasons == {"nrz_limit"}
    assert cut.required_oma_dbm == pytest.approx(-13)


@pytest.mark.parametrize(
    "options",
    [
        {"max_step_db": 0},
        {"max_step_db": nan},
        {"max_evaluations": True},
        {"max_evaluations": 0},
        {"limit_to_saturation": 1},
        {"max_modulation_compression_db": -1},
        {"target": 0.5},
        {"oma_dbm_min": 10},
        {"oma_dbm_max": 1e10},
    ],
)
def test_search_rejects_invalid_settings(options):
    with pytest.raises(ValueError):
        search(**options)


def test_conditions_checked_before_empty_sweep_and_inverse():
    wrong = replace(connection(), load_ohm=75)
    with pytest.raises(ValueError, match="load_ohm"):
        ob.receiver_sweep_oma([], ER, PROVIDER, RX, expected=wrong)
    with pytest.raises(ValueError, match="oma_w|er_db"):
        ob.receiver_sweep_oma([], 0, PROVIDER, RX, expected=connection())
    with pytest.raises(ValueError, match="load_ohm"):
        ob.receiver_oma_intervals_dbm(TARGET, ER, PROVIDER, RX, expected=wrong)
    with pytest.raises(ValueError, match="bandwidth_3db_hz"):
        search(ob.Photodiode(0.8, 1e-9))
    with pytest.raises(ValueError, match="provider"):
        synthetic_search(None)


def test_point_only_provider_can_sweep_without_declaring_a_range(transport_pd):
    source = ob.TransportPDProvider(transport_pd, connection())

    class Points:
        connection = source.connection
        evaluate = source.evaluate

    point_only = Points()
    a, b = ob.receiver_sweep_oma([-8, -10], ER, point_only, RX, expected=connection())
    assert a.case == source.evaluate(levels(-8), frequency_hz=50e9)
    assert a.result.signal_method == b.result.signal_method == "loaded_complex"
    assert a.result.ber < b.result.ber
    with pytest.raises(ValueError, match="range_for_er"):
        synthetic_search(point_only)


def test_power_metadata_validation():
    with pytest.raises(ValueError, match="upper_w"):
        ob.PowerInterval(1e-3, 1e-6)
    with pytest.raises(ValueError, match="ordered"):
        ob.PowerDomain((ob.PowerInterval(), ob.PowerInterval()))
    with pytest.raises(ValueError, match="knots_w"):
        ob.PowerDomain(knots_w=(2e-3, 1e-3))
    with pytest.raises(ValueError, match="max_level1_power_w"):
        ob.PDRange(max_level1_power_w=0)


def test_t09_consecutive_failures_and_shared_knot_are_recorded_once(parabola):
    data = ob.PDRange(average=ob.PowerDomain(knots_w=(levels(-9).pavg_w,)))
    provider = Synthetic(data, fail=lambda x: -10.1 < x < -8.9)
    s = synthetic_search(provider, max_step_db=1.01)
    assert s.status == "partial"
    a, b = s.failures
    assert (a.failed_oma_dbm, a.last_valid_dbm) == pytest.approx((-10, -11))
    assert b.failed_oma_dbm == pytest.approx(-9) and b.last_valid_dbm is None
    (hole,) = s.unresolved_ranges
    bounds(hole, -11, -8)
    assert s.required_oma_dbm == pytest.approx(-13)


def test_t09_budget_after_completed_piece_retains_minimum(parabola):
    data = ob.PDRange(level0=ob.PowerDomain(knots_w=(levels(-6).p0_w,)))
    first = synthetic_search(Synthetic(data), hi=-6, max_step_db=1.1)
    s = synthetic_search(
        Synthetic(data), max_step_db=1.1, max_evaluations=first.evaluations + 1
    )
    assert s.status == "partial" and s.failures[0].stage == "budget"
    assert s.required_oma_dbm == pytest.approx(-13)
    (known,) = s.intervals
    bounds(known, -13, -6)
    assert known.upper_closed and known.upper_reasons == {"unresolved"}
    (hole,) = s.unresolved_ranges
    assert not hole.lower_closed and hole.lower_dbm == known.upper_dbm


def test_t08_gain_contact_inside_valid_domain_supplies_ber_knot(monkeypatch):
    def dip(x):
        return 1e-9 * (1 + x / 10) * (1 - 0.9999 * exp(-(((x - 0.375) / 0.01) ** 2)))

    synthetic_ber(monkeypatch, dip)
    s = synthetic_search(
        Synthetic(gain=lambda x: 1 - (x - 0.375) ** 2), 0, 1, max_step_db=0.21
    )
    assert s.status == "completed"
    (window,) = s.intervals
    bounds(window, 0.374706003, 0.375293988)
    assert window.lower_reasons == window.upper_reasons == {"ber"}
