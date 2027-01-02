"""T00, T08 and T09: constrained RX windows and inverse OMA at the PD input."""

from dataclasses import replace
from importlib import import_module
from math import exp, inf, log, nan, nextafter
from pathlib import Path

import pytest
from numpy import logaddexp
from scipy.optimize import brentq
from scipy.special import log_ndtr, ndtri_exp

import oma_ber as ob
import oma_ber._oma_solver as oma_solver
import oma_ber.oma_search as oma_search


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


@pytest.fixture
def trials(monkeypatch):
    # Record actual PD calls in dBm, before the round trip through watts.
    history = []
    original = oma_search._case

    def record(x, *args):
        history.append(x)
        return original(x, *args)

    monkeypatch.setattr(oma_search, "_case", record)
    return history


def contains(span, x):
    return (span.lower_dbm < x or (span.lower_closed and span.lower_dbm == x)) and (
        x < span.upper_dbm or (span.upper_closed and x == span.upper_dbm)
    )


@pytest.fixture
def r04_table(acquisition):
    # The 1 mW row is close to 1 dB compression but is not a declaration.
    return ob.MeasuredPDProvider(
        acquisition=acquisition,
        dc_kind="terminal_fixed_dark",
        rf_kind="loaded_absolute",
        frequencies_hz=(50e9,),
        samples=tuple(
            ob.TerminalSample(
                optical_power_w=mw * 1e-3,
                total_current_a=ma * 1e-3,
                dc_slope_a_per_w=slope,
                response_a_per_w=(complex(h),),
            )
            for mw, ma, slope, h in (
                (0, 0, 0.9, 0.6),
                (1, 0.8021258443, 0.65, 0.5),
                (2, 1.3, 0.4, 0.3),
            )
        ),
    )


def r04_search(table, **options):
    return ob.receiver_oma_intervals_dbm(
        TARGET,
        ER,
        table,
        RX,
        -15,
        3,
        expected=replace(connection(), circuit_id="20fF"),
        **options,
    )


@pytest.mark.parametrize("pc_w", [None, 1e-3])
def test_t08c_no_static_request_keeps_calibration_and_ratings(r04_table, pc_w):
    table = replace(r04_table, static_p1_w=pc_w)
    s = r04_search(table)
    assert s.status == "completed" and not s.limit_to_saturation
    (window,) = s.intervals
    assert window.upper_dbm == pytest.approx(1.754024, abs=1e-6)
    assert window.upper_reasons == {"calibration"}
    assert s.pd_range.static_p1_w == pc_w
    assert s.pd_range.static_p1_status == ("unknown" if pc_w is None else "known")
    case = table.evaluate(levels(0), frequency_hz=50e9)
    if pc_w is None:
        assert case.static_p1_margin_db is None
    else:
        assert case.static_p1_margin_db == pytest.approx(-1.256276, abs=1e-6)
    rated = replace(table, max_level1_power_w=1e-3)
    assert r04_search(rated).intervals[0].upper_reasons == {"level1_rating"}


def test_t08c_known_static_point_caps_level1(r04_table):
    table = replace(r04_table, static_p1_w=1e-3)
    s = r04_search(table, limit_to_saturation=True)
    assert s.status == "completed" and s.limit_to_saturation
    (window,) = s.intervals
    assert window.upper_dbm == pytest.approx(-1.256276, abs=1e-6)
    assert window.upper_closed and window.upper_reasons == {"static_p1"}
    pair = levels(window.upper_dbm)
    assert pair.p1_w == pytest.approx(1e-3, rel=1e-12, abs=0)
    case = table.evaluate(pair, frequency_hz=50e9)
    assert case.static_p1_margin_db == pytest.approx(0, abs=1e-12)


def test_t08c_unknown_static_point_rejected_before_trials(r04_table, trials):
    with pytest.raises(ValueError, match="limit_to_saturation.*static_p1_w.*unknown"):
        r04_search(r04_table, limit_to_saturation=True)
    assert trials == []


def test_t08c_declared_static_point_can_coincide_with_other_limits(r04_table):
    table = replace(r04_table, static_p1_w=2e-3, max_level1_power_w=2e-3)
    (window,) = r04_search(table, limit_to_saturation=True).intervals
    assert window.upper_reasons == {"calibration", "level1_rating", "static_p1"}


def test_t08c_linear_looking_measurements_do_not_prove_inapplicability(
    r07_table, trials
):
    with pytest.raises(ValueError, match="static_p1_w.*unknown"):
        r07_search(r07_table, limit_to_saturation=True)
    assert not trials


def test_t08c_unknown_even_with_tighter_independent_limits(trials):
    data = ob.PDRange(max_level1_power_w=1e-6, max_average_power_w=1e-6)
    p = Synthetic(data)
    with pytest.raises(ValueError, match="limit_to_saturation.*static_p1_w.*unknown"):
        synthetic_search(p, limit_to_saturation=True, max_modulation_compression_db=1)
    assert not trials and not p.trials


def test_t03c_measured_static_diagnostics_use_only_declared_point(r04_table):
    expected = replace(connection(), circuit_id="20fF")
    for pc_w in (None, 1e-3):
        table = replace(r04_table, static_p1_w=pc_w)
        for p1_w in (0.5e-3, 1e-3, 2e-3):
            pair = ob.nrz_levels_from_p1_er(p1_w, ER)
            diag = ob.static_p1_diagnostics(
                pair, table, expected=expected, frequency_hz=50e9
            )
            case = table.evaluate(pair, frequency_hz=50e9)
            assert diag.pd_range.static_p1_source == "terminal_table.static_p1_w"
            assert diag.pd_range.static_p1_w == pc_w
            assert diag.static_p1_margin_db == case.static_p1_margin_db
            if pc_w is None:
                assert diag.static_p1_margin_db is None
            else:
                assert diag.static_p1_margin_db == pytest.approx(
                    ob.watt_to_dbm(pc_w) - ob.watt_to_dbm(p1_w)
                )
    with pytest.raises(ValueError, match="frequency_hz"):
        ob.static_p1_diagnostics(pair, table, expected=expected, frequency_hz=25e9)


@pytest.mark.parametrize("pc_w, end_dbm", [(1e-3, -1.256275775), (2e-3, 1.754024182)])
def test_t08g_closed_calibration_and_static_edge_round_trip(
    r07_table, r04_table, pc_w, end_dbm
):
    table = replace(r07_table if pc_w == 1e-3 else r04_table, static_p1_w=pc_w)
    expected = replace(connection(), circuit_id="20fF")
    opts = dict(expected=expected, limit_to_saturation=True)
    result = ob.receiver_oma_intervals_dbm(TARGET, ER, table, RX, -14, 3, **opts)
    assert result.status == "completed" and not result.failures
    edge = result.intervals[-1]
    assert edge.upper_closed and edge.upper_dbm == pytest.approx(end_dbm, abs=1e-9)
    assert edge.upper_reasons == {"calibration", "static_p1"}
    one = ob.receiver_point_dbm(edge.upper_dbm, ER, table, RX, **opts)
    assert one.point is not None and one.boundary_reasons == edge.upper_reasons
    assert one.point.case.static_p1_margin_db == pytest.approx(0, abs=1e-12)
    for pair in (ob.nrz_levels_from_p1_er(pc_w, ER), one.point.case.levels):
        diag = ob.static_p1_diagnostics(
            pair, table, expected=expected, frequency_hz=50e9
        )
        assert diag.pd_range == one.pd_range == result.pd_range
        assert diag.p1_w == pair.p1_w
        assert diag.static_p1_margin_db == pytest.approx(0, abs=1e-12)


def test_t03c_static_status_is_consistent_with_declared_point():
    assert ob.PDRange().static_p1_status == "unknown"
    assert ob.PDRange(static_p1_w=1e-3).static_p1_status == "known"
    with pytest.raises(ValueError, match="static_p1_absence"):
        ob.PDRange(static_p1_absence="not_converged")
    with pytest.raises(ValueError, match="static_p1_w"):
        ob.PDRange(static_p1_w=1e-3, static_p1_absence="not_reached")
    with pytest.raises(ValueError, match="static_p1_source"):
        ob.PDRange(static_p1_source=" ")


def test_t03e_closed_lower_bound_round_trip():
    lower_w = 2e-4
    axis = ob.PowerDomain((ob.PowerInterval(lower_w, 4e-4),))
    p = Synthetic(ob.PDRange(level1=axis, static_p1_w=1e-3))
    (w,) = synthetic_search(p).intervals
    assert w.lower_closed and w.lower_reasons == {"calibration"}
    one = ob.receiver_point_dbm(w.lower_dbm, ER, p, RX, expected=connection())
    assert one.point is not None and one.boundary_reasons == w.lower_reasons
    for pair in (ob.nrz_levels_from_p1_er(lower_w, ER), one.point.case.levels):
        diag = ob.static_p1_diagnostics(
            pair, p, expected=connection(), frequency_hz=50e9
        )
        assert diag.p1_w == pair.p1_w
        assert diag.static_p1_margin_db == pytest.approx(6.98970004336, abs=1e-10)


@pytest.mark.parametrize("edge_w", [1e-3, 1e-24])
@pytest.mark.parametrize("lower", [True, False])
def test_t03e_roundoff_applies_only_outside_closed_edges(edge_w, lower):
    def data(closed):
        interval = (
            ob.PowerInterval(lower_w=edge_w, lower_closed=closed)
            if lower
            else ob.PowerInterval(upper_w=edge_w, upper_closed=closed)
        )
        return ob.PDRange(level1=ob.PowerDomain((interval,)))

    inside = nextafter(edge_w, inf if lower else 0)
    outside = nextafter(edge_w, 0 if lower else inf)
    direction = -1 if lower else 1
    for power in (edge_w, outside, edge_w * (1 + direction * 5e-13)):
        assert ob.StaticP1Diagnostics(data(True), power).p1_w == power
        with pytest.raises(ValueError, match="outside.*level1"):
            ob.StaticP1Diagnostics(data(False), power)
    assert ob.StaticP1Diagnostics(data(False), inside).p1_w == inside
    for offset in (2e-12, 1e-3):
        with pytest.raises(ValueError, match="outside.*level1"):
            ob.StaticP1Diagnostics(data(True), edge_w * (1 + direction * offset))


@pytest.mark.parametrize("gap_w", [0, 1e-16, 1e-4])
def test_t03e_roundoff_does_not_fill_an_internal_gap(gap_w):
    left = 1e-3
    right = left + gap_w
    closed = gap_w > 0
    axis = ob.PowerDomain(
        (
            ob.PowerInterval(upper_w=left, upper_closed=closed),
            ob.PowerInterval(lower_w=right, lower_closed=closed),
        )
    )
    data = ob.PDRange(level1=axis)
    for power in (nextafter(left, 0), nextafter(right, inf)):
        assert ob.StaticP1Diagnostics(data, power).p1_w == power
    with pytest.raises(ValueError, match="outside.*level1"):
        ob.StaticP1Diagnostics(data, (left + right) / 2)


@pytest.mark.parametrize("dormant_w", [None, 1e-6])
def test_t03c_linear_has_no_static_limit_or_margin(dormant_w):
    pd = ob.Photodiode(0.9, 1e-9, 80e9, saturation_power_w=dormant_w)
    case = ob.StaticPDProvider(pd, connection()).evaluate(levels(-8))
    assert case.static_p1_margin_db is None
    s = search(pd, limit_to_saturation=True)
    assert s.pd_range.static_p1_w is None
    assert s.pd_range.static_p1_status == "not_applicable"
    assert s.pd_range.static_p1_source == "linear"
    assert s.intervals == search(pd).intervals
    assert s.intervals[0].upper_reasons == {"search"}


def r07_search(table, lo=-11, hi=-9, **options):
    return ob.receiver_oma_intervals_dbm(
        TARGET,
        ER,
        table,
        RX,
        lo,
        hi,
        expected=replace(connection(), circuit_id="20fF"),
        **options,
    )


def test_t06a_rf_zero_preserves_dc_and_noise(r07_table):
    expected = replace(connection(), circuit_id="20fF")
    pair = levels(-10)
    case = r07_table.evaluate(pair, frequency_hz=50e9)
    assert case.response.response_a_per_w == 0j and case.response.signal_gain == 0
    assert case.response.dc_slope_a_per_w == 1
    assert case.delta_i_a == pytest.approx(pair.oma_w, rel=1e-12, abs=0)
    noise = ob.receiver_noise_budget(case, RX, expected=expected)
    assert noise == ob.receiver_noise_budget(
        r07_table.evaluate(pair), RX, expected=expected
    )
    assert noise.level1.total_rms_a > noise.level0.total_rms_a > 0
    with pytest.raises(ob.NRZDomainError, match="signal_gain=0") as issue:
        ob.evaluate_receiver(case, RX, expected=expected)
    assert issue.value.response is case.response
    with pytest.raises(ob.NRZDomainError, match="signal_gain=0"):
        ob.receiver_sweep_oma([-10], ER, r07_table, RX, expected=expected)


def test_t06a_zero_is_distinct_from_zero_slope_and_input_errors(r07_table):
    expected = replace(connection(), circuit_id="20fF")
    case = r07_table.evaluate(levels(-10), frequency_hz=50e9)
    flat = replace(case.response, dc_slope_a_per_w=0)
    with pytest.raises(ob.NRZDomainError, match="dc_slope"):
        ob.evaluate_receiver(replace(case, response=flat), RX, expected=expected)
    with pytest.raises(ValueError, match="frequency_hz") as issue:
        ob.evaluate_receiver(
            case, replace(RX, symbol_rate_baud=50e9), expected=expected
        )
    assert not isinstance(issue.value, ob.NRZDomainError)
    with pytest.raises(ValueError, match="finite"):
        replace(r07_table.samples[2], response_a_per_w=(complex(nan),))
    # Nonzero complex responses must not be clipped to a floor.
    weak = replace(case.response, response_a_per_w=1e-16j)
    result = ob.evaluate_receiver(replace(case, response=weak), RX, expected=expected)
    assert result.bandwidth_gain == 1e-16
    assert result.effective_delta_i_a == case.delta_i_a * 1e-16
    tiny = replace(case.response, response_a_per_w=5e-324j, dc_slope_a_per_w=10)
    with pytest.raises(ValueError, match="signal_gain") as underflow:
        ob.evaluate_receiver(replace(case, response=tiny), RX, expected=expected)
    assert not isinstance(underflow.value, ob.NRZDomainError)


@pytest.mark.parametrize("step", [0.25, 0.01])
def test_t08d_r07_windows_on_both_sides_of_rf_zero(r07_table, trials, step):
    s = r07_search(r07_table, max_step_db=step)
    assert s.status == "completed" and not s.failures and not s.unresolved_ranges
    assert trials.count(-10) == 1
    assert s.evaluations == len(trials) == len(set(trials)) <= s.max_evaluations
    a, b = s.intervals
    bounds(a, -11, -10.472663959)
    bounds(b, -9.552132749, -9)
    assert a.lower_reasons == b.upper_reasons == {"search"}
    assert a.upper_reasons == b.lower_reasons == {"ber"}
    assert all(w.lower_closed and w.upper_closed for w in (a, b))
    assert s.required_oma_dbm == -11 and not s.width_guaranteed
    (zero,) = s.excluded_ranges
    assert zero.lower_dbm == zero.upper_dbm == -10
    assert zero.lower_closed and zero.upper_closed
    assert zero.lower_reasons == zero.upper_reasons == {"nrz_limit"}
    rows = ob.receiver_sweep_oma(
        [x for x in trials if x != -10], ER, r07_table, RX, expected=s.expected
    )
    observed = {row.oma_dbm: row.result.ber for row in rows}
    assert observed[-11] == pytest.approx(7.34690e-37, rel=1e-6, abs=0)
    assert observed[-9] == pytest.approx(2.09307e-77, rel=1e-6, abs=0)
    assert s.best_ber == min(observed.values())
    for x, ber in observed.items():
        if x in (a.upper_dbm, b.lower_dbm):
            assert ber == pytest.approx(TARGET, rel=1e-6, abs=0)
        else:
            assert (ber <= TARGET) == any(contains(w, x) for w in (a, b))


def test_t09b_missing_rf_excludes_interpolation_span(r07_table, trials):
    rows = list(r07_table.samples)
    rows[2] = replace(rows[2], response_a_per_w=(None,))
    missing = replace(r07_table, samples=tuple(rows))
    with pytest.raises(ob.PDPointError, match="Missing RF"):
        missing.evaluate(levels(-10), frequency_hz=50e9)
    s = r07_search(missing, -12, -8)
    assert s.status == "completed" and not s.failures
    assert not any(-11 < x < -9 for x in trials)
    a, b = s.intervals
    assert a.upper_reasons == b.lower_reasons == {"calibration"}
    (gap,) = s.excluded_ranges
    bounds(gap, -11, -9)
    assert not gap.lower_closed and not gap.upper_closed


def test_t08d_interpolated_rf_zero_without_a_table_knot(r07_table):
    center = levels(-10).pavg_w
    table = replace(
        r07_table,
        samples=tuple(
            ob.TerminalSample(
                optical_power_w=w,
                total_current_a=w,
                dc_slope_a_per_w=1,
                response_a_per_w=(h,),
            )
            for w, h in (
                (0, 0.8j),
                (0.75 * center, 0.8j),
                (1.25 * center, -0.8j),
                (1e-3, -0.8j),
            )
        ),
    )
    assert table.response_a_per_w(center, 50e9) == 0j
    s = r07_search(table, -10.75, -9.25)
    assert s.status == "completed" and not s.knots_dbm
    (gap,) = s.excluded_ranges
    assert gap.lower_dbm == gap.upper_dbm == -10
    left, right = s.intervals
    assert left.upper_dbm < -10 < right.lower_dbm
    assert left.upper_reasons == right.lower_reasons == {"ber"}


def test_t09b_invalid_input_at_rf_zero_propagates(r07_table, monkeypatch):
    original = ob.MeasuredPDProvider.evaluate

    def invalid(self, pair, *, frequency_hz):
        if pair.pavg_w == levels(-10).pavg_w:
            raise ValueError("invalid test input")
        return original(self, pair, frequency_hz=frequency_hz)

    monkeypatch.setattr(ob.MeasuredPDProvider, "evaluate", invalid)
    with pytest.raises(ValueError, match="invalid test input"):
        r07_search(r07_table)


@pytest.mark.parametrize("error", [ob.TransportConvergenceError, ob.PDPointError])
def test_t09b_failure_next_to_zero_is_recorded_separately(
    r07_table, monkeypatch, error
):
    original = ob.MeasuredPDProvider.evaluate

    def fail(self, pair, *, frequency_hz):
        if pair.oma_w == levels(-9.75).oma_w:
            raise error("average", pair.pavg_w, "neighbour failure")
        return original(self, pair, frequency_hz=frequency_hz)

    monkeypatch.setattr(ob.MeasuredPDProvider, "evaluate", fail)
    s = r07_search(r07_table)
    assert s.status == "partial" and s.required_oma_dbm == -11
    (issue,) = s.failures
    assert issue.failed_oma_dbm == -9.75 and issue.stage == "average"
    assert issue.last_valid_dbm is None
    zero, *physical = s.excluded_ranges
    assert zero.lower_dbm == zero.upper_dbm == -10
    assert "nrz_limit" in zero.lower_reasons & zero.upper_reasons
    assert not any(contains(h, -10) for h in s.unresolved_ranges)
    if error is ob.PDPointError:
        (point,) = physical
        assert point.lower_reasons == point.upper_reasons == {"physical_limit"}
        assert point.lower_dbm == point.upper_dbm == -9.75
        assert not any(contains(h, -9.75) for h in s.unresolved_ranges)
    else:
        assert not physical and any(contains(h, -9.75) for h in s.unresolved_ranges)


def test_t09b_rf_zero_plateau_and_empty_domain(r07_table):
    rows = list(r07_table.samples)
    rows[3] = replace(rows[3], response_a_per_w=(0j,))
    plateau = replace(r07_table, samples=tuple(rows))
    s = r07_search(plateau, -12, -4)
    assert s.status == "completed" and not s.unresolved_ranges
    (gap,) = s.excluded_ranges
    bounds(gap, -10, -9)
    assert gap.lower_closed and gap.upper_closed
    assert gap.lower_reasons == gap.upper_reasons == {"nrz_limit"}
    left, right = s.intervals
    assert left.upper_dbm < gap.lower_dbm < gap.upper_dbm < right.lower_dbm
    empty = r07_search(plateau, -10, -9)
    assert empty.status == "no_domain" and not empty.intervals and not empty.failures
    assert empty.best_ber is empty.required_oma_dbm is None
    (gap,) = empty.excluded_ranges
    assert gap.lower_reasons == gap.upper_reasons == {"nrz_limit", "search"}


@pytest.mark.parametrize("first_side", [False, True])
def test_t09b_known_zero_is_not_unresolved_on_budget_exhaustion(
    r07_table, trials, first_side
):
    first = r07_search(r07_table, -11, -10)
    budget = first.evaluations if first_side else trials.index(-10) + 1
    trials.clear()
    s = r07_search(r07_table, max_evaluations=budget)
    assert s.status == "partial" and s.failures[0].stage == "budget"
    assert s.evaluations == budget == len(trials) and trials.count(-10) == 1
    (gap,) = s.excluded_ranges
    assert gap.lower_dbm == gap.upper_dbm == -10
    assert gap.lower_reasons == gap.upper_reasons == {"nrz_limit"}
    assert s.unresolved_ranges and not any(
        contains(h, -10) for h in s.unresolved_ranges
    )
    assert s.required_oma_dbm == (-11 if first_side else None)


@pytest.fixture
def r01_table(acquisition):
    return ob.MeasuredPDProvider(
        acquisition=acquisition,
        dc_kind="terminal_fixed_dark",
        rf_kind="loaded_absolute",
        frequencies_hz=(5e9,),
        samples=tuple(
            ob.TerminalSample(
                optical_power_w=p_mw * 1e-3,
                total_current_a=p_mw * 1e-3,  # 1 A/W, zero dark current
                dc_slope_a_per_w=1.0,
                response_a_per_w=(h,),
            )
            for p_mw, h in (
                (0, 0.25 + 0.01j),
                (0.50, 0.25 + 0.01j),
                (0.52, -0.75 + 0.01j),
                (1.00, -0.75 + 0.01j),
            )
        ),
    )


@pytest.mark.parametrize("options", [{}, {"max_step_db": 0.01}])
def test_t08a_r01_loaded_response_and_every_trial(r01_table, trials, options):
    expected = replace(connection(), circuit_id="20fF")
    rx = ob.Receiver(5e9, 10e-12, -150, symbol_rate_baud=10e9)
    s = ob.receiver_oma_intervals_dbm(
        TARGET, ER, r01_table, rx, -20, 0, expected=expected, **options
    )
    assert s.status == "completed" and not s.failures and not s.unresolved_ranges
    assert s.max_step_db == options.get("max_step_db", 0.25) and not s.width_guaranteed
    assert s.max_evaluations == 10_000
    assert len(set(trials)) == len(trials) == s.evaluations <= s.max_evaluations
    rows = ob.receiver_sweep_oma(trials, ER, r01_table, rx, expected=expected)
    observed = {row.oma_dbm: row.result.ber for row in rows}
    assert s.best_ber == min(observed.values())
    for x, b in observed.items():
        if any(w.lower_dbm < x < w.upper_dbm for w in s.intervals):
            assert b <= TARGET
        if b <= TARGET:
            assert any(contains(w, x) for w in s.intervals)

    x = -2.186289974
    (dip,) = ob.receiver_sweep_oma([x], ER, r01_table, rx, expected=expected)
    assert dip.case.levels.pavg_w == pytest.approx(0.505e-3, rel=1e-9)
    assert dip.result.bandwidth_gain == pytest.approx(0.01)
    assert dip.result.ber == pytest.approx(0.029314416, rel=1e-7)
    assert not any(contains(w, x) for w in s.intervals)
    a, b = s.intervals
    assert s.required_oma_dbm == a.lower_dbm
    for w in (a, b):
        assert w.lower_closed and w.upper_closed and w.lower_reasons == {"ber"}
    assert a.upper_reasons == {"ber"} and b.upper_reasons == {"calibration"}
    edges = (a.lower_dbm, a.upper_dbm, b.lower_dbm, b.upper_dbm)
    assert edges == pytest.approx(
        (-13.742998, -2.192588, -2.180008, -1.256276), rel=0, abs=1e-6
    )
    for edge in edges[:3]:
        assert observed[edge] == pytest.approx(TARGET, rel=1e-6, abs=0)
    assert observed[edges[-1]] <= TARGET


@pytest.mark.parametrize("high", [False, True])
@pytest.mark.parametrize("stage", ["budget", "level1"])
def test_t09a_r01_failure_during_ber_crossing(
    r01_table, trials, high, stage, monkeypatch
):
    expected = replace(connection(), circuit_id="20fF")
    rx = ob.Receiver(5e9, 10e-12, -150, symbol_rate_baud=10e9)

    def run(**options):
        return ob.receiver_oma_intervals_dbm(
            TARGET, ER, r01_table, rx, -20, 0, expected=expected, **options
        )

    a, b = run().intervals
    # Interrupt a root evaluation, independent of the optimizer's trial count.
    edge = b.lower_dbm if high else a.lower_dbm
    budget = trials.index(edge)
    trials.clear()
    if stage == "budget":
        s = run(max_evaluations=budget)
        assert s.evaluations == budget
    else:
        original = ob.MeasuredPDProvider.evaluate

        def fail(self, pair, *, frequency_hz):
            if pair.oma_w == ob.dbm_to_watt(edge):
                raise ob.TransportConvergenceError("level1", pair.p1_w, "test failure")
            return original(self, pair, frequency_hz=frequency_hz)

        with monkeypatch.context() as patch:
            patch.setattr(ob.MeasuredPDProvider, "evaluate", fail)
            s = run()
        assert "test failure" in s.failures[0].detail
    assert s.status == "partial" and len(set(trials)) == len(trials) == s.evaluations
    assert s.failures[0].stage == stage and s.failures[0].failed_oma_dbm == edge
    assert any(contains(h, edge) for h in s.unresolved_ranges)
    if high:
        assert s.required_oma_dbm == a.lower_dbm
    else:
        assert s.required_oma_dbm is s.infimum_oma_dbm is None
    rows = ob.receiver_sweep_oma(
        [x for x in trials if x != edge], ER, r01_table, rx, expected=expected
    )
    assert s.best_ber == min(row.result.ber for row in rows)
    for row in rows:
        inside = any(contains(w, row.oma_dbm) for w in s.intervals)
        unknown = any(contains(h, row.oma_dbm) for h in s.unresolved_ranges)
        assert not (inside and unknown)
        if inside:
            assert row.result.ber <= TARGET * (1 + 1e-6)
        if row.result.ber <= TARGET:
            assert inside or unknown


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


def _log_ber(result):
    """Independent two-tail comparison from decision currents and RMS noise [A]."""
    noise = result.noise_budget
    z0 = (result.threshold_a - result.mu0_a) / noise.level0.total_rms_a
    z1 = (result.mu1_a - result.threshold_a) / noise.level1.total_rms_a
    return logaddexp(log_ndtr(-z0), log_ndtr(-z1)) - log(2)


def test_t07b_underflow_can_hide_a_ber_above_target():
    provider = ob.StaticPDProvider(ob.Photodiode(0.9, 1e-9, 80e9), connection())

    def forward(x):
        case = provider.evaluate(levels(x), frequency_hz=50e9)
        return ob.evaluate_receiver(case, RX, expected=connection())

    left, right = forward(-4.4), forward(-4)
    # Some erfc implementations retain subnormal probabilities longer.
    assert left.ber_underflow == (left.ber == 0)
    assert right.ber == 0 and right.ber_underflow
    log_target = -312 * log(10)
    assert _log_ber(left) == pytest.approx(log(2.629217) - 311 * log(10), abs=1e-6)
    assert _log_ber(left) > log_target > _log_ber(right)
    root = brentq(lambda x: _log_ber(forward(x)) - log_target, -4.4, -4)
    assert root == pytest.approx(-4.381668644, abs=1e-9)


def test_t07b_two_tail_accuracy_at_inverse_floor():
    # Equal tails at the floor, then one dominant tail with the other
    # crossing into underflow. Currents are in A with unit RMS noise.
    floor = 1e-290
    z = -ndtri_exp(log(floor))
    dominant = -ndtri_exp(log(2 * floor))
    for z0, z1 in ((z, z), (dominant, 37.7), (40, dominant)):
        ber = ob.ber_for_threshold(-z0, z1, 1.0, 1.0, 0.0)
        reference = exp(logaddexp(log_ndtr(-z0), log_ndtr(-z1)) - log(2))
        assert ber > 0 and ber == pytest.approx(reference, rel=1e-12, abs=0)


@pytest.mark.parametrize("target", [1e-312, nextafter(1e-290, 0)])
def test_t09d_reject_unsupported_target_before_oma_trials(target, trials, monkeypatch):
    def unexpected_range(*args, **kwargs):
        pytest.fail("The target must be checked before requesting the PD range.")

    monkeypatch.setattr(ob.StaticPDProvider, "range_for_er", unexpected_range)
    pd = ob.Photodiode(0.9, 1e-9, 80e9)
    with pytest.raises(ValueError, match="target_ber.*1e-290"):
        search(pd, target=target, oma_dbm_min=-4.4, oma_dbm_max=-4)
    assert trials == []


@pytest.mark.parametrize("target", [1e-312, nextafter(1e-290, 0)])
@pytest.mark.parametrize("inverse", [ob.oma_intervals_dbm, ob.required_oma_dbm])
def test_t09d_legacy_rejects_before_forward_evaluation(target, inverse, monkeypatch):
    def unexpected_trial(*args, **kwargs):
        pytest.fail("An unsupported BER target must not trigger an OMA trial.")

    monkeypatch.setattr("oma_ber.sweep.calculate_ber_from_oma", unexpected_trial)
    pd = ob.Photodiode(0.9, 1e-9, 80e9)
    with pytest.raises(ValueError, match="target_ber.*1e-290"):
        inverse(target, ER, pd, RX, -4.4, -4)


@pytest.mark.parametrize("target", [1e-290, nextafter(1e-290, inf), 1e-12])
def test_t09d_supported_root_with_underflow_farther_inside(target):
    pd = ob.Photodiode(0.9, 1e-9, 80e9)
    provider = ob.StaticPDProvider(pd, connection())
    s = search(pd, target=target, oma_dbm_min=-15, oma_dbm_max=-4)
    assert s.status == "completed" and not s.failures and not s.unresolved_ranges
    assert s.best_ber == 0
    (w,) = s.intervals
    assert w.lower_closed and w.lower_reasons == {"ber"}
    assert w.upper_dbm == -4 and w.upper_reasons == {"search"}
    assert s.required_oma_dbm == w.lower_dbm
    (legacy,) = ob.oma_intervals_dbm(target, ER, pd, RX, -15, -4)
    assert legacy.lower_source == "ber" and legacy.upper_dbm == -4
    assert legacy.lower_dbm == ob.required_oma_dbm(target, ER, pd, RX, -15, -4)
    root = -13.606088573 if target == 1e-12 else -4.670457101
    for x in (w.lower_dbm, legacy.lower_dbm):
        assert x == pytest.approx(root, abs=1e-6)
        case = provider.evaluate(levels(x), frequency_hz=50e9)
        result = ob.evaluate_receiver(case, RX, expected=connection())
        assert result.ber == pytest.approx(target, rel=1e-6, abs=0)
        assert _log_ber(result) == pytest.approx(log(target), abs=1e-6)


def test_t09d_normal_target_in_the_same_deep_tail():
    pd = ob.Photodiode(0.9, 1e-9, 80e9)
    result = search(pd, target=1e-12, oma_dbm_min=-4.4, oma_dbm_max=-4)
    assert result.status == "completed" and not result.failures
    (w,) = result.intervals
    bounds(w, -4.4, -4)
    assert w.lower_reasons == w.upper_reasons == {"search"}
    assert result.required_oma_dbm == -4.4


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


@pytest.mark.parametrize("offset_db", [5e-13, 1e-10])
def test_t08f_rating_near_ber_keeps_legacy_priority(monkeypatch, offset_db):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    example = import_module("examples.10_plot_pd_bandwidth")
    rx = replace(example.RX, symbol_rate_baud=100e9)
    (base,) = ob.oma_intervals_dbm(TARGET, ER, example.PD, rx)
    cap = base.upper_dbm + offset_db
    pd = replace(example.PD, max_level1_power_w=levels(cap).p1_w)
    (old,) = ob.oma_intervals_dbm(TARGET, ER, pd, rx)
    assert old.upper_source == "ber"
    assert old.upper_dbm == pytest.approx(base.upper_dbm, abs=1e-14)
    (w,) = search(pd, rx).intervals
    assert w.upper_dbm == pytest.approx(old.upper_dbm, abs=1e-14)
    assert w.upper_reasons == (
        {"ber", "level1_rating"} if offset_db == 5e-13 else {"ber"}
    )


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


def test_t09b_open_ends_at_rf_nulls_discovered_during_ber_search(monkeypatch, trials):
    # Expose an off-grid zero during BER refinement. The original grid
    # has positive gain, and the synthetic BER passes on both sides.
    def curve(x):
        return TARGET * (0.5 + (x + 10.125) ** 2 / 4)

    synthetic_ber(monkeypatch, curve)
    p = Synthetic(gain=lambda x: 0.0 if abs(x + 10.125) < 0.01 else 0.8)
    s = synthetic_search(p, -11, -9)
    assert s.status == "completed" and not s.failures
    left, right = s.intervals
    (null,) = s.excluded_ranges
    bounds(null, -10.135, -10.115)
    assert left.upper_dbm == null.lower_dbm and right.lower_dbm == null.upper_dbm
    assert not left.upper_closed and not right.lower_closed
    assert left.upper_reasons == right.lower_reasons == {"nrz_limit"}
    assert null.lower_closed and null.upper_closed
    assert s.evaluations == len(set(trials)) == len(p.trials)
    for x, actual in zip(trials, p.trials, strict=True):
        assert contains(null, x) == (p.gain(actual) == 0)
        assert any(contains(w, x) for w in s.intervals) == (p.gain(actual) > 0)


def test_t09a_off_grid_feasible_island_and_best_ber(monkeypatch, trials):
    # Gain has a maximum below unity, so it does not supply a contact knot.
    def curve(x):
        return TARGET * (2 - 1.5 * exp(-(((x - 0.375) / 0.01) ** 2)))

    synthetic_ber(monkeypatch, curve)
    p = Synthetic(gain=lambda x: 0.9 - (x - 0.375) ** 2)
    s = synthetic_search(p, 0, 1)
    assert s.status == "completed" and not s.knots_dbm
    assert s.best_ber == min(map(curve, p.trials)) < TARGET
    (w,) = s.intervals
    assert w.lower_dbm < 0.375 < w.upper_dbm
    for x, power_dbm in zip(trials, p.trials, strict=True):
        if curve(power_dbm) <= TARGET:
            assert contains(w, x)
        if w.lower_dbm < x < w.upper_dbm:
            assert curve(power_dbm) <= TARGET * (1 + 1e-12)


def test_t09a_best_ber_excludes_compressed_trials(monkeypatch):
    def curve(x):
        return TARGET * (0.5 + (x - 0.5) ** 2)

    synthetic_ber(monkeypatch, curve)
    p = Synthetic(compression=lambda x: 1.0625 - (x - 0.5) ** 2)
    s = synthetic_search(p, 0, 1, max_modulation_compression_db=1)
    assert s.status == "completed"
    left, right = s.intervals
    bounds(left, 0, 0.25)
    bounds(right, 0.75, 1)
    assert min(map(curve, p.trials)) < s.best_ber
    assert s.best_ber == pytest.approx(curve(0.25), rel=1e-12, abs=0)


def test_t09a_budget_at_second_root_in_one_segment(monkeypatch, trials):
    synthetic_ber(monkeypatch, lambda x: TARGET * (0.91 + (x - 0.5) ** 2))
    (w,) = synthetic_search(Synthetic(), 0, 1).intervals
    bounds(w, 0.2, 0.8)
    budget = trials.index(w.upper_dbm)
    trials.clear()
    s = synthetic_search(Synthetic(), 0, 1, max_evaluations=budget)
    assert s.status == "partial" and s.failures[0].stage == "budget"
    assert s.required_oma_dbm == w.lower_dbm
    (known,) = s.intervals
    (hole,) = s.unresolved_ranges
    assert known.upper_reasons == {"unresolved"}
    assert known.upper_dbm <= hole.lower_dbm < w.upper_dbm
    assert contains(hole, s.failures[0].failed_oma_dbm)


@pytest.mark.parametrize("excess", [0, 1e-13, 1e-7])
@pytest.mark.parametrize("shared", [False, True])
def test_t08a_interior_ber_peak_at_grid_or_shared_knot(
    monkeypatch, trials, excess, shared
):
    knots = (levels(-8).pavg_w,) if shared else ()
    data = ob.PDRange(average=ob.PowerDomain(knots_w=knots))
    synthetic_ber(monkeypatch, lambda x: TARGET * (1 + excess - abs(x + 8) / 20))
    s = synthetic_search(Synthetic(data))
    knot = s.knots_dbm[0] if shared else -8
    assert s.status == "completed" and trials.count(knot) == 1
    if excess:
        left, right = s.intervals
        assert left.upper_dbm < -8 < right.lower_dbm
        assert left.upper_reasons == right.lower_reasons == {"ber"}
    else:
        (w,) = s.intervals
        bounds(w, -16, -2)


def test_t09a_new_evidence_during_recrossing(monkeypatch, trials):
    # Each extra trial is inside its bracket. Neither is the returned root.
    # The second bump is sampled only while repairing the first one.
    def curve(x):
        bumps = sum(exp(-(((x - c) / 0.002) ** 2)) for c in (0.28, 0.31))
        return TARGET * (0.55 + x + 0.4 * bumps)

    original = oma_solver.brentq

    def probe(f, left, right, **kwargs):
        if left < 0.31 < 0.4 < right:
            f(0.31)
            f(0.4)
        elif left < 0.28 < right <= 0.31:
            f(0.28)
        return original(f, left, right, **kwargs)

    monkeypatch.setattr(oma_solver, "brentq", probe)
    synthetic_ber(monkeypatch, curve)
    s = synthetic_search(Synthetic(), 0, 1)
    assert trials.index(0.31) < trials.index(0.28)
    assert s.status == "completed" and len(s.intervals) == 3
    assert s.required_oma_dbm == 0
    for x in trials:
        if curve(x) > TARGET * (1 + 1e-12):
            assert not any(contains(w, x) for w in s.intervals)
        if curve(x) < TARGET * (1 - 1e-12):
            assert any(contains(w, x) for w in s.intervals)

    budget = trials.index(s.intervals[-1].lower_dbm)
    trials.clear()
    limited = synthetic_search(Synthetic(), 0, 1, max_evaluations=budget)
    assert limited.status == "partial" and limited.failures[0].stage == "budget"
    assert limited.required_oma_dbm == 0
    for x in trials:
        inside = any(contains(w, x) for w in limited.intervals)
        if curve(x) > TARGET * (1 + 1e-12):
            assert not inside
        if curve(x) < TARGET * (1 - 1e-12):
            assert inside or any(contains(h, x) for h in limited.unresolved_ranges)


@pytest.mark.parametrize("limit", ["nrz_limit", "swing_compression"])
def test_t09a_ber_crossing_reveals_earlier_constraint(monkeypatch, trials, limit):
    # The BER root is the first probe of the narrow constraint violation.
    def bump(x):
        return exp(-(((x - 0.375) / 0.01) ** 2))

    synthetic_ber(monkeypatch, lambda x: TARGET * (1.375 - x))
    if limit == "nrz_limit":
        p = Synthetic(gain=lambda x: 0.999 + 0.002 * bump(x))
        s = synthetic_search(p, 0, 1)
    else:
        p = Synthetic(compression=lambda x: 2 * bump(x))
        s = synthetic_search(p, 0, 1, max_modulation_compression_db=1)
    assert any(bump(x) > 0.99 for x in trials)
    assert s.status == "completed" and not s.failures
    (w,) = s.intervals
    bounds(w, 0.383325546, 1)
    assert w.lower_reasons == {limit}
    (gap,) = s.excluded_ranges
    bounds(gap, 0.366674454, w.lower_dbm)
    assert not gap.lower_closed and not gap.upper_closed
    assert len(set(trials)) == s.evaluations == len(p.trials)
    for x in trials:
        if bump(x) > 0.5 + 1e-12:
            assert contains(gap, x) and not contains(w, x)
        if x > 0.375 and bump(x) < 0.5 - 1e-12:
            assert contains(w, x)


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
