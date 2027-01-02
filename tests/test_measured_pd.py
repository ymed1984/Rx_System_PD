"""F terminal table integration, T03/T06/T08/T09/T11, synthetic devices only."""

from dataclasses import replace
from importlib import import_module
from pathlib import Path

import pytest

import oma_ber as ob


@pytest.fixture
def demo(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    return import_module("examples.19_measured_pd")


@pytest.mark.parametrize("swap", ["spectra", "powers", "roles"])
def test_t01a_tiny_er_requires_correct_psd_endpoints(demo, swap):
    table = demo.terminal_table("A", demo.devices()["A"])
    levels = ob.nrz_levels_from_average_er(0.5e-3, 1e-12)
    case = table.evaluate(levels, frequency_hz=50e9)
    pair = demo.synthetic_psd(case)
    assert levels.oma_w == pytest.approx(1.1512925465e-16, rel=1e-9, abs=0)
    assert levels.p1_w - levels.p0_w < 1e-12 * levels.p0_w
    budget = ob.receiver_noise_budget(
        case, demo.RX, expected=demo.EXPECTED, measured_psd=pair
    )
    assert budget.level0.photo_shot_rms_a is None
    a, b = pair.level0, pair.level1
    low, high = b, a
    if swap == "powers":
        low, high = (
            replace(a, optical_power_w=b.optical_power_w),
            replace(b, optical_power_w=a.optical_power_w),
        )
    elif swap == "roles":
        low, high = replace(a, level="P1"), replace(b, level="P0")
    with pytest.raises(ValueError, match="level|optical_power"):
        wrong = ob.MeasuredPSD(level0=low, level1=high)
        ob.receiver_noise_budget(
            case, demo.RX, expected=demo.EXPECTED, measured_psd=wrong
        )


def test_t05a_rin_psd_cannot_mask_changed_source(demo):
    table = demo.terminal_table("A", demo.devices()["A"])
    light = ob.OpticalInput(
        source_plane="pd",
        purpose="R06",
        oma_w=ob.dbm_to_watt(-13.6),
        er_db=6,
        source_id="laser-A",
        source_revision="bias-v1",
    )
    case = table.evaluate(light, frequency_hz=50e9)
    white = ob.evaluate_receiver(case, demo.RX, expected=demo.EXPECTED)
    shots = demo.synthetic_psd(case)

    measured = demo.synthetic_psd(case, include_rin=True)

    def evaluate(rx, spectra):
        return ob.evaluate_receiver(
            case, rx, expected=demo.EXPECTED, measured_psd=spectra
        )

    original = evaluate(demo.RX, measured)
    assert original.noise_budget.level0.rin_rms_a is None
    assert original.ber == pytest.approx(7.409302e-13, rel=1e-7, abs=0)
    assert original.ber == pytest.approx(white.ber, rel=1e-12, abs=0)
    changed = replace(demo.RX, rin_db_per_hz=-130.0)
    assert evaluate(changed, None).ber == pytest.approx(5.204976e-7, rel=1e-7, abs=0)
    assert evaluate(changed, shots).ber == pytest.approx(
        evaluate(changed, None).ber, rel=1e-12, abs=0
    )
    with pytest.raises(ValueError, match="rin_db_per_hz"):
        evaluate(changed, measured)


@pytest.mark.parametrize(
    "name,rf_mw,sensitivity_dbm",
    [("A", 0.330084, -13.627556663), ("B", 0.262325, -13.621413868)],
)
def test_t11_held_out_powers_and_sensitivity(
    demo, acquisition, name, rf_mw, sensitivity_dbm
):
    pd = demo.devices()[name]
    reference = ob.TransportPDProvider(pd, acquisition.connection)
    table = demo.terminal_table(name, pd)
    assert table.acquisition.device_id == name
    # One DC observation per power for all four RF columns.
    assert len(table.samples) == 401
    assert table.frequencies_hz == (0, 25e9, 50e9, 80e9)
    assert demo.rf_1db_w(table) * 1e3 == pytest.approx(rf_mw, abs=0.5e-6)
    for row in table.samples[::20]:
        dc = table.evaluate_dc(row.optical_power_w)
        assert dc.total_current_a == row.total_current_a
        assert dc.differential_responsivity_a_per_w == row.dc_slope_a_per_w
        for f, h in zip(table.frequencies_hz, row.response_a_per_w, strict=True):
            assert table.response_a_per_w(row.optical_power_w, f) == h
    trial = ob.OpticalInput(
        source_plane="pd", purpose="validation", oma_w=ob.dbm_to_watt(-8), er_db=6
    )
    knots = {s.optical_power_w for s in table.samples}
    for w in (
        *((i + 0.5) * 2.5e-6 for i in range(400)),
        13.23e-6,
        132.125e-6,
        330.123e-6,
        915.963e-6,
        trial.levels.p0_w,
        trial.levels.pavg_w,
        trial.levels.p1_w,
    ):
        assert w not in knots
        dc, op = table.evaluate_dc(w), ob.operating_point(w, pd)
        assert dc.photocurrent_a == pytest.approx(op.photocurrent_a, rel=1e-10, abs=0)
        assert dc.differential_responsivity_a_per_w == pytest.approx(
            op.differential_responsivity_a_per_w, rel=2e-10
        )
        for f in table.frequencies_hz:
            assert table.response_a_per_w(w, f) == pytest.approx(
                ob.small_signal_response_a_per_w(f, op, pd), rel=5e-6
            )
    case = table.evaluate(trial, frequency_hz=50e9)
    assert case.acquisition == table.acquisition and case.optical_input == trial
    assert case.response.applied_poles == ("loaded_pd",)
    with pytest.raises(ValueError, match="loaded"):
        replace(case.response, bandwidth_3db_hz=80e9)
    expected = acquisition.connection
    direct = ob.evaluate_receiver(
        reference.evaluate(trial, frequency_hz=50e9), demo.RX, expected=expected
    )
    white = ob.evaluate_receiver(case, demo.RX, expected=expected)
    measured = ob.evaluate_receiver(
        case, demo.RX, expected=expected, measured_psd=demo.synthetic_psd(case)
    )
    assert measured.signal_method == "measured_complex"
    assert measured.q_rx == pytest.approx(direct.q_rx, rel=2e-7)
    assert measured.ber == pytest.approx(direct.ber, rel=7e-5, abs=0)
    assert measured.ber == pytest.approx(white.ber, rel=2e-12, abs=0)
    rows = ob.receiver_sweep_oma([-8, -9], 6, table, demo.RX, expected=expected)
    assert rows[0].result == white
    search = ob.receiver_oma_intervals_dbm(
        1e-12, 6, table, demo.RX, -14, -13, expected=expected
    )
    assert search.status == "completed" and not search.failures
    assert search.required_oma_dbm == pytest.approx(sensitivity_dbm, abs=5e-6)
    assert search.intervals[0].lower_reasons == {"ber"}


@pytest.fixture
def table(acquisition):
    # Linear terminal DC, a nonzero dark offset and independent loaded RF.
    return ob.MeasuredPDProvider(
        acquisition=acquisition,
        dc_kind="terminal_fixed_dark",
        rf_kind="loaded_absolute",
        frequencies_hz=(0, 50e9),
        samples=tuple(
            ob.TerminalSample(
                optical_power_w=p * 1e-4,
                total_current_a=1e-9 + p * 1e-4,
                dc_slope_a_per_w=1.0,
                response_a_per_w=(0.95 + 0j, 0.6 - 0.2j),
            )
            for p in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10)
        ),
        max_level1_power_w=0.9e-3,
        max_average_power_w=0.7e-3,
        static_p1_w=0.8e-3,
    )


def test_t03_t06_dark_at_zero_no_second_drop_and_no_second_pole(table):
    dark = table.evaluate_dc(0)
    assert dark.dark_current_a == 1e-9 and dark.photocurrent_a == 0
    levels = ob.nrz_levels_from_p0_p1(0.5e-3, 1e-3)
    dc = table.evaluate(levels)
    assert dc.response.method == "none" and dc.response.signal_gain == 1
    assert dc.level0.dark_current_a == dc.level1.dark_current_a == dark.dark_current_a
    assert dc.level1.total_current_a == 1e-3 + 1e-9
    assert dc.delta_i_a == pytest.approx(0.5e-3)
    assert dc.level1_rating_margin_db < 0 and dc.average_rating_margin_db < 0
    assert dc.static_p1_margin_db < 0
    assert table.evaluate(levels, frequency_hz=0).response.signal_gain == pytest.approx(
        0.95
    )
    case = table.evaluate(levels, frequency_hz=50e9)
    rx = ob.Receiver(50e9, 1e-11, symbol_rate_baud=100e9)
    assert ob.evaluate_receiver(
        case, rx, expected=table.connection
    ).effective_delta_i_a == pytest.approx(0.5e-3 * abs(0.6 - 0.2j))
    for change in (
        dict(load_ohm=75),
        dict(optical_plane="TX"),
        dict(electrical_plane="junction"),
        dict(temperature_k=301),
        dict(wavelength_m=1310e-9),
        dict(circuit_id="other"),
        dict(bias_v=1.8),
        dict(dc_path_resistance_ohm=60),
    ):
        with pytest.raises(ValueError, match=next(iter(change))):
            ob.evaluate_receiver(case, rx, expected=replace(table.connection, **change))
    with pytest.raises(ValueError, match="frequency"):
        table.evaluate(levels, frequency_hz=40e9)


def test_t08_t09_missing_dc_or_rf_never_bridged(table):
    rows = list(table.samples)
    rows[2] = replace(rows[2], gap_before=True)
    rows[5] = replace(rows[5], response_a_per_w=(0.95 + 0j, None))
    t = replace(table, samples=tuple(rows))
    limits = t.range_for_er(6, frequency_hz=50e9)
    assert limits.level0 == limits.level1
    assert len(limits.level0.intervals) == 2 and len(limits.average.intervals) == 3
    assert limits.max_level1_power_w == 0.9e-3 and limits.static_p1_w == 0.8e-3
    assert t.range_for_er(6, frequency_hz=0).average == limits.level0
    assert t.range_for_er(6).average == ob.PowerDomain()
    for power in (0.15e-3, 1.00001e-3):
        with pytest.raises(ob.PDPointError, match="calibration"):
            t.evaluate_dc(power)
    for power in (0.45e-3, 0.5e-3, 0.55e-3):
        with pytest.raises(ob.PDPointError, match="Missing RF"):
            t.response_a_per_w(power, 50e9)
    assert t.evaluate_dc(0.5e-3).photocurrent_a == pytest.approx(0.5e-3)
    # Only RF has a hole in this window. Check both ends and D's diagnostics.
    rf = replace(table, samples=table.samples[:5] + (rows[5],) + table.samples[6:])
    rx = ob.Receiver(50e9, 1e-11, symbol_rate_baud=100e9)
    result = ob.receiver_oma_intervals_dbm(
        1e-12, 6, rf, rx, -5, -1, expected=table.connection
    )
    assert result.status == "completed" and not result.unresolved_ranges
    # With the original 0.9 mW rating, P1 at the far edge (0.959 mW)
    # is already excluded. Raise only that rating to expose the second piece.
    assert len(result.intervals) == 1
    assert result.intervals[0].upper_reasons == {"calibration"}
    result = ob.receiver_oma_intervals_dbm(
        1e-12,
        6,
        replace(rf, max_level1_power_w=0.98e-3),
        rx,
        -5,
        -1,
        expected=table.connection,
    )
    assert result.status == "completed" and not result.unresolved_ranges
    left, right = result.intervals
    assert left.upper_reasons == right.lower_reasons == {"calibration"}
    assert left.upper_closed and right.lower_closed
    for end, p in ((left.upper_dbm, 0.4e-3), (right.lower_dbm, 0.6e-3)):
        assert ob.nrz_levels_from_oma_er(
            ob.dbm_to_watt(end), 6
        ).pavg_w == pytest.approx(p)
    assert right.upper_reasons == {"level1_rating"}


def test_t08g_closed_lower_edge_after_missing_dc(table):
    rows = list(table.samples)
    rows[9] = replace(rows[9], gap_before=True)
    t = replace(table, samples=tuple(rows), max_level1_power_w=None)
    rx = ob.Receiver(50e9, 1e-11, symbol_rate_baud=100e9)
    s = ob.receiver_oma_intervals_dbm(1e-12, 6, t, rx, -3, -1, expected=t.connection)
    assert s.status == "completed" and not s.failures
    _, right = s.intervals
    assert right.lower_closed and right.lower_reasons == {"calibration"}
    one = ob.receiver_point_dbm(right.lower_dbm, 6, t, rx, expected=t.connection)
    assert one.point is not None and one.boundary_reasons == right.lower_reasons
    case = one.point.case
    assert case.level1.total_current_a == rows[9].total_current_a
    diag = ob.static_p1_diagnostics(
        case.levels, t, expected=t.connection, frequency_hz=50e9
    )
    assert diag.p1_w == rows[9].optical_power_w
    assert diag.static_p1_margin_db == pytest.approx(-0.51152522447, abs=1e-10)


def test_t08g_closed_average_edge_before_missing_rf(table):
    rows = list(table.samples)
    rows[4] = replace(rows[4], response_a_per_w=(0.95 + 0j, None))
    t = replace(table, samples=tuple(rows))
    rx = ob.Receiver(50e9, 1e-11, symbol_rate_baud=100e9)
    s = ob.receiver_oma_intervals_dbm(1e-12, 6, t, rx, -6, -1, expected=t.connection)
    assert s.status == "completed" and not s.failures
    left, _ = s.intervals
    assert left.upper_closed and left.upper_reasons == {"calibration"}
    one = ob.receiver_point_dbm(left.upper_dbm, 6, t, rx, expected=t.connection)
    assert one.point is not None and one.boundary_reasons == left.upper_reasons
    case = one.point.case
    assert case.response.response_a_per_w == rows[3].response_a_per_w[1]
    diag = ob.static_p1_diagnostics(
        case.levels, t, expected=t.connection, frequency_hz=50e9
    )
    assert diag.p1_w == case.levels.p1_w
    assert diag.static_p1_margin_db == case.static_p1_margin_db
    with pytest.raises(ob.PDPointError, match="Missing RF"):
        t.response_a_per_w(rows[3].optical_power_w * (1 + 1e-13), 50e9)


@pytest.fixture
def adjacent_table(r07_table):
    # The gap is narrower than both the power and dBm comparison tolerances.
    last = r07_table.samples[-1]
    left = last.optical_power_w
    right = left * (1 + 1e-13)
    return replace(
        r07_table,
        samples=(
            *r07_table.samples,
            replace(
                last, optical_power_w=right, total_current_a=right, gap_before=True
            ),
            replace(last, optical_power_w=1.1e-3, total_current_a=1.1e-3),
        ),
    )


def test_t08g_adjacent_dc_pieces_keep_their_own_closed_edges(adjacent_table):
    t = adjacent_table
    left, right = (s.optical_power_w for s in t.samples[-3:-1])
    rx = ob.Receiver(50e9, 1e-11, -150, symbol_rate_baud=100e9)
    s = ob.receiver_oma_intervals_dbm(1e-12, 6, t, rx, -2, -1, expected=t.connection)
    assert s.status == "completed" and not s.unresolved_ranges
    a, b = s.intervals
    assert a.upper_closed and b.lower_closed and a.upper_dbm < b.lower_dbm
    assert a.upper_reasons == b.lower_reasons == {"calibration"}
    (gap,) = s.excluded_ranges
    assert not gap.lower_closed and not gap.upper_closed
    for x, power in ((a.upper_dbm, left), (b.lower_dbm, right)):
        one = ob.receiver_point_dbm(x, 6, t, rx, expected=t.connection)
        assert one.point is not None and one.boundary_reasons == {"calibration"}
        case = one.point.case
        assert case.level1.total_current_a == t.evaluate_dc(power).total_current_a
        diag = ob.static_p1_diagnostics(
            case.levels, t, expected=t.connection, frequency_hz=50e9
        )
        assert diag.pd_range == s.pd_range and diag.static_p1_margin_db is None
    middle = (a.upper_dbm + b.lower_dbm) / 2
    one = ob.receiver_point_dbm(middle, 6, t, rx, expected=t.connection)
    assert one.point is None and one.reasons == {"calibration"}


@pytest.mark.parametrize("cap_on_left", [True, False])
def test_t08g_static_limit_does_not_cross_a_gap(adjacent_table, cap_on_left):
    left, right = (s.optical_power_w for s in adjacent_table.samples[-3:-1])
    t = replace(adjacent_table, static_p1_w=left if cap_on_left else right)
    rx = ob.Receiver(50e9, 1e-11, symbol_rate_baud=100e9)
    opts = dict(expected=t.connection, limit_to_saturation=True)
    s = ob.receiver_oma_intervals_dbm(1e-12, 6, t, rx, -2, -1, **opts)
    assert s.status == "completed" and not s.failures
    assert len(s.intervals) == (1 if cap_on_left else 2)
    edge = s.intervals[0]
    expected = {"calibration", "static_p1"} if cap_on_left else {"calibration"}
    assert edge.upper_closed and edge.upper_reasons == expected
    assert (
        ob.receiver_point_dbm(edge.upper_dbm, 6, t, rx, **opts).boundary_reasons
        == expected
    )
    other_dbm = ob.watt_to_dbm(right / ob.nrz_levels_from_oma_er(1, 6).p1_w)
    other = ob.receiver_point_dbm(other_dbm, 6, t, rx, **opts)
    if cap_on_left:
        assert other.point is None and "static_p1" in other.reasons
    else:
        assert other.point is not None and other.boundary_reasons == {
            "calibration",
            "static_p1",
        }
        assert s.intervals[1].lower_dbm == s.intervals[1].upper_dbm == other_dbm


@pytest.mark.parametrize("gap_w", [1e-16, 1e-4])
def test_t03e_direct_power_in_missing_segment_is_not_a_sample(r07_table, gap_w):
    last = r07_table.samples[-1]
    end = last.optical_power_w + gap_w
    after = replace(last, optical_power_w=end, total_current_a=end, gap_before=True)
    t = replace(r07_table, samples=(*r07_table.samples, after))
    middle = last.optical_power_w + gap_w / 2
    with pytest.raises(ob.PDPointError, match="calibration"):
        t.evaluate_dc(middle)
    with pytest.raises(ob.PDPointError, match="Missing RF"):
        t.response_a_per_w(middle, 50e9)
    with pytest.raises(ValueError, match="outside.*level1"):
        ob.static_p1_diagnostics(
            ob.nrz_levels_from_p1_er(middle, 6), t, expected=t.connection
        )


def test_t11_no_implicit_normalization_extrapolation_or_validation_leak(table):
    s = table.samples
    for changes in (
        dict(dc_kind="junction"),
        dict(dc_kind="variable_dark"),
        dict(rf_kind="s21"),
        dict(rf_kind="normalized"),
        dict(rf_kind="none"),
        dict(frequencies_hz=(0, 50e9, 50e9)),
        dict(frequencies_hz=(0,)),
        dict(frequencies_hz=(-1, 50e9)),
        dict(samples=s[1:]),
        dict(samples=s[:2] + s[1:]),
        dict(samples=(s[0], replace(s[1], total_current_a=0))),
        dict(samples=(s[0], replace(s[1], total_current_a=0.16))),
        dict(samples=(s[0], replace(s[1], dc_slope_a_per_w=20))),
        dict(max_average_power_w=-1),
        dict(acquisition=replace(table.acquisition, role="validation")),
    ):
        with pytest.raises(ValueError):
            replace(table, **changes)
    for changes in (
        dict(response_a_per_w=(1.0,)),
        dict(response_a_per_w=(complex(0, float("nan")),)),
        dict(optical_power_w=-1),
        dict(total_current_a=-1),
        dict(dc_slope_a_per_w=-1),
    ):
        with pytest.raises(ValueError):
            replace(s[0], **changes)
    with pytest.raises(ValueError):
        table.range_for_er(4000)
    with pytest.raises(ValueError):
        replace(table.acquisition, source=" ")
    with pytest.raises(ValueError):
        replace(table.acquisition, role="unassigned")


def test_t11_weak_signal_and_tiny_swing_preserve_optical_input(table):
    assert table.evaluate_dc(1e-26).photocurrent_a == pytest.approx(
        1e-26, rel=1e-13, abs=0
    )
    for er in (1e-9, 1e-12, 1e-14):
        levels = ob.nrz_levels_from_average_er(0.5e-3, er)
        assert table.evaluate(levels).delta_i_a == pytest.approx(
            levels.oma_w, rel=1e-13, abs=0
        )


def test_t11_nonlinear_current_and_slope_share_the_same_cubic(table):
    def current(p):
        return p - 250 * p**2 + 1e5 * p**3

    def slope(p):
        return 1 - 500 * p + 3e5 * p**2

    nonlinear = replace(
        table,
        samples=tuple(
            replace(
                row,
                total_current_a=1e-9 + current(row.optical_power_w),
                dc_slope_a_per_w=slope(row.optical_power_w),
            )
            for row in table.samples
        ),
    )
    for p in (55e-6, 820e-6):
        actual = nonlinear.evaluate_dc(p)
        assert actual.photocurrent_a == pytest.approx(current(p), rel=1e-14, abs=0)
        assert actual.differential_responsivity_a_per_w == pytest.approx(
            slope(p), rel=1e-14
        )


@pytest.mark.parametrize("name", ["A", "B"])
def test_t05_t11_fixed_dark_shot_aggregate_includes_dark_only_once(demo, name):
    pd = demo.devices()[name]
    pd = replace(pd, conditions=replace(pd.conditions, dark_current_a=1e-6))
    table = demo.terminal_table(name, pd)
    trial = ob.nrz_levels_from_oma_er(ob.dbm_to_watt(-8), 6)
    case = table.evaluate(trial, frequency_hz=50e9)
    assert case.level0.dark_current_a == case.level1.dark_current_a == 1e-6
    white = ob.receiver_noise_budget(case, demo.RX, expected=demo.EXPECTED)
    measured = ob.receiver_noise_budget(
        case, demo.RX, expected=demo.EXPECTED, measured_psd=demo.synthetic_psd(case)
    )
    for ref, actual in (
        (white.level0, measured.level0),
        (white.level1, measured.level1),
    ):
        assert ref.dark_shot_rms_a > 0
        assert actual.dark_shot_rms_a is None and actual.photo_shot_rms_a is None
        assert actual.total_rms_a == pytest.approx(ref.total_rms_a, rel=1e-14, abs=0)
        with pytest.raises(ValueError, match="Duplicated"):
            replace(actual, photo_shot_rms_a=ref.photo_shot_rms_a)


def test_example_19(demo, capsys):
    assert capsys.readouterr().out == ""
    demo.main()
    text = capsys.readouterr().out
    assert "合成表のみ" in text and "測定精度は未評価" in text
    assert "0.330084 mW" in text and "0.262325 mW" in text
    assert text.count("表＋合成 PSD") == 2
    assert "端子総電流差 849.056604 µA" in text
    assert "RIN 込み PSD で BER 7.409302e-13" in text
    assert "ショット PSD と白色 RIN で BER 5.204976e-07" in text
