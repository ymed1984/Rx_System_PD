"""T10. Independent linear source and voltage-dependent junction dark current."""

from dataclasses import replace

import pytest

import oma_ber as ob

R0 = 0.9
D0 = 1e-6


def table(acquisition, rd, gd):
    c = replace(
        acquisition.connection,
        dc_path_resistance_ohm=rd,
        series_resistance_ohm=0 if rd == 0 else 10,
    )
    v = (0.0, 0.5, 1.0, 2.0)
    return ob.DarkIVTable(
        acquisition=replace(acquisition, connection=c),
        voltage_plane="junction",
        current_sign="reverse_positive",
        voltages_v=v,
        currents_a=tuple(D0 + gd * x for x in v),
    )


@pytest.mark.parametrize("rd,gd", [(60, 1e-3), (60, 0), (0, 1e-3), (10, 1e-3)])
def test_t10_charge_voltage_common_offset_and_derivative(acquisition, rd, gd):
    iv = table(acquisition, rd, gd)
    c = iv.acquisition.connection
    levels = ob.nrz_levels_from_oma_er(1e-3, 6)

    def solve(p):
        return iv.solve_linear_dc(p, R0)

    dark = solve(0)
    assert dark.dark_subtracted_current_a == 0
    # Independent terminal dark I-V already includes the supply drop.
    terminal = replace(
        iv,
        voltage_plane="terminal",
        current_sign="reverse_negative",
        currents_a=tuple(-(D0 + gd * v) / (1 + rd * gd) for v in iv.voltages_v),
    )
    assert terminal.current_a(
        c.bias_v, voltage_plane="terminal", temperature_k=300
    ) == pytest.approx(dark.total_current_a, rel=1e-13)
    with pytest.raises(ValueError, match="already includes"):
        terminal.solve_linear_dc(levels.p1_w, R0)
    low, high = solve(levels.p0_w), solve(levels.p1_w)
    for p, sol in [(levels.p0_w, low), (levels.p1_w, high)]:
        expected = (R0 * p + D0 + gd * c.bias_v) / (1 + rd * gd)
        assert sol.total_current_a == pytest.approx(expected, rel=1e-13)
        assert sol.junction_bias_v + rd * sol.total_current_a == pytest.approx(c.bias_v)
        assert sol.photocurrent_a == R0 * p
        assert sol.dark_current_a == pytest.approx(D0 + gd * sol.junction_bias_v)
        assert sol.dark_subtracted_current_a == pytest.approx(
            expected - dark.total_current_a
        )
        # Steady source charge in one 10 ps symbol equals collected charge.
        period_s = 1e-11
        assert (R0 * p + D0 + gd * sol.junction_bias_v) * period_s == pytest.approx(
            sol.total_current_a * period_s, rel=1e-13, abs=0
        )
        step = 1e-8
        finite_diff = (
            solve(p + step).total_current_a - solve(p - step).total_current_a
        ) / (2 * step)
        assert sol.dc_slope_a_per_w == pytest.approx(R0 / (1 + rd * gd), rel=1e-13)
        assert sol.dc_slope_a_per_w == pytest.approx(finite_diff, rel=1e-9)
        rf = c.load_ohm + c.series_resistance_ohm
        assert sol.rf_zero_hz_a_per_w == pytest.approx(R0 / (1 + rf * gd))
        if rd == rf or gd == 0:
            assert sol.rf_zero_hz_a_per_w == sol.dc_slope_a_per_w
        else:
            assert sol.rf_zero_hz_a_per_w != sol.dc_slope_a_per_w
    swing = R0 * levels.oma_w / (1 + rd * gd)
    assert high.total_current_a - low.total_current_a == pytest.approx(swing)
    assert (
        high.dark_subtracted_current_a - low.dark_subtracted_current_a
        == pytest.approx(swing)
    )
    if rd and gd:
        assert high.dark_current_a < low.dark_current_a
        assert high.photocurrent_a - low.photocurrent_a > swing


def test_t10_no_solution_extrapolation_or_mixed_planes(acquisition):
    iv = table(acquisition, 60, 1e-3)
    for p in (0.03, 1.5 / 60 / R0):
        with pytest.raises(ValueError, match="reverse bias"):
            iv.solve_linear_dc(p, R0)
    with pytest.raises(ValueError, match="range"):
        replace(
            iv, voltages_v=iv.voltages_v[:-1], currents_a=iv.currents_a[:-1]
        ).solve_linear_dc(0, R0)
    for bias, plane, temp in [
        (2.01, "junction", 300),
        (1, "terminal", 300),
        (1, "junction", 310),
    ]:
        with pytest.raises(ValueError):
            iv.current_a(bias, voltage_plane=plane, temperature_k=temp)
    with pytest.raises(ValueError, match="nondecreasing"):
        replace(iv, currents_a=iv.currents_a[::-1]).solve_linear_dc(0, R0)
    for bad in (
        dict(voltages_v=(0, 1, 1, 2)),
        dict(currents_a=(0, 1)),
        dict(voltage_plane="unknown"),
        dict(current_sign="unknown"),
        dict(current_sign="reverse_negative"),
        dict(currents_a=(0, 1, None, 2)),
        dict(acquisition=replace(acquisition, role="validation")),
    ):
        with pytest.raises(ValueError):
            replace(iv, **bad)


def test_t10_weak_photo_and_limit_near_zero_bias(acquisition):
    iv = table(acquisition, 60, 1e-3)
    weak = iv.solve_linear_dc(1e-25, R0)
    assert weak.dark_subtracted_current_a == pytest.approx(
        1e-25 * R0 / 1.06, rel=1e-13, abs=0
    )
    limit = (1.5 / 60 - D0) / R0
    last = iv.solve_linear_dc(limit * (1 - 1e-9), R0)
    assert 0 < last.junction_bias_v < 2e-9
    with pytest.raises(ValueError, match="reverse bias"):
        iv.solve_linear_dc(limit, R0)
