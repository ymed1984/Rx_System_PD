"""G, T11. Junction geometry identifiability and held-out synthetic data."""

from dataclasses import replace
from importlib import import_module
from math import sqrt
from pathlib import Path

import numpy as np
import pytest

import oma_ber as ob


@pytest.fixture
def demo(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    return import_module("examples.20_dark_current_physics")


@pytest.mark.parametrize("temp,scale", [(300, 1), (330, 1.8)])
def test_t11_independent_geometries_predict_unused_device_and_voltage(
    demo, temp, scale
):
    for voltage in (0.5, 2):
        fit = demo.fit(voltage, temp)
        assert fit.rank == 2 and fit.singular_values[1] > 0.18
        assert fit.weighted_rms < 1e-10
        assert fit.area_density_a_per_m2 == pytest.approx(
            scale * 1e5 * (1 + 2 * voltage), rel=1e-13
        )
        assert fit.perimeter_density_a_per_m == pytest.approx(
            scale * 0.5 * (1 + voltage), rel=1e-13
        )
        assert fit.fitted_currents_a == pytest.approx(
            [s.current_a for s in fit.samples], rel=1e-13, abs=0
        )
        assert all(
            s.geometry.device_id != "new" and s.junction_bias_v != 1.5
            for s in fit.samples
        )
    model = demo.branch("new", temp)
    point = model.evaluate(1.5, temperature_k=temp)
    assert point.model.geometry.device_id == "new"
    assert model.conductance_siemens == pytest.approx(14.8e-6 * scale, rel=1e-13, abs=0)
    assert point.area_current_a == pytest.approx(scale * 9.6e-6, rel=1e-13, abs=0)
    assert point.perimeter_current_a == pytest.approx(scale * 25e-6, rel=1e-13, abs=0)
    assert point.area_current_a + point.perimeter_current_a == pytest.approx(
        point.total_current_a
    )
    check = demo.sample(model.geometry, 1.5, temp, "validation")
    assert point.total_current_a == pytest.approx(check.current_a, rel=1e-13, abs=0)
    with pytest.raises(ValueError, match="calibration"):
        ob.fit_dark_geometry([check])


def test_t11_weighted_residuals_and_constraint(demo):
    rows = list(demo.fit(0.5, 300).samples)
    rows[1] = replace(rows[1], sigma_a=1e-6, current_a=rows[1].current_a + 2e-6)
    result = ob.fit_dark_geometry(rows)
    # Independent normal equations in µm², µm, µA.
    x = np.array(
        [(s.geometry.area_m2 * 1e12, s.geometry.perimeter_m * 1e6) for s in rows]
    )
    y = np.array([s.current_a * 1e6 for s in rows])
    weights = np.diag([(1e-6 * s.sigma_a**-1) ** 2 for s in rows])
    ja, jl = np.linalg.solve(x.T @ weights @ x, x.T @ weights @ y)
    assert result.area_density_a_per_m2 == pytest.approx(ja * 1e6)
    assert result.perimeter_density_a_per_m == pytest.approx(jl)
    rms = sqrt(
        sum(
            ((p - s.current_a) / s.sigma_a) ** 2
            for s, p in zip(rows, result.fitted_currents_a)
        )
        / len(rows)
    )
    assert result.weighted_rms == pytest.approx(rms)
    # A large residual is possible at full numerical rank. Never fit negative leakage.
    bad = [replace(s, current_a=1e-5) for s in rows]
    limited = ob.fit_dark_geometry(bad)
    assert limited.area_density_a_per_m2 == 0 and limited.weighted_rms > 1


def test_t11_proportional_geometries_expose_only_supported_totals(demo):
    low = demo.fit(0.5, 300, proportional=True)
    high = demo.fit(2, 300, proportional=True)
    for fit in (low, high):
        assert fit.rank == 1 and fit.singular_values[1] < 1e-14
        assert fit.area_density_a_per_m2 is fit.perimeter_density_a_per_m is None
        assert fit.weighted_rms < 1e-10
        assert fit.fitted_currents_a == pytest.approx(
            [s.current_a for s in fit.samples], rel=1e-13, abs=0
        )
    # Both alternative density pairs reproduce the same series at 0.5 V.
    for sample in low.samples:
        g = sample.geometry
        assert sample.current_a == pytest.approx(5e5 * g.area_m2 + 0.55 * g.perimeter_m)
    geometry = demo.geometry("larger", 40, 60)
    branch = ob.DarkCurrentModel.from_fits(low, high, geometry, source="proportional")
    p = branch.evaluate(1.5, temperature_k=300)
    assert p.total_current_a == pytest.approx(91e-6)
    assert p.area_current_a is p.perimeter_current_a is None
    with pytest.raises(ValueError, match="Unidentified"):
        low.predict_a(demo.geometry("other", 24, 20))
    with pytest.raises(ValueError, match="process_id"):
        low.predict_a(replace(geometry, process_id="other"))
    assert ob.fit_dark_geometry(low.samples[:1]).rank == 1
    assert ob.fit_dark_geometry(low.samples, rcond=1e-30).rank == 1


def test_t11_near_proportional_geometry_is_not_a_resolved_split(demo):
    rows = list(demo.fit(0.5, 300, proportional=True).samples)
    rows[0] = replace(
        rows[0], geometry=replace(rows[0].geometry, area_m2=8.000000001e-12)
    )
    fit = ob.fit_dark_geometry(rows)
    assert 0 < fit.singular_values[1] < fit.singular_values[0] * fit.rcond
    assert fit.rank == 1 and fit.area_density_a_per_m2 is None


def test_t11_separate_operating_conditions_and_censored_points(demo):
    row = demo.fit(0.5, 300).samples[0]
    for changes in (
        dict(temperature_k=320),
        dict(junction_bias_v=1),
        dict(geometry=replace(row.geometry, process_id="other")),
        dict(geometry=replace(row.geometry, area_m2=2e-12)),
        dict(floor_a=row.current_a),
        dict(floor_a=2 * row.current_a),
    ):
        with pytest.raises(ValueError):
            ob.fit_dark_geometry([row, replace(row, **changes)])
    for changes in (
        dict(current_a=-1e-10),
        dict(sigma_a=0),
        dict(floor_a=-1),
        dict(temperature_k=0),
        dict(junction_bias_v=float("nan")),
        dict(role="unknown"),
    ):
        with pytest.raises(ValueError):
            replace(row, **changes)
    for changes in (
        dict(area_m2=0),
        dict(perimeter_m=-1),
        dict(process_id=""),
        dict(device_id=None),
    ):
        with pytest.raises(ValueError):
            replace(row.geometry, **changes)
    for rcond in (0, 1, float("nan")):
        with pytest.raises(ValueError):
            ob.fit_dark_geometry([row], rcond=rcond)
    with pytest.raises(ValueError):
        ob.fit_dark_geometry([])
    with pytest.raises(ValueError, match="temperatures"):
        ob.DarkCurrentModel.from_fits(
            demo.fit(0.5, 300), demo.fit(2, 330), row.geometry, source="bad"
        )


def test_t11_branch_checks_and_no_extrapolation(demo):
    model = demo.branch("A", 300)
    for changes in (
        dict(voltages_v=(1, 1)),
        dict(voltages_v=(-1, 2)),
        dict(currents_a=(2e-6, 1e-6)),
        dict(currents_a=(0, float("inf"))),
        dict(currents_a=(1,)),
        dict(source=" "),
        dict(area_currents_a=(0, 1)),
        dict(temperature_k=-1),
        dict(device_id="B"),
    ):
        with pytest.raises(ValueError):
            replace(model, **changes)
    for v, t in ((0.499, 300), (2.001, 300), (1, 301)):
        with pytest.raises(ValueError):
            model.evaluate(v, temperature_k=t)
    for i, v in enumerate(model.voltages_v):
        assert (
            model.evaluate(v, temperature_k=300).total_current_a == model.currents_a[i]
        )


def test_example_20(demo, capsys):
    demo.main()
    output = capsys.readouterr().out
    assert "合成データのみ" in output and "寄与は分離不能" in output
    assert "34.600 µA" in output and "62.280 µA" in output
    assert "仮想 A" in output and "仮想 B" in output and output.count("必要 OMA") == 2


def test_t11_fixed_width_cannot_separate_an_extra_offset(demo):
    rows = [
        demo.sample(demo.geometry(str(n), 2 * n, 2 * (2 + n)), 1, 300, "calibration")
        for n in (4, 8, 12, 16)
    ]
    fit = ob.fit_dark_geometry(rows)
    assert fit.rank == 2
    # L = 2A/w + 2w. Three independent columns would be required.
    assert fit.rank_with_offset == 2
    assert demo.fit(1, 300).rank_with_offset == 3
    with pytest.raises(ValueError, match="device_id"):
        fit.predict_a(replace(rows[0].geometry, area_m2=1e-12))
