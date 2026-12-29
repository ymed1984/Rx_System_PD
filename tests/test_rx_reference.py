"""T00: public receiver results before the three-layer migration (plan §§9–10)."""

from dataclasses import replace
from importlib import import_module
from math import hypot, inf, nan
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

import oma_ber as ob
from oma_ber.noise import Q_E

ROOT = Path(__file__).resolve().parents[1]
ER_DB = 6.0
TARGET = 1e-12
PD_11 = ob.Photodiode(
    responsivity_a_per_w=0.9,
    dark_current_a=1e-9,
    bandwidth_3db_hz=80e9,
    saturation_model="static_1db",
    saturation_power_w=1e-3,
)
RX_11 = ob.Receiver(50e9, 10e-12, -150.0, symbol_rate_baud=100e9)

# Example 11 at -8 dBm. Cross-checked by direct DC subtraction, density
# crossing by bisection and math.erfc (independent review §4.6).
REFERENCE = {
    "oma_dbm": -8.0,
    "oma_w": 158.4893192461e-6,
    "er_db": 6.0,
    "p0_w": 53.16521536595e-6,
    "p1_w": 211.6545346121e-6,
    "pavg_w": 132.4098749890e-6,
    "i0_a": 47.83119408845e-6,
    "i1_a": 189.3938349799e-6,
    "delta_i_a": 141.5626408915e-6,
    "effective_bandwidth_hz": 80e9,
    "bandwidth_gain": 0.8479983040051,
    "bandwidth_penalty_db": 1.432100326610,
    "effective_delta_i_a": 120.0448793865e-6,
    "mu0_a": 58.59007484096e-6,
    "mu1_a": 178.6349542274e-6,
    "sigma0_a": 2.424990750481e-6,
    "sigma1_a": 3.128425701314e-6,
    "modulation_compression_db": 0.06587707021390,
    "level1_margin_db": 6.743724225082,
    "average_margin_db": 6.743724225082,
    "input_margin_db": 6.743724225082,
    "saturation_margin_db": 6.743724225082,
    "threshold_a": 111.0257440966e-6,
    "q_rx": 21.61640144017,
    "ber": 6.245514609032e-104,
    "ber_from_q": 6.296062320825e-104,
}


def test_example_11_complete_receiver_result() -> None:
    row = ob.calculate_ber_from_oma(-8.0, ER_DB, PD_11, RX_11)
    assert isinstance(row, dict)
    assert row.keys() == REFERENCE.keys()
    for key, expected in REFERENCE.items():
        assert type(row[key]) is float, key
        rel = 1e-6 if key in ("ber", "ber_from_q") else 1e-9
        assert row[key] == pytest.approx(expected, rel=rel, abs=0), key

    mid = ob.calculate_ber_from_oma(-8.0, ER_DB, PD_11, RX_11, optimize_threshold=False)
    assert mid["threshold_a"] == pytest.approx(118.6125145342e-6, rel=1e-9, abs=0)
    assert mid["ber"] == pytest.approx(1.207872039398e-82, rel=1e-6, abs=0)
    assert mid == {**row, "threshold_a": mid["threshold_a"], "ber": mid["ber"]}


@pytest.mark.parametrize(
    ("level", "slope_a_per_w", "photo_shot_a", "rin_a"),
    [
        (0, 0.8990128879548, 875.4085991401e-9, 337.9702689647e-9),
        (1, 0.8845650230518, 1741.959749904e-9, 1323.860859982e-9),
    ],
)
def test_example_11_noise_breakdown(
    level: int, slope_a_per_w: float, photo_shot_a: float, rin_a: float
) -> None:
    assert ob.Q_E == Q_E == 1.602176634e-19
    power_w = REFERENCE[f"p{level}_w"]
    current_a = REFERENCE[f"i{level}_a"]
    slope = ob.differential_responsivity_a_per_w(power_w, PD_11)
    assert slope == pytest.approx(slope_a_per_w, rel=1e-9, abs=0)
    bn_hz = RX_11.noise_bandwidth_hz
    terms = (
        ob.shot_noise_rms_a(current_a, 0.0, bn_hz),
        ob.shot_noise_rms_a(0.0, PD_11.dark_current_a, bn_hz),
        ob.tia_noise_rms_a(RX_11.input_current_noise_density_a_per_sqrt_hz, bn_hz),
        ob.rin_noise_rms_a(slope, power_w, RX_11.rin_db_per_hz, bn_hz),
    )
    assert terms == pytest.approx(
        (photo_shot_a, 4.002719867790e-9, 2236.067977500e-9, rin_a), rel=1e-9, abs=0
    )
    expected = pytest.approx(REFERENCE[f"sigma{level}_a"], rel=1e-9, abs=0)
    assert hypot(*terms) == expected
    assert ob.total_noise_rms_a(power_w, current_a, PD_11, RX_11) == expected


def test_example_11_dark_current_sensitivity() -> None:
    # Fixed DC curve and bandwidth. Only the shot noise changes in this model.
    required_dbm = {}
    for dark_a, expected_dbm in (
        (0.0, -13.6035799145),
        (1e-9, -13.6035732891),
        (1e-6, -13.5969648045),
        (10e-6, -13.5383380774),
        (100e-6, -13.0268328267),
    ):
        pd = replace(PD_11, dark_current_a=dark_a)
        oma_dbm = ob.required_oma_dbm(TARGET, ER_DB, pd, RX_11)
        assert type(oma_dbm) is float
        assert oma_dbm == pytest.approx(expected_dbm, abs=1e-6), dark_a
        row = ob.calculate_ber_from_oma(oma_dbm, ER_DB, pd, RX_11)
        assert row["ber"] == pytest.approx(TARGET, rel=1e-6, abs=0), dark_a
        required_dbm[dark_a] = oma_dbm
    penalty_db = required_dbm[1e-9] - required_dbm[0.0]
    assert penalty_db == pytest.approx(6.6254e-6, abs=1e-8)


def test_example_04_linear_search_and_defaults() -> None:
    pd = ob.Photodiode(0.8, 1e-9, 40e9)
    rx = ob.Receiver(25e9, 10e-12, -150.0)
    (window,) = ob.oma_intervals_dbm(1e-6, ER_DB, pd, rx, -40.0, 0.0)
    assert isinstance(window, ob.OMAInterval)
    assert (window.lower_source, window.upper_source) == ("ber", "search")
    assert window.lower_dbm == pytest.approx(-17.169077139, abs=1e-6)
    assert window.upper_dbm == 0.0
    assert ob.required_oma_dbm(1e-6, ER_DB, pd, rx, -40.0, 0.0) == window.lower_dbm
    row = ob.calculate_ber_from_oma(window.lower_dbm, ER_DB, pd, rx)
    assert row.keys() == REFERENCE.keys()
    assert row["effective_bandwidth_hz"] == 40e9
    assert row["bandwidth_gain"] == 1.0
    assert row["ber"] == pytest.approx(1e-6, rel=1e-6, abs=0)

    # A loose target makes both default search bounds observable.
    assert ob.oma_intervals_dbm(0.499999, ER_DB, pd, rx) == [
        ob.OMAInterval(-40.0, 10.0, "search", "search")
    ]
    assert ob.required_oma_dbm(0.499999, ER_DB, pd, rx) == -40.0


def test_linear_sweep_preserves_duplicates_order_and_missing_values() -> None:
    pd = ob.Photodiode(0.8, 1e-9, saturation_power_w=1e-6)
    rx = ob.Receiver(25e9, 10e-12)
    assert pd.saturation_model == "linear" and pd.bandwidth_curve == ()
    assert rx.symbol_rate_baud is None and rx.rin_db_per_hz is None
    inputs = np.array([-17.0, -20.0, -17.0, -18.0])
    rows = ob.sweep_oma(inputs, ER_DB, pd, rx)
    assert isinstance(rows, list)
    assert [row["oma_dbm"] for row in rows] == inputs.tolist()
    assert rows[0] == rows[2]
    for row in rows:
        assert row.keys() == REFERENCE.keys()
        assert row["effective_bandwidth_hz"] is None
        assert row["modulation_compression_db"] == row["bandwidth_penalty_db"] == 0
        assert all(row[key] is None for key in REFERENCE if key.endswith("_margin_db"))
        assert row == ob.calculate_ber_from_oma(row["oma_dbm"], ER_DB, pd, rx)


def test_example_10_ber_takes_priority_at_coincident_limits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(ROOT))
    example = import_module("examples.10_plot_pd_bandwidth")
    rx = replace(example.RX, symbol_rate_baud=100e9)
    assert rx.noise_bandwidth_hz == 25e9
    (window,) = ob.oma_intervals_dbm(TARGET, ER_DB, example.PD, rx)
    assert (window.lower_dbm, window.upper_dbm) == pytest.approx(
        (-12.087758472, -8.656314937), abs=1e-7
    )
    assert window.lower_source == window.upper_source == "ber"
    upper = ob.calculate_ber_from_oma(window.upper_dbm, ER_DB, example.PD, rx)
    assert upper.keys() == REFERENCE.keys()
    assert upper["ber"] == pytest.approx(TARGET, rel=1e-6, abs=0)
    rated = replace(example.PD, max_level1_power_w=upper["p1_w"])
    (tied,) = ob.oma_intervals_dbm(
        TARGET, ER_DB, rated, rx, oma_dbm_max=window.upper_dbm
    )
    assert tied.lower_source == tied.upper_source == "ber"
    assert tied.lower_dbm == pytest.approx(window.lower_dbm, abs=1e-7)
    assert tied.upper_dbm == pytest.approx(window.upper_dbm, abs=1e-7)
    with pytest.raises(ValueError, match="symbol_rate_baud"):
        ob.required_oma_dbm(TARGET, ER_DB, example.PD, example.DC)


def test_example_11_three_upper_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(ROOT))
    example = import_module("examples.11_plot_pd_rf")
    args = (TARGET, ER_DB, PD_11, RX_11)
    # The example solves the 1 dB swing limit separately and passes a search cap.
    (swing,) = ob.oma_intervals_dbm(*args, oma_dbm_max=example.nrz_1db_oma_dbm())
    (static,) = ob.oma_intervals_dbm(*args, limit_to_saturation=True)
    (default,) = ob.oma_intervals_dbm(*args)
    for window, upper_dbm, reason in (
        (swing, -1.939812755, "search"),
        (static, -1.256275775, "saturation"),
        (default, 10.0, "search"),
    ):
        assert window.lower_dbm == pytest.approx(-13.603573289, abs=1e-6)
        assert window.upper_dbm == pytest.approx(upper_dbm, abs=1e-6)
        assert (window.lower_source, window.upper_source) == ("ber", reason)
        start = ob.calculate_ber_from_oma(window.lower_dbm, ER_DB, PD_11, RX_11)
        end = ob.calculate_ber_from_oma(window.upper_dbm, ER_DB, PD_11, RX_11)
        assert start["ber"] == pytest.approx(TARGET, rel=1e-6, abs=0)
        assert end["ber"] <= TARGET

    at_pc = ob.calculate_ber_from_oma(static.upper_dbm, ER_DB, PD_11, RX_11)
    assert at_pc["p1_w"] == pytest.approx(1e-3, rel=1e-9, abs=0)
    assert at_pc["oma_w"] == pytest.approx(0.748811356849e-3, rel=1e-9, abs=0)
    equivalent_w = at_pc["delta_i_a"] / PD_11.responsivity_a_per_w
    assert equivalent_w == pytest.approx(0.642089337159e-3, rel=1e-9, abs=0)


def test_example_11_static_limit_defaults_and_excluded_domain() -> None:
    args = (TARGET, ER_DB, PD_11, RX_11)
    assert ob.oma_power_limit_dbm(ER_DB, PD_11) == pytest.approx(-1.256275775, abs=1e-6)
    assert ob.oma_power_limit_dbm(ER_DB, PD_11, limit_to_saturation=False) is None
    assert ob.required_oma_dbm(*args, -1.0, 0.0) == -1.0
    assert ob.oma_intervals_dbm(*args, -1.0, 0.0, limit_to_saturation=True) == []
    with pytest.raises(ValueError, match="limits exclude"):
        ob.required_oma_dbm(*args, -1.0, 0.0, limit_to_saturation=True)


@pytest.mark.parametrize("bad", [nan, inf, -inf])
def test_nonfinite_er_rejected_by_all_receiver_paths(bad: float) -> None:
    with pytest.raises(ValueError, match="er_db"):
        ob.calculate_ber_from_oma(-8.0, bad, PD_11, RX_11)
    with pytest.raises(ValueError, match="er_db"):
        ob.sweep_oma(np.array([]), bad, PD_11, RX_11)
    with pytest.raises(ValueError, match="er_db"):
        ob.oma_intervals_dbm(TARGET, bad, PD_11, RX_11)
    with pytest.raises(ValueError, match="er_db"):
        ob.required_oma_dbm(TARGET, bad, PD_11, RX_11)


def test_fresh_imports_do_not_plot_or_write(tmp_path: Path) -> None:
    # conftest already imports oma_ber, so use a clean interpreter and empty cwd.
    script = """
from importlib import import_module
from matplotlib import pyplot
from matplotlib.figure import Figure

def unexpected_plot(*args, **kwargs):
    raise AssertionError("plotting during import")

Figure.__init__ = Figure.savefig = pyplot.show = unexpected_plot
import_module("oma_ber")
import_module("oma_ber.plotting")
import_module("examples.04_required_oma")
import_module("examples.10_plot_pd_bandwidth")
import_module("examples.11_plot_pd_rf")
"""
    env = dict(
        os.environ,
        MPLBACKEND="Agg",
        PYTHONPATH=os.pathsep.join((str(ROOT / "src"), str(ROOT))),
    )
    subprocess.run(
        [sys.executable, "-B", "-c", script], cwd=tmp_path, env=env, check=True
    )
    assert not list(tmp_path.iterdir())
