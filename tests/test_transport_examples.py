"""Verify Phase 3 against example 12, the legacy RF limit and held-out truth."""

from dataclasses import replace
from importlib import import_module
from math import log10
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
import numpy as np
import pytest

from oma_ber import (
    find_transport_1db,
    fit_transport_pd,
    rf_1db_input_power_w,
    rf_response,
)


@pytest.fixture
def examples(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    demo = import_module("examples._transport_demo")
    monkeypatch.setattr(demo, "ROOT", tmp_path)
    return (
        import_module("examples.12_plot_pd_transport"),
        import_module("examples.13_fit_pd_transport"),
    )


def test_transport_plot_and_legacy_limit(
    examples, monkeypatch, tmp_path, capsys
) -> None:
    plot, _ = examples
    shown = []
    monkeypatch.setattr(plt, "show", lambda: shown.append(plt.gcf()))
    plot.main([])
    text = capsys.readouterr().out
    assert "62.376 GHz" in text and "47.451 GHz" in text
    assert "0.555068 mW" in text
    assert not shown and not list(tmp_path.iterdir()) and not plt.get_fignums()
    plot.main(["--save", "--show"])
    assert (tmp_path / "tmp/pd_transport.png").read_bytes().startswith(b"\x89PNG")
    (fig,) = shown
    assert len(fig.axes) == 9 and not plt.get_fignums()
    field, charge, slope, current, dc, bw, *tones = fig.axes
    for ax, unit in zip(
        fig.axes,
        ("MV/m", "fC", "A/W", "mA", "dB", "GHz", "dB", "dB", "dB"),
        strict=True,
    ):
        assert unit in ax.get_title(loc="left") and "mW" in ax.get_xlabel()
    for ax, expected in (
        (field, [2.229, 1.515]),
        (charge, [0.904, 0.969]),
        (slope, [0.8096, 0.8246]),
        (current, [0.429095, 0.434341]),
        (dc, [0.41318, 0.30764]),
        (bw, [62.376, 47.451]),
    ):
        for line, value in zip(ax.lines[-2:], expected, strict=True):
            x, y = line.get_data()
            assert np.interp(0.5, x, y) == pytest.approx(value, abs=5e-4)
            assert ax.get_ylim()[1] >= max(y)
    for ax, freq, points in zip(
        tones,
        plot.FREQUENCIES_HZ,
        ((0.445303, 0.409500), (0.330084, 0.262325), (0.243930, 0.177626)),
        strict=True,
    ):
        markers = np.array([mark.get_offsets()[0] for mark in ax.collections])
        np.testing.assert_allclose(markers[:, 0], [0.555068, *points], atol=1e-6)
        np.testing.assert_allclose(markers[:, 1], 1)
        tone = rf_response(0.5e-3, freq, plot.SMALL_DEPTH, plot.LEGACY)
        assert tone.compression_db == pytest.approx(plot.legacy_compression_db(0.5e-3))
    # Finite depth in example 11 must not replace the small-signal limit.
    example11 = import_module("examples.11_plot_pd_rf")
    assert rf_1db_input_power_w(50e9, example11.DEPTH, plot.LEGACY) == pytest.approx(
        0.539569511232e-3
    )


def test_missing_crossing_is_not_an_endpoint(examples) -> None:
    plot, fitting = examples
    pd = plot.demo.devices()["A"]
    no_loss = replace(pd, loss_rate_per_s=0, screening_v_per_c=0)
    assert plot.crossing_label(plot.crossings(no_loss)[None]) == "not_reached"
    cfg = replace(no_loss.conditions, dc_path_resistance_ohm=3000)
    limited = replace(no_loss, conditions=cfg)
    result = plot.crossings(limited)[None]
    assert plot.crossing_label(result) == "out_of_range"
    assert plot.trace(limited)[-1].optical_power_w <= result.last_valid_power_w
    with pytest.raises(RuntimeError, match="not_reached"):
        fitting.validate(pd, no_loss)


@pytest.mark.parametrize("name,seed", [("A", 1201), ("B", 1202)])
def test_noisy_fit_and_bias_split(examples, name, seed) -> None:
    _, example = examples
    truth = example.demo.devices()[name]
    samples = example.synthetic_samples(truth, seed)
    assert samples == example.synthetic_samples(truth, seed)
    assert len(samples) == 12 and all(len(s.responses) == 5 for s in samples)
    assert {s.bias_v for s in samples} == {1.2, 1.8}
    assert truth.conditions.bias_v == 1.5
    result = fit_transport_pd(samples, example.starting_devices())
    assert result.rank == 4 and len(result.trials) == 3
    assert 0.8 < result.weighted_rms < 1.2
    for key in result.parameter_names:
        estimates = [getattr(t.pd, key) for t in result.trials]
        np.testing.assert_allclose(estimates, getattr(result.pd, key), rtol=1e-5)
        assert getattr(result.pd, key) == pytest.approx(
            getattr(truth, key), rel=0.02, abs=0
        )
    errors = example.validate(truth, result.pd)
    assert max(abs(errors.current_error_a)) < 1e-6
    assert max(abs(errors.bandwidth_error_hz)) < 0.2e9
    for f in example.FREQUENCIES_HZ:
        assert max(abs(errors.compression_error_db[f])) < 0.04
    for f in (None, *example.FREQUENCIES_HZ):
        p_true, p_fit = (
            find_transport_1db(pd, frequency_hz=f, max_power_w=2e-3).input_power_w
            for pd in (truth, result.pd)
        )
        assert errors.input_1db_error_db[f] == pytest.approx(10 * log10(p_fit / p_true))
        assert abs(errors.input_1db_error_db[f]) < 0.025
    used = replace(truth, conditions=replace(truth.conditions, bias_v=1.2))
    with pytest.raises(ValueError, match="unused"):
        example.validate(used, used)


def test_validation_figure(examples, monkeypatch, tmp_path, capsys) -> None:
    _, fitting = examples
    shown = []
    monkeypatch.setattr(plt, "show", lambda: shown.append(plt.gcf()))
    fitting.main([])
    summary = capsys.readouterr().out
    assert summary.count("ランク 4/4") == 2 and "実機精度は未評価" in summary
    assert not list(tmp_path.iterdir()) and not shown and not plt.get_fignums()
    fitting.main(["--save", "figures/fit.png", "--show"])
    assert (tmp_path / "figures/fit.png").read_bytes().startswith(b"\x89PNG")
    (fig,) = shown
    current, bw, loss, bars = fig.axes
    assert "µA" in current.get_ylabel() and "GHz" in bw.get_ylabel()
    assert "dB" in loss.get_ylabel() and "dB" in bars.get_ylabel()
    assert len(bars.patches) == 8 and not plt.get_fignums()
    np.testing.assert_allclose(
        [p.get_height() for p in bars.patches],
        [-0.01223, -0.00888, -0.00188, 0.00252, 0.02315, 0.01643, 0.00890, 0.00485],
        atol=1e-5,
    )
