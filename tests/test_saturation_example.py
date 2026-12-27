"""Run the static saturation example headlessly and check its plotted quantities."""

from importlib import import_module
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
import numpy as np
import pytest


def test_saturation_example(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    example = import_module("examples.09_plot_pd_saturation")
    monkeypatch.setattr(example, "REPO_ROOT", tmp_path)
    shown = []
    monkeypatch.setattr(plt, "show", lambda: shown.append(plt.gcf()))
    example.main([])
    output = capsys.readouterr().out
    assert "Pavg = 62.56 uW" in output and "OMA = -11.256 dBm" in output
    assert "from -15.306 to -0.870 dBm" in output
    assert not list(tmp_path.iterdir()) and not shown and not plt.get_fignums()

    example.main(["--save", "--show"])
    assert (
        (tmp_path / "tmp/pd_saturation.png")
        .read_bytes()
        .startswith(b"\x89PNG\r\n\x1a\n")
    )
    (fig,) = shown
    current, compression, ber, penalty = fig.axes
    assert "µW" in current.get_xlabel() and "µA" in current.get_ylabel()
    assert "dB" in compression.get_ylabel()
    assert ber.get_yscale() == "log" and len(ber.patches) == 2
    fixed_pc, fixed_ic = penalty.lines
    assert np.all(np.diff(fixed_pc.get_ydata()) < 0)
    np.testing.assert_allclose(fixed_ic.get_ydata(), 0.1132125, rtol=1e-6)
    assert not plt.get_fignums()
