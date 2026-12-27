"""Run the Phase 3 example on the noninteractive backend."""

from importlib import import_module
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
import numpy as np
import pytest


def test_bandwidth_example(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    example = import_module("examples.10_plot_pd_bandwidth")
    monkeypatch.setattr(example, "REPO_ROOT", tmp_path)
    shown = []
    monkeypatch.setattr(plt, "show", lambda: shown.append(plt.gcf()))
    example.main([])
    output = capsys.readouterr().out
    assert "-14.353 to -5.623 dBm" in output
    assert "-12.088 to -8.656 dBm" in output
    assert not list(tmp_path.iterdir()) and not shown and not plt.get_fignums()

    example.main(["--save", "--show"])
    assert (
        (tmp_path / "tmp/pd_bandwidth.png")
        .read_bytes()
        .startswith(b"\x89PNG\r\n\x1a\n")
    )
    (fig,) = shown
    bandwidth, swing, ber, windows = fig.axes
    assert "µW" in bandwidth.get_xlabel() and "GHz" in bandwidth.get_ylabel()
    assert "µA" in swing.get_ylabel() and "dBm" in swing.get_xlabel()
    assert ber.get_yscale() == "log"
    assert len(windows.lines) == 4
    np.testing.assert_allclose(
        windows.lines[2].get_xdata(), [-14.352616, -5.623028], atol=1e-6
    )
    assert not plt.get_fignums()
