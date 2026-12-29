"""Check the 80 GHz design example and its plotted operating interval."""

from importlib import import_module
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
import numpy as np
import pytest

from oma_ber import calculate_ber_from_oma


def test_pd_design_example(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    example = import_module("examples.11_plot_pd_rf")
    monkeypatch.setattr(example, "REPO_ROOT", tmp_path)
    shown = []
    monkeypatch.setattr(plt, "show", lambda: shown.append(plt.gcf()))
    example.main([])
    output = capsys.readouterr().out
    assert "Pavg = 0.53957 mW, output = -29.186 dBm" in output
    assert "100 GBd, Bn = 50 GHz: OMA -13.604 to -1.940 dBm" in output
    assert "margins = 5.60 / 6.06 dB" in output
    assert not list(tmp_path.iterdir()) and not shown and not plt.get_fignums()

    example.main(["--show", "--save"])
    assert (tmp_path / "tmp/pd_rf.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    (fig,) = shown
    power, loss, windows = fig.axes
    assert "mW" in power.get_xlabel() and "dBm" in power.get_ylabel()
    assert "dB" in loss.get_ylabel() and "dBm" in windows.get_xlabel()
    lo, hi = windows.lines[2].get_xdata()
    np.testing.assert_allclose([lo, hi], [-13.60357329, -1.93981276], atol=1e-7)
    rx = example.receiver(example.RATE_BAUD)
    lower = calculate_ber_from_oma(lo, example.ER_DB, example.PD, rx)
    upper = calculate_ber_from_oma(hi, example.ER_DB, example.PD, rx)
    assert lower["ber"] == pytest.approx(example.TARGET_BER, rel=1e-6, abs=0)
    assert upper["modulation_compression_db"] == pytest.approx(1)
    assert upper["p1_w"] < example.PC_W
    assert not plt.get_fignums()
