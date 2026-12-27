"""Exercise the responsivity example without opening a GUI."""

from importlib import import_module
from pathlib import Path
from types import ModuleType

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
import numpy as np
import pytest


@pytest.fixture
def example(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> ModuleType:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    module = import_module("examples.06_plot_responsivity_sweep")
    monkeypatch.setattr(module, "REPO_ROOT", tmp_path)
    return module


@pytest.mark.parametrize(
    ("target_ber", "oma_at_08_dbm"),
    [(1e-12, -15.419616795), (1e-6, -17.169077139), (0.49, -40.039091687)],
)
def test_responsivity_sweep_matches_current_scaling(
    example: ModuleType, target_ber: float, oma_at_08_dbm: float
) -> None:
    responsivity, oma_dbm = example.build_example_results(target_ber)
    np.testing.assert_allclose(responsivity, np.linspace(0.3, 1.1, 17))
    assert np.all(np.diff(oma_dbm) < 0)
    # At fixed ER and noise parameters, Rpd * OMA_W is constant for a given BER.
    expected_dbm = oma_at_08_dbm + 10 * np.log10(0.8 / responsivity)
    np.testing.assert_allclose(oma_dbm, expected_dbm, atol=1e-6, rtol=0)


def test_default_prints_summary_only(
    example: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    example.main([])
    output = capsys.readouterr().out
    assert "1e-12" in output and "-15.420 dBm at 0.80 A/W" in output
    assert not list(tmp_path.iterdir())
    assert not plt.get_fignums()


def test_save_and_show_use_requested_target(
    example: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shown = []
    monkeypatch.setattr(plt, "show", lambda: shown.append(plt.gca()))
    example.main(["--target-ber", "1e-6", "--save", "plots/oma.png", "--show"])
    assert (tmp_path / "plots/oma.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    (ax,) = shown
    assert "A/W" in ax.get_xlabel() and "dBm" in ax.get_ylabel()
    assert ax.get_yscale() == "linear"
    x, y = ax.lines[0].get_data()
    np.testing.assert_allclose(x, np.linspace(0.3, 1.1, 17))
    np.testing.assert_allclose(
        y, -17.169077139 + 10 * np.log10(0.8 / x), atol=1e-6, rtol=0
    )


@pytest.mark.parametrize("target", ["0", "0.5", "nan"])
def test_invalid_target_does_not_save(
    example: ModuleType, tmp_path: Path, target: str
) -> None:
    with pytest.raises(SystemExit) as exc:
        example.main(["--target-ber", target, "--save"])
    assert exc.value.code == 2
    assert not list(tmp_path.iterdir())


def test_unresolved_ber_is_reported_before_plotting(
    example: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(example, "calculate_ber_from_oma", lambda *args: {"ber": 0.0})
    with pytest.raises(ValueError, match="Cannot resolve target BER"):
        example.build_example_results()
