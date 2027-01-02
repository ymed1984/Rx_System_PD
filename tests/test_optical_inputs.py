"""T01/T02: optical normalization, numerical limits and physical loss."""

from dataclasses import astuple, replace
from math import inf, nan, nextafter

import pytest

import oma_ber as ob


@pytest.mark.parametrize("scale", [1.0, 1e-20])
def test_four_routes_round_trip_at_the_pd_plane(scale: float) -> None:
    # Plan §3.2. The very weak case also detects fixed absolute tolerances.
    p0 = 0.251188643150958e-3 * scale
    p1 = ob.dbm_to_watt(0.0) * scale
    avg = 0.625594321575479e-3 * scale
    oma = 0.748811356849042e-3 * scale
    expected = (p0, p1, avg, oma, 3.981071705534972, 6.0)
    for levels in (
        ob.nrz_levels_from_oma_er(oma, 6.0),
        ob.nrz_levels_from_p0_p1(p0, p1),
        ob.nrz_levels_from_average_er(avg, 6.0),
        ob.nrz_levels_from_p1_er(p1, 6.0),
    ):
        assert astuple(levels) == pytest.approx(expected, rel=1e-12, abs=0)
        recovered = ob.nrz_levels_from_p0_p1(levels.p0_w, levels.p1_w)
        again = ob.nrz_levels_from_oma_er(recovered.oma_w, recovered.er_db)
        assert astuple(again) == pytest.approx(expected, rel=1e-12, abs=0)


def test_tiny_er_preserves_specified_swing_and_resolves_adjacent_inputs() -> None:
    levels = ob.nrz_levels_from_oma_er(1e-15, 1e-14)
    assert levels.p0_w == pytest.approx(0.4342944819032513, rel=1e-14, abs=0)
    assert levels.oma_w == 1e-15
    assert levels.p1_w > levels.p0_w
    for other in (
        ob.nrz_levels_from_average_er(levels.pavg_w, 1e-14),
        ob.nrz_levels_from_p1_er(levels.p1_w, 1e-14),
    ):
        assert other.oma_w == pytest.approx(1e-15, rel=1e-12, abs=0)
    pair = ob.nrz_levels_from_p0_p1(1.0, nextafter(1.0, inf))
    assert pair.er_db == pytest.approx(9.64327466553287e-16, rel=1e-12, abs=0)
    # Adding the two powers directly would overflow.
    assert ob.nrz_levels_from_p0_p1(1e308, 1.2e308).pavg_w == pytest.approx(1.1e308)


@pytest.mark.parametrize("er_db", [-1.0, 0.0, 1e-20, 4000.0, inf, nan])
def test_reject_invalid_or_unrepresentable_er(er_db: float) -> None:
    for fn in (
        ob.nrz_levels_from_oma_er,
        ob.nrz_levels_from_average_er,
        ob.nrz_levels_from_p1_er,
    ):
        with pytest.raises(ValueError, match="er_db"):
            fn(1e-3, er_db)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"p0_w": 0.0, "p1_w": 1e-3},
        {"p0_w": 1e-3, "p1_w": 1e-3},
        {"p0_w": 2e-3, "p1_w": 1e-3},
        {"p0_w": 1e-300, "p1_w": 1e300},
        {"p1_w": 1e-300, "er_db": 1000.0},
        {"p1_w": -1e-3, "er_db": 6.0},
        {"average_power_w": 0.0, "er_db": 6.0},
        {"average_power_w": inf, "er_db": 6.0},
        {"oma_w": 1e308, "er_db": 1.0},
        {"oma_w": 1e-3},
        {"oma_w": 1e-3, "p1_w": 1e-3, "er_db": 6.0},
    ],
)
def test_reject_invalid_incomplete_or_conflicting_inputs(
    kwargs: dict[str, float],
) -> None:
    with pytest.raises(ValueError, match="W|er_linear"):
        ob.OpticalInput(source_plane="pd", purpose="trial", **kwargs)


def test_physical_loss_and_background_are_independent_of_sensitivity_reserve() -> None:
    source = ob.OpticalInput(
        source_plane="tx",
        purpose="high input",
        oma_w=ob.dbm_to_watt(2.0),
        er_db=6.0,
        losses_db=(1.0, 2.0),
    )
    levels = source.levels
    assert ob.watt_to_dbm(levels.oma_w) == pytest.approx(-1.0)
    assert levels.er_db == 6.0
    assert levels.p1_w == pytest.approx(1.060785506869e-3, rel=1e-12)
    tx = replace(source, losses_db=()).levels
    for pair in (
        {"p0_w": tx.p0_w, "p1_w": tx.p1_w},
        {"average_power_w": tx.pavg_w, "er_db": 6.0},
        {"p1_w": tx.p1_w, "er_db": 6.0},
    ):
        alternate = ob.OpticalInput(
            source_plane="tx", purpose="high input", losses_db=(3.0,), **pair
        )
        assert astuple(alternate.levels) == pytest.approx(
            astuple(levels), rel=1e-12, abs=0
        )
    background = replace(source, background_power_w=1e-4).levels
    assert background.oma_w == pytest.approx(levels.oma_w, rel=1e-12, abs=0)
    assert background.er_db == pytest.approx(5.007286325744, rel=1e-12)
    weak = replace(source, oma_w=1e-15, losses_db=(), background_power_w=1.0)
    assert weak.levels.oma_w == 1e-15
    assert weak.levels.er_db == pytest.approx(4.3429448190325e-15, rel=1e-12, abs=0)
    with pytest.raises(ValueError, match="p1_w"):
        replace(weak, background_power_w=100.0)
    assert ob.pd_input_oma_dbm(2.0, source.losses_db, margin_db=1) == -2.0
    assert levels.p1_w > 1e-3
    for plane in ("pd", "budget", "equivalent"):
        with pytest.raises(ValueError, match="losses_db|source_plane"):
            replace(source, source_plane=plane)
    with pytest.raises(ValueError, match="losses_db"):
        replace(source, losses_db=(-1.0,))
    with pytest.raises(ValueError, match="background_power_w"):
        replace(source, background_power_w=-1e-4)


@pytest.mark.parametrize(
    "pair",
    [
        {"oma_w": 300e-6, "er_db": ob.linear_to_db(4)},
        {"p0_w": 100e-6, "p1_w": 400e-6},
        {"average_power_w": 250e-6, "er_db": ob.linear_to_db(4)},
        {"p1_w": 400e-6, "er_db": ob.linear_to_db(4)},
    ],
)
def test_t02a_keep_signal_after_losses_before_background(pair: dict) -> None:
    trial = ob.OpticalInput(
        source_plane="tx",
        purpose="R05",
        losses_db=(1, 2),
        background_power_w=100e-6,
        **pair,
    )
    signal = trial.signal_levels
    assert signal == replace(trial, background_power_w=0).levels
    assert signal.p0_w == pytest.approx(100e-6 * 10**-0.3, rel=1e-12, abs=0)
    assert signal.p1_w == pytest.approx(400e-6 * 10**-0.3, rel=1e-12, abs=0)
    assert signal.er_linear == pytest.approx(4)
    assert trial.levels.p0_w == signal.p0_w + 100e-6
    assert trial.levels.p1_w == signal.p1_w + 100e-6
    assert trial.levels.oma_w == signal.oma_w
    assert trial.levels.er_db < signal.er_db


def test_t02a_preserve_weak_signal_without_subtracting_rounded_background() -> None:
    trial = ob.OpticalInput(
        source_plane="pd",
        purpose="roundoff",
        oma_w=1e-15,
        er_db=6,
        background_power_w=1.0,
    )
    signal = ob.nrz_levels_from_oma_er(1e-15, 6)
    assert trial.levels.p0_w - trial.background_power_w != signal.p0_w
    assert trial.signal_levels == signal
