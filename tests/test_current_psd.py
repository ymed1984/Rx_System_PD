"""F, T05. Values in the hand calculation are multiples of 1e-24 A²/Hz."""

from dataclasses import replace
from math import atan, log10, sqrt

import pytest

import oma_ber as ob

UNIT = 1e-24
DARK = UNIT / (2 * ob.Q_E)
P0 = 4 * DARK  # 1 A/W
RX = ob.Receiver(1e9, 3e-12, 10 * log10(2 * UNIT / P0**2))


@pytest.fixture
def case(acquisition):
    table = ob.MeasuredPDProvider(
        acquisition=acquisition,
        dc_kind="terminal_fixed_dark",
        rf_kind="none",
        samples=tuple(
            ob.TerminalSample(
                optical_power_w=p,
                total_current_a=p + DARK,
                dc_slope_a_per_w=1,
            )
            for p in (0, P0, 2 * P0)
        ),
    )
    return table.evaluate(ob.nrz_levels_from_p0_p1(P0, 2 * P0))


@pytest.fixture
def dark(acquisition):
    return ob.CurrentPSD(
        acquisition=acquisition,
        optical_power_w=0,
        components="dark",
        dark_invariant=True,
        plane="pd_current",
        floor="removed",
        unit="A^2/Hz",
        sidedness="one",
        independent=True,
        dc_excluded=True,
        frequencies_hz=(0, 1e9),
        densities_a2_per_hz=(2 * UNIT, 2 * UNIT),
    )


def pair(dark, kind, value):
    def level(p):
        if kind == "dark":
            return dark
        system = kind == "system"
        return replace(
            dark,
            components=kind,
            optical_power_w=p,
            dark_invariant=False,
            plane="tia_input" if system else "pd_current",
            receiver=RX if system else None,
            floor="includes_tia" if system else "removed",
            densities_a2_per_hz=(value * UNIT, value * UNIT),
        )

    return ob.MeasuredPSD(level0=level(P0), level1=level(2 * P0))


@pytest.mark.parametrize(
    "kind,value,remaining",
    [
        ("dark", 2, (4, None, 2, 9)),
        ("photo_dark", 6, (None, None, 2, 9)),
        ("photo_dark_rin", 8, (None, None, None, 9)),
        ("system", 17, (None, None, None, None)),
    ],
)
def test_t05_replace_each_aggregate_once(case, dark, kind, value, remaining):
    spectra = pair(dark, kind, value)
    base = ob.receiver_noise_budget(case, RX, expected=case.connection)
    assert base.level0.total_rms_a**2 / (UNIT * 1e9) == pytest.approx(16)
    result = ob.evaluate_receiver(
        case, RX, expected=case.connection, measured_psd=spectra
    )
    budget = result.noise_budget
    assert budget.pd_noise_transfer is None
    assert budget.noise_model == "measured_psd_and_independent_white"
    terms = budget.level0
    assert isinstance(terms, ob.MeasuredNoiseTerms)
    assert terms.spectrum == spectra.level0
    assert terms.measured_rms_a**2 / (UNIT * 1e9) == pytest.approx(value)
    for rms, target in zip(
        (
            terms.photo_shot_rms_a,
            terms.dark_shot_rms_a,
            terms.rin_rms_a,
            terms.tia_rms_a,
        ),
        remaining,
        strict=True,
    ):
        if target is None:
            assert rms is None
        else:
            assert rms**2 / (UNIT * 1e9) == pytest.approx(target)
    assert terms.total_rms_a**2 == pytest.approx(1.7e-14, rel=1e-14, abs=0)
    assert terms.total_rms_a * 1e9 == pytest.approx(130.384, abs=0.001)
    high = {"dark": 27, "photo_dark": 23, "photo_dark_rin": 17, "system": 17}[kind]
    assert budget.level1.total_rms_a / sqrt(UNIT * 1e9) == pytest.approx(sqrt(high))
    assert result.q_rx == pytest.approx(P0 / (sqrt(17e-15) + sqrt(high * 1e-15)))


def test_t05_symmetric_spectrum_and_clipped_linear_segments(dark):
    two = replace(
        dark,
        sidedness="two",
        frequencies_hz=(-1e9, 0, 1e9),
        densities_a2_per_hz=(8.5 * UNIT,) * 3,
    )
    one = replace(dark, densities_a2_per_hz=(17 * UNIT,) * 2)
    assert two.variance_a2(1e9) == one.variance_a2(1e9)
    assert two.variance_a2(1e9) / 1e-14 == pytest.approx(1.7)
    slope = replace(
        dark,
        frequencies_hz=(0, 0.5e9, 1.5e9),
        densities_a2_per_hz=(0, 2 * UNIT, 6 * UNIT),
    )
    assert slope.variance_a2(1e9) / UNIT == pytest.approx(2e9)


def test_t05_remaining_pole_and_loaded_spectrum(dark):
    pole, band = 80e9, 50e9
    raw = replace(dark, remaining_pole_hz=pole, frequencies_hz=(0, band))
    expected = pole * atan(band / pole)
    assert raw.variance_a2(band) / (2 * UNIT * 1e9) == pytest.approx(
        44.687945, abs=1e-6
    )
    assert raw.variance_a2(band) / (2 * UNIT) == pytest.approx(expected, rel=1e-13)
    f = tuple(i * band / 2048 for i in range(2049))
    loaded = replace(
        dark,
        plane="tia_input",
        applied_pole_hz=pole,
        frequencies_hz=f,
        densities_a2_per_hz=tuple(2 * UNIT / (1 + (x / pole) ** 2) for x in f),
    )
    assert loaded.variance_a2(band) / (2 * UNIT) == pytest.approx(expected, rel=1e-8)
    with pytest.raises(ValueError, match="Duplicate"):
        replace(loaded, remaining_pole_hz=pole)


@pytest.mark.parametrize(
    "bad",
    [
        dict(components="unknown"),
        dict(plane="unknown"),
        dict(floor="unknown"),
        dict(unit="A/sqrt(Hz)"),
        dict(sidedness="two"),
        dict(sidedness="unknown"),
        dict(dark_invariant=False),
        dict(optical_power_w=1e-9),
        dict(independent=False),
        dict(dc_excluded=False),
        dict(frequencies_hz=(1, 1e9)),
        dict(frequencies_hz=(0, 0)),
        dict(frequencies_hz=(0, 1, 2)),
        dict(densities_a2_per_hz=(1, None)),
        dict(densities_a2_per_hz=(1, -1)),
        dict(densities_a2_per_hz=(float("nan"), 0)),
        dict(applied_pole_hz=80e9),
        dict(remaining_pole_hz=0),
        dict(sidedness="two", frequencies_hz=(-1, 0, 1), densities_a2_per_hz=(1, 2, 3)),
        dict(components="system", optical_power_w=P0, dark_invariant=False),
    ],
)
def test_t05_ambiguous_or_invalid_inputs_stop(dark, bad):
    with pytest.raises(ValueError):
        replace(dark, **bad)


def test_t05_require_corresponding_level_device_circuit_and_band(case, dark):
    spectra = pair(dark, "system", 17)

    def budget(s, rx=RX):
        return ob.receiver_noise_budget(
            case, rx, expected=case.connection, measured_psd=s
        )

    with pytest.raises(ValueError, match="receiver"):
        budget(spectra, replace(RX, input_current_noise_density_a_per_sqrt_hz=2e-12))
    with pytest.raises(ValueError, match="optical_power"):
        budget(replace(spectra, level1=spectra.level0))
    with pytest.raises(ValueError, match="without duplicates"):
        replace(spectra, level1=(spectra.level1, dark))
    for wrong, reason in [
        (replace(dark, frequencies_hz=(0, 0.8e9)), "bandwidth"),
        (
            replace(dark, acquisition=replace(dark.acquisition, device_id="B")),
            "device_id",
        ),
        (
            replace(
                dark,
                acquisition=replace(
                    dark.acquisition, connection=replace(case.connection, load_ohm=75)
                ),
            ),
            "load_ohm",
        ),
    ]:
        with pytest.raises(ValueError, match=reason):
            budget(replace(spectra, level1=wrong))
    with pytest.raises(ValueError, match="calibration"):
        replace(dark, acquisition=replace(dark.acquisition, role="validation"))
    # Replaced RIN must never be evaluated, even if its model would overflow.
    result = budget(pair(dark, "photo_dark_rin", 8), replace(RX, rin_db_per_hz=4000))
    assert result.level0.rin_rms_a is None
