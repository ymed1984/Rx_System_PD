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
def table(acquisition):
    return ob.MeasuredPDProvider(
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


@pytest.fixture
def case(table):
    return table.evaluate(
        ob.OpticalInput(
            source_plane="pd",
            purpose="PSD",
            p0_w=P0,
            p1_w=2 * P0,
            source_id="laser-A",
            source_revision="v1",
        )
    )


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


def pair(dark, kind, value, *, rx=RX):
    def level(p, role):
        if kind == "dark":
            return dark
        system = kind == "system"
        conditions = None
        if kind in ("photo_dark_rin", "system"):
            conditions = ob.RINConditions(
                source_id="laser-A",
                source_revision="v1",
                rin_reference="total",
                rin_db_per_hz=rx.rin_db_per_hz,
                noise_bandwidth_hz=rx.noise_bandwidth_hz,
                signal_power_w=p,
                background_power_w=0,
            )
        return replace(
            dark,
            components=kind,
            level=role,
            rin_conditions=conditions,
            optical_power_w=p,
            dark_invariant=False,
            plane="tia_input" if system else "pd_current",
            receiver=rx if system else None,
            floor="includes_tia" if system else "removed",
            densities_a2_per_hz=(value * UNIT, value * UNIT),
        )

    return ob.MeasuredPSD(level0=level(P0, "P0"), level1=level(2 * P0, "P1"))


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
    with pytest.raises(ValueError, match="level"):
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
    extreme = replace(RX, rin_db_per_hz=4000)
    result = budget(pair(dark, "photo_dark_rin", 8, rx=extreme), extreme)
    assert result.level0.rin_rms_a is None


@pytest.mark.parametrize("kind", ["photo_dark_rin", "system"])
@pytest.mark.parametrize(
    "change",
    [
        {"source_id": "laser-B"},
        {"source_revision": "v2"},
        {"rin_reference": "signal"},
        {"rin_db_per_hz": None},
        {"noise_bandwidth_hz": 0.5e9},
        {"background_power_w": P0 / 2, "signal_power_w": 1.5 * P0},
    ],
)
def test_t05a_require_source_at_both_levels_before_integration(
    case, dark, kind, change, monkeypatch
):
    def unexpected(*args):
        pytest.fail("Check both levels before replacing or integrating any noise.")

    monkeypatch.setattr(ob.CurrentPSD, "variance_a2", unexpected)
    spectra = pair(dark, kind, 8)
    high = spectra.level1
    with pytest.raises(ValueError, match=next(iter(change))):
        wrong = replace(high, rin_conditions=replace(high.rin_conditions, **change))
        ob.receiver_noise_budget(
            case,
            RX,
            expected=case.connection,
            measured_psd=replace(spectra, level1=wrong),
        )


@pytest.mark.parametrize("kind", ["photo_dark_rin", "system"])
def test_t05a_require_independent_source_and_measured_conditions(case, dark, kind):
    spectra = pair(dark, kind, 8)
    with pytest.raises(ValueError, match="rin_conditions"):
        replace(spectra.level0, rin_conditions=None)
    anonymous = replace(case.optical_input, source_id=None, source_revision=None)
    for trial in (None, anonymous):
        with pytest.raises(ValueError, match="OpticalInput|source_id"):
            ob.evaluate_receiver(
                replace(case, optical_input=trial),
                RX,
                expected=case.connection,
                measured_psd=spectra,
            )


@pytest.mark.parametrize("kind", ["photo_dark_rin", "system"])
def test_t05a_measured_spectrum_without_white_rin_value(case, dark, kind):
    rx = replace(RX, rin_db_per_hz=None)
    spectra = pair(dark, kind, 8, rx=rx)
    result = ob.receiver_noise_budget(
        case, rx, expected=case.connection, measured_psd=spectra
    )
    assert result.level0.rin_rms_a is None
    assert result.level0.measured_rms_a**2 == pytest.approx(8e-15, rel=1e-12, abs=0)
    with pytest.raises(ValueError, match="rin_db_per_hz"):
        ob.receiver_noise_budget(
            case, RX, expected=case.connection, measured_psd=spectra
        )


def test_t05a_signal_basis_uses_received_powers_and_background(case, table, dark):
    # Hold both total optical powers fixed while changing the split.
    trial = replace(
        case.optical_input, p0_w=P0 / 2, p1_w=1.5 * P0, background_power_w=P0 / 2
    )
    mixed = table.evaluate(trial)
    assert (mixed.level0, mixed.level1) == (case.level0, case.level1)
    s = pair(dark, "photo_dark_rin", 8)

    def at_signal(p):
        source = replace(
            p.rin_conditions,
            rin_reference="signal",
            signal_power_w=p.optical_power_w - P0 / 2,
            background_power_w=P0 / 2,
        )
        return replace(p, rin_conditions=source)

    pair_signal = ob.MeasuredPSD(level0=at_signal(s.level0), level1=at_signal(s.level1))
    opts = dict(expected=case.connection, measured_psd=pair_signal)
    ok = ob.evaluate_receiver(mixed, RX, rin_reference="signal", **opts)
    assert ok.noise_budget.level1.rin_rms_a is None
    with pytest.raises(ValueError, match="rin_reference"):
        ob.evaluate_receiver(mixed, RX, **opts)
    with pytest.raises(ValueError, match="background_power_w"):
        ob.evaluate_receiver(case, RX, rin_reference="signal", **opts)


def test_t05a_pd_rin_binds_band_and_source_but_not_tia(case, dark):
    spectra = pair(dark, "photo_dark_rin", 8)
    opts = dict(expected=case.connection, measured_psd=spectra)
    louder = replace(RX, input_current_noise_density_a_per_sqrt_hz=6e-12)
    result = ob.receiver_noise_budget(case, louder, **opts)
    assert result.level0.tia_rms_a == pytest.approx(6e-12 * sqrt(1e9), rel=1e-12, abs=0)
    assert result.level1.rin_rms_a is None
    with pytest.raises(ValueError, match="noise_bandwidth_hz"):
        ob.receiver_noise_budget(case, replace(RX, noise_bandwidth_hz=0.5e9), **opts)


@pytest.mark.parametrize("kind", ["dark", "photo_dark"])
def test_t05a_rin_free_psd_accepts_changed_source_and_recalculates_rin(
    case, dark, kind
):
    spectra = pair(dark, kind, 6)
    changed = replace(
        case, optical_input=replace(case.optical_input, source_id="laser-B")
    )
    rx = replace(RX, rin_db_per_hz=RX.rin_db_per_hz + 20)
    original = ob.receiver_noise_budget(
        case, RX, expected=case.connection, measured_psd=spectra
    )
    updated = ob.receiver_noise_budget(
        changed,
        rx,
        expected=case.connection,
        measured_psd=spectra,
        rin_reference="signal",
    )
    assert updated.level0.rin_rms_a == pytest.approx(
        10 * original.level0.rin_rms_a, rel=1e-12, abs=0
    )
    assert updated.level0.measured_rms_a == original.level0.measured_rms_a


@pytest.mark.parametrize(
    "change",
    [
        {"source_id": ""},
        {"source_revision": " "},
        {"rin_reference": "unknown"},
        {"noise_bandwidth_hz": 0},
        {"rin_db_per_hz": float("nan")},
        {"signal_power_w": 0},
        {"background_power_w": -1e-6},
    ],
)
def test_t05a_bad_rin_conditions(dark, change):
    conditions = pair(dark, "photo_dark_rin", 8).level0.rin_conditions
    with pytest.raises(ValueError, match=next(iter(change))):
        replace(conditions, **change)


def test_t01a_dark_and_illuminated_levels_are_distinct(case, dark):
    spectra = pair(dark, "photo_dark", 6)
    with pytest.raises(ValueError, match="level"):
        replace(spectra.level0, level="dark")
    with pytest.raises(ValueError, match="level"):
        replace(dark, level="P1")
    with pytest.raises(ValueError, match="level"):
        spectra.level0.require_match(case, case.level1, RX)
    with pytest.raises(ValueError, match="optical_power"):
        wrong = replace(spectra.level0, optical_power_w=P0 * (1 + 2e-12))
        wrong.require_match(case, case.level0, RX)
    # A single confirmed 0 W observation can replace both dark terms.
    for point in (case.level0, case.level1):
        dark.require_match(case, point, RX)


@pytest.mark.parametrize("offset", [0.2, 0.3])
def test_t01a_psd_power_error_is_bounded_by_quarter_oma(r07_table, dark, offset):
    levels = ob.nrz_levels_from_average_er(0.5e-3, 1e-12)
    case = r07_table.evaluate(levels)
    spectrum = replace(
        dark,
        components="photo_dark",
        dark_invariant=False,
        level="P0",
        optical_power_w=levels.p0_w + offset * levels.oma_w,
    )
    if offset < 0.25:
        spectrum.require_match(case, case.level0, RX)
    else:
        with pytest.raises(ValueError, match="optical_power_w"):
            spectrum.require_match(case, case.level0, RX)


def test_t05a_signal_power_cannot_use_the_other_endpoint(r07_table, dark):
    trial = ob.OpticalInput(
        source_plane="pd",
        purpose="tiny ER",
        source_id="laser-A",
        source_revision="v1",
        average_power_w=0.5e-3,
        er_db=1e-12,
    )
    case = r07_table.evaluate(trial)
    base = pair(dark, "photo_dark_rin", 8).level0
    wrong = replace(
        base,
        optical_power_w=trial.levels.p0_w,
        rin_conditions=replace(base.rin_conditions, signal_power_w=trial.levels.p1_w),
    )
    with pytest.raises(ValueError, match="signal_power_w"):
        wrong.require_match(case, case.level0, RX)


def test_t01a_rounded_pd_point_cannot_extend_psd_tolerance(r07_table, dark):
    levels = ob.nrz_levels_from_average_er(0.5e-3, 1e-12)
    case = r07_table.evaluate(levels)
    # The PD point and PSD each differ by 0.2 OMA from the previous value.
    step = 0.2 * levels.oma_w
    point = replace(case.level0, optical_power_w=levels.p0_w + step)
    rounded = replace(case, level0=point)
    spectrum = replace(
        dark,
        components="photo_dark",
        dark_invariant=False,
        level="P0",
        optical_power_w=point.optical_power_w + step,
    )
    with pytest.raises(ValueError, match="optical_power_w"):
        spectrum.require_match(rounded, point, RX)


def test_t05a_recorded_signal_plus_background_must_match_psd_at_tiny_er(
    r07_table, dark
):
    trial = ob.OpticalInput(
        source_plane="pd",
        purpose="tiny ER",
        source_id="laser-A",
        source_revision="v1",
        average_power_w=0.25e-3,
        er_db=1e-12,
        background_power_w=0.25e-3,
    )
    case = r07_table.evaluate(trial)
    base = pair(dark, "photo_dark_rin", 8).level0
    step = 0.2 * trial.levels.oma_w
    source = replace(
        base.rin_conditions,
        signal_power_w=trial.signal_levels.p0_w + step,
        background_power_w=trial.background_power_w + step,
    )
    wrong = replace(base, optical_power_w=trial.levels.p0_w, rin_conditions=source)
    with pytest.raises(ValueError, match="optical_power_w"):
        wrong.require_match(case, case.level0, RX)


@pytest.mark.parametrize(
    "change",
    [
        {"source_id": None},
        {"source_revision": None},
        {"source_id": " "},
        {"source_revision": 1},
    ],
)
def test_t05a_partial_or_invalid_expected_source(case, change):
    with pytest.raises(ValueError, match=next(iter(change))):
        replace(case.optical_input, **change)


def test_t05a_reject_inconsistent_psd_records(dark):
    measured = pair(dark, "photo_dark_rin", 8).level0
    with pytest.raises(ValueError, match="optical_power"):
        replace(
            measured,
            rin_conditions=replace(measured.rin_conditions, signal_power_w=2 * P0),
        )
    with pytest.raises(ValueError, match="bandwidth"):
        replace(measured, frequencies_hz=(0, 0.5e9))
    with pytest.raises(ValueError, match="rin_conditions"):
        replace(measured, components="photo_dark")
    with pytest.raises(ValueError, match="rin_conditions"):
        replace(dark, rin_conditions=measured.rin_conditions)
