"""Layer 2 of T01–T04. No receiver, decision or BER inputs."""

from dataclasses import FrozenInstanceError, replace
from importlib import import_module
from math import inf, nan, sqrt
from pathlib import Path

import pytest

import oma_ber as ob

CONNECTION = ob.Connection(
    optical_plane="PD input",
    electrical_plane="load current",
    circuit_id="fixed-80GHz",
    bias_v=1.5,
    dc_path_resistance_ohm=10,
    series_resistance_ohm=10,
    load_ohm=50,
    temperature_k=300.0,
    wavelength_m=1550e-9,
)
PD = ob.Photodiode(
    responsivity_a_per_w=0.9,
    dark_current_a=1e-9,
    bandwidth_3db_hz=80e9,
    saturation_model="static_1db",
    saturation_power_w=1e-3,
)
PROVIDER = ob.StaticPDProvider(PD, connection=CONNECTION)
LEVELS = ob.nrz_levels_from_oma_er(ob.dbm_to_watt(-8.0), 6.0)


def test_example_11_terminal_values_match_t00_before_signal_filtering() -> None:
    case = PROVIDER.evaluate(LEVELS, frequency_hz=50e9)
    assert case.levels is LEVELS and case.connection == CONNECTION
    assert case.response.method == "one_pole"
    assert case.response.applied_poles == ("loaded_pd",)
    assert case.response.bandwidth_3db_hz == 80e9
    assert case.response.signal_gain == pytest.approx(0.8479983040051, rel=1e-12)
    assert case.delta_i_a == pytest.approx(141.5626408915e-6, rel=1e-9, abs=0)
    assert case.modulation_compression_db == pytest.approx(0.0658770702139, rel=1e-9)
    assert case.static_p1_margin_db == pytest.approx(6.743724225082, rel=1e-9)
    assert case.average_rating_margin_db is case.level1_rating_margin_db is None
    for point, current, slope, psd in (
        (case.level0, 47.83119408845e-6, 0.8990128879548, 1.532680430897e-23),
        (case.level1, 189.3938349799e-6, 0.8845650230518, 6.068847540570e-23),
    ):
        assert point == PROVIDER.evaluate_dc(point.optical_power_w)
        assert point.photocurrent_a == pytest.approx(current, rel=1e-9, abs=0)
        assert point.total_current_a == pytest.approx(current + 1e-9, rel=1e-9, abs=0)
        assert point.differential_responsivity_a_per_w == pytest.approx(slope, rel=1e-9)
        assert point.photo_shot_psd_a2_per_hz == pytest.approx(psd, rel=1e-9, abs=0)
        assert point.dark_shot_psd_a2_per_hz == pytest.approx(
            3.204353268e-28, rel=1e-12, abs=0
        )


def test_fixed_dark_current_and_one_sided_psd() -> None:
    dark = PROVIDER.evaluate_dc(0.0)
    assert dark.photocurrent_a == dark.photo_shot_psd_a2_per_hz == 0
    assert dark.total_current_a == dark.dark_current_a == 1e-9
    assert dark.differential_responsivity_a_per_w == 0.9
    assert dark.noise_model == "independent_white_shot_one_sided_pd_current"
    for bandwidth_hz, rms_a in ((25e9, 2.830350361704e-9), (50e9, 4.00271986779e-9)):
        # Only the test integrates the PSD. The provider has no noise bandwidth.
        assert sqrt(dark.dark_shot_psd_a2_per_hz * bandwidth_hz) == pytest.approx(
            rms_a, rel=1e-9, abs=0
        )
    higher = ob.StaticPDProvider(replace(PD, dark_current_a=4e-9), CONNECTION)
    for power in (0.0, LEVELS.p0_w, LEVELS.p1_w):
        a, b = PROVIDER.evaluate_dc(power), higher.evaluate_dc(power)
        assert b.photocurrent_a == a.photocurrent_a
        assert b.photo_shot_psd_a2_per_hz == a.photo_shot_psd_a2_per_hz
        assert b.dark_shot_psd_a2_per_hz == 4 * a.dark_shot_psd_a2_per_hz
        for point in (a, b):
            psd = point.photo_shot_psd_a2_per_hz + point.dark_shot_psd_a2_per_hz
            for bandwidth_hz in (25e9, 50e9):
                legacy = ob.shot_noise_rms_a(
                    point.photocurrent_a, point.dark_current_a, bandwidth_hz
                )
                assert sqrt(psd * bandwidth_hz) == pytest.approx(
                    legacy, rel=1e-12, abs=0
                )
    with pytest.raises(FrozenInstanceError):
        dark.dark_current_a = 0.0
    with pytest.raises(ValueError, match="photocurrent_a"):
        replace(dark, photocurrent_a=1e-3)


def test_true_optical_input_and_independent_margins() -> None:
    trial = ob.OpticalInput(
        source_plane="tx",
        purpose="overload",
        oma_w=ob.dbm_to_watt(2.0),
        er_db=6.0,
        losses_db=(3.0,),
    )
    rated = replace(PD, max_level1_power_w=1.2e-3, max_average_power_w=0.70e-3)
    case = ob.StaticPDProvider(rated, CONNECTION).evaluate(trial)
    assert case.optical_input == trial
    assert case.levels.er_db == 6.0
    assert case.level1_rating_margin_db > 0
    assert case.average_rating_margin_db == pytest.approx(0.231776644777, rel=1e-9)
    assert case.static_p1_margin_db == pytest.approx(-0.256275774918, rel=1e-9)
    assert case.modulation_compression_db == pytest.approx(1.485814390869, rel=1e-9)
    assert case.delta_i_a == PROVIDER.evaluate(trial.levels).delta_i_a
    with pytest.raises(ValueError, match="optical_input"):
        replace(case, optical_input=replace(trial, losses_db=()))

    pc = PROVIDER.evaluate(ob.nrz_levels_from_p1_er(1e-3, 6.0))
    legacy = ob.saturation_levels(6.0, PD)
    assert legacy is not None
    assert pc.levels.p0_w == pytest.approx(legacy.p0_w, rel=1e-12, abs=0)
    assert pc.levels.p1_w == pytest.approx(legacy.p1_w, rel=1e-12, abs=0)
    assert pc.static_p1_margin_db == 0
    assert pc.levels.oma_w == pytest.approx(0.748811356849e-3, rel=1e-9, abs=0)
    assert pc.equivalent_oma_w == pytest.approx(0.642089337159e-3, rel=1e-9, abs=0)
    assert pc.photocurrent_ratio_linear == pytest.approx(0.802125844 / 0.224245441)


def test_external_levels_roundoff_and_contradictions() -> None:
    PROVIDER.evaluate(replace(LEVELS, pavg_w=LEVELS.pavg_w * (1 + 5e-13)))
    for bad in (
        ob.NRZLevels(0, 0, 1, 1, 1, 6),
        replace(LEVELS, pavg_w=LEVELS.pavg_w * (1 + 2e-12)),
        replace(LEVELS, oma_w=LEVELS.oma_w * 0.9),
        replace(LEVELS, er_linear=2),
        replace(LEVELS, er_db=5),
        replace(LEVELS, p0_w=nan),
        replace(LEVELS, p1_w=LEVELS.p0_w),
    ):
        with pytest.raises(ValueError):
            PROVIDER.evaluate(bad)
    tiny = ob.nrz_levels_from_oma_er(1e-15, 1e-14)
    linear = ob.StaticPDProvider(replace(PD, saturation_model="linear"), CONNECTION)
    case = linear.evaluate(tiny)
    assert case.delta_i_a == 0.9 * 1e-15
    assert case.static_p1_margin_db is None
    assert case.modulation_compression_db == 0
    with pytest.raises(ValueError, match="oma_w"):
        linear.evaluate(replace(tiny, oma_w=1.05e-15))
    with pytest.raises(ValueError, match="pavg_w"):
        linear.evaluate(replace(tiny, pavg_w=tiny.p1_w))
    with pytest.raises(ValueError, match="level0"):
        replace(case, level0=case.level1)


def test_deep_compression_preserves_a_positive_swing() -> None:
    provider = ob.StaticPDProvider(replace(PD, saturation_power_w=1e-17), CONNECTION)
    case = provider.evaluate(ob.nrz_levels_from_oma_er(1e-4, 6.0))
    assert case.level0.photocurrent_a == case.level1.photocurrent_a
    assert case.delta_i_a > 0


@pytest.mark.parametrize(
    "field,value",
    [
        ("optical_plane", " "),
        ("electrical_plane", None),
        ("circuit_id", ""),
        ("bias_v", None),
        ("dc_path_resistance_ohm", 9),
        ("series_resistance_ohm", -1),
        ("load_ohm", None),
        ("load_ohm", 0),
        ("temperature_k", nan),
        ("wavelength_m", inf),
    ],
)
def test_missing_and_invalid_connection_fields(field: str, value: object) -> None:
    with pytest.raises(ValueError, match=field):
        replace(CONNECTION, **{field: value})


def test_manual_linear_terminal_data_matches_provider() -> None:
    # At 1 A/W the dark-subtracted currents in A equal the powers in W.
    levels = ob.nrz_levels_from_p0_p1(1e-4, 2e-4)
    manual = ob.PDCase(
        levels=levels,
        level0=ob.PDLevel(
            optical_power_w=1e-4,
            photocurrent_a=1e-4,
            dark_current_a=1e-9,
            differential_responsivity_a_per_w=1.0,
            connection=CONNECTION,
        ),
        level1=ob.PDLevel(
            optical_power_w=2e-4,
            photocurrent_a=2e-4,
            dark_current_a=1e-9,
            differential_responsivity_a_per_w=1.0,
            connection=CONNECTION,
        ),
        response=ob.PDResponse(
            average_power_w=levels.pavg_w,
            frequency_hz=50e9,
            bandwidth_3db_hz=80e9,
            connection=CONNECTION,
        ),
        delta_i_a=1e-4,
        reference_responsivity_a_per_w=1.0,
        source="manual",
    )
    provider = ob.StaticPDProvider(ob.Photodiode(1.0, 1e-9, 80e9), CONNECTION)
    case = provider.evaluate(levels, frequency_hz=50e9)
    assert manual == replace(case, source="manual")
    assert manual.response.signal_gain == case.response.signal_gain
    assert (
        manual.level1.photo_shot_psd_a2_per_hz == case.level1.photo_shot_psd_a2_per_hz
    )


def test_connection_and_operating_points_cannot_be_mixed() -> None:
    with pytest.raises(ValueError, match="connection"):
        ob.StaticPDProvider(PD, None)
    with pytest.raises(ValueError, match="bias_v"):
        ob.StaticPDProvider(replace(PD, bias_v=1.8), CONNECTION)
    case = PROVIDER.evaluate(LEVELS, frequency_hz=50e9)
    CONNECTION.require_match(case.connection)
    for field, value in (
        ("load_ohm", 75),
        ("optical_plane", "tx"),
        ("electrical_plane", "junction"),
        ("circuit_id", "other"),
        ("bias_v", 1.6),
        ("dc_path_resistance_ohm", 60),
        ("series_resistance_ohm", 5),
        ("temperature_k", 310),
        ("wavelength_m", 1310e-9),
    ):
        other = replace(CONNECTION, **{field: value})
        with pytest.raises(ValueError, match=field):
            replace(case, response=replace(case.response, connection=other))
        with pytest.raises(ValueError, match=field):
            replace(case, level1=replace(case.level1, connection=other))
    with pytest.raises(ValueError, match="average_power_w"):
        replace(case, response=replace(case.response, average_power_w=LEVELS.p1_w))
    with pytest.raises(ValueError, match="dark_current_a"):
        replace(case, level1=replace(case.level1, dark_current_a=0))
    with pytest.raises(ValueError, match="delta_i_a"):
        replace(case, delta_i_a=case.delta_i_a * 0.5)


def test_zero_hz_and_skipped_bandwidth_are_distinct() -> None:
    skipped = PROVIDER.evaluate(LEVELS, frequency_hz=None)
    dc = PROVIDER.evaluate(LEVELS, frequency_hz=0.0)
    assert skipped.response.signal_gain == dc.response.signal_gain == 1
    assert skipped.response.method == "none" and skipped.response.applied_poles == ()
    assert skipped.response.bandwidth_3db_hz == dc.response.bandwidth_3db_hz == 80e9
    assert dc.response.frequency_hz == 0 and dc.response.applied_poles == ("loaded_pd",)
    no_bw = ob.StaticPDProvider(replace(PD, bandwidth_3db_hz=None), CONNECTION)
    assert no_bw.evaluate(LEVELS).response.bandwidth_3db_hz is None
    with pytest.raises(ValueError, match="bandwidth_3db_hz"):
        no_bw.evaluate(LEVELS, frequency_hz=0)
    for bad in (-1.0, nan, inf):
        with pytest.raises(ValueError, match="frequency_hz"):
            PROVIDER.evaluate(LEVELS, frequency_hz=bad)
        with pytest.raises(ValueError, match="optical_power_w"):
            PROVIDER.evaluate_dc(bad)
    with pytest.raises(ValueError, match="optical_power_w"):
        PROVIDER.evaluate_dc(None)


def test_bandwidth_curve_is_only_used_for_the_requested_signal() -> None:
    pd = replace(
        PD,
        bandwidth_curve=(
            ob.BandwidthPoint(50e-6, 60e9),
            ob.BandwidthPoint(100e-6, 20e9),
        ),
    )
    provider = ob.StaticPDProvider(pd, CONNECTION)
    for avg, bw in ((25e-6, 70e9), (50e-6, 60e9), (75e-6, 40e9), (100e-6, 20e9)):
        levels = ob.nrz_levels_from_average_er(avg, 6.0)
        case = provider.evaluate(levels, frequency_hz=50e9)
        assert case.response.has_bandwidth_curve
        assert case.response.average_power_w == avg
        assert case.response.bandwidth_3db_hz == pytest.approx(bw)
        assert case.response.signal_gain == pytest.approx(
            1 / sqrt(1 + (50e9 / bw) ** 2)
        )
    outside = ob.nrz_levels_from_average_er(101e-6, 6.0)
    skipped = provider.evaluate(outside).response
    assert skipped.has_bandwidth_curve and skipped.bandwidth_3db_hz is None
    with pytest.raises(ValueError, match="bandwidth_3db_hz"):
        replace(skipped, bandwidth_3db_hz=80e9)
    with pytest.raises(ValueError, match="exceeds.*bandwidth_curve"):
        provider.evaluate(outside, frequency_hz=0.0)


def test_example_14(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    example = import_module("examples.14_pd_characteristics")
    assert capsys.readouterr().out == ""
    example.main()
    output = capsys.readouterr().out
    assert "3.204353268e-28 A²/Hz" in output
    assert "入射 OMA 0.748811 mW" in output
    assert "換算 OMA 0.642089 mW" in output
    assert "静的点まで -0.256276 dB" in output
