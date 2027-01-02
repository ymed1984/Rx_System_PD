"""Shared synthetic transport and terminal-table fixtures."""

import pytest

from oma_ber import (
    Acquisition,
    Connection,
    MeasuredPDProvider,
    TerminalSample,
    TransportConditions,
    TransportPD,
    TransportTargets,
    dbm_to_watt,
    nrz_levels_from_oma_er,
)


@pytest.fixture
def transport_conditions() -> TransportConditions:
    return TransportConditions(
        wavelength_m=1550e-9,
        bias_v=1.5,
        dark_current_a=0,
        built_in_voltage_v=0.5,
        field_distance_m=400e-9,
        dc_path_resistance_ohm=10,
        series_resistance_ohm=10,
        load_ohm=50,
        total_capacitance_f=20e-15,
        mobility_m2_per_v_s=0.04,
        saturation_velocity_m_per_s=60e3,
        velocity_exponent=1,
    )


@pytest.fixture
def transport_targets() -> TransportTargets:
    return TransportTargets(
        responsivity_a_per_w=0.9, bandwidth_3db_hz=80e9, dc_1db_input_power_w=1e-3
    )


@pytest.fixture
def transport_pd(transport_conditions: TransportConditions) -> TransportPD:
    # Synthetic A, supplied directly to keep forward tests independent of inversion.
    return TransportPD(
        conditions=transport_conditions,
        extraction_length_m=75.54090876586623e-9,
        loss_rate_per_s=1 / 8e-12,
        generation_responsivity_a_per_w=1.084130965116799,
        screening_v_per_c=2.734216177550399e15,
    )


@pytest.fixture
def acquisition() -> Acquisition:
    """One synthetic table at explicitly declared terminal conditions."""
    return Acquisition(
        device_id="A",
        source="synthetic",
        role="calibration",
        connection=Connection(
            optical_plane="PD input",
            electrical_plane="load current",
            circuit_id="20fF",
            bias_v=1.5,
            dc_path_resistance_ohm=10,
            series_resistance_ohm=10,
            load_ohm=50,
            temperature_k=300,
            wavelength_m=1550e-9,
        ),
    )


@pytest.fixture
def r07_table(acquisition: Acquisition) -> MeasuredPDProvider:
    """R07/R10 table at ER 6 dB with linear DC [1 A/W] and a null at −10 dBm."""

    def average_w(oma_dbm: float) -> float:
        return nrz_levels_from_oma_er(dbm_to_watt(oma_dbm), 6).pavg_w

    return MeasuredPDProvider(
        acquisition=acquisition,
        dc_kind="terminal_fixed_dark",
        rf_kind="loaded_absolute",
        frequencies_hz=(50e9,),
        samples=tuple(
            TerminalSample(
                optical_power_w=w,
                total_current_a=w,
                dc_slope_a_per_w=1.0,
                response_a_per_w=(h,),
            )
            for w, h in (
                (0, 0.8 + 0j),
                (average_w(-11), 0.8 + 0j),
                (average_w(-10), 0j),
                (average_w(-9), 0.8 + 0j),
                (1e-3, 0.8 + 0j),
            )
        ),
    )
