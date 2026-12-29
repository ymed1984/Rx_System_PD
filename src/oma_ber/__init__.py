"""OMA-to-BER and photodiode receiver analysis tools."""

from oma_ber.bandwidth import effective_bandwidth_hz, nrz_bandwidth_gain
from oma_ber.ber import (
    ber_for_threshold,
    ber_from_gaussian_levels,
    ber_from_q,
    optimum_threshold,
    q_from_levels,
    qfunc,
)
from oma_ber.current_psd import CurrentPSD, MeasuredPSD
from oma_ber.dark_current import (
    DarkCurrentModel,
    DarkCurrentPoint,
    DarkGeometryFit,
    DarkSample,
    JunctionGeometry,
    fit_dark_geometry,
)
from oma_ber.dark_iv import DarkIVTable, TerminalDC
from oma_ber.link_budget import OpticalInput, pd_input_oma_dbm
from oma_ber.measured_pd import MeasuredPDProvider, TerminalSample
from oma_ber.modulation import (
    NRZLevels,
    nrz_levels_from_average_er,
    nrz_levels_from_oma_er,
    nrz_levels_from_p0_p1,
    nrz_levels_from_p1_er,
)
from oma_ber.noise import (
    Q_E,
    rin_noise_rms_a,
    shot_noise_rms_a,
    tia_noise_rms_a,
    total_noise_rms_a,
)
from oma_ber.oma_search import (
    SearchFailure,
    SearchInterval,
    SearchResult,
    receiver_oma_intervals_dbm,
)
from oma_ber.pd_characteristics import StaticPDProvider
from oma_ber.pd_range import (
    PDPointError,
    PDProvider,
    PDRange,
    PowerDomain,
    PowerInterval,
    RangedPDProvider,
)
from oma_ber.pd_types import (
    Acquisition,
    Connection,
    NRZDomainError,
    PDCase,
    PDLevel,
    PDResponse,
)
from oma_ber.photodiode import BandwidthPoint, Photodiode
from oma_ber.receiver import Receiver
from oma_ber.receiver_sweep import ReceiverPoint, receiver_sweep_oma
from oma_ber.rf import RFResponse, rf_1db_input_power_w, rf_response
from oma_ber.rx_analysis import (
    MeasuredNoiseTerms,
    NoiseBudget,
    NoiseTerms,
    ReceiverResult,
    evaluate_receiver,
    receiver_noise_budget,
)
from oma_ber.saturation import (
    differential_responsivity_a_per_w,
    input_power_margins_db,
    oma_power_limit_dbm,
    photocurrent_a,
    saturation_levels,
)
from oma_ber.sweep import (
    OMAInterval,
    calculate_ber_from_oma,
    oma_intervals_dbm,
    required_oma_dbm,
    sweep_oma,
)
from oma_ber.transport import (
    OperatingPoint,
    TransportConditions,
    TransportDomainError,
    TransportPD,
    operating_point,
)
from oma_ber.transport_calibration import TransportTargets, calibrate_transport_pd
from oma_ber.transport_fit import (
    TransportFit,
    TransportFitTrial,
    TransportResponse,
    TransportSample,
    fit_transport_pd,
)
from oma_ber.transport_provider import (
    TransportConvergenceError,
    TransportPDProvider,
    TransportPointError,
)
from oma_ber.transport_rf import (
    CompressionSearch,
    find_transport_1db,
    small_signal_compression_db,
    small_signal_response_a_per_w,
    transport_bandwidth_hz,
)
from oma_ber.units import (
    db_to_linear,
    dbm_to_watt,
    linear_to_db,
    rin_db_per_hz_to_linear,
    watt_to_dbm,
)

__all__ = [
    "Acquisition",
    "BandwidthPoint",
    "CompressionSearch",
    "Connection",
    "CurrentPSD",
    "DarkCurrentModel",
    "DarkCurrentPoint",
    "DarkGeometryFit",
    "DarkIVTable",
    "DarkSample",
    "JunctionGeometry",
    "MeasuredNoiseTerms",
    "MeasuredPDProvider",
    "MeasuredPSD",
    "NRZDomainError",
    "NRZLevels",
    "NoiseBudget",
    "NoiseTerms",
    "OMAInterval",
    "OperatingPoint",
    "OpticalInput",
    "PDCase",
    "PDLevel",
    "PDPointError",
    "PDProvider",
    "PDRange",
    "PDResponse",
    "Photodiode",
    "PowerDomain",
    "PowerInterval",
    "Q_E",
    "RFResponse",
    "RangedPDProvider",
    "Receiver",
    "ReceiverPoint",
    "ReceiverResult",
    "SearchFailure",
    "SearchInterval",
    "SearchResult",
    "StaticPDProvider",
    "TransportConditions",
    "TransportConvergenceError",
    "TransportDomainError",
    "TransportFit",
    "TransportFitTrial",
    "TerminalDC",
    "TerminalSample",
    "TransportPD",
    "TransportPDProvider",
    "TransportPointError",
    "TransportResponse",
    "TransportSample",
    "TransportTargets",
    "ber_for_threshold",
    "ber_from_gaussian_levels",
    "ber_from_q",
    "calculate_ber_from_oma",
    "calibrate_transport_pd",
    "db_to_linear",
    "dbm_to_watt",
    "differential_responsivity_a_per_w",
    "effective_bandwidth_hz",
    "evaluate_receiver",
    "find_transport_1db",
    "fit_dark_geometry",
    "fit_transport_pd",
    "input_power_margins_db",
    "linear_to_db",
    "nrz_bandwidth_gain",
    "nrz_levels_from_average_er",
    "nrz_levels_from_oma_er",
    "nrz_levels_from_p0_p1",
    "nrz_levels_from_p1_er",
    "oma_intervals_dbm",
    "oma_power_limit_dbm",
    "operating_point",
    "optimum_threshold",
    "pd_input_oma_dbm",
    "photocurrent_a",
    "q_from_levels",
    "qfunc",
    "receiver_noise_budget",
    "receiver_oma_intervals_dbm",
    "receiver_sweep_oma",
    "rf_1db_input_power_w",
    "rf_response",
    "rin_noise_rms_a",
    "rin_db_per_hz_to_linear",
    "required_oma_dbm",
    "saturation_levels",
    "shot_noise_rms_a",
    "small_signal_compression_db",
    "small_signal_response_a_per_w",
    "sweep_oma",
    "tia_noise_rms_a",
    "total_noise_rms_a",
    "transport_bandwidth_hz",
    "watt_to_dbm",
]
