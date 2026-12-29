"""Scalar RMS noise calculations for photodiode receiver levels."""

from math import sqrt

from oma_ber._shot import Q_E as Q_E
from oma_ber._shot import shot_psd_a2_per_hz
from oma_ber._validation import require_non_negative, require_positive
from oma_ber.photodiode import Photodiode
from oma_ber.receiver import Receiver
from oma_ber.saturation import differential_responsivity_a_per_w
from oma_ber.units import rin_db_per_hz_to_linear


def shot_noise_rms_a(
    current_a: float, dark_current_a: float, bandwidth_hz: float
) -> float:
    """Calculate level-dependent shot noise RMS current in amperes (A).

    current_a and dark_current_a are currents in A. bandwidth_hz is the
    noise bandwidth in Hz.
    """
    require_non_negative(current_a, "current_a")
    require_non_negative(dark_current_a, "dark_current_a")
    require_positive(bandwidth_hz, "bandwidth_hz")

    return sqrt(shot_psd_a2_per_hz(current_a + dark_current_a) * bandwidth_hz)


def tia_noise_rms_a(
    input_noise_density_a_per_sqrt_hz: float,
    bandwidth_hz: float,
) -> float:
    """Calculate TIA input-referred RMS current noise in amperes (A).

    input_noise_density_a_per_sqrt_hz is in A/sqrt(Hz). bandwidth_hz is in Hz.
    """
    require_non_negative(
        input_noise_density_a_per_sqrt_hz, "input_noise_density_a_per_sqrt_hz"
    )
    require_positive(bandwidth_hz, "bandwidth_hz")

    return input_noise_density_a_per_sqrt_hz * sqrt(bandwidth_hz)


def rin_noise_rms_a(
    responsivity_a_per_w: float,
    optical_power_w: float,
    rin_db_per_hz: float | None,
    bandwidth_hz: float,
) -> float:
    """Calculate RIN RMS current noise in amperes (A).

    responsivity_a_per_w is in A/W, optical_power_w is in W,
    rin_db_per_hz is in dB/Hz when provided, and bandwidth_hz is in Hz.
    """
    require_positive(responsivity_a_per_w, "responsivity_a_per_w")
    require_non_negative(optical_power_w, "optical_power_w")
    require_positive(bandwidth_hz, "bandwidth_hz")
    if rin_db_per_hz is None:
        return 0.0

    rin_linear_per_hz = rin_db_per_hz_to_linear(rin_db_per_hz)
    return (
        responsivity_a_per_w * optical_power_w * sqrt(rin_linear_per_hz * bandwidth_hz)
    )


def _local_rin_rms_a(
    slope_a_per_w: float, optical_power_w: float, rx: Receiver
) -> float:
    """Convert optical fluctuations at the local DC slope [A/W] to A RMS."""
    if slope_a_per_w == 0.0:
        return 0.0
    return rin_noise_rms_a(
        slope_a_per_w, optical_power_w, rx.rin_db_per_hz, rx.noise_bandwidth_hz
    )


def total_noise_rms_a(
    optical_power_w: float,
    photocurrent_a: float,
    pd: Photodiode,
    rx: Receiver,
) -> float:
    """Calculate total RMS current noise in amperes (A).

    optical_power_w is the optical level in W and photocurrent_a is the
    corresponding signal current in A. The static approximation uses the
    compressed photocurrent for shot noise and local dI/dP for small RIN.
    """
    require_non_negative(photocurrent_a, "photocurrent_a")
    sigma_shot_a = shot_noise_rms_a(
        current_a=photocurrent_a,
        dark_current_a=pd.dark_current_a,
        bandwidth_hz=rx.noise_bandwidth_hz,
    )
    sigma_tia_a = tia_noise_rms_a(
        input_noise_density_a_per_sqrt_hz=rx.input_current_noise_density_a_per_sqrt_hz,
        bandwidth_hz=rx.noise_bandwidth_hz,
    )
    slope_a_per_w = differential_responsivity_a_per_w(optical_power_w, pd)
    sigma_rin_a = _local_rin_rms_a(slope_a_per_w, optical_power_w, rx)

    return sqrt(sigma_shot_a**2 + sigma_tia_a**2 + sigma_rin_a**2)
