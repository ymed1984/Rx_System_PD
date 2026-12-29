"""Single-tone RF response of a memoryless photodiode followed by one pole."""

from dataclasses import dataclass
from math import cos, isclose, log10, pi, sin

from scipy.integrate import quad
from scipy.optimize import brentq

from oma_ber._validation import require_positive
from oma_ber.bandwidth import _one_pole_gain, effective_bandwidth_hz
from oma_ber.photodiode import Photodiode
from oma_ber.saturation import differential_responsivity_a_per_w


@dataclass(frozen=True)
class RFResponse:
    """Fundamental peak current in A and average electrical powers in W.

    The linear reference uses the same frequency, modulation depth and load.
    Positive compression_db is the RF power deficit in dB from that reference.
    """

    peak_current_a: float
    output_power_w: float
    linear_output_power_w: float
    compression_db: float


def _tone_gain(
    average_power_w: float, modulation_depth: float, pd: Photodiode
) -> float:
    """Return the static fundamental divided by R0 * m * Pavg."""
    if pd.saturation_model == "linear" or average_power_w == 0:
        return 1.0

    # Integrate the cosine coefficient by parts. The weighted slope stays
    # well conditioned even when the AC current is tiny compared with DC.
    def integrand(theta: float) -> float:
        power_w = average_power_w * (1 + modulation_depth * cos(theta))
        slope = differential_responsivity_a_per_w(power_w, pd)
        return sin(theta) ** 2 * (slope / pd.responsivity_a_per_w)

    integral, _ = quad(integrand, 0.0, pi, epsabs=0.0, epsrel=1e-10)
    return min(1.0, 2 * integral / pi)


def rf_response(
    average_power_w: float,
    frequency_hz: float,
    modulation_depth: float,
    pd: Photodiode,
    *,
    load_ohm: float = 50.0,
) -> RFResponse:
    """Estimate the RF fundamental for P(t) = Pavg * (1 + m cos(2πft)).

    Use average optical input in W, positive frequency in Hz and 0 < m <= 1.
    Apply the one-pole gain at f after static conversion. All AC current is
    assumed to reach a resistive load in ohms. Compression is relative to
    the low-input extrapolation at f, with the limiting value 0 dB at 0 W.
    """
    require_positive(frequency_hz, "frequency_hz")
    require_positive(modulation_depth, "modulation_depth")
    if modulation_depth > 1:
        raise ValueError("modulation_depth must not exceed 1.")
    require_positive(load_ohm, "load_ohm")
    bandwidth_hz = effective_bandwidth_hz(average_power_w, pd)
    reference_hz = effective_bandwidth_hz(0.0, pd)
    reference_gain = _one_pole_gain(reference_hz, frequency_hz)
    gain = _one_pole_gain(bandwidth_hz, frequency_hz)
    relative_gain = _tone_gain(average_power_w, modulation_depth, pd) * (
        gain / reference_gain
    )
    linear_peak_a = (
        pd.responsivity_a_per_w * average_power_w * modulation_depth * reference_gain
    )
    peak_a = linear_peak_a * relative_gain
    return RFResponse(
        peak_current_a=peak_a,
        output_power_w=load_ohm * peak_a**2 / 2,
        linear_output_power_w=load_ohm * linear_peak_a**2 / 2,
        compression_db=-20 * log10(relative_gain) if relative_gain else float("inf"),
    )


def rf_1db_input_power_w(
    frequency_hz: float, modulation_depth: float, pd: Photodiode
) -> float | None:
    """Return average optical input in W for 1 dB of RF compression.

    Hold frequency (Hz) and modulation depth (0 < m <= 1) fixed. Return
    None if compression never reaches 1 dB within the bandwidth data or
    the PD is linear with fixed bandwidth. Optical ratings do not clip it.
    """

    def residual(power_w: float) -> float:
        return (
            rf_response(power_w, frequency_hz, modulation_depth, pd).compression_db - 1
        )

    # Both the static slope and the bandwidth are nonincreasing. At Pavg
    # = Pc, half the slope weights see at least 3 dB of loss, so the mean
    # gain is at most (1 + 10**(-3/20))/2, already below the 1 dB target.
    upper_w = pd.saturation_power_w if pd.saturation_model == "static_1db" else None
    if pd.bandwidth_curve:
        end_w = pd.bandwidth_curve[-1].average_power_w
        upper_w = end_w if upper_w is None else min(upper_w, end_w)
    if upper_w is None:
        residual(0.0)  # Validate even when the response is entirely linear.
        return None
    at_upper = residual(upper_w)
    if isclose(at_upper, 0.0, abs_tol=1e-12):
        return upper_w
    if at_upper < 0:
        return None
    # Solve in fractions of the bracket so the tolerance scales with power.
    return upper_w * brentq(lambda x: residual(x * upper_w), 0.0, 1.0)
