"""Simplified one-pole PD signal response for NRZ and RF analysis."""

from math import hypot, isclose

from oma_ber._validation import require_non_negative, require_positive
from oma_ber.photodiode import Photodiode


def effective_bandwidth_hz(average_power_w: float, pd: Photodiode) -> float:
    """Interpolate PD 3 dB bandwidth in Hz at average optical input in W.

    The low-power bandwidth is the 0 W anchor. Interpolate in W and Hz.
    An empty curve gives a fixed bandwidth. Never extrapolate a measured
    curve above its last power.
    """
    require_non_negative(average_power_w, "average_power_w")
    left_hz = pd.bandwidth_3db_hz
    if left_hz is None:
        raise ValueError("PD signal response requires bandwidth_3db_hz.")
    if not pd.bandwidth_curve:
        return left_hz

    left_w = 0.0
    for point in pd.bandwidth_curve:
        right_w, right_hz = point.average_power_w, point.bandwidth_3db_hz
        if average_power_w <= right_w:
            # Evaluate from the lower bandwidth to avoid cancellation near a steep drop.
            fraction = (right_w - average_power_w) / (right_w - left_w)
            return right_hz + fraction * (left_hz - right_hz)
        left_w, left_hz = right_w, right_hz

    # Permit a round trip through dBm at the last calibration point.
    if isclose(average_power_w, left_w, rel_tol=1e-12):
        return left_hz
    raise ValueError(
        f"average_power_w={average_power_w:g} W exceeds the bandwidth_curve "
        f"range ending at {left_w:g} W."
    )


def _one_pole_gain(bandwidth_3db_hz: float, frequency_hz: float) -> float:
    """Return current amplitude gain at a frequency in Hz."""
    return bandwidth_3db_hz / hypot(bandwidth_3db_hz, frequency_hz)


def nrz_bandwidth_gain(bandwidth_3db_hz: float, symbol_rate_baud: float) -> float:
    """Return one-pole current amplitude gain at half the NRZ baud rate.

    bandwidth_3db_hz is in Hz and symbol_rate_baud is in symbols/s.
    This single-frequency approximation does not simulate an eye diagram.
    """
    require_positive(bandwidth_3db_hz, "bandwidth_3db_hz")
    require_positive(symbol_rate_baud, "symbol_rate_baud")
    return _one_pole_gain(bandwidth_3db_hz, symbol_rate_baud / 2)
