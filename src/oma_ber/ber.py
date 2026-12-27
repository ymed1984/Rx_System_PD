"""Gaussian-level BER calculations for receiver current levels."""

from math import log, sqrt

import numpy as np
from scipy.optimize import brentq
from scipy.special import erfc

from oma_ber._validation import require_finite, require_non_negative, require_positive


def _validate_ordered_levels(mu0_a: float, mu1_a: float) -> None:
    require_finite(mu0_a, "mu0_a")
    require_finite(mu1_a, "mu1_a")
    if mu1_a <= mu0_a:
        msg = "mu1_a must be larger than mu0_a."
        raise ValueError(msg)


def _validate_positive_noise(sigma0_a: float, sigma1_a: float) -> None:
    require_positive(sigma0_a, "sigma0_a")
    require_positive(sigma1_a, "sigma1_a")


def qfunc(x: float | np.ndarray) -> float | np.ndarray:
    """Calculate the Gaussian Q function for a scalar or array argument."""
    require_finite(x, "x")
    result = 0.5 * erfc(np.asarray(x) / sqrt(2))
    if np.isscalar(x):
        return float(result)
    return result


def ber_for_threshold(
    mu0_a: float,
    mu1_a: float,
    sigma0_a: float,
    sigma1_a: float,
    threshold_a: float,
) -> float:
    """Calculate BER for Gaussian current levels and a threshold in amperes (A).

    For transmitted 0, an error is current above threshold_a:
    Q((threshold_a - mu0_a) / sigma0_a). For transmitted 1, an error is
    current below threshold_a: Q((mu1_a - threshold_a) / sigma1_a).
    """
    _validate_ordered_levels(mu0_a, mu1_a)
    _validate_positive_noise(sigma0_a, sigma1_a)
    require_finite(threshold_a, "threshold_a")

    p_error_0 = qfunc((threshold_a - mu0_a) / sigma0_a)
    p_error_1 = qfunc((mu1_a - threshold_a) / sigma1_a)

    return 0.5 * (p_error_0 + p_error_1)


def optimum_threshold(mu0_a: float, mu1_a: float, sigma0_a: float, sigma1_a: float) -> float:
    """Minimize equal-prior BER for a single threshold in [mu0_a, mu1_a] (A).

    Solve for equal Gaussian densities in a dimensionless interval so that
    the solver tolerance is independent of the current scale. If the densities
    do not cross between the means, the minimum is at a boundary.
    """
    _validate_ordered_levels(mu0_a, mu1_a)
    _validate_positive_noise(sigma0_a, sigma1_a)

    if sigma0_a == sigma1_a:
        return (mu0_a + mu1_a) / 2

    delta_a = mu1_a - mu0_a
    log_sigma_ratio = log(sigma1_a) - log(sigma0_a)

    def log_density_ratio(fraction: float) -> float:
        # log(pdf1 / pdf0) increases on [0, 1] and has the sign of dBER/dthreshold.
        z0 = fraction * delta_a / sigma0_a
        z1 = (1.0 - fraction) * delta_a / sigma1_a
        return 0.5 * (z0 - z1) * (z0 + z1) - log_sigma_ratio

    if log_density_ratio(0.0) >= 0:
        return mu0_a
    if log_density_ratio(1.0) <= 0:
        return mu1_a

    fraction = brentq(log_density_ratio, 0.0, 1.0, xtol=np.finfo(float).eps)
    return mu0_a + fraction * delta_a


def q_from_levels(mu0_a: float, mu1_a: float, sigma0_a: float, sigma1_a: float) -> float:
    """Calculate the receiver Q estimate from current levels and RMS noise in A."""
    _validate_ordered_levels(mu0_a, mu1_a)
    _validate_positive_noise(sigma0_a, sigma1_a)

    return (mu1_a - mu0_a) / (sigma1_a + sigma0_a)


def ber_from_q(q_rx: float) -> float:
    """Calculate the approximate BER from a receiver Q estimate."""
    require_non_negative(q_rx, "q_rx")
    return float(0.5 * erfc(q_rx / sqrt(2)))


def ber_from_gaussian_levels(
    mu0_a: float,
    mu1_a: float,
    sigma0_a: float,
    sigma1_a: float,
    optimize_threshold: bool = True,
) -> dict[str, float]:
    """Calculate BER summary values for Gaussian current levels in amperes (A)."""
    _validate_ordered_levels(mu0_a, mu1_a)
    _validate_positive_noise(sigma0_a, sigma1_a)

    threshold_a = (
        optimum_threshold(mu0_a, mu1_a, sigma0_a, sigma1_a)
        if optimize_threshold
        else (mu0_a + mu1_a) / 2
    )
    q_rx = q_from_levels(mu0_a, mu1_a, sigma0_a, sigma1_a)

    return {
        "mu0_a": mu0_a,
        "mu1_a": mu1_a,
        "sigma0_a": sigma0_a,
        "sigma1_a": sigma1_a,
        "threshold_a": threshold_a,
        "q_rx": q_rx,
        "ber": ber_for_threshold(mu0_a, mu1_a, sigma0_a, sigma1_a, threshold_a),
        "ber_from_q": ber_from_q(q_rx),
    }
