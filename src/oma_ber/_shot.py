"""Independent, one-sided white shot noise at the current source."""

Q_E = 1.602176634e-19  # C


def shot_psd_a2_per_hz(current_a: float) -> float:
    """Return the ideal one-sided PSD [A²/Hz] for a validated current [A]."""
    return 2 * Q_E * current_a
