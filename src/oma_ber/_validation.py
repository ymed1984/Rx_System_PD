"""Shared input checks for the receiver model."""

from math import isfinite
from numbers import Real

import numpy as np


def require_finite(value: float | np.ndarray, name: str) -> None:
    """Reject NaN and infinities in a scalar or array, preserving its units."""
    finite = isfinite(value) if np.isscalar(value) else np.isfinite(value).all()
    if not finite:
        raise ValueError(f"{name} must be finite.")


def require_scalar(value: float, name: str) -> None:
    """Reject missing, non-real or non-finite values for a scalar quantity."""
    if not isinstance(value, Real) or isinstance(value, bool):
        raise ValueError(f"{name} must be a real scalar.")
    if not isfinite(value):
        raise ValueError(f"{name} must be finite.")


def require_positive(value: float, name: str) -> None:
    """Require a finite scalar greater than zero in its original units."""
    require_scalar(value, name)
    if value <= 0:
        raise ValueError(f"{name} must be positive.")


def require_non_negative(value: float, name: str) -> None:
    """Require a finite scalar of zero or more in its original units."""
    require_scalar(value, name)
    if value < 0:
        raise ValueError(f"{name} must be non-negative.")
