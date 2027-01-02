"""Weighted multipoint PIN calibration from DC and absolute complex RF data."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from math import exp, isfinite, log, sqrt
from numbers import Complex

import numpy as np
from scipy.constants import c, elementary_charge, h
from scipy.optimize import least_squares

from oma_ber._validation import require_non_negative, require_positive
from oma_ber.transport import TransportPD, operating_point
from oma_ber.transport_rf import small_signal_response_a_per_w


@dataclass(frozen=True, kw_only=True)
class TransportResponse:
    """Absolute current response and independent component uncertainties in A/W."""

    frequency_hz: float
    response_a_per_w: complex
    sigma_real_a_per_w: float
    sigma_imag_a_per_w: float

    def __post_init__(self) -> None:
        require_positive(self.frequency_hz, "frequency_hz")
        z = self.response_a_per_w
        if not isinstance(z, Complex) or not (isfinite(z.real) and isfinite(z.imag)):
            raise ValueError("response_a_per_w must have finite components [A/W].")
        require_positive(self.sigma_real_a_per_w, "sigma_real_a_per_w")
        require_positive(self.sigma_imag_a_per_w, "sigma_imag_a_per_w")


@dataclass(frozen=True, kw_only=True)
class TransportSample:
    """One bias [V] and power [W], with one dark-subtracted DC current [A].

    sigma_current_a is the standard uncertainty in A. Group the frequency
    sweep here so that each DC observation enters the objective only once.
    """

    bias_v: float
    average_power_w: float
    photocurrent_a: float
    sigma_current_a: float
    responses: tuple[TransportResponse, ...]

    def __post_init__(self) -> None:
        require_positive(self.bias_v, "bias_v")
        require_non_negative(self.average_power_w, "average_power_w")
        require_non_negative(self.photocurrent_a, "photocurrent_a")
        require_positive(self.sigma_current_a, "sigma_current_a")
        if (
            not isinstance(self.responses, tuple)
            or not self.responses
            or not all(isinstance(r, TransportResponse) for r in self.responses)
        ):
            raise ValueError("responses must be a nonempty tuple of TransportResponse.")
        if len({r.frequency_hz for r in self.responses}) != len(self.responses):
            raise ValueError("Each frequency_hz must occur once per sample.")


_PARAMETERS = (
    "extraction_length_m",
    "loss_rate_per_s",
    "generation_responsivity_a_per_w",
    "screening_v_per_c",
)


@dataclass(frozen=True)
class TransportFitTrial:
    """One optimization attempt, in input order. Failed attempts have no PD."""

    pd: TransportPD | None
    weighted_rms: float | None
    message: str


@dataclass(frozen=True)
class TransportFit:
    """Best converged PD and dimensionless local sensitivity diagnostics.

    The PD retains the initial reference bias in V. The singular values
    describe standardized residuals vs. log parameters in parameter_names.
    Inspect rank and the individual trials before interpreting the estimates.
    """

    pd: TransportPD
    parameter_names: tuple[str, ...]
    weighted_rms: float
    singular_values: tuple[float, ...]
    rank: int
    trials: tuple[TransportFitTrial, ...]


def _residuals(pd: TransportPD, samples: Sequence[TransportSample]) -> np.ndarray:
    """Return dimensionless residuals ordered by sample, DC, then RF pairs."""
    values = []
    for sample in samples:
        device = replace(pd, conditions=replace(pd.conditions, bias_v=sample.bias_v))
        point = operating_point(sample.average_power_w, device)
        values.append(
            (point.photocurrent_a - sample.photocurrent_a) / sample.sigma_current_a
        )
        for r in sample.responses:
            error = (
                small_signal_response_a_per_w(r.frequency_hz, point, device)
                - r.response_a_per_w
            )
            values.extend(
                (error.real / r.sigma_real_a_per_w, error.imag / r.sigma_imag_a_per_w)
            )
    return np.asarray(values)


def fit_transport_pd(
    samples: Sequence[TransportSample],
    initial_pds: Sequence[TransportPD],
    *,
    fit_parameters: tuple[str, ...] = _PARAMETERS,
    max_nfev: int | None = None,
) -> TransportFit:
    """Fit shared PIN parameters to DC [A] and complex response [A/W] vs W and V.

    This numerical API cannot verify the source or split of detached samples.
    Use TransportCalibration for parent-linked, registered runs.

    Each starting PD must share geometry, circuit, velocity law, reference
    conditions and fixed parameters. Only bias_v varies between samples.
    Select any positive subset of extraction_length_m, loss_rate_per_s,
    generation_responsivity_a_per_w and screening_v_per_c. Omit a name to
    fix that value (including zero loss or screening). No calibration
    targets or derived bandwidths enter the least-squares objective.

    max_nfev limits evaluations per start. A domain failure stops that
    attempt. Raise RuntimeError if no start converges. Rank deficiency is
    reported even when the optimizer converges.
    """
    if not samples or not all(isinstance(s, TransportSample) for s in samples):
        raise ValueError("samples must contain TransportSample values.")
    if len({(s.bias_v, s.average_power_w) for s in samples}) != len(samples):
        raise ValueError("Group each (bias_v, average_power_w) in one sample.")
    if not initial_pds or not all(isinstance(pd, TransportPD) for pd in initial_pds):
        raise ValueError("initial_pds must contain TransportPD values.")
    if (
        not fit_parameters
        or len(set(fit_parameters)) != len(fit_parameters)
        or not set(fit_parameters) <= set(_PARAMETERS)
    ):
        raise ValueError(
            f"fit_parameters must be a nonempty unique subset of {_PARAMETERS}."
        )
    if max_nfev is not None and (not isinstance(max_nfev, int) or max_nfev < 1):
        raise ValueError("max_nfev must be a positive integer.")

    base = initial_pds[0]
    if base.conditions.dark_current_a is None:
        raise ValueError("Fit transport with fixed dark_current_a [A] before coupling.")
    fixed = set(_PARAMETERS) - set(fit_parameters)
    for initial in initial_pds:
        if initial.conditions != base.conditions or any(
            getattr(initial, name) != getattr(base, name) for name in fixed
        ):
            raise ValueError("All starts must share conditions and fixed parameters.")
        for name in fit_parameters:
            require_positive(getattr(initial, name), name)
    for sample in samples:
        require_positive(
            sample.bias_v
            - base.conditions.dc_path_resistance_ohm * base.conditions.dark_current_a,
            "bias_v after dark-current drop [V]",
        )

    # Log ratios scale the Jacobian by each parameter's own magnitude.
    # Use the PIN quantum limit as the scale for generation so its upper
    # bound is exactly log(1), including at a boundary solution.
    pin_limit = elementary_charge * base.conditions.wavelength_m / (h * c)
    scales = [
        pin_limit if name == "generation_responsivity_a_per_w" else getattr(base, name)
        for name in fit_parameters
    ]
    upper = [
        0.0 if name == "generation_responsivity_a_per_w" else np.inf
        for name in fit_parameters
    ]

    def unpack(x: np.ndarray) -> TransportPD:
        return replace(
            base,
            **{
                name: scale * exp(v)
                for name, scale, v in zip(fit_parameters, scales, x, strict=True)
            },
        )

    trials = []
    best = None
    for initial in initial_pds:
        x0 = [
            log(getattr(initial, name) / scale)
            for name, scale in zip(fit_parameters, scales, strict=True)
        ]
        try:
            result = least_squares(
                lambda x: _residuals(unpack(x), samples),
                x0,
                bounds=(-np.inf, upper),
                max_nfev=max_nfev,
            )
            if not result.success:
                raise RuntimeError(result.message)
            pd = unpack(result.x)
        except (ValueError, RuntimeError, ArithmeticError) as exc:
            trials.append(TransportFitTrial(None, None, str(exc)))
            continue
        rms = sqrt(2 * result.cost / result.fun.size)
        trials.append(TransportFitTrial(pd, rms, result.message))
        if best is None or rms < best.weighted_rms:
            singular = np.linalg.svd(result.jac, compute_uv=False)
            # A finite-difference Jacobian has roughly sqrt(eps) relative precision.
            rank = int(
                np.count_nonzero(singular > singular[0] * sqrt(np.finfo(float).eps))
            )
            best = TransportFit(
                pd, tuple(fit_parameters), rms, tuple(map(float, singular)), rank, ()
            )
    if best is None:
        raise RuntimeError(
            "No transport fit converged: " + " | ".join(t.message for t in trials)
        )
    return replace(best, trials=tuple(trials))
