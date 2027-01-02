"""Single-point NRZ receiver analysis from terminal data at a fixed connection."""

from dataclasses import dataclass, field
from math import hypot, sqrt, ulp

from oma_ber._validation import require_non_negative, require_positive, require_scalar
from oma_ber.ber import ber_from_gaussian_levels
from oma_ber.current_psd import (
    CurrentPSD,
    MeasuredPSD,
    RINReference,
    _require_rin_reference,
)
from oma_ber.noise import _local_rin_rms_a, tia_noise_rms_a
from oma_ber.pd_types import Connection, NRZDomainError, PDCase, PDLevel, PDResponse
from oma_ber.receiver import Receiver


@dataclass(frozen=True, kw_only=True)
class NoiseTerms:
    """Independent current noise contributions at one level [A RMS]."""

    photo_shot_rms_a: float
    dark_shot_rms_a: float
    tia_rms_a: float
    rin_rms_a: float

    def __post_init__(self) -> None:
        for name in ("photo_shot_rms_a", "dark_shot_rms_a", "tia_rms_a", "rin_rms_a"):
            require_non_negative(getattr(self, name), f"{name} [A RMS]")
        require_scalar(self.total_rms_a, "total_rms_a [A RMS]")

    @property
    def total_rms_a(self) -> float:
        """Root of the summed independent variances [A RMS]."""
        return hypot(
            self.photo_shot_rms_a, self.dark_shot_rms_a, self.tia_rms_a, self.rin_rms_a
        )


@dataclass(frozen=True, kw_only=True)
class MeasuredNoiseTerms:
    """One aggregate plus residual independent sources [A RMS].

    None denotes an item replaced by the aggregate, never a measured zero.
    """

    spectrum: CurrentPSD
    measured_rms_a: float
    photo_shot_rms_a: float | None
    dark_shot_rms_a: None = field(init=False, default=None)
    tia_rms_a: float | None
    rin_rms_a: float | None

    def __post_init__(self) -> None:
        if not isinstance(self.spectrum, CurrentPSD):
            raise ValueError("spectrum must be a CurrentPSD.")
        require_non_negative(self.measured_rms_a, "measured_rms_a [A RMS]")
        for name, value in (
            ("photo", self.photo_shot_rms_a),
            ("rin", self.rin_rms_a),
            ("tia", self.tia_rms_a),
        ):
            if (value is None) != (name in self.spectrum.replaced_terms):
                raise ValueError(f"Duplicated or missing {name} noise [A RMS].")
            if value is not None:
                require_non_negative(value, f"{name} [A RMS]")
        require_scalar(self.total_rms_a, "total_rms_a [A RMS]")

    @property
    def total_rms_a(self) -> float:
        """Root of measured and remaining independent variances [A RMS]."""
        return hypot(
            self.measured_rms_a,
            self.photo_shot_rms_a or 0.0,
            self.tia_rms_a or 0.0,
            self.rin_rms_a or 0.0,
        )


@dataclass(frozen=True, kw_only=True)
class NoiseBudget:
    """Input-referred currents [A RMS] over the common bandwidth [Hz].

    rin_reference specifies the basis of white RIN or the matching PSD.
    """

    level0: NoiseTerms | MeasuredNoiseTerms
    level1: NoiseTerms | MeasuredNoiseTerms
    noise_bandwidth_hz: float
    rin_reference: RINReference = "total"

    pd_noise_transfer: float | None = field(init=False, default=1.0)
    noise_model: str = field(init=False, default="independent_white_one_sided")

    def __post_init__(self) -> None:
        if isinstance(self.level0, MeasuredNoiseTerms):
            object.__setattr__(self, "pd_noise_transfer", None)
            object.__setattr__(
                self, "noise_model", "measured_psd_and_independent_white"
            )


@dataclass(frozen=True, kw_only=True)
class ReceiverResult:
    """Gaussian decision at one NRZ input, in dark-subtracted current [A].

    The effective swing [A] is authoritative even if both absolute means
    round to the same value. The scalar signal gain is a current ratio.
    """

    noise_budget: NoiseBudget
    frequency_hz: float | None
    signal_method: str
    bandwidth_gain: float
    effective_delta_i_a: float
    mu0_a: float
    mu1_a: float
    threshold_a: float
    q_rx: float
    ber: float
    ber_from_q: float

    @property
    def ber_underflow(self) -> bool:
        """True when finite-precision Gaussian evaluation returned zero BER."""
        return self.ber == 0.0

    @property
    def ber_from_q_underflow(self) -> bool:
        """True when the Q-based Gaussian estimate underflowed to zero."""
        return self.ber_from_q == 0.0


def _rin_powers_w(case: PDCase, reference: RINReference) -> tuple[float, float]:
    """Select the two PD-plane powers [W] that scale white RIN."""
    _require_rin_reference(reference)
    if reference == "total":
        return case.level0.optical_power_w, case.level1.optical_power_w
    if case.optical_input is None:
        raise ValueError(
            "rin_reference='signal' requires OpticalInput with the signal "
            "and background powers [W]."
        )
    signal = case.optical_input.signal_levels
    return signal.p0_w, signal.p1_w


def _level_noise(
    point: PDLevel, rx: Receiver, spectrum: CurrentPSD | None, rin_power_w: float
) -> NoiseTerms | MeasuredNoiseTerms:
    if point.noise_model != PDLevel.noise_model:
        raise ValueError("noise_model must specify independent white PD shot noise.")
    bandwidth_hz = rx.noise_bandwidth_hz
    replaced = spectrum.replaced_terms if spectrum is not None else ()
    # Remove covered terms before computing any white-source approximation.
    rin_a = tia_a = photo_a = None
    if "rin" not in replaced:
        try:
            rin_a = _local_rin_rms_a(
                point.differential_responsivity_a_per_w, rin_power_w, rx
            )
        except OverflowError as exc:
            raise ValueError(
                "rin_db_per_hz [dB/Hz] exceeds the representable range."
            ) from exc
    if "tia" not in replaced:
        tia_a = tia_noise_rms_a(
            rx.input_current_noise_density_a_per_sqrt_hz, bandwidth_hz
        )
    if "photo" not in replaced:
        photo_a = sqrt(point.photo_shot_psd_a2_per_hz * bandwidth_hz)
    if spectrum is not None:
        return MeasuredNoiseTerms(
            spectrum=spectrum,
            measured_rms_a=sqrt(spectrum.variance_a2(bandwidth_hz)),
            photo_shot_rms_a=photo_a,
            tia_rms_a=tia_a,
            rin_rms_a=rin_a,
        )
    assert photo_a is not None and tia_a is not None and rin_a is not None
    return NoiseTerms(
        photo_shot_rms_a=photo_a,
        dark_shot_rms_a=sqrt(point.dark_shot_psd_a2_per_hz * bandwidth_hz),
        tia_rms_a=tia_a,
        rin_rms_a=rin_a,
    )


def receiver_noise_budget(
    case: PDCase,
    rx: Receiver,
    *,
    expected: Connection | None = None,
    measured_psd: MeasuredPSD | None = None,
    rin_reference: RINReference = "total",
) -> NoiseBudget:
    """Integrate independent current sources over the RX bandwidth [Hz].

    Supply expected acquisition conditions from the test specification.
    Signal frequency [Hz] is irrelevant to this noise-only calculation.
    For white RIN [dB/Hz], use total incident power [W] by default, or
    'signal' for received signal power before the constant background.
    Both use the local slope [A/W] and shot noise at total power.
    Measured current PSDs [A²/Hz] replace their declared white sources.
    Included RIN requires matching source, reference and bandwidth [Hz].
    """
    if not isinstance(case, PDCase):
        raise ValueError("case must be a PDCase with terminal currents [A].")
    if not isinstance(rx, Receiver):
        raise ValueError("rx must be a Receiver.")
    if not isinstance(expected, Connection):
        raise ValueError("expected must specify all Connection conditions.")
    expected.require_match(case.connection)
    rin0_w, rin1_w = _rin_powers_w(case, rin_reference)
    low = high = None
    if measured_psd is not None:
        if not isinstance(measured_psd, MeasuredPSD):
            raise ValueError("measured_psd must supply a MeasuredPSD pair.")
        low, high = measured_psd.level0, measured_psd.level1
        low.require_match(case, case.level0, rx, rin_reference=rin_reference)
        high.require_match(case, case.level1, rx, rin_reference=rin_reference)
    return NoiseBudget(
        level0=_level_noise(case.level0, rx, low, rin0_w),
        level1=_level_noise(case.level1, rx, high, rin1_w),
        noise_bandwidth_hz=rx.noise_bandwidth_hz,
        rin_reference=rin_reference,
    )


def _signal_gain(response: PDResponse, rate_baud: float | None) -> float:
    if rate_baud is None and response.has_bandwidth_curve:
        raise ValueError("BER with a bandwidth curve requires symbol_rate_baud [Bd].")
    expected_hz = None if rate_baud is None else rate_baud / 2
    if expected_hz == 0 or response.frequency_hz != expected_hz:
        raise ValueError(
            f"frequency_hz [Hz] mismatch: expected {expected_hz!r} for "
            f"symbol_rate_baud={rate_baud!r} [Bd], got {response.frequency_hz!r}."
        )
    poles: tuple[str, ...]
    if rate_baud is None:
        method, poles = "none", ()
    elif response.loaded_measurement:
        method, poles = "measured_complex", ("loaded_pd",)
    elif response.response_a_per_w is not None:
        method, poles = "loaded_complex", PDResponse.complex_poles
    else:
        method, poles = "one_pole", ("loaded_pd",)
    if response.method != method or response.applied_poles != poles:
        raise ValueError(
            f"Expected method={method}, applied_poles={poles}. "
            f"Got method={response.method}, applied_poles={response.applied_poles}."
        )
    gain = response.signal_gain
    if response.response_a_per_w == 0j:
        raise NRZDomainError(
            response, "Zero RF response [A/W] gives signal_gain=0 [1] for NRZ."
        )
    require_positive(gain, "signal_gain [1]")
    # Independently computed AC and DC slopes can differ by a few ULPs at
    # unity. Keep the actual ratio, including when it exceeds the model limit.
    if gain > 1 + 8 * ulp(1.0) or (rate_baud is None and gain != 1):
        raise NRZDomainError(response, f"Invalid signal_gain={gain} [1] for {method}.")
    return gain


def _decision(
    *,
    i0_a: float,
    delta_i_a: float,
    bandwidth_gain: float,
    sigma0_a: float,
    sigma1_a: float,
    optimize_threshold: bool,
    legacy_mu1_a: float | None = None,
    relative: bool = True,
) -> dict[str, float]:
    """Apply one amplitude gain and decide using a stable current swing [A]."""
    effective_delta_a = delta_i_a * bandwidth_gain
    mu0_a = i0_a + (delta_i_a - effective_delta_a) / 2
    # Use the threshold's coordinates for both means. Even at unity gain,
    # the separately rounded DC high current may fall below an optimal upper
    # endpoint by an ULP. Only legacy, unfiltered rows report that DC value.
    mu1_a = mu0_a + effective_delta_a if legacy_mu1_a is None else legacy_mu1_a
    # The legacy linear calculation without a rate uses absolute coordinates.
    # All new decisions solve relative to the low level, even in deep saturation.
    offset_a = mu0_a if relative else 0.0
    if relative and effective_delta_a == 0:
        # Preserve the legacy zero-swing limit. A positive PDCase swing that
        # is lost in the gain multiplication must be reported as underflow.
        summary = {"threshold_a": 0.0, "q_rx": 0.0, "ber": 0.5, "ber_from_q": 0.5}
    else:
        summary = ber_from_gaussian_levels(
            mu0_a=0.0 if relative else mu0_a,
            mu1_a=effective_delta_a if relative else mu1_a,
            sigma0_a=sigma0_a,
            sigma1_a=sigma1_a,
            optimize_threshold=optimize_threshold,
        )
    threshold_a = summary["threshold_a"] + offset_a
    if legacy_mu1_a is not None and threshold_a > legacy_mu1_a:
        # Map the upper endpoint back to the DC value reported by the old
        # API. BER and Q above use the unrounded swing throughout.
        threshold_a = legacy_mu1_a
    return {
        "effective_delta_i_a": effective_delta_a,
        "mu0_a": mu0_a,
        "mu1_a": mu1_a,
        "threshold_a": threshold_a,
        "q_rx": summary["q_rx"],
        "ber": summary["ber"],
        "ber_from_q": summary["ber_from_q"],
    }


def evaluate_receiver(
    case: PDCase,
    rx: Receiver,
    *,
    expected: Connection | None = None,
    optimize_threshold: bool = True,
    measured_psd: MeasuredPSD | None = None,
    rin_reference: RINReference = "total",
) -> ReceiverResult:
    """Evaluate equal-prior NRZ means, noise and threshold [A], Q and BER.

    The required expected connection comes from the RX specification. A rate
    [Bd] requires a response at half that rate [Hz]. Omit both to skip signal
    filtering. Optional measured current PSDs [A²/Hz] are level-specific.
    White RIN refers to total power [W] unless 'signal' is selected with
    an OpticalInput that retains the signal and constant background [W].
    A zero complex response [A/W] raises NRZDomainError because this decision
    requires a positive signal swing. Noise-only evaluation remains available.
    """
    budget = receiver_noise_budget(
        case,
        rx,
        expected=expected,
        measured_psd=measured_psd,
        rin_reference=rin_reference,
    )
    if not isinstance(optimize_threshold, bool):
        raise ValueError("optimize_threshold must be a boolean.")
    gain = _signal_gain(case.response, rx.symbol_rate_baud)
    decision = _decision(
        i0_a=case.level0.decision_current_a,
        delta_i_a=case.delta_i_a,
        bandwidth_gain=gain,
        sigma0_a=budget.level0.total_rms_a,
        sigma1_a=budget.level1.total_rms_a,
        optimize_threshold=optimize_threshold,
    )
    if decision["effective_delta_i_a"] == 0:
        raise ValueError("effective_delta_i_a [A] underflowed after signal gain.")
    return ReceiverResult(
        noise_budget=budget,
        frequency_hz=case.response.frequency_hz,
        signal_method=case.response.method,
        bandwidth_gain=gain,
        **decision,
    )
