"""Immutable terminal data for PD and receiver evaluation."""

from dataclasses import dataclass, fields
from math import isclose, isfinite, log10, ulp
from typing import ClassVar

from oma_ber._shot import shot_psd_a2_per_hz
from oma_ber._validation import require_non_negative, require_positive, require_scalar
from oma_ber.bandwidth import _one_pole_gain
from oma_ber.dark_current import DarkCurrentPoint
from oma_ber.link_budget import OpticalInput
from oma_ber.modulation import NRZLevels, _checked, _same_power


def _require_label(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty identifier.")


@dataclass(frozen=True, kw_only=True)
class Connection:
    """Acquisition conditions at named optical and electrical reference planes.

    Reverse bias is a magnitude [V]. The DC path includes the series resistance
    [ohm]. The RF load [ohm] is specified separately. Temperature is in K and
    wavelength in m. The circuit ID identifies the remaining fixed conditions.
    """

    optical_plane: str
    electrical_plane: str
    circuit_id: str
    bias_v: float
    dc_path_resistance_ohm: float
    series_resistance_ohm: float
    load_ohm: float
    temperature_k: float
    wavelength_m: float

    def __post_init__(self) -> None:
        for name in ("optical_plane", "electrical_plane", "circuit_id"):
            _require_label(getattr(self, name), name)
        require_positive(self.bias_v, "bias_v [V]")
        require_non_negative(
            self.dc_path_resistance_ohm, "dc_path_resistance_ohm [ohm]"
        )
        require_non_negative(self.series_resistance_ohm, "series_resistance_ohm [ohm]")
        if self.dc_path_resistance_ohm < self.series_resistance_ohm:
            raise ValueError(
                "dc_path_resistance_ohm must include series_resistance_ohm [ohm]."
            )
        require_positive(self.load_ohm, "load_ohm [ohm]")
        require_positive(self.temperature_k, "temperature_k [K]")
        require_positive(self.wavelength_m, "wavelength_m [m]")

    def require_match(self, actual: "Connection") -> None:
        """Check exact equality of declared conditions in V, ohm, K and m."""
        _require_connection(actual)
        for field in fields(self):
            name = field.name
            expected, received = getattr(self, name), getattr(actual, name)
            if expected != received:
                raise ValueError(
                    f"{name} mismatch: expected {expected!r}, got {received!r}."
                )


def _require_connection(connection: Connection) -> None:
    if not isinstance(connection, Connection):
        raise ValueError("connection must specify all Connection conditions.")


@dataclass(frozen=True, kw_only=True)
class Acquisition:
    """One device, data source, split and fixed connection [V, ohm, K, m]."""

    device_id: str
    source: str
    role: str
    connection: Connection

    def __post_init__(self) -> None:
        _require_label(self.device_id, "device_id")
        _require_label(self.source, "source")
        if self.role not in ("calibration", "validation"):
            raise ValueError("role must specify calibration or validation.")
        _require_connection(self.connection)

    def require_calibration(self) -> None:
        """Keep held-out observations out of interpolation and prediction."""
        if self.role != "calibration":
            raise ValueError("Only calibration data can supply predictions.")


@dataclass(frozen=True, kw_only=True)
class PDLevel:
    """One DC operating point [W, A, A/W] with pure photocurrent.

    The slope is the total terminal derivative. A local dark point records
    an independent affine parallel branch and its junction voltage [V].

    The two ideal PSDs are independent, one-sided, white current sources at
    the PD. No signal gain, noise bandwidth or receiver noise is included.
    """

    optical_power_w: float
    photocurrent_a: float
    dark_current_a: float
    differential_responsivity_a_per_w: float
    connection: Connection
    dark_point: DarkCurrentPoint | None = None
    noise_model: ClassVar[str] = "independent_white_shot_one_sided_pd_current"

    def __post_init__(self) -> None:
        _require_connection(self.connection)
        require_non_negative(self.optical_power_w, "optical_power_w [W]")
        require_non_negative(self.photocurrent_a, "photocurrent_a [A]")
        require_non_negative(self.dark_current_a, "dark_current_a [A]")
        require_non_negative(
            self.differential_responsivity_a_per_w,
            "differential_responsivity_a_per_w [A/W]",
        )
        if self.optical_power_w == 0 and self.photocurrent_a != 0:
            raise ValueError(
                "photocurrent_a must be zero at 0 W after dark subtraction."
            )
        require_scalar(self.total_current_a, "total_current_a [A]")
        if self.dark_point is not None:
            p = self.dark_point
            if (
                not isinstance(p, DarkCurrentPoint)
                or p.total_current_a != self.dark_current_a
            ):
                raise ValueError("dark_point must supply the local dark_current_a [A].")
            if p.model.temperature_k != self.connection.temperature_k:
                raise ValueError("Dark point temperature_k [K] mismatch.")
            supply = (
                p.junction_bias_v
                + self.connection.dc_path_resistance_ohm * self.total_current_a
            )
            if p.junction_bias_v <= 0 or not isclose(
                supply, self.connection.bias_v, rel_tol=1e-9
            ):
                raise ValueError("Dark point violates terminal voltage balance [V].")

    @property
    def decision_current_a(self) -> float:
        """Common dark-corrected current It(P) - It(0) [A] before signal filtering."""
        if self.dark_point is None:
            return self.photocurrent_a
        k = (
            1
            + self.connection.dc_path_resistance_ohm
            * self.dark_point.model.conductance_siemens
        )
        return self.photocurrent_a / k

    @property
    def total_current_a(self) -> float:
        """Return total DC current [A], including the local dark current once."""
        return self.photocurrent_a + self.dark_current_a

    @property
    def photo_shot_psd_a2_per_hz(self) -> float:
        """One-sided photocurrent shot noise [A²/Hz]."""
        return shot_psd_a2_per_hz(self.photocurrent_a)

    @property
    def dark_shot_psd_a2_per_hz(self) -> float:
        """One-sided dark shot noise [A²/Hz]."""
        return shot_psd_a2_per_hz(self.dark_current_a)


class NRZDomainError(ValueError):
    """A valid RF response is outside the passive NRZ approximation."""

    def __init__(self, response: "PDResponse", detail: str) -> None:
        self.response = response
        super().__init__(
            f"NRZ at average_power_w={response.average_power_w!r} W, "
            f"frequency_hz={response.frequency_hz!r} Hz: {detail}"
        )


@dataclass(frozen=True, kw_only=True)
class PDResponse:
    """Signal response at mean optical input [W] and evaluation frequency [Hz].

    None skips the pole. Zero Hz explicitly evaluates it at the stated load.
    With a loaded complex response [A/W], the local DC slope [A/W] is
    the normalization. The RF half-power bandwidth [Hz] is descriptive.
    """

    average_power_w: float
    frequency_hz: float | None
    bandwidth_3db_hz: float | None
    connection: Connection
    has_bandwidth_curve: bool = False
    response_a_per_w: complex | None = None
    dc_slope_a_per_w: float | None = None
    loaded_measurement: bool = False

    # The first loaded response contains both transport and electrical poles.
    complex_poles: ClassVar[tuple[str, ...]] = ("transport", "rc")

    def __post_init__(self) -> None:
        _require_connection(self.connection)
        require_positive(self.average_power_w, "average_power_w [W]")
        if not isinstance(self.loaded_measurement, bool):
            raise ValueError("loaded_measurement must be a boolean.")
        if self.loaded_measurement and (
            self.response_a_per_w is None or self.bandwidth_3db_hz is not None
        ):
            raise ValueError("Use only the loaded measured response [A/W].")
        if not isinstance(self.has_bandwidth_curve, bool):
            raise ValueError("has_bandwidth_curve must be a boolean.")
        if self.bandwidth_3db_hz is not None:
            require_positive(self.bandwidth_3db_hz, "bandwidth_3db_hz [Hz]")
        if self.response_a_per_w is not None or self.dc_slope_a_per_w is not None:
            if self.has_bandwidth_curve:
                raise ValueError(
                    "A loaded response cannot also apply a bandwidth curve."
                )
            if self.frequency_hz is None or self.dc_slope_a_per_w is None:
                raise ValueError(
                    "Loaded RF requires frequency_hz [Hz] and dc_slope_a_per_w [A/W]."
                )
            require_non_negative(self.frequency_hz, "frequency_hz [Hz]")
            require_non_negative(self.dc_slope_a_per_w, "dc_slope_a_per_w [A/W]")
            h = self.response_a_per_w
            if not isinstance(h, complex) or not isfinite(abs(h)):
                raise ValueError("response_a_per_w must be finite and complex [A/W].")
            return
        if self.frequency_hz is None:
            if self.has_bandwidth_curve and self.bandwidth_3db_hz is not None:
                raise ValueError(
                    "Omit curve bandwidth_3db_hz [Hz] when frequency_hz is None."
                )
        else:
            require_non_negative(self.frequency_hz, "frequency_hz [Hz]")
            if self.bandwidth_3db_hz is None:
                raise ValueError("A signal response requires bandwidth_3db_hz [Hz].")

    @property
    def method(self) -> str:
        """Identify the selected signal approximation."""
        if self.response_a_per_w is not None:
            return "measured_complex" if self.loaded_measurement else "loaded_complex"
        return "none" if self.frequency_hz is None else "one_pole"

    @property
    def applied_poles(self) -> tuple[str, ...]:
        """Poles already included in the returned gain."""
        if self.response_a_per_w is not None:
            return ("loaded_pd",) if self.loaded_measurement else self.complex_poles
        return () if self.frequency_hz is None else ("loaded_pd",)

    @property
    def signal_gain(self) -> float:
        """Current amplitude ratio [1] relative to the DC swing."""
        if self.frequency_hz is None:
            return 1.0
        if self.response_a_per_w is not None:
            if not self.dc_slope_a_per_w:
                raise NRZDomainError(self, "dc_slope_a_per_w [A/W] must be positive.")
            return abs(self.response_a_per_w) / self.dc_slope_a_per_w
        assert self.bandwidth_3db_hz is not None
        return _one_pole_gain(self.bandwidth_3db_hz, self.frequency_hz)


@dataclass(frozen=True, kw_only=True)
class PDCase:
    """Two DC levels and a signal response at the same physical connection.

    The current difference [A] preserves sub-ULP signals in deep saturation.
    The reference [A/W] is the low-input responsivity. Independent margins
    [dB] are positive below a limit, negative above it and None if unspecified.
    """

    levels: NRZLevels
    level0: PDLevel
    level1: PDLevel
    response: PDResponse
    delta_i_a: float
    reference_responsivity_a_per_w: float
    source: str
    optical_input: OpticalInput | None = None
    level1_rating_margin_db: float | None = None
    average_rating_margin_db: float | None = None
    static_p1_margin_db: float | None = None
    acquisition: Acquisition | None = None

    def __post_init__(self) -> None:
        _require_label(self.source, "source")
        levels = _checked(self.levels)
        if self.optical_input is not None and (
            not isinstance(self.optical_input, OpticalInput)
            or self.optical_input.levels != levels
        ):
            raise ValueError("optical_input does not match the PD levels [W].")
        for name, point, power in (
            ("level0", self.level0, levels.p0_w),
            ("level1", self.level1, levels.p1_w),
        ):
            if not isinstance(point, PDLevel) or not _same_power(
                point.optical_power_w, power, levels.oma_w
            ):
                raise ValueError(f"{name} must match its optical_power_w [W].")
        if not isinstance(self.response, PDResponse) or not _same_power(
            self.response.average_power_w, levels.pavg_w, levels.oma_w
        ):
            raise ValueError("response must match average_power_w [W].")
        self.connection.require_match(self.level1.connection)
        self.connection.require_match(self.response.connection)
        if self.acquisition is not None:
            if not isinstance(self.acquisition, Acquisition):
                raise ValueError("acquisition must be an Acquisition.")
            self.acquisition.require_calibration()
            self.connection.require_match(self.acquisition.connection)
        if self.response.loaded_measurement and self.acquisition is None:
            raise ValueError("Measured RF requires an acquisition.")
        p0, p1 = self.level0.dark_point, self.level1.dark_point
        if p0 is not None or p1 is not None:
            if p0 is None or p1 is None or p0.model != p1.model:
                raise ValueError("Both levels require the same dark model.")
            if (
                self.acquisition is not None
                and self.acquisition.device_id != p0.model.device_id
            ):
                raise ValueError("Dark model device_id mismatch.")
        elif self.level0.dark_current_a != self.level1.dark_current_a:
            raise ValueError("Both levels require the same dark_current_a [A].")
        require_positive(
            self.reference_responsivity_a_per_w, "reference_responsivity_a_per_w [A/W]"
        )
        require_positive(self.delta_i_a, "delta_i_a [A]")
        require_positive(self.equivalent_oma_w, "equivalent_oma_w [W]")
        require_positive(
            self.reference_responsivity_a_per_w * levels.oma_w,
            "linear reference current [A]",
        )
        i0, i1 = self.level0.decision_current_a, self.level1.decision_current_a
        if i1 < i0 or not isclose(
            self.delta_i_a, i1 - i0, rel_tol=1e-9, abs_tol=8 * ulp(i1)
        ):
            raise ValueError(
                "delta_i_a is inconsistent with the DC decision currents [A]."
            )
        for name in (
            "level1_rating_margin_db",
            "average_rating_margin_db",
            "static_p1_margin_db",
        ):
            value = getattr(self, name)
            if value is not None:
                require_scalar(value, f"{name} [dB]")

    @property
    def connection(self) -> Connection:
        """Return the common acquisition conditions."""
        return self.level0.connection

    @property
    def photocurrent_ratio_linear(self) -> float | None:
        """Pure photocurrent ratio [1], if optical 0 produces current."""
        if self.level0.photocurrent_a == 0:
            return None
        return self.level1.photocurrent_a / self.level0.photocurrent_a

    @property
    def equivalent_oma_w(self) -> float:
        """Display-only equivalent OMA [W] at the reference responsivity."""
        return self.delta_i_a / self.reference_responsivity_a_per_w

    @property
    def modulation_compression_db(self) -> float:
        """DC swing compression [dB] relative to the linear current amplitude."""
        linear_a = self.reference_responsivity_a_per_w * self.levels.oma_w
        return -20 * (log10(self.delta_i_a) - log10(linear_a))
