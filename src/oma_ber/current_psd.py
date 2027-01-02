"""Measured current-noise spectra for single-point receiver analysis."""

from dataclasses import dataclass
from math import atan, fsum, isclose, tan
from typing import Literal

from scipy.integrate import quad

from oma_ber._validation import require_non_negative, require_positive, require_scalar
from oma_ber.link_budget import OpticalInput, _require_source
from oma_ber.modulation import _REL_TOL, _same_power
from oma_ber.pd_types import Acquisition, PDCase, PDLevel
from oma_ber.receiver import Receiver

RINReference = Literal["total", "signal"]


def _require_rin_reference(reference: RINReference) -> None:
    if not isinstance(reference, str) or reference not in ("total", "signal"):
        raise ValueError("rin_reference must be 'total' or 'signal'.")


@dataclass(frozen=True, kw_only=True)
class RINConditions:
    """Acquisition record for RIN included in one measured current spectrum.

    Powers [W] are at the PD after loss. The reference and noise bandwidth
    [Hz] describe the measurement's applicability. Explicit None for the
    white RIN value [dB/Hz] requires a matching RX with no white value.
    The measured current PSD supplies the RIN variance in either case.
    """

    source_id: str
    source_revision: str
    rin_reference: RINReference
    rin_db_per_hz: float | None
    noise_bandwidth_hz: float
    signal_power_w: float
    background_power_w: float

    def __post_init__(self) -> None:
        _require_source(self.source_id, self.source_revision)
        _require_rin_reference(self.rin_reference)
        if self.rin_db_per_hz is not None:
            require_scalar(self.rin_db_per_hz, "rin_db_per_hz [dB/Hz]")
        require_positive(self.noise_bandwidth_hz, "noise_bandwidth_hz [Hz]")
        require_positive(self.signal_power_w, "signal_power_w [W]")
        require_non_negative(self.background_power_w, "background_power_w [W]")

    def _check_rx(self, rx: Receiver) -> None:
        if self.rin_db_per_hz != rx.rin_db_per_hz:
            raise ValueError("PSD rin_db_per_hz [dB/Hz] mismatch.")
        if self.noise_bandwidth_hz != rx.noise_bandwidth_hz:
            raise ValueError("PSD noise_bandwidth_hz [Hz] mismatch.")

    @property
    def _total_power_w(self) -> float:
        return self.signal_power_w + self.background_power_w

    def _check_source(
        self, light: OpticalInput | None, level: str, reference: RINReference
    ) -> None:
        if light is None:
            raise ValueError("RIN in a PSD requires an identified OpticalInput.")
        if self.source_id != light.source_id:
            raise ValueError("PSD source_id missing or mismatched.")
        if self.source_revision != light.source_revision:
            raise ValueError("PSD source_revision mismatch.")
        if self.rin_reference != reference:
            raise ValueError("PSD rin_reference mismatch.")
        signal = light.signal_levels
        power = signal.p0_w if level == "P0" else signal.p1_w
        if not _same_power(
            self.background_power_w, light.background_power_w, signal.oma_w
        ):
            raise ValueError("PSD background_power_w [W] mismatch.")
        if not _same_power(self.signal_power_w, power, signal.oma_w):
            raise ValueError("PSD signal_power_w [W] mismatch.")


@dataclass(frozen=True, kw_only=True)
class CurrentPSD:
    """Continuous noise band [Hz, A²/Hz], excluding the mean current [A].

    Declare the measured level (dark at 0 W, P0 or P1), aggregate and plane.
    Included RIN requires recorded optical conditions and must already
    be converted to current. A PD-plane spectrum may specify a
    remaining current-transfer pole [Hz]. At the TIA input no further transfer
    is allowed. Any retained white model sources have independent unity paths.
    """

    acquisition: Acquisition
    optical_power_w: float
    components: str
    plane: str
    floor: str
    sidedness: str
    unit: str
    frequencies_hz: tuple[float, ...]
    densities_a2_per_hz: tuple[float, ...]
    independent: bool
    dc_excluded: bool
    level: Literal["dark", "P0", "P1"] = "dark"
    rin_conditions: RINConditions | None = None
    dark_invariant: bool = False
    receiver: Receiver | None = None
    applied_pole_hz: float | None = None
    remaining_pole_hz: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.acquisition, Acquisition):
            raise ValueError("acquisition must be an Acquisition.")
        self.acquisition.require_calibration()
        require_non_negative(self.optical_power_w, "optical_power_w [W]")
        if self.independent is not True or self.dc_excluded is not True:
            raise ValueError("Require independent noise sources and DC mean excluded.")
        if self.unit != "A^2/Hz" or self.sidedness not in ("one", "two"):
            raise ValueError("Specify unit A^2/Hz and sidedness one or two.")
        if self.components not in ("dark", "photo_dark", "photo_dark_rin", "system"):
            raise ValueError("Unknown PSD components.")
        if not isinstance(self.level, str):
            raise ValueError("PSD level must be 'dark', 'P0' or 'P1'.")
        if self.components == "dark":
            if self.level != "dark":
                raise ValueError("A 0 W spectrum requires level='dark'.")
            if self.optical_power_w != 0 or self.dark_invariant is not True:
                raise ValueError("Require a 0 W spectrum and verified dark_invariant.")
        elif self.level not in ("P0", "P1"):
            raise ValueError("An illuminated PSD requires level='P0' or 'P1'.")
        elif self.optical_power_w == 0 or self.dark_invariant is not False:
            raise ValueError("Illuminated PSD requires the actual optical power [W].")
        if self.plane not in ("pd_current", "tia_input"):
            raise ValueError("Unknown current reference plane.")
        if self.components == "system":
            if (
                self.plane != "tia_input"
                or self.floor != "includes_tia"
                or not isinstance(self.receiver, Receiver)
            ):
                raise ValueError(
                    "System PSD requires TIA input, TIA floor and receiver."
                )
        elif self.floor != "removed" or self.receiver is not None:
            raise ValueError("PD PSD requires a removed instrument and TIA floor.")
        source = self.rin_conditions
        if "rin" in self.replaced_terms:
            if not isinstance(source, RINConditions):
                raise ValueError("A PSD including RIN requires rin_conditions.")
            # The OMA bound is checked when the NRZ pair is available.
            if not isclose(
                source._total_power_w, self.optical_power_w, rel_tol=_REL_TOL
            ):
                raise ValueError(
                    "PSD signal and background must sum to optical_power_w [W]."
                )
            if self.receiver is not None:
                source._check_rx(self.receiver)
        elif source is not None:
            raise ValueError("rin_conditions only apply to PSDs that include RIN.")
        if self.applied_pole_hz is not None:
            require_positive(self.applied_pole_hz, "applied_pole_hz [Hz]")
            if self.plane != "tia_input":
                raise ValueError("Declare the applied pole at the TIA input plane.")
        if self.remaining_pole_hz is not None:
            require_positive(self.remaining_pole_hz, "remaining_pole_hz [Hz]")
            if self.plane != "pd_current":
                raise ValueError("Duplicate transfer at the TIA input plane.")
        f, s = self.frequencies_hz, self.densities_a2_per_hz
        if (
            not isinstance(f, tuple)
            or not isinstance(s, tuple)
            or len(f) < 2
            or len(f) != len(s)
        ):
            raise ValueError("Require paired, contiguous PSD samples [Hz, A^2/Hz].")
        for hz, density in zip(f, s):
            require_scalar(hz, "frequency [Hz]")
            require_non_negative(density, "density [A^2/Hz]")
        if any(a >= b for a, b in zip(f, f[1:])) or 0 not in f:
            raise ValueError("Frequencies [Hz] must increase and include 0 Hz.")
        if self.sidedness == "one":
            if f[0] != 0:
                raise ValueError("One-sided PSD starts at 0 Hz.")
        elif any(x != -y for x, y in zip(f, reversed(f))) or s != s[::-1]:
            raise ValueError("Two-sided PSD requires symmetric real-signal samples.")
        if source is not None and f[-1] < source.noise_bandwidth_hz:
            raise ValueError("Insufficient PSD bandwidth for rin_conditions [Hz].")

    @property
    def replaced_terms(self) -> tuple[str, ...]:
        """White model terms already included in this current PSD."""
        return {
            "dark": ("dark",),
            "photo_dark": ("dark", "photo"),
            "photo_dark_rin": ("dark", "photo", "rin"),
            "system": ("dark", "photo", "rin", "tia"),
        }[self.components]

    def variance_a2(self, bandwidth_hz: float) -> float:
        """Integrate linear PSD segments over the RX rectangle [Hz], in A²."""
        require_positive(bandwidth_hz, "bandwidth_hz [Hz]")
        f, s = self.frequencies_hz, self.densities_a2_per_hz
        if f[-1] < bandwidth_hz:
            raise ValueError("Insufficient PSD bandwidth [Hz], cannot extrapolate.")
        areas = []
        pole = self.remaining_pole_hz
        for j in range(f.index(0), len(f) - 1):
            lo, hi = f[j], min(f[j + 1], bandwidth_hz)
            frac = (hi - lo) / (f[j + 1] - lo)
            left, right = s[j], (1 - frac) * s[j] + frac * s[j + 1]
            if pole is None:
                area = (hi - lo) * (left + right) / 2
            else:
                # f = pole tan(theta) cancels the single-pole power weighting.
                def density(theta: float) -> float:
                    t = (pole * tan(theta) - lo) / (hi - lo)
                    return (1 - t) * left + t * right

                integral = quad(
                    density,
                    atan(lo / pole),
                    atan(hi / pole),
                    epsabs=0,
                    epsrel=1e-10,
                    full_output=1,
                )
                if len(integral) > 3:
                    raise ValueError(
                        "Current PSD integration failed to converge [A^2]."
                    )
                area = pole * integral[0]
            areas.append(area)
            if hi == bandwidth_hz:
                break
        result = fsum(areas) * (2 if self.sidedness == "two" else 1)
        require_non_negative(result, "PSD variance [A^2]")
        return result

    def require_match(
        self,
        case: PDCase,
        point: PDLevel,
        rx: Receiver,
        *,
        rin_reference: RINReference = "total",
    ) -> None:
        """Match device, level [W], included RIN [dB/Hz] and any full RX."""
        self.acquisition.connection.require_match(case.connection)
        if (
            case.acquisition is None
            or case.acquisition.device_id != self.acquisition.device_id
        ):
            raise ValueError("PSD requires the same measured device_id.")
        if (
            self.components == "dark"
            and point.dark_point is not None
            and point.dark_point.model.conductance_siemens
            and point.connection.dc_path_resistance_ohm
        ):
            raise ValueError(
                "A voltage-dependent dark branch cannot reuse an invariant dark PSD."
            )
        if self.components != "dark":
            levels = case.levels
            expected, power_w = (
                (case.level0, levels.p0_w)
                if self.level == "P0"
                else (case.level1, levels.p1_w)
            )
            if point != expected:
                raise ValueError("PSD level mismatch.")
            # Compare to the endpoint directly as well as the rounded PD point.
            if not all(
                _same_power(self.optical_power_w, value, levels.oma_w)
                for value in (point.optical_power_w, power_w)
            ):
                raise ValueError("PSD optical_power_w [W] mismatch.")
        source = self.rin_conditions
        if source is not None:
            source._check_source(case.optical_input, self.level, rin_reference)
            if not _same_power(
                source._total_power_w, self.optical_power_w, case.levels.oma_w
            ):
                raise ValueError(
                    "PSD signal and background must sum to optical_power_w [W]."
                )
            source._check_rx(rx)
        if self.components == "system" and self.receiver != rx:
            raise ValueError("System PSD requires the same receiver.")


@dataclass(frozen=True, kw_only=True)
class MeasuredPSD:
    """One nonoverlapping current PSD [A²/Hz] per NRZ optical level."""

    level0: CurrentPSD
    level1: CurrentPSD

    def __post_init__(self) -> None:
        if not all(isinstance(p, CurrentPSD) for p in (self.level0, self.level1)):
            raise ValueError("Supply one CurrentPSD per level, without duplicates.")
        if self.level0.level not in ("dark", "P0") or self.level1.level not in (
            "dark",
            "P1",
        ):
            raise ValueError(
                "PSD level mismatch: require P0 for level0 and P1 for level1."
            )
