"""Measured current-noise spectra for single-point receiver analysis."""

from dataclasses import dataclass
from math import atan, fsum, isclose, tan

from scipy.integrate import quad

from oma_ber._validation import require_non_negative, require_positive, require_scalar
from oma_ber.pd_types import Acquisition, PDCase, PDLevel
from oma_ber.receiver import Receiver


@dataclass(frozen=True, kw_only=True)
class CurrentPSD:
    """Continuous noise band [Hz, A²/Hz], excluding the mean current [A].

    Declare exactly one aggregate and its reference plane. RIN, if included,
    must already be converted to current. A PD-plane spectrum may specify a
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
        if self.components == "dark":
            if self.optical_power_w != 0 or self.dark_invariant is not True:
                raise ValueError("Require a 0 W spectrum and verified dark_invariant.")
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

    def require_match(self, case: PDCase, point: PDLevel, rx: Receiver) -> None:
        """Match device, connection, measured level [W], and full RX if included."""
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
        if self.components != "dark" and not isclose(
            self.optical_power_w, point.optical_power_w, rel_tol=1e-12
        ):
            raise ValueError("PSD optical_power_w [W] mismatch.")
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
