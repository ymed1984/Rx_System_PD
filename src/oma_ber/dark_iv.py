"""Dark I–V slices and a linear photo-source check, separate from fixed-dark BER."""

from bisect import bisect_left
from dataclasses import dataclass

from oma_ber._validation import require_non_negative, require_positive, require_scalar
from oma_ber.dark_current import DarkCurrentModel
from oma_ber.pd_types import Acquisition


@dataclass(frozen=True)
class TerminalDC:
    """DC solution [V, A] and local terminal slopes [A/W] for a linear source."""

    junction_bias_v: float
    photocurrent_a: float
    dark_current_a: float
    total_current_a: float
    dark_subtracted_current_a: float
    dc_slope_a_per_w: float
    rf_zero_hz_a_per_w: float


@dataclass(frozen=True, kw_only=True)
class DarkIVTable:
    """One temperature [K] and device, reverse biases [V] and signed currents [A].

    The acquisition bias is the operating supply for the DC check. Voltages
    in this sweep are magnitudes at the explicitly named voltage plane.
    """

    acquisition: Acquisition
    voltage_plane: str
    current_sign: str
    voltages_v: tuple[float, ...]
    currents_a: tuple[float, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.acquisition, Acquisition):
            raise ValueError("acquisition must be an Acquisition.")
        self.acquisition.require_calibration()
        if self.voltage_plane not in ("terminal", "junction"):
            raise ValueError("voltage_plane must be terminal or junction.")
        if self.current_sign not in ("reverse_positive", "reverse_negative"):
            raise ValueError("Specify current_sign for reverse current [A].")
        if (
            not isinstance(self.voltages_v, tuple)
            or not isinstance(self.currents_a, tuple)
            or len(self.voltages_v) < 2
            or len(self.voltages_v) != len(self.currents_a)
        ):
            raise ValueError(
                "Supply at least two matched voltages [V] and currents [A]."
            )
        for v, i in zip(self.voltages_v, self.currents_a):
            require_non_negative(v, "reverse bias [V]")
            require_scalar(i, "dark current [A]")
            require_non_negative(self._magnitude(i), "signed reverse current [A]")
        if any(a >= b for a, b in zip(self.voltages_v, self.voltages_v[1:])):
            raise ValueError("Reverse voltages [V] must increase strictly.")

    def _magnitude(self, i: float) -> float:
        return i if self.current_sign == "reverse_positive" else -i

    def _segment(self, axis: tuple[float, ...], v: float) -> int:
        if not axis[0] <= v <= axis[-1]:
            raise ValueError("Outside calibrated dark I-V range [V].")
        return max(1, bisect_left(axis, v))

    def current_a(
        self, reverse_bias_v: float, *, voltage_plane: str, temperature_k: float
    ) -> float:
        """Interpolate dark magnitude [A] at the recorded plane [V] and T [K]."""
        require_non_negative(reverse_bias_v, "reverse_bias_v [V]")
        require_positive(temperature_k, "temperature_k [K]")
        if (
            voltage_plane != self.voltage_plane
            or temperature_k != self.acquisition.connection.temperature_k
        ):
            raise ValueError("Dark I-V voltage_plane or temperature_k [K] mismatch.")
        j = self._segment(self.voltages_v, reverse_bias_v)
        t = (reverse_bias_v - self.voltages_v[j - 1]) / (
            self.voltages_v[j] - self.voltages_v[j - 1]
        )
        return self._magnitude(
            (1 - t) * self.currents_a[j - 1] + t * self.currents_a[j]
        )

    def junction_model(self, segment: int = 0) -> DarkCurrentModel:
        """Select one measured junction segment [V, A] for transport at T [K].

        segment is a zero-based left endpoint. No extrapolation to neighbouring
        segments is permitted, including at a kink in the differential response.
        """
        if self.voltage_plane != "junction":
            raise ValueError("Terminal I-V already includes the DC voltage drop.")
        if (
            not isinstance(segment, int)
            or isinstance(segment, bool)
            or not 0 <= segment < len(self.voltages_v) - 1
        ):
            raise ValueError("Invalid junction I-V segment index.")
        return DarkCurrentModel(
            device_id=self.acquisition.device_id,
            source=self.acquisition.source,
            temperature_k=self.acquisition.connection.temperature_k,
            voltages_v=(self.voltages_v[segment], self.voltages_v[segment + 1]),
            currents_a=(
                self._magnitude(self.currents_a[segment]),
                self._magnitude(self.currents_a[segment + 1]),
            ),
        )

    def solve_linear_dc(
        self, optical_power_w: float, responsivity_a_per_w: float
    ) -> TerminalDC:
        """Solve Vj + Rd D(Vj) = Vr - Rd R0 P [V] on a monotone junction table.

        The source R0 P [A] has no voltage or charge feedback. The zero-Hz
        limit retains the RF termination. This check does not predict noise.
        """
        require_non_negative(optical_power_w, "optical_power_w [W]")
        require_positive(responsivity_a_per_w, "responsivity_a_per_w [A/W]")
        if self.voltage_plane != "junction":
            raise ValueError("A terminal table already includes the DC voltage drop.")
        config = self.acquisition.connection
        rd = config.dc_path_resistance_ohm
        currents = tuple(map(self._magnitude, self.currents_a))
        if any(a > b for a, b in zip(currents, currents[1:])):
            raise ValueError(
                "DC solve requires a nondecreasing junction dark current [A]."
            )
        axis = tuple(v + rd * i for v, i in zip(self.voltages_v, currents))
        require_scalar(axis[-1], "junction voltage range [V]")
        if any(a >= b for a, b in zip(axis, axis[1:])):
            raise ValueError("Unresolved junction voltage range [V].")

        def solve(photo_a: float) -> tuple[float, float, float, int]:
            target = config.bias_v - rd * photo_a
            if target <= 0 or (self.voltages_v[0] == 0 and target <= axis[0]):
                raise ValueError("No positive junction reverse bias [V].")
            j = self._segment(axis, target)
            dv = self.voltages_v[j] - self.voltages_v[j - 1]
            di = currents[j] - currents[j - 1]
            fraction = (target - axis[j - 1]) / (axis[j] - axis[j - 1])
            return (
                self.voltages_v[j - 1] + fraction * dv,
                currents[j - 1] + fraction * di,
                di / dv,
                j,
            )

        photo = optical_power_w * responsivity_a_per_w
        require_non_negative(photo, "photocurrent [A]")
        _, baseline, _, first = solve(0.0)
        vj, dark, gd, last = solve(photo)
        require_positive(vj, "junction reverse bias [V]")
        require_non_negative(gd, "dark conductance [S]")
        require_scalar(photo + dark, "total current [A]")
        # Within a linear segment, avoid subtracting two almost equal offsets.
        signal = photo / (1 + rd * gd) if first == last else photo + (dark - baseline)
        rf = config.series_resistance_ohm + config.load_ohm
        return TerminalDC(
            junction_bias_v=vj,
            photocurrent_a=photo,
            dark_current_a=dark,
            total_current_a=photo + dark,
            dark_subtracted_current_a=signal,
            dc_slope_a_per_w=responsivity_a_per_w / (1 + rd * gd),
            rf_zero_hz_a_per_w=responsivity_a_per_w / (1 + rf * gd),
        )
