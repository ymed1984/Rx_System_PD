"""Fixed-dark terminal tables at a single measured connection, in SI units."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from math import fsum, isfinite

from oma_ber._validation import require_non_negative, require_positive, require_scalar
from oma_ber.link_budget import OpticalInput
from oma_ber.modulation import NRZLevels, _checked, nrz_levels_from_oma_er
from oma_ber.pd_range import (
    PDPointError,
    PDRange,
    PowerDomain,
    PowerInterval,
    _near_power_edge,
    _projected_gap_edge_w,
)
from oma_ber.pd_types import Acquisition, Connection, PDCase, PDLevel, PDResponse
from oma_ber.saturation import _margin_db


@dataclass(frozen=True, kw_only=True)
class TerminalSample:
    """One power [W], reverse current magnitude [A], DC slope and RF [A/W].

    The DC value includes the common dark offset and supply drop. Each RF
    column is a loaded complex response or None for an absent observation.
    Set gap_before on the first observed row after missing DC data.
    """

    optical_power_w: float
    total_current_a: float
    dc_slope_a_per_w: float
    response_a_per_w: tuple[complex | None, ...] = ()
    gap_before: bool = False

    def __post_init__(self) -> None:
        require_non_negative(self.optical_power_w, "optical_power_w [W]")
        require_non_negative(self.total_current_a, "total_current_a [A]")
        require_non_negative(self.dc_slope_a_per_w, "dc_slope_a_per_w [A/W]")
        if not isinstance(self.gap_before, bool):
            raise ValueError("gap_before must be a boolean.")
        if not isinstance(self.response_a_per_w, tuple) or any(
            h is not None and (not isinstance(h, complex) or not isfinite(abs(h)))
            for h in self.response_a_per_w
        ):
            raise ValueError("Expected finite complex response_a_per_w [A/W] or None.")


@dataclass(frozen=True)
class _Hermite:
    """DC slope a*t² + b*t + c in normalized power t, coefficients [A/W]."""

    a: float
    b: float
    c: float

    @classmethod
    def between(cls, left: TerminalSample, right: TerminalSample) -> "_Hermite":
        mean = (right.total_current_a - left.total_current_a) / (
            right.optical_power_w - left.optical_power_w
        )
        c, end = left.dc_slope_a_per_w, right.dc_slope_a_per_w
        a = 3 * ((c - mean) + (end - mean))
        b = end - c - a
        require_scalar(a, "DC interpolation [A/W]")
        require_scalar(b, "DC interpolation [A/W]")
        # Both endpoint slopes are nonnegative. Check the internal minimum too.
        if a > 0 and -2 * a < b < 0 and c + (b / 2) * (-b / (2 * a)) < 0:
            raise ValueError("DC slopes imply negative differential current [A/W].")
        return cls(a, b, c)


@dataclass(frozen=True, kw_only=True)
class MeasuredPDProvider:
    """Calibrated terminal DC and loaded RF table for a single connection.

    Supply one row per optical power [W], including darkness. No resistance
    or pole correction is applied. RF frequencies [Hz] are exact column
    labels. Optical ratings [W] are independent of observation coverage.
    """

    acquisition: Acquisition
    dc_kind: str
    rf_kind: str
    samples: tuple[TerminalSample, ...]
    frequencies_hz: tuple[float, ...] = ()
    max_level1_power_w: float | None = None
    max_average_power_w: float | None = None
    static_p1_w: float | None = None
    _powers: tuple[float, ...] = field(init=False, repr=False)
    _pieces: tuple[_Hermite | None, ...] = field(init=False, repr=False)

    @property
    def connection(self) -> Connection:
        """Acquisition conditions including the actual DC and RF paths [ohm]."""
        return self.acquisition.connection

    def __post_init__(self) -> None:
        if not isinstance(self.acquisition, Acquisition):
            raise ValueError("acquisition must be an Acquisition.")
        self.acquisition.require_calibration()
        if self.dc_kind != "terminal_fixed_dark":
            raise ValueError("dc_kind must be terminal_fixed_dark, including DC drop.")
        if self.rf_kind != ("loaded_absolute" if self.frequencies_hz else "none"):
            raise ValueError(
                "rf_kind must be loaded_absolute [A/W] or none without RF."
            )
        if not isinstance(self.frequencies_hz, tuple):
            raise ValueError("frequencies_hz must be a tuple [Hz].")
        for hz in self.frequencies_hz:
            require_non_negative(hz, "frequencies_hz [Hz]")
        if len(set(self.frequencies_hz)) != len(self.frequencies_hz):
            raise ValueError("Duplicate frequencies_hz [Hz].")
        if (
            not isinstance(self.samples, tuple)
            or not self.samples
            or not all(isinstance(s, TerminalSample) for s in self.samples)
        ):
            raise ValueError("samples must be a nonempty tuple of TerminalSample.")
        first = self.samples[0]
        if first.optical_power_w != 0 or first.gap_before:
            raise ValueError("Start with one measured dark current at 0 W.")
        require_positive(first.dc_slope_a_per_w, "reference DC slope [A/W]")
        for s in self.samples:
            if len(s.response_a_per_w) != len(self.frequencies_hz):
                raise ValueError("Supply one RF column per frequency [Hz].")
            if (
                s.total_current_a * self.connection.dc_path_resistance_ohm
                >= self.connection.bias_v
            ):
                raise ValueError("No positive junction reverse bias [V].")
        pieces = []
        for left, right in zip(self.samples, self.samples[1:]):
            if right.optical_power_w <= left.optical_power_w:
                raise ValueError("Optical power [W] must increase strictly.")
            if right.total_current_a <= left.total_current_a:
                raise ValueError("Total current [A] must increase with power.")
            pieces.append(None if right.gap_before else _Hermite.between(left, right))
        object.__setattr__(self, "_pieces", tuple(pieces))
        object.__setattr__(
            self, "_powers", tuple(s.optical_power_w for s in self.samples)
        )
        for name in ("max_level1_power_w", "max_average_power_w", "static_p1_w"):
            if (value := getattr(self, name)) is not None:
                require_positive(value, f"{name} [W]")

    def _column(self, frequency_hz: float) -> int:
        require_non_negative(frequency_hz, "frequency_hz [Hz]")
        if frequency_hz not in self.frequencies_hz:
            raise ValueError(f"Unmeasured frequency_hz={frequency_hz} [Hz].")
        return self.frequencies_hz.index(frequency_hz)

    def _domain(self, column: int | None) -> PowerDomain:
        intervals = []
        knots = []
        start = None
        for row in self.samples:
            missing = column is not None and row.response_a_per_w[column] is None
            if start is not None and (missing or row.gap_before):
                intervals.append(PowerInterval(start, knots[-1]))
                start = None
            if not missing:
                if start is None:
                    start = row.optical_power_w
                knots.append(row.optical_power_w)
        if start is not None:
            intervals.append(PowerInterval(start, knots[-1]))
        return PowerDomain(tuple(intervals), tuple(knots))

    def range_for_er(
        self, er_db: float, *, frequency_hz: float | None = None
    ) -> PDRange:
        """Return DC and required mean RF coverage [W] for ER [dB] and RF [Hz]."""
        nrz_levels_from_oma_er(1.0, er_db)
        dc = self._domain(None)
        return PDRange(
            level0=dc,
            level1=dc,
            average=PowerDomain()
            if frequency_hz is None
            else self._domain(self._column(frequency_hz)),
            max_level1_power_w=self.max_level1_power_w,
            max_average_power_w=self.max_average_power_w,
            static_p1_w=self.static_p1_w,
            static_p1_source="terminal_table.static_p1_w",
        )

    def _lookup(
        self,
        power_w: float,
        stage: str,
        column: int | None = None,
        *,
        levels: NRZLevels | None = None,
    ) -> tuple[PDLevel, complex | None]:
        require_non_negative(power_w, "optical_power_w [W]")
        j = bisect_left(self._powers, power_w)
        dark = self.samples[0].total_current_a
        # Keep both sides of a small signal distinct around internal knots.
        # Snap only on the outside of a calibrated segment (dBm round trip).
        exact = j < len(self.samples) and power_w == self._powers[j]
        piece = self._pieces[j - 1] if 0 < j < len(self.samples) else None
        if (
            column is not None
            and piece is not None
            and (
                self.samples[j - 1].response_a_per_w[column] is None
                or self.samples[j].response_a_per_w[column] is None
            )
        ):
            piece = None
        if not exact and piece is None:
            edge = None
            if j == len(self.samples) and _near_power_edge(power_w, self._powers[-1]):
                edge = self._powers[-1]
            elif levels is not None and 0 < j < len(self.samples):
                edge = _projected_gap_edge_w(
                    levels, stage, self._powers[j - 1], self._powers[j]
                )
            if edge is None:
                raise PDPointError(
                    stage, power_w, "Missing RF or DC data, or outside calibration [W]."
                )
            j = bisect_left(self._powers, edge)
        if exact or piece is None:
            left = right = self.samples[j]
            photo = left.total_current_a - dark
            slope = left.dc_slope_a_per_w
            t = 0.0
        else:
            left, right = self.samples[j - 1], self.samples[j]
            poly = piece
            dx = power_w - left.optical_power_w
            t = dx / (right.optical_power_w - left.optical_power_w)
            slope = (poly.a * t + poly.b) * t + poly.c
            photo = (left.total_current_a - dark) + dx * (
                (poly.a / 3 * t + poly.b / 2) * t + poly.c
            )
        h = None
        if column is not None:
            h0, h1 = left.response_a_per_w[column], right.response_a_per_w[column]
            if h0 is None or h1 is None:
                raise PDPointError(stage, power_w, "Missing RF data [A/W].")
            h = h0 + t * (h1 - h0)
        return PDLevel(
            optical_power_w=power_w,
            photocurrent_a=photo,
            dark_current_a=dark,
            differential_responsivity_a_per_w=slope,
            connection=self.connection,
        ), h

    def evaluate_dc(self, optical_power_w: float) -> PDLevel:
        """Interpolate terminal current [A] and its consistent derivative [A/W]."""
        return self._lookup(optical_power_w, "dc")[0]

    def response_a_per_w(self, optical_power_w: float, frequency_hz: float) -> complex:
        """Loaded RF [A/W] at a measured frequency [Hz], linear in power [W]."""
        _, h = self._lookup(optical_power_w, "average", self._column(frequency_hz))
        assert h is not None
        return h

    def _swing(self, levels: NRZLevels, low: PDLevel, high: PDLevel) -> float:
        delta = high.photocurrent_a - low.photocurrent_a
        # As in TransportPD, avoid cancellation before subtraction loses 1e-9
        # relative accuracy. Simpson is exact for each quadratic Hermite slope.
        if delta > 1e-4 * high.photocurrent_a:
            return delta
        start = bisect_right(self._powers, levels.p0_w)
        stop = bisect_left(self._powers, levels.p1_w)
        cuts = (levels.p0_w, *self._powers[start:stop], levels.p1_w)
        areas = []
        for a, b in zip(cuts, cuts[1:]):
            i = bisect_left(self._powers, b)
            if i == len(self.samples) or self.samples[i].gap_before:
                # Only endpoint currents are known across a missing segment.
                return delta
            s0, sm, s1 = (
                self.evaluate_dc(p).differential_responsivity_a_per_w
                for p in (a, a + (b - a) / 2, b)
            )
            areas.append((b - a) * ((s0 + s1 + 4 * sm) / 6))
        return levels.oma_w * (fsum(areas) / (levels.p1_w - levels.p0_w))

    def evaluate(
        self, levels: NRZLevels | OpticalInput, *, frequency_hz: float | None = None
    ) -> PDCase:
        """Evaluate two levels [W] and optional loaded RF [Hz] at their mean."""
        optical_input = None
        if isinstance(levels, OpticalInput):
            optical_input = levels
            levels = levels.levels
        _checked(levels)
        low = self._lookup(levels.p0_w, "level0", levels=levels)[0]
        high = self._lookup(levels.p1_w, "level1", levels=levels)[0]
        h = slope = None
        if frequency_hz is not None:
            mean, h = self._lookup(
                levels.pavg_w, "average", self._column(frequency_hz), levels=levels
            )
            slope = mean.differential_responsivity_a_per_w
        return PDCase(
            levels=levels,
            level0=low,
            level1=high,
            response=PDResponse(
                average_power_w=levels.pavg_w,
                frequency_hz=frequency_hz,
                connection=self.connection,
                bandwidth_3db_hz=None,
                response_a_per_w=h,
                dc_slope_a_per_w=slope,
                loaded_measurement=h is not None,
            ),
            source="measured_terminal",
            acquisition=self.acquisition,
            optical_input=optical_input,
            delta_i_a=self._swing(levels, low, high),
            reference_responsivity_a_per_w=self.samples[0].dc_slope_a_per_w,
            level1_rating_margin_db=_margin_db(self.max_level1_power_w, levels.p1_w),
            average_rating_margin_db=_margin_db(
                self.max_average_power_w, levels.pavg_w
            ),
            static_p1_margin_db=_margin_db(self.static_p1_w, levels.p1_w),
        )
