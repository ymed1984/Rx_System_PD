"""PD terminal interface and available optical powers at fixed conditions."""

from dataclasses import dataclass
from math import isclose
from typing import Literal, Protocol

from oma_ber._validation import require_non_negative, require_positive
from oma_ber.modulation import _REL_TOL, NRZLevels, _checked, nrz_levels_from_oma_er
from oma_ber.pd_types import Connection, PDCase, _require_connection, _require_label
from oma_ber.saturation import _margin_db
from oma_ber.units import dbm_to_watt, watt_to_dbm


def _near_power_edge(power_w: float, edge_w: float) -> bool:
    """Optical conversion roundoff [W] with no absolute floor (plan §3.1)."""
    return isclose(power_w, edge_w, rel_tol=_REL_TOL)


def _projected_gap_edge_w(
    levels: NRZLevels, stage: str, left_w: float, right_w: float
) -> float | None:
    """Recover a unique gap edge [W] only for its exact OMA [dBm] round trip."""

    def power(pair: NRZLevels) -> float:
        return {"level0": pair.p0_w, "level1": pair.p1_w, "average": pair.pavg_w}[stage]

    power_w = power(levels)
    candidates = [
        w for w in (left_w, right_w) if w > 0 and _near_power_edge(power_w, w)
    ]
    if not candidates:
        return None
    # Use the same fixed-ER projection as _power_axis. A nearby power in
    # a hole cannot be assigned to either piece by relative error alone.
    ratio = power(nrz_levels_from_oma_er(1.0, levels.er_db))
    matches = [
        w for w in candidates if dbm_to_watt(watt_to_dbm(w / ratio)) == levels.oma_w
    ]
    if (
        len(matches) == 1
        and nrz_levels_from_oma_er(levels.oma_w, levels.er_db) == levels
    ):
        return matches[0]
    return None


class PDPointError(ValueError):
    """No physical solution at one specified terminal input [W]."""

    def __init__(self, stage: str, optical_power_w: float, detail: str) -> None:
        self.stage = stage
        self.optical_power_w = optical_power_w
        super().__init__(f"{stage} at {optical_power_w!r} W: {detail}")


class PDProvider(Protocol):
    """Supply terminal data at a fixed acquisition connection."""

    @property
    def connection(self) -> Connection:
        """Return the acquisition conditions, including DC and RF loads [ohm]."""
        ...

    def evaluate(
        self, levels: NRZLevels, *, frequency_hz: float | None = None
    ) -> PDCase:
        """Return terminal data for one optical pair [W] and optional signal [Hz]."""
        ...


@dataclass(frozen=True)
class PowerInterval:
    """One continuous range of optical powers [W]. None is unbounded above."""

    lower_w: float = 0.0
    upper_w: float | None = None
    lower_closed: bool = True
    upper_closed: bool = True
    lower_reason: str = "calibration"
    upper_reason: str = "calibration"

    def __post_init__(self) -> None:
        require_non_negative(self.lower_w, "lower_w [W]")
        if self.upper_w is not None:
            require_non_negative(self.upper_w, "upper_w [W]")
            if self.upper_w < self.lower_w:
                raise ValueError("upper_w must be at least lower_w [W].")
        if not all(
            isinstance(flag, bool) for flag in (self.lower_closed, self.upper_closed)
        ):
            raise ValueError("Power interval closure must be boolean.")
        for reason in (self.lower_reason, self.upper_reason):
            if reason not in ("calibration", "physical_limit"):
                raise ValueError(
                    "A power boundary needs calibration or physical_limit."
                )

    def _contains_w(self, power_w: float) -> bool:
        return (
            power_w > self.lower_w or (self.lower_closed and power_w == self.lower_w)
        ) and (
            self.upper_w is None
            or power_w < self.upper_w
            or (self.upper_closed and power_w == self.upper_w)
        )


@dataclass(frozen=True)
class PowerDomain:
    """Ordered continuous pieces and interpolation knots for one power [W].

    The default is all non-negative powers. An empty tuple means no data.
    Touching open ends leave a missing point.
    """

    intervals: tuple[PowerInterval, ...] = (PowerInterval(),)
    knots_w: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.intervals, tuple) or not all(
            isinstance(piece, PowerInterval) for piece in self.intervals
        ):
            raise ValueError("intervals must be a tuple of PowerInterval.")
        for a, b in zip(self.intervals, self.intervals[1:]):
            if (
                a.upper_w is None
                or a.upper_w > b.lower_w
                or (a.upper_w == b.lower_w and (a.upper_closed or b.lower_closed))
            ):
                raise ValueError(
                    "Use ordered, separated intervals [W] and knots at continuous joins."
                )
        if not isinstance(self.knots_w, tuple):
            raise ValueError("knots_w must be a tuple of powers [W].")
        for knot in self.knots_w:
            require_non_negative(knot, "knots_w [W]")
        if any(a >= b for a, b in zip(self.knots_w, self.knots_w[1:])):
            raise ValueError("knots_w must increase strictly [W].")

    def _contains_w(self, power_w: float) -> bool:
        """Allow roundoff only beyond an included outer edge, never in a gap."""
        if not self.intervals:
            return False
        lower, upper = self.intervals[0].lower_w, self.intervals[-1].upper_w
        if power_w < lower and _near_power_edge(power_w, lower):
            power_w = lower
        if upper is not None and power_w > upper and _near_power_edge(power_w, upper):
            power_w = upper
        return any(i._contains_w(power_w) for i in self.intervals)


@dataclass(frozen=True, kw_only=True)
class PDRange:
    """Availability, separate optical ratings and optional static P1 point [W].

    Evaluated for fixed ER [dB], frequency [Hz] and acquisition conditions.
    A static 1 dB point alone does not impose a rating. Without a point,
    the default is unknown. Only declare not_reached when the source
    establishes less than 1 dB compression throughout level1 [W].
    """

    level0: PowerDomain = PowerDomain()
    level1: PowerDomain = PowerDomain()
    average: PowerDomain = PowerDomain()
    max_level1_power_w: float | None = None
    max_average_power_w: float | None = None
    static_p1_w: float | None = None
    static_p1_source: str = "provider"
    static_p1_absence: Literal["not_reached", "not_applicable"] | None = None

    def __post_init__(self) -> None:
        if not all(
            isinstance(x, PowerDomain) for x in (self.level0, self.level1, self.average)
        ):
            raise ValueError("level0, level1 and average must be PowerDomain values.")
        for name in ("max_level1_power_w", "max_average_power_w", "static_p1_w"):
            value = getattr(self, name)
            if value is not None:
                require_positive(value, f"{name} [W]")
        _require_label(self.static_p1_source, "static_p1_source")
        if self.static_p1_absence is not None:
            if self.static_p1_absence not in ("not_reached", "not_applicable"):
                raise ValueError("Invalid static_p1_absence.")
            if self.static_p1_w is not None:
                raise ValueError("static_p1_absence conflicts with static_p1_w [W].")

    @property
    def static_p1_status(
        self,
    ) -> Literal["known", "unknown", "not_reached", "not_applicable"]:
        """Status of the static 1 dB point [W] within the level-1 domain."""
        if self.static_p1_w is not None:
            return "known"
        return self.static_p1_absence or "unknown"


class RangedPDProvider(PDProvider, Protocol):
    """A PD provider that also declares where inverse searches may evaluate."""

    def range_for_er(
        self, er_db: float, *, frequency_hz: float | None = None
    ) -> PDRange:
        """Return available powers [W] at ER [dB] and signal frequency [Hz]."""
        ...


def _range_for_er(
    provider: RangedPDProvider, er_db: float, frequency_hz: float | None
) -> PDRange:
    if not callable(getattr(provider, "range_for_er", None)):
        raise ValueError("A provider with range_for_er is required.")
    data = provider.range_for_er(er_db, frequency_hz=frequency_hz)
    if not isinstance(data, PDRange):
        raise ValueError("range_for_er must return PDRange [W].")
    return data


@dataclass(frozen=True)
class StaticP1Diagnostics:
    """Static compression evidence and level-1 input [W] at one operating point."""

    pd_range: PDRange
    p1_w: float

    def __post_init__(self) -> None:
        if not isinstance(self.pd_range, PDRange):
            raise ValueError("pd_range must be a PDRange [W].")
        require_positive(self.p1_w, "p1_w [W]")
        if not self.pd_range.level1._contains_w(self.p1_w):
            raise ValueError("p1_w [W] is outside the declared level1 domain.")

    @property
    def static_p1_margin_db(self) -> float | None:
        """Return 10 log10(Pc/P1) [dB] only for a known static point [W]."""
        return _margin_db(self.pd_range.static_p1_w, self.p1_w)


def static_p1_diagnostics(
    levels: NRZLevels,
    provider: RangedPDProvider,
    *,
    expected: Connection,
    frequency_hz: float | None = None,
) -> StaticP1Diagnostics:
    """Request the range and static margin [dB] for a level pair [W].

    Use the same provider, ER [dB] and optional signal frequency [Hz] as
    the inverse search. This checks level 1 only, independent of ratings.
    If a projected closed edge rounds into a gap, report its original power [W].
    """
    _checked(levels)
    _require_connection(expected)
    expected.require_match(getattr(provider, "connection", None))
    if frequency_hz is not None:
        require_non_negative(frequency_hz, "frequency_hz [Hz]")
    data = _range_for_er(provider, levels.er_db, frequency_hz)
    pieces = data.level1.intervals
    for left, right in zip(pieces, pieces[1:]):
        if left.upper_w is not None and left.upper_w < levels.p1_w < right.lower_w:
            edge = _projected_gap_edge_w(levels, "level1", left.upper_w, right.lower_w)
            if edge is not None:
                return StaticP1Diagnostics(data, edge)
            break
    return StaticP1Diagnostics(data, levels.p1_w)
