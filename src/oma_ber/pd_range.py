"""PD terminal interface and available optical powers at fixed conditions."""

from dataclasses import dataclass
from typing import Protocol

from oma_ber._validation import require_non_negative, require_positive
from oma_ber.modulation import NRZLevels
from oma_ber.pd_types import Connection, PDCase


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


@dataclass(frozen=True, kw_only=True)
class PDRange:
    """Availability, separate optical ratings and optional static P1 point [W].

    Evaluated for fixed ER [dB], frequency [Hz] and acquisition conditions.
    A static 1 dB point alone does not impose a rating.
    """

    level0: PowerDomain = PowerDomain()
    level1: PowerDomain = PowerDomain()
    average: PowerDomain = PowerDomain()
    max_level1_power_w: float | None = None
    max_average_power_w: float | None = None
    static_p1_w: float | None = None

    def __post_init__(self) -> None:
        if not all(
            isinstance(x, PowerDomain) for x in (self.level0, self.level1, self.average)
        ):
            raise ValueError("level0, level1 and average must be PowerDomain values.")
        for name in ("max_level1_power_w", "max_average_power_w", "static_p1_w"):
            value = getattr(self, name)
            if value is not None:
                require_positive(value, f"{name} [W]")


class RangedPDProvider(PDProvider, Protocol):
    """A PD provider that also declares where inverse searches may evaluate."""

    def range_for_er(
        self, er_db: float, *, frequency_hz: float | None = None
    ) -> PDRange:
        """Return available powers [W] at ER [dB] and signal frequency [Hz]."""
        ...
