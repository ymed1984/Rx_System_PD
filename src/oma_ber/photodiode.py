"""Photodiode parameter containers."""

from dataclasses import dataclass
from typing import Literal

from oma_ber._validation import require_non_negative, require_positive


def _validate_optional_positive(value: float | None, name: str) -> None:
    if value is not None:
        require_positive(value, name)


@dataclass(frozen=True)
class BandwidthPoint:
    """PD small-signal 3 dB bandwidth in Hz at an average optical input in W."""

    average_power_w: float
    bandwidth_3db_hz: float

    def __post_init__(self) -> None:
        require_positive(self.average_power_w, "average_power_w")
        require_positive(self.bandwidth_3db_hz, "bandwidth_3db_hz")


@dataclass(frozen=True)
class Photodiode:
    """Photodiode parameters with SI units.

    responsivity_a_per_w is in A/W, dark_current_a is in A,
    bandwidth_3db_hz is in Hz, capacitance_f is in F,
    return_loss_db is in dB, and bias_v is in V.

    In static_1db mode, saturation_power_w is the optical input in W at
    1 dB compression of the dark-subtracted DC current (20 log10 ratio).
    At fixed ER this one point determines both the P1 and average power
    references. In linear mode it is metadata only. Optional device ratings
    max_level1_power_w and max_average_power_w are in W at the PD input.

    bandwidth_3db_hz is the low-power value at 0 W. An optional
    bandwidth_curve supplies additional (average power, bandwidth) points
    at the same bias and wavelength, in increasing order of power.
    """

    responsivity_a_per_w: float
    dark_current_a: float
    bandwidth_3db_hz: float | None = None
    capacitance_f: float | None = None
    saturation_power_w: float | None = None
    return_loss_db: float | None = None
    bias_v: float | None = None
    saturation_model: Literal["linear", "static_1db"] = "linear"
    max_level1_power_w: float | None = None
    max_average_power_w: float | None = None
    bandwidth_curve: tuple[BandwidthPoint, ...] = ()

    def __post_init__(self) -> None:
        require_positive(self.responsivity_a_per_w, "responsivity_a_per_w")
        require_non_negative(self.dark_current_a, "dark_current_a")

        _validate_optional_positive(self.bandwidth_3db_hz, "bandwidth_3db_hz")
        _validate_optional_positive(self.capacitance_f, "capacitance_f")
        _validate_optional_positive(self.saturation_power_w, "saturation_power_w")
        _validate_optional_positive(self.return_loss_db, "return_loss_db")
        _validate_optional_positive(self.bias_v, "bias_v")
        _validate_optional_positive(self.max_level1_power_w, "max_level1_power_w")
        _validate_optional_positive(self.max_average_power_w, "max_average_power_w")
        if self.saturation_model not in ("linear", "static_1db"):
            raise ValueError("saturation_model must be 'linear' or 'static_1db'.")
        if self.saturation_model == "static_1db" and self.saturation_power_w is None:
            raise ValueError("static_1db requires saturation_power_w in W.")

        if not isinstance(self.bandwidth_curve, tuple):
            raise ValueError(
                "bandwidth_curve must be a tuple of BandwidthPoint values."
            )
        previous_w = 0.0
        previous_hz = self.bandwidth_3db_hz
        for point in self.bandwidth_curve:
            if not isinstance(point, BandwidthPoint):
                raise ValueError("bandwidth_curve must contain BandwidthPoint values.")
            if previous_hz is None:
                raise ValueError("bandwidth_curve requires bandwidth_3db_hz at 0 W.")
            if point.average_power_w <= previous_w:
                raise ValueError(
                    "bandwidth_curve average_power_w must strictly increase."
                )
            if point.bandwidth_3db_hz > previous_hz:
                raise ValueError("bandwidth_curve bandwidth_3db_hz must not increase.")
            previous_w, previous_hz = point.average_power_w, point.bandwidth_3db_hz
